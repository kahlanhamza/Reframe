# Stage 2: LoCoNet active-speaker detection on a real multi-speaker clip.
# Pipeline: yt-dlp candidate clips -> SCRFD tracks -> LoCoNet speaker scores
# -> turn-taking timeline -> plan + render 9:16 crops with LoCoNet vs
# LargestFace scores for comparison.
import subprocess, sys, time, traceback
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "yt-dlp", "scenedetect",
                "insightface", "onnxruntime-gpu", "resampy", "soundfile"], check=True)

WORK = Path("/kaggle/working")
OUT = WORK / "loconet_out"
OUT.mkdir(parents=True, exist_ok=True)

CODE = None
for _ in range(12):
    hits = list(Path("/kaggle/input/datasets").glob("*/reframe-engine/src"))
    if hits:
        CODE = hits[0]
        break
    print("engine dataset not mounted yet, retrying in 15s...")
    time.sleep(15)
if CODE is None:
    raise RuntimeError("reframe-engine dataset not found")
sys.path.insert(0, str(CODE))
import reframe
print("engine code loaded from", CODE)

try:
    import numpy as np
    import cv2
    import torch

    from reframe.types import VideoPerception, Shot, save_perception
    from reframe.perception.face_tracking import SimpleIoUTracker
    from reframe.perception.speaker_scoring import LargestFaceScorer
    from reframe.perception.loconet_asd import LoCoNetASD
    from reframe.decision.path_planner import PathPlannerConfig, plan_crop_path
    from reframe.render.crop_renderer import render_frames_cv2

    # ---- LoCoNet repo + AVA checkpoint ----
    REPO = Path("/tmp/LoCoNet_ASD")
    if not (REPO / "model" / "loconet_encoder.py").is_file():
        r = subprocess.run(["git", "clone", "--depth", "1",
                            "https://github.com/SJTUwxz/LoCoNet_ASD", str(REPO)],
                           capture_output=True, text=True)
        if not (REPO / "model" / "loconet_encoder.py").is_file():
            print("clone failed:", r.stdout[-200:], r.stderr[-200:])
            raise RuntimeError("could not clone LoCoNet_ASD")
    CKPT = Path("/tmp/pytorch_model.bin")
    if not CKPT.is_file():
        import urllib.request
        for attempt in range(5):
            try:
                urllib.request.urlretrieve(
                    "https://huggingface.co/Superxixixi/LoCoNet_ASD/resolve/main/pytorch_model.bin",
                    CKPT)
                break
            except Exception as e:
                print("ckpt download attempt", attempt, "failed:", e)
                time.sleep(5)
        if not CKPT.is_file():
            raise RuntimeError("could not download LoCoNet checkpoint")
    print("LoCoNet repo + ckpt ready:", CKPT.stat().st_size // 1024 // 1024, "MB")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch device:", device, "| providers probe:")
    try:
        import onnxruntime
        print(" ", onnxruntime.get_available_providers())
    except Exception as e:
        print("  probe failed:", e)

    # ---- candidate multi-speaker clips: yt-dlp first, archive.org fallback ----
    CLIPS = WORK / "clips"
    CLIPS.mkdir(exist_ok=True)

    def yt_candidates():
        QUERIES = [
            "ytsearch4:tv interview host guest studio",
            "ytsearch4:job interview two people office",
            "ytsearch4:presidential debate 2020 highlights",
        ]
        out = []
        for q in QUERIES:
            for idx in range(1, 5):
                if len(out) >= 3:
                    return out
                cmd = [sys.executable, "-m", "yt_dlp",
                       "--extractor-args", "youtube:player_client=android,web_safari",
                       "-f", "bv*[height<=720]+ba/b[height<=720]",
                       "--download-sections", "*20-95", "--force-keyframes-at-cuts",
                       "--playlist-items", str(idx),
                       "-o", str(CLIPS / "yt_%(id)s.mp4"), q]
                ck = Path("/kaggle/input/yt-cookies/cookies.txt")
                if ck.is_file():
                    ck2 = WORK / "cookies.txt"
                    ck2.write_bytes(ck.read_bytes())
                    cmd += ["--cookies", str(ck2)]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                except subprocess.TimeoutExpired:
                    print("yt-dlp timeout:", q, idx)
                    continue
                files = sorted(CLIPS.glob("yt_*.*"))
                new = [f for f in files if f not in out]
                if new:
                    out.extend(new)
                    print("yt-dlp ok:", [f.name for f in new])
                else:
                    tail = (r.stderr or "").strip().splitlines()[-2:]
                    print("yt-dlp fail:", q, idx, "|", " / ".join(tail)[:200])
                if len(out) >= 3:
                    return out
        return out

    def archive_candidates(k=3):
        import json as _json
        import urllib.request
        import urllib.parse
        q = urllib.parse.quote('interview AND mediatype:(movies)')
        url = (f"https://archive.org/advancedsearch.php?q={q}"
               "&fl%5B%5D=identifier&fl%5B%5D=title&rows=20&page=1&output=json")
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                docs = _json.loads(r.read())["response"]["docs"]
        except Exception as e:
            print("archive search failed:", e)
            return []
        out = []
        for d in docs:
            if len(out) >= k:
                break
            ident = d["identifier"]
            try:
                with urllib.request.urlopen(f"https://archive.org/metadata/{ident}", timeout=30) as r:
                    files = _json.loads(r.read()).get("files", [])
            except Exception:
                continue
            vids = [f for f in files if f.get("name", "").lower().endswith((".mp4", ".avi", ".mkv"))
                    and int(f.get("size", 0)) > 1_000_000]
            if not vids:
                continue
            f = min(vids, key=lambda x: int(x.get("size", 1 << 60)))
            if int(f.get("size", 0)) > 300_000_000:
                continue
            dl = f"https://archive.org/download/{ident}/{urllib.parse.quote(f['name'])}"
            dest = CLIPS / f"ia_{ident}.mp4"
            if dest.is_file() and dest.stat().st_size > 100_000:
                out.append(dest)
                continue
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", dl, "-t", "80",
                   "-c:v", "libx264", "-preset", "veryfast", "-vf", "scale='min(720,iw)':-2",
                   "-c:a", "aac", str(dest)]
            try:
                subprocess.run(cmd, capture_output=True, text=True, timeout=480)
            except subprocess.TimeoutExpired:
                dest.unlink(missing_ok=True)
                print("archive download timeout:", ident)
                continue
            if dest.is_file() and dest.stat().st_size > 100_000:
                out.append(dest)
                print("archive ok:", dest.name, dest.stat().st_size // 1024, "KB")
            else:
                print("archive fail:", ident)
        return out

    def pinned_candidates():
        """Real TWO-person interview: junket seating, side by side, real
        turn-taking between Batalon & Nicholson (47MB h.264 on archive.org)."""
        import urllib.request
        dest = CLIPS / "ia_two_person_junket.mp4"
        if not (dest.is_file() and dest.stat().st_size > 100_000):
            dl = "https://archive.org/download/youtube-ft6IXLDUa0g/ft6IXLDUa0g.ia.mp4"
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", dl, "-t", "80",
                   "-c:v", "libx264", "-preset", "veryfast",
                   "-vf", "scale='min(720,iw)':-2", "-c:a", "aac", str(dest)]
            try:
                subprocess.run(cmd, capture_output=True, text=True, timeout=480)
            except subprocess.TimeoutExpired:
                dest.unlink(missing_ok=True)
                print("pinned clip download timeout")
                return []
        if dest.is_file() and dest.stat().st_size > 100_000:
            print("pinned two-person clip ok:", dest.stat().st_size // 1024, "KB")
            return [dest]
        print("pinned clip failed")
        return []

    candidates = pinned_candidates()
    if not candidates:
        candidates = yt_candidates()
    if not candidates:
        print("yt-dlp produced nothing; falling back to archive.org")
        candidates = archive_candidates()
    if not candidates:
        raise RuntimeError("no candidate clips downloaded from any source")
    print("candidates:", [c.name for c in candidates])

    # ---- stage 1: detect + track faces ----
    from insightface.app import FaceAnalysis
    providers = []
    try:
        if "CUDAExecutionProvider" in __import__("onnxruntime").get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    providers = providers or ["CPUExecutionProvider"]
    print("onnx providers:", providers)
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=0, det_size=(640, 640))

    def build_perception(vpath: Path):
        cap = cv2.VideoCapture(str(vpath))
        dets = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            faces = app.get(frame[:, :, ::-1])
            dets.append([(float(b.bbox[0]), float(b.bbox[1]),
                          float(b.bbox[2]), float(b.bbox[3])) for b in faces])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        tracks = SimpleIoUTracker(iou_threshold=0.3).track(dets)
        for i, t in enumerate(tracks):
            t.track_id = i
        n = len(dets)
        p = VideoPerception(video_id=vpath.stem, fps=fps, width=W, height=H, n_frames=n,
                            shots=[Shot(0, n)], tracks=tracks)
        return p

    asd = LoCoNetASD(REPO, CKPT, device=device)
    vpath = perc = loco_scores = None
    for c in candidates:
        try:
            p = build_perception(c)
        except Exception as e:
            print("stage1 failed on", c.name, e)
            continue
        n_present = sum(1 for t in p.tracks
                        if (~np.isnan(t.boxes_array(p.n_frames)).any(axis=1)).sum() > 0.2 * p.n_frames)
        print(f"{c.name}: {p.n_frames} frames, {len(p.tracks)} tracks, {n_present} persistent", flush=True)
        if n_present < 2 or p.n_frames < 300:
            continue
        t0 = time.time()
        sc = asd.score_video(c, p)
        print("LoCoNet scoring took %.1fs" % (time.time() - t0), flush=True)
        peak = max(float(s.max()) for s in sc.values()) if sc else 0.0
        print(f"{c.name}: peak speaker score {peak:.3f}", flush=True)
        if peak < 0.3:
            print("  -> likely no speech in this clip; trying next candidate")
            continue
        vpath, perc, loco_scores = c, p, sc
        break
    if vpath is None:
        raise RuntimeError("no candidate produced confident ASD scores")
    print("CHOSEN:", vpath, perc.n_frames, "frames,", len(perc.tracks), "tracks")
    perc.speaker_scores = loco_scores
    save_perception(perc, OUT / f"{vpath.stem}_perception.npz")

    # ---- turn-taking timeline (2s blocks, argmax speaker) ----
    ids = [t.track_id for t in perc.tracks]
    n, fps = perc.n_frames, perc.fps
    block = max(1, int(round(2 * fps)))
    print("\n===== speaker timeline (2s blocks) =====")
    flips = 0
    prev = None
    for s in range(0, n, block):
        e = min(s + block, n)
        means = {tid: loco_scores[tid][s:e].mean() for tid in ids if loco_scores[tid][s:e].max() > 0}
        if not means:
            continue
        cur = max(means, key=means.get)
        if prev is not None and cur != prev:
            flips += 1
        prev = cur
        print(f"  {s/fps:6.1f}-{e/fps:6.1f}s: track {cur} "
              + " ".join(f"[{tid}]={v:.2f}" for tid, v in sorted(means.items())))
    print(f"speaker flips: {flips}")

    # sanity: LoCoNet vs LargestFace correlation on shared tracks
    lf_scores = LargestFaceScorer().score(perc)
    agree = tot = 0
    for s in range(0, n, block):
        e = min(s + block, n)
        lm = {tid: loco_scores[tid][s:e].mean() for tid in ids}
        la = {tid: lf_scores[tid][s:e].mean() for tid in ids}
        if max(lm.values()) <= 0:
            continue
        tot += 1
        if max(lm, key=lm.get) == max(la, key=la.get):
            agree += 1
    print(f"argmax agreement LoCoNet vs LargestFace: {agree}/{tot} blocks")

    # ---- multi-speaker layouts: solo / stacked split / pip ----
    from reframe.decision.layout_planner import LayoutConfig, plan_layout
    from reframe.render.layout_renderer import LayoutRenderConfig, render_layout

    segs = plan_layout(perc, LayoutConfig())
    (OUT / f"{vpath.stem}_layout.txt").write_text(
        "\n".join(f"{s.start}\t{s.end}\t{s.mode}\t{','.join(map(str, s.tracks))}" for s in segs) + "\n")
    print("\n===== layout segments =====")
    for s in segs:
        print(f"  {s.start/fps:6.1f}-{s.end/fps:6.1f}s: {s.mode} tracks={s.tracks}")
    try:
        render_layout(vpath, perc, segs, OUT / f"{vpath.stem}_layout_auto.mp4",
                      fps=fps, cfg=LayoutRenderConfig())
        print("layout render OK")
    except Exception as e:
        print("layout render failed:", e)

    # forced-mode renders for side-by-side comparison. The secondary must be
    # a REAL co-present track over the segment (present >=50% of frames,
    # median width >= 3.5% of frame) -- never the first arbitrary track,
    # which can be a photo/statue false positive or a long-gone face.
    import numpy as np
    def _pair_iou(ta, tb, s, e):
        a = ta.boxes_array(n)[s:e]; b = tb.boxes_array(n)[s:e]
        ok = (~np.isnan(a).any(axis=1)) & (~np.isnan(b).any(axis=1))
        if not ok.any():
            return 0.0
        ix1 = np.maximum(a[ok, 0], b[ok, 0]); iy1 = np.maximum(a[ok, 1], b[ok, 1])
        ix2 = np.minimum(a[ok, 2], b[ok, 2]); iy2 = np.minimum(a[ok, 3], b[ok, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        union = (a[ok, 2] - a[ok, 0]) * (a[ok, 3] - a[ok, 1]) + \
                (b[ok, 2] - b[ok, 0]) * (b[ok, 3] - b[ok, 1]) - inter
        return float((inter / np.maximum(union, 1e-6)).mean())

    def _best_coprimary(prim_tid, s, e):
        prim = next((t for t in perc.tracks if t.track_id == prim_tid), None)
        best, best_w = None, 0.0
        for t in perc.tracks:
            if t.track_id == prim_tid:
                continue
            arr = t.boxes_array(n)
            seg = arr[s:e]
            pres = ~np.isnan(seg).any(axis=1)
            if pres.mean() < 0.5:
                continue
            widths = seg[pres][:, 2] - seg[pres][:, 0]
            med_w = float(np.median(widths))
            if med_w < 0.035 * perc.width:
                continue
            if prim is not None and _pair_iou(prim, t, s, e) > 0.3:
                continue  # same person re-tracked, not a second speaker
            sc = loco_scores.get(t.track_id)
            if sc is not None and float(np.mean(sc[s:e])) < 0.02:
                continue  # co-present but never speaks (statue, bystander)
            if med_w > best_w:
                best, best_w = t.track_id, med_w
        return best
    for mode in ("stack", "pip"):
        forced = []
        skipped = []
        for s in segs:
            if len(s.tracks) >= 2:
                tracks = s.tracks[:2]
            else:
                prim = s.tracks[0] if s.tracks else None
                sec = _best_coprimary(prim, s.start, s.end) if prim is not None else None
                if sec is None:
                    skipped.append(s)
                    continue
                tracks = [prim, sec]
            forced.append(type(s)(s.start, s.end, mode, tracks))
        if skipped:
            print(f"forced {mode}: {len(skipped)}/{len(segs)} segments skipped "
                  f"(no eligible co-present secondary)")
        if not forced:
            print(f"forced {mode}: no eligible segments, not rendered")
            continue
        try:
            render_layout(vpath, perc, forced, OUT / f"{vpath.stem}_layout_{mode}.mp4",
                          fps=fps, cfg=LayoutRenderConfig())
            print(f"forced {mode} render OK")
        except Exception as e:
            print(f"forced {mode} render failed:", e)

    # ---- plan + render 9:16 with both scorers ----
    H, W = perc.height, perc.width
    ratio = 9 / 16
    for name, scorer in (("loconet", None), ("largestface", LargestFaceScorer())):
        pp = perc
        if scorer is not None:
            pp = VideoPerception(video_id=perc.video_id, fps=perc.fps, width=W, height=H,
                                 n_frames=n, shots=list(perc.shots),
                                 tracks=list(perc.tracks))
            pp.speaker_scores = scorer.score(perc)
        # Upscale guard: output is ~1080x1920 at playback; never zoom a crop
        # window tighter than 480 source pixels tall (4x).
        cfg = PathPlannerConfig(target_ratio=ratio, min_crop_px=480)
        crop = plan_crop_path(pp, cfg)
        (OUT / f"{vpath.stem}_crop_{name}.txt").write_text(
            "\n".join(f"{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}" for x1, y1, x2, y2 in crop.frames) + "\n")
        try:
            render_frames_cv2(vpath, crop, OUT / f"{vpath.stem}_vertical_{name}.mp4", fps)
        except Exception as e:
            print("render failed for", name, ":", e)

    print("STAGE2_OK")
except Exception:
    tb = traceback.format_exc()
    print(tb)
    (WORK / "error_summary.txt").write_text(tb)
    raise
