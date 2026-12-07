"""One-command reframing: video in, finished 9:16 short with audio out.

    python -m reframe.cli input.mp4 -o vertical.mp4

Pipeline: load (or compute) perception -> LoCoNet layout decisions ->
sub-pixel 9:16 render -> mux the original audio back in.

The perception cache makes iteration instant: the expensive detection/ASD
stages run once (Kaggle or locally); every re-render after that is CPU-only
and takes seconds.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ff = shutil.which("ffmpeg")
        if ff:
            return ff
        raise SystemExit(
            "ffmpeg not found: `pip install imageio-ffmpeg` or install ffmpeg"
        )


def mux_audio(silent_video: Path, source_video: Path, out: Path) -> Path:
    """Copy the rendered video stream and the source's audio into `out`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg(), "-y", "-loglevel", "error",
        "-i", str(silent_video), "-i", str(source_video),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart", str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"audio mux failed: {r.stderr[-400:]}")
    return out


def compute_perception(video: Path, out_npz: Path) -> "object":
    """Full stage-1+2 (needs insightface + onnxruntime + LoCoNet weights)."""
    import cv2  # noqa: F401
    import numpy as np

    from .perception.face_tracking import SimpleIoUTracker
    from .types import Shot, VideoPerception, save_perception

    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    cap = cv2.VideoCapture(str(video))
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
    perc = VideoPerception(video_id=video.stem, fps=fps, width=W, height=H,
                           n_frames=len(dets), shots=[Shot(0, len(dets))],
                           tracks=tracks)

    # Active-speaker scores: LoCoNet if available, else largest-face prior.
    try:
        from .perception.loconet_asd import LoCoNetASD

        repo = Path("/tmp/LoCoNet_ASD")
        ckpt = Path("/tmp/pytorch_model.bin")
        if not (repo / "model" / "loconet_encoder.py").is_file():
            subprocess.run(["git", "clone", "--depth", "1",
                            "https://github.com/SJTUwxz/LoCoNet_ASD", str(repo)],
                           check=True, capture_output=True)
        if not ckpt.is_file():
            import urllib.request

            urllib.request.urlretrieve(
                "https://huggingface.co/Superxixixi/LoCoNet_ASD/resolve/main/pytorch_model.bin",
                ckpt)
        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        sc = LoCoNetASD(repo, ckpt, device=device).score_video(video, perc)
        perc.speaker_scores = sc
    except Exception as e:
        print(f"[reframe] LoCoNet unavailable ({e}); falling back to "
              f"largest-face scoring", file=sys.stderr)
        from .perception.speaker_scoring import LargestFaceScorer

        perc.speaker_scores = LargestFaceScorer().score(perc)

    save_perception(perc, out_npz)
    return perc


def reframe(
    video: Path,
    out: Path,
    perception_npz: Path | None = None,
    out_w: int = 1080,
    out_h: int = 1920,
) -> Path:
    from .decision.layout_planner import LayoutConfig, plan_layout
    from .render.layout_renderer import LayoutRenderConfig, render_layout
    from .types import load_perception

    if perception_npz is None:
        perception_npz = out.parent / f"{video.stem}_perception.npz"
    if perception_npz.is_file():
        print(f"[reframe] perception cache: {perception_npz}")
        perc = load_perception(perception_npz)
    else:
        print("[reframe] computing perception (detection + ASD) ...")
        perc = compute_perception(video, perception_npz)
        print(f"[reframe] cached to {perception_npz}")

    segs = plan_layout(perc, LayoutConfig())
    for s in segs:
        print(f"[reframe]   {s.start / perc.fps:6.1f}-{s.end / perc.fps:6.1f}s "
              f"{s.mode} {s.tracks}")

    silent = out.parent / f"{out.stem}_silent.mp4"
    render_layout(video, perc, segs, silent, fps=perc.fps,
                  cfg=LayoutRenderConfig(out_w=out_w, out_h=out_h))
    final = mux_audio(silent, video, out)
    silent.unlink(missing_ok=True)
    return final


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="reframe", description="Reframe a video to 9:16 with active-speaker layouts.")
    ap.add_argument("input", type=Path, help="source video (mp4/mkv/avi)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="output vertical mp4")
    ap.add_argument("--perception", type=Path, default=None,
                    help="perception cache npz (computed and cached if missing)")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    args = ap.parse_args(argv)
    final = reframe(args.input, args.out, args.perception, args.width, args.height)
    print(f"[reframe] done: {final}")


if __name__ == "__main__":
    main()
