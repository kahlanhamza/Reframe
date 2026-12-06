# %% [markdown]
# # Stage 4 — Render + score (GPU for encoding, CPU for metrics)
#
# Renders the planned crops to vertical mp4s and scores them against
# human-annotated ground truth (RetargetVid or your own keyframe annotations),
# emitting the leaderboard.

# %% (cell 1)
# Datasets auto-unzip and mount at /kaggle/input/datasets/<user>/<slug>/.
import subprocess, sys, time
from pathlib import Path

import numpy as np

def load_engine(slug="reframe-engine", retries=12, wait=15):
    for _ in range(retries):
        hits = list(Path("/kaggle/input/datasets").glob(f"*/{slug}/src"))
        if hits:
            sys.path.insert(0, str(hits[0]))
            import reframe
            print("engine code loaded from", hits[0])
            return
        print("dataset not mounted yet, retrying in %ds..." % wait)
        time.sleep(wait)
    raise RuntimeError(f"{slug} dataset not found in /kaggle/input/datasets")

load_engine()

def input_dir(slug):
    hits = list(Path("/kaggle/input/datasets").glob(f"*/{slug}"))
    if not hits:
        raise RuntimeError(f"input dataset {slug} not found in /kaggle/input/datasets")
    return hits[0]

CLIPS_DIR = input_dir("eval-clips")
PATHS_DIR = input_dir("stage3-paths")
GT_DIR = input_dir("eval-ground-truth")   # (N,4) crop boxes per clip, npz
RENDER_DIR = Path("/kaggle/working/stage4_renders")
RENDER_DIR.mkdir(parents=True, exist_ok=True)

# %% (cell 2) — chunked ffmpeg render: quantized windows, even dims.
from reframe.render.crop_renderer import windows_to_crop_exprs

def render(video_path: Path, frames: np.ndarray, out_path: Path):
    exprs = windows_to_crop_exprs(frames)
    # One ffmpeg pass per contiguous run of identical (w, h); crop position
    # varies via per-frame 'crop' filter expressions compiled to a sendcmd file.
    sendcmd = out_path.with_suffix(".sendcmd")
    lines = []
    for i, (x, y, w, h) in enumerate(exprs):
        lines.append(f"{i} crop x {x};")
        lines.append(f"{i} crop y {y};")
    sendcmd.write_text("\n".join(lines))
    first_w, first_h = exprs[0][2], exprs[0][3]
    vf = (
        f"sendcmd=f='{sendcmd}',"
        f"crop=w={first_w}:h={first_h}:x='crop_x':y='crop_y',"
        f"scale={first_w}:{first_h}"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-vf", vf,
         "-c:v", "libx264", "-preset", "fast", "-crf", "20",
         "-c:a", "copy", str(out_path)],
        check=True, capture_output=True,
    )
    return out_path

# %% (cell 3) — render all
for npz in sorted(PATHS_DIR.glob("*.npz")):
    videos = list(CLIPS_DIR.glob(f"**/{npz.stem}.mp4"))
    if not videos:
        continue
    from reframe.types import load_crop_path
    crop = load_crop_path(npz)
    out = RENDER_DIR / f"{npz.stem}.mp4"
    if not out.exists():
        render(videos[0], crop.frames, out)
        print("rendered", npz.stem)

# %% (cell 4) — score against ground truth
from reframe.types import load_perception, load_crop_path
from reframe.eval.metrics import summarize, path_jitter

rows = []
for npz in sorted(PATHS_DIR.glob("*.npz")):
    gt_file = GT_DIR / npz.name
    if not gt_file.exists():
        continue
    pred = load_crop_path(npz).frames
    gt = load_crop_path(gt_file).frames
    subject = gt  # GT windows bound the intended subject region
    scores = summarize(pred, gt, subject)
    rows.append({"video_id": npz.stem, **scores})

import csv
out_csv = Path("/kaggle/working/leaderboard.csv")
with out_csv.open("w", newline="") as fh:
    if rows:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if rows:
    for k in rows[0]:
        if k != "video_id":
            print(f"{k}: {np.mean([r[k] for r in rows]):.4f}")
print("leaderboard ->", out_csv)
