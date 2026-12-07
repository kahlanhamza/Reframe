"""RetargetVid leaderboard: score result runs against human annotations.

Usage (from repo root, RetargetVid cloned to data/RetargetVid):
    PYTHONPATH=src python3 scripts/eval_retargetvid.py [--gen-center-crop]

Generates a static center-crop baseline run if --gen-center-crop is given,
then scores every run under data/RetargetVid/results/ and writes
leaderboard.csv (run, ar, mean_iou, n_videos, notes).

Validated: the shipped `smartvidcrop` run reproduces the paper's published
numbers exactly (49.9% at 1:3, 71.4% at 3:1, ICIP settings).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from reframe.eval.retargetvid import (  # noqa: E402
    ASPECT_RATIOS,
    VIDEO_IDS,
    RetargetVidLoader,
)

FRAME_W, FRAME_H = 640, 360  # DHF1K resolution, verified from annotation bounds


def crop_size(ar: str) -> tuple[int, int]:
    if ar == "1-3":
        return int(round(FRAME_H / 3)), FRAME_H
    if ar == "3-1":
        return FRAME_W, int(round(FRAME_W / 3))
    raise ValueError(f"unknown aspect ratio: {ar}")


def gen_center_crop(loader: RetargetVidLoader, run: str = "center-crop") -> int:
    n = 0
    for ar in ASPECT_RATIOS:
        w, h = crop_size(ar)
        x1 = (FRAME_W - w) // 2
        y1 = (FRAME_H - h) // 2
        out_dir = loader.repo_dir / "results" / run
        out_dir.mkdir(parents=True, exist_ok=True)
        for vid in VIDEO_IDS:
            n_frames = len(loader.load_gt_all(vid, ar)[0])
            lines = [f"{x1},{y1},{x1 + w},{y1 + h}"] * n_frames
            (out_dir / f"{vid:03d}_{ar}.txt").write_text("\n".join(lines) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="data/RetargetVid")
    ap.add_argument("--gen-center-crop", action="store_true")
    ap.add_argument("--out", default="leaderboard.csv")
    args = ap.parse_args()

    loader = RetargetVidLoader(args.repo)
    if args.gen_center_crop:
        n = gen_center_crop(loader)
        print(f"generated center-crop run: {n} files")

    rows = []
    for run in loader.list_runs():
        for ar in ASPECT_RATIOS:
            s = loader.score_run(run, ar)
            note = "published ICIP settings (reference)" if run == "smartvidcrop" else ""
            rows.append([run, ar, f"{s['mean_iou']:.4f}", s["n_videos"], note])
            print(f"{run:24s} {ar}: {s['mean_iou']*100:5.1f}%  (videos={s['n_videos']})")

    rows.sort(key=lambda r: (r[1], -float(r[2])))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "ar", "mean_iou", "n_videos", "notes"])
        w.writerows(rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
