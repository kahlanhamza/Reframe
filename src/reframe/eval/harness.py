"""Evaluation harness: run the engine over a corpus, emit a leaderboard CSV.

Usage (after perception stages are cached as npz):
    python -m reframe.eval.harness --perception-dir data/stage2_asd \
        --gt-dir data/RetargetVid --out data/leaderboard.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..decision.path_planner import PathPlannerConfig, plan_crop_path
from ..types import load_perception, load_crop_path
from .metrics import summarize


def run(
    perception_dir: Path,
    gt_dir: Path,
    out_csv: Path,
    cfg: PathPlannerConfig | None = None,
) -> list[dict]:
    rows: list[dict] = []
    cfg = cfg or PathPlannerConfig()
    for npz in sorted(perception_dir.glob("*.npz")):
        perception = load_perception(npz)
        gt_file = gt_dir / f"{npz.stem}.npz"
        if not gt_file.exists():
            continue
        gt = load_crop_path(gt_file)
        pred = plan_crop_path(perception, cfg)
        # Evaluate with the GT window size for apples-to-apples IoU.
        pred_resized = _resize_windows(pred.frames, gt.frames.shape)
        subject = gt.frames  # GT windows bound the intended subject region
        scores = summarize(pred_resized, gt.frames, subject)
        rows.append({"video_id": npz.stem, **scores})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["video_id", *rows[0].keys()] if rows else ["video_id"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _resize_windows(pred: np.ndarray, out_shape) -> np.ndarray:
    """No-op placeholder: planner already emits same-size windows per frame."""
    return pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perception-dir", type=Path, required=True)
    ap.add_argument("--gt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/leaderboard.csv"))
    args = ap.parse_args()
    rows = run(args.perception_dir, args.gt_dir, args.out)
    if rows:
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "video_id"}
        print("== leaderboard ==")
        for k, v in agg.items():
            print(f"  {k}: {v:.4f}")
    print(f"wrote {args.out} ({len(rows)} videos)")


if __name__ == "__main__":
    main()
