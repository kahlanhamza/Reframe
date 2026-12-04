"""RetargetVid benchmark adapter (real upstream schema).

RetargetVid (Apostolidis & Mezaris, IEEE ICIP 2021) ships human-annotated
crop windows for 200 16:9 videos (DHF1K train 001-100, val 601-700),
annotated by 6 subjects, at extreme target ratios 1:3 and 3:1.

Upstream layout (https://github.com/bmezaris/RetargetVid), cloned into
`data/RetargetVid`:

    annotations/annotator_{1..6}.zip           (or extracted dirs)
        annotator_{i}/$vid$_$ar$.txt           one line per frame:
                                               "x1,y1,x2,y2" (zero-based ints)
    results/$run$/$vid$_$ar$.txt               method results, same format
                                               (e.g. run=smartvidcrop)

Evaluation protocol (mirrors retargetvid_eval.py): per-frame IoU with the
+1 pixel-box convention, negative coords clamped to 0, frames indexed from
the annotator files, averaged over frames then videos then annotators.
Published reference for the shipped `smartvidcrop` run (ICIP settings):
49.9% mean IoU at 1:3, 71.4% at 3:1.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

VIDEO_IDS = list(range(1, 101)) + list(range(601, 701))
ASPECT_RATIOS = ("1-3", "3-1")
N_ANNOTATORS = 6


def iou_paper_convention(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Frame-wise IoU exactly as retargetvid_eval.py computes it.

    a, b: (N, 4) arrays of x1, y1, x2, y2 (integer-valued). Uses the +1
    pixel-count convention so results are directly comparable to the paper.
    """
    a = np.maximum(np.asarray(a, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(b, dtype=np.float64), 0.0)
    xa = np.maximum(a[:, 0], b[:, 0])
    ya = np.maximum(a[:, 1], b[:, 1])
    xb = np.minimum(a[:, 2], b[:, 2])
    yb = np.minimum(a[:, 3], b[:, 3])
    inter = np.maximum(0.0, xb - xa + 1) * np.maximum(0.0, yb - ya + 1)
    area_a = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    area_b = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    return inter / (area_a + area_b - inter)


def _read_boxes(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()
    rows = []
    for line in lines:
        c = line.split(",")
        if len(c) != 4:
            raise ValueError(f"{path}: expected 'x1,y1,x2,y2', got: {line!r}")
        rows.append([int(c[0]), int(c[1]), int(c[2]), int(c[3])])
    if not rows:
        raise ValueError(f"{path}: no crop windows found")
    return np.asarray(rows, dtype=np.float64)


class RetargetVidLoader:
    """Loads RetargetVid ground truth and result files from a repo checkout."""

    def __init__(self, repo_dir: Path | str):
        self.repo_dir = Path(repo_dir)
        self.annotations_dir = self.repo_dir / "annotations"
        if not self.annotations_dir.is_dir():
            raise FileNotFoundError(
                f"RetargetVid repo not found at {self.repo_dir}. Clone it: "
                "git clone https://github.com/bmezaris/RetargetVid "
                f"{self.repo_dir}"
            )
        self._ensure_annotations_extracted()

    def _ensure_annotations_extracted(self) -> None:
        for i in range(1, N_ANNOTATORS + 1):
            out_dir = self.annotations_dir / f"annotator_{i}"
            if out_dir.is_dir():
                continue
            zf = self.annotations_dir / f"annotator_{i}.zip"
            if not zf.is_file():
                raise FileNotFoundError(
                    f"missing both annotations/annotator_{i}/ dir and zip; "
                    "re-clone the RetargetVid repo"
                )
            with zipfile.ZipFile(zf) as z:
                z.extractall(self.annotations_dir)

    def list_runs(self) -> list[str]:
        results = self.repo_dir / "results"
        return sorted(p.name for p in results.iterdir() if p.is_dir())

    def gt_path(self, video_id: int, ar: str, annotator: int) -> Path:
        return self.annotations_dir / f"annotator_{annotator}" / f"{video_id:03d}_{ar}.txt"

    def result_path(self, run: str, video_id: int, ar: str) -> Path:
        return self.repo_dir / "results" / run / f"{video_id:03d}_{ar}.txt"

    def load_gt_all(self, video_id: int, ar: str) -> list[np.ndarray]:
        return [_read_boxes(self.gt_path(video_id, ar, i)) for i in range(1, N_ANNOTATORS + 1)]

    def load_result(self, run: str, video_id: int, ar: str) -> np.ndarray | None:
        path = self.result_path(run, video_id, ar)
        return _read_boxes(path) if path.is_file() else None

    def score_run(self, run: str, ar: str) -> dict:
        """Score one method run against all 6 annotators (per protocol)."""
        per_annotator = [[] for _ in range(N_ANNOTATORS)]
        n_videos = n_missing = n_frame_mismatch = 0
        for vid in VIDEO_IDS:
            pred = self.load_result(run, vid, ar)
            if pred is None:
                n_missing += 1
                continue
            gts = self.load_gt_all(vid, ar)
            if abs(len(gts[0]) - len(pred)) > 1:
                n_frame_mismatch += 1
            n_frames = min(len(pred), len(gts[0]))
            n_videos += 1
            for i, gt in enumerate(gts):
                ious = iou_paper_convention(pred[:n_frames], gt[:n_frames])
                per_annotator[i].append(float(ious.mean()))
        mean_per_annotator = [float(np.mean(v)) if v else float("nan") for v in per_annotator]
        overall = float(np.mean(mean_per_annotator))
        return {
            "run": run,
            "ar": ar,
            "mean_iou": overall,
            "per_annotator": mean_per_annotator,
            "n_videos": n_videos,
            "n_missing": n_missing,
            "n_frame_mismatch": n_frame_mismatch,
        }
