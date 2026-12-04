"""RetargetVid benchmark adapter.

RetargetVid (Mezaris et al., IEEE ICIP 2021) ships human-annotated crop
windows for 16:9 videos retargeted to narrower ratios — the only public
dataset with dense per-frame human crops available at scaffold time.

The upstream repo layout (https://github.com/bmezaris/RetargetVid) contains
the SmartVidCrop implementation and the published crop-window results. This
adapter expects you to clone that repo into `data/RetargetVid` and reads the
crop-window files; the exact parser is intentionally strict and will raise
with a clear message if the layout differs, rather than silently mis-scoring.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..types import CropPath


@dataclass
class RetargetVidSample:
    video_id: str
    gt: CropPath
    video_path: Path | None = None


class RetargetVidLoader:
    """Loads ground-truth crop paths from a cloned RetargetVid checkout."""

    def __init__(self, repo_dir: Path | str):
        self.repo_dir = Path(repo_dir)
        if not self.repo_dir.exists():
            raise FileNotFoundError(
                f"RetargetVid repo not found at {self.repo_dir}. "
                "Clone it: git clone https://github.com/bmezaris/RetargetVid "
                f"{self.repo_dir}"
            )

    def list_samples(self) -> list[str]:
        crops_dir = self._crops_dir()
        return sorted(p.stem for p in crops_dir.glob("*.json"))

    def load(self, sample_id: str) -> RetargetVidSample:
        path = self._crops_dir() / f"{sample_id}.json"
        data = json.loads(path.read_text())
        frames = self._to_array(data)
        return RetargetVidSample(
            video_id=sample_id,
            gt=CropPath(frames=frames, target_w=int(frames[0, 2] - frames[0, 0]),
                       target_h=int(frames[0, 3] - frames[0, 1])),
        )

    def _crops_dir(self) -> Path:
        candidates = list(self.repo_dir.rglob("*.json"))
        if not candidates:
            raise FileNotFoundError(
                f"No crop-window JSON files found under {self.repo_dir}. "
                "Inspect the repo layout and adjust _crops_dir()."
            )
        return candidates[0].parent

    @staticmethod
    def _to_array(data) -> np.ndarray:
        """Convert a parsed crop file to an (N, 4) float array.

        Raises a descriptive error if the schema is not what we expect;
        do not silently guess — mis-read ground truth poisons the benchmark.
        """
        if isinstance(data, list) and data and isinstance(data[0], (list, tuple)) and len(data[0]) == 4:
            arr = np.asarray(data, dtype=np.float64)
            if np.isnan(arr).any() or (arr[:, 2:] <= arr[:, :2]).any():
                raise ValueError("Crop windows contain invalid boxes; check parser.")
            return arr
        raise ValueError(
            f"Unrecognized crop file schema: keys={list(data)[:8] if isinstance(data, dict) else type(data)}. "
            "Inspect the file and extend the parser."
        )
