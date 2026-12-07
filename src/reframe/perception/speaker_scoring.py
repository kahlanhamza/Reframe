"""Active-speaker scoring.

`SpeakerScorer` is the interface the stage-2 Kaggle notebook implements with a
real audio-visual model (TalkNet / LoCoNet class). `LargestFaceScorer` is the
no-audio baseline used to run the pipeline end-to-end before model
integration: it assumes the largest visible face is speaking.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import VideoPerception


class SpeakerScorer(ABC):
    @abstractmethod
    def score(self, perception: VideoPerception) -> dict[int, np.ndarray]:
        """track_id -> per-frame score in [0, 1]."""


class LargestFaceScorer(SpeakerScorer):
    """Baseline: score = normalized face area. Only the argmax matters."""

    def score(self, perception: VideoPerception) -> dict[int, np.ndarray]:
        n = perception.n_frames
        scores: dict[int, np.ndarray] = {}
        areas = np.zeros((len(perception.tracks), n), dtype=np.float64)
        for i, t in enumerate(perception.tracks):
            arr = t.boxes_array(n)
            with np.errstate(invalid="ignore"):
                areas[i] = np.where(np.isnan(arr).any(axis=1), 0.0, (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1]))
            scores[t.track_id] = np.zeros(n)
        for f in range(n):
            col = areas[:, f]
            if col.sum() <= 0:
                continue
            w = col / max(col.max(), 1e-9)
            for i, t in enumerate(perception.tracks):
                if col[i] > 0:
                    scores[t.track_id][f] = float(w[i])
        return scores
