"""Shot detection.

The interface is the contract used by the Kaggle GPU stage; the bundled
histogram detector is a dependency-free fallback (AutoFlip-style: compare a
frame's color histogram against a sliding window).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import Shot


class ShotDetector(ABC):
    @abstractmethod
    def detect(self, frames: np.ndarray, fps: float) -> list[Shot]:
        """frames: (N, H, W, C) uint8. Returns half-open [start, end) ranges."""


class HistogramShotDetector(ShotDetector):
    def __init__(self, threshold: float = 0.42, window: int = 8, min_shot_len: int = 12):
        self.threshold = threshold
        self.window = window
        self.min_shot_len = min_shot_len

    def detect(self, frames: np.ndarray, fps: float) -> list[Shot]:
        n = len(frames)
        if n == 0:
            return []
        hists = self._histograms(frames)
        cuts = [0]
        for f in range(1, n):
            lo = max(0, f - self.window)
            ref = hists[lo:f].mean(axis=0)
            d = 0.5 * float(np.abs(hists[f] - ref).sum())
            if d > self.threshold:
                if f - cuts[-1] >= self.min_shot_len:
                    cuts.append(f)
        cuts.append(n)
        return [Shot(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]

    @staticmethod
    def _histograms(frames: np.ndarray) -> np.ndarray:
        # 8x8x8 RGB histogram, L1-normalized, per frame.
        n = len(frames)
        idx = (
            frames[:, :, :, 0] >> 5) * 64 + (frames[:, :, :, 1] >> 5) * 8 + (
            frames[:, :, :, 2] >> 5
        )
        hists = np.zeros((n, 512), dtype=np.float64)
        for f in range(n):
            hists[f] = np.bincount(idx[f].ravel(), minlength=512)
        hists /= np.maximum(hists.sum(axis=1, keepdims=True), 1)
        return hists
