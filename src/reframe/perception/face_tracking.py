"""Face tracking.

`SimpleIoUTracker` is a dependency-free greedy tracker (fine for talking-head
content and for tests). On Kaggle, `stage1_perception` should use
SCRFD/RetinaFace + ByteTrack and feed results into the same FaceTrack type.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import FaceTrack


class FaceTracker(ABC):
    @abstractmethod
    def track(self, detections_by_frame: list[list[tuple[float, float, float, float]]]) -> list[FaceTrack]:
        """detections_by_frame[f] = list of (x1, y1, x2, y2) boxes on frame f."""


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


class SimpleIoUTracker(FaceTracker):
    def __init__(self, iou_threshold: float = 0.3, max_gap: int = 15):
        self.iou_threshold = iou_threshold
        self.max_gap = max_gap

    def track(
        self, detections_by_frame: list[list[tuple[float, float, float, float]]]
    ) -> list[FaceTrack]:
        tracks: list[FaceTrack] = []
        next_id = 0
        for f, dets in enumerate(detections_by_frame):
            unmatched = list(range(len(tracks)))
            for det in dets:
                best_tid, best_iou = -1, self.iou_threshold
                for tid in unmatched:
                    t = tracks[tid]
                    last = t.boxes.get(t.end)
                    if last is None:
                        continue
                    i = _iou(last, det)
                    if i >= best_iou:
                        best_tid, best_iou = tid, i
                if best_tid >= 0:
                    tracks[best_tid].boxes[f] = det
                    unmatched.remove(best_tid)
                else:
                    tracks.append(FaceTrack(track_id=next_id, boxes={f: det}))
                    unmatched.append(len(tracks) - 1)
                    next_id += 1
        return [t for t in tracks if t.boxes]
