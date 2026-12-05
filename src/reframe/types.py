"""Core data types for the reframe engine.

Conventions:
- Boxes are (x1, y1, x2, y2) in absolute pixel coordinates of the source frame.
- Frame indices are 0-based integers, dense over the whole video.
- Speaker scores are float in [0, 1] per frame per face track.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Box = tuple[float, float, float, float]


@dataclass
class FaceTrack:
    """One identity tracked across a contiguous frame range."""

    track_id: int
    boxes: dict[int, Box] = field(default_factory=dict)

    def box(self, frame_idx: int) -> Box | None:
        return self.boxes.get(frame_idx)

    @property
    def start(self) -> int:
        return min(self.boxes)

    @property
    def end(self) -> int:
        return max(self.boxes)

    def boxes_array(self, n_frames: int) -> np.ndarray:
        """(n_frames, 4) array, NaN where the track has no box on a frame."""
        out = np.full((n_frames, 4), np.nan, dtype=np.float64)
        for f, (x1, y1, x2, y2) in self.boxes.items():
            if 0 <= f < n_frames:
                out[f] = (x1, y1, x2, y2)
        return out

    def overlaps(self, start: int, end: int) -> bool:
        """True if any of the track's frames fall inside [start, end)."""
        return self.start < end and self.end >= start


@dataclass
class Shot:
    """A half-open frame range [start, end) with no cut inside."""

    start: int
    end: int


@dataclass
class VideoPerception:
    """Everything stage-1/stage-2 (Kaggle GPU jobs) produce for one video.

    This is the cached intermediate the CPU decision layer iterates on.
    """

    video_id: str
    fps: float
    width: int
    height: int
    n_frames: int
    shots: list[Shot] = field(default_factory=list)
    tracks: list[FaceTrack] = field(default_factory=list)
    # track_id -> per-frame speaker score in [0, 1]
    speaker_scores: dict[int, np.ndarray] = field(default_factory=dict)

    def track(self, track_id: int) -> FaceTrack | None:
        for t in self.tracks:
            if t.track_id == track_id:
                return t
        return None


@dataclass
class Turn:
    """A half-open frame range [start, end) where one track is the active speaker."""

    track_id: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class CropPath:
    """Per-frame crop windows, (n_frames, 4) as x1, y1, x2, y2."""

    frames: np.ndarray
    target_w: int
    target_h: int

    def __len__(self) -> int:
        return len(self.frames)


# ---------------------------------------------------------------------------
# Persistence: compact npz caching designed for Kaggle Dataset round-trips.
# ---------------------------------------------------------------------------


def save_perception(p: VideoPerception, path: Path | str) -> None:
    path = Path(path)
    arrays: dict[str, np.ndarray] = {
        "meta": np.array(
            [p.video_id, p.fps, p.width, p.height, p.n_frames], dtype=object
        ),
        "shots": np.array([[s.start, s.end] for s in p.shots], dtype=np.int64).reshape(-1, 2),
    }
    track_ids = [t.track_id for t in p.tracks]
    arrays["track_ids"] = np.array(track_ids, dtype=np.int64)
    n = p.n_frames
    arrays["track_boxes"] = (
        np.stack([t.boxes_array(n) for t in p.tracks]) if p.tracks else np.zeros((0, n, 4))
    )
    arrays["score_track_ids"] = np.array(list(p.speaker_scores), dtype=np.int64)
    arrays["speaker_scores"] = (
        np.stack([p.speaker_scores[tid] for tid in p.speaker_scores])
        if p.speaker_scores
        else np.zeros((0, n))
    )
    np.savez_compressed(path, **arrays)


def load_perception(path: Path | str) -> VideoPerception:
    d = np.load(path, allow_pickle=True)
    vid, fps, w, h, n = d["meta"]
    p = VideoPerception(
        video_id=str(vid), fps=float(fps), width=int(w), height=int(h), n_frames=int(n)
    )
    p.shots = [Shot(int(a), int(b)) for a, b in d["shots"].reshape(-1, 2)]
    for i, tid in enumerate(d["track_ids"]):
        boxes = {
            int(f): tuple(float(v) for v in row)
            for f, row in enumerate(d["track_boxes"][i])
            if not np.isnan(row).any()
        }
        p.tracks.append(FaceTrack(track_id=int(tid), boxes=boxes))
    for i, tid in enumerate(d["score_track_ids"]):
        p.speaker_scores[int(tid)] = d["speaker_scores"][i]
    return p


def save_crop_path(c: CropPath, path: Path | str) -> None:
    np.savez_compressed(
        path, frames=c.frames.astype(np.float64), target=np.array([c.target_w, c.target_h])
    )


def load_crop_path(path: Path | str) -> CropPath:
    d = np.load(path)
    tw, th = d["target"]
    return CropPath(frames=d["frames"], target_w=int(tw), target_h=int(th))
