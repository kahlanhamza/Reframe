"""Multi-speaker 9:16 layout planning.

Decides, per time segment, how to present the speakers on a vertical canvas:

- ``solo``: active-speaker auto-crop, full screen (existing planner output).
- ``stack``: two stacked bands, one per speaker (remote-interview / debate
  style, for cross-talk or rapid turn-taking).
- ``pip``: primary speaker full-screen with the secondary speaker as a small
  floating card (reaction shot).

The decisions are block-based from the speaker scores, merged with a minimum
segment length so the layout does not flap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..types import VideoPerception


@dataclass
class LayoutSegment:
    """Half-open frame range [start, end) rendered with one layout."""
    start: int
    end: int
    mode: str  # "solo" | "stack" | "pip"
    tracks: list[int] = field(default_factory=list)  # tracks[0] is primary


@dataclass
class LayoutConfig:
    # Decision block length in frames (2s at 25fps).
    block_frames: int = 50
    # Shortest allowed layout segment in frames (3s at 25fps).
    min_segment_frames: int = 75
    # Secondary speaker's speech mass (relative to the primary's) that
    # triggers a stacked split.
    stack_second_ratio: float = 0.35
    # Secondary speech mass floor for a stack (below this it stays solo).
    stack_min_score: float = 0.15
    # Secondary speech mass ratio that triggers picture-in-picture (below the
    # stack threshold: the second person reacts but does not converse).
    pip_second_ratio: float = 0.12
    # Secondary must be visible at least this fraction of the block.
    min_presence: float = 0.6
    # Primary speech-mass floor; below it the block falls back to solo with
    # no speaker (center crop downstream).
    min_primary_score: float = 0.05


def _block_stats(
    perception: VideoPerception, start: int, end: int
) -> dict[int, tuple[float, float]]:
    """track_id -> (mean speaker score, presence fraction) over the block."""
    n = perception.n_frames
    stats: dict[int, tuple[float, float]] = {}
    for t in perception.tracks:
        arr = t.boxes_array(n)[start:end]
        present = (~np.isnan(arr).any(axis=1)).astype(np.float64)
        s = perception.speaker_scores.get(t.track_id)
        if s is None or len(s) == 0:
            score = 0.0
        else:
            score = float(np.mean(s[start:end]))
        stats[t.track_id] = (score, float(present.mean()))
    return stats


def plan_layout(
    perception: VideoPerception, cfg: LayoutConfig | None = None
) -> list[LayoutSegment]:
    cfg = cfg or LayoutConfig()
    n = perception.n_frames
    if n == 0 or not perception.tracks:
        return [LayoutSegment(0, max(n, 0), "solo", [])] if n else []

    block_decisions: list[LayoutSegment] = []
    for start in range(0, n, cfg.block_frames):
        end = min(start + cfg.block_frames, n)
        stats = _block_stats(perception, start, end)
        ranked = sorted(stats.items(), key=lambda kv: kv[1][0], reverse=True)
        (tid1, (s1, p1)), rest = ranked[0], ranked[1:]

        if s1 < cfg.min_primary_score:
            block_decisions.append(LayoutSegment(start, end, "solo", []))
            continue

        second = None
        for tid, (s2, p2) in rest:
            if p2 >= cfg.min_presence:
                second = (tid, s2)
                break

        if second is not None and second[1] >= max(
            cfg.stack_min_score, cfg.stack_second_ratio * s1
        ):
            block_decisions.append(
                LayoutSegment(start, end, "stack", [tid1, second[0]])
            )
        elif second is not None and second[1] >= cfg.pip_second_ratio * s1:
            block_decisions.append(
                LayoutSegment(start, end, "pip", [tid1, second[0]])
            )
        else:
            block_decisions.append(LayoutSegment(start, end, "solo", [tid1]))

    merged: list[LayoutSegment] = []
    for seg in block_decisions:
        if (
            merged
            and merged[-1].mode == seg.mode
            and merged[-1].tracks == seg.tracks
        ):
            merged[-1].end = seg.end
        else:
            merged.append(seg)

    # Absorb too-short segments into their predecessor (or successor for the
    # first one) so the layout holds for at least min_segment_frames.
    stable: list[LayoutSegment] = []
    for seg in merged:
        if seg.end - seg.start >= cfg.min_segment_frames or not stable:
            stable.append(seg)
            continue
        prev = stable[-1]
        if seg.end >= n or (seg.end - seg.start) * 2 < prev.end - prev.start:
            prev.end = seg.end
        else:
            stable.append(seg)
    if len(stable) > 1 and stable[0].end - stable[0].start < cfg.min_segment_frames:
        stable[1].start = 0
        stable.pop(0)
    return stable
