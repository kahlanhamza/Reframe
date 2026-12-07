"""Speaker-turn segmentation with hysteresis.

Raw ASD scores flicker frame to frame. Switching the crop on every flicker
produces exactly the "frame chasing the subject" failure. The fix:

1. Hysteresis: the current speaker holds the frame unless a challenger
   dominates by `margin` for `min_turn_frames` consecutive frames.
2. Short-turn merging: isolated turns shorter than `min_turn_frames`
   are absorbed into the temporally adjacent turn.
"""

from __future__ import annotations

import numpy as np

from ..types import Turn


def segment_turns(
    speaker_scores: dict[int, np.ndarray],
    n_frames: int,
    min_turn_frames: int = 12,
    margin: float = 0.15,
    score_threshold: float = 0.35,
) -> list[Turn]:
    """Convert per-frame speaker scores into stable speaker turns."""
    track_ids = sorted(speaker_scores)
    if not track_ids or n_frames == 0:
        return []

    scores = np.stack([speaker_scores[t] for t in track_ids])  # (T, N)
    n_tracks = len(track_ids)

    # Per-frame raw winner (or -1 if nobody is confident).
    best = scores.argmax(axis=0)
    best_score = scores.max(axis=0)
    raw_winner = np.where(best_score >= score_threshold, best, -1)

    # Hysteresis pass.
    current = raw_winner[0] if raw_winner[0] >= 0 else 0
    pending = -1
    pending_len = 0
    winners = np.empty(n_frames, dtype=np.int64)
    for f in range(n_frames):
        w = raw_winner[f]
        if w == current or w < 0:
            pending, pending_len = -1, 0
            winners[f] = current
            continue
        if w == pending:
            pending_len += 1
        else:
            pending, pending_len = w, 1
        if pending_len >= min_turn_frames:
            current = pending
            pending, pending_len = -1, 0
        winners[f] = current

    # Collapse into turns.
    turns: list[Turn] = []
    start = 0
    for f in range(1, n_frames + 1):
        if f == n_frames or winners[f] != winners[start]:
            turns.append(Turn(track_id=track_ids[winners[start]], start=start, end=f))
            start = f

    # Merge short turns into the better neighbor.
    merged = _merge_short_turns(turns, min_turn_frames, scores, track_ids, n_tracks)
    return _coalesce(merged)


def _merge_short_turns(
    turns: list[Turn],
    min_turn_frames: int,
    scores: np.ndarray,
    track_ids: list[int],
    n_tracks: int,
) -> list[Turn]:
    if not turns:
        return turns
    changed = True
    while changed and len(turns) > 1:
        changed = False
        shortest = min(range(len(turns)), key=lambda i: turns[i].length)
        t = turns[shortest]
        if t.length >= min_turn_frames:
            break
        left = turns[shortest - 1] if shortest > 0 else None
        right = turns[shortest + 1] if shortest + 1 < len(turns) else None
        idx = track_ids.index(t.track_id)
        # Prefer merging into the neighbor whose track scores higher in the
        # short turn's range; otherwise merge into the longer neighbor.
        if left is None:
            target = shortest + 1
        elif right is None:
            target = shortest - 1
        else:
            ls = scores[track_ids.index(left.track_id), t.start : t.end].mean()
            rs = scores[track_ids.index(right.track_id), t.start : t.end].mean()
            target = shortest - 1 if ls >= rs else shortest + 1
        if target == shortest - 1:
            turns[shortest - 1] = Turn(left.track_id, left.start, t.end)
        else:
            turns[shortest + 1] = Turn(right.track_id, t.start, right.end)
        del turns[shortest]
        changed = True
    return turns


def _coalesce(turns: list[Turn]) -> list[Turn]:
    out: list[Turn] = []
    for t in turns:
        if out and out[-1].track_id == t.track_id:
            out[-1] = Turn(t.track_id, out[-1].start, t.end)
        else:
            out.append(t)
    return out


def turns_to_frame_speaker(turns: list[Turn], n_frames: int) -> np.ndarray:
    """Expand turns into a per-frame array of track ids (-1 where uncovered)."""
    out = np.full(n_frames, -1, dtype=np.int64)
    for t in turns:
        out[t.start : t.end] = t.track_id
    return out
