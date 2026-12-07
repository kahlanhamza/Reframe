"""Multi-speaker 9:16 layout planning.

Decides, per time segment, how to present the speakers on a vertical canvas:

- ``solo``: active-speaker auto-crop, full screen (existing planner output).
- ``duo``: both speakers in ONE full-screen 9:16 crop (two-shot, for people
  seated side by side -- the producer-grade choice when it fits).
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
    mode: str  # "solo" | "duo" | "stack" | "pip"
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
    # Tracks whose median box width is below this fraction of the frame width
    # are never layout candidates (false positives on photos/statues, inset
    # graphics): upscaling them produces mush.
    min_track_width_frac: float = 0.035
    # Two tracks whose boxes overlap more than this mean IoU over a block are
    # the SAME person (identity switch after a cut), never two speakers.
    max_same_person_iou: float = 0.3
    # Horizontal padding around the combined two-shot box (fraction of the
    # union width) when testing whether a duo crop fits.
    duo_pad: float = 0.5
    # Preferred face height inside a duo crop (fraction of crop height).
    duo_face_frac: float = 0.5
    # A NEW mode must win this many consecutive blocks before the layout
    # switches (hysteresis): prevents pip->solo->stack->pip flapping when a
    # speaker's score mass hovers around the decision thresholds.
    mode_switch_blocks: int = 2


def _track_width_frac(track: object, n: int, frame_width: int) -> float:
    """Median box width as a fraction of the frame width (0 if never present)."""
    arr = track.boxes_array(n)
    present = ~np.isnan(arr).any(axis=1)
    if not present.any():
        return 0.0
    widths = arr[present][:, 2] - arr[present][:, 0]
    return float(np.median(widths)) / max(float(frame_width), 1.0)


def _pair_iou(
    t_a: object, t_b: object, n: int, start: int, end: int
) -> float:
    """Mean IoU between two tracks over [start, end); 0 if never co-present."""
    a = t_a.boxes_array(n)[start:end]
    b = t_b.boxes_array(n)[start:end]
    ok = (~np.isnan(a).any(axis=1)) & (~np.isnan(b).any(axis=1))
    if not ok.any():
        return 0.0
    ax1, ay1, ax2, ay2 = a[ok, 0], a[ok, 1], a[ok, 2], a[ok, 3]
    bx1, by1, bx2, by2 = b[ok, 0], b[ok, 1], b[ok, 2], b[ok, 3]
    ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
    ix2, iy2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    union = np.maximum(union, 1e-6)
    return float((inter / union).mean())


def _duo_fits(
    track_a: object, track_b: object, n: int, start: int, end: int,
    frame_w: int, frame_h: int, cfg: LayoutConfig,
) -> bool:
    """True when both speakers fit inside one 9:16 two-shot crop.

    The union of the two faces (plus padding) defines the crop width; the
    resulting crop height must stay inside the frame, and the union width
    must not exceed the frame width (people too far apart can never share
    a vertical crop)."""
    a = track_a.boxes_array(n)[start:end]
    b = track_b.boxes_array(n)[start:end]
    ok = (~np.isnan(a).any(axis=1)) & (~np.isnan(b).any(axis=1))
    if not ok.any():
        return False
    ux1 = np.minimum(a[ok, 0], b[ok, 0])
    uy1 = np.minimum(a[ok, 1], b[ok, 1])
    ux2 = np.maximum(a[ok, 2], b[ok, 2])
    uy2 = np.maximum(a[ok, 3], b[ok, 3])
    union_w = float(np.median(ux2 - ux1))
    union_h = float(np.median(uy2 - uy1))
    needed_w = union_w * (1.0 + cfg.duo_pad)
    if needed_w > frame_w:
        return False
    # crop height from width, but never tighter than face_target coverage
    crop_h = max(needed_w / (9.0 / 16.0), union_h / cfg.duo_face_frac)
    return crop_h <= frame_h * 0.98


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

    # Reject tiny detections (photos, statues, inset graphics) up front:
    # they must never drive or co-star in a layout.
    eligible = {
        t.track_id
        for t in perception.tracks
        if _track_width_frac(t, n, perception.width) >= cfg.min_track_width_frac
    }

    block_decisions: list[LayoutSegment] = []
    for start in range(0, n, cfg.block_frames):
        end = min(start + cfg.block_frames, n)
        stats = {
            tid: v
            for tid, v in _block_stats(perception, start, end).items()
            if tid in eligible
        }
        if not stats:
            block_decisions.append(LayoutSegment(start, end, "solo", []))
            continue
        ranked = sorted(stats.items(), key=lambda kv: kv[1][0], reverse=True)
        (tid1, (s1, p1)), rest = ranked[0], ranked[1:]

        if s1 < cfg.min_primary_score:
            block_decisions.append(LayoutSegment(start, end, "solo", []))
            continue

        # Secondary must be genuinely present AND a different person: after a
        # shot cut the tracker may re-assign the same face a new ID, so two
        # heavily-overlapping boxes are one speaker duplicated, not a pair.
        track_by_id = {t.track_id: t for t in perception.tracks}
        second = None
        for tid, (s2, p2) in rest:
            if p2 < cfg.min_presence:
                continue
            if _pair_iou(
                track_by_id[tid1], track_by_id[tid], n, start, end
            ) > cfg.max_same_person_iou:
                continue
            second = (tid, s2)
            break

        if second is not None and _duo_fits(
            track_by_id[tid1], track_by_id[second[0]], n, start, end,
            perception.width, perception.height, cfg,
        ):
            # Two people seated side by side: keep BOTH in one full-screen
            # two-shot instead of splitting bands or shrinking a card.
            block_decisions.append(
                LayoutSegment(start, end, "duo", [tid1, second[0]])
            )
        elif second is not None and second[1] >= max(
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

    # Mode hysteresis: a NEW non-solo mode must win `mode_switch_blocks`
    # consecutive blocks before we switch (pip<->stack<->duo flapping).
    # solo is the safe default and commits immediately; within solo, an
    # empty-solo block (score dip) extends the speaker's segment instead of
    # ending it, and track handoffs still split segments (a speaker change
    # is a real event, not a flap).
    stabilized: list[LayoutSegment] = []
    pending_mode: str | None = None
    pending_count = 0

    def _commit(seg: LayoutSegment) -> None:
        stabilized.append(LayoutSegment(seg.start, seg.end, seg.mode,
                                        list(seg.tracks)))

    for seg in block_decisions:
        cur = stabilized[-1] if stabilized else None
        # 1) Same mode as the current visual: extend; split only on a real
        #    track handoff; score dips keep following the speaker.
        if cur is not None and seg.mode == cur.mode:
            if seg.tracks == cur.tracks:
                cur.end = seg.end
            elif seg.mode == "solo" and (not seg.tracks or not cur.tracks):
                cur.end = seg.end
                if not cur.tracks and seg.tracks:
                    cur.tracks = list(seg.tracks)
            else:
                _commit(seg)
            pending_mode, pending_count = None, 0
            continue
        # 2) Different mode: solo commits immediately (safe default);
        #    others must win mode_switch_blocks consecutive blocks.
        if seg.mode == "solo":
            _commit(seg)
            pending_mode, pending_count = None, 0
            continue
        if seg.mode == pending_mode:
            pending_count += 1
        else:
            pending_mode, pending_count = seg.mode, 1
        if pending_count >= cfg.mode_switch_blocks:
            _commit(seg)
            pending_mode, pending_count = None, 0
        else:
            # Hold the current visual for this block.
            if cur is None:
                stabilized.append(LayoutSegment(seg.start, seg.end, "solo", []))
            else:
                cur.end = seg.end
    block_decisions = stabilized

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
