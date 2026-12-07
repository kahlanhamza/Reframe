"""Crop-path planner: turns + face boxes -> smoothed per-frame crop windows.

Pipeline per shot:
1. Desired window: size driven by the active speaker's face size (a subtle
   zoom toward small faces), center driven by the face position.
2. Smooth centers with EMA (reset allowed at shot boundaries).
3. Velocity + acceleration limits: the camera may never teleport mid-shot.
4. Clamp inside the source frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import CropPath, VideoPerception
from .smoothing import ema_with_resets, follow
from .turn_segmentation import segment_turns, turns_to_frame_speaker


@dataclass
class PathPlannerConfig:
    # Output aspect ratio as width / height (9:16 -> 0.5625).
    target_ratio: float = 9.0 / 16.0
    # Desired speaker face height as a fraction of the crop height.
    face_target_frac: float = 0.45
    # Never crop tighter than this fraction of the source frame height.
    min_crop_frac: float = 0.35
    # Never crop tighter than this many source pixels (upscale guard: the
    # renderer blows the crop up to the output height, so a 40px crop on a
    # 404p source becomes a 48x digital zoom). 0 disables the guard.
    min_crop_px: int = 0
    # Fraction of the crop height kept as headroom above the face top.
    headroom: float = 0.12
    # Camera dynamics, as fractions of frame dimensions per frame.
    smoothing_alpha: float = 0.12
    max_velocity: float = 0.035  # fraction of source width per frame
    max_accel: float = 0.004
    # Proportional gain of the follow controller (per frame).
    follow_kp: float = 0.10
    # Span the full short side of the frame (benchmark convention: 1:3 crops
    # are full-height 120x360, so only position is optimized). When False the
    # crop is zoomed to the speaker's face (production 9:16 behaviour).
    fill_short_side: bool = False
    # Trust the speaker only when the dominant track covers at least this
    # fraction of a shot's frames; otherwise the shot is center-cropped.
    # 0.0 disables the gate.
    min_dominant_coverage: float = 0.0
    # Center-crop shots with more than this many tracks (crowds: face chasing
    # hurts). 0 disables the gate.
    max_tracks_for_follow: int = 0
    # Hold a constant position per shot: the median center of the dominant
    # track, instead of chasing it frame by frame.
    static_dominant: bool = False
    # Blend target centers toward the frame center: 1.0 follows faces fully,
    # lower values regularize toward center (faces are biased anchors for
    # wide crops). 1.0 keeps the original behaviour.
    center_blend: float = 1.0


def _shot_masks(perception: VideoPerception) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Half-open shot ranges over [0, n_frames) plus a reset-mask."""
    n = perception.n_frames
    if perception.shots:
        spans = [(s.start, s.end) for s in perception.shots]
    else:
        spans = [(0, n)]
    reset = np.zeros(n, dtype=bool)
    for start, _ in spans:
        reset[start] = True
    return spans, reset


def plan_crop_path(perception: VideoPerception, cfg: PathPlannerConfig | None = None) -> CropPath:
    cfg = cfg or PathPlannerConfig()
    n, W, H = perception.n_frames, perception.width, perception.height

    turns = segment_turns(perception.speaker_scores, n)
    speaker_by_frame = turns_to_frame_speaker(turns, n)

    # Fall back to the largest face on frames where no speaker was assigned.
    boxes_by_track = {t.track_id: t.boxes_array(n) for t in perception.tracks}

    centers = np.zeros((n, 2), dtype=np.float64)  # cx, cy of desired window
    sizes = np.zeros(n, dtype=np.float64)  # desired crop height per frame

    for f in range(n):
        box = None
        tid = speaker_by_frame[f]
        if tid >= 0:
            row = boxes_by_track.get(tid)
            if row is not None and not np.isnan(row[f]).any():
                box = row[f]
        if box is None:
            box = _largest_face(boxes_by_track, f)
        if box is None:
            centers[f] = (W / 2.0, H / 2.0)
            sizes[f] = H
            continue

        x1, y1, x2, y2 = box
        face_h = max(y2 - y1, 1.0)
        face_h = min(face_h, H * 0.9)
        crop_h = min(H, face_h / cfg.face_target_frac)
        crop_h = max(crop_h, H * cfg.min_crop_frac)
        if cfg.min_crop_px > 0:
            crop_h = max(crop_h, min(float(cfg.min_crop_px), float(H)))
        crop_w = min(W, crop_h * cfg.target_ratio)
        crop_h = min(H, crop_w / cfg.target_ratio)

        cx = (x1 + x2) / 2.0
        cy = y1 + cfg.headroom * crop_h + (face_h / 2.0)
        centers[f] = (cx, cy)
        sizes[f] = crop_h
        if cfg.fill_short_side:
            sizes[f] = H if cfg.target_ratio <= 1.0 else min(W / cfg.target_ratio, H)

    if cfg.center_blend != 1.0:
        centers = cfg.center_blend * centers + (1.0 - cfg.center_blend) * np.array([W / 2.0, H / 2.0])

    spans, reset = _shot_masks(perception)

    # Shot-level gates: crowds and low-coverage flapping fall back to center.
    for start, end in spans:
        if not (cfg.max_tracks_for_follow or cfg.min_dominant_coverage or cfg.static_dominant):
            break
        span_tracks = [t for t in perception.tracks if t.overlaps(start, end)]
        if cfg.max_tracks_for_follow and len(span_tracks) > cfg.max_tracks_for_follow:
            centers[start:end] = (W / 2.0, H / 2.0)
            sizes[start:end] = _fill_size(H, W, cfg)
            continue
        if not span_tracks:
            continue
        dom = _dominant_track(span_tracks, perception.speaker_scores, start, end)
        arr = dom.boxes_array(n)
        covered = [f for f in range(start, end) if not np.isnan(arr[f]).any()]
        if cfg.min_dominant_coverage and covered:
            if len(covered) / (end - start) < cfg.min_dominant_coverage:
                centers[start:end] = (W / 2.0, H / 2.0)
                sizes[start:end] = _fill_size(H, W, cfg)
                continue
        if cfg.static_dominant and covered:
            cxs = [(arr[f][0] + arr[f][2]) / 2.0 for f in covered]
            cys = [(arr[f][1] + arr[f][3]) / 2.0 for f in covered]
            mcx, mcy = float(np.median(cxs)), float(np.median(cys))
            for f in range(start, end):
                centers[f] = (mcx, mcy)

    # Smooth and constrain independently per shot (camera resets at cuts).
    path = np.zeros((n, 4), dtype=np.float64)
    for start, end in spans:
        seg_c = centers[start:end]
        seg_s = sizes[start:end]
        if len(seg_c) == 0:
            continue
        seg_c = ema_with_resets(seg_c, cfg.smoothing_alpha, reset[start:end])
        max_vx = cfg.max_velocity * W
        max_vy = cfg.max_velocity * H
        seg_c[:, 0:1] = follow(seg_c[:, 0:1], cfg.follow_kp, max_vx, cfg.max_accel * W)
        seg_c[:, 1:2] = follow(seg_c[:, 1:2], cfg.follow_kp, max_vy, cfg.max_accel * H)

        for i in range(start, end):
            crop_h = seg_s[i - start]
            crop_w = crop_h * cfg.target_ratio
            cx, cy = seg_c[i - start]
            x1 = min(max(cx - crop_w / 2.0, 0.0), W - crop_w)
            y1 = min(max(cy - crop_h / 2.0, 0.0), H - crop_h)
            path[i] = (x1, y1, x1 + crop_w, y1 + crop_h)

    target_h = int(round(H))
    target_w = int(round(H * cfg.target_ratio))
    return CropPath(frames=path, target_w=target_w, target_h=target_h)


def _largest_face(boxes_by_track: dict[int, np.ndarray], f: int) -> np.ndarray | None:
    best, best_area = None, -1.0
    for row in boxes_by_track.values():
        b = row[f]
        if np.isnan(b).any():
            continue
        area = (b[2] - b[0]) * (b[3] - b[1])
        if area > best_area:
            best, best_area = b, area
    return best


def _fill_size(H: int, W: int, cfg: PathPlannerConfig) -> float:
    """Crop height when falling back to a center shot under fill_short_side."""
    if cfg.fill_short_side:
        return float(H) if cfg.target_ratio <= 1.0 else min(W / cfg.target_ratio, H)
    return float(H)


def _dominant_track(
    tracks: list,
    speaker_scores: dict[int, np.ndarray],
    start: int,
    end: int,
):
    """The track with the highest speaker-score mass over the shot span.

    Falls back to the largest total face area when no scores exist.
    """
    best, best_mass = None, -1.0
    for t in tracks:
        s = speaker_scores.get(t.track_id)
        if s is not None and len(s):
            mass = float(np.sum(s[start:end]))
        else:
            mass = -1.0
        if mass < 0:
            n_arr = t.boxes_array(end)
            areas = np.where(np.isnan(n_arr[start:end]).any(axis=1), 0.0,
                             (n_arr[start:end, 2] - n_arr[start:end, 0])
                             * (n_arr[start:end, 3] - n_arr[start:end, 1]))
            mass = float(areas.sum())
        if mass > best_mass:
            best, best_mass = t, mass
    return best
