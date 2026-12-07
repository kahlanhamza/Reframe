"""Render 9:16 multi-speaker layouts (stacked split, PiP, solo auto-crop).

Consumes :func:`reframe.decision.layout_planner.plan_layout` segments plus the
perception, and composes the output canvas with OpenCV:

- ``solo``: the primary speaker's full-screen crop.
- ``stack``: two horizontal bands stacked above the caption safe zone, each
  following one speaker's own smoothed crop path.
- ``pip``: primary speaker full-screen, secondary speaker in a rounded card
  pinned top-left (away from the platform's right-edge UI and bottom
  captions).

The background behind bands/cards is the blurred, darkened primary crop — the
"padded cards" style.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..decision.layout_planner import LayoutSegment
from ..decision.path_planner import PathPlannerConfig, plan_crop_path
from ..types import CropPath, VideoPerception


@dataclass
class LayoutRenderConfig:
    out_w: int = 1080
    out_h: int = 1920
    # Fraction of the bottom kept clear for platform captions/UI.
    safe_bottom_frac: float = 0.18
    # Gap between stacked bands (shows the blurred background as a divider).
    band_gap: int = 10
    # PiP card width as a fraction of the output width.
    pip_width_frac: float = 0.32
    pip_margin: int = 28
    pip_radius: int = 32
    # Darken the blurred backdrop so bands/cards pop.
    backdrop_dim: float = 0.55
    # When a band/card's speaker disappears, keep the last live crop for at
    # most this many frames; after that show the blurred backdrop instead of
    # a stale face of someone who left the shot.
    freeze_max_frames: int = 24
    # Never digitally zoom tighter than 1/max_upscale of the output height
    # (e.g. 4x on a 1080x1920 canvas -> crop windows stay >= 480px tall in
    # source pixels). Prevents mush from tiny faces / low-res sources.
    max_upscale: float = 4.0


def _combined_track(p: VideoPerception, tids: list[int]) -> object:
    """Virtual FaceTrack covering the union of two tracks (duo two-shot).

    Where only one of the two is present, follow that one; where neither is
    present the frame is missing and the planner falls back per frame."""
    from ..types import FaceTrack

    n = p.n_frames
    arrs = [next(t for t in p.tracks if t.track_id == tid).boxes_array(n)
            for tid in tids[:2]]
    boxes: dict[int, tuple[float, float, float, float]] = {}
    for f in range(n):
        present = [a[f] for a in arrs if not np.isnan(a[f]).any()]
        if not present:
            continue
        x1 = min(b[0] for b in present)
        y1 = min(b[1] for b in present)
        x2 = max(b[2] for b in present)
        y2 = max(b[3] for b in present)
        boxes[f] = (float(x1), float(y1), float(x2), float(y2))
    return FaceTrack(track_id=-1, boxes=boxes)


def _plan_duo_path(
    p: VideoPerception, tids: list[int], ratio: float, min_crop_px: int = 0
) -> CropPath:
    from ..types import VideoPerception as _VP, Shot
    from ..decision.path_planner import PathPlannerConfig, plan_crop_path

    combo = _combined_track(p, tids)
    sub = _VP(video_id=p.video_id, fps=p.fps, width=p.width, height=p.height,
              n_frames=p.n_frames, shots=[Shot(0, p.n_frames)], tracks=[combo],
              speaker_scores={-1: np.ones(p.n_frames, dtype=np.float64)})
    cfg = PathPlannerConfig(target_ratio=ratio, min_crop_frac=0.30,
                            face_target_frac=0.5, min_crop_px=min_crop_px)
    return plan_crop_path(sub, cfg)


def perception_for_track(p: VideoPerception, track_id: int) -> VideoPerception:
    """Single-track clone whose speaker is always `track_id` (for band paths)."""
    from copy import copy

    track = next(t for t in p.tracks if t.track_id == track_id)
    return VideoPerception(
        video_id=p.video_id,
        fps=p.fps,
        width=p.width,
        height=p.height,
        n_frames=p.n_frames,
        shots=list(p.shots),
        tracks=[track],
        speaker_scores={track_id: np.ones(p.n_frames, dtype=np.float64)},
    )


def _plan_track_path(
    p: VideoPerception, track_id: int, ratio: float, min_crop_px: int = 0
) -> CropPath:
    sub = perception_for_track(p, track_id)
    cfg = PathPlannerConfig(target_ratio=ratio, min_crop_frac=0.30,
                            min_crop_px=min_crop_px)
    return plan_crop_path(sub, cfg)


def band_rects(cfg: LayoutRenderConfig, n_bands: int = 2) -> list[tuple[int, int, int, int]]:
    """Stacked band rectangles inside the safe area."""
    usable = int(cfg.out_h * (1.0 - cfg.safe_bottom_frac))
    band_h = (usable - cfg.band_gap * (n_bands - 1)) // n_bands
    rects = []
    for i in range(n_bands):
        y = i * (band_h + cfg.band_gap)
        rects.append((0, y, cfg.out_w, band_h))
    return rects


def pip_rect(cfg: LayoutRenderConfig) -> tuple[int, int, int, int]:
    """PiP card rectangle, pinned top-left (right edge stays free for UI)."""
    w = int(cfg.out_w * cfg.pip_width_frac)
    return (cfg.pip_margin, cfg.pip_margin, w, int(w * 0.75))


def _rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.rectangle(mask, (radius, 0), (w - radius, h), 1.0, -1)
    cv2.rectangle(mask, (0, radius), (w, h - radius), 1.0, -1)
    for cx, cy in ((radius, radius), (w - radius, radius),
                   (radius, h - radius), (w - radius, h - radius)):
        cv2.circle(mask, (cx, cy), radius, 1.0, -1)
    return mask


def _resize_cover(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    fh, fw = frame.shape[:2]
    scale = max(w / fw, h / fh)
    resized = cv2.resize(frame, (int(np.ceil(fw * scale)), int(np.ceil(fh * scale))))
    y0 = (resized.shape[0] - h) // 2
    x0 = (resized.shape[1] - w) // 2
    return resized[y0:y0 + h, x0:x0 + w]


def _crop_at(path: CropPath, f: int, frame: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = path.frames[f]
    H, W = frame.shape[:2]
    x1, y1 = int(np.clip(round(x1), 0, W - 1)), int(np.clip(round(y1), 0, H - 1))
    x2, y2 = int(np.clip(round(x2), x1 + 2, W)), int(np.clip(round(y2), y1 + 2, H))
    return frame[y1:y2, x1:x2]


def _warp_crop(
    frame: np.ndarray, x1: float, y1: float, x2: float, y2: float,
    out_w: int, out_h: int,
) -> np.ndarray:
    """Sub-pixel crop + scale in ONE resample (no double interpolation).

    Maps the fractional source rect straight onto the output rect with a
    bilinear warp; border replication keeps out-of-frame edges clean. This
    removes the integer-pixel snapping jitter of crop-then-resize."""
    H, W = frame.shape[:2]
    x1 = float(np.clip(x1, 0.0, max(W - 1, 0.0)))
    y1 = float(np.clip(y1, 0.0, max(H - 1, 0.0)))
    x2 = float(np.clip(x2, x1 + 1.0, float(W)))
    y2 = float(np.clip(y2, y1 + 1.0, float(H)))
    sx = out_w / (x2 - x1)
    sy = out_h / (y2 - y1)
    M = np.array([[sx, 0.0, -x1 * sx], [0.0, sy, -y1 * sy]], dtype=np.float32)
    return cv2.warpAffine(frame, M, (out_w, out_h),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def render_layout(
    video_path: str | Path,
    perception: VideoPerception,
    segments: list[LayoutSegment],
    out_path: str | Path,
    fps: float | None = None,
    cfg: LayoutRenderConfig | None = None,
) -> Path:
    cfg = cfg or LayoutRenderConfig()
    fps = fps or perception.fps
    n = perception.n_frames
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bands = band_rects(cfg, 2)
    band_ratio = bands[0][2] / bands[0][3]
    main_ratio = cfg.out_w / cfg.out_h
    pip_x, pip_y, pip_w, pip_h = pip_rect(cfg)
    # Upscale guard per usage: minimum crop size in source pixels.
    px_by_ratio = {
        main_ratio: int(cfg.out_h / cfg.max_upscale),
        band_ratio: int(bands[0][3] / cfg.max_upscale),
        pip_w / pip_h: int(pip_h / cfg.max_upscale),
    }

    # One crop path per (track, aspect) actually used by the segments.
    needed: dict[tuple[int, float], CropPath] = {}
    duo_paths: dict[tuple[int, int], CropPath] = {}
    for seg in segments:
        if seg.mode == "solo":
            for tid in seg.tracks:
                needed.setdefault((tid, main_ratio), None)
        elif seg.mode == "duo":
            key = (seg.tracks[0], seg.tracks[1])
            if key not in duo_paths:
                duo_paths[key] = _plan_duo_path(
                    perception, list(key), main_ratio,
                    int(cfg.out_h / cfg.max_upscale))
        elif seg.mode == "stack":
            for tid in seg.tracks:
                needed.setdefault((tid, band_ratio), None)
        elif seg.mode == "pip":
            if seg.tracks:
                needed.setdefault((seg.tracks[0], main_ratio), None)
            if len(seg.tracks) > 1:
                needed.setdefault((seg.tracks[1], pip_w / pip_h), None)
    paths: dict[tuple[int, float], CropPath] = {}
    for tid, ratio in needed:
        paths[(tid, ratio)] = _plan_track_path(
            perception, tid, ratio, px_by_ratio.get(ratio, 0))

    presence = {
        t.track_id: (~np.isnan(t.boxes_array(n)).any(axis=1))
        for t in perception.tracks
    }

    cap = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (cfg.out_w, cfg.out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"could not open VideoWriter for {out_path}")

    seg_idx = 0
    last_band: dict[int, np.ndarray] = {}
    last_seen: dict[int, int] = {}
    last_pip: np.ndarray | None = None
    last_pip_seen: int = -10**9
    f = 0
    while f < n:
        ok, frame = cap.read()
        if not ok:
            break
        while seg_idx + 1 < len(segments) and f >= segments[seg_idx].end:
            seg_idx += 1
        seg = segments[seg_idx]
        canvas = None

        if seg.mode == "solo":
            if seg.tracks and (seg.tracks[0], main_ratio) in paths:
                x1, y1, x2, y2 = paths[(seg.tracks[0], main_ratio)].frames[f]
                canvas = _warp_crop(frame, x1, y1, x2, y2, cfg.out_w, cfg.out_h)
            else:
                canvas = _resize_cover(frame, cfg.out_w, cfg.out_h)

        elif seg.mode == "duo":
            key = (seg.tracks[0], seg.tracks[1])
            if key in duo_paths:
                x1, y1, x2, y2 = duo_paths[key].frames[f]
                canvas = _warp_crop(frame, x1, y1, x2, y2, cfg.out_w, cfg.out_h)
            else:
                canvas = _resize_cover(frame, cfg.out_w, cfg.out_h)

        elif seg.mode == "stack":
            backdrop = _resize_cover(frame, cfg.out_w, cfg.out_h)
            backdrop = cv2.GaussianBlur(backdrop, (0, 0), 24)
            backdrop = (backdrop * cfg.backdrop_dim).astype(np.uint8)
            canvas = backdrop
            for i, tid in enumerate(seg.tracks[:2]):
                x, y, w, h = bands[i]
                if presence.get(tid, np.zeros(n, bool))[f]:
                    bx1, by1, bx2, by2 = paths[(tid, band_ratio)].frames[f]
                    band = _warp_crop(frame, bx1, by1, bx2, by2, w, h)
                    last_band[tid] = band
                    last_seen[tid] = f
                elif tid in last_band and f - last_seen.get(tid, 0) <= cfg.freeze_max_frames:
                    band = last_band[tid]
                else:
                    band = backdrop[y:y + h, x:x + w]
                canvas[y:y + h, x:x + w] = band

        elif seg.mode == "pip":
            crop = _crop_at(paths[(seg.tracks[0], main_ratio)], f, frame)
            canvas = cv2.resize(crop, (cfg.out_w, cfg.out_h))
            if len(seg.tracks) > 1:
                tid2 = seg.tracks[1]
                x, y, w, h = pip_x, pip_y, pip_w, pip_h
                if presence.get(tid2, np.zeros(n, bool))[f]:
                    cx1, cy1, cx2, cy2 = paths[(tid2, pip_w / pip_h)].frames[f]
                    card = _warp_crop(frame, cx1, cy1, cx2, cy2, w, h)
                    last_pip = card
                    last_pip_seen = f
                elif last_pip is not None and f - last_pip_seen <= cfg.freeze_max_frames:
                    card = last_pip
                else:
                    card = cv2.GaussianBlur(
                        _resize_cover(frame, w, h), (0, 0), 12)
                mask = _rounded_mask(w, h, cfg.pip_radius)[..., None]
                roi = canvas[y:y + h, x:x + w].astype(np.float32)
                blended = roi * (1.0 - mask) + card.astype(np.float32) * mask
                canvas[y:y + h, x:x + w] = blended.astype(np.uint8)

        if canvas is not None:
            writer.write(canvas)
        f += 1

    cap.release()
    writer.release()
    return out_path
