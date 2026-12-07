"""Crop + encode renderer. Used on Kaggle (stage 4) via ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from ..types import CropPath


def render_crop(
    video_path: Path,
    crop: CropPath,
    out_path: Path,
    fps: float | None = None,
) -> Path:
    """Render the cropped video using ffmpeg sendcmd (per-frame crop).

    sendcmd supports per-frame expressions via 'crop' commands; we emit one
    command per frame chunk. For long videos prefer chunking or a GPU resize
    pipeline; this path favors correctness for evaluation renders.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_lines: list[str] = []
    prev = None
    for i, (x1, y1, x2, y2) in enumerate(crop.frames):
        w = int(round(x2 - x1))
        h = int(round(y2 - y1))
        key = (w, h)
        if key != prev:
            cmd_lines.append(f"{i} crop w {w};")
            cmd_lines.append(f"{i} crop h {h};")
            prev = key
    sendcmd_file = out_path.with_suffix(".sendcmd")
    sendcmd_file.write_text("\n".join(cmd_lines))

    vf = (
        f"sendcmd=f='{sendcmd_file}',"
        f"crop=w='crop_w':h='crop_h':x=0:y=0"  # placeholder; stage-4 notebook uses numeric crop
    )
    raise NotImplementedError(
        "Numeric per-frame crop is implemented in kaggle/stage4_render_score.py "
        "with a chunked encoder. This module holds shared helpers only."
    )


def windows_to_crop_exprs(frames: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Quantize windows to int (x, y, w, h) with even dimensions (encoder-safe)."""
    out = []
    for x1, y1, x2, y2 in frames:
        w = int(round(x2 - x1)) // 2 * 2
        h = int(round(y2 - y1)) // 2 * 2
        x = int(round(x1))
        y = int(round(y1))
        out.append((x, y, w, h))
    return out


def render_frames_cv2(
    video_path: Path,
    crop: CropPath,
    out_path: Path,
    fps: float,
    fourcc: str = "mp4v",
) -> Path:
    """Render per-frame crops with OpenCV (CPU, no ffmpeg dependency).

    Crop windows are quantized with windows_to_crop_exprs (even dims) and the
    crop region is clipped to frame bounds. Output resolution equals the
    window size per frame only when constant; to keep encoder-simple constant
    dims, all windows are resized to the modal (w, h).
    """
    import cv2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    windows = windows_to_crop_exprs(crop.frames)
    widths = [w for _, _, w, _ in windows]
    heights = [h for _, _, _, h in windows]
    sizes = list(zip(widths, heights))
    out_w, out_h = max(set(sizes), key=sizes.count)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc),
                             fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise IOError(f"cannot open writer: {out_path}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Fractional crop rects (the planner emits sub-pixel paths): render each
    # window with ONE bilinear warp (sub-pixel crop + scale, no snapping).
    frac = crop.frames if crop.frames.dtype.kind == "f" else None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= len(windows):
            break
        x, y, w, h = windows[i]
        if frac is not None:
            fx1, fy1, fx2, fy2 = crop.frames[i]
            fx1 = min(max(fx1, 0.0), float(frame_w - 1))
            fy1 = min(max(fy1, 0.0), float(frame_h - 1))
            fx2 = min(max(fx2, fx1 + 1.0), float(frame_w))
            fy2 = min(max(fy2, fy1 + 1.0), float(frame_h))
            sx, sy = out_w / (fx2 - fx1), out_h / (fy2 - fy1)
            M = np.array([[sx, 0.0, -fx1 * sx], [0.0, sy, -fy1 * sy]],
                         dtype=np.float32)
            tile = cv2.warpAffine(frame, M, (out_w, out_h),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        else:
            x0 = min(max(x, 0), frame_w - 1)
            y0 = min(max(y, 0), frame_h - 1)
            x1 = min(max(x + w, x0 + 1), frame_w)
            y1 = min(max(y + h, y0 + 1), frame_h)
            tile = frame[y0:y1, x0:x1]
            if tile.shape[1] != out_w or tile.shape[0] != out_h:
                tile = cv2.resize(tile, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(tile)
        i += 1
    cap.release()
    writer.release()
    if i < len(windows):
        raise IOError(f"video ended early: rendered {i}/{len(windows)} frames")
    return out_path
