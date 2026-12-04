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
