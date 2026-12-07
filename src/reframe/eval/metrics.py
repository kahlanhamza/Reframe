"""Evaluation metrics.

Every number here maps to a user-perceived failure:
- mean IoU vs human crops  -> "is the right content in frame?"
- completeness             -> "is the subject ever cut off?"
- jitter                   -> "does the camera shake?"
- switch latency           -> "how long does the wrong person stay on screen
                              after a speaker change?"
"""

from __future__ import annotations

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / max(area_a + area_b - inter, 1e-9))


def mean_iou(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> float:
    """pred, gt: (N, 4). valid: (N,) bool, frames where GT exists."""
    n = len(pred)
    if valid is None:
        valid = ~np.isnan(gt).any(axis=1)
    if valid.sum() == 0:
        return float("nan")
    vals = [iou(pred[f], gt[f]) for f in range(n) if valid[f]]
    return float(np.mean(vals))


def completeness(pred: np.ndarray, subject_boxes: np.ndarray) -> float:
    """Fraction of the subject box area inside the predicted crop, averaged."""
    n = len(pred)
    vals = []
    for f in range(n):
        s = subject_boxes[f]
        p = pred[f]
        if np.isnan(s).any() or np.isnan(p).any():
            continue
        ix1, iy1 = max(s[0], p[0]), max(s[1], p[1])
        ix2, iy2 = min(s[2], p[2]), min(s[3], p[3])
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        area_s = (s[2] - s[0]) * (s[3] - s[1])
        if area_s <= 0:
            continue
        vals.append((iw * ih) / area_s)
    return float(np.mean(vals)) if vals else float("nan")


def path_jitter(pred: np.ndarray) -> float:
    """Mean absolute acceleration of the crop center, normalized by crop size.

    Lower is better. A perfectly smooth pan approaches 0; a snapping crop is high.
    """
    centers = pred[:, :2] + (pred[:, 2:] - pred[:, :2]) / 2.0
    crop_h = (pred[:, 3] - pred[:, 1]).mean()
    if len(centers) < 3:
        return 0.0
    accel = np.abs(np.diff(centers, n=2, axis=0)).mean()
    return float(accel / max(crop_h, 1e-9))


def switch_latency(
    pred_speaker: np.ndarray, gt_speaker: np.ndarray
) -> float:
    """Mean frames the prediction lags a ground-truth speaker change.

    pred/gt: (N,) arrays of track ids (-1 = none). Only gt transitions where
    both sides have a valid speaker are scored.
    """
    lags: list[int] = []
    for f in range(1, len(gt_speaker)):
        if gt_speaker[f] == gt_speaker[f - 1] or gt_speaker[f] < 0:
            continue
        new_gt = gt_speaker[f]
        lag = None
        for j in range(f, min(f + 120, len(pred_speaker))):
            if pred_speaker[j] == new_gt:
                lag = j - f
                break
        if lag is not None:
            lags.append(lag)
    return float(np.mean(lags)) if lags else float("nan")


def summarize(pred: np.ndarray, gt: np.ndarray, subject_boxes: np.ndarray) -> dict[str, float]:
    return {
        "mean_iou": mean_iou(pred, gt),
        "completeness": completeness(pred, subject_boxes),
        "jitter": path_jitter(pred),
    }
