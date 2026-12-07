"""Camera-path smoothing utilities.

The crop window is the "virtual camera". Raw per-frame targets are noisy;
smoothing is what separates a professional-feeling reframe from a jittery one.
"""

from __future__ import annotations

import numpy as np


def ema(values: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average over axis 0.

    alpha in (0, 1]: higher = more responsive, lower = smoother.
    """
    out = np.empty_like(values, dtype=np.float64)
    acc = values[0].astype(np.float64)
    for i, v in enumerate(values):
        acc = alpha * v + (1.0 - alpha) * acc
        out[i] = acc
    return out


def ema_with_resets(values: np.ndarray, alpha: float, reset_mask: np.ndarray) -> np.ndarray:
    """EMA that snaps to the raw value on frames flagged in reset_mask.

    Used at shot boundaries: the camera may jump across a cut but must
    never pan across one.
    """
    out = np.empty_like(values, dtype=np.float64)
    acc = values[0].astype(np.float64)
    for i, v in enumerate(values):
        if reset_mask[i]:
            acc = v
        else:
            acc = alpha * v + (1.0 - alpha) * acc
        out[i] = acc
    return out


def limit_velocity(values: np.ndarray, max_step: float) -> np.ndarray:
    """Clamp per-frame movement of each scalar column to +/- max_step."""
    out = values.astype(np.float64).copy()
    for col in range(out.shape[1]):
        for i in range(1, len(out)):
            delta = out[i, col] - out[i - 1, col]
            if delta > max_step:
                out[i, col] = out[i - 1, col] + max_step
            elif delta < -max_step:
                out[i, col] = out[i - 1, col] - max_step
    return out


def limit_acceleration(values: np.ndarray, max_accel: float) -> np.ndarray:
    """Clamp change-of-velocity per frame (simple forward pass)."""
    out = values.astype(np.float64).copy()
    for col in range(out.shape[1]):
        prev_vel = 0.0
        for i in range(1, len(out)):
            vel = out[i, col] - out[i - 1, col]
            dv = vel - prev_vel
            if dv > max_accel:
                vel = prev_vel + max_accel
            elif dv < -max_accel:
                vel = prev_vel - max_accel
            out[i, col] = out[i - 1, col] + vel
            prev_vel = vel
    return out


def follow(
    targets: np.ndarray, kp: float, max_vel: float, max_accel: float
) -> np.ndarray:
    """P-controller pursuit of per-frame targets with velocity/accel limits.

    Each column independently: accelerate toward the target, cruise at
    max_vel, and decelerate proportionally on approach. Unlike naive
    velocity+accel clamping of a smoothed series, this never overshoots the
    target or generates its own oscillation — it drives a virtual camera.
    """
    out = np.zeros_like(targets, dtype=np.float64)
    for col in range(out.shape[1]):
        pos = targets[0, col]
        vel = 0.0
        out[0, col] = pos
        for i in range(1, len(out)):
            target = targets[i, col]
            desired_vel = max(-max_vel, min(max_vel, kp * (target - pos)))
            dv = max(-max_accel, min(max_accel, desired_vel - vel))
            vel += dv
            pos += vel
            out[i, col] = pos
    return out
