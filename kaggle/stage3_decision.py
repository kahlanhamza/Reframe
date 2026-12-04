# %% [markdown]
# # Stage 3 — Decision layer (CPU, unlimited Kaggle quota)
#
# This is the iteration hotspot: turn segmentation, crop-path planning.
# Runs on cached stage-2 outputs — no GPU needed. Iterate here hundreds of
# times per week for free, then re-score in stage 4.

# %% (cell 1)
import sys
from pathlib import Path

sys.path.insert(0, "/kaggle/working/code/src")

IN_DIR = Path("/kaggle/input/stage2-asd")
OUT_DIR = Path("/kaggle/working/stage3_paths")
OUT_DIR.mkdir(parents=True, exist_ok=True)

from reframe.types import load_perception, save_crop_path
from reframe.decision.path_planner import PathPlannerConfig, plan_crop_path

CFG = PathPlannerConfig(
    target_ratio=9 / 16,
    face_target_frac=0.45,
    smoothing_alpha=0.12,
    max_velocity=0.035,
    max_accel=0.004,
)

# %% (cell 2)
for npz in sorted(IN_DIR.glob("*.npz")):
    p = load_perception(npz)
    path = plan_crop_path(p, CFG)
    save_crop_path(path, OUT_DIR / f"{npz.stem}.npz")
    print("planned", npz.stem)
print("done ->", OUT_DIR)
