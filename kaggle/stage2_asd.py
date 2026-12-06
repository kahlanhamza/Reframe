# %% [markdown]
# # Stage 2 — Active speaker scoring (GPU)
#
# Plug a real audio-visual ASD model here (TalkNet / LoCoNet class). The
# reference implementations to start from:
#   - TalkNet: https://github.com/joonson/syncnet_python + TalkNet repo (joonson/talknet)
#   - LoCoNet: https://github.com/ControlNet/LoCoNet_ASD (CVPR 2024, 90.4+ mAP on AVA-AS)
#
# The contract: for each cached stage-1 npz, produce
#   speaker_scores[track_id] = per-frame float in [0, 1]
# and re-save the perception npz. The decision layer (CPU) does the rest.
#
# Practical recipe with LoCoNet:
#   1. For each face track, crop face patches per frame (from the video).
#   2. Extract log-mel spectrogram of the audio track.
#   3. Run the ASD model over sliding 2s windows, stride 0.5s.
#   4. Write per-frame scores; interpolate over gaps in the track.

# %% (cell 1)
# Datasets auto-unzip and mount at /kaggle/input/datasets/<user>/<slug>/.
import sys, time
from pathlib import Path

def load_engine(slug="reframe-engine", retries=12, wait=15):
    for _ in range(retries):
        hits = list(Path("/kaggle/input/datasets").glob(f"*/{slug}/src"))
        if hits:
            sys.path.insert(0, str(hits[0]))
            import reframe
            print("engine code loaded from", hits[0])
            return
        print("dataset not mounted yet, retrying in %ds..." % wait)
        time.sleep(wait)
    raise RuntimeError(f"{slug} dataset not found in /kaggle/input/datasets")

load_engine()

# Stage-1 outputs are attached as a Dataset (e.g. youruser/stage1-tracks);
# resolve the actual mount dir since it sits under /kaggle/input/datasets/<user>/<slug>/.
def input_dir(slug):
    hits = list(Path("/kaggle/input/datasets").glob(f"*/{slug}"))
    if not hits:
        raise RuntimeError(f"input dataset {slug} not found in /kaggle/input/datasets")
    return hits[0]

IN_DIR = input_dir("stage1-tracks")
OUT_DIR = Path("/kaggle/working/stage2_asd")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% (cell 2) — baseline scorer (no audio): largest face wins.
# Used to validate the full pipeline end-to-end BEFORE model integration.
import numpy as np
from reframe.types import load_perception, save_perception
from reframe.perception.speaker_scoring import LargestFaceScorer

scorer = LargestFaceScorer()
for npz in sorted(IN_DIR.glob("*.npz")):
    p = load_perception(npz)
    p.speaker_scores = scorer.score(p)
    save_perception(p, OUT_DIR / npz.name)
    print("scored", npz.name)
print("done ->", OUT_DIR)

# %% (cell 3) — real ASD model (fill in after picking TalkNet/LoCoNet).
# Keep the interface identical to cell 2 so downstream stages never change.
