# reframe-engine

AI video reframing engine (16:9 → 9:16 and friends) designed to be built and
evaluated entirely on Kaggle free GPUs. Architecture follows the published
state of the art: AutoFlip-style shot-buffered planning, LoCoNet-class
active-speaker detection, and a rules/optimization decision layer (the part
that actually wins quality).

## One command: video in, 9:16 short with audio out

```bash
pip install -e .   # or PYTHONPATH=src
python -m reframe.cli input.mp4 -o vertical.mp4
```

Detection + active-speaker scoring run once and are cached to
`<input>_perception.npz`; every re-render after that is CPU-only and takes
seconds. Output is 1080x1920 H.264 with the original audio muxed back in.
Options: `--perception cache.npz`, `--width`, `--height`.

End-to-end result on a real 80s two-person junket interview (720p):
`docs/examples/videos/junket_final_1080x1920.mp4` — auto solo/stack/pip
layouts driven by LoCoNet ASD, sub-pixel crops, original sound.

## Architecture (4 Kaggle stages)

```
stage1 (GPU)  shot detection + face detect/track  -> stage1_tracks/*.npz   [run once per corpus]
stage2 (GPU)  active-speaker scores               -> stage2_asd/*.npz     [run once per corpus]
stage3 (CPU)  turn segmentation + crop-path plan  -> stage3_paths/*.npz   [iterate freely]
stage4 (GPU)  render + score vs ground truth      -> leaderboard.csv      [iterate freely]
```

The critical rule: **stages 1–2 are cache-only.** The decision layer
(stage 3) iterates on cached perception at zero GPU cost — this is what makes
30 GPU-hours/week more than enough.

## Layout

- `src/reframe/types.py` — data model + npz persistence (Kaggle Dataset-friendly)
- `src/reframe/perception/` — interfaces + dependency-free fallbacks
- `src/reframe/decision/` — turn segmentation (hysteresis), path planner (EMA +
  velocity/accel limits + shot-boundary resets), smoothing
- `src/reframe/eval/` — metrics (IoU, completeness, jitter, switch latency),
  RetargetVid adapter, harness
- `kaggle/stage1..4.py` — notebook code (paste cells into Kaggle)
- `tests/` — unit tests for all CPU logic

## Kaggle workflow

1. Upload eval clips as a private Dataset (`eval-clips`).
2. Push this repo as a Dataset (`reframe-engine`) or copy `src/` into the notebook.
3. Run `stage1_perception.py` cells (GPU, ~2–6 s GPU per video-minute) → save output as Dataset `stage1-tracks`.
4. Run `stage2_asd.py` (GPU) → Dataset `stage2-asd`.
5. Run `stage3_decision.py` (CPU, unlimited) as often as you like.
6. Run `stage4_render_score.py` to render + score → `leaderboard.csv`.

## Ground truth, three sources

1. **RetargetVid** (public, human-annotated crop windows) — `git clone
   https://github.com/bmezaris/RetargetVid data/RetargetVid`; adapter in
   `src/reframe/eval/retargetvid.py`.
2. **Your vertical**: 10–20 clips, self-annotate the 9:16 box on keyframes
   (CVAT / Label Studio / makesense.ai), save as npz `{stem}.npz` with an
   (N, 4) array.
3. **Every bad output** the engine produces becomes a new eval case.

## Validated eval harness (RetargetVid)

`src/reframe/eval/retargetvid.py` implements the official RetargetVid
protocol (per-frame IoU with the +1 pixel convention, averaged over frames,
videos, and all 6 annotators). Validation: scoring the shipped
`smartvidcrop` results reproduces the paper's published numbers exactly
(49.9% at 1:3, 71.4% at 3:1).

    git clone --depth 1 https://github.com/bmezaris/RetargetVid data/RetargetVid
    PYTHONPATH=src python3 scripts/eval_retargetvid.py --gen-center-crop

Full-corpus leaderboard (200 videos) and 30-video engine subset — the
engine runs with `fill_short_side=True, min_dominant_coverage=0.6,
max_tracks_for_follow=6`:

| run            | 1:3 (portrait) | 3:1 (landscape) |
|----------------|---------------:|----------------:|
| smartvidcrop   | 49.9%          | 71.4%           |
| center-crop    | 45.0%          | 75.4%           |
| reframe-engine | 47.4% (30-vid) | 71.2% (30-vid)  |

Findings from the engine subset (30 DHF1K videos, same protocol):
- face-following beats center-crop by +7-18 IoU on stable-speaker videos
  (the product wedge), loses 20-30 on crowd scenes (170+ tracks)
- shot-level gates (dominant-track coverage, track count) close most of
  the crowd gap; static per-shot positions hurt (humans follow motion)
- DHF1K is general scenery content; the speaker engine's fair fight is
  talking-head verticals, where it is designed to dominate

## Baseline path (week 1)

LargestFaceScorer + path planner already beats center-crop. Then:
1. Swap in a real ASD model in stage 2 (LoCoNet reference impl).
2. Tune decision-layer constants against the leaderboard.
3. Add multi-speaker stacked layout (next milestone).
