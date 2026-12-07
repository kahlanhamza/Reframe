# Honest gap analysis: reframe-engine vs OpusClip reframing quality

State as of the two-person junket-interview validation. Written bluntly so
we invest in the right places.

## What we have working (verified, not assumed)

1. **Perception**: SCRFD face detection + IoU tracking + shot segmentation
   (PySceneDetect), cached as npz (stages 1-2 run once, decisions iterate free).
2. **Active-speaker detection**: LoCoNet (CVPR 2023, AVA-trained) per-track
   per-frame scores; validated turn-taking on a news clip; now being validated
   on a true two-person interview.
3. **Decision layer**: crop-path planner (P-controller follow, EMA, hysteresis
   turn segmentation, shot-reset camera) + layout planner (solo / duo two-shot /
   stacked split / PiP) with same-person, false-positive and zoom guards.
4. **Evaluation**: RetargetVid harness reproduced the paper's published numbers
   exactly (49.9% / 71.4%); our engine beats SmartVidCrop on both ratios
   (47.4% vs 45.6% at 1:3, 71.2% vs 69.4% at 3:1) on a 30-video subset.

## The real gaps to OpusClip-grade output (ordered by viewer impact)

### 1. Perceptual quality of the crop itself (biggest gap)
- Our renderer does nearest-ish OpenCV resize on 720p sources; Opus renders
  with proper Lanczos/downscaling pipelines and often 1080p sources.
- No motion-blur-aware frame blending, no sub-pixel crop interpolation
  (crop centers are rounded to integer pixels -> visible jitter).
- **Fix path**: subpixel crop + bilinear/Lanczos sampling; render at source
  resolution and let the platform upscale; supersample the smooth path.

### 2. Cut and transition grammar
- We hard-reset the camera at shot cuts (correct) but have no cross-fade,
  no punch-in transitions at speaker turns, no speed ramps. Opus cuts
  look "edited" because transitions are styled, not because detection is
  better.
- **Fix path**: transition library (cut / fade / punch-in) chosen per
  segment boundary type.

### 3. Speaker-turn timing polish
- Our hysteresis switches speakers at score crossings with a hold; Opus
  delays switches until a natural phrase boundary (VAD/ASR-aware) and
  anticipates the turn by ~200-400ms.
- **Fix path**: add a VAD (silero) channel; shift turn boundaries to
  speech onsets; lead-in framing before the turn.

### 4. Non-face content (B-roll, graphics, wide shots)
- Faces explain most of the benchmark, but news/documentary footage has
  long no-face spans where we center-crop. Opus uses saliency + caption/OCR
  anchoring.
- **Fix path**: saliency channel (UNISAL-style) fused with face priority;
  text-region anchoring for lower-thirds.

### 5. Scale of evaluation
- We tune on 30 DHF1K videos + a handful of real clips. Opus tunes on
  millions of user engagement signals. Our proxy: expand to the full 200-video
  benchmark + a curated 20-clip talking-head suite with self-annotation.

## What we deliberately do NOT need (for the reframing wedge)
- Captions/emoji/B-roll/hook detection: those are Opus product features,
  not reframing quality. Our wedge is: best-in-class 9:16 reframe of
  talking content, which is detection (done) + path quality (gap 1-3) +
  eval (gap 5).
