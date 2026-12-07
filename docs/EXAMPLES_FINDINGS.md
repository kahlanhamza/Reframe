# Example-frames forensics: why the first stack/PiP renders were wrong

The first published multi-speaker examples (`track0_*`, `track3_*`) were
rendered from a forced stack/PiP demo on an 80s news clip
(`ia_nratv_nr_150212_news_cc_sarahrumpf`, 720x404, 3 shots, ONE anchor).
Visual inspection plus the perception npz exposed **three real engine
defects**, all now fixed with regression tests:

## 1. A framed statue was treated as a second speaker

- SCRFD produced track 1: a **21x25 px** box on a framed bust photo behind
  the anchor (false positive, 2.9% of frame width).
- The forced-demo code picked its "second speaker" as *the first track with
  a different ID* - no size, presence or identity check -> the statue filled
  a full band / PiP card, upscaled ~16x into blur.
- **Fix**: `LayoutConfig.min_track_width_frac = 0.035` - tiny detections can
  never drive or co-star in a layout; the forced demo now only picks
  co-present partners (present >=50% of the segment, width >=3.5% frame,
  non-trivial speech mass).

## 2. The same person appeared in both bands

- The clip is three shots of the same anchor: track 0 (0-17s), track 3
  (17-43s), track 4 (43-80s) - the tracker re-IDs faces at cuts.
- At t=24s the forced demo paired track 3 with **absent** track 0, and the
  renderer froze track 0's last live crop -> the anchor appeared twice, one
  copy 7 seconds stale.
- **Fix** (three layers): (a) `_pair_iou` guard in `plan_layout` - two
  tracks whose boxes overlap (mean IoU > 0.3) are the same person, never
  two speakers; (b) forced-demo partners must be co-present; (c)
  `LayoutRenderConfig.freeze_max_frames = 24` (~0.8s) - after that an empty
  band shows the blurred backdrop, not a stale face.

## 3. 41x digital zoom mush

- The middle shot is a wide studio shot: the anchor's face is only
  **37x47 px**. The solo crop zoomed it to 1080x1920 (~41x) - "blurry face"
  was not source compression, it was zoom blindness.
- **Fix**: `PathPlannerConfig.min_crop_px` (planner) and
  `LayoutRenderConfig.max_upscale = 4.0` (renderer) - crop windows can
  never be tighter than output_height / 4 in source pixels.

## After the fixes

- Auto layout on the same clip: all-solo (correct - one visible speaker per
  shot), see `plan_layout` segments in the kernel log.
- Forced stack at t=24s (`track3_stacked_fixed.png`): anchor on top, the
  "ON THE PHONE: Sarah Rumpf" call graphic below - the actual second
  participant. No statue, no duplicate.
- Real stack/PiP demos need a genuine two-person clip (podcast/interview
  excerpt); this news piece has none.

## Video evidence (watch these)

Side-by-side comparisons (left = buggy render from the original kernel run,
right = fixed render, same 17-43s correspondent segment):

- `docs/examples/videos/stack_before_after.mp4` - stacked split-screen
- `docs/examples/videos/pip_before_after.mp4` - picture-in-picture

Full-length renders (scrub the 0-17s opening to see the statue band /
statue PiP card that the fixes remove):

- `docs/examples/videos/buggy_stack_full.mp4`, `fixed_stack_full.mp4`
- `docs/examples/videos/buggy_pip_full.mp4`, `fixed_pip_full.mp4`


## Two-person junket-interview validation (Kaggle kernel v8)

Real two-person interview (Batalon & Nicholson, 80s, 720p): 15 tracks,
7 persistent, LoCoNet peak score 1.0, LoCoNet-vs-LargestFace argmax
agreement only 17/40 blocks (ASD carries real signal, not face size).

Videos (`docs/examples/videos/`):
- `junket_vertical_loconet_vs_largestface.mp4` - LoCoNet crop (left) vs
  largest-face crop (right), full 80s
- `junket_layout_auto.mp4` - auto layout decisions (solo/pip/stack) driven
  by LoCoNet scores
- `junket_layout_stack.mp4`, `junket_layout_pip.mp4` - forced single-mode
  renders

Known issue to fix next: layout mode flapping (pip<->solo<->stack every
1.7-3.3s around 7-33s) - the block decision needs inter-mode hysteresis,
not just min-segment length.

## Flapping fix + sub-pixel rendering (FIXED)

- `LayoutConfig.mode_switch_blocks = 2`: a new non-solo mode must win two
  consecutive blocks before switching; solo remains the instant safe
  default; score dips extend the speaker's solo segment instead of ending
  it. Junket clip: 20 flapping segments -> 16 clean ones, the 7-20s
  pip/solo/stack ping-pong is now a plain solo->solo speaker handoff.
- `_warp_crop` / fractional `render_frames_cv2`: sub-pixel bilinear warp in
  one resample (crop + scale fused), removing integer-pixel crop snapping
  jitter and double interpolation.
- 47 tests passing. See `junket_layout_auto_before_after_hysteresis.mp4`
  (left = Kaggle run before, right = locally re-rendered after).
