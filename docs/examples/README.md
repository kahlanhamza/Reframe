# Layout examples

Frames from the stage-2 Kaggle validation run (news interview, 5 face tracks,
LoCoNet speaker scores). Each column set is the same timestamp rendered with
the three 9:16 multi-speaker layouts:

- `*_autocrop.png` — active-speaker auto-crop, full screen
- `*_stacked.png` — stacked split-screen (two bands, caption safe zone at bottom)
- `*_pip.png` — picture-in-picture (main speaker + top-left reaction card)
- `*_compare_auto_stack_pip.png` — all three side by side

`track0_*` is from the opening anchor segment; `track3_*` is from the
correspondent segment after the ~18s speaker handoff detected by LoCoNet.

Source note: the input clip is a compressed 2015 archive.org news video, so
the faces are soft — that is source resolution, not the renderer.
