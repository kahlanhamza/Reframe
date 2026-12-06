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

**Video evidence:** play `videos/stack_before_after.mp4` and `videos/pip_before_after.mp4` (buggy left, fixed right), or the full-length `videos/*_full.mp4` renders.

**Important:** the original `track0_*`/`track3_*` stack/pip renders contain
engine defects (a statue false positive as second speaker, the same anchor
duplicated across bands, and up-to-41x digital zoom blur). Read
[`../EXAMPLES_FINDINGS.md`](../EXAMPLES_FINDINGS.md) for the forensic
details. The `*_fixed.png` frames show the corrected behaviour; see also
`track1_statue_false_positive.png` (annotated detection boxes exposing the
framed-photo false positive that became the fake second speaker).
