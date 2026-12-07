import pytest

import numpy as np

from reframe.decision.layout_planner import (
    LayoutConfig,
    LayoutSegment,
    plan_layout,
)
from reframe.render.layout_renderer import band_rects, pip_rect, LayoutRenderConfig
from reframe.types import CropPath, FaceTrack, Shot, VideoPerception


def _perception(n, tracks_scores):
    """tracks_scores: list of (tid, boxes_dict, score_array)."""
    tracks = [FaceTrack(track_id=tid, boxes=boxes) for tid, boxes, _ in tracks_scores]
    scores = {tid: s for tid, _, s in tracks_scores}
    return VideoPerception(video_id="v", fps=25.0, width=1280, height=720,
                           n_frames=n, shots=[Shot(0, n)], tracks=tracks,
                           speaker_scores=scores)


def _boxes_span(n, frames, x=100.0, y=100.0):
    boxes = {f: (x, y, x + 100.0, y + 100.0) for f in range(n) if f in set(frames)}
    return boxes


def test_solo_when_one_speaker():
    n = 200
    p = _perception(n, [
        (0, _boxes_span(n, range(n)), np.concatenate([np.ones(100), np.zeros(100)])),
        (1, _boxes_span(n, range(n)), np.concatenate([np.zeros(100), np.ones(100)])),
    ])
    segs = plan_layout(p)
    assert all(s.mode == "solo" for s in segs)
    assert segs[0].tracks == [0]
    assert segs[-1].tracks == [1]


def test_stack_when_speakers_overlap():
    n = 200
    both = np.ones(n)
    p = _perception(n, [
        (0, _boxes_span(n, range(n), x=100.0), both),
        (1, _boxes_span(n, range(n), x=600.0), both * 0.9),
    ])
    segs = plan_layout(p)
    assert all(s.mode == "stack" and s.tracks == [0, 1] for s in segs)


def test_pip_for_quiet_secondary():
    n = 200
    p = _perception(n, [
        (0, _boxes_span(n, range(n), x=100.0), np.ones(n)),
        (1, _boxes_span(n, range(n), x=600.0), np.ones(n) * 0.2),
    ])
    segs = plan_layout(p)
    assert all(s.mode == "pip" and s.tracks == [0, 1] for s in segs)


def test_no_scores_falls_back_to_empty_solo():
    n = 100
    p = _perception(n, [(0, _boxes_span(n, range(n)), np.zeros(n))])
    segs = plan_layout(p)
    assert segs == [LayoutSegment(0, n, "solo", [])]


def test_short_blocks_are_absorbed():
    cfg = LayoutConfig(block_frames=50, min_segment_frames=150)
    n = 400
    a = np.concatenate([np.ones(160), np.zeros(40), np.ones(200)])
    b = np.concatenate([np.zeros(160), np.ones(40), np.zeros(200)])
    p = _perception(n, [(0, _boxes_span(n, range(n)), a),
                        (1, _boxes_span(n, range(n)), b)])
    segs = plan_layout(p, cfg)
    assert all(s.end - s.start >= 150 for s in segs)
    assert segs[0].start == 0 and segs[-1].end == n


def test_band_rects_respect_safe_zone():
    cfg = LayoutRenderConfig(out_w=1080, out_h=1920, safe_bottom_frac=0.18, band_gap=10)
    rects = band_rects(cfg, 2)
    assert len(rects) == 2
    (x1, y1, w1, h1), (x2, y2, w2, h2) = rects
    assert (x1, y1) == (0, 0) and w1 == 1080
    assert y2 == h1 + 10
    assert y2 + h2 <= int(1920 * 0.82)
    assert h1 == h2


def test_pip_rect_top_left_and_inside():
    cfg = LayoutRenderConfig(out_w=1080, out_h=1920, pip_width_frac=0.32, pip_margin=28)
    x, y, w, h = pip_rect(cfg)
    assert (x, y) == (28, 28)
    assert x + w < 1080 // 2
    assert y + h < 1920


# ---- regressions for the "weird examples" findings ----

def _tiny_boxes(n, frames, x=1000.0):
    """A 25px-wide box (1.95% of a 1280-wide frame): below min_track_width_frac."""
    return {f: (x, 100.0, x + 25.0, 125.0) for f in range(n) if f in set(frames)}


def test_tiny_false_positive_never_costars():
    """A framed photo / statue detection (tiny box, plausible score) must never
    become a stack/pip partner or primary -- this produced the 'second speaker
    statue' band in the published examples."""
    n = 200
    p = _perception(n, [
        (0, _boxes_span(n, range(n)), np.ones(n)),
        (1, _tiny_boxes(n, range(n)), np.ones(n) * 0.9),
    ])
    segs = plan_layout(p)
    assert all(s.mode == "solo" for s in segs)
    assert all(s.tracks in ([0], []) for s in segs)


def test_all_tiny_tracks_fall_back_to_empty_solo():
    n = 100
    p = _perception(n, [
        (0, _tiny_boxes(n, range(n)), np.ones(n)),
    ])
    segs = plan_layout(p)
    assert segs == [LayoutSegment(0, n, "solo", [])]


def test_min_crop_px_upscale_guard():
    """min_crop_px must clamp the zoom: a 47px face in a 404p frame must not
    yield a 40x digital zoom (the 'blurry mush' in the published examples)."""
    from reframe.decision.path_planner import PathPlannerConfig, plan_crop_path

    n = 60
    boxes = {f: (100.0, 300.0, 147.0, 347.0) for f in range(n)}  # 47px face
    p = VideoPerception(video_id="v", fps=25.0, width=720, height=404,
                        n_frames=n, shots=[Shot(0, n)],
                        tracks=[FaceTrack(track_id=0, boxes=boxes)],
                        speaker_scores={0: np.ones(n)})
    cfg = PathPlannerConfig(target_ratio=9 / 16, min_crop_px=480)
    crop = plan_crop_path(p, cfg)
    hs = crop.frames[:, 3] - crop.frames[:, 1]
    assert np.all(hs >= min(480, 404) - 1e-6), f"crop too tight: {hs.min():.1f}px"
    # 404p source: guard clamps to full height -> zoom capped at ~1x
    assert np.allclose(hs, 404.0)


def test_renderer_freeze_cap(tmp_path):
    """After freeze_max_frames of absence a band must show the blurred
    backdrop, not a stale face from seconds ago."""
    cv2 = pytest.importorskip("cv2")
    from reframe.render.layout_renderer import LayoutRenderConfig, render_layout
    from reframe.decision.layout_planner import LayoutSegment

    n = 60
    src = tmp_path / "in.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert w.isOpened()
    for i in range(n):
        frame = np.full((48, 64, 3), 40, np.uint8)
        frame[10:38, 20:44] = (0, 0, 255)  # static "subject" region
        w.write(frame)
    w.release()

    # track 0 visible frames 0-29 only; track 1 present whole video
    boxes0 = {f: (20.0, 10.0, 44.0, 38.0) for f in range(30)}
    boxes1 = {f: (20.0, 10.0, 44.0, 38.0) for f in range(n)}
    p = VideoPerception(video_id="v", fps=10.0, width=64, height=48,
                        n_frames=n, shots=[Shot(0, n)],
                        tracks=[FaceTrack(track_id=0, boxes=boxes0),
                                FaceTrack(track_id=1, boxes=boxes1)],
                        speaker_scores={0: np.ones(n), 1: np.ones(n) * 0.5})
    segs = [LayoutSegment(0, n, "stack", [1, 0])]
    cfg = LayoutRenderConfig(out_w=108, out_h=192, freeze_max_frames=5)
    out = render_layout(src, p, segs, tmp_path / "out.avi", fps=10.0, cfg=cfg)
    assert out.exists()

    cap = cv2.VideoCapture(str(out))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    assert len(frames) == n
    # Band geometry: usable = 192*0.82 = 157, band_h = (157-10)//2 = 73;
    # band0 rows 0:73 (track1, always present), band1 rows 83:156 (track0).
    band1 = slice(83, 156)
    # track0 is present frames 0-29. Frame 45 (absent 15 > freeze_max_frames=5)
    # must show the darkened blurred backdrop, not a stale crop.
    late = frames[45][band1, :, :].astype(float)
    early = frames[20][band1, :, :].astype(float)
    assert np.abs(late - early).mean() > 1.0, "stale frozen band never released"
    # Frame 32 (absent 2 frames <= 5): still within freeze window -> unchanged
    near = frames[32][band1, :, :].astype(float)
    assert np.abs(near - frames[29][band1, :, :].astype(float)).mean() < 1.0


def test_same_person_new_id_after_cut_never_stacks():
    """One face that jumps ID at a shot cut (same pixels, new track id) must
    never be treated as two speakers -- this duplicated the anchor in the
    published track3_stacked example."""
    n = 200
    # Track 1: same box position as track 0 for frames 100-199 (re-detected
    # face after a cut), higher score in the second half.
    boxes1 = {f: (100.0, 100.0, 200.0, 200.0) for f in range(100, 200)}
    p = _perception(n, [
        (0, _boxes_span(n, range(100)), np.concatenate([np.ones(100), np.zeros(100)])),
        (1, boxes1, np.concatenate([np.zeros(100), np.ones(100) * 0.9])),
    ])
    segs = plan_layout(p)
    assert all(s.mode == "solo" for s in segs), f"got {[(s.mode, s.tracks) for s in segs]}"
    # The two segments must each feature exactly one track
    assert [s.tracks for s in segs] == [[0], [1]]


def test_genuinely_distinct_speakers_still_feature_together():
    """Sanity: the overlap guard must not kill real two-person interviews.
    Close speakers get a duo two-shot; both must be in the same segment."""
    n = 200
    # Track 1 is at a different position (left third vs middle)
    boxes1 = {f: (10.0, 100.0, 110.0, 200.0) for f in range(n)}
    p = _perception(n, [
        (0, _boxes_span(n, range(n)), np.ones(n)),
        (1, boxes1, np.ones(n) * 0.9),
    ])
    segs = plan_layout(p)
    assert all(s.mode == "duo" and s.tracks == [0, 1] for s in segs)


# ---- duo (two-shot) layout ----

def test_duo_for_side_by_side_speakers():
    """Two people seated close together (junket-interview style) must get ONE
    full-screen two-shot, not stacked bands or a shrunk card."""
    n = 200
    # faces 160px apart in a 1280x720 frame -> union 260px wide, fits 9:16
    left = {f: (300.0, 300.0, 400.0, 400.0) for f in range(n)}
    right = {f: (460.0, 300.0, 560.0, 400.0) for f in range(n)}
    p = _perception(n, [
        (0, left, np.ones(n)),
        (1, right, np.ones(n) * 0.9),
    ])
    segs = plan_layout(p)
    assert segs, "expected segments"
    assert all(s.mode == "duo" and s.tracks == [0, 1] for s in segs), \
        f"got {[(s.mode, s.tracks) for s in segs]}"


def test_stack_when_too_far_apart_for_duo():
    """Speakers far apart can never share a vertical crop -> stack instead."""
    n = 200
    left = {f: (40.0, 300.0, 140.0, 400.0) for f in range(n)}
    right = {f: (1100.0, 300.0, 1200.0, 400.0) for f in range(n)}
    p = _perception(n, [
        (0, left, np.ones(n)),
        (1, right, np.ones(n) * 0.9),
    ])
    segs = plan_layout(p)
    assert all(s.mode == "stack" for s in segs), \
        f"got {[(s.mode, s.tracks) for s in segs]}"


def test_duo_renders_full_frame_with_both(tmp_path):
    """Renderer duo mode must produce a full-screen crop containing both faces."""
    cv2 = pytest.importorskip("cv2")
    from reframe.render.layout_renderer import LayoutRenderConfig, render_layout
    from reframe.decision.layout_planner import LayoutSegment

    n = 30
    src = tmp_path / "in.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (128, 72))
    assert w.isOpened()
    for i in range(n):
        frame = np.full((72, 128, 3), 30, np.uint8)
        frame[36:60, 40:56] = (0, 0, 255)    # "person A" region (left-center)
        frame[36:60, 70:86] = (0, 255, 0)    # "person B" region (right-center)
        w.write(frame)
    w.release()

    a = {f: (40.0, 36.0, 56.0, 60.0) for f in range(n)}
    b = {f: (70.0, 36.0, 86.0, 60.0) for f in range(n)}
    p = VideoPerception(video_id="v", fps=10.0, width=128, height=72,
                        n_frames=n, shots=[Shot(0, n)],
                        tracks=[FaceTrack(track_id=0, boxes=a),
                                FaceTrack(track_id=1, boxes=b)],
                        speaker_scores={0: np.ones(n), 1: np.ones(n) * 0.9})
    segs = [LayoutSegment(0, n, "duo", [0, 1])]
    cfg = LayoutRenderConfig(out_w=108, out_h=192, max_upscale=2.0)
    out = render_layout(src, p, segs, tmp_path / "out.avi", fps=10.0, cfg=cfg)
    assert out.exists()
    cap = cv2.VideoCapture(str(out))
    ok, img = cap.read()
    cap.release()
    assert ok
    # both colour regions must survive the crop (both people in frame)
    has_red = ((img[:, :, 2].astype(int) - img[:, :, 1]) > 60).any()
    has_green = ((img[:, :, 1].astype(int) - img[:, :, 2]) > 60).any()
    assert has_red and has_green, "duo crop lost one of the two speakers"


# ---- hysteresis + sub-pixel rendering ----

def test_mode_hysteresis_stops_flapping():
    """Alternating pip/solo blocks must hold the current mode; a mode wins
    only after mode_switch_blocks consecutive blocks."""
    n = 300
    # secondary speaks 0.2 (pip range) in a single block, then quiet, then
    # 0.2 in one block, quiet, then 0.2 for TWO consecutive blocks.
    sec = np.zeros(n)
    sec[0:50] = 0.2       # block 0: pip candidate (held, not committed)
    sec[100:150] = 0.2    # block 2: pip candidate again
    sec[200:300] = 0.2    # blocks 4+5: two consecutive -> commits
    p = _perception(n, [
        (0, _boxes_span(n, range(n), x=100.0), np.ones(n)),
        (1, _boxes_span(n, range(n), x=600.0), sec),
    ])
    cfg = LayoutConfig(block_frames=50, min_segment_frames=0, mode_switch_blocks=2)
    segs = plan_layout(p, cfg)
    modes = [(s.mode, s.start, s.end) for s in segs]
    assert modes[0][0] == "solo" and modes[0][1] == 0, modes
    # the isolated pip blocks were absorbed into the solo hold
    assert modes[0][2] >= 250, modes
    assert all(m[0] == "pip" for m in modes[1:]), modes


def test_subpixel_warp_renders_content():
    """_warp_crop with a fractional rect must keep both colour regions and
    match the integer crop closely (sub-pixel, not a different framing)."""
    cv2 = pytest.importorskip("cv2")
    from reframe.render.layout_renderer import _warp_crop

    frame = np.zeros((72, 128, 3), np.uint8)
    frame[20:50, 40:80] = (0, 0, 255)
    out = _warp_crop(frame, 39.5, 19.5, 80.5, 50.5, 82, 62)
    assert out.shape == (62, 82, 3)
    # the red region must be present, roughly filling the warp output
    red = ((out[:, :, 2].astype(int) - out[:, :, 1]) > 60).mean()
    assert red > 0.5
    # compare with integer-crop-then-resize: mean abs diff must be small
    ref = cv2.resize(frame[20:50, 40:80], (82, 62))
    # content shifted by ~0.5px; borders differ but interior must align
    d = np.abs(out[8:-8, 8:-8].astype(float) - ref[8:-8, 8:-8].astype(float)).mean()
    assert d < 12.0, d


def test_render_frames_cv2_fractional_paths(tmp_path):
    """The full-screen renderer must accept fractional crop rects."""
    cv2 = pytest.importorskip("cv2")
    from reframe.render.crop_renderer import render_frames_cv2

    src = tmp_path / "in.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert w.isOpened()
    for i in range(6):
        frame = np.full((48, 64, 3), 50, np.uint8)
        frame[10:38, 20:44] = (0, 0, 255)
        w.write(frame)
    w.release()
    # fractional path: w/h drift by 0.5px per frame
    frames = np.stack([np.array([8.0 + 0.1 * k, 4.0, 40.0 + 0.1 * k, 28.0])
                       for k in range(6)])
    crop = CropPath(frames=frames, target_w=32, target_h=24)
    out = render_frames_cv2(src, crop, tmp_path / "out.avi", fps=10.0)
    assert out.exists() and out.stat().st_size > 0
