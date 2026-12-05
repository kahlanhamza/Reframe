import numpy as np

from reframe.decision.layout_planner import (
    LayoutConfig,
    LayoutSegment,
    plan_layout,
)
from reframe.render.layout_renderer import band_rects, pip_rect, LayoutRenderConfig
from reframe.types import FaceTrack, Shot, VideoPerception


def _perception(n, tracks_scores):
    """tracks_scores: list of (tid, boxes_dict, score_array)."""
    tracks = [FaceTrack(track_id=tid, boxes=boxes) for tid, boxes, _ in tracks_scores]
    scores = {tid: s for tid, _, s in tracks_scores}
    return VideoPerception(video_id="v", fps=25.0, width=1280, height=720,
                           n_frames=n, shots=[Shot(0, n)], tracks=tracks,
                           speaker_scores=scores)


def _boxes_span(n, frames):
    boxes = {f: (100.0, 100.0, 200.0, 200.0) for f in range(n) if f in set(frames)}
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
        (0, _boxes_span(n, range(n)), both),
        (1, _boxes_span(n, range(n)), both * 0.9),
    ])
    segs = plan_layout(p)
    assert all(s.mode == "stack" and s.tracks == [0, 1] for s in segs)


def test_pip_for_quiet_secondary():
    n = 200
    p = _perception(n, [
        (0, _boxes_span(n, range(n)), np.ones(n)),
        (1, _boxes_span(n, range(n)), np.ones(n) * 0.2),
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
