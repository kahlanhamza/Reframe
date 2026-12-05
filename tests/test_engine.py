"""Unit tests: smoothing, turn segmentation, path planner, metrics, tracker."""

import numpy as np
from pathlib import Path
import pytest

from reframe.decision.smoothing import ema, ema_with_resets, limit_velocity
from reframe.decision.turn_segmentation import segment_turns, turns_to_frame_speaker
from reframe.decision.path_planner import PathPlannerConfig, plan_crop_path
from reframe.eval.metrics import iou, mean_iou, path_jitter, completeness, switch_latency
from reframe.perception.face_tracking import SimpleIoUTracker
from reframe.types import (
    FaceTrack,
    Shot,
    VideoPerception,
    save_perception,
    load_perception,
    save_crop_path,
    load_crop_path,
    CropPath,
)


# ---------------------------------------------------------------- smoothing

def test_ema_converges_and_lags():
    v = np.zeros((10, 1))
    v[3:] = 10.0
    out = ema(v, alpha=0.5)
    assert out[0] == 0.0
    assert out[9] < 10.0 and out[9] > 9.0  # converged but lagging
    assert all(np.diff(out[:, 0]) >= -1e-12)  # monotone rise


def test_ema_resets_jump():
    v = np.zeros((6, 1))
    v[3:] = 100.0
    reset = np.array([False, False, False, True, False, False])
    out = ema_with_resets(v, alpha=0.1, reset_mask=reset)
    assert out[3] == 100.0  # snapped at the cut


def test_velocity_limit():
    v = np.array([[0.0], [100.0]])
    out = limit_velocity(v, max_step=5.0)
    assert out[1, 0] == 5.0


# ------------------------------------------------------- turn segmentation

def _scores(track_a, track_b, n):
    return {
        0: np.array(track_a, dtype=np.float64)[:n],
        1: np.array(track_b, dtype=np.float64)[:n],
    }


def test_hysteresis_holds_speaker_through_flicker():
    n = 60
    a = [0.9] * 20 + [0.9, 0.95, 0.9, 0.95, 0.9] + [0.9] * 35
    b = [0.2] * 20 + [0.85, 0.2, 0.88, 0.2, 0.86] + [0.2] * 35
    turns = segment_turns(_scores(a, b, n), n, min_turn_frames=12, margin=0.15)
    spk = turns_to_frame_speaker(turns, n)
    assert set(spk) == {0}  # flickers never flipped the turn


def test_switch_happens_after_sustained_change():
    n = 60
    a = [0.9] * 30 + [0.1] * 30
    b = [0.1] * 30 + [0.9] * 30
    turns = segment_turns(_scores(a, b, n), n, min_turn_frames=12, margin=0.15)
    spk = turns_to_frame_speaker(turns, n)
    assert spk[0] == 0 and spk[-1] == 1
    switch = int(np.argmax(spk == 1))
    assert 30 <= switch <= 30 + 12  # switched within the hysteresis window
    assert len(turns) == 2


def test_short_interjection_merged():
    n = 90
    a = [0.9] * 40 + [0.9] * 10 + [0.9] * 40
    b = [0.1] * 40 + [0.95] * 10 + [0.1] * 40
    turns = segment_turns(_scores(a, b, n), n, min_turn_frames=12)
    spk = turns_to_frame_speaker(turns, n)
    assert set(spk) == {0}  # 10-frame interjection absorbed


# ------------------------------------------------------------ path planner

def _perception_two_speakers(n=120, w=1920, h=1080):
    # Speaker 0 on the left, speaker 1 on the right; hard switch at frame 60.
    left = FaceTrack(0, {f: (300.0, 200.0, 500.0, 600.0) for f in range(n)})
    right = FaceTrack(1, {f: (1400.0, 200.0, 1600.0, 600.0) for f in range(n)})
    scores = {
        0: np.array([0.9] * 60 + [0.05] * 60, dtype=np.float64),
        1: np.array([0.05] * 60 + [0.9] * 60, dtype=np.float64),
    }
    return VideoPerception(
        video_id="t", fps=25.0, width=w, height=h, n_frames=n,
        shots=[Shot(0, n)], tracks=[left, right], speaker_scores=scores,
    )


def test_planner_follows_speaker_and_stays_in_bounds():
    p = _perception_two_speakers()
    path = plan_crop_path(p, PathPlannerConfig())
    f0 = path.frames[0]
    fN = path.frames[-1]
    # Early: crop centered near left speaker; late: near right speaker.
    assert f0[0] < p.width / 2
    assert fN[0] > p.width / 2
    # In-bounds and correct ratio everywhere.
    for x1, y1, x2, y2 in path.frames:
        assert 0 <= x1 < x2 <= p.width
        assert 0 <= y1 < y2 <= p.height
        assert abs((x2 - x1) / (y2 - y1) - 9 / 16) < 0.02


def test_planner_never_teleports():
    p = _perception_two_speakers()
    cfg = PathPlannerConfig(max_velocity=0.01)
    path = plan_crop_path(p, cfg)
    centers = path.frames[:, :2] + (path.frames[:, 2:] - path.frames[:, :2]) / 2
    step = np.abs(np.diff(centers, axis=0)).max()
    assert step <= 0.012 * p.width  # within velocity cap (+ tiny numeric slack)


def test_planner_defaults_to_largest_face_without_scores():
    p = _perception_two_speakers()
    p.speaker_scores = {}
    path = plan_crop_path(p, PathPlannerConfig())
    assert np.isfinite(path.frames).all()


# ------------------------------------------------------------------ metrics

def test_iou_basics():
    a = np.array([0, 0, 10, 10], dtype=np.float64)
    assert iou(a, a) == 1.0
    assert iou(a, np.array([20, 20, 30, 30], dtype=np.float64)) == 0.0
    b = np.array([5, 0, 15, 10], dtype=np.float64)
    assert abs(iou(a, b) - (50.0 / 150.0)) < 1e-9


def test_jitter_zero_for_static_path():
    n = 50
    static = np.tile(np.array([100.0, 0.0, 500.0, 1000.0]), (n, 1))
    assert path_jitter(static) == 0.0


def test_switch_latency():
    gt = np.array([0] * 10 + [1] * 10)
    pred = np.array([0] * 12 + [1] * 8)
    assert switch_latency(pred, gt) == 2.0


def test_completeness_full_and_cut():
    crop = np.array([[0, 0, 100, 100]], dtype=np.float64)
    inside = np.array([[25, 25, 75, 75]], dtype=np.float64)
    outside = np.array([[90, 90, 150, 150]], dtype=np.float64)
    assert completeness(crop, inside) == pytest.approx(1.0)
    assert completeness(crop, outside) == pytest.approx(100.0 / (60 * 60))


# ------------------------------------------------------------------ tracker

def test_tracker_links_and_splits():
    dets = [
        [(100, 100, 200, 200)],
        [(102, 100, 202, 200)],  # same face, slight move -> track 0
        [(900, 100, 1000, 200)],  # new face far away -> track 1
        [(900, 102, 1000, 202), (104, 100, 204, 200)],
    ]
    tracks = SimpleIoUTracker().track(dets)
    assert len(tracks) == 2
    t0 = next(t for t in tracks if 0 in t.boxes)
    assert 1 in t0.boxes and 3 in t0.boxes


# --------------------------------------------------------------- persistence

def test_perception_roundtrip(tmp_path):
    p = _perception_two_speakers()
    f = tmp_path / "p.npz"
    save_perception(p, f)
    q = load_perception(f)
    assert q.n_frames == p.n_frames and len(q.tracks) == 2
    assert np.allclose(q.speaker_scores[0], p.speaker_scores[0])
    assert q.track(0).boxes[0] == p.track(0).boxes[0]


def test_crop_path_roundtrip(tmp_path):
    c = CropPath(frames=np.array([[0, 0, 100, 200]], dtype=np.float64),
                 target_w=100, target_h=200)
    f = tmp_path / "c.npz"
    save_crop_path(c, f)
    d = load_crop_path(f)
    assert np.allclose(d.frames, c.frames) and d.target_w == 100


def test_render_frames_cv2_roundtrip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from reframe.render.crop_renderer import render_frames_cv2

    src = tmp_path / "in.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert w.isOpened()
    for i in range(6):
        frame = np.zeros((48, 64, 3), np.uint8)
        frame[:, :, i % 3] = 255
        w.write(frame)
    w.release()

    frames = np.stack([np.array([8.0, 4.0, 40.0, 28.0])] * 6)
    crop = CropPath(frames=frames, target_w=32, target_h=24)
    out = render_frames_cv2(src, crop, tmp_path / "out.avi", fps=10.0)
    assert out.exists()

    cap = cv2.VideoCapture(str(out))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n == 6


def _retargetvid_fixture(repo: Path):
    import numpy as np

    n = 6
    boxes = [[10, 0, 130, 360], [12, 0, 132, 360]]  # 2 frames, 120 wide
    ann = repo / "annotations"
    for i in range(1, n + 1):
        d = ann / f"annotator_{i}"
        d.mkdir(parents=True, exist_ok=True)
        rows = [",".join(map(str, b)) for b in boxes]
        (d / "001_1-3.txt").write_text("\n".join(rows) + "\n")
    res = repo / "results" / "fixed"
    res.mkdir(parents=True)
    (res / "001_1-3.txt").write_text("\n".join(",".join(map(str, b)) for b in boxes) + "\n")


def test_retargetvid_loader(tmp_path):
    from reframe.eval.retargetvid import RetargetVidLoader, iou_paper_convention

    a = np.array([[0.0, 0, 9, 9]])
    assert iou_paper_convention(a, a)[0] == 1.0
    assert iou_paper_convention(a, np.array([[10.0, 0, 19, 9]]))[0] == 0.0

    repo = tmp_path / "RetargetVid"
    (repo / "annotations").mkdir(parents=True)
    _retargetvid_fixture(repo)
    loader = RetargetVidLoader(repo)
    s = loader.score_run("fixed", "1-3")
    assert s["n_videos"] == 1 and s["n_missing"] == 199
    assert s["mean_iou"] == 1.0


def test_merge_short_turns_edge_positions():
    from reframe.decision.turn_segmentation import _merge_short_turns
    from reframe.types import Turn

    for turns in (
        [Turn(0, 0, 20), Turn(1, 20, 26), Turn(2, 26, 30)],  # shortest last
        [Turn(0, 0, 4), Turn(1, 4, 24), Turn(2, 24, 30)],    # shortest first
        [Turn(0, 0, 15), Turn(1, 15, 20), Turn(2, 20, 30)],  # shortest mid
    ):
        scores = np.zeros((3, 30))
        for t in turns:
            scores[t.track_id, t.start:t.end] = 0.9
        out = _merge_short_turns(list(turns), 10, scores, [0, 1, 2], 3)
        spans = [(t.track_id, t.start, t.end) for t in out]
        assert spans == sorted(spans)
        assert all(spans[i][2] == spans[i + 1][1] for i in range(len(spans) - 1))


def _gate_perception():
    boxes = {f: (200.0, 100.0, 260.0, 180.0) for f in range(12)}
    t = FaceTrack(track_id=0, boxes=boxes)
    p = VideoPerception(video_id="g", fps=25, width=640, height=360, n_frames=12,
                        shots=[Shot(0, 12)], tracks=[t])
    p.speaker_scores = {0: np.full(12, 0.9)}
    return p


def test_planner_gates():
    p = _gate_perception()
    base = dict(target_ratio=1 / 3, fill_short_side=True)
    crop = plan_crop_path(p, PathPlannerConfig(**base, max_tracks_for_follow=6))
    assert crop.frames[0, 2] - crop.frames[0, 0] == 120
    assert abs((crop.frames[0, 0] + crop.frames[0, 2]) / 2 - 230) < 15

    sparse = _gate_perception()
    sparse.tracks[0].boxes = {f: (200.0, 100.0, 260.0, 180.0) for f in range(3)}
    center = plan_crop_path(sparse, PathPlannerConfig(**base, min_dominant_coverage=0.6))
    assert abs((center.frames[0, 0] + center.frames[0, 2]) / 2 - 320) < 1

    blended = plan_crop_path(p, PathPlannerConfig(**base, center_blend=0.5))
    cx = (blended.frames[0, 0] + blended.frames[0, 2]) / 2
    assert 260 < cx < 300
