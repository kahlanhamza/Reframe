import numpy as np

from reframe.perception.loconet_asd import (
    Window,
    crop_face,
    plan_windows,
    select_slots,
    select_speaker_tracks,
)
from reframe.types import FaceTrack, Shot, VideoPerception


def _track(tid, boxes, n):
    return FaceTrack(track_id=tid, boxes={i: tuple(b) for i, b in enumerate(boxes)})


def test_plan_windows_exact_multiple():
    assert plan_windows(400) == [Window(0, 200), Window(200, 400)]


def test_plan_windows_short_tail():
    assert plan_windows(250) == [Window(0, 200), Window(200, 250)]


def test_plan_windows_empty_and_short():
    assert plan_windows(0) == []
    assert plan_windows(50) == [Window(0, 50)]


def test_select_slots_prefers_largest_context_area():
    n = 10
    big = np.full((n, 4), np.nan)
    big[:, :] = [0, 0, 100, 100]
    small = np.full((n, 4), np.nan)
    small[:, :] = [0, 0, 20, 20]
    areas = np.stack([np.ones(n), np.full(n, 10000.0), np.full(n, 400.0)])
    slots = select_slots(areas, 0, n, target_idx=0)
    assert slots[0] == 0
    assert 1 in slots and 2 in slots


def test_select_slots_dedups_target_when_alone():
    n = 5
    areas = np.stack([np.ones(n)])
    slots = select_slots(areas, 0, n, target_idx=0)
    assert slots == [0, 0, 0]


def test_crop_face_valid_box():
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    frame[10:50, 20:60] = 255
    crop = crop_face(frame, np.array([20.0, 10.0, 60.0, 50.0]))
    assert crop.shape == (112, 112)
    assert crop.mean() > 100


def test_crop_face_invalid_boxes_are_zeros():
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    assert (crop_face(frame, None) == 0).all()
    assert (crop_face(frame, np.array([np.nan] * 4)) == 0).all()
    assert (crop_face(frame, np.array([-50.0, -50.0, -10.0, -10.0])) == 0).all()


def test_select_speaker_tracks_filters_and_ranks():
    n = 100
    big = _track(0, np.tile([0.0, 0.0, 200.0, 200.0], (n, 1)), n)
    tiny = _track(1, np.tile([0.0, 0.0, 10.0, 10.0], (n, 1)), n)
    sparse_boxes = np.full((n, 4), np.nan)
    sparse_boxes[:3] = [0, 0, 100, 100]
    sparse = _track(2, sparse_boxes, n)
    p = VideoPerception(
        video_id="v", fps=25.0, width=640, height=480, n_frames=n,
        shots=[Shot(0, n)], tracks=[tiny, big, sparse],
    )
    picked = select_speaker_tracks(p, min_presence_ratio=0.05)
    assert picked == [0, 1]
