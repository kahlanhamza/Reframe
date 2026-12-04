# %% [markdown]
# # Stage 1 — Perception: shot detection + face detection/tracking
#
# Kaggle setup:
# 1. Upload your eval source clips as a private Dataset, e.g. `youruser/eval-clips`
#    (clips land under /kaggle/input/datasets/youruser/eval-clips/ — Kaggle
#    auto-unzips uploads and mounts datasets at /kaggle/input/datasets/<user>/<slug>/).
# 3. Run top to bottom; outputs land in /kaggle/working/stage1_tracks.
# 4. "Save Version" -> output becomes a Dataset you reference in later stages.
#
# GPU budget: ~2-6 s of GPU per minute of video at 720p. Run once per corpus
# version; every later iteration reuses the cached npz files.

# %% (cell 1) — install + engine loader
# !pip -q install scenedetect insightface onnxruntime-gpu yt-dlp
#
# NOTE on Kaggle dataset mounting (verified empirically):
#   - Datasets auto-UNZIP on upload; do not expect a .zip file.
#   - Path layout: /kaggle/input/datasets/<user>/<slug>/<contents>
#     e.g. the reframe-engine dataset's src/ lands at
#     /kaggle/input/datasets/youruser/reframe-engine/src
#   - Mounting can lag a few seconds after kernel start: retry.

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

INPUT_DIR = Path("/kaggle/input/eval-clips")
OUT_DIR = Path("/kaggle/working/stage1_tracks")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% (cell 2) — shot detection (CPU) with PySceneDetect
import numpy as np
from scenedetect import detect, ContentDetector

def detect_shots(video_path: Path):
    scenes = detect(str(video_path), ContentDetector(threshold=27.0))
    return [(int(s.get_frames()[0]), int(s.get_frames()[1])) for s in scenes]

# %% (cell 3) — face detection + tracking (GPU) with insightface SCRFD
# SCRFD is what ByteTrack-style pipelines pair with for faces; swap in
# RetinaFace if you need higher recall on tiny faces.
import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

from reframe.perception.face_tracking import SimpleIoUTracker
from reframe.types import FaceTrack, VideoPerception
from reframe import types as T

def process_video(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    shots = detect_shots(video_path)

    # Decode once; sample every frame (720p is fine; downscale to det_size inside).
    frames = []
    dets_by_frame = []
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        bgr = frame
        faces = app.get(bgr[:, :, ::-1])  # insightface expects RGB
        boxes = [(float(b.bbox[0]), float(b.bbox[1]), float(b.bbox[2]), float(b.bbox[3]))
                 for b in faces]
        dets_by_frame.append(boxes)
        f += 1
    cap.release()

    tracker = SimpleIoUTracker(iou_threshold=0.3)
    tracks = tracker.track(dets_by_frame)
    # Re-id contiguous track ids
    for i, t in enumerate(tracks):
        t.track_id = i

    perception = VideoPerception(
        video_id=video_path.stem, fps=fps, width=width, height=height,
        n_frames=len(dets_by_frame),
        shots=[T.Shot(a, b) for a, b in shots] or [T.Shot(0, len(dets_by_frame))],
        tracks=tracks,
    )
    return perception

# %% (cell 4) — batch + cache
for video_path in sorted(INPUT_DIR.glob("**/*.mp4")):
    print("processing", video_path.name)
    perception = process_video(video_path)
    T.save_perception(perception, OUT_DIR / f"{perception.video_id}.npz")
    print("  saved", perception.video_id, f"({perception.n_frames} frames, {len(perception.tracks)} tracks)")
print("done ->", OUT_DIR)
