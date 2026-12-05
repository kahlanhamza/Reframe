"""LoCoNet active-speaker detection (CVPR 2023).

Runs the SJTUwxz/LoCoNet_ASD multiperson model over a video's face tracks and
produces per-frame speaking probabilities for the engine's decision layer.
The heavy deps (torch, the LoCoNet repo checkout and checkpoint) are only
needed when :class:`LoCoNetASD` is instantiated; the window planning, slot
selection and crop extraction helpers here are pure numpy/cv2 so they can be
unit-tested without them.

Input contract (stage-2 output): ``speaker_scores[track_id] = per-frame float
in [0, 1]`` on :class:`~reframe.types.VideoPerception`, 0.0 where the face is
absent or the track was not scored.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..types import VideoPerception

# ConvLayer in LoCoNet builds Conv2d(256, 256 * num_speakers, (num_speakers, 7));
# the released AVA checkpoint is trained with exactly this many speaker slots.
NUM_SLOTS = 3
WINDOW_FRAMES = 200
CROP_SIZE = 112


@dataclass
class Window:
    start: int
    end: int


def plan_windows(n_frames: int, window: int = WINDOW_FRAMES) -> list[Window]:
    """Non-overlapping windows covering [0, n_frames); the last one is short."""
    if n_frames <= 0:
        return []
    return [Window(s, min(s + window, n_frames)) for s in range(0, n_frames, window)]


def select_slots(
    areas: list[np.ndarray],
    start: int,
    end: int,
    target_idx: int,
    num_slots: int = NUM_SLOTS,
) -> list[int]:
    """Pick which track indices fill the model's speaker slots.

    The target track always occupies slot 0. Remaining slots go to the other
    tracks with the largest total visible area inside the window (LoCoNet uses
    co-present speakers as context). If fewer real candidates exist than
    slots, the target's crop is duplicated, mirroring the training loader.
    """
    scored = sorted(
        ((float(areas[i, start:end].sum()), i) for i in range(len(areas)) if i != target_idx),
        reverse=True,
    )
    slots = [target_idx] + [i for _, i in scored[: num_slots - 1]]
    while len(slots) < num_slots:
        slots.append(target_idx)
    return slots[:num_slots]


def crop_face(frame: np.ndarray, box: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """size x size grayscale crop for one face box; zeros when absent/invalid."""
    h, w = frame.shape[:2]
    if box is None or np.isnan(box).any():
        return np.zeros((size, size), dtype=np.uint8)
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.zeros((size, size), dtype=np.uint8)
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size))


def audio_samples_in_window(
    audio: np.ndarray, sr: int, fps: float, start: int, end: int
) -> np.ndarray:
    i0 = int(round(start / fps * sr))
    i1 = int(round(end / fps * sr))
    return audio[i0:i1]


def decode_audio_16k(video_path: str | Path, sr: int = 16000) -> np.ndarray:
    """Mono waveform at int16 scale via ffmpeg; raises if ffmpeg missing.

    LoCoNet's training loader feeds raw int16 samples (straight from
    scipy.io.wavfile) into the log-mel extractor, so the mel values here must
    keep the same scale; normalizing to [-1, 1] shifts every bin by ~9 and
    pushes the model out of distribution.
    """
    proc = subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-f", "s16le", "-ac", "1", "-ar", str(sr), "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(
            f"ffmpeg audio decode failed for {video_path}: {proc.stderr[-400:]!r}"
        )
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)


def log_mel_window(
    samples: np.ndarray, fps: float, num_frames: int, loconet_repo: str | Path
) -> np.ndarray:
    """(4 * num_frames, 64) VGGish log-mel, exactly the training loader's path."""
    if str(loconet_repo) not in sys.path:
        sys.path.insert(0, str(loconet_repo))
    from torchvggish import vggish_input

    mel = vggish_input.waveform_to_examples(
        samples, 16000, num_frames, float(fps), return_tensor=False
    )
    return np.asarray(mel, dtype=np.float32)


def select_speaker_tracks(
    perception: VideoPerception,
    min_presence_ratio: float = 0.05,
    max_tracks: int = 6,
) -> list[int]:
    """Track ids worth running ASD on, ordered by total face area."""
    n = perception.n_frames
    ranked = []
    for t in perception.tracks:
        arr = t.boxes_array(n)
        present = int((~np.isnan(arr).any(axis=1)).sum())
        if present < max(1, int(min_presence_ratio * n)):
            continue
        area = np.nansum((arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1]))
        ranked.append((float(area), t.track_id))
    ranked.sort(reverse=True)
    return [tid for _, tid in ranked[:max_tracks]]


class LoCoNetASD:
    """Sliding-window LoCoNet inference over face tracks."""

    def __init__(
        self,
        loconet_repo: str | Path,
        checkpoint: str | Path,
        device: str | None = None,
    ):
        import torch
        import torch.nn as nn

        self.torch = torch
        self.repo = Path(loconet_repo)
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        from model.loconet_encoder import locoencoder

        class _Cfg:
            class MODEL:
                NUM_SPEAKERS = NUM_SLOTS
                AV_layers = 3
                ADJUST_ATTENTION = 0

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = locoencoder(_Cfg())
        sd = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        model_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        self.net.load_state_dict(model_sd, strict=True)
        self.fc = nn.Linear(256, 2)
        self.fc.load_state_dict(
            {"weight": sd["lossAV.FC.weight"], "bias": sd["lossAV.FC.bias"]}
        )
        self.net.to(self.device).eval()
        self.fc.to(self.device).eval()

    def _forward(self, mel: np.ndarray, crops: np.ndarray) -> np.ndarray:
        """(num_slots, T) speaking probabilities; slot 0 is the target."""
        torch = self.torch
        s, t = crops.shape[:2]
        audio_feat = torch.from_numpy(mel).float()[None, None].to(self.device)
        visual_feat = torch.from_numpy(crops).float().to(self.device)
        with torch.no_grad():
            a = self.net.forward_audio_frontend(audio_feat)
            v = self.net.forward_visual_frontend(visual_feat)
            a = a.repeat(s, 1, 1)
            a, v = self.net.forward_cross_attention(a, v)
            outs = self.net.forward_audio_visual_backend(a, v, 1, s)
            logits = self.fc(outs).view(1, s, t, 2)
            probs = torch.softmax(logits, dim=-1)[0, :, :, 1]
        return probs.cpu().numpy()

    def score_video(
        self,
        video_path: str | Path,
        perception: VideoPerception,
        window: int = WINDOW_FRAMES,
    ) -> dict[int, np.ndarray]:
        """track_id -> per-frame speaking probability in [0, 1]."""
        n = perception.n_frames
        fps = perception.fps
        track_ids = [t.track_id for t in perception.tracks]
        index_of = {tid: i for i, tid in enumerate(track_ids)}
        boxes = [t.boxes_array(n) for t in perception.tracks]
        areas = np.stack(
            [
                np.where(np.isnan(b).any(axis=1), 0.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
                for b in boxes
            ]
        )

        scores = {tid: np.zeros(n, dtype=np.float64) for tid in track_ids}
        speaker_indices = [index_of[tid] for tid in select_speaker_tracks(perception)]
        if not speaker_indices:
            return scores

        audio = decode_audio_16k(video_path)
        cap = cv2.VideoCapture(str(video_path))

        for win in plan_windows(n, window):
            start, end = win.start, win.end
            got = end - start
            slot_map = {
                ti: select_slots(areas, start, end, ti) for ti in speaker_indices
            }
            needed = sorted({si for slots in slot_map.values() for si in slots})

            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            crops = {si: [] for si in needed}
            n_read = 0
            for _ in range(got):
                ok, frame = cap.read()
                if not ok:
                    break
                for si in needed:
                    crops[si].append(crop_face(frame, boxes[si][start + n_read]))
                n_read += 1
            if n_read == 0:
                continue
            got = n_read

            mel = log_mel_window(
                audio_samples_in_window(audio, 16000, fps, start, start + got),
                fps,
                got,
                self.repo,
            )
            for ti in speaker_indices:
                stack = np.stack([np.array(crops[si][:got]) for si in slot_map[ti]])
                probs = self._forward(mel, stack)
                scores[track_ids[ti]][start : start + got] = probs[0]
        cap.release()
        return scores
