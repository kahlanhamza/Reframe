"""Tests for the one-command CLI: audio mux round-trip."""

import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from reframe.cli import mux_audio


def _write_tiny_video(path: Path, w: int = 108, h: int = 192, frames: int = 10) -> None:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    assert vw.isOpened()
    for i in range(frames):
        frame = np.full((h, w, 3), (i * 25 % 255, 60, 120), dtype=np.uint8)
        vw.write(frame)
    vw.release()


def _write_tiny_wav(path: Path, seconds: float = 1.0, rate: int = 8000) -> None:
    t = np.linspace(0.0, seconds, int(rate * seconds), endpoint=False)
    samples = (np.sin(2 * np.pi * 440.0 * t) * 12000).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(samples.tobytes())


pytest.importorskip("imageio_ffmpeg")


def test_mux_audio_attaches_sound_track(tmp_path: Path) -> None:
    silent = tmp_path / "silent.mp4"
    wav = tmp_path / "audio.wav"
    _write_tiny_video(silent)
    _write_tiny_wav(wav)

    out = mux_audio(silent, wav, tmp_path / "final.mp4")
    assert out.is_file() and out.stat().st_size > silent.stat().st_size

    import imageio_ffmpeg
    import json
    import subprocess

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run(
        [ff, "-i", str(out), "-f", "null", "-"],
        capture_output=True, text=True,
    )
    assert "Audio" in r.stderr, "muxed output must contain an audio stream"
    assert "108x192" in r.stderr


def test_mux_audio_without_source_sound_still_produces_video(tmp_path: Path) -> None:
    silent = tmp_path / "silent.mp4"
    _write_tiny_video(silent)

    # A source that exists but carries no audio stream (cv2-written mp4).
    out = mux_audio(silent, silent, tmp_path / "noaudio.mp4")
    assert out.is_file() and out.stat().st_size > 0
