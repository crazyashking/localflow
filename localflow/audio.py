"""Microphone capture as 16 kHz mono float32, which Whisper takes without resampling.

The stream opens once at startup and stays open, so a recording starts on the
key press instead of waiting for the device.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np
import sounddevice as sd

from .models import SAMPLE_RATE

BLOCKSIZE = 1024  # 64ms

# About two seconds of idle audio, so that a wake phrase can be checked and its
# recording can start in the past.
PREROLL_BLOCKS = 2 * SAMPLE_RATE // BLOCKSIZE

# Applied to the meter level. Below 1.0 it lifts quiet speech off the floor.
LEVEL_CURVE = 0.55

# Share of maxed-out samples above which a clip is worth warning about.
CLIPPING_LIMIT = 0.001


class Recorder:
    def __init__(
        self,
        device: str | int | None = None,
        max_seconds: float = 600,
        min_seconds: float = 0.3,
        level_ceiling: float = 0.14,
        on_block: Callable[[np.ndarray], None] | None = None,
    ):
        self.device = device
        self.max_seconds = max_seconds
        self.min_seconds = min_seconds
        self.level_ceiling = max(level_ceiling, 1e-3)
        # Gets every block, recording or not. It runs on the PortAudio thread, so
        # it must return at once.
        self.on_block = on_block

        self.recording = False
        self.overflowed = False  # PortAudio dropped input during this recording
        self.hit_cap = False  # this recording ran past max_seconds
        self.last_block = 0.0  # time.monotonic() of the last audio to arrive

        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._preroll: deque[np.ndarray] = deque(maxlen=PREROLL_BLOCKS)
        self._level = 0.0
        self._stream: sd.InputStream | None = None

    def open(self) -> None:
        """Start listening. Raises RuntimeError if the microphone is missing or refuses."""
        try:
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=BLOCKSIZE,
                device=_find_device(self.device),
                callback=self._callback,
                # The callback waits for the GIL. A deep buffer keeps a late one
                # from dropping samples while the overlays draw.
                latency="high",
            )
            self._stream.start()
        except Exception as exc:
            raise RuntimeError(f"could not open the microphone: {exc}") from exc

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()

    def reopen(self) -> None:
        """Start again after the microphone went away. Raises RuntimeError if it is not back."""
        self._level = 0.0  # or a wake recording would wait for the old level to drop
        self.close()
        # PortAudio lists the devices once, when it starts, so it has to restart.
        with contextlib.suppress(sd.PortAudioError):  # already stopped by a failed attempt
            sd._terminate()
        try:
            sd._initialize()
        except sd.PortAudioError as exc:
            raise RuntimeError(f"could not restart audio: {exc}") from exc
        self.open()

    def _callback(self, indata, _frames, _time, status) -> None:
        if status.input_overflow:
            self.overflowed = True
        self.last_block = time.monotonic()
        block = indata[:, 0].copy()

        # Fast attack and slow release, so the meter snaps up and eases down.
        rms = float(np.sqrt(np.mean(block * block)))
        self._level += (rms - self._level) * (0.55 if rms > self._level else 0.12)

        if self.on_block is not None:
            self.on_block(block)

        with self._lock:
            if not self.recording:
                self._preroll.append(block)
            elif len(self._frames) * BLOCKSIZE < self.max_seconds * SAMPLE_RATE:
                self._frames.append(block)
            else:
                self.hit_cap = True

    def recent(self) -> np.ndarray:
        """The idle audio held in memory, oldest first."""
        with self._lock:
            return np.concatenate([np.empty(0, dtype=np.float32), *self._preroll])

    def begin(self, preroll_seconds: float = 0.0) -> None:
        """Start recording, opening with the last preroll_seconds of idle audio."""
        blocks = math.ceil(preroll_seconds * SAMPLE_RATE / BLOCKSIZE)
        with self._lock:
            self._frames = list(self._preroll)[-blocks:] if blocks > 0 else []
            self._preroll.clear()
            self.overflowed = False
            self.hit_cap = False
            self.recording = True

    def end(self) -> np.ndarray | None:
        """Stop, and return the audio, or None if it is shorter than min_seconds."""
        with self._lock:
            self.recording = False
            frames, self._frames = self._frames, []
        if not frames or len(frames) * BLOCKSIZE < self.min_seconds * SAMPLE_RATE:
            return None
        return np.concatenate(frames)

    @property
    def live_level(self) -> float:
        """Smoothed loudness from 0 to 1, where level_ceiling is full scale."""
        return min(self._level / self.level_ceiling, 1.0) ** LEVEL_CURVE


def clipped_fraction(clip: np.ndarray) -> float:
    """How much of a clip is maxed out. Clipped audio hurts accuracy badly."""
    return float(np.mean(np.abs(clip) >= 0.999))


def input_devices() -> list[tuple[int, str]]:
    return [
        (index, info["name"])
        for index, info in enumerate(sd.query_devices())
        if info["max_input_channels"] > 0
    ]


def _find_device(device: str | int | None) -> int | None:
    """Turn part of a device name into its index."""
    if not isinstance(device, str):
        return device
    devices = input_devices()
    for index, name in devices:
        if device.lower() in name.lower():
            return index
    available = "\n".join(f"  [{index}] {name}" for index, name in devices)
    raise RuntimeError(f"no microphone matches {device!r}. Available:\n{available}")
