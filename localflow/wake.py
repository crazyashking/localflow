"""Wake word detection with openWakeWord, on the CPU.

Audio arrives on the PortAudio thread and is scored on this module's own thread.
Scoring inside the audio callback would make PortAudio drop samples.
"""

from __future__ import annotations

import hashlib
import http.client
import queue
import re
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT

MODEL_DIR = PROJECT_ROOT / "models" / "wake"
CUSTOM_DIR = MODEL_DIR / "custom"  # models trained with training/

# openWakeWord's own downloader checks nothing, so the files are fetched here and
# compared with these SHA256 digests.
RELEASE_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
FEATURE_MODELS = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
}
PRETRAINED = {
    "hey_jarvis": "94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb",
    "alexa": "6ff566a01d12670e8d9e3c59da32651db1575d17272a601b7f8a39283dfbae3e",
    "hey_mycroft": "c2a311e8fa1338de89c31b3b46dc4dffd4af2f9a8d6ddead48893c2d301b1f18",
}

# The detector scores "hey plow" as high as "hey flow", so no threshold can tell
# them apart, and Whisper can. Naming the rhymes in its prompt is what stops it
# from hearing one as another. Other phrases have no such entry and are not checked.
CHECKS = {
    "hey_flow": (
        # "Plo" is for people who rhyme "plow" with "go".
        "Hey flow. Hey plo. Hey plow. Hey glow. Hey blow. Hey slow. Hey throw. Hey snow. "
        "Hey low.",
        re.compile(r"\bhey,? flo(w|e|h)?\b", re.IGNORECASE),
    ),
}

FRAME_SAMPLES = 1280  # openWakeWord scores 80ms at a time

# When the detector falls behind, new audio is dropped. Missing a wake word costs
# one repeat, and blocking the audio thread would cost recorded speech.
QUEUE_BLOCKS = 32


def phrase_label(phrase: str) -> str:
    """The phrase as a person says it: "hey_flow" gives "hey flow"."""
    return Path(phrase).stem.replace("_", " ")


def find_model(phrase: str) -> Path:
    """The model file for a phrase, downloading a pretrained one if needed."""
    if phrase in PRETRAINED:
        return _fetch(f"{phrase}_v0.1.onnx", PRETRAINED[phrase])
    path = (CUSTOM_DIR / phrase).with_suffix(".onnx")
    if not path.is_file():
        raise RuntimeError(
            f"unknown wake phrase {phrase!r}. Use {', '.join(PRETRAINED)}, "
            f"or the name of a model in {CUSTOM_DIR}"
        )
    return path


def load_model(phrase: str):
    """An openWakeWord model for one phrase."""
    from openwakeword.model import Model  # slow to import, and optional

    melspectrogram, embedding = (_fetch(*item) for item in FEATURE_MODELS.items())
    return Model(
        wakeword_models=[str(find_model(phrase))],
        melspec_model_path=str(melspectrogram),
        embedding_model_path=str(embedding),
        inference_framework="onnx",  # the default, tflite, has no Windows wheel
    )


def _fetch(filename: str, sha256: str) -> Path:
    """Download a release file unless a copy with the right digest is on disk."""
    path = MODEL_DIR / filename
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path
    try:
        with urllib.request.urlopen(f"{RELEASE_URL}/{filename}", timeout=60) as response:
            data = response.read()
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f"could not download {filename}: {exc}") from exc
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise RuntimeError(f"{filename} has digest {actual}, expected {sha256}. Not loading it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class Trigger:
    """Turns a stream of scores into detections.

    openWakeWord has its own version of this. It refuses patience and debounce
    together, and hides the score of any frame its patience rejects.
    """

    def __init__(self, threshold: float, patience: int, debounce_seconds: float):
        self.threshold = threshold
        self.patience = patience
        self.debounce_seconds = debounce_seconds
        self._above = 0
        self._blocked_until = 0.0

    def reset(self) -> None:
        self._above = 0

    def allow(self) -> None:
        """End the debounce early."""
        self._blocked_until = 0.0

    def update(self, score: float, now: float) -> bool:
        """Take one frame's score. True when the phrase was just said."""
        self._above = self._above + 1 if score >= self.threshold else 0
        if self._above < self.patience or now < self._blocked_until:
            return False
        self._above = 0
        self._blocked_until = now + self.debounce_seconds
        return True


class WakeListener:
    """Calls on_wake, on the detector thread, when it hears the phrase."""

    def __init__(
        self,
        on_wake: Callable[[], None],
        phrase: str,
        threshold: float,
        patience: int,
        debounce_seconds: float,
    ):
        self.on_wake = on_wake
        self.phrase = phrase
        self.last_score = 0.0
        self.dropped_blocks = 0

        self._model = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=QUEUE_BLOCKS)
        self._leftover = np.empty(0, dtype=np.int16)
        self._trigger = Trigger(threshold, patience, debounce_seconds)
        self._muted = threading.Event()
        self._reset_due = threading.Event()
        self._stopping = threading.Event()

    def load(self) -> None:
        self._model = load_model(self.phrase)

    def feed(self, block: np.ndarray) -> None:
        """Queue one block of float32 audio. Called on the PortAudio thread."""
        if self._model is None or self._muted.is_set():
            return
        # openWakeWord takes 16-bit samples, and a value past 1.0 would wrap.
        pcm = (np.clip(block, -1.0, 1.0) * 32767.0).astype(np.int16)
        try:
            self._queue.put_nowait(pcm)
        except queue.Full:
            self.dropped_blocks += 1

    def run(self) -> None:
        """Score queued audio until stop()."""
        while not self._stopping.is_set():
            try:
                block = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._process(block)

    def _process(self, block: np.ndarray) -> None:
        if self._reset_due.is_set():
            self._reset_due.clear()
            self._model.reset()
            self._leftover = np.empty(0, dtype=np.int16)
            self._trigger.reset()

        audio = np.concatenate((self._leftover, block))
        whole = len(audio) - len(audio) % FRAME_SAMPLES
        self._leftover = audio[whole:]
        for frame in audio[:whole].reshape(-1, FRAME_SAMPLES):
            self.last_score = max(self._model.predict(frame).values())
            if self._trigger.update(self.last_score, time.monotonic()):
                try:
                    self.on_wake()
                except Exception as exc:  # or the detector would stop for good
                    print(f"\n[wake] callback error: {exc!r}")

    def reject(self) -> None:
        """The last detection was wrong, so the real phrase may follow at once."""
        self._trigger.allow()

    def mute(self) -> None:
        """Stop listening while a recording runs, and drop what is queued."""
        self._muted.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def unmute(self) -> None:
        """Listen again from a clean slate."""
        # The detector thread does the reset. It takes about 35ms, and this can be
        # called from the keyboard hook, which holds up every key while it runs.
        self._reset_due.set()
        self._muted.clear()

    def stop(self) -> None:
        self._stopping.set()
