import time
import tkinter as tk
from pathlib import Path

import pytest
from faster_whisper import decode_audio

from localflow.asr import Transcriber
from localflow.models import SAMPLE_RATE

SAMPLES = Path(__file__).parent / "samples"


@pytest.fixture(scope="session")
def transcriber():
    transcriber = Transcriber()
    transcriber.load()
    return transcriber


@pytest.fixture
def windows(monkeypatch):
    """Needed by tests that open Tk windows.

    Tcl now and then fails to read its own startup files when one process opens
    many windows. The app only ever opens one.
    """
    create = tk.Tk

    def create_with_retry():
        for _ in range(3):
            try:
                return create()
            except tk.TclError:
                time.sleep(0.2)
        return create()

    monkeypatch.setattr(tk, "Tk", create_with_retry)


@pytest.fixture
def sample():
    """Loads one of the bundled clips by name. They are read by a Windows voice."""
    return lambda name: decode_audio(str(SAMPLES / f"{name}.wav"), sampling_rate=SAMPLE_RATE)
