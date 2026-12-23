import time
from types import SimpleNamespace

import numpy as np
from faster_whisper import decode_audio
from win32com.client import Dispatch

from localflow.audio import BLOCKSIZE
from localflow.models import SAMPLE_RATE

LOUD = 0.25
SILENT = 0.0


def feed(recorder, blocks, amplitude=LOUD, overflow=False):
    """Push audio through the recorder's real callback."""
    samples = np.full((BLOCKSIZE, 1), amplitude, dtype=np.float32)
    for _ in range(blocks):
        recorder._callback(samples, BLOCKSIZE, None, SimpleNamespace(input_overflow=overflow))
    samples[:] = 0  # PortAudio reuses its buffer too


def wait_for(condition, timeout=3):
    """Poll until condition() is true. Returns whether it ever was."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def speak(xml, path, rate=0):
    """Text, with optional SAPI tags, read by the default Windows voice."""
    stream = Dispatch("SAPI.SpFileStream")
    stream.Format.Type = 18  # 16 kHz, 16-bit, mono
    stream.Open(str(path), 3)  # create for writing
    voice = Dispatch("SAPI.SpVoice")
    voice.AudioOutputStream = stream
    voice.Rate = rate
    voice.Speak(xml, 8)  # the text is XML
    stream.Close()
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)
