"""Check that this machine can run the model: python gate_check.py

Resolves the device and model from settings.json exactly as the app does, loads
the model, and transcribes a spoken sample. Silence would not do as a
test, because the voice detector strips it and the GPU libraries are never used.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import ctranslate2
from faster_whisper import decode_audio

from localflow.asr import Transcriber
from localflow.config import Settings
from localflow.models import SAMPLE_RATE

SAMPLE = Path(__file__).resolve().parent / "tests" / "samples" / "s1.wav"
EXPECTED = "quick brown fox"


def main() -> int:
    settings = Settings.load()
    print(f"ctranslate2  {ctranslate2.__version__}")
    try:
        transcriber = Transcriber(settings.model, settings.language, settings.device)
        print(f"device       {transcriber.device}, {transcriber.device.reason}")
        print(f"model        {transcriber.spec.label}")
        print(f"             {transcriber.spec.repo} @ {transcriber.spec.revision[:12]}")
        print("loading, and downloading on the first run ...")
        started = time.perf_counter()
        transcriber.load()
    except (RuntimeError, ValueError) as exc:
        print(f"\nFAILED: {exc}")
        return 1
    print(f"loaded in    {time.perf_counter() - started:.1f}s")

    speech = transcriber.transcribe(decode_audio(str(SAMPLE), sampling_rate=SAMPLE_RATE))
    print(f"speech       {speech.text!r}")
    print(f"             {speech.audio_seconds:.1f}s decoded in {speech.decode_seconds:.2f}s "
          f"({speech.speed:.0f}x real time)")
    if EXPECTED not in speech.text.lower():
        print("\nFAILED: the sample was not transcribed correctly.")
        return 1

    print(f"\nPASSED on {transcriber.device}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
