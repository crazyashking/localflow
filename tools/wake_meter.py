"""Watch what the wake word detector scores you, to choose wake_threshold.

    python tools/wake_meter.py                say the phrase and read the score
    python tools/wake_meter.py --minutes 60   leave it running and never say it

The second form counts false starts. Nothing is transcribed or typed.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import audio, wake  # noqa: E402
from localflow.config import Settings  # noqa: E402


def main() -> None:
    settings = Settings.load()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phrase", default=settings.wake_phrase)
    parser.add_argument("--threshold", type=float, default=settings.wake_threshold)
    parser.add_argument("--minutes", type=float, default=float("inf"))
    args = parser.parse_args()

    hits = 0

    def on_wake() -> None:
        nonlocal hits
        hits += 1
        print(f"\r  heard it at {time.strftime('%H:%M:%S')}, "
              f"score {listener.last_score:.2f}{' ' * 40}")

    listener = wake.WakeListener(
        on_wake,
        phrase=args.phrase,
        threshold=args.threshold,
        patience=settings.wake_patience,
        debounce_seconds=settings.wake_debounce_seconds,
    )
    listener.load()
    recorder = audio.Recorder(settings.input_device, on_block=listener.feed)
    recorder.open()
    threading.Thread(target=listener.run, daemon=True).start()

    print(f'Listening for "{wake.phrase_label(args.phrase)}" at threshold {args.threshold}. '
          "Ctrl+C to stop.\n")
    started = time.monotonic()
    best_score = loudest = 0.0
    try:
        while time.monotonic() - started < args.minutes * 60:
            best_score = max(best_score, listener.last_score)
            loudest = max(loudest, recorder.live_level)
            bar = "#" * int(listener.last_score * 30)
            print(f"\r  mic {recorder.live_level:.2f}  score {listener.last_score:.2f} "
                  f"|{bar:.<30}| best {best_score:.2f}", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        recorder.close()

    hours = (time.monotonic() - started) / 3600
    print(f"\n\n{hits} detection(s) in {hours * 60:.1f} minutes, {hits / hours:.1f} per hour. "
          f"Best score {best_score:.2f}.")
    if loudest < 0.05:
        print("The microphone heard almost nothing. Check input_device in settings.json.")
    if listener.dropped_blocks:
        print(f"The detector fell behind and missed {listener.dropped_blocks} blocks of audio.")


if __name__ == "__main__":
    main()
