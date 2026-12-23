"""Show the capsule and the edge glow, using your settings and a made-up voice.

    python tools/preview.py

Nothing is recorded. Close it with Ctrl+C, or wait for it to finish.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import glow  # noqa: E402
from localflow.config import Settings  # noqa: E402
from localflow.overlay import WaveOverlay  # noqa: E402

SCENES = [  # state, how loud the voice is, seconds, description
    ("ready", 0.0, 2, "waiting"),
    ("recording", 0.0, 2, "listening, and nobody is talking"),
    ("recording", 0.5, 4, "talking"),
    ("recording", 0.0, 2, "a pause"),
    ("recording", 1.0, 4, "talking loudly"),
    ("transcribing", 0.0, 3, "transcribing"),
    ("ready", 0.0, 5, "done"),
]


def main() -> None:
    settings = Settings.load()
    volume = 0.0

    def level() -> float:
        now = time.perf_counter()
        syllables = abs(math.sin(now * 5.5)) ** 1.6
        return volume * syllables * (0.75 + 0.25 * math.sin(now * 1.7))

    glow.enable_dpi_awareness()
    border = glow.BorderGlow(
        level,
        opacity=settings.glow_opacity,
        thickness=settings.glow_thickness,
        all_monitors=settings.glow_monitors == "all",
        sweep_from=settings.glow_sweep_from,
        sweep_seconds=settings.glow_sweep_seconds,
        linger_seconds=settings.glow_linger_seconds,
    )
    capsule = WaveOverlay(
        level, bottom_margin=settings.overlay_bottom_margin, opacity=settings.overlay_opacity
    )

    def play() -> None:
        nonlocal volume
        for state, loudness, seconds, description in SCENES:
            volume = loudness
            print(f"  {description}")
            border.set_state(state)
            capsule.set_state(state)
            time.sleep(seconds)
        capsule.stop()

    border.start()
    threading.Thread(target=play, daemon=True).start()
    try:
        capsule.run()
    except KeyboardInterrupt:
        pass
    finally:
        border.stop()


if __name__ == "__main__":
    main()
