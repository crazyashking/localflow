"""What the capsule and the edge glow share: state colours, and whether you are talking."""

from __future__ import annotations

import colorsys

from .endpoint import SPEECH_OFF, SPEECH_ON

HSV = tuple[float, float, float]

# How often both reassert that they are topmost. Any window that asks to be
# topmost later goes above them.
TOPMOST_INTERVAL_S = 2.0

# Frames to stay "speaking" after the level drops, to bridge the gaps in speech.
SPEECH_HANG_FRAMES = 12


def from_hex(value: str) -> HSV:
    r, g, b = bytes.fromhex(value.removeprefix("#"))
    return colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)


# Colour shows what the app is doing. Loudness only moves the bars and the band.
#
# Keep the other three hues above 0.606. Blends take the short way round the colour wheel,
# and from below that the short way to amber passes through bright green.
IDLE = (0.700, 0.30, 0.42)  # dim indigo
QUIET = from_hex("#8b5cf6")  # violet: listening, hearing nothing
SPEAKING = from_hex("#ec4899")  # pink
BUSY = from_hex("#f59e0b")  # amber: decoding


def blend(a: HSV, b: HSV, t: float) -> HSV:
    """Mix two colours through HSV. Going through RGB passes through grey."""
    turn = (b[0] - a[0] + 0.5) % 1.0 - 0.5
    return ((a[0] + turn * t) % 1.0, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


class SpeechGate:
    """Whether the level counts as talking, without flickering between words."""

    def __init__(self) -> None:
        self.speaking = False
        self._hang = 0

    def update(self, level: float) -> HSV:
        """Take this frame's level. Returns the colour to show while recording."""
        if level >= SPEECH_ON:
            self.speaking = True
            self._hang = SPEECH_HANG_FRAMES
        elif level <= SPEECH_OFF:
            if self._hang > 0:
                self._hang -= 1
            else:
                self.speaking = False
        return SPEAKING if self.speaking else QUIET
