"""Decide when a recording started by the wake word is over."""

from __future__ import annotations

# On the 0 to 1 scale of Recorder.live_level. Two thresholds, so a voice near one
# of them does not flicker between talking and silent. The overlays colour
# themselves by the same pair, smoothed.
SPEECH_ON = 0.20
SPEECH_OFF = 0.09

# The phrase is followed by a breath before the first word, so nothing closes
# sooner than this.
MIN_UTTERANCE_SECONDS = 1.0


class SilenceEndpointer:
    """Reports when silence has followed speech for long enough."""

    def __init__(self, silence_seconds: float):
        self.silence_seconds = silence_seconds
        self.heard_speech = False
        self._speaking = False
        self._started = 0.0
        self._last_speech = 0.0

    def reset(self, now: float) -> None:
        self.heard_speech = self._speaking = False
        self._started = self._last_speech = now

    def update(self, level: float, now: float) -> bool:
        """Take one level reading. True when the recording should close."""
        self._speaking = level >= SPEECH_ON or (self._speaking and level > SPEECH_OFF)
        if self._speaking:
            self.heard_speech = True
            self._last_speech = now
        return (
            now - self._started >= MIN_UTTERANCE_SECONDS
            and now - self._last_speech >= self.silence_seconds
        )
