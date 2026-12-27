"""Speech to text with faster-whisper. The model stays loaded for the life of the app."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.transcribe import Segment, Word
from faster_whisper.vad import VadOptions, get_speech_timestamps

from .models import SAMPLE_RATE, resolve_device, resolve_model

# What Whisper returns for silence and noise. Only dropped from short clips, so a
# real "thank you" inside a longer dictation survives.
SILENCE_ARTIFACTS = {
    "thank you.",
    "thanks for watching!",
    "thanks for watching.",
    "thank you for watching.",
    "thank you for watching!",
    "you",
    "bye.",
    "please subscribe.",
    "subtitles by the amara.org community",
    ".",
    "...",
}
ARTIFACT_MAX_SECONDS = 4.0

# Whisper copies the style of its prompt, so one punctuated line keeps it
# punctuating. It must not open with a greeting: the tail of "hey flow" at the
# start of a clip then comes back as "Hello" three times as often.
STYLE_PROMPT = "The plan is simple, and it works. Here is why, in short."

# How much of the text so far goes into the next prompt, for names and casing.
CONTEXT_CHARS = 200

# Longest window to decode at once. The prompt only covers the first 30 seconds.
CHUNK_SAMPLES = 25 * SAMPLE_RATE

# Silence that counts as a pause, both for the VAD and for cutting windows.
MIN_PAUSE_MS = 300

# A result this short that repeats this many words of its prompt in a row is
# treated as an echo of the prompt.
ECHO_MAX_WORDS = 12
ECHO_RUN = 3


@dataclass
class Transcription:
    text: str
    audio_seconds: float
    decode_seconds: float

    @property
    def speed(self) -> float:
        """How many times faster than real time."""
        return self.audio_seconds / max(self.decode_seconds, 1e-6)


class Transcriber:
    def __init__(self, model: str = "auto", language: str | None = "en", device: str = "auto"):
        self.language = language
        self.device = resolve_device(device)
        self.spec = resolve_model(model, self.device, language)
        self._model: WhisperModel | None = None

    def load(self) -> None:
        """Load the model and run one decode.

        CTranslate2 loads cuBLAS and compiles kernels on the first encode, so
        decoding here makes a broken GPU install fail at startup and keeps the
        first real utterance fast.
        """
        self._model = WhisperModel(
            self.spec.repo,
            revision=self.spec.revision,
            device=self.device.name,
            compute_type=self.device.compute_type,
        )
        noise = np.random.default_rng(0).normal(0, 0.01, SAMPLE_RATE).astype(np.float32)
        try:
            # Without vad_filter=False the noise is stripped and nothing runs.
            segments, _ = self._model.transcribe(
                noise, language=self.language, beam_size=1, vad_filter=False
            )
            list(segments)  # the decode happens as this is consumed
        except Exception as exc:
            hint = '\nSet "device": "cpu" in settings.json to run without the GPU.'
            raise RuntimeError(
                f"the model loaded but could not decode on {self.device}: {exc}"
                f"{hint if self.device.is_gpu else ''}"
            ) from exc

    def transcribe(self, audio: np.ndarray, beam_size: int = 5) -> Transcription:
        started = time.perf_counter()
        text = " ".join(self._decode_all(audio, beam_size))
        decode_seconds = time.perf_counter() - started

        audio_seconds = len(audio) / SAMPLE_RATE
        if audio_seconds <= ARTIFACT_MAX_SECONDS and text.lower() in SILENCE_ARTIFACTS:
            text = ""
        return Transcription(text, audio_seconds, decode_seconds)

    def hear(self, audio: np.ndarray, prompt: str) -> str:
        """What a couple of seconds of audio say, as fast as the model can tell."""
        segments, _ = self._model.transcribe(
            audio,
            language="en",
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            without_timestamps=True,
        )
        return _join(list(segments))

    def _decode_all(self, audio: np.ndarray, beam_size: int) -> list[str]:
        """Decode audio of any length, one prompted window at a time.

        faster-whisper only applies the prompt to the first 30 seconds, and long
        speech without one comes back nearly unpunctuated. Whisper also ends
        whatever it is given with a full stop, so each window keeps its text up to
        the last sentence it finished and the next one starts at the pause there.
        """
        parts: list[str] = []
        start = 0
        pauses = _pauses(audio) if len(audio) > CHUNK_SAMPLES else []

        while len(audio) - start > CHUNK_SAMPLES:
            inside = [p for p in pauses if start < p <= start + CHUNK_SAMPLES]
            end = inside[-1] if inside else start + CHUNK_SAMPLES
            segments = self._decode(audio[start:end], beam_size, parts, words=True)
            words = [word for segment in segments for word in segment.words or []]
            cut = _last_sentence_end(words, inside, start)
            if cut is None:
                text, start = _join(segments), end
            else:
                kept, start = cut
                text = "".join(w.word for w in words[:kept]).strip()
            if text:
                parts.append(text)

        if text := _join(self._decode(audio[start:], beam_size, parts)):
            parts.append(text)
        return parts

    def _decode(
        self, audio: np.ndarray, beam_size: int, previous: list[str], words: bool = False
    ) -> list[Segment]:
        """Decode one window, prompted with the style line and the text before it."""
        tail = " ".join(previous)[-CONTEXT_CHARS:].partition(" ")[2]
        prompt = f"{STYLE_PROMPT} {tail}".strip()
        segments = self._run_model(audio, beam_size, prompt, words)
        # Near-silence can come back as the prompt itself. Decoding again without
        # one keeps words that were really said and drops an echo.
        if _echoes(_join(segments), prompt):
            segments = self._run_model(audio, beam_size, None, words)
        return segments

    def _run_model(
        self, audio: np.ndarray, beam_size: int, prompt: str | None, words: bool
    ) -> list[Segment]:
        segments, _ = self._model.transcribe(
            audio,
            language=self.language,
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": MIN_PAUSE_MS},
            condition_on_previous_text=False,  # it can loop on its own output
            initial_prompt=prompt,
            word_timestamps=words,
        )
        return list(segments)


def _join(segments: list[Segment]) -> str:
    return " ".join(t for s in segments if (t := s.text.strip()))


def _echoes(text: str, prompt: str) -> bool:
    """True when a short result shares a run of words with its own prompt."""
    said = re.findall(r"[\w']+", text.lower())
    if len(said) > ECHO_MAX_WORDS:
        return False
    return not _runs(said).isdisjoint(_runs(re.findall(r"[\w']+", prompt.lower())))


def _runs(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + ECHO_RUN]) for i in range(len(words) - ECHO_RUN + 1)}


def _pauses(audio: np.ndarray) -> list[int]:
    """The middle sample of every gap between stretches of speech."""
    options = VadOptions(
        min_silence_duration_ms=MIN_PAUSE_MS,
        max_speech_duration_s=CHUNK_SAMPLES / SAMPLE_RATE,
    )
    speech = get_speech_timestamps(audio, options)
    return [(a["end"] + b["start"]) // 2 for a, b in zip(speech, speech[1:], strict=False)]


def _last_sentence_end(
    words: list[Word], pauses: list[int], offset: int
) -> tuple[int, int] | None:
    """Where to cut a window: how many words to keep, and the sample to resume at.

    That is the last word that ends a sentence and is followed by a real pause, or
    None if the window has no such word.
    """
    for i in range(len(words) - 2, -1, -1):
        word = words[i].word.strip()
        if not word.endswith((".", "?", "!")) or word.endswith("..."):
            continue
        # The pause has to fall between this word and the next. Cutting at one
        # further away loses the words before it, or types them twice.
        after = offset + words[i].start * SAMPLE_RATE
        before = offset + words[i + 1].end * SAMPLE_RATE
        if between := [p for p in pauses if after < p < before]:
            return i + 1, between[-1]
    return None
