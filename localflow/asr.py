"""Whisper transcription via faster-whisper / CTranslate2.

The model is loaded once and stays resident for the life of the process. That is
what removes the 8-10 second cold start that cloud dictation tools pay on every
launch, and it applies equally to the GPU and the CPU path.

Which device is used, and which checkpoint goes with it, is decided in
models.py. Nothing here assumes a GPU.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from . import cuda

# Must precede the ctranslate2 import chain; see cuda.py. Does nothing and
# reports nothing on a machine with no CUDA libraries, which is the CPU install.
cuda.init()

from faster_whisper import WhisperModel  # noqa: E402
from faster_whisper.transcribe import Segment, Word  # noqa: E402
from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: E402

from . import models  # noqa: E402

# Whisper reliably emits these when handed silence or non-speech noise. They
# are training-set artifacts from captioned video rather than transcription.
# They are only dropped on clips shorter than ARTIFACT_MAX_SECONDS, so a
# genuine "thank you" in the middle of real dictation is never eaten.
HALLUCINATION_ARTIFACTS = {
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


@dataclass
class Transcription:
    text: str
    raw_text: str
    audio_seconds: float
    decode_seconds: float
    # True when raw_text held only a known silence artifact that we discarded,
    # which is a different situation from the model hearing nothing at all.
    dropped_artifact: bool = False

    @property
    def speed(self) -> float:
        """Real-time factor. 20 means 20x faster than the audio's duration."""
        return self.audio_seconds / max(self.decode_seconds, 1e-6)


class Transcriber:
    def __init__(
        self,
        model_key: str = models.DEFAULT_MODEL,
        language: str = "en",
        device: str = models.AUTO,
    ):
        self.language = language
        # Resolved eagerly so the startup banner can name the device and the
        # checkpoint before the download and load begin, which on a CPU install
        # is the slowest part of startup by a wide margin.
        self.device = models.resolve_device(device)
        self.spec = models.get(model_key, device=self.device, language=language)
        self._model: WhisperModel | None = None

    # --- model management ----------------------------------------------

    def load(self) -> None:
        """Load the model, where it stays resident for the life of the process."""
        if self._model is not None:
            return
        self._model = WhisperModel(
            self.spec.repo,
            revision=self.spec.revision,
            device=self.device.name,
            compute_type=self.device.compute_type,
        )
        self._burn_in()

    def _burn_in(self) -> None:
        """Force the first encode at startup rather than mid-dictation.

        Two jobs. It pays the one-off cost of CUDA kernel compilation so the
        user's first utterance is as fast as every later one, and it surfaces a
        broken GPU stack now instead of on the first thing they say, since
        CTranslate2 does not touch cuBLAS until a real encode runs.

        A failure here is fatal on purpose. Reporting "model warm" and then
        dying on the user's first sentence is the exact silent failure the
        whole cuda module exists to prevent.

        vad_filter is off deliberately: with VAD on, this synthetic clip would
        be stripped to nothing and the encode would never run.
        """
        assert self._model is not None
        rng = np.random.default_rng(0)
        clip = rng.normal(0, 0.01, models.SAMPLE_RATE).astype(np.float32)
        try:
            segments, _ = self._model.transcribe(
                clip, language=self.language, beam_size=1, vad_filter=False
            )
            for _ in segments:  # generator is lazy; must drain to force compute
                pass
        except Exception as exc:
            self._model = None
            if self.device.is_gpu:
                raise RuntimeError(
                    f"The model loaded but the first GPU encode failed: {exc}\n"
                    "This is almost always a CUDA library that is present at import "
                    "time but not on the loader path at compute time.\n"
                    "Run the environment gate for a layer-by-layer diagnosis:\n"
                    "  .venv\\Scripts\\python.exe gate_check.py\n"
                    "Or set \"device\": \"cpu\" in settings.json to skip the GPU."
                ) from exc
            raise RuntimeError(
                f"The model loaded but the first CPU encode failed: {exc}\n"
                f"compute_type was {self.device.compute_type!r}. If this build of "
                "CTranslate2 does not support it, set \"device\": \"cpu\" and try a "
                "smaller model such as \"base.en\".\n"
                "Run the environment gate for a layer-by-layer diagnosis:\n"
                "  .venv\\Scripts\\python.exe gate_check.py"
            ) from exc

    # --- transcription ---------------------------------------------------

    def transcribe(self, audio: np.ndarray, *, beam_size: int = 5) -> Transcription:
        if self._model is None:
            self.load()
        assert self._model is not None

        audio_seconds = len(audio) / models.SAMPLE_RATE
        t0 = time.perf_counter()
        raw = " ".join(self._decode_all(audio, beam_size))
        decode_seconds = time.perf_counter() - t0
        text, dropped = _strip_artifacts(raw, audio_seconds)

        return Transcription(
            text=text,
            raw_text=raw,
            audio_seconds=audio_seconds,
            decode_seconds=decode_seconds,
            dropped_artifact=dropped,
        )

    def _decode_all(self, audio: np.ndarray, beam_size: int) -> list[str]:
        """Decode audio of any length, one prompted window at a time.

        faster-whisper drops initial_prompt after the first 30s window, and
        without a prompt long dictation comes back nearly unpunctuated. So long
        audio is cut into windows here and each one gets its own prompt.

        Whisper ends whatever it is given with a full stop, so where a window
        is cut decides whether a stop lands mid-sentence. Each window therefore
        keeps its text only up to the last sentence it finished, and the next
        window starts at the pause after that sentence.
        """
        parts: list[str] = []
        start = 0
        pauses = _pauses(audio) if len(audio) > CHUNK_SAMPLES else []

        while len(audio) - start > CHUNK_SAMPLES:
            inside = [p for p in pauses if start < p <= start + CHUNK_SAMPLES]
            end = inside[-1] if inside else start + CHUNK_SAMPLES
            segments = self._decode(audio[start:end], beam_size, parts, words=True)
            words = [word for segment in segments for word in segment.words or []]
            kept, next_start = _finished_sentences(words, inside, start)
            if next_start is None:
                text, start = _join(segments), end
            else:
                text, start = "".join(w.word for w in words[:kept]).strip(), next_start
            if text:
                parts.append(text)

        if text := _join(self._decode(audio[start:], beam_size, parts)):
            parts.append(text)
        return parts

    def _decode(
        self, audio: np.ndarray, beam_size: int, previous: list[str], *, words: bool = False
    ) -> list[Segment]:
        """Decode one window, prompted with the style and the text before it."""
        prompt = _prompt_for(previous)
        segments = self._run_model(audio, beam_size, prompt, words)
        # Handed near-silence, Whisper sometimes returns its prompt as if it
        # had been spoken. Decoding again without one settles it: words that
        # were really said come back, and an echo does not.
        if _echoes(_join(segments), prompt):
            segments = self._run_model(audio, beam_size, None, words)
        return segments

    def _run_model(
        self, audio: np.ndarray, beam_size: int, prompt: str | None, words: bool
    ) -> list[Segment]:
        assert self._model is not None
        segments, _info = self._model.transcribe(
            audio,
            language=self.language,
            beam_size=beam_size,
            # Silero VAD trims leading and trailing silence, which is the
            # single biggest reduction in hallucinated output.
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": MIN_PAUSE_MS},
            # Prevents the decoder from looping on its own previous output,
            # which is how Whisper produces repeated-phrase degeneration.
            condition_on_previous_text=False,
            initial_prompt=prompt,
            word_timestamps=words,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
        )
        return list(segments)


# Whisper copies the style of its prompt. With none it often drops into the
# unpunctuated style of casual captions, and fast speech makes that more
# likely. One plainly punctuated line is enough to set the style, and it is
# generic because the model borrows vocabulary from the prompt too. It must not
# open with a greeting: the tail of "hey flow" at the start of a recording then
# comes out as "Hello" three times as often.
STYLE_PROMPT = "The plan is simple, and it works. Here is why, in short."

# How much earlier text goes into the next prompt, for casing and names.
CONTEXT_CHARS = 200

# A window has to fit in Whisper's 30s or the prompt covers only its start.
CHUNK_SAMPLES = 25 * models.SAMPLE_RATE

# Silence long enough to count as a pause, for the VAD and for cutting windows.
MIN_PAUSE_MS = 300

# How far a word's estimated end may sit from the pause it is matched to.
PAUSE_SNAP_SAMPLES = int(0.6 * models.SAMPLE_RATE)

# A result this short that shares this many words in a row with its prompt is
# treated as a possible echo.
ECHO_MAX_WORDS = 12
ECHO_RUN = 3


def _join(segments: list[Segment]) -> str:
    return " ".join(t for s in segments if (t := s.text.strip()))


def _prompt_for(previous: list[str]) -> str:
    tail = " ".join(previous)[-CONTEXT_CHARS:]
    # Start the carried text on a word boundary rather than mid-word.
    return f"{STYLE_PROMPT} {tail.partition(' ')[2]}".strip()


def _echoes(text: str, prompt: str) -> bool:
    """True when a short result shares a run of words with its own prompt.

    Loose on purpose. A false alarm costs one extra decode of a short clip,
    and a missed echo types a sentence nobody said.
    """
    said = re.findall(r"[\w']+", text.lower())
    given = re.findall(r"[\w']+", prompt.lower())
    if len(said) > ECHO_MAX_WORDS:
        return False
    runs = {tuple(given[i:i + ECHO_RUN]) for i in range(len(given) - ECHO_RUN + 1)}
    return any(tuple(said[i:i + ECHO_RUN]) in runs for i in range(len(said) - ECHO_RUN + 1))


def _pauses(audio: np.ndarray) -> list[int]:
    """The sample in the middle of every gap between stretches of speech."""
    speech = get_speech_timestamps(
        audio,
        VadOptions(
            min_silence_duration_ms=MIN_PAUSE_MS,
            max_speech_duration_s=CHUNK_SAMPLES / models.SAMPLE_RATE,
        ),
    )
    return [(a["end"] + b["start"]) // 2 for a, b in zip(speech, speech[1:], strict=False)]


def _finished_sentences(
    words: list[Word], pauses: list[int], offset: int
) -> tuple[int, int | None]:
    """How many words to keep from a window, and the sample to resume from.

    Looks backwards for a word that ends a sentence and sits next to a real
    pause. None means there was not one, so the whole window is kept.
    """
    for i in range(len(words) - 2, -1, -1):
        word = words[i].word.strip()
        if not word.endswith((".", "?", "!")) or word.endswith("..."):
            continue
        gap = offset + int((words[i].end + words[i + 1].start) / 2 * models.SAMPLE_RATE)
        nearest = min(pauses, key=lambda p: abs(p - gap), default=None)
        if nearest is not None and abs(nearest - gap) < PAUSE_SNAP_SAMPLES:
            return i + 1, nearest
    return len(words), None


def _strip_artifacts(text: str, audio_seconds: float) -> tuple[str, bool]:
    """Drop known silence artifacts on short clips only."""
    if not text:
        return "", False
    if audio_seconds > ARTIFACT_MAX_SECONDS:
        return text, False
    if text.strip().lower() in HALLUCINATION_ARTIFACTS:
        return "", True
    return text, False
