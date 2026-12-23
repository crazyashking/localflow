"""Drive all three wake-word end modes without a microphone or a voice.

The wake word itself is measured by eval_wake.py. What this file checks is the
state machine around it, which is where the bugs actually live: one key that
means "start" while idle and "finish" while recording, a release event that
must not be processed twice, and a detector that has to stop listening while
its own output is being dictated.

Injection, transcription and the detector are all stubbed. Audio is pushed
through the real recorder callback, so the pre-roll and the level tracking run
for real.

Run:  .venv\\Scripts\\python.exe bench\\test_wake_modes.py
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from localflow import wake  # noqa: E402
from localflow.app import DictationApp  # noqa: E402
from localflow.config import DEFAULTS, Settings  # noqa: E402
from localflow.endpoint import SilenceEndpointer  # noqa: E402
from localflow.models import SAMPLE_RATE  # noqa: E402

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        failures += 1


class _Status:
    """Stand-in for PortAudio's CallbackFlags."""

    input_overflow = False


class _StubModel:
    """Stand-in for openwakeword.model.Model, scoring nothing."""

    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def predict(self, frame: np.ndarray) -> dict[str, float]:
        return {"stub": 0.0}


def speech(n: int = 1024, amplitude: float = 0.25) -> np.ndarray:
    """A block loud enough to clear the endpointer's speech threshold."""
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 180.0 * t)).reshape(-1, 1)


def quiet(n: int = 1024) -> np.ndarray:
    return np.zeros((n, 1), dtype=np.float32)


def build(**overrides) -> tuple[DictationApp, list]:
    """An app with the wake word on, but no model and no GPU."""
    settings = Settings({
        **DEFAULTS,
        "wake_word": True,
        "save_transcripts": False,
        "overlay": False,
        **overrides,
    })
    queued: list = []
    application = DictationApp(settings, on_status=lambda s, d: None)
    # The detector needs a loaded-looking model for mute/unmute bookkeeping,
    # but must never load one or score anything here.
    application.wake._model = _StubModel()
    application.wake._model_name = "stub"
    # Capture what would have been transcribed instead of touching the GPU.
    application._jobs = type("Q", (), {"put": lambda _self, job: queued.append(job)})()
    return application, queued


# --- the endpointer on its own ---------------------------------------------

print("endpointer")

ep = SilenceEndpointer(silence_seconds=2.0, min_utterance_seconds=1.0)
ep.reset(0.0)
check("silence alone does not close before the floor", not ep.update(0.0, 0.9))
check("silence closes once past the floor and the timeout", ep.update(0.0, 2.5))

ep.reset(0.0)
ep.update(0.5, 0.5)          # speaking
check("speech holds it open", not ep.update(0.5, 3.0))
check("and it closes 2s after the last word", ep.update(0.0, 5.01),
      "(spoke at t=3.0, closed at t=5.01)")

# The whole reason for hysteresis: a level inside the band, between syllables,
# must not start the silence clock while the user is clearly still talking.
ep.reset(0.0)
ep.update(0.5, 0.5)
for i in range(1, 40):
    ep.update(0.15, 0.5 + i * 0.05)   # in the band, below SPEECH_ON
check("a level inside the hysteresis band counts as still talking",
      not ep.update(0.15, 2.4))

ep.reset(0.0)
ep.update(0.0, 3.0)
check("heard_speech is False when nobody spoke", not ep.heard_speech)
ep.reset(0.0)
ep.update(0.5, 0.5)
check("heard_speech is True after real speech", ep.heard_speech)

# --- mode: hotkey ------------------------------------------------------------

print("\nwake_end_mode = hotkey")

app, queued = build(wake_end_mode="hotkey")
app.recorder._stream = object()          # pretend the stream is open
app._on_wake()
check("wake starts a recording", app.recorder.recording)
check("detector muted while recording", app.wake.muted)

for _ in range(30):
    app.recorder._callback(speech(), 1024, None, _Status())
app._on_press()                           # the tap that ends it
check("hotkey tap ended the recording", not app.recorder.recording)
check("clip was queued", len(queued) == 1, f"({len(queued)})")
check("detector listening again", not app.wake.muted)
check("the job says the wake word started it", queued[0][1].startswith("wake "),
      f"({queued[0][1]!r})")
# The reset is 35ms of model work and this path runs on the keyboard hook, so
# it has to wait for the detector's own thread.
check("the hotkey thread does not reset the model", app.wake._model.resets == 0)
app.wake._process(np.zeros(1280, dtype=np.int16))
check("the detector resets it before scoring again", app.wake._model.resets == 1)

# The key-up after that tap must not be processed as a push-to-talk release.
app._on_release()
check("the following key-up is swallowed", len(queued) == 1, f"({len(queued)})")
check("and it did not start anything", not app.recorder.recording)

# --- mode: silence -----------------------------------------------------------

print("\nwake_end_mode = silence")

app, queued = build(wake_end_mode="silence", wake_endpoint_silence=0.4)
app.recorder._stream = object()
app._on_wake()
for _ in range(20):
    app.recorder._callback(speech(), 1024, None, _Status())

# Drive the watcher's decision directly rather than sleeping on a thread.
now = time.monotonic()
app._endpointer.reset(now - 5.0)
app._endpointer.update(0.5, now - 3.0)
closed = app._endpointer.update(0.0, now)
check("endpointer says close after the silence window", closed)
app._finish_wake_utterance("closed after silence")
check("recording stopped", not app.recorder.recording)
check("clip was queued", len(queued) == 1, f"({len(queued)})")

# The detector fires on its own now and then. Nothing is said, the silence timer
# closes the recording, and Whisper used to be handed two seconds of room noise
# and type whatever it made of it.
app, queued = build(wake_end_mode="silence", wake_endpoint_silence=0.1)
app.recorder._stream = object()
states: list[tuple[str, str]] = []
app.on_status = lambda state, detail: states.append((state, detail))
app._endpointer.min_utterance_seconds = 0.1
watcher = threading.Thread(target=app._watch_endpoint, daemon=True)
app._on_wake()
for _ in range(40):
    app.recorder._callback(quiet(), 1024, None, _Status())
watcher.start()
deadline = time.monotonic() + 3.0
while app.recorder.recording and time.monotonic() < deadline:
    time.sleep(0.02)
app._stopping.set()
watcher.join(timeout=2)
check("a wake with nothing said closes itself", not app.recorder.recording)
check("and is thrown away, not transcribed", len(queued) == 0, f"({len(queued)})")
check("and says so", states[-1] == ("ready", "nothing said"), f"({states[-1]})")
check("and the detector is listening again", not app.wake.muted)

# "silence" promises fully hands free, so the key must do nothing at all while a
# wake utterance is running. It used to fall through to the push-to-talk release,
# which stopped the recording and queued it, then left _wake_active set so the
# endpointer closed an already stopped recorder and the next press was read as
# "finish" rather than "start".
app, queued = build(wake_end_mode="silence", wake_endpoint_silence=0.4)
app.recorder._stream = object()
app._on_wake()
for _ in range(30):
    app.recorder._callback(speech(), 1024, None, _Status())
app._on_press()
app._on_release()
check("a hotkey tap cannot end a hands-free utterance", app.recorder.recording)
check("and queues nothing", len(queued) == 0, f"({len(queued)})")
check("and leaves the utterance still open", app._wake_active.is_set())
check("and the detector still muted", app.wake.muted)
app._finish_wake_utterance("closed after silence")
check("silence still closes it afterwards", len(queued) == 1, f"({len(queued)})")

# In silence mode the hotkey must still work as ordinary push-to-talk. Carries
# on with the app above, which is now idle with one clip behind it.
app._on_press()
check("hotkey still starts push-to-talk when idle", app.recorder.recording)
for _ in range(20):
    app.recorder._callback(speech(), 1024, None, _Status())
app._on_release()
check("and its release is processed normally", len(queued) == 2, f"({len(queued)})")
check("and the job says the hotkey started it", queued[1][1] == "hotkey", f"({queued[1][1]!r})")

# An empty hold is still dropped rather than sent to the GPU.
app._on_press()
app._on_release()
check("an empty push-to-talk hold is still ignored", len(queued) == 2, f"({len(queued)})")

# --- pre-roll ----------------------------------------------------------------

print("\npre-roll")

app, queued = build()
app.recorder._stream = object()
# A full second of idle audio on hand. The recording must take the recent tail
# of it and leave the rest, because the older end is where the wake phrase was
# still being spoken.
idle_blocks = int(1.0 * SAMPLE_RATE / 1024)
for _ in range(idle_blocks):
    app.recorder._callback(speech(amplitude=0.4), 1024, None, _Status())
check("idle audio fills the buffer to its capacity",
      len(app.recorder._preroll) == app.recorder._preroll.maxlen,
      f"({len(app.recorder._preroll)} of {app.recorder._preroll.maxlen} blocks)")

app._on_wake()
for _ in range(10):
    app.recorder._callback(speech(), 1024, None, _Status())
app._finish_wake_utterance("closed after silence")
clip = queued[0][0]
taken = len(clip) - 10 * 1024
wanted = app.settings.wake_preroll_seconds * SAMPLE_RATE
check("a wake recording reaches back far enough to cover detector lag",
      taken >= wanted,
      f"({taken / SAMPLE_RATE:.2f}s taken, wanted at least "
      f"{wanted / SAMPLE_RATE:.2f}s)")
# The bug this exists for: reaching back over the whole buffer swallows the
# wake phrase, and Whisper then types "hey flow" at the start of every
# sentence. Whole blocks means it can overshoot by one, and no more.
check("and not so far that it swallows the wake phrase",
      taken <= wanted + 1024,
      f"({taken / SAMPLE_RATE:.2f}s taken of "
      f"{idle_blocks * 1024 / SAMPLE_RATE:.2f}s available)")

# Push-to-talk must NOT reach backwards: the key goes down before you speak.
app2, queued2 = build()
app2.recorder._stream = object()
for _ in range(idle_blocks):
    app2.recorder._callback(speech(), 1024, None, _Status())
app2._on_press()
for _ in range(10):
    app2.recorder._callback(speech(), 1024, None, _Status())
app2._on_release()
check("push-to-talk takes no pre-roll", len(queued2[0][0]) == 10 * 1024,
      f"({len(queued2[0][0])} samples, expected {10 * 1024})")

# --- re-entrancy -------------------------------------------------------------

print("\nre-entrancy")

app, queued = build()
app.recorder._stream = object()
app._on_wake()
started = app.recorder._n_samples
app._on_wake()          # detector fires again mid-utterance
check("a second detection cannot restart the recording",
      app.recorder._n_samples == started and app.recorder.recording)
check("still exactly one utterance in flight", len(queued) == 0)

# In "both" mode the hotkey and the silence timer end an utterance from
# different threads, so they can reach the close together. Reading the flag and
# then clearing it let both through: the second found the recorder already
# stopped, took the empty branch, and reported "ready" over the "transcribing"
# the first had set, dropping the overlay out of its decoding state while the
# worker was still decoding. The barrier holds both threads at the check so the
# interleaving happens on every run rather than once in a while.
app, queued = build(wake_end_mode="both")
reported: list[str] = []
app.on_status = lambda state, detail: reported.append(state)
app.recorder._stream = object()
app._on_wake()
for _ in range(30):
    app.recorder._callback(speech(), 1024, None, _Status())
reported.clear()

both_checked = threading.Barrier(2)
real_is_set = app._wake_active.is_set
seen = {"checks": 0}


def gated_is_set() -> bool:
    value = real_is_set()
    seen["checks"] += 1
    if seen["checks"] <= 2:
        with contextlib.suppress(threading.BrokenBarrierError):
            both_checked.wait(timeout=1.0)
    return value


app._wake_active.is_set = gated_is_set
racers = [
    threading.Thread(target=app._finish_wake_utterance, args=(reason,))
    for reason in ("closed after silence", "ended by hotkey")
]
for racer in racers:
    racer.start()
for racer in racers:
    racer.join(timeout=3)

check("two threads closing one utterance queue it once",
      len(queued) == 1, f"({len(queued)})")
check("and report exactly one state change",
      reported == ["transcribing"], f"({reported})")

# --- naming a phrase ---------------------------------------------------------
#
# The ready line and the demo both label the active phrase. Reading REGISTRY
# directly worked for the three pretrained names and raised KeyError for every
# model trained in training/, which is the only kind this project produces.

print("\nphrase labels")

check("a pretrained phrase keeps its label",
      wake.phrase_label("hey_jarvis") == "hey jarvis")

trained = wake.CUSTOM_DIR / "regression_test_phrase.onnx"
trained.parent.mkdir(parents=True, exist_ok=True)
trained.write_bytes(b"")   # resolve_phrase only checks that the file is there
try:
    label = wake.phrase_label("regression_test_phrase")
    check("a locally trained model is named from its filename",
          label == "regression test phrase", f"(got {label!r})")
finally:
    trained.unlink()

try:
    wake.phrase_label("no_such_phrase_anywhere")
    check("an unknown phrase still raises", False)
except wake.WakeError:
    check("an unknown phrase still raises", True)

print(f"\n{'wake state machine is sound' if not failures else f'{failures} check(s) failed'}")
raise SystemExit(1 if failures else 0)
