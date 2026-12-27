import hashlib
import io
import queue

import numpy as np
import pytest
from helpers import speak

from localflow import wake
from localflow.wake import FRAME_SAMPLES, WakeListener, phrase_label

FRAME = np.zeros(FRAME_SAMPLES, dtype=np.int16)


class FakeModel:
    """Returns one score per frame, then zeros."""

    def __init__(self, scores=()):
        self.scores = list(scores)
        self.frames = []
        self.resets = 0

    def predict(self, frame):
        self.frames.append(frame)
        return {"phrase": self.scores.pop(0) if self.scores else 0.0}

    def reset(self):
        self.resets += 1


@pytest.fixture
def listen(monkeypatch):
    """Run scores through a listener, one 80ms frame each. Returns when it fired."""

    def run(scores, **options):
        clock, fired = [100.0], []
        monkeypatch.setattr(wake.time, "monotonic", lambda: clock[0])
        options = {"threshold": 0.6, "patience": 2, "debounce_seconds": 3.0} | options
        listener = WakeListener(lambda: fired.append(len(model.frames)), "hey_flow", **options)
        listener._model = model = FakeModel(scores)
        for _ in range(len(scores)):
            listener._process(FRAME)
            clock[0] += 0.08
        return fired

    return run


def test_fires_after_enough_frames_in_a_row(listen):
    assert listen([0.1, 0.7, 0.7, 0.1]) == [3]
    assert listen([0.7, 0.7, 0.7], patience=3) == [3]


def test_one_frame_or_broken_runs_do_not_fire(listen):
    assert listen([0.9, 0.1, 0.9, 0.1]) == []


def test_a_score_equal_to_the_threshold_counts(listen):
    assert listen([0.6, 0.6]) == [2]
    assert listen([0.59, 0.59]) == []


def test_one_phrase_fires_once(listen):
    assert listen([0.9] * 20) == [2]


def test_fires_again_after_the_debounce(listen):
    # Frame 2 fires at 0.08s. 3 seconds is 37.5 frames later.
    assert listen([0.9] * 45) == [2, 40]


def make_listener(model):
    listener = WakeListener(lambda: None, "hey_flow", 0.6, 2, 3.0)
    listener._model = model
    return listener


def test_blocks_of_any_size_are_scored_in_whole_frames():
    listener = make_listener(model := FakeModel())
    audio = np.arange(5 * 1024, dtype=np.int16)
    for block in audio.reshape(5, 1024):
        listener._process(block)
    assert [len(frame) for frame in model.frames] == [FRAME_SAMPLES] * 4
    assert np.array_equal(np.concatenate(model.frames), audio)


def test_loud_audio_is_clamped_and_does_not_wrap():
    listener = make_listener(FakeModel())
    listener.feed(np.array([0.0, 1.5, -1.5], dtype=np.float32))
    assert listener._queue.get_nowait().tolist() == [0, 32767, -32767]


def test_a_full_queue_drops_audio_instead_of_blocking():
    listener = make_listener(FakeModel())
    for _ in range(wake.QUEUE_BLOCKS + 3):
        listener.feed(np.zeros(8, dtype=np.float32))
    assert listener.dropped_blocks == 3


def test_muting_drops_audio_and_unmuting_starts_clean():
    listener = make_listener(model := FakeModel([0.9, 0.9]))
    listener.on_wake = lambda: pytest.fail("a frame from before the mute was counted")
    listener._process(FRAME)  # one more like this would fire
    listener.feed(np.zeros(1024, dtype=np.float32))
    listener.mute()
    listener.feed(np.zeros(1024, dtype=np.float32))
    with pytest.raises(queue.Empty):
        listener._queue.get_nowait()

    listener.unmute()
    assert model.resets == 0  # this can run on the keyboard hook, so it only asks
    listener._process(FRAME)
    assert model.resets == 1


def test_a_failing_callback_does_not_stop_the_detector(capsys):
    listener = make_listener(model := FakeModel([0.9, 0.9]))
    listener.on_wake = lambda: 1 / 0
    listener._process(np.tile(FRAME, 5))
    assert len(model.frames) == 5
    assert "ZeroDivisionError" in capsys.readouterr().out


# --- models ---------------------------------------------------------------


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Serves these bytes in place of GitHub. Returns the list of requests."""
    requests = []
    monkeypatch.setattr(wake, "MODEL_DIR", tmp_path / "wake")

    def serve(data):
        def urlopen(url, timeout):
            requests.append(url)
            if isinstance(data, Exception):
                raise data
            return io.BytesIO(data)

        monkeypatch.setattr(wake.urllib.request, "urlopen", urlopen)
        return requests

    return serve


GOOD = b"model bytes"
DIGEST = hashlib.sha256(GOOD).hexdigest()


def test_a_model_is_downloaded_once(release):
    requests = release(GOOD)
    path = wake._fetch("m.onnx", DIGEST)
    assert path.read_bytes() == GOOD
    wake._fetch("m.onnx", DIGEST)
    assert requests == [f"{wake.RELEASE_URL}/m.onnx"]


def test_a_download_with_the_wrong_digest_is_refused(release):
    release(b"tampered")
    with pytest.raises(RuntimeError, match="Not loading it"):
        wake._fetch("m.onnx", DIGEST)
    assert not (wake.MODEL_DIR / "m.onnx").exists()


def test_a_damaged_file_is_downloaded_again(release):
    release(GOOD)
    wake.MODEL_DIR.mkdir()
    (wake.MODEL_DIR / "m.onnx").write_bytes(b"half a fi")
    assert wake._fetch("m.onnx", DIGEST).read_bytes() == GOOD


def test_being_offline_is_reported(release):
    release(OSError("no network"))
    with pytest.raises(RuntimeError, match="no network"):
        wake._fetch("m.onnx", DIGEST)


def test_the_default_phrase_ships_with_the_project():
    assert wake.find_model("hey_flow").is_file()


def test_an_unknown_phrase_lists_the_choices():
    with pytest.raises(RuntimeError, match="hey_jarvis"):
        wake.find_model("no_such_phrase")


def test_phrase_label():
    assert phrase_label("hey_flow") == "hey flow"
    assert phrase_label("my_phrase.onnx") == "my phrase"


@pytest.mark.model
@pytest.mark.parametrize(("said", "confirmed"), [
    ("hey flow", True), ("hey plow", False), ("hey plo", False), ("hey glow", False),
    ("hey slow", False), ("hey blow", False), ("hey throw", False),
])
def test_whisper_tells_the_phrase_from_its_rhymes(transcriber, tmp_path, said, confirmed):
    prompt, expected = wake.CHECKS["hey_flow"]
    heard = transcriber.hear(speak(said, tmp_path / "said.wav"), prompt)
    assert bool(expected.search(heard)) == confirmed, heard


@pytest.mark.model
@pytest.mark.parametrize(("said", "detections"), [
    ("hey flow", 1), ("hey there", 0), ("work flow", 0),
])
def test_the_shipped_model_hears_its_own_phrase(tmp_path, said, detections):
    heard = []
    listener = WakeListener(lambda: heard.append(1), "hey_flow", 0.6, 2, 3.0)
    listener.load()
    room = np.random.default_rng(0).normal(0, 0.001, (2, 40 * FRAME_SAMPLES))
    audio = np.concatenate((room[0], speak(said, tmp_path / "said.wav"), room[1]))
    listener._process((audio * 32767).astype(np.int16))
    assert len(heard) == detections
