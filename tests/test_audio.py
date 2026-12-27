import numpy as np
import pytest
from helpers import LOUD, SILENT, feed

from localflow import audio
from localflow.audio import BLOCKSIZE, PREROLL_BLOCKS, Recorder
from localflow.models import SAMPLE_RATE

FIVE_MINUTES = 5 * 60 * SAMPLE_RATE // BLOCKSIZE


def test_keeps_every_sample_of_a_five_minute_hold():
    recorder = Recorder(max_seconds=600)
    recorder.begin()
    feed(recorder, FIVE_MINUTES)
    clip = recorder.end()
    assert len(clip) == FIVE_MINUTES * BLOCKSIZE
    assert (clip == LOUD).all()
    assert not recorder.hit_cap


def test_stops_at_max_seconds_and_says_so():
    recorder = Recorder(max_seconds=2)
    recorder.begin()
    feed(recorder, 100)
    assert recorder.hit_cap
    assert len(recorder.end()) / SAMPLE_RATE == pytest.approx(2, abs=BLOCKSIZE / SAMPLE_RATE)
    recorder.begin()
    assert not recorder.hit_cap


def test_a_tap_is_too_short():
    recorder = Recorder(min_seconds=0.3)
    recorder.begin()
    feed(recorder, 4)
    assert recorder.end() is None
    recorder.begin()
    feed(recorder, 5)
    assert recorder.end() is not None


def test_audio_outside_a_recording_is_not_kept():
    recorder = Recorder()
    feed(recorder, 50)
    recorder.begin()
    feed(recorder, 10)
    assert len(recorder.end()) == 10 * BLOCKSIZE


def test_preroll_takes_only_the_most_recent_audio():
    recorder = Recorder()
    feed(recorder, 50, amplitude=0.1)
    feed(recorder, 5, amplitude=0.2)
    recorder.begin(preroll_seconds=0.3)  # 4.7 blocks, rounded up to 5
    feed(recorder, 5, amplitude=0.3)
    clip = recorder.end()
    assert len(clip) == 10 * BLOCKSIZE
    assert clip[0] == pytest.approx(0.2)


def test_preroll_is_about_two_seconds_at_most():
    recorder = Recorder()
    feed(recorder, 500)
    recorder.begin(preroll_seconds=60)
    assert len(recorder.end()) == PREROLL_BLOCKS * BLOCKSIZE <= 2 * SAMPLE_RATE


def test_preroll_never_reaches_past_the_previous_recording():
    recorder = Recorder()
    feed(recorder, 10)
    recorder.begin()
    recorder.end()
    feed(recorder, 2)
    recorder.begin(preroll_seconds=0.3)
    feed(recorder, 5)
    assert len(recorder.end()) == 7 * BLOCKSIZE


def test_reports_dropped_input_for_one_recording_only():
    recorder = Recorder()
    recorder.begin()
    feed(recorder, 1, overflow=True)
    assert recorder.overflowed
    recorder.begin()
    assert not recorder.overflowed


def test_level_rises_with_speech_and_settles_to_silence():
    recorder = Recorder(level_ceiling=0.14)
    feed(recorder, 20, LOUD)
    assert recorder.live_level == 1.0
    feed(recorder, 100, SILENT)
    assert recorder.live_level < 0.05


def test_every_block_reaches_the_wake_word_detector():
    heard = []
    recorder = Recorder(on_block=heard.append)
    feed(recorder, 3)
    recorder.begin()
    feed(recorder, 2)
    assert [block.shape for block in heard] == [(BLOCKSIZE,)] * 5


def test_microphone_is_found_by_part_of_its_name(monkeypatch):
    monkeypatch.setattr(audio.sd, "query_devices", lambda: [
        {"name": "Speakers (USB Headset)", "max_input_channels": 0},
        {"name": "Microphone (USB Headset)", "max_input_channels": 1},
    ])
    assert audio._find_device("usb headset") == 1
    assert audio._find_device(7) == 7
    assert audio._find_device(None) is None
    with pytest.raises(RuntimeError, match=r"\[1\] Microphone \(USB Headset\)"):
        Recorder(device="webcam").open()


def test_a_named_microphone_that_is_plugged_in_later_is_found(monkeypatch):
    devices, opened = [], []

    class Stream:
        def __init__(self, device, **_options):
            opened.append(device)

        def start(self):
            pass

    monkeypatch.setattr(audio.sd, "query_devices", lambda: devices)
    monkeypatch.setattr(audio.sd, "InputStream", Stream)
    for name in ("_terminate", "_initialize"):
        monkeypatch.setattr(audio.sd, name, lambda: None)
    recorder = Recorder(device="usb headset")
    with pytest.raises(RuntimeError, match="no microphone matches"):
        recorder.open()
    devices.append({"name": "Microphone (USB Headset)", "max_input_channels": 1})
    recorder.reopen()
    assert opened == [0]


def test_clipped_fraction():
    clip = np.array([0.5, 1.0, -1.0, 0.2], dtype=np.float32)
    assert audio.clipped_fraction(clip) == 0.5


def test_reopening_works_after_an_attempt_that_failed_halfway(monkeypatch):
    def not_running():
        raise audio.sd.PortAudioError("PortAudio not initialized")

    recorder = Recorder()
    steps = []
    monkeypatch.setattr(audio.sd, "_terminate", not_running)
    monkeypatch.setattr(audio.sd, "_initialize", lambda: steps.append("start"))
    monkeypatch.setattr(recorder, "open", lambda: steps.append("open"))
    recorder.reopen()
    assert steps == ["start", "open"]


@pytest.mark.parametrize("step", ["_initialize", "query_devices"])
def test_a_failed_reopen_raises_what_the_app_retries_on(monkeypatch, step):
    def fail(*_):
        raise audio.sd.PortAudioError("no audio service")

    recorder = Recorder(device="usb headset")
    for name in ("_terminate", "_initialize"):
        monkeypatch.setattr(audio.sd, name, lambda: None)
    monkeypatch.setattr(audio.sd, step, fail)
    with pytest.raises(RuntimeError, match="no audio service"):
        recorder.reopen()
