"""The app's own logic, with a fake model and nothing typed or recorded."""

import threading
import time

import numpy as np
import pytest
import win32event
from helpers import SILENT, feed, wait_for

from localflow import __main__ as main_module
from localflow import app as app_module
from localflow.app import DictationApp
from localflow.asr import Transcription
from localflow.audio import BLOCKSIZE
from localflow.config import Settings
from localflow.models import Device


class FakeWakeModel:
    def reset(self):
        pass

    def predict(self, _frame):
        return {"phrase": 0.0}


class FakeDisplay:
    state = "ready"

    def set_state(self, state):
        self.state = state


@pytest.fixture
def make_app(tmp_path):
    def make(**settings):
        settings = {
            "overlay": False, "glow": False, "wake_word": True, "wake_check": False,
        } | settings
        app = DictationApp(
            Settings(transcript_dir=str(tmp_path), device="cpu", **settings), on_status=None
        )
        app.wake._model = FakeWakeModel()
        app.glow = FakeDisplay()
        return app

    return make


def printed(app):
    """Everything the app has reported since the last call."""
    return [app._console.get_nowait() for _ in range(app._console.qsize())]


def states(app):
    return [item[0] for item in printed(app) if isinstance(item, tuple)]


def jobs(app):
    return [app._jobs.get_nowait() for _ in range(app._jobs.qsize())]


# --- push to talk ---------------------------------------------------------


def test_holding_the_key_records_until_it_is_released(make_app):
    app = make_app()
    app._on_press()
    feed(app.recorder, 20)
    app._on_release()
    ((clip, trigger),) = jobs(app)
    assert (len(clip), trigger) == (20 * BLOCKSIZE, "hotkey")
    assert states(app) == ["recording", "transcribing"]


def test_a_tap_records_nothing(make_app):
    app = make_app()
    app._on_press()
    app._on_release()
    assert jobs(app) == []
    assert printed(app)[-1] == ("ready", "too short, ignored")


def test_running_past_the_limit_is_reported(make_app):
    app = make_app(max_seconds=1)
    app._on_press()
    feed(app.recorder, 40)
    app._on_release()
    assert any("past the 1s limit" in str(item) for item in printed(app))
    assert len(jobs(app)) == 1


# --- wake word ------------------------------------------------------------


def test_the_hotkey_ends_a_wake_recording(make_app):
    app = make_app(wake_end_mode="hotkey")
    app._on_wake()
    assert app.wake._muted.is_set()
    feed(app.recorder, 30)
    app._on_press()
    ((_, trigger),) = jobs(app)
    assert trigger == "wake 0.00"
    assert not app.wake._muted.is_set()

    app._on_release()  # the key-up of the tap that ended it
    assert jobs(app) == []
    app._on_press()  # and the next press is a normal hold
    assert app.recorder.recording


def test_the_hotkey_does_not_end_a_recording_in_silence_mode(make_app):
    app = make_app(wake_end_mode="silence")
    app._on_wake()
    feed(app.recorder, 30)
    app._on_press()
    app._on_release()
    assert app.recorder.recording
    assert jobs(app) == []


@pytest.mark.parametrize("mode", ["silence", "both"])
def test_silence_ends_a_wake_recording(make_app, monkeypatch, mode):
    app = make_app(wake_end_mode=mode, wake_endpoint_silence=0.1)
    monkeypatch.setattr("localflow.endpoint.MIN_UTTERANCE_SECONDS", 0.1)
    app._on_wake()
    feed(app.recorder, 20)
    watcher = threading.Thread(target=app._watch_endpoint, daemon=True)
    watcher.start()
    time.sleep(0.2)
    assert app.recorder.recording  # still talking
    feed(app.recorder, 100, SILENT)
    assert wait_for(lambda: not app.recorder.recording)
    app._stopping.set()
    watcher.join(timeout=2)
    assert len(jobs(app)) == 1


def test_a_false_start_is_thrown_away(make_app):
    app = make_app()
    app._endpointer.heard_speech = True  # left from the recording before
    app._on_wake()
    feed(app.recorder, 40, SILENT)
    app._end_wake_recording(by_hotkey=False)
    assert jobs(app) == []
    assert printed(app)[-1] == ("ready", "nothing said")
    assert not app.recorder.recording
    assert not app.wake._muted.is_set()


def test_a_second_detection_does_not_restart_the_recording(make_app):
    app = make_app()
    app._on_wake()
    feed(app.recorder, 10)
    app._on_wake()
    feed(app.recorder, 10)
    app._end_wake_recording(by_hotkey=True)
    ((clip, _),) = jobs(app)
    assert len(clip) == 20 * BLOCKSIZE


def test_the_phrase_is_ignored_during_a_hold(make_app):
    app = make_app()
    app._on_press()
    feed(app.recorder, 10)
    app._on_wake()
    feed(app.recorder, 10)
    app._on_release()
    ((clip, trigger),) = jobs(app)
    assert (len(clip), trigger) == (20 * BLOCKSIZE, "hotkey")


def test_only_a_wake_recording_reaches_back_in_time(make_app):
    app = make_app(wake_preroll_seconds=0.3)
    feed(app.recorder, 15)
    app._on_wake()
    feed(app.recorder, 10)
    app._end_wake_recording(by_hotkey=True)
    feed(app.recorder, 15)
    app._on_press()
    feed(app.recorder, 10)
    app._on_release()
    assert [len(clip) // BLOCKSIZE for clip, _ in jobs(app)] == [15, 10]


def test_silence_and_the_hotkey_together_end_a_recording_once(make_app, monkeypatch):
    app = make_app()
    app._on_wake()
    feed(app.recorder, 30)
    end = app.recorder.end
    ending = threading.Event()

    def slow_end():
        ending.set()
        time.sleep(0.1)  # time for the other thread to get in
        return end()

    monkeypatch.setattr(app.recorder, "end", slow_end)
    monkeypatch.setattr(app._endpointer, "update", lambda level, now: True)
    app._endpointer.heard_speech = True
    silence = threading.Thread(target=app._watch_endpoint)
    silence.start()
    assert ending.wait(timeout=3)
    app._on_press()
    app._on_release()
    app._stopping.set()
    silence.join(timeout=2)
    recorded = jobs(app)
    assert len(recorded[0][0]) == 30 * BLOCKSIZE
    assert len(recorded) == 1


@pytest.fixture
def checked_app(make_app, monkeypatch):
    """An app whose Whisper hears whatever the test says it does."""
    def make(heard, gpu, during=lambda app: None):
        app = make_app(wake_check=True, wake_preroll_seconds=0.3)
        monkeypatch.setattr(app.transcriber, "device", Device("cuda" if gpu else "cpu", ""))

        def hear(audio, _prompt):
            during(app)
            if isinstance(heard, Exception):
                raise heard
            return heard

        monkeypatch.setattr(app.transcriber, "hear", hear)
        return app
    return make


@pytest.mark.parametrize("gpu", [True, False])
@pytest.mark.parametrize(("heard", "wakes"), [
    ("Hey flow.", True), ("Hey, Flo!", True), ("hey flow, write this", True),
    ("Hey plow.", False), ("Hey glow.", False), ("Hey floor.", False),
    ("workflow", False), ("the flow", False), ("", False), (RuntimeError("no memory"), True),
])
def test_only_the_phrase_itself_wakes_it(checked_app, heard, gpu, wakes):
    app = checked_app(heard, gpu)
    app._on_wake()
    assert app.recorder.recording == app._wake_active == app.wake._muted.is_set() == wakes
    assert jobs(app) == []


def test_a_sound_alike_shows_nothing_on_a_gpu(checked_app):
    app = checked_app("Hey plow.", gpu=True)
    app.wake._trigger._blocked_until = float("inf")
    app._on_wake()
    assert printed(app) == ['\n[wake] ignored, it sounded like "Hey plow."']
    assert app.wake._trigger._blocked_until == 0  # so "hey flow" works straight after


def test_words_said_during_the_check_are_kept(checked_app, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(app_module.time, "monotonic", lambda: clock[0])

    def during(app):
        feed(app.recorder, 10)
        clock[0] += 10 * BLOCKSIZE / 16000

    app = checked_app("Hey flow.", True, during)
    feed(app.recorder, 20)
    app._on_wake()
    assert len(app.recorder.end()) // BLOCKSIZE == 15  # 0.3s before, and the 10 since


def test_a_hotkey_recording_started_during_the_check_is_left_alone(checked_app):
    app = checked_app("Hey flow.", True, during=lambda app: app._on_press())
    app._on_wake()
    assert app.recorder.recording
    assert not app._wake_active


def test_a_recording_ended_during_a_slow_check_is_still_typed(checked_app):
    def during(app):
        feed(app.recorder, 30)
        app._on_press()

    app = checked_app("Hey plow.", False, during)
    app._on_wake()
    assert len(jobs(app)) == 1


def test_a_press_while_the_wake_word_is_starting_waits_for_it(make_app, monkeypatch):
    app = make_app(wake_end_mode="hotkey")
    begin = app.recorder.begin
    pressed = threading.Thread(target=app._on_press)

    def slow_begin(preroll_seconds):
        begin(preroll_seconds)
        pressed.start()
        time.sleep(0.1)

    monkeypatch.setattr(app.recorder, "begin", slow_begin)
    app._on_wake()
    pressed.join(timeout=2)
    assert not app.recorder.recording
    assert not app._wake_active


# --- transcription --------------------------------------------------------

CLIP = np.zeros(16000, dtype=np.float32)


@pytest.fixture
def typed(monkeypatch):
    """Everything the app tries to insert."""
    typed = []

    def inject(text, method, paste_threshold):
        typed.append((text, method, paste_threshold))
        return "type"

    monkeypatch.setattr(app_module.inject, "inject", inject)
    return typed


def hears(app, text):
    app.transcriber.transcribe = lambda clip, beam_size: Transcription(text, 1.0, 0.1)


def transcript(app):
    return "".join(p.read_text(encoding="utf-8") for p in app.log.directory.glob("*.md"))


def test_text_is_inserted_and_logged(make_app, typed):
    app = make_app(inject_method="auto", paste_threshold_chars=99)
    hears(app, "Hello there.")
    outcome = app._transcribe(CLIP, "hotkey")
    assert typed == [("Hello there.", "auto", 99)]
    assert "| type | hotkey\n\nHello there.\n" in transcript(app)
    assert "`Whisper small.en`" in transcript(app)
    assert app.utterances == 1
    assert outcome == ("ready", "12 chars, 0.10s (10x), type")


def test_silence_inserts_nothing(make_app, typed):
    app = make_app()
    hears(app, "")
    assert app._transcribe(CLIP, "hotkey") == ("ready", "no speech detected")
    assert (typed, transcript(app), app.utterances) == ([], "", 0)


@pytest.mark.parametrize("error", [OSError("SendInput sent 0 of 2 events"), TypeError("a bug")])
def test_text_that_could_not_be_inserted_is_still_logged(make_app, monkeypatch, error):
    def refuse(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(app_module.inject, "inject", refuse)
    app = make_app()
    hears(app, "Do not lose me.")
    assert app._transcribe(CLIP, "wake 0.71") == ("error", f"text not inserted: {error}")
    assert "| not inserted | wake 0.71\n\nDo not lose me.\n" in transcript(app)


def test_the_worker_survives_a_failure_and_keeps_order(make_app, typed):
    app = make_app(save_transcripts=False)
    replies = iter([RuntimeError("out of memory"), "One.", "Two."])

    def transcribe(clip, beam_size):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return Transcription(reply, 1.0, 0.1)

    app.transcriber.transcribe = transcribe
    for _ in range(3):
        app._jobs.put((CLIP, "hotkey"))
    app._jobs.put(None)
    app._run_worker()
    assert [text for text, *_ in typed] == ["One.", "Two."]
    assert states(app) == ["error", "ready", "ready"]


def test_the_displays_follow_the_recording_and_not_the_last_result(make_app, typed):
    app = make_app()
    hears(app, "One.")

    def hold():
        app._on_press()
        feed(app.recorder, 20)
        app._on_release()

    def finish_one():
        app._transcribe(*app._jobs.get_nowait())
        app._jobs.task_done()
        app._finish("ready", "")

    hold()
    hold()
    app._on_press()
    finish_one()
    assert app.glow.state == "recording"  # still talking
    app._on_release()  # a tap, too short to keep
    assert app.glow.state == "transcribing"  # the second hold is still waiting
    finish_one()
    assert app.glow.state == "ready"


def test_clipping_is_reported_once(make_app, typed):
    app = make_app()
    hears(app, "Loud.")
    for _ in range(2):
        app._transcribe(np.ones(16000, dtype=np.float32), "hotkey")
    assert sum("clipping" in str(item) for item in printed(app)) == 1


# --- starting, stopping and repairs ---------------------------------------


@pytest.mark.parametrize("error", [RuntimeError("unknown phrase"), ImportError("no openwakeword")])
def test_a_wake_word_that_cannot_load_leaves_the_hotkey_working(make_app, monkeypatch, error):
    def fail():
        raise error

    app = make_app()
    monkeypatch.setattr(app, "_run_console", lambda: None)
    monkeypatch.setattr(app.recorder, "open", lambda: None)
    monkeypatch.setattr(app.transcriber, "load", lambda: None)
    monkeypatch.setattr(app.wake, "load", fail)
    app.warm_up()
    assert app.wake is None
    assert f"\n[wake] disabled: {error}\n" in printed(app)
    app._on_press()
    feed(app.recorder, 10)
    app._on_release()
    assert len(jobs(app)) == 1


@pytest.fixture
def watch(monkeypatch):
    """Runs an app's repair loop on a fast clock until the test ends."""
    started = []
    monkeypatch.setattr(app_module, "WATCH_INTERVAL_S", 0.01)
    monkeypatch.setattr(app_module, "MIC_GAP_S", 0.05)

    def watch(app):
        app._watcher = app._spawn(app._watch)
        started.append(app)

    yield watch
    for app in started:
        app._stopping.set()
        app._watcher.join(timeout=2)
        assert not app._watcher.is_alive()


def test_a_lost_microphone_is_reopened(make_app, monkeypatch, watch):
    app = make_app()
    attempts = []

    def reopen():
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("still unplugged")

    monkeypatch.setattr(app.recorder, "reopen", reopen)
    watch(app)
    assert wait_for(lambda: len(attempts) == 4)  # the third opened and delivered nothing
    assert printed(app) == ["\n[audio] no sound is arriving. Reopening the microphone."]
    app.recorder.last_block = time.monotonic() + 60
    assert wait_for(lambda: app._console.qsize())
    assert printed(app) == ["\n[audio] the microphone is back"]


def test_waking_from_sleep_reinstalls_the_hook(make_app, monkeypatch, watch):
    app = make_app()
    rehooked = []
    monkeypatch.setattr(app.listener, "rehook", lambda: rehooked.append(1))
    monkeypatch.setattr(app.recorder, "reopen", lambda: pytest.fail("it had no time to wake up"))
    monkeypatch.setattr(app_module, "RESUME_GAP_S", 0.005)  # so every interval is a sleep
    watch(app)
    assert wait_for(lambda: len(rehooked) == 10)


def test_closing_waits_for_the_microphone_to_finish_reopening(make_app, monkeypatch, watch):
    app = make_app()
    app.glow = None
    app._printer = threading.current_thread()
    monkeypatch.setattr(app._printer, "join", lambda timeout: None)
    order = []
    reopening = threading.Event()

    def reopen():
        reopening.set()
        time.sleep(0.1)
        order.append("reopened")

    monkeypatch.setattr(app.recorder, "reopen", reopen)
    monkeypatch.setattr(app.recorder, "close", lambda: order.append("closed"))
    watch(app)
    assert reopening.wait(timeout=3)
    app.close()
    assert order == ["reopened", "closed"]


def test_text_the_console_cannot_show_does_not_stop_the_rest(make_app):
    app = make_app()
    shown = []

    def on_status(state, detail):
        detail.encode("ascii")
        shown.append(detail)

    app.on_status = on_status
    for detail in ("one", "caf\u00e9", "two"):
        app._status("ready", detail)
    app._console.put(None)
    app._run_console()
    assert shown == ["one", "two"]


def test_a_missing_microphone_does_not_stop_the_start(make_app, monkeypatch):
    def fail():
        raise RuntimeError("no microphone")

    app = make_app()
    loaded = []
    monkeypatch.setattr(app, "_run_console", lambda: None)
    monkeypatch.setattr(app.recorder, "open", fail)
    monkeypatch.setattr(app.transcriber, "load", lambda: loaded.append("speech"))
    monkeypatch.setattr(app.wake, "load", lambda: loaded.append("wake"))
    app.warm_up()
    assert loaded == ["speech", "wake"]
    assert "\n[audio] no microphone\n" in printed(app)


def test_a_failed_start_can_still_be_closed(make_app, monkeypatch):
    def fail():
        raise RuntimeError("out of memory")

    app = make_app()
    app.glow = None
    monkeypatch.setattr(app.recorder, "open", lambda: None)
    monkeypatch.setattr(app.transcriber, "load", fail)
    app.on_status = lambda state, detail: None
    with pytest.raises(RuntimeError, match="out of memory"):
        app.warm_up()
    app.close()


def test_a_second_copy_does_not_start(monkeypatch, capsys):
    def unreachable(*_args):
        pytest.fail("the second copy went on to start")

    monkeypatch.setattr(main_module.Settings, "load", unreachable)
    monkeypatch.setattr(main_module.config, "update_file", unreachable)
    monkeypatch.setattr(main_module.autostart, "sync", unreachable)
    first = win32event.CreateMutex(None, False, "LocalFlow")
    try:
        assert main_module.main() == 1
    finally:
        first.Close()
    assert "already running" in capsys.readouterr().out


# --- the whole thing ------------------------------------------------------


@pytest.mark.desktop
def test_the_real_app_starts_records_and_stops(sample, monkeypatch):
    reported, typed = [], []
    monkeypatch.setattr(app_module.inject, "inject", lambda text, **_: typed.append(text))
    app = DictationApp(
        Settings(save_transcripts=False), on_status=lambda state, _: reported.append(state)
    )
    app.warm_up()
    seen = {}

    def drive():
        try:
            app.listener.running.wait(timeout=5)
            time.sleep(1)
            app._on_press()
            seen["recording"] = (app.overlay.state, app.glow.state)
            time.sleep(1)
            app._jobs.put((sample("s1"), "test"))
            app._on_release()
            time.sleep(2)
            seen["after"] = (app.overlay.state, app.glow.state)

            app.recorder._stream.abort()  # what an unplugged microphone looks like
            time.sleep(app_module.MIC_GAP_S + 3)
            seen["microphone"] = time.monotonic() - app.recorder.last_block < 1
        finally:
            app.stop()

    driver = threading.Thread(target=drive)
    driver.start()
    app.run()  # returns once stop() has been called
    driver.join(timeout=10)
    app.close()
    assert seen == {"recording": ("recording",) * 2, "after": ("ready",) * 2, "microphone": True}
    assert "quick brown fox" in typed[0].lower()
    assert "transcribing" in reported
    assert "error" not in reported
    assert not app.listener.running.is_set()
