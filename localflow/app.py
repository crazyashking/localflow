"""Wires the microphone, hotkey, wake word, model and overlays together.

The hotkey hook and the wake word detector only start and stop recordings. One
worker thread does the slow part, so utterances come out in the order they were
spoken. Tk needs the main thread, so the capsule runs there.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections.abc import Callable

import numpy as np

from . import audio, config, inject
from .asr import Transcriber
from .config import Settings
from .endpoint import SilenceEndpointer
from .glow import BorderGlow
from .history import TranscriptLog
from .hotkey import HotkeyListener, key_name
from .models import SAMPLE_RATE
from .overlay import WaveOverlay
from .wake import CHECKS, WakeListener, phrase_label

ENDPOINT_POLL_S = 0.05

WATCH_INTERVAL_S = 1.0
RESUME_GAP_S = 5.0  # an interval that takes this long means the machine slept
MIC_GAP_S = 3.0  # a working microphone delivers audio every 64ms


class DictationApp:
    def __init__(self, settings: Settings, on_status: Callable[[str, str], None]):
        self.settings = settings
        self.on_status = on_status
        self.utterances = 0

        self.wake: WakeListener | None = None
        if settings.wake_word:
            self.wake = WakeListener(
                on_wake=self._on_wake,
                phrase=settings.wake_phrase,
                threshold=settings.wake_threshold,
                patience=settings.wake_patience,
                debounce_seconds=settings.wake_debounce_seconds,
            )
        self.recorder = audio.Recorder(
            device=settings.input_device,
            max_seconds=settings.max_seconds,
            min_seconds=settings.min_seconds,
            level_ceiling=settings.mic_level_ceiling,
            on_block=self.wake.feed if self.wake else None,
        )
        self.transcriber = Transcriber(settings.model, settings.language, settings.device)
        self.listener = HotkeyListener(
            vk=settings.hotkey_vk,
            on_press=self._on_press,
            on_release=self._on_release,
            suppress=settings.hotkey_suppress,
            report=self.say,
        )
        self.log = TranscriptLog(settings.transcript_dir) if settings.save_transcripts else None

        self.overlay: WaveOverlay | None = None
        if settings.overlay:
            moved = settings.overlay_x is not None and settings.overlay_y is not None
            self.overlay = WaveOverlay(
                get_level=lambda: self.recorder.live_level,
                position=(settings.overlay_x, settings.overlay_y) if moved else None,
                bottom_margin=settings.overlay_bottom_margin,
                opacity=settings.overlay_opacity,
                on_move=self._save_overlay_position,
            )
        self.glow: BorderGlow | None = None
        if settings.glow:
            self.glow = BorderGlow(
                get_level=lambda: self.recorder.live_level,
                opacity=settings.glow_opacity,
                thickness=settings.glow_thickness,
                all_monitors=settings.glow_monitors == "all",
                sweep_from=settings.glow_sweep_from,
                sweep_seconds=settings.glow_sweep_seconds,
                linger_seconds=settings.glow_linger_seconds,
            )

        # Each job is a clip and what started it. None stops the worker.
        self._jobs: queue.Queue[tuple[np.ndarray, str] | None] = queue.Queue()
        self._stopping = threading.Event()
        self._worker: threading.Thread | None = None
        self._watcher: threading.Thread | None = None
        self._warned_clipping = False

        # Lines and statuses to print. Writing to a console can block, for as long
        # as someone has text selected in it, and the keyboard hook must not.
        self._console: queue.SimpleQueue[str | tuple[str, str] | None] = queue.SimpleQueue()

        # The hotkey, the wake word and the silence timer start and stop
        # recordings from three different threads.
        self._lock = threading.RLock()
        self._wake_active = False  # the current recording was started by the wake word
        self._endpointer = SilenceEndpointer(settings.wake_endpoint_silence)
        self._swallow_release = False

    # --- lifecycle --------------------------------------------------------

    def warm_up(self) -> None:
        """Open the microphone and load the models."""
        self._printer = self._spawn(self._run_console)
        self._status("loading", "opening microphone")
        try:
            self.recorder.open()
        except RuntimeError as exc:  # it can appear after login, and _watch keeps trying
            self.say(f"\n[audio] {exc}\n")

        self._status("loading", f"loading model on {self.transcriber.device.name}")
        started = time.perf_counter()
        self.transcriber.load()
        self._status("ready", f"model warm in {time.perf_counter() - started:.1f}s")

        if self.wake:
            self._status("loading", "loading wake word model")
            try:
                self.wake.load()
            except Exception as exc:  # the hotkey works without it
                self.say(f"\n[wake] disabled: {exc}\n")
                self.wake = None

    def run(self) -> None:
        """Take dictation until stop() is called."""
        self._worker = self._spawn(self._run_worker)
        # GetMessage never returns to Python, so on the main thread the hook
        # would block Ctrl+C.
        self._spawn(self._run_hotkey)
        if not self.listener.running.wait(timeout=2):
            raise RuntimeError("could not install the keyboard hook")
        self._watcher = self._spawn(self._watch)

        ready = f"hold {key_name(self.settings.hotkey_vk)} to dictate"
        if self.wake:
            self._spawn(self.wake.run)
            if self.settings.wake_end_mode != "hotkey":
                self._spawn(self._watch_endpoint)
            ready += f', or say "{phrase_label(self.settings.wake_phrase)}"'
        if self.glow:
            self.glow.start()
        self._status("ready", ready)

        if self.overlay:
            self.overlay.run()
        else:
            while not self._stopping.wait(0.2):
                pass

    def stop(self) -> None:
        """Make run() return. Safe to call from any thread."""
        self._stopping.set()
        if self.overlay:
            self.overlay.stop()

    def close(self) -> None:
        """Shut everything down, giving a transcription under way 5 seconds to finish."""
        self._stopping.set()
        for part in (self.glow, self.listener, self.wake):
            if part:
                part.stop()
        if self._watcher:  # it may be reopening the microphone
            self._watcher.join(timeout=2)
        self.recorder.close()
        if self._worker:
            self._jobs.put(None)
            self._worker.join(timeout=5)
        self._console.put(None)
        self._printer.join(timeout=1)

    def _spawn(self, target: Callable[[], None]) -> threading.Thread:
        thread = threading.Thread(target=target, name=f"localflow{target.__name__}", daemon=True)
        thread.start()
        return thread

    def _run_hotkey(self) -> None:
        self.listener.run()
        if not self._stopping.is_set():
            self.say("\n[hotkey] the keyboard hook stopped, so LocalFlow is closing. "
                     "Start it again to carry on.")
            self.stop()

    def _watch(self) -> None:
        """Repair the hook after a sleep, and the microphone whenever it goes quiet."""
        last = time.monotonic()
        check_mic_at = last + MIC_GAP_S
        lost_at = None
        while not self._stopping.wait(WATCH_INTERVAL_S):
            now = time.monotonic()
            if now - last > RESUME_GAP_S:
                self.say(f"\n[hotkey] the machine slept for {now - last:.0f}s, "
                         "reinstalling the keyboard hook")
                self.listener.rehook()
                check_mic_at = now + MIC_GAP_S  # the microphone needs a moment to wake up

            heard_at = self.recorder.last_block
            if lost_at is not None and heard_at > lost_at:
                lost_at = None
                self.say("\n[audio] the microphone is back")
            if now > max(check_mic_at, heard_at + MIC_GAP_S):
                if lost_at is None:
                    lost_at = now
                    self.say("\n[audio] no sound is arriving. Reopening the microphone.")
                with contextlib.suppress(RuntimeError):  # not back yet
                    self.recorder.reopen()
                    check_mic_at = time.monotonic() + MIC_GAP_S
            last = time.monotonic()

    # --- recording --------------------------------------------------------

    def _on_press(self) -> None:
        with self._lock:
            if not self._wake_active:
                self.recorder.begin()
                self._status("recording", "listening")
                return
            # This press can only end the wake word recording, so its key-up must
            # not be taken for the end of a hold.
            self._swallow_release = True
            if self.settings.wake_end_mode != "silence":
                self._end_wake_recording(by_hotkey=True)

    def _on_release(self) -> None:
        with self._lock:
            if self._swallow_release:
                self._swallow_release = False
            else:
                self._queue_recording("hotkey")

    def _queue_recording(self, trigger: str) -> None:
        clip = self.recorder.end()
        if self.recorder.overflowed:
            self.say("\n[audio] some microphone samples were dropped, so this transcription "
                     "may be inaccurate")
        if self.recorder.hit_cap:
            self.say(f"\n[audio] you spoke past the {self.settings.max_seconds}s limit, and "
                     "the rest was not recorded. Raise max_seconds in settings.json.")
        if clip is None:
            self._finish("ready", "too short, ignored")
            return
        self._jobs.put((clip, trigger))
        self._status("transcribing", f"{len(clip) / SAMPLE_RATE:.1f}s captured")

    # --- wake word --------------------------------------------------------

    def _on_wake(self) -> None:
        if self.recorder.recording:
            return
        said = self.recorder.recent()
        heard_at = time.monotonic()
        # A GPU answers in 0.2s, so nothing shows until the phrase is confirmed. A
        # CPU takes about 2s, so there the recording starts first and may be dropped.
        check_first = self.transcriber.device.is_gpu
        if check_first and not self._confirm_wake(said):
            return
        self._begin_wake_recording(time.monotonic() - heard_at)
        if not check_first and not self._confirm_wake(said):
            with self._lock:
                if self._wake_active:  # neither the hotkey nor silence ended it yet
                    self._wake_active = False
                    self.recorder.end()
                    self._finish("ready", "not the wake phrase")
                    self.wake.unmute()

    def _confirm_wake(self, said: np.ndarray) -> bool:
        """Ask Whisper whether the wake phrase was really said."""
        if not self.settings.wake_check or self.settings.wake_phrase not in CHECKS:
            return True
        prompt, expected = CHECKS[self.settings.wake_phrase]
        try:
            heard = self.transcriber.hear(said, prompt)
        except Exception as exc:  # better a false start than a wake word that is dead
            self.say(f"\n[wake] could not check the phrase: {exc!r}")
            return True
        if expected.search(heard):
            return True
        self.say(f'\n[wake] ignored, it sounded like "{heard}"')
        self.wake.reject()
        return False

    def _begin_wake_recording(self, seconds_ago: float) -> None:
        with self._lock:
            if self.recorder.recording:
                return
            # So that saying the phrase while dictating does nothing.
            self.wake.mute()
            self.recorder.begin(self.settings.wake_preroll_seconds + seconds_ago)
            self._endpointer.reset(time.monotonic())
            self._wake_active = True
            if self.settings.wake_end_mode == "hotkey":
                ends = f"tap {key_name(self.settings.hotkey_vk)} when done"
            else:
                ends = f"{self.settings.wake_endpoint_silence:.1f}s silence ends it"
            self._status("recording", f"listening, {ends}")

    def _watch_endpoint(self) -> None:
        """End a wake word recording once the speaker has gone quiet."""
        while not self._stopping.wait(ENDPOINT_POLL_S):
            with self._lock:
                if self._wake_active and self._endpointer.update(
                    self.recorder.live_level, time.monotonic()
                ):
                    self._end_wake_recording(by_hotkey=False)

    def _end_wake_recording(self, by_hotkey: bool) -> None:
        self._wake_active = False
        self.say(f"\n[wake] ended by {'hotkey' if by_hotkey else 'silence'}")
        if by_hotkey or self._endpointer.heard_speech:
            self._queue_recording(f"wake {self.wake.last_score:.2f}")
        else:
            # A false start. Whisper would invent a sentence for the silence.
            self.recorder.end()
            self._finish("ready", "nothing said")
        self.wake.unmute()

    # --- transcription ----------------------------------------------------

    def _run_worker(self) -> None:
        while (job := self._jobs.get()) is not None:
            try:
                outcome = self._transcribe(*job)
            except Exception as exc:
                outcome = "error", repr(exc)
            self._jobs.task_done()
            self._finish(*outcome)

    def _transcribe(self, clip: np.ndarray, trigger: str) -> tuple[str, str]:
        """Handle one utterance. Returns the status to report."""
        clipped = audio.clipped_fraction(clip)
        if clipped > audio.CLIPPING_LIMIT and not self._warned_clipping:
            self._warned_clipping = True
            self.say(f"\n[audio] the microphone is clipping ({clipped:.1%} of samples maxed "
                     "out), which hurts accuracy.\n        Lower its input volume in Windows "
                     "Sound settings (try 60-75).")

        result = self.transcriber.transcribe(clip, beam_size=self.settings.beam_size)
        if not result.text:
            return "ready", "no speech detected"

        try:
            method = inject.inject(
                result.text,
                method=self.settings.inject_method,
                paste_threshold=self.settings.paste_threshold_chars,
            )
            outcome = "ready", (f"{len(result.text)} chars, {result.decode_seconds:.2f}s "
                                f"({result.speed:.0f}x), {method}")
        except Exception as exc:
            # Logged below all the same, so the words can be copied from there.
            method = "not inserted"
            outcome = "error", f"text not inserted: {exc}"
        self.utterances += 1
        if self.log:
            self.log.append(
                result, model=self.transcriber.spec.label, method=method, trigger=trigger
            )
        return outcome

    # --- status -----------------------------------------------------------

    def say(self, line: str) -> None:
        self._console.put(line)

    def _status(self, state: str, detail: str) -> None:
        self._console.put((state, detail))
        self._show(state)

    def _finish(self, state: str, detail: str) -> None:
        """Report how a recording ended. The displays move on only if none is running."""
        with self._lock:
            self._console.put((state, detail))
            if not self.recorder.recording:
                self._show("transcribing" if self._jobs.unfinished_tasks else state)

    def _show(self, state: str) -> None:
        for display in (self.overlay, self.glow):
            if display:
                display.set_state(state)

    def _run_console(self) -> None:
        while (item := self._console.get()) is not None:
            # Text the console cannot show must not silence everything after it.
            with contextlib.suppress(ValueError, OSError):
                if isinstance(item, str):
                    print(item, flush=True)
                else:
                    self.on_status(*item)

    def _save_overlay_position(self, x: int, y: int) -> None:
        try:
            config.update_file(overlay_x=x, overlay_y=y)
        except (ValueError, OSError) as exc:
            self.say(f"\n[overlay] could not save its position: {exc}")
