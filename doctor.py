"""Find out which part of LocalFlow is not working: python doctor.py

Checks the microphone, the keyboard hook and sending keys, one at a time.
gate_check.py covers the model and the GPU.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np
import win32con

from localflow import audio, inject
from localflow.config import Settings
from localflow.hotkey import HotkeyListener, key_name

LISTEN_SECONDS = 4
KEY_SECONDS = 6
UNASSIGNED_KEY = 0x88  # no keyboard has it and no program reacts to it

SILENT_PEAK = 0.005
QUIET_PEAK = 0.05


def ok(message: str) -> bool:
    print(f"  [ok]   {message}")
    return True


def fail(message: str, fix: str) -> bool:
    print(f"  [FAIL] {message}\n         {fix}")
    return False


def check_microphone(settings: Settings) -> bool:
    print("\nMicrophone")
    for index, name in audio.input_devices():
        print(f"    [{index}] {name}")
    try:
        recorder = audio.Recorder(device=settings.input_device)
        recorder.open()
    except RuntimeError as exc:
        return fail(str(exc), "Set input_device in settings.json to part of a name listed above.")

    print(f"\n  Recording for {LISTEN_SECONDS} seconds. Say something now.")
    recorder.begin()
    for _ in range(LISTEN_SECONDS * 10):
        time.sleep(0.1)
        print(f"\r  level |{'#' * int(recorder.live_level * 45):.<45}|", end="", flush=True)
    clip = recorder.end()
    recorder.close()
    print()

    if clip is None:
        return fail("no audio arrived", "Try a different input_device.")
    peak = float(np.abs(clip).max())
    clipped = audio.clipped_fraction(clip)
    if peak < SILENT_PEAK:
        return fail(
            "the microphone is silent",
            "Check that it is not muted, and that desktop apps may use it in\n"
            "         Windows Settings > Privacy & security > Microphone.",
        )
    if clipped > audio.CLIPPING_LIMIT:
        return fail(
            f"the microphone is clipping ({clipped:.1%} of samples maxed out)",
            "Lower its input volume in Windows Sound settings (try 60-75).",
        )
    if peak < QUIET_PEAK:
        print("  [warn] very quiet. Raise the input volume in Windows Sound settings.")
    return ok(f"recording, peak level {peak:.2f}")


def check_keys(settings: Settings) -> bool:
    print("\nKeyboard hook")
    key = key_name(settings.hotkey_vk)
    presses = []
    listener = HotkeyListener(
        vk=settings.hotkey_vk,
        on_press=lambda: presses.append(time.monotonic()),
        on_release=lambda: None,
        suppress=settings.hotkey_suppress,
    )
    threading.Thread(target=listener.run, daemon=True).start()
    if not listener.running.wait(timeout=2):
        return fail("the keyboard hook did not install", "Close overlay and macro tools.")
    ok("installed")

    print("\nSending keys")
    try:
        inject.send([
            inject.key_event(vk=UNASSIGNED_KEY),
            inject.key_event(vk=UNASSIGNED_KEY, flags=win32con.KEYEVENTF_KEYUP),
        ])
    except OSError as exc:
        listener.stop()
        return fail(str(exc), "Another program is blocking simulated input.")
    ok("Windows accepted a simulated key press")

    print(f"\n  Press and release {key} a few times in the next {KEY_SECONDS} seconds.")
    time.sleep(KEY_SECONDS)
    listener.stop()
    if presses:
        return ok(f"{key} pressed {len(presses)} time(s)")
    if listener.events_seen > 2:  # more than the two sent above
        return fail(f"saw other keys, and never {key}", "Check hotkey_vk in settings.json.")
    return fail("saw no key presses", "Security or anti-cheat software may be blocking the hook.")


def main() -> int:
    settings = Settings.load()
    results = [check_microphone(settings), check_keys(settings)]
    if not all(results):
        return 1
    print("\nNo problems found. If dictation still does nothing, click into a text field\n"
          "first and then hold the hotkey: text goes to whichever window has focus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
