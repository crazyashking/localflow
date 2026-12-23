"""Console entry point: python -m localflow"""

from __future__ import annotations

import contextlib
import sys

import win32api
import win32event
import winerror

from . import __version__, audio, autostart, config, glow
from .app import DictationApp
from .config import Settings
from .hotkey import key_name
from .wake import phrase_label

ICONS = {
    "loading": "...",
    "ready": "  o",
    "recording": " ((",
    "transcribing": " ~~",
    "error": "  !",
}


def print_status(state: str, detail: str) -> None:
    end = "\n" if state == "error" else ""
    print(f"\r{ICONS[state]} {state:<13} {detail:<58}", end=end, flush=True)


def print_banner(settings: Settings, app: DictationApp, startup: str) -> None:
    device = app.transcriber.device
    print(f"LocalFlow {__version__}: local dictation, nothing leaves this machine")
    print("-" * 62)
    print(f"  hotkey    hold {key_name(settings.hotkey_vk)}")
    print(f"  model     {app.transcriber.spec.label}, {settings.language}")
    print(f"  device    {device}, {device.reason}")
    if not device.is_gpu:
        print('            slow? set "model": "base.en" in settings.json')
    if settings.wake_word:
        silence = f"{settings.wake_endpoint_silence:.1f}s silence"
        ends = {"hotkey": "tap the hotkey", "silence": silence}.get(
            settings.wake_end_mode, f"{silence}, or tap the hotkey"
        )
        print(f'  wake word say "{phrase_label(settings.wake_phrase)}", ends on {ends}')
    if settings.input_device is None:
        print("  mic       system default")
        for index, name in audio.input_devices()[:4]:
            print(f"              [{index}] {name}")
    else:
        print(f"  mic       {settings.input_device}")
    print(f"  output    cursor + {settings.transcript_dir}")
    if startup:
        print(f"  startup   {startup}")
    print("-" * 62)


def main() -> int:
    # Two copies would both type everything. Windows frees the name on exit.
    instance = win32event.CreateMutex(None, False, "LocalFlow")
    if win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS:
        print("LocalFlow is already running.")
        return 1

    settings = Settings.load()
    # Adds settings from newer versions, so they can be found in the file. load()
    # has already reported a file that cannot be read.
    with contextlib.suppress(ValueError, OSError):
        config.update_file()
    startup = autostart.sync(settings.start_on_login)
    glow.enable_dpi_awareness()

    try:
        app = DictationApp(settings, on_status=print_status)
    except Exception as exc:
        print(f"\nstartup failed: {exc}")
        return 1
    print_banner(settings, app, startup)

    try:
        app.warm_up()
        app.say("\n\nReady. Close this window to quit.\n")
        app.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        app.say(f"\nLocalFlow stopped: {exc}")
        return 1
    finally:
        app.close()
        instance.Close()
    print(f"\n\nstopped after {app.utterances} utterance(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
