import ctypes
import threading
import time

import pytest
import win32con
from helpers import wait_for

from localflow import hotkey, inject
from localflow.hotkey import KBDLLHOOKSTRUCT, LLKHF_INJECTED, HotkeyListener

KEY = 0x88  # unassigned, so nothing on the machine reacts to it
DOWN, UP = win32con.WM_KEYDOWN, win32con.WM_KEYUP


@pytest.fixture
def calls():
    return []


@pytest.fixture
def listener(calls):
    return HotkeyListener(KEY, lambda: calls.append("press"), lambda: calls.append("release"))


def send(listener, message, vk=KEY, flags=0):
    """One event through the real hook procedure. True if it was swallowed."""
    key = KBDLLHOOKSTRUCT(vkCode=vk, flags=flags)
    return listener._hook_proc(win32con.HC_ACTION, message, ctypes.addressof(key)) == 1


def test_a_held_key_is_one_press_and_one_release(listener, calls):
    for _ in range(300):  # Windows repeats the key-down about 30 times a second
        assert send(listener, DOWN)
    assert calls == ["press"]
    assert send(listener, UP)
    assert calls == ["press", "release"]


def test_alt_combinations_count_as_presses(listener, calls):
    send(listener, win32con.WM_SYSKEYDOWN)
    send(listener, win32con.WM_SYSKEYUP)
    assert calls == ["press", "release"]


def test_other_keys_pass_through(listener, calls):
    assert not send(listener, DOWN, vk=0x41)
    assert calls == []


def test_simulated_keys_are_ignored(listener, calls):
    assert not send(listener, DOWN, flags=LLKHF_INJECTED)
    assert calls == []


def test_without_suppress_the_key_still_reaches_other_programs(calls):
    listener = HotkeyListener(KEY, lambda: calls.append("press"), lambda: None, suppress=False)
    assert not send(listener, DOWN)
    assert calls == ["press"]


def test_a_failing_callback_does_not_break_the_hook(calls, capsys):
    listener = HotkeyListener(KEY, lambda: 1 / 0, lambda: calls.append("release"))
    assert send(listener, DOWN)
    assert send(listener, UP)
    assert calls == ["release"]
    assert "ZeroDivisionError" in capsys.readouterr().out


def test_reinstalling_releases_a_key_held_across_a_sleep(listener, calls, monkeypatch):
    removed = []
    monkeypatch.setattr(listener, "_install", lambda: 2)
    monkeypatch.setattr(hotkey.user32, "UnhookWindowsHookEx", removed.append)
    listener._hook = 1
    send(listener, DOWN)
    listener._reinstall()
    assert calls == ["press", "release"]
    assert (listener._hook, removed) == (2, [1])
    send(listener, DOWN)
    assert calls[-1] == "press"  # the next press works again


def test_a_failed_reinstall_keeps_the_old_hook(listener, monkeypatch, capsys):
    def fail():
        raise OSError("no hook for you")

    monkeypatch.setattr(listener, "_install", fail)
    listener._hook = 1
    listener._reinstall()
    assert listener._hook == 1
    assert "no hook for you" in capsys.readouterr().out


@pytest.mark.desktop
def test_the_real_hook(calls):
    listener = HotkeyListener(
        KEY, lambda: calls.append("press"), lambda: calls.append("release"), allow_injected=True
    )
    thread = threading.Thread(target=listener.run, daemon=True)
    thread.start()
    assert listener.running.wait(timeout=2)

    def tap():
        inject.send([inject.key_event(vk=KEY)] * 3)
        inject.send([inject.key_event(vk=KEY, flags=win32con.KEYEVENTF_KEYUP)])

    tap()
    assert wait_for(lambda: calls == ["press", "release"])
    first = listener._hook
    listener.rehook()
    assert wait_for(lambda: listener._hook != first)
    tap()
    assert wait_for(lambda: calls == ["press", "release"] * 2)
    listener.stop()
    thread.join(timeout=2)
    assert not thread.is_alive()
    tap()
    time.sleep(0.2)
    assert len(calls) == 4
