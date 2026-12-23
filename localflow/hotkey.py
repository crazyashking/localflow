"""Global push-to-talk key, through a low-level keyboard hook.

The hook procedure runs on the thread that installed it and holds up every key
press on the machine until it returns, so callbacks must only hand work off.
Windows silently removes a hook that is too slow.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable
from ctypes import wintypes

import win32api
import win32con

user32 = ctypes.WinDLL("user32", use_last_error=True)

LLKHF_INJECTED = 0x10
WM_REHOOK = win32con.WM_USER + 17
LRESULT = ctypes.c_ssize_t


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

user32.SetWindowsHookExW.argtypes = (ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD)
user32.SetWindowsHookExW.restype = wintypes.HHOOK
user32.CallNextHookEx.argtypes = (wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
user32.CallNextHookEx.restype = LRESULT
user32.UnhookWindowsHookEx.argtypes = (wintypes.HHOOK,)
user32.GetMessageW.argtypes = (
    ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT,
)

KEY_NAMES = {
    0xA2: "Left Ctrl",
    0xA3: "Right Ctrl",
    0xA0: "Left Shift",
    0xA1: "Right Shift",
    0xA4: "Left Alt",
    0xA5: "Right Alt",
    0x14: "Caps Lock",
    0x91: "Scroll Lock",
    0x7A: "F11",
    0x7B: "F12",
}


def key_name(vk: int) -> str:
    return KEY_NAMES.get(vk, f"VK 0x{vk:02X}")


class HotkeyListener:
    """Calls on_press and on_release once each per hold, however long it lasts."""

    def __init__(
        self,
        vk: int,
        on_press: Callable[[], None],
        on_release: Callable[[], None],
        suppress: bool = True,
        allow_injected: bool = False,
        report: Callable[[str], None] = print,
    ):
        self.vk = vk
        self.on_press = on_press
        self.on_release = on_release
        self.suppress = suppress
        # Synthetic keys are ignored so that typing a transcription cannot press
        # the hotkey. Tests turn this on to press it themselves.
        self.allow_injected = allow_injected
        self.report = report
        self.running = threading.Event()
        self.events_seen = 0

        self._hook = None
        self._thread_id = 0
        self._down = False
        # Windows keeps a pointer to this, so it has to outlive the hook.
        self._proc = HOOKPROC(self._hook_proc)

    def run(self) -> None:
        """Install the hook and pump messages until stop()."""
        self._thread_id = win32api.GetCurrentThreadId()
        self._hook = self._install()
        self.running.set()
        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_REHOOK:
                    self._reinstall()
        finally:
            self.running.clear()
            user32.UnhookWindowsHookEx(self._hook)

    def rehook(self) -> None:
        """Replace the hook. Windows drops it across a sleep and reports nothing."""
        # Posted, because a hook belongs to the thread that installed it.
        win32api.PostThreadMessage(self._thread_id, WM_REHOOK, 0, 0)

    def stop(self) -> None:
        if self.running.is_set():
            win32api.PostThreadMessage(self._thread_id, win32con.WM_QUIT, 0, 0)

    def _install(self) -> int:
        hook = user32.SetWindowsHookExW(win32con.WH_KEYBOARD_LL, self._proc, None, 0)
        if not hook:
            raise ctypes.WinError(ctypes.get_last_error())
        return hook

    def _reinstall(self) -> None:
        try:
            old, self._hook = self._hook, self._install()
        except OSError as exc:
            self.report(f"\n[hotkey] could not reinstall the hook: {exc}")
            return
        user32.UnhookWindowsHookEx(old)
        # A key held when the machine slept never sent its key-up, and the
        # recording it started is still waiting for one.
        if self._down:
            self._down = False
            self._call(self.on_release)

    def _hook_proc(self, code: int, wparam: int, lparam: int) -> int:
        if code == win32con.HC_ACTION:
            key = KBDLLHOOKSTRUCT.from_address(lparam)
            if self._handle(wparam, key):
                return 1  # swallowed
        return user32.CallNextHookEx(self._hook, code, wparam, lparam)

    def _handle(self, message: int, key: KBDLLHOOKSTRUCT) -> bool:
        """Process one key event. True if the focused app should not see it."""
        self.events_seen += 1
        if key.vkCode != self.vk or (key.flags & LLKHF_INJECTED and not self.allow_injected):
            return False
        down = message in (win32con.WM_KEYDOWN, win32con.WM_SYSKEYDOWN)
        if down != self._down:  # a held key repeats its key-down
            self._down = down
            self._call(self.on_press if down else self.on_release)
        return self.suppress

    def _call(self, callback: Callable[[], None]) -> None:
        # An exception here would lose the hook's return value.
        try:
            callback()
        except Exception as exc:
            self.report(f"\n[hotkey] callback error: {exc!r}")
