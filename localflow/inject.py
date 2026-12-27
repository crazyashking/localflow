"""Put text into whichever window has focus.

"type" sends Unicode key events. It works in terminals and leaves the clipboard
alone, and takes longer for longer text.

"paste" borrows the clipboard and sends Ctrl+V. It is instant at any length and
is the only thing that works in some Electron apps.

"auto" pastes long text and types the rest. It never pastes over a clipboard it
could not put back, such as an image or copied files.
"""

from __future__ import annotations

import contextlib
import ctypes
import time
from array import array
from collections.abc import Iterator
from ctypes import wintypes

import pywintypes
import win32clipboard
import win32con

user32 = ctypes.WinDLL("user32", use_last_error=True)

VK_V = 0x56

# A very large SendInput call can be dropped, and pauses let the app keep up.
TYPE_CHUNK = 200

# Windows derives the other three from CF_UNICODETEXT.
TEXT_FORMATS = {
    win32con.CF_UNICODETEXT, win32con.CF_TEXT, win32con.CF_OEMTEXT, win32con.CF_LOCALE,
}
# Keeps text out of Windows clipboard history, and off the user's other devices.
NOT_IN_HISTORY = "ExcludeClipboardContentFromMonitorProcessing"
# With a zero in it, keeps text off those devices and still allows it in history.
CLOUD_UPLOAD = "CanUploadToCloudClipboard"

# Office, Explorer and .NET apps add these to a plain text copy. They hold no
# content of their own. Their ids differ per session, so they are matched by name.
BOOKKEEPING_FORMATS = {
    "DataObject",
    "Ole Private Data",
    "Object Descriptor",
    "Link Source Descriptor",
    "Preferred DropEffect",
    NOT_IN_HISTORY,
    CLOUD_UPLOAD,
}


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class MOUSEINPUT(ctypes.Structure):
    """Never sent, but it is the largest member of INPUT and so sets its size.

    SendInput rejects every call when that size is wrong.
    """

    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class INPUT(ctypes.Structure):
    class _Union(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _Union)]


user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
user32.SendInput.restype = wintypes.UINT


def inject(text: str, method: str = "auto", paste_threshold: int = 120) -> str:
    """Insert text at the cursor. Returns the method used: "type" or "paste"."""
    if method not in ("type", "paste"):
        pastes = len(text) >= paste_threshold and clipboard_is_restorable()
        method = "paste" if pastes else "type"
    problem = None
    if method == "paste":
        try:
            paste_text(text)
            return "paste"
        except OSError as exc:
            problem = exc
    type_text(text)
    if problem:  # said last, because printing can block
        print(f"\n[inject] could not paste ({problem}), so the text was typed")
    return "type"


def type_text(text: str) -> None:
    events = []
    for unit in array("H", text.encode("utf-16-le")):
        events.append(key_event(scan=unit, flags=win32con.KEYEVENTF_UNICODE))
        events.append(key_event(
            scan=unit, flags=win32con.KEYEVENTF_UNICODE | win32con.KEYEVENTF_KEYUP
        ))
    for i in range(0, len(events), TYPE_CHUNK):
        send(events[i : i + TYPE_CHUNK])
        time.sleep(0.001)


def paste_text(text: str, restore_delay: float = 0.35) -> None:
    """Paste text, then put the old clipboard back.

    The target app reads the clipboard some time after Ctrl+V arrives. Restoring
    before it does pastes the old contents, and Electron apps are slow to read.
    Clipboard history needs the delay too: it missed text held for 0.2 seconds.

    The old text goes back marked as private, or history would list it twice.
    """
    previous = get_clipboard()
    try:
        set_clipboard(text, in_history=True)
    except OSError:
        # Only if it got as far as emptying the clipboard. Otherwise what is there
        # now belongs to the user.
        if not win32clipboard.CountClipboardFormats():
            with contextlib.suppress(OSError):
                set_clipboard(previous)
        raise
    try:
        send([
            key_event(vk=win32con.VK_CONTROL),
            key_event(vk=VK_V),
            key_event(vk=VK_V, flags=win32con.KEYEVENTF_KEYUP),
            key_event(vk=win32con.VK_CONTROL, flags=win32con.KEYEVENTF_KEYUP),
        ])
        time.sleep(restore_delay)
    finally:
        with contextlib.suppress(OSError):
            if get_clipboard() == text:  # otherwise the user has copied something
                set_clipboard(previous)


def key_event(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    return INPUT(type=win32con.INPUT_KEYBOARD, ki=KEYBDINPUT(vk, scan, flags))


def send(events: list[INPUT]) -> None:
    sent = user32.SendInput(len(events), (INPUT * len(events))(*events), ctypes.sizeof(INPUT))
    if sent != len(events):
        raise OSError(f"SendInput sent {sent} of {len(events)} events")


@contextlib.contextmanager
def open_clipboard() -> Iterator[None]:
    """Hold the clipboard open, waiting briefly if another app has it.

    pywintypes.error is not an OSError, so it is converted here and callers only
    have one exception to handle.
    """
    for attempt in range(10):
        try:
            win32clipboard.OpenClipboard()
            break
        except pywintypes.error as exc:
            if attempt == 9:
                raise OSError(f"clipboard is locked: {exc.strerror}") from exc
            time.sleep(0.02)
    try:
        yield
    except pywintypes.error as exc:
        raise OSError(f"clipboard error: {exc.strerror}") from exc
    finally:
        with contextlib.suppress(pywintypes.error):
            win32clipboard.CloseClipboard()


def get_clipboard() -> str | None:
    """The text on the clipboard, or None if it holds no text."""
    with open_clipboard():
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
            return win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
    return None


def set_clipboard(text: str | None, in_history: bool = False) -> None:
    """Replace the clipboard with text, or empty it."""
    with open_clipboard():
        win32clipboard.EmptyClipboard()
        if text is not None:
            win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
            marker = CLOUD_UPLOAD if in_history else NOT_IN_HISTORY
            win32clipboard.SetClipboardData(
                win32clipboard.RegisterClipboardFormat(marker), bytes(4)
            )


def clipboard_is_restorable() -> bool:
    """True if the clipboard is empty or holds only text.

    Only text can be put back, so a format that is not known to be safe counts
    as something the user would lose.
    """
    try:
        with open_clipboard():
            fmt = 0
            while fmt := win32clipboard.EnumClipboardFormats(fmt):
                if fmt not in TEXT_FORMATS and _format_name(fmt) not in BOOKKEEPING_FORMATS:
                    return False
            return True
    except OSError:
        return False


def _format_name(fmt: int) -> str | None:
    try:
        return win32clipboard.GetClipboardFormatName(fmt)
    except pywintypes.error:  # standard formats have no name
        return None
