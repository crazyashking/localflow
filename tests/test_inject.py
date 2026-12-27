import ctypes
import time
import tkinter as tk

import pytest
import win32clipboard
import win32con
import win32gui

from localflow import inject


@pytest.fixture
def sent(monkeypatch):
    """The key events that would have been sent."""
    sent = []
    monkeypatch.setattr(inject, "send", sent.extend)
    return sent


def test_input_struct_is_the_size_windows_expects():
    assert ctypes.sizeof(inject.INPUT) == 40


def test_text_is_typed_as_utf16_key_pairs(sent):
    inject.type_text("aé😀\n")
    downs, ups = sent[::2], sent[1::2]
    assert [e.ki.wScan for e in downs] == [0x61, 0xE9, 0xD83D, 0xDE00, 0x0A]
    assert [e.ki.wScan for e in ups] == [e.ki.wScan for e in downs]
    assert {e.ki.dwFlags for e in downs} == {win32con.KEYEVENTF_UNICODE}
    assert {e.ki.dwFlags for e in ups} == {win32con.KEYEVENTF_UNICODE | win32con.KEYEVENTF_KEYUP}


def test_long_text_is_sent_in_pieces(monkeypatch):
    calls = []
    monkeypatch.setattr(inject, "send", calls.append)
    inject.type_text("x" * 250)
    assert [len(events) for events in calls] == [200, 200, 100]


def test_a_refused_send_is_an_error(monkeypatch):
    monkeypatch.setattr(inject.user32, "SendInput", lambda *_: 0)
    with pytest.raises(OSError, match="0 of 1"):
        inject.send([inject.key_event(vk=0x88)])


@pytest.fixture
def used(monkeypatch):
    """Which of the two methods ran."""
    used = []
    monkeypatch.setattr(inject, "type_text", lambda _: used.append("type"))
    monkeypatch.setattr(inject, "paste_text", lambda _: used.append("paste"))
    return used


@pytest.mark.parametrize(("length", "restorable", "method"), [
    (119, True, "type"),
    (120, True, "paste"),
    (120, False, "type"),
])
def test_auto_pastes_only_long_text_over_a_restorable_clipboard(
    monkeypatch, used, length, restorable, method
):
    monkeypatch.setattr(inject, "clipboard_is_restorable", lambda: restorable)
    assert inject.inject("x" * length) == method
    assert used == [method]


@pytest.mark.parametrize("method", ["type", "paste"])
def test_a_chosen_method_is_used_at_any_length(used, method):
    assert inject.inject("x", method=method) == inject.inject("x" * 999, method=method) == method


def test_types_when_pasting_fails(monkeypatch, used, capsys):
    def locked(_text):
        raise OSError("clipboard is locked")

    monkeypatch.setattr(inject, "paste_text", locked)
    assert inject.inject("hello", method="paste") == "type"
    assert used == ["type"]


def test_a_failed_clipboard_write_gives_the_old_text_back(monkeypatch, sent):
    held = ["mine"]

    def write(text, **_):
        held[0] = None  # Windows wants the clipboard emptied before each write
        if text == "dictated":
            raise OSError("write refused")
        held[0] = text

    monkeypatch.setattr(inject, "get_clipboard", lambda: held[0])
    monkeypatch.setattr(inject, "set_clipboard", write)
    monkeypatch.setattr(
        inject.win32clipboard, "CountClipboardFormats", lambda: int(held[0] is not None)
    )
    with pytest.raises(OSError, match="write refused"):
        inject.paste_text("dictated")
    assert held == ["mine"]
    assert sent == []


def test_a_locked_clipboard_is_left_to_whoever_holds_it(monkeypatch, sent):
    writes = []

    def locked(text, **_):
        writes.append(text)
        raise OSError("clipboard is locked")

    monkeypatch.setattr(inject, "get_clipboard", lambda: "old")
    monkeypatch.setattr(inject, "set_clipboard", locked)
    monkeypatch.setattr(inject.win32clipboard, "CountClipboardFormats", lambda: 1)
    with pytest.raises(OSError, match="locked"):
        inject.paste_text("dictated")
    assert writes == ["dictated"]
    assert sent == []


# --- the real clipboard ---------------------------------------------------


@pytest.fixture
def clipboard():
    """Lends the test the clipboard, then puts back the text that was on it."""
    if not inject.clipboard_is_restorable():
        pytest.skip("the clipboard holds something that could not be put back")
    before = inject.get_clipboard()
    yield
    inject.set_clipboard(before)


def copy(*formats):
    """Put (format, data) pairs on the clipboard, as another program would."""
    with inject.open_clipboard():
        win32clipboard.EmptyClipboard()
        for fmt, data in formats:
            if isinstance(fmt, str):
                fmt = win32clipboard.RegisterClipboardFormat(fmt)
            win32clipboard.SetClipboardData(fmt, data)


TEXT = (win32con.CF_UNICODETEXT, "Copied text")


@pytest.mark.desktop
@pytest.mark.parametrize(("formats", "restorable"), [
    ([], True),
    ([TEXT], True),
    ([TEXT, ("DataObject", b"\0" * 8), ("Ole Private Data", b"\0" * 8)], True),
    ([TEXT, ("HTML Format", b"<b>Copied</b>")], False),
    ([TEXT, ("Rich Text Format", rb"{\rtf1}")], False),
    ([("PNG", b"\x89PNG")], False),
], ids=["empty", "text", "text from Office", "html", "rtf", "image"])
def test_only_plain_text_is_restorable(clipboard, formats, restorable):
    copy(*formats)
    assert inject.clipboard_is_restorable() is restorable


@pytest.mark.desktop
@pytest.mark.parametrize("before", ["Something é 漢字 😀", None])
def test_pasting_puts_the_clipboard_back(clipboard, monkeypatch, before):
    inject.set_clipboard(before)
    during = []
    monkeypatch.setattr(inject, "send", lambda _: during.append(inject.get_clipboard()))
    inject.paste_text("dictated", restore_delay=0)
    assert during == ["dictated"]
    assert inject.get_clipboard() == before


@pytest.mark.desktop
def test_only_dictated_text_goes_in_clipboard_history(clipboard, monkeypatch):
    def markers():
        return [
            bool(win32clipboard.IsClipboardFormatAvailable(
                win32clipboard.RegisterClipboardFormat(name)
            ))
            for name in (inject.NOT_IN_HISTORY, inject.CLOUD_UPLOAD)
        ]

    inject.set_clipboard("mine")
    during = []
    monkeypatch.setattr(
        inject, "send", lambda _: during.append((markers(), inject.clipboard_is_restorable()))
    )
    inject.paste_text("dictated", restore_delay=0)
    assert during == [([False, True], True)]  # neither marker blocks the next paste
    assert markers() == [True, False]
    assert inject.clipboard_is_restorable()


@pytest.mark.desktop
def test_something_copied_during_a_paste_is_kept(clipboard, monkeypatch):
    inject.set_clipboard("old")
    monkeypatch.setattr(inject, "send", lambda _: inject.set_clipboard("just copied"))
    inject.paste_text("dictated", restore_delay=0)
    assert inject.get_clipboard() == "just copied"


@pytest.mark.desktop
def test_the_clipboard_is_put_back_when_the_keys_are_refused(clipboard, monkeypatch):
    def refuse(_events):
        raise OSError("refused")

    inject.set_clipboard("mine")
    monkeypatch.setattr(inject, "send", refuse)
    with pytest.raises(OSError, match="refused"):
        inject.paste_text("dictated")
    assert inject.get_clipboard() == "mine"


@pytest.mark.desktop
def test_a_clipboard_held_by_another_program_is_an_oserror(clipboard, monkeypatch):
    def denied():
        raise inject.pywintypes.error(5, "OpenClipboard", "Access is denied.")

    monkeypatch.setattr(inject.win32clipboard, "OpenClipboard", denied)
    with pytest.raises(OSError, match="locked"):
        inject.get_clipboard()
    assert not inject.clipboard_is_restorable()


# --- into a real window ---------------------------------------------------


@pytest.fixture
def field(windows):
    """A focused text box."""
    root = tk.Tk()
    root.attributes("-topmost", True)
    text = tk.Text(root, width=60, height=6)
    text.pack()
    root.update()
    root.focus_force()
    text.focus_set()
    root.update()
    if win32gui.GetForegroundWindow() != win32gui.GetParent(root.winfo_id()):
        root.destroy()
        pytest.skip("Windows did not give the test window focus")
    yield text
    root.destroy()


@pytest.mark.desktop
@pytest.mark.parametrize("method", ["type", "paste"])
def test_text_arrives_in_the_focused_window(clipboard, field, method):
    inject.set_clipboard("mine")
    text = "It’s 100% “real”: café, naïve, 漢字.\nSecond line, " + "and more " * 30
    # Paste waits before it restores the clipboard, and this window can only
    # read it while its own events are running.
    sleep = time.sleep

    def pump(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            field.update()
            sleep(0.005)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inject.time, "sleep", pump)
        inject.inject(text, method=method)
        pump(0.5)
    assert field.get("1.0", "end-1c") == text
    assert inject.get_clipboard() == "mine"
