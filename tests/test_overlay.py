import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest
import win32api
import win32con
import win32gui

from localflow.config import PROJECT_ROOT
from localflow.overlay import HEIGHT, MIN_OPACITY, WIDTH, WaveOverlay


@pytest.mark.parametrize(("setting", "used"), [(0.0, MIN_OPACITY), (0.5, 0.5), (9.0, 1.0)])
def test_opacity_stays_findable(setting, used):
    assert WaveOverlay(lambda: 0.0, opacity=setting).opacity == used


@pytest.mark.parametrize(("asked", "given"), [
    ((-1500, 200), (-1500, 200)),
    ((-9999, -9999), (-1920, 0)),
    ((-1000, 9999), (-1000, 1080 - HEIGHT)),
    ((-100, 50), (-WIDTH, 50)),
])
def test_a_position_is_kept_on_its_monitor(monkeypatch, asked, given):
    """On a 1920x1080 monitor to the left of the primary one."""
    monkeypatch.setattr(win32api, "MonitorFromRect", lambda rect, flags: "left monitor")
    monkeypatch.setattr(
        win32api, "GetMonitorInfo", lambda monitor: {"Monitor": (-1920, 0, 0, 1080)}
    )
    assert WaveOverlay._on_screen(*asked) == given


def pump(overlay, seconds=0.3):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        overlay._root.update()
        time.sleep(0.005)


def place(overlay):
    return overlay._root.winfo_x(), overlay._root.winfo_y()


@pytest.fixture
def show(windows):
    shown = []

    def show(**options):
        overlay = WaveOverlay(lambda: 0.5, **options)
        overlay._build()
        overlay._tick()
        shown.append(overlay)
        pump(overlay)
        return overlay

    yield show
    for overlay in shown:
        overlay._root.destroy()


def drag(overlay, dx, dy):
    overlay._on_drag_start(SimpleNamespace(x_root=500, y_root=500))
    overlay._on_drag_move(SimpleNamespace(x_root=500 + dx, y_root=500 + dy))
    pump(overlay)
    overlay._on_drag_end(None)


@pytest.mark.desktop
def test_dragging_moves_it_and_reports_where(show):
    moves = []
    overlay = show(on_move=lambda x, y: moves.append((x, y)))
    x, y = place(overlay)
    drag(overlay, -120, -200)
    assert place(overlay) == (x - 120, y - 200)
    assert moves == [(x - 120, y - 200)]


@pytest.mark.desktop
def test_a_click_is_not_a_drag(show):
    overlay = show(on_move=lambda x, y: pytest.fail("a click saved the position"))
    overlay._on_drag_start(SimpleNamespace(x_root=500, y_root=500))
    overlay._on_drag_end(None)


@pytest.mark.desktop
def test_it_cannot_be_dragged_or_saved_off_the_screen(show):
    overlay = show(position=(99999, 99999))
    corner = place(overlay)
    assert corner == WaveOverlay._on_screen(99999, 99999)
    drag(overlay, 5000, 5000)
    assert place(overlay) == corner


@pytest.mark.desktop
def test_it_comes_back_when_its_monitor_goes_away(show):
    overlay = show()
    overlay._root.geometry("+99999+99999")
    pump(overlay)
    overlay._next_topmost = 0.0
    pump(overlay)
    assert place(overlay) == WaveOverlay._on_screen(99999, 99999)


@pytest.mark.desktop
def test_it_fades_in_to_its_opacity(show):
    overlay = show(opacity=0.6)
    pump(overlay, 1.0)
    assert overlay._root.attributes("-alpha") == pytest.approx(0.6, abs=0.01)


@pytest.mark.desktop
def test_each_state_shows_its_own_shape(show):
    overlay = show()

    def visible(state):
        overlay.set_state(state)
        pump(overlay, 0.1)
        canvas = overlay._canvas
        items = {"bars": overlay._bars[0], "line": overlay._line, "pulse": overlay._pulse}
        return {name for name, i in items.items() if canvas.itemcget(i, "state") != "hidden"}

    assert visible("ready") == {"line"}
    assert visible("recording") == {"bars"}
    assert visible("transcribing") == {"line", "pulse"}
    assert visible("ready") == {"line"}


@pytest.mark.desktop
def test_it_survives_a_failing_frame(show, monkeypatch, capsys):
    overlay = show()
    calls = []

    def fail():
        calls.append(1)
        raise RuntimeError("bad frame")

    monkeypatch.setattr(overlay, "_frame", fail)
    pump(overlay)
    assert len(calls) > 3
    assert capsys.readouterr().out.count("bad frame") == 1


@pytest.mark.desktop
def test_it_never_takes_focus():
    # In its own process, because Tk only takes focus for the first window that a
    # process creates.
    script = textwrap.dedent("""
        import os, threading, time, win32gui, win32process
        from localflow.overlay import WaveOverlay

        overlay = WaveOverlay(lambda: 0.5)
        taken = []

        def watch():
            for _ in range(100):
                window = win32gui.GetForegroundWindow()
                owner = win32process.GetWindowThreadProcessId(window)[1] if window else 0
                taken.append(owner == os.getpid())
                time.sleep(0.01)
            overlay.stop()

        threading.Thread(target=watch, daemon=True).start()
        overlay.run()
        print("taken" if any(taken) else "kept")
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30
    )
    assert result.stdout.strip() == "kept", result.stderr


@pytest.mark.desktop
def test_it_is_on_top_and_out_of_alt_tab(show):
    overlay = show()
    style = win32gui.GetWindowLong(overlay._hwnd(), win32con.GWL_EXSTYLE)
    for flag in (win32con.WS_EX_NOACTIVATE, win32con.WS_EX_TOOLWINDOW, win32con.WS_EX_TOPMOST):
        assert style & flag
    assert not style & win32con.WS_EX_TRANSPARENT  # it has to receive the drag
