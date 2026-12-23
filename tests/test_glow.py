import time
from types import SimpleNamespace

import numpy as np
import pytest
import win32con
import win32gui
from helpers import wait_for

from localflow import glow
from localflow.config import CHOICES
from localflow.glow import BorderGlow
from localflow.indicator import BUSY, QUIET, SPEAKING

SCREEN = (0, 0, 640, 360)
THICKNESS = glow.band_thickness(SCREEN, 0.11)


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(glow.time, "perf_counter", lambda: clock.now)
    return clock


class Driver:
    """A glow with no windows, stepped one frame at a time."""

    def __init__(self, clock, **options):
        self.level = 0.0
        self.clock = clock
        self.glow = BorderGlow(lambda: self.level, **options)

    def run(self, state, seconds, level=0.0):
        """Returns the overall alpha on every frame."""
        self.level = level
        self.glow.set_state(state)
        alphas = []
        for _ in range(round(seconds * glow.FPS)):
            self.clock.now += glow.FRAME_S
            self.glow._advance()
            alphas.append(self.glow._alpha)
        return np.array(alphas)


@pytest.fixture
def drive(clock):
    return lambda **options: Driver(clock, **options)


# --- geometry -------------------------------------------------------------


@pytest.mark.parametrize("size", [(640, 360), (1920, 1080), (1080, 1920), (3440, 1440)])
def test_the_bands_cover_the_rim_exactly_once(size):
    w, h = size
    thickness = glow.band_thickness((0, 0, w, h), 0.11)
    canvas = np.zeros((h, w), dtype=int)
    for x, y, band_w, band_h in glow.rim_rects(w, h, thickness):
        canvas[y : y + band_h, x : x + band_w] += 1
    expected = np.ones((h, w), dtype=int)
    expected[thickness:-thickness, thickness:-thickness] = 0
    assert np.array_equal(canvas, expected)


def test_distance_is_continuous_across_neighbouring_bands():
    w, h = SCREEN[2:]
    whole = glow.edge_distance(SCREEN, np.arange(w), np.arange(h), THICKNESS)
    assert whole[0].max() == 0
    assert whole[h // 2, w // 2] == THICKNESS - 1
    for x, y, band_w, band_h in glow.rim_rects(w, h, THICKNESS):
        part = glow.edge_distance(
            SCREEN, np.arange(x, x + band_w), np.arange(y, y + band_h), THICKNESS
        )
        assert np.array_equal(part, whole[y : y + band_h, x : x + band_w])


@pytest.mark.parametrize("origin", CHOICES["glow_sweep_from"])
def test_the_entrance_starts_where_it_is_told_to(origin):
    field = np.broadcast_to(glow.wash_position(origin, 64, 36), (36, 64))
    row = 0 if "top" in origin else -1 if "bottom" in origin else 18
    column = 0 if "left" in origin else -1 if "right" in origin else 32
    assert field[row, column] == field.min() == 0.0
    assert field.max() == 1.0


# --- colour ---------------------------------------------------------------


def test_the_band_is_bright_at_the_edge_and_gone_at_the_inside(drive):
    driver = drive()
    driver.run("recording", 1.5, level=1.0)
    colours = driver.glow._rim_colours(THICKNESS).astype(int)
    alpha = colours[:, 3]
    assert colours.shape == (THICKNESS, 4)
    assert alpha[0] > 150
    assert alpha[-1] == 0
    assert (np.diff(alpha) <= 0).all()
    assert (colours[:, :3] <= alpha[:, None]).all()  # premultiplied


def test_a_louder_voice_makes_a_thicker_band(drive):
    def reach(level):
        driver = drive()
        driver.run("recording", 1.5, level)
        return np.count_nonzero(driver.glow._rim_colours(THICKNESS)[:, 3])

    assert 0 < reach(0.0) < reach(0.4) < reach(1.0)


def test_each_state_has_its_colour(drive):
    driver = drive()
    for state, level, colour in [
        ("recording", 0.0, QUIET), ("recording", 1.0, SPEAKING),
        ("transcribing", 0.0, BUSY), ("ready", 0.0, QUIET),
    ]:
        driver.run(state, 2.0, level)
        assert driver.glow._colour == pytest.approx(colour, abs=0.01)


# --- when it shows --------------------------------------------------------


def test_it_is_dark_until_the_first_recording(drive):
    driver = drive()
    for state in ("loading", "ready", "error", "ready"):
        assert driver.run(state, 0.5).max() == 0.0


def test_it_lingers_after_an_utterance_and_then_leaves(drive):
    driver = drive(linger_seconds=2.0)
    driver.run("recording", 1.0, level=1.0)
    driver.run("transcribing", 0.5)
    lingering = driver.run("ready", 1.9)
    assert lingering[-1] == pytest.approx(glow.LINGER_LEVEL, abs=0.01)
    assert driver.run("ready", 1.0)[-1] == 0.0


def test_no_linger_leaves_at_once(drive):
    driver = drive(linger_seconds=0)
    driver.run("recording", 1.0)
    assert driver.run("ready", 0.5)[-1] == 0.0


def test_decoding_pulses_without_going_dark(drive):
    driver = drive()
    driver.run("recording", 1.0)
    pulse = driver.run("transcribing", 4.0)[60:]
    assert pulse.min() > 0.2
    assert pulse.max() - pulse.min() > 0.2


@pytest.mark.parametrize("sweep_seconds", [0.7, 0.0])
def test_brightness_never_jumps(drive, sweep_seconds):
    driver = drive(sweep_seconds=sweep_seconds)
    alphas = np.concatenate([
        driver.run("recording", 1.0, level=1.0), driver.run("recording", 1.0, level=0.0),
        driver.run("transcribing", 1.0), driver.run("ready", 3.0),
    ])
    assert alphas[-1] == 0.0
    assert np.abs(np.diff(alphas)).max() < 0.15


def test_the_entrance_plays_once_per_utterance(drive):
    driver = drive(sweep_seconds=0.7)
    driver.run("recording", 0.35)
    assert driver.glow._sweep == pytest.approx(0.5, abs=0.03)
    driver.run("recording", 1.0)
    driver.run("transcribing", 0.2)
    assert driver.glow._sweep == 1.0
    driver.run("ready", 3.0)
    assert driver.glow._sweep == 0.0


# --- the entrance ---------------------------------------------------------


def test_the_front_crosses_the_whole_screen():
    border = BorderGlow(lambda: 0.0)
    fronts = []
    for sweep in np.linspace(0.0, 1.0, 50):
        border._sweep = sweep
        fronts.append(border._wash_front())
    assert fronts[0] == pytest.approx(-glow.WASH_EDGE)  # nothing is lit yet
    assert fronts[-1] >= 1.0 + glow.WASH_EDGE - 1e-9  # the far side is fully lit
    assert (np.diff(fronts) > 0).all()


def test_the_entrance_ends_on_exactly_what_the_bands_draw(drive):
    driver = drive()
    driver.run("recording", 2.0, level=0.5)
    colours = driver.glow._wash_colours(THICKNESS).reshape(glow.WASH_STEPS, THICKNESS, 4)
    assert np.array_equal(colours[-1], driver.glow._rim_colours(THICKNESS))
    driver.glow._sweep = 0.5
    middle = driver.glow._wash_colours(THICKNESS).reshape(glow.WASH_STEPS, THICKNESS, 4)
    assert middle[-1, -1, 3] > 40  # halfway through, the inside of the screen is lit
    assert middle[0].max() == 0  # and ahead of the front it is not


# --- on the desktop -------------------------------------------------------


@pytest.fixture
def running():
    border = BorderGlow(lambda: 0.7, sweep_seconds=0.4, linger_seconds=0.3)
    border.start()
    time.sleep(0.5)
    yield border
    border.stop()
    assert not border._thread.is_alive()


def shown(windows):
    return {bool(win32gui.IsWindowVisible(window.hwnd)) for window in windows}


@pytest.mark.desktop
def test_the_wash_hands_over_to_the_bands_and_focus_never_moves(running):
    focus = win32gui.GetForegroundWindow()
    running.set_state("recording")
    time.sleep(0.2)
    assert (shown(running._washes), shown(running._bands)) == ({True}, {False})
    for window in running._washes + running._bands:
        style = win32gui.GetWindowLong(window.hwnd, win32con.GWL_EXSTYLE)
        assert style & win32con.WS_EX_TRANSPARENT  # clicks go through to what is below
    time.sleep(0.6)
    assert (shown(running._washes), shown(running._bands)) == ({False}, {True})
    running.set_state("ready")
    time.sleep(1.2)
    assert (shown(running._washes), shown(running._bands)) == ({False}, {False})
    assert win32gui.GetForegroundWindow() == focus


@pytest.mark.desktop
def test_it_goes_back_on_top(monkeypatch):
    monkeypatch.setattr(glow, "TOPMOST_INTERVAL_S", 0.05)
    border = BorderGlow(lambda: 0.7, sweep_seconds=0)
    border.start()
    try:
        assert wait_for(lambda: len(border._bands) == 4)
        band = border._bands[0].hwnd
        win32gui.SetWindowPos(
            band, win32con.HWND_NOTOPMOST, 0, 0, 0, 0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE,
        )
        assert wait_for(
            lambda: win32gui.GetWindowLong(band, win32con.GWL_EXSTYLE) & win32con.WS_EX_TOPMOST
        )
    finally:
        border.stop()


@pytest.mark.desktop
def test_it_survives_losing_its_windows_while_it_is_hidden(monkeypatch):
    monkeypatch.setattr(glow, "TOPMOST_INTERVAL_S", 0.05)
    border = BorderGlow(lambda: 0.7, sweep_seconds=0)
    border.start()
    try:
        assert wait_for(lambda: len(border._bands) == 4)
        lost = border._bands[0]
        win32gui.PostMessage(lost.hwnd, win32con.WM_CLOSE, 0, 0)
        assert wait_for(lambda: border._bands and border._bands[0] is not lost)
        assert border._thread.is_alive()
    finally:
        border.stop()


@pytest.mark.desktop
def test_it_rebuilds_when_windows_takes_its_windows_away(running, capsys):
    running.set_state("recording")
    time.sleep(0.8)
    lost = running._bands[0]
    lost.bitmap.dc, real = 0, lost.bitmap.dc  # as a sleep does
    time.sleep(1.0)
    assert running._bands[0] is not lost
    assert shown(running._bands) == {True}
    assert "Windows stopped accepting frames" in capsys.readouterr().out
    win32gui.DeleteDC(real)


def test_a_glow_that_cannot_start_only_reports_it(monkeypatch, capsys):
    def fail():
        raise OSError("no displays")

    monkeypatch.setattr(glow, "monitors", fail)
    border = BorderGlow(lambda: 0.0)
    border.start()
    border._thread.join(timeout=2)
    assert "no displays" in capsys.readouterr().out


@pytest.mark.desktop
def test_drawing_leaves_time_for_the_rest_of_the_app():
    driver = Driver(SimpleNamespace(now=0.0))
    border = driver.glow
    border._build()
    try:
        # The entrance covers the whole screen, and is over in under a second.
        for sweep, windows, frames in ((0.5, border._washes, 2), (1.0, border._bands, 0.5)):
            border.state, border._gate.speaking = "recording", True
            border._fade = border._bright = border._ripple = border._level = 1.0
            border._sweep = sweep
            timings = []
            for _ in range(60):
                started = time.perf_counter()
                border._draw()
                timings.append(time.perf_counter() - started)
            assert border._shown is windows
            assert np.median(timings) < glow.FRAME_S * frames
    finally:
        border._destroy()
