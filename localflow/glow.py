"""The edge glow: light around the rim of the screen while an utterance is in flight.

It needs a different alpha at every pixel, which Tk cannot do, so it draws with
numpy into Win32 layered windows. Three things keep that inside a 60 fps frame:

  - Four bands cover the rim, about a third of the pixels of a full window.
  - Colour depends only on the distance to the screen edge, so a frame fills a
    small table and looks every pixel up in it.
  - The entrance, which does cover the whole screen, is drawn at quarter size and
    stretched.

It runs on its own thread and reports a failure instead of raising it, because
dictation does not depend on it.
"""

from __future__ import annotations

import colorsys
import contextlib
import ctypes
import math
import struct
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from functools import cache

import numpy as np
import pywintypes
import win32api
import win32con
import win32gui

from .indicator import BUSY, QUIET, TOPMOST_INTERVAL_S, SpeechGate, blend

gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
gdi32.CreateDIBSection.argtypes = (
    wintypes.HDC, ctypes.c_char_p, wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
)
gdi32.CreateDIBSection.restype = wintypes.HBITMAP

FPS = 60
FRAME_S = 1.0 / FPS

# The band is a wide soft body plus a tight bright core along the screen edge.
BODY_GAMMA = 2.4
BODY_WEIGHT = 0.52
CORE_WEIGHT = 0.70
CORE_FALLOFF = 11.0
THICK_REST = 0.46  # thickness in silence, as a fraction of full

# How brightness and thickness respond to loudness. The knee keeps the loud end
# responding, where a plain multiply would clip.
RESPONSE_KNEE = 2.4
ARMED_LEVEL = 0.34  # brightness while recording and silent
SPEAK_FLOOR = 0.46
LINGER_LEVEL = 0.22
THINK_BASE = 0.40  # the pulse while decoding
THINK_SWING = 0.17
THINK_HZ = 0.55

# Easing times in seconds. A fast attack and slow release keep the band from
# flickering between syllables.
ATTACK_TAU = 0.045
RELEASE_TAU = 0.220
COLOUR_TAU = 0.13
BRIGHT_TAU = 0.085
RIPPLE_TAU = 0.30
FADE_IN_S = 0.22
FADE_OUT_S = 0.38

# The ripple that travels along the band while you speak: two waves at unrelated
# speeds, so the pattern does not visibly repeat.
RIPPLE_SIZE = 0.20
RIPPLE_WAVES = ((0.6, 2.3, 0.55), (0.4, 3.7, -0.31))  # weight, cycles, speed

# The entrance: light crosses the screen, then recedes into the rim.
WASH_SCALE = 4  # drawn at this fraction of full size
WASH_STEPS = 48  # levels of gain in its colour table
WASH_EDGE = 0.42  # softness of the leading edge, as a fraction of the crossing
WASH_PEAK = 0.42
WASH_SHAPE = 1.4

# Sleeping, unplugging a monitor or changing resolution can invalidate every
# window here, after which drawing fails on each frame until they are rebuilt.
RESUME_GAP_S = 5.0  # a gap this long between frames means the machine slept
GEOMETRY_CHECK_S = 2.0
FAILED_FRAME_LIMIT = 8

Rect = tuple[int, int, int, int]  # left, top, width, height


def enable_dpi_awareness() -> None:
    """Draw in real pixels. Has to be called before the process has a window."""
    per_monitor_v2 = ctypes.c_void_p(-4)
    ctypes.windll.user32.SetProcessDpiAwarenessContext(per_monitor_v2)


def monitors() -> list[Rect]:
    """Every display, with the primary one first. Empty while Windows cannot say."""
    try:
        rects = [rect for _, _, rect in win32api.EnumDisplayMonitors()]
    except pywintypes.error:
        return []
    found = [(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in rects]
    return sorted(found, key=lambda m: (m[:2] != (0, 0), m))


def band_thickness(screen: Rect, fraction: float) -> int:
    return max(8, round(min(screen[2:]) * fraction))


def rim_rects(w: int, h: int, thickness: int) -> list[Rect]:
    """The rim as four rectangles that never overlap.

    Two layered windows over one pixel blend twice, which would leave a bright
    square in each corner.
    """
    middle = h - 2 * thickness
    return [
        (0, 0, w, thickness),
        (0, h - thickness, w, thickness),
        (0, thickness, thickness, middle),
        (w - thickness, thickness, thickness, middle),
    ]


def edge_distance(screen: Rect, xs: np.ndarray, ys: np.ndarray, thickness: int) -> np.ndarray:
    """Distance from each pixel to the nearest screen edge, capped at the band.

    Every band measures the same thing in screen coordinates, so they meet
    without a seam.
    """
    _, _, w, h = screen
    xs, ys = xs[None, :], ys[:, None]
    nearest = np.minimum(np.minimum(xs, w - 1 - xs), np.minimum(ys, h - 1 - ys))
    return np.clip(nearest, 0, thickness - 1).astype(np.float32)


def wash_position(origin: str, w: int, h: int) -> np.ndarray:
    """How far along the crossing each pixel is: 0 where light enters, 1 opposite.

    Broadcasts to (h, w). An edge origin only varies along one axis.
    """
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    axes = []
    if "left" in origin or "right" in origin:
        axes.append(xs if "left" in origin else 1.0 - xs)
    if "top" in origin or "bottom" in origin:
        axes.append(ys if "top" in origin else 1.0 - ys)
    return sum(axes) / len(axes)


def smoothstep(x):
    """Ease a 0 to 1 ramp in and out. Works on numbers and arrays."""
    return x * x * (3.0 - 2.0 * x)


def response(level: float) -> float:
    """Loudness to visual response, 0 to 1."""
    return math.expm1(-RESPONSE_KNEE * level) / math.expm1(-RESPONSE_KNEE)


def ease(tau: float) -> float:
    """The fraction to move each frame for an easing time of tau seconds."""
    return 1.0 - math.exp(-FRAME_S / tau)


@cache
def _window_class() -> int:
    window_class = win32gui.WNDCLASS()
    window_class.lpszClassName = "LocalFlowGlow"
    window_class.hInstance = win32api.GetModuleHandle(None)
    window_class.lpfnWndProc = {}
    return win32gui.RegisterClass(window_class)


class _Bitmap:
    """A 32-bit bitmap in its own device context, with its pixels as an array."""

    def __init__(self, w: int, h: int):
        # BITMAPINFOHEADER. The negative height puts the top row first.
        header = struct.pack(
            "<IiiHHIIiiII", 40, w, -h, 1, 32, win32con.BI_RGB, 0, 0, 0, 0, 0
        )
        bits = ctypes.c_void_p()
        self.dc = win32gui.CreateCompatibleDC(0)
        self._handle = gdi32.CreateDIBSection(
            self.dc, header, win32con.DIB_RGB_COLORS, ctypes.byref(bits), None, 0
        )
        if not self._handle:
            error = ctypes.WinError(ctypes.get_last_error())
            win32gui.DeleteDC(self.dc)
            raise error
        self._previous = win32gui.SelectObject(self.dc, self._handle)
        memory = (ctypes.c_uint8 * (w * h * 4)).from_address(bits.value)
        self.pixels = np.ctypeslib.as_array(memory).reshape(h, w, 4)

    def destroy(self) -> None:
        win32gui.SelectObject(self.dc, self._previous)
        win32gui.DeleteObject(self._handle)
        win32gui.DeleteDC(self.dc)


class _LayeredWindow:
    """A hidden, click-through, topmost window with per-pixel alpha."""

    def __init__(self, rect: Rect, thickness: int):
        self.x, self.y, self.w, self.h = rect
        self.thickness = thickness
        self.bitmap = _Bitmap(self.w, self.h)
        try:
            self.hwnd = win32gui.CreateWindowEx(
                win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_TOPMOST
                | win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW,
                _window_class(), None, win32con.WS_POPUP, *rect, 0, 0, 0, None,
            )
        except pywintypes.error:
            self.bitmap.destroy()
            raise

    def show(self, visible: bool) -> None:
        win32gui.ShowWindow(
            self.hwnd, win32con.SW_SHOWNOACTIVATE if visible else win32con.SW_HIDE
        )

    def raise_to_top(self) -> None:
        # Without SWP_SHOWWINDOW, since the bands are hidden most of the time.
        win32gui.SetWindowPos(
            self.hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE,
        )

    def push(self) -> None:
        """Put the bitmap on screen."""
        opaque = (win32con.AC_SRC_OVER, 0, 255, win32con.AC_SRC_ALPHA)
        win32gui.UpdateLayeredWindow(
            self.hwnd, None, (self.x, self.y), (self.w, self.h),
            self.bitmap.dc, (0, 0), 0, opaque, win32con.ULW_ALPHA,
        )

    def destroy(self) -> None:
        # The window first, and whatever happens to the rest: it may be on screen.
        with contextlib.suppress(pywintypes.error):
            win32gui.DestroyWindow(self.hwnd)
        self.bitmap.destroy()


class _Band(_LayeredWindow):
    """One side of the rim."""

    def __init__(self, screen: Rect, rect: Rect, thickness: int):
        x, y, w, h = rect
        super().__init__((screen[0] + x, screen[1] + y, w, h), thickness)
        self.horizontal = w > h
        self.length = max(w, h)
        self._distance = edge_distance(
            screen, np.arange(x, x + w), np.arange(y, y + h), thickness
        )
        self._still = self._distance.astype(np.uint16)
        self._rippled = np.empty_like(self._distance)

    def render(self, colours: np.ndarray, ripple: np.ndarray | None) -> None:
        index = self._still
        if ripple is not None:
            # Scaling the distance moves the band's inner edge, which looks
            # liquid. Scaling the brightness would only twinkle.
            along = ripple[None, :] if self.horizontal else ripple[:, None]
            np.multiply(self._distance, along, out=self._rippled)
            index = np.rint(self._rippled, out=self._rippled).astype(np.uint16)
        # The ripple can index past the end of the table, which clip handles.
        np.take(colours, index, axis=0, mode="clip", out=self.bitmap.pixels)


class _Wash(_LayeredWindow):
    """The entrance: one full-screen window, shown only while it runs."""

    def __init__(self, screen: Rect, thickness: int, origin: str):
        super().__init__(screen, thickness)
        self.small_w, self.small_h = self.w // WASH_SCALE, self.h // WASH_SCALE
        self.small = _Bitmap(self.small_w, self.small_h)
        win32gui.SetStretchBltMode(self.bitmap.dc, win32con.HALFTONE)

        xs = np.arange(self.small_w) * (self.w / self.small_w)
        ys = np.arange(self.small_h) * (self.h / self.small_h)
        self._distance = edge_distance(screen, xs, ys, thickness).astype(np.uint16)
        self._position = wash_position(origin, self.small_w, self.small_h)

    def render(self, colours: np.ndarray, front: float) -> None:
        """Light everything the front has passed. `colours` has one row per gain."""
        gain = smoothstep(np.clip((front - self._position) / WASH_EDGE, 0.0, 1.0))
        row = (gain * (WASH_STEPS - 1)).astype(np.uint16)
        np.take(
            colours, row * self.thickness + self._distance,
            axis=0, mode="clip", out=self.small.pixels,
        )

    def push(self) -> None:
        win32gui.StretchBlt(
            self.bitmap.dc, 0, 0, self.w, self.h,
            self.small.dc, 0, 0, self.small_w, self.small_h, win32con.SRCCOPY,
        )
        super().push()

    def destroy(self) -> None:
        super().destroy()
        self.small.destroy()


class BorderGlow:
    """Drive it with start(), set_state() and stop()."""

    def __init__(
        self,
        get_level: Callable[[], float],
        *,
        opacity: float = 0.85,
        thickness: float = 0.11,
        all_monitors: bool = False,
        sweep_from: str = "left",
        sweep_seconds: float = 0.7,
        linger_seconds: float = 2.0,
    ):
        self.get_level = get_level
        self.opacity = max(0.0, min(opacity, 1.0))
        self.thickness = max(0.02, min(thickness, 0.30))
        self.all_monitors = all_monitors
        self.sweep_from = sweep_from
        self.sweep_seconds = sweep_seconds
        self.linger_seconds = linger_seconds
        self.state = "ready"

        self._bands: list[_Band] = []
        self._washes: list[_Wash] = []
        self._shown: list[_LayeredWindow] = []
        self._thread = threading.Thread(target=self._run, name="localflow-glow", daemon=True)
        self._stopping = threading.Event()

        self._gate = SpeechGate()
        self._colour = QUIET
        self._level = 0.0
        self._bright = 0.0  # what the voice asks for
        self._fade = 0.0  # how far in or out it has faded
        self._sweep = 0.0  # how far through the entrance it is
        self._ripple = 0.0
        self._phase = 0.0
        self._linger_until = 0.0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def set_state(self, state: str) -> None:
        """Safe to call from any thread."""
        # Only an utterance earns the linger. Reaching "ready" at startup does not.
        if state == "ready" and self.state in ("recording", "transcribing"):
            self._linger_until = time.perf_counter() + self.linger_seconds
        self.state = state

    # --- windows ----------------------------------------------------------

    def _build(self) -> None:
        screens = monitors() if self.all_monitors else monitors()[:1]
        for screen in screens:
            thickness = band_thickness(screen, self.thickness)
            for rect in rim_rects(*screen[2:], thickness):
                self._bands.append(_Band(screen, rect, thickness))
            if self.sweep_seconds > 0:
                self._washes.append(_Wash(screen, thickness, self.sweep_from))

    def _rebuild(self) -> list[Rect]:
        """Returns the layout it built for, or [] to have the next check try again."""
        self._destroy()
        layout = monitors()
        try:
            self._build()
        except (OSError, pywintypes.error):  # the displays may still be waking up
            self._destroy()
            return []
        return layout

    def _destroy(self) -> None:
        for window in (*self._bands, *self._washes):
            # After a sleep the handles may already be gone.
            with contextlib.suppress(pywintypes.error):
                window.destroy()
        self._bands, self._washes, self._shown = [], [], []

    def _show(self, windows: list) -> None:
        """Show these windows and hide the rest.

        Bands and washes are never up together, because the rim would blend twice.
        """
        if windows is self._shown:
            return
        for window in self._shown:
            window.show(False)
        for window in windows:
            window.show(True)
        self._shown = windows

    # --- the loop ---------------------------------------------------------

    def _run(self) -> None:
        try:
            self._build()
            self._loop()
        except Exception as exc:
            print(f"\n[glow] the edge glow stopped: {exc!r}\n"
                  '       Dictation still works. Set "glow": false in settings.json '
                  "to turn this off.")
        finally:
            self._destroy()

    def _loop(self) -> None:
        layout = monitors()
        failed_frames = 0
        now = next_frame = time.perf_counter()
        next_geometry_check = now + GEOMETRY_CHECK_S
        next_topmost = now + TOPMOST_INTERVAL_S

        while not self._stopping.is_set():
            last_frame, now = now, time.perf_counter()
            reason = ""
            if now - last_frame > RESUME_GAP_S:
                reason = f"the machine slept for {now - last_frame:.0f}s"
            elif failed_frames > FAILED_FRAME_LIMIT:
                reason = "Windows stopped accepting frames"
            elif now >= next_geometry_check:
                next_geometry_check = now + GEOMETRY_CHECK_S
                if monitors() != layout:
                    reason = "the displays changed"
            if reason:
                print(f"\n[glow] rebuilding: {reason}")
                layout = self._rebuild()
                failed_frames = 0

            win32gui.PumpWaitingMessages()

            self._advance()
            try:
                if now >= next_topmost:
                    for window in (*self._bands, *self._washes):
                        window.raise_to_top()
                    next_topmost = now + TOPMOST_INTERVAL_S
                self._draw()
                failed_frames = 0
            except pywintypes.error:
                failed_frames += 1

            next_frame = max(next_frame + FRAME_S, time.perf_counter() - FRAME_S)
            time.sleep(max(0.0, next_frame - time.perf_counter()))

    # --- animation --------------------------------------------------------

    def _visible(self) -> bool:
        if self.state == "ready":
            return time.perf_counter() < self._linger_until
        return self.state in ("recording", "transcribing")

    def _advance(self) -> None:
        """Move every animated value on by one frame."""
        self._phase += FRAME_S
        recording = self.state == "recording"

        level = self.get_level() if recording else 0.0
        self._level += (level - self._level) * ease(
            ATTACK_TAU if level > self._level else RELEASE_TAU
        )

        if recording:
            colour = self._gate.update(self._level)
        elif self.state == "transcribing":
            colour = BUSY
        elif self.state == "ready":
            colour = QUIET
        else:
            colour = self._colour
        self._colour = blend(self._colour, colour, ease(COLOUR_TAU))
        self._bright += (self._target_brightness() - self._bright) * ease(BRIGHT_TAU)

        speaking = recording and self._gate.speaking
        self._ripple += (float(speaking) - self._ripple) * ease(RIPPLE_TAU)

        if not self._visible():
            self._fade = max(0.0, self._fade - FRAME_S / FADE_OUT_S)
            if self._fade == 0.0:
                self._sweep = 0.0
        elif self.sweep_seconds > 0:
            self._fade = 1.0  # the entrance does the fading in
            self._sweep = min(1.0, self._sweep + FRAME_S / self.sweep_seconds)
        else:
            self._fade = min(1.0, self._fade + FRAME_S / FADE_IN_S)

    def _target_brightness(self) -> float:
        if self.state == "ready":
            return LINGER_LEVEL
        if self.state == "transcribing":
            return THINK_BASE + THINK_SWING * math.sin(2 * math.pi * THINK_HZ * self._phase)
        if self.state == "recording" and self._gate.speaking:
            return SPEAK_FLOOR + (1.0 - SPEAK_FLOOR) * response(self._level)
        return ARMED_LEVEL

    # --- drawing ----------------------------------------------------------

    @property
    def _alpha(self) -> float:
        return smoothstep(self._fade) * self._bright

    def _draw(self) -> None:
        if self._alpha <= 0.004:
            self._show([])
        elif self._washes and self._sweep < 1.0:
            self._show(self._washes)
            front = self._wash_front()
            for wash in self._washes:
                wash.render(self._wash_colours(wash.thickness), front)
                wash.push()
        else:
            self._show(self._bands)
            for band in self._bands:
                band.render(self._rim_colours(band.thickness), self._ripple_wave(band.length))
                band.push()

    def _rim_alpha(self, thickness: int) -> np.ndarray:
        """Alpha at each distance from the screen edge."""
        reach = thickness * (THICK_REST + (1.0 - THICK_REST) * response(self._level))
        t = np.arange(thickness, dtype=np.float32) / reach
        body = np.clip(1.0 - t, 0.0, 1.0) ** BODY_GAMMA
        core = np.exp(-t * CORE_FALLOFF)
        alpha = np.clip(body * BODY_WEIGHT + core * CORE_WEIGHT, 0.0, 1.0)
        alpha[t >= 1.0] = 0.0
        return alpha * self._alpha * self.opacity

    def _colour_table(self, alpha: np.ndarray) -> np.ndarray:
        """Premultiplied BGRA, which is what UpdateLayeredWindow expects."""
        r, g, b = colorsys.hsv_to_rgb(*self._colour)
        bgra = np.array([b, g, r, 1.0], dtype=np.float32) * 255.0
        return (alpha.reshape(-1, 1) * bgra).astype(np.uint8)

    def _rim_colours(self, thickness: int) -> np.ndarray:
        return self._colour_table(self._rim_alpha(thickness))

    def _wash_colours(self, thickness: int) -> np.ndarray:
        """The rim plus light over the whole screen, at every step of gain.

        That light is back to zero when the wash ends, so the bands take over
        without a jump.
        """
        flood = WASH_PEAK * max(0.0, math.sin(math.pi * self._sweep)) ** WASH_SHAPE
        flood *= self._alpha * self.opacity
        gains = np.linspace(0.0, 1.0, WASH_STEPS, dtype=np.float32)[:, None]
        return self._colour_table(np.clip((self._rim_alpha(thickness) + flood) * gains, 0.0, 1.0))

    def _wash_front(self) -> float:
        """The leading edge, from just before the near side to just past the far one."""
        eased = 1.0 - (1.0 - self._sweep) ** 2.2
        return eased * (1.0 + 2.0 * WASH_EDGE) - WASH_EDGE

    def _ripple_wave(self, length: int) -> np.ndarray | None:
        """How much to scale the thickness at each point along a band."""
        size = RIPPLE_SIZE * self._ripple * response(self._level)
        if size < 0.002:
            return None
        along = np.linspace(0.0, 1.0, length, dtype=np.float32)
        wave = sum(
            weight * np.sin(2 * math.pi * (along * cycles + self._phase * speed))
            for weight, cycles, speed in RIPPLE_WAVES
        )
        return (1.0 + size * wave).astype(np.float32)
