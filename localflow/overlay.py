"""The floating capsule: a flat line at rest, a level meter while you speak, and a
travelling pulse while the model decodes.

It is a Tk window that can be dragged and can never take focus. Text goes to the
window in the foreground, so a capsule that took it would be typed into.
"""

from __future__ import annotations

import colorsys
import ctypes
import math
import time
import tkinter as tk
from collections import deque
from collections.abc import Callable

import win32api
import win32con
import win32gui

from .indicator import BUSY, HSV, IDLE, TOPMOST_INTERVAL_S, SpeechGate, blend, from_hex

WIDTH = 260
HEIGHT = 44
PAD = 20  # keeps the bars clear of the rounded ends
RIM = 2

BARS = 24
BAR_WIDTH = 3
BAR_STEP = (WIDTH - PAD * 2) / (BARS - 1)
BAR_MIN = 1.5  # half height at rest, so a silent bar is a dot
BAR_MAX = HEIGHT / 2 - 8
BAR_HUE_SPREAD = 0.09  # from the first bar to the last
BAR_SATURATION = 1.15

FRAME_MS = 25
LEVEL_EASE = 0.35
BAR_EASE = 0.40
COLOUR_EASE = 0.10
MAX_COLOUR_STEP = 0.045  # largest RGB change in one frame

BG_TOP = from_hex("#232735")
BG_BOTTOM = from_hex("#12141c")
BG_TINT_TOP = 0.12  # how far each end of the background leans to the state colour
BG_TINT_BOTTOM = 0.06

# Windows cuts this colour out, which is what makes the corners round.
TRANSPARENT_KEY = "#010203"

MIN_OPACITY = 0.35  # any lower and it is too hard to find and drag

LSFW_LOCK = 1
LSFW_UNLOCK = 2


def to_hex(hsv: HSV) -> str:
    return "#" + bytes(int(channel * 255) for channel in colorsys.hsv_to_rgb(*hsv)).hex()


def ease_colour(current: HSV, target: HSV) -> HSV:
    """Move one frame toward target, by no more than the eye reads as smooth."""
    t = COLOUR_EASE
    proposed = blend(current, target, t)
    distance = _rgb_distance(current, proposed)
    if distance > MAX_COLOUR_STEP:
        t *= MAX_COLOUR_STEP / distance
        proposed = blend(current, target, t)
        # RGB distance is not linear in t, so the estimate can still overshoot.
        while _rgb_distance(current, proposed) > MAX_COLOUR_STEP:
            t /= 2
            proposed = blend(current, target, t)
    return proposed


def _rgb_distance(a: HSV, b: HSV) -> float:
    return math.dist(colorsys.hsv_to_rgb(*a), colorsys.hsv_to_rgb(*b))


def bar_colour(state: HSV, index: int) -> str:
    """The state colour with its hue fanned out across the row of bars."""
    hue, saturation, value = state
    offset = BAR_HUE_SPREAD * (index / (BARS - 1) - 0.5)
    return to_hex(((hue + offset) % 1.0, min(saturation * BAR_SATURATION, 1.0), value))


def _capsule_rows(inset: int) -> list[tuple[int, float, float]]:
    """(y, left, right) for each scanline of a rectangle with half-circle ends."""
    rows = []
    radius = HEIGHT / 2 - inset
    for y in range(inset, HEIGHT - inset):
        dy = y + 0.5 - HEIGHT / 2
        dx = inset + radius - math.sqrt(radius * radius - dy * dy)
        rows.append((y, dx, WIDTH - dx))
    return rows


class WaveOverlay:
    """Owns the Tk window. run() has to be called on the main thread."""

    def __init__(
        self,
        get_level: Callable[[], float],
        position: tuple[int, int] | None = None,
        bottom_margin: int = 130,
        opacity: float = 0.78,
        on_move: Callable[[int, int], None] | None = None,
    ):
        self.get_level = get_level
        self.position = position
        self.bottom_margin = bottom_margin
        self.opacity = max(MIN_OPACITY, min(opacity, 1.0))
        self.on_move = on_move
        self.state = "idle"

        self._closing = False
        self._gate = SpeechGate()
        self._level = 0.0
        self._levels = deque([0.0] * BARS, maxlen=BARS)
        self._bar_heights = [0.0] * BARS
        self._colour = IDLE
        self._painted: tuple[str, str] | None = None
        self._phase = 0.0
        self._alpha = 0.0
        self._next_topmost = 0.0
        self._fault_reported = False

    # Both of these are safe to call from any thread.

    def set_state(self, state: str) -> None:
        self.state = state

    def stop(self) -> None:
        self._closing = True

    def run(self) -> None:
        """Show the capsule and run the Tk loop until stop()."""
        self._build()
        self._tick()
        self._root.mainloop()

    # --- window -----------------------------------------------------------

    def _build(self) -> None:
        self._root = root = tk.Tk()
        root.withdraw()
        root.overrideredirect(True)
        root.attributes("-alpha", 0.0)
        root.attributes("-transparentcolor", TRANSPARENT_KEY)
        x, y = self._start_position()
        root.geometry(f"{WIDTH}x{HEIGHT}+{x}+{y}")

        self._canvas = canvas = tk.Canvas(
            root, width=WIDTH, height=HEIGHT, bg=TRANSPARENT_KEY,
            highlightthickness=0, cursor="fleur",
        )
        canvas.pack()
        canvas.bind("<ButtonPress-1>", self._on_drag_start)
        canvas.bind("<B1-Motion>", self._on_drag_move)
        canvas.bind("<ButtonRelease-1>", self._on_drag_end)
        self._create_items()

        # Tk gives focus to the first window it creates and to any window it
        # shows, before the styles below can prevent it.
        user32 = ctypes.windll.user32
        user32.LockSetForegroundWindow(LSFW_LOCK)
        try:
            root.update_idletasks()
            self._set_styles()
            root.deiconify()
            root.update_idletasks()
        finally:
            user32.LockSetForegroundWindow(LSFW_UNLOCK)
        self._raise_to_top()

    def _start_position(self) -> tuple[int, int]:
        if self.position is not None:
            return self._on_screen(*self.position)
        x = (self._root.winfo_screenwidth() - WIDTH) // 2
        y = self._root.winfo_screenheight() - HEIGHT - self.bottom_margin
        return x, y

    @staticmethod
    def _on_screen(x: int, y: int) -> tuple[int, int]:
        """The closest position that is entirely on one monitor."""
        monitor = win32api.MonitorFromRect(
            (x, y, x + WIDTH, y + HEIGHT), win32con.MONITOR_DEFAULTTONEAREST
        )
        left, top, right, bottom = win32api.GetMonitorInfo(monitor)["Monitor"]
        return max(left, min(x, right - WIDTH)), max(top, min(y, bottom - HEIGHT))

    def _hwnd(self) -> int:
        # Tk's own id is the inner window. The one on the desktop is its parent.
        return win32gui.GetParent(self._root.winfo_id())

    def _set_styles(self) -> None:
        """Never take focus, and stay out of Alt+Tab.

        WS_EX_TRANSPARENT would also keep focus away, but it passes clicks
        through, and the capsule has to be draggable.
        """
        hwnd = self._hwnd()
        style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        style |= win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW
        win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, style)

    def _raise_to_top(self) -> None:
        # Tk's own -topmost can activate the window.
        win32gui.SetWindowPos(
            self._hwnd(), win32con.HWND_TOPMOST, 0, 0, 0, 0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE
            | win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW,
        )

    def _hold_position(self) -> None:
        """Stay on top, and come back if the monitor it was on is unplugged."""
        now = time.monotonic()
        if now < self._next_topmost:
            return
        self._next_topmost = now + TOPMOST_INTERVAL_S
        self._raise_to_top()
        here = (self._root.winfo_x(), self._root.winfo_y())
        if (there := self._on_screen(*here)) != here:
            self._root.geometry("+{}+{}".format(*there))

    # --- dragging ---------------------------------------------------------

    def _on_drag_start(self, event: tk.Event) -> None:
        self._grab = (event.x_root - self._root.winfo_x(), event.y_root - self._root.winfo_y())
        self._dragged = False

    def _on_drag_move(self, event: tk.Event) -> None:
        x, y = self._on_screen(event.x_root - self._grab[0], event.y_root - self._grab[1])
        self._root.geometry(f"+{x}+{y}")
        self._dragged = True

    def _on_drag_end(self, _event: tk.Event) -> None:
        if self._dragged and self.on_move is not None:
            self.on_move(self._root.winfo_x(), self._root.winfo_y())

    # --- drawing ----------------------------------------------------------
    #
    # Items are created once and only recoloured or moved. Rebuilding them every
    # frame holds the GIL long enough to starve the audio callback.

    def _create_items(self) -> None:
        canvas = self._canvas
        middle = HEIGHT / 2
        self._rim_rows = [
            canvas.create_line(x0, y, x1, y) for y, x0, x1 in _capsule_rows(inset=0)
        ]
        self._fill_rows = [
            canvas.create_line(x0, y, x1, y) for y, x0, x1 in _capsule_rows(inset=RIM)
        ]
        self._bars = [
            canvas.create_line(
                PAD + i * BAR_STEP, middle, PAD + i * BAR_STEP, middle,
                width=BAR_WIDTH, capstyle=tk.ROUND,
            )
            for i in range(BARS)
        ]
        self._line = canvas.create_line(PAD, middle, WIDTH - PAD, middle, width=2)
        self._pulse = canvas.create_line(
            PAD, middle, PAD, middle, width=4, capstyle=tk.ROUND
        )

    def _draw(self, state: str) -> None:
        look = (state, to_hex(self._colour))
        if look != self._painted:
            self._painted = look
            self._paint(*look)
        if state == "recording":
            self._draw_bars()
        else:
            self._bar_heights = [0.0] * BARS  # the next recording grows from flat
        if state == "transcribing":
            self._draw_pulse()

    def _paint(self, state: str, colour: str) -> None:
        """Show the shape for this state, in this colour."""
        canvas = self._canvas
        hue, saturation, value = self._colour
        recording, decoding = state == "recording", state == "transcribing"

        # Brighter than the fill, so the outline holds up at low opacity.
        rim = to_hex((hue, saturation * 0.75, min(value * 0.85 + 0.15, 1.0)))
        for item in self._rim_rows:
            canvas.itemconfigure(item, fill=rim)
        top = blend(BG_TOP, self._colour, BG_TINT_TOP)
        bottom = blend(BG_BOTTOM, self._colour, BG_TINT_BOTTOM)
        for i, item in enumerate(self._fill_rows):
            shade = blend(top, bottom, i / (len(self._fill_rows) - 1))
            canvas.itemconfigure(item, fill=to_hex(shade))

        for i, item in enumerate(self._bars):
            canvas.itemconfigure(
                item, fill=bar_colour(self._colour, i), state="normal" if recording else "hidden"
            )
        canvas.itemconfigure(
            self._line,
            fill=to_hex((hue, saturation * 0.45, value * 0.5)) if decoding else colour,
            state="hidden" if recording else "normal",
        )
        canvas.itemconfigure(self._pulse, fill=colour, state="normal" if decoding else "hidden")

    def _draw_bars(self) -> None:
        for i, level in enumerate(self._levels):
            # Shorter toward the ends, to follow the capsule's shape.
            taper = math.sin(math.pi * i / (BARS - 1)) ** 0.7
            self._bar_heights[i] += (level * BAR_MAX * taper - self._bar_heights[i]) * BAR_EASE
            half = max(self._bar_heights[i], BAR_MIN)
            x = PAD + i * BAR_STEP
            self._canvas.coords(self._bars[i], x, HEIGHT / 2 - half, x, HEIGHT / 2 + half)

    def _draw_pulse(self) -> None:
        track = WIDTH - PAD * 2
        length = track * 0.28
        x = PAD + (self._phase * 0.09) % 1.0 * (track + length) - length
        self._canvas.coords(
            self._pulse,
            max(x, PAD), HEIGHT / 2, min(x + length, PAD + track), HEIGHT / 2,
        )

    # --- animation --------------------------------------------------------

    def _tick(self) -> None:
        if self._closing:
            self._root.destroy()
            return
        try:
            self._frame()
        except Exception as exc:
            # One bad frame must not stop the next from being scheduled, or the
            # capsule freezes on screen and stop() has no effect.
            if not self._fault_reported:
                self._fault_reported = True
                print(f"\n[overlay] frame error, still running: {exc!r}")
        self._root.after(FRAME_MS, self._tick)

    def _frame(self) -> None:
        self._hold_position()
        state = self.state  # other threads write it
        self._phase += 0.30

        level = self.get_level() if state == "recording" else 0.0
        self._level += (level - self._level) * LEVEL_EASE
        self._levels.append(self._level)

        if state == "recording":
            target = self._gate.update(self._level)
        else:
            target = BUSY if state == "transcribing" else IDLE
        self._colour = ease_colour(self._colour, target)

        if self._alpha < self.opacity:
            self._alpha = min(self.opacity, self._alpha + 0.06)
            self._root.attributes("-alpha", self._alpha)
        self._draw(state)
