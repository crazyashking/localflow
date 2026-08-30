"""Floating waveform overlay.

A draggable capsule that stays on screen for the life of the process. It shows
a flat line at rest, a live bar meter while you speak, and a travelling pulse
while the model decodes.

The capsule itself takes the state colour, not just the bars, so the whole thing
shifts hue as you talk. That is a deliberate choice rather than an oversight.

Three decisions here are load-bearing rather than cosmetic. Each is explained
where it is enforced: window focus in _apply_window_styles, the choice of
state colours above STATE_COLOURS, and per-frame cost in _paint_background.
"""

from __future__ import annotations

import colorsys
import ctypes
import math
import time
import tkinter as tk
from collections import deque
from collections.abc import Callable
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetParent.argtypes = (wintypes.HWND,)
user32.GetParent.restype = wintypes.HWND
user32.GetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int)
user32.GetWindowLongW.restype = ctypes.c_long
user32.SetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_long)
user32.SetWindowLongW.restype = ctypes.c_long
user32.SetWindowPos.argtypes = (
    wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, wintypes.UINT,
)
user32.SetWindowPos.restype = wintypes.BOOL

GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008

HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

# Rendered as a hole by Windows, giving the capsule its rounded silhouette.
# Never used by anything we draw.
TRANSPARENT_KEY = "#010203"

# Discrete bars rather than a filled mirrored polygon. A solid blob is the
# default shape for every voice UI and at 72 samples it carried more detail than
# the eye can use, so it read as mush. Two dozen bars is legible at a glance and
# reads as a meter rather than a decoration.
BARS = 24
BAR_WIDTH = 3
BAR_MIN = 1.5          # half-height floor, so a silent bar is still a dot
PAD = 20               # horizontal inset, kept clear of the capsule's end caps

# Each bar eases toward its target height instead of jumping to it. The level
# history scrolls one slot per frame, and without this the bars step in
# discrete jerks. Easing per bar is what makes the motion read as fluid.
BAR_EASE = 0.40

# Hue offset across the row, centred on the state colour: the leftmost bar sits
# half a spread below it and the rightmost half above. The base hue still
# reports the state, this just stops the row being one flat block of colour.
# The value is bounded by the green rule (see STATE_COLOURS below) and
# bench/test_overlay_colour.py checks the spread, not only the base hue.
BAR_HUE_SPREAD = 0.09

# Bars are drawn more saturated than the capsule behind them, so they read as
# the foreground rather than as part of the panel.
BAR_SAT_LIFT = 1.15

FRAME_MS = 25          # 40fps. Measured cost is 0.05ms median, 0.9ms at p95
COLOUR_EASE = 0.10
LEVEL_EASE = 0.35
MAX_RGB_STEP = 0.045

# Hysteresis for "is he actually talking". Rising edge is higher than the
# falling edge, so a voice hovering near the threshold cannot make the colour
# stutter between states.
SPEECH_ON = 0.20
SPEECH_OFF = 0.09
SPEECH_HANG_FRAMES = 12   # keep "speaking" briefly through natural pauses

BORDER_PX = 2

# How often the capsule reasserts that it is topmost and on screen, and the gap
# in the animation loop that counts as the machine having been asleep. See
# _hold_position.
TOPMOST_INTERVAL_S = 2.0
RESUME_GAP_S = 5.0

# Floor on window opacity. Below roughly this, the capsule is hard to see and
# hard to find in order to drag it somewhere better.
MIN_OPACITY = 0.35


def _hex_to_hsv(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return colorsys.rgb_to_hsv(r, g, b)


def _hsv_to_hex(hsv: tuple[float, float, float]) -> str:
    r, g, b = colorsys.hsv_to_rgb(*hsv)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def _lerp_hsv(
    a: tuple[float, float, float], b: tuple[float, float, float], t: float
) -> tuple[float, float, float]:
    """Blend two colours through HSV, taking the shorter way around the wheel.

    Interpolating in RGB instead passes through muddy grey on opposite hues.
    """
    ah, asat, av = a
    bh, bsat, bv = b
    dh = bh - ah
    if dh > 0.5:
        dh -= 1.0
    elif dh < -0.5:
        dh += 1.0
    return ((ah + dh * t) % 1.0, asat + (bsat - asat) * t, av + (bv - av) * t)


def _rgb_distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    ar, ag, ab = colorsys.hsv_to_rgb(*a)
    br, bg, bb = colorsys.hsv_to_rgb(*b)
    return ((ar - br) ** 2 + (ag - bg) ** 2 + (ab - bb) ** 2) ** 0.5


def _ease_colour(
    current: tuple[float, float, float], target: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Move current one frame toward target, bounded by what the eye sees.

    Clamping hue, saturation and value separately only approximates this: a hue
    step costs far more rendered change at high saturation than at low.
    Bounding RGB distance enforces the property that actually matters.
    """
    proposed = _lerp_hsv(current, target, COLOUR_EASE)
    distance = _rgb_distance(current, proposed)
    if distance <= MAX_RGB_STEP:
        return proposed
    t = COLOUR_EASE * (MAX_RGB_STEP / distance)
    for _ in range(6):
        proposed = _lerp_hsv(current, target, t)
        if _rgb_distance(current, proposed) <= MAX_RGB_STEP:
            break
        t *= 0.5
    return proposed


# One colour per state. Colour reports what the app is DOING, while the bars'
# height is what follows your voice. Hue was tied to loudness first and it
# churned through every syllable, which is noisy and says nothing.
#
# Every hue here sits above 0.606, which is a hard constraint rather than a
# preference. Amber (the decoding colour) is at hue 0.106, so the shortest way
# round the wheel from anything BELOW 0.606 runs straight through green, a
# colour that belongs to no state and flashes past as an obvious glitch. Above
# that line, every transition travels the violet, pink and red side instead.
# Cyan and ordinary blue both fail this test, which is why neither is used.
# bench/test_overlay_colour.py asserts it for every pair of states.
STATE_COLOURS: dict[str, tuple[float, float, float]] = {
    "idle": (0.700, 0.30, 0.42),          # dim indigo, waiting for the hotkey
    "quiet": _hex_to_hsv("#8b5cf6"),      # violet, listening but hearing nothing
    "speaking": _hex_to_hsv("#ec4899"),   # pink, picking up your voice
    "busy": _hex_to_hsv("#f59e0b"),       # amber, decoding
}

BG_TOP = _hex_to_hsv("#232735")
BG_BOTTOM = _hex_to_hsv("#12141c")

# How far the background is pulled toward the current state colour. This is what
# makes the whole capsule shift hue as you speak rather than only the bars, and
# it is deliberate: the capsule reporting its own state reads better than a
# neutral container. Named rather than inlined so bench/test_overlay_colour.py
# can check the actual blends against the transparency key instead of copies of
# these numbers that could drift out of step.
BG_TINT_TOP = 0.12
BG_TINT_BOTTOM = 0.06


def _capsule_extents(width: int, height: int, inset: float = 0.0) -> list[tuple[int, float, float]]:
    """Left and right edge of a stadium shape for each scanline.

    A stadium (rectangle with semicircular caps) rather than a rounded
    rectangle: the caps are true half circles, which reads as a deliberate
    shape instead of the default rounded box every overlay uses.
    """
    rows: list[tuple[int, float, float]] = []
    top = inset
    bottom = height - inset
    radius = (bottom - top) / 2
    for y in range(height):
        centre = y + 0.5
        if centre < top or centre > bottom:
            continue
        dy = centre - (top + radius)
        if abs(dy) > radius:
            continue
        dx = radius - math.sqrt(max(radius * radius - dy * dy, 0.0))
        rows.append((y, inset + dx, width - inset - dx))
    return rows


class WaveOverlay:
    """Owns the Tk window. Call run() on the main thread."""

    def __init__(
        self,
        get_level: Callable[[], float],
        width: int = 260,
        height: int = 44,
        position: tuple[int, int] | None = None,
        bottom_margin: int = 130,
        opacity: float = 0.78,
        on_move: Callable[[int, int], None] | None = None,
    ):
        self.get_level = get_level
        self.width = width
        self.height = height
        self.position = position
        self.bottom_margin = bottom_margin
        # Clamped so a bad settings value cannot make the overlay invisible or
        # leave the user unable to find it again.
        self.opacity = max(MIN_OPACITY, min(float(opacity), 1.0))
        self.on_move = on_move

        # Written by other threads, read by the animation loop.
        self.state = "idle"

        self._root: tk.Tk | None = None
        self._canvas: tk.Canvas | None = None
        self._history: deque[float] = deque([0.0] * BARS, maxlen=BARS)
        # Drawn height of each bar, eased toward the history value above.
        self._bar_heights: list[float] = [0.0] * BARS
        self._phase = 0.0
        self._level = 0.0
        self._speaking = False
        self._hang = 0
        self._colour = STATE_COLOURS["idle"]
        self._alpha = 0.0
        self._closing = False
        self._last_tick = time.monotonic()
        self._next_topmost = 0.0
        # So a fault that repeats on every frame is reported once, not at 40fps.
        self._reported_fault = False

        # Canvas item ids, created once and reconfigured per frame.
        self._bg_items: list[int] = []
        self._border_items: list[int] = []
        self._bar_items: list[int] = []
        self._pulse_item: int | None = None
        self._flat_item: int | None = None
        self._last_bg_key: str = ""
        self._last_bar_colour: str = ""
        self._bars_hidden = False

        self._drag_origin: tuple[int, int] | None = None

    # --- public API (thread safe) -----------------------------------------

    def set_state(self, state: str) -> None:
        self.state = state

    def stop(self) -> None:
        self._closing = True

    # --- window construction ----------------------------------------------

    def _build(self) -> None:
        root = tk.Tk()
        self._root = root
        root.overrideredirect(True)
        # Topmost is applied via SetWindowPos with SWP_NOACTIVATE. Tk's own
        # "-topmost" can raise the window through a path that also activates it.
        root.attributes("-alpha", 0.0)
        root.attributes("-transparentcolor", TRANSPARENT_KEY)
        root.configure(bg=TRANSPARENT_KEY)

        x, y = self._initial_position(root)
        root.geometry(f"{self.width}x{self.height}+{x}+{y}")

        self._canvas = tk.Canvas(
            root, width=self.width, height=self.height,
            bg=TRANSPARENT_KEY, highlightthickness=0, bd=0, cursor="fleur",
        )
        self._canvas.pack()
        self._create_items()

        self._canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self._canvas.bind("<B1-Motion>", self._on_drag_move)
        self._canvas.bind("<ButtonRelease-1>", self._on_drag_end)

        # Build hidden, style it, then show. Tk creates a normal, activatable
        # window; applying WS_EX_NOACTIVATE afterwards leaves a gap in which
        # Windows can hand it the foreground.
        root.withdraw()
        root.update_idletasks()
        self._apply_window_styles()
        root.deiconify()
        root.update_idletasks()
        self._apply_window_styles()
        self._place_topmost_without_activating()

    def _initial_position(self, root: tk.Tk) -> tuple[int, int]:
        if self.position is not None:
            return self._clamp_to_desktop(*self.position)
        x = (root.winfo_screenwidth() - self.width) // 2
        y = root.winfo_screenheight() - self.height - self.bottom_margin
        return x, y

    @staticmethod
    def _virtual_desktop() -> tuple[int, int, int, int]:
        """Bounds of all monitors combined, so the overlay can live on any of them."""
        return (
            user32.GetSystemMetrics(SM_XVIRTUALSCREEN),
            user32.GetSystemMetrics(SM_YVIRTUALSCREEN),
            user32.GetSystemMetrics(SM_CXVIRTUALSCREEN),
            user32.GetSystemMetrics(SM_CYVIRTUALSCREEN),
        )

    def _clamp_to_desktop(self, x: int, y: int) -> tuple[int, int]:
        """Keep the capsule reachable.

        Without this a saved position from a monitor that is no longer attached
        would strand the overlay off screen with no way to drag it back.
        """
        vx, vy, vw, vh = self._virtual_desktop()
        x = max(vx, min(x, vx + vw - self.width))
        y = max(vy, min(y, vy + vh - self.height))
        return x, y

    def _hwnd(self) -> int:
        assert self._root is not None
        hwnd = self._root.winfo_id()
        return user32.GetParent(hwnd) or hwnd

    def _place_topmost_without_activating(self) -> None:
        user32.SetWindowPos(
            self._hwnd(), ctypes.c_void_p(HWND_TOPMOST), 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )

    def _apply_window_styles(self) -> None:
        """Make the window non-activating and keep it out of alt-tab.

        This is the correctness requirement the whole overlay hangs on.
        Dictated text goes to whichever window holds the foreground, so an
        overlay that could activate would end up receiving its own
        transcription. Tk gives no guarantee here, hence WS_EX_NOACTIVATE.

        Click-through (WS_EX_TRANSPARENT) would also solve it, and is
        deliberately left off, because the capsule has to receive mouse events
        to be draggable. That makes WS_EX_NOACTIVATE the only thing preventing
        the bug. bench/demo_overlay.py polls the foreground window's process id
        throughout a run to prove it holds.
        """
        target = self._hwnd()
        style = user32.GetWindowLongW(target, GWL_EXSTYLE)
        user32.SetWindowLongW(
            target, GWL_EXSTYLE,
            style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
        )

    # --- dragging -----------------------------------------------------------

    def _on_drag_start(self, event: tk.Event) -> None:
        self._drag_origin = (event.x_root, event.y_root)

    def _on_drag_move(self, event: tk.Event) -> None:
        if self._drag_origin is None or self._root is None:
            return
        dx = event.x_root - self._drag_origin[0]
        dy = event.y_root - self._drag_origin[1]
        if dx == 0 and dy == 0:
            return
        x, y = self._clamp_to_desktop(
            self._root.winfo_x() + dx, self._root.winfo_y() + dy
        )
        # Negative coordinates are legal and needed for monitors left of or
        # above the primary one. Tk parses "+-1920" correctly.
        self._root.geometry(f"+{x}+{y}")
        self._drag_origin = (event.x_root, event.y_root)

    def _on_drag_end(self, event: tk.Event) -> None:
        self._drag_origin = None
        if self._root is not None and self.on_move is not None:
            self.on_move(self._root.winfo_x(), self._root.winfo_y())

    # --- canvas items -------------------------------------------------------

    def _create_items(self) -> None:
        canvas = self._canvas
        assert canvas is not None

        # Border first, then the gradient fill inset on top, leaving a ring.
        for y, x0, x1 in _capsule_extents(self.width, self.height):
            self._border_items.append(canvas.create_line(x0, y, x1, y, fill="#000000"))
        for y, x0, x1 in _capsule_extents(self.width, self.height, inset=BORDER_PX):
            self._bg_items.append(canvas.create_line(x0, y, x1, y, fill="#000000"))

        centre_y = self.height / 2
        step = self._bar_step()

        # Round caps, so a bar at rest is a dot rather than a hard stub and a
        # tall bar reads as a lozenge. It costs nothing and it is most of the
        # difference between "meter" and "bar chart".
        for i in range(BARS):
            x = PAD + i * step
            self._bar_items.append(
                canvas.create_line(
                    x, centre_y - BAR_MIN, x, centre_y + BAR_MIN,
                    fill="#000000", width=BAR_WIDTH, capstyle=tk.ROUND,
                )
            )

        self._flat_item = canvas.create_line(
            PAD, centre_y, self.width - PAD, centre_y, fill="#000000", width=2,
        )
        self._pulse_item = canvas.create_line(
            PAD, centre_y, PAD + 40, centre_y,
            fill="#000000", width=4, capstyle=tk.ROUND,
        )

    def _bar_step(self) -> float:
        return (self.width - PAD * 2) / (BARS - 1)

    def _paint_background(self) -> None:
        """Vertical gradient, tinted slightly toward the current state colour."""
        canvas = self._canvas
        assert canvas is not None

        # Repainting every scanline is the expensive part of a frame, so it is
        # skipped while the colour is not actually moving. The key tracks the
        # tint itself, not the barely-moving blend of it: the rim below uses
        # the tint at full strength, so keying on the blended background would
        # let the rim lag a visible step behind the bars.
        tint = self._colour
        key = f"{tint[0]:.3f}{tint[1]:.3f}{tint[2]:.3f}"
        if key == self._last_bg_key:
            return
        self._last_bg_key = key

        top = _lerp_hsv(BG_TOP, tint, BG_TINT_TOP)
        bottom = _lerp_hsv(BG_BOTTOM, tint, BG_TINT_BOTTOM)

        # A translucent capsule needs a brighter rim than a solid one, or the
        # silhouette dissolves into whatever is behind it.
        border = _hsv_to_hex((tint[0], min(tint[1] * 0.75, 1.0), min(tint[2] * 0.85 + 0.15, 1.0)))
        for item in self._border_items:
            canvas.itemconfigure(item, fill=border)

        rows = len(self._bg_items)
        for i, item in enumerate(self._bg_items):
            shade = _lerp_hsv(top, bottom, i / max(rows - 1, 1))
            canvas.itemconfigure(item, fill=_hsv_to_hex(shade))

    # --- drawing ------------------------------------------------------------

    def _draw(self) -> None:
        canvas = self._canvas
        assert canvas is not None
        self._paint_background()

        colour = _hsv_to_hex(self._colour)
        centre_y = self.height / 2
        span = self.width - PAD * 2

        if self.state == "transcribing":
            self._show_bars(False)
            canvas.itemconfigure(self._flat_item, state="normal", fill=_hsv_to_hex(
                (self._colour[0], self._colour[1] * 0.45, self._colour[2] * 0.5)))
            head = (self._phase * 0.09) % 1.0
            segment = span * 0.28
            x0 = PAD + head * (span + segment) - segment
            canvas.coords(
                self._pulse_item,
                max(x0, PAD), centre_y, min(x0 + segment, PAD + span), centre_y,
            )
            canvas.itemconfigure(self._pulse_item, state="normal", fill=colour)
            return

        if self.state != "recording":
            # A flat line while idle. The bars belong to the act of listening,
            # so showing them when nothing is being captured would imply the
            # app is doing something it is not. The line is also the clearest
            # possible "ready": it changes shape the instant the hotkey goes
            # down, which a row of resting dots does not.
            self._show_bars(False)
            canvas.itemconfigure(self._pulse_item, state="hidden")
            canvas.itemconfigure(self._flat_item, state="normal", fill=colour)
            canvas.coords(self._flat_item, PAD, centre_y, self.width - PAD, centre_y)
            self._bar_heights = [0.0] * BARS  # so the next press grows from flat
            return

        self._show_bars(True)
        canvas.itemconfigure(self._pulse_item, state="hidden")
        canvas.itemconfigure(self._flat_item, state="hidden")

        # Recolouring is 24 itemconfigure calls, so it is skipped while the
        # colour is not moving, exactly as the background repaint is.
        recolour = colour != self._last_bar_colour
        self._last_bar_colour = colour

        step = self._bar_step()
        max_amp = (self.height / 2) - 8
        for i, amp in enumerate(self._history):
            x = PAD + i * step
            # Taper toward the ends so the bars follow the capsule's rounded
            # silhouette instead of stopping against it in a flat wall.
            edge = math.sin(math.pi * (i / (BARS - 1))) ** 0.7
            target = amp * max_amp * edge
            self._bar_heights[i] += (target - self._bar_heights[i]) * BAR_EASE
            a = max(self._bar_heights[i], BAR_MIN)
            canvas.coords(self._bar_items[i], x, centre_y - a, x, centre_y + a)
            if recolour:
                canvas.itemconfigure(self._bar_items[i], fill=self._bar_colour(i))

    def _bar_colour(self, index: int) -> str:
        """Colour for one bar: the state hue, fanned out across the row."""
        hue, sat, val = self._colour
        offset = BAR_HUE_SPREAD * (index / (BARS - 1) - 0.5)
        return _hsv_to_hex(((hue + offset) % 1.0, min(sat * BAR_SAT_LIFT, 1.0), val))

    def _show_bars(self, visible: bool) -> None:
        """Toggle the bar row, only when it actually changes.

        Doing this unconditionally would be 24 canvas calls on every frame of
        every state, for a change that happens a handful of times per utterance.
        """
        if visible == (not self._bars_hidden):
            return
        self._bars_hidden = not visible
        state = "normal" if visible else "hidden"
        for item in self._bar_items:
            self._canvas.itemconfigure(item, state=state)  # type: ignore[union-attr]

    # --- state --------------------------------------------------------------

    def _read_level(self) -> float:
        if self.state != "recording":
            return 0.0
        try:
            return max(0.0, min(1.0, float(self.get_level())))
        except Exception:
            return 0.0

    def _target_colour(self) -> tuple[float, float, float]:
        if self.state == "transcribing":
            return STATE_COLOURS["busy"]
        if self.state != "recording":
            return STATE_COLOURS["idle"]

        # Hysteresis plus a short hang, so ordinary gaps between words do not
        # drop the colour back to quiet on every syllable.
        if self._level >= SPEECH_ON:
            self._speaking = True
            self._hang = SPEECH_HANG_FRAMES
        elif self._level <= SPEECH_OFF:
            if self._hang > 0:
                self._hang -= 1
            else:
                self._speaking = False
        return STATE_COLOURS["speaking" if self._speaking else "quiet"]

    def _hold_position(self) -> None:
        """Keep the capsule on top and on screen for the life of the process.

        Topmost is set once when the window is built, and that is not enough to
        survive a night. Waking from sleep, a full screen app, or the lock
        screen can all leave another window above this one, and the capsule then
        looks like it vanished when it is really just buried. Unplugging a
        monitor is worse: the saved position can land outside every screen, and
        there is no way to drag back something that is not drawn.

        A resume is detected from the clock rather than from a window message.
        The loop ticks every 25ms, so a gap of seconds means the process was
        frozen, which needs no message hook to notice.
        """
        assert self._root is not None
        now = time.monotonic()
        gap = now - self._last_tick
        self._last_tick = now
        if gap < RESUME_GAP_S and now < self._next_topmost:
            return
        self._next_topmost = now + TOPMOST_INTERVAL_S
        try:
            self._place_topmost_without_activating()
            x, y = self._clamp_to_desktop(
                self._root.winfo_x(), self._root.winfo_y())
            if (x, y) != (self._root.winfo_x(), self._root.winfo_y()):
                self._root.geometry(f"+{x}+{y}")
        except (tk.TclError, OSError):
            # Losing a reassertion is not worth killing the animation loop over;
            # the next tick tries again.
            pass

    # --- animation loop -----------------------------------------------------

    def _frame(self) -> None:
        """One frame of state and drawing. Called only by _tick."""
        assert self._root is not None
        self._phase += 0.30
        self._hold_position()

        self._level += (self._read_level() - self._level) * LEVEL_EASE
        self._history.append(self._level)
        self._colour = _ease_colour(self._colour, self._target_colour())

        # Fade in once, then stay visible until the app exits.
        if self._alpha < self.opacity:
            self._alpha = min(self.opacity, self._alpha + 0.06)
            self._root.attributes("-alpha", self._alpha)

        self._draw()

    def _tick(self) -> None:
        """Draw a frame and book the next one.

        The reschedule at the end is the only thing keeping the capsule alive,
        so the frame is contained to make sure it is always reached. When an
        exception could skip it, one bad frame ended the animation for good:
        the window stayed on screen frozen at whatever it last drew, stopped
        reasserting its place on top, and left stop() with nothing to act on,
        so quitting hung with a dead capsule still drawn over everything. Tk
        prints such an exception and carries on, which is why it left no other
        trace.
        """
        if self._closing:
            if self._root is not None:
                self._root.destroy()
                self._root = None
            return

        assert self._root is not None
        try:
            self._frame()
        except Exception as exc:
            # Once per process. A fault that repeats every frame would
            # otherwise print 40 times a second.
            if not self._reported_fault:
                self._reported_fault = True
                print(f"\n[overlay] frame error, the capsule keeps running: {exc!r}\n")
        self._root.after(FRAME_MS, self._tick)

    def run(self) -> None:
        """Build the window and run the Tk loop. Must be the main thread."""
        self._build()
        assert self._root is not None
        self._root.after(FRAME_MS, self._tick)
        self._root.mainloop()
