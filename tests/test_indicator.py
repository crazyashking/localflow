"""The colours both displays use, and when they change."""

import colorsys
from itertools import combinations, permutations

import pytest

from localflow import overlay
from localflow.endpoint import SPEECH_OFF, SPEECH_ON
from localflow.indicator import (
    BUSY,
    IDLE,
    QUIET,
    SPEAKING,
    SPEECH_HANG_FRAMES,
    SpeechGate,
    blend,
)

STATES = {"idle": IDLE, "quiet": QUIET, "speaking": SPEAKING, "busy": BUSY}
CHANGES = [pytest.param(STATES[a], STATES[b], id=f"{a}-{b}") for a, b in permutations(STATES, 2)]


def green_excess(hsv):
    r, g, b = colorsys.hsv_to_rgb(*hsv)
    return g - max(r, b)


def test_states_are_easy_to_tell_apart():
    assert min(overlay._rgb_distance(a, b) for a, b in combinations(STATES.values(), 2)) > 0.25


@pytest.mark.parametrize(("start", "end"), CHANGES)
def test_the_capsule_eases_between_states(start, end):
    colour, largest_step = start, 0.0
    for _ in range(900):
        following = overlay.ease_colour(colour, end)
        largest_step = max(largest_step, overlay._rgb_distance(colour, following))
        colour = following
        # Green belongs to no state. The bars fan the hue out to either side, so
        # the two ends of the row are the ones to watch.
        for spread in (-0.5, 0.0, 0.5):
            hue = (colour[0] + overlay.BAR_HUE_SPREAD * spread) % 1.0
            assert green_excess((hue, *colour[1:])) < 0.15
    assert largest_step <= overlay.MAX_COLOUR_STEP
    assert overlay._rgb_distance(colour, end) < 0.02


@pytest.mark.parametrize(("start", "end"), CHANGES)
def test_the_glow_does_not_pass_through_green(start, end):
    assert max(green_excess(blend(start, end, i / 100)) for i in range(101)) < 0.15


def test_blend_takes_the_short_way_round():
    hue, _, _ = blend((0.95, 1.0, 1.0), (0.05, 1.0, 1.0), 0.75)
    assert hue == pytest.approx(0.025)


def test_no_drawn_colour_is_close_to_the_transparent_one():
    key = overlay.from_hex(overlay.TRANSPARENT_KEY)
    drawn = list(STATES.values())
    for state in STATES.values():
        drawn.append(blend(overlay.BG_TOP, state, overlay.BG_TINT_TOP))
        drawn.append(blend(overlay.BG_BOTTOM, state, overlay.BG_TINT_BOTTOM))
    assert min(overlay._rgb_distance(key, colour) for colour in drawn) > 0.06


def test_loudness_does_not_change_the_colour():
    gate = SpeechGate()
    assert {gate.update(level) for level in (0.25, 0.5, 0.75, 1.0)} == {SPEAKING}


def test_speaking_holds_between_words_and_ends_after_them():
    gate = SpeechGate()
    assert gate.update((SPEECH_ON + SPEECH_OFF) / 2) == QUIET
    gate.update(SPEECH_ON)
    for _ in range(100):
        assert gate.update((SPEECH_ON + SPEECH_OFF) / 2) == SPEAKING
    for _ in range(SPEECH_HANG_FRAMES):
        assert gate.update(SPEECH_OFF) == SPEAKING
    assert gate.update(SPEECH_OFF) == QUIET
