import difflib
import random
import re
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import speak

from localflow import asr
from localflow.asr import STYLE_PROMPT, Transcriber
from localflow.models import SAMPLE_RATE

SECOND = np.zeros(SAMPLE_RATE, dtype=np.float32)


# --- without the model ----------------------------------------------------


@pytest.fixture
def scripted(monkeypatch):
    """A transcriber whose model returns these texts in order, and its prompts."""

    def make(*texts):
        replies = iter(texts)
        prompts = []

        def transcribe(_audio, *, initial_prompt, **_options):
            prompts.append(initial_prompt)
            return [SimpleNamespace(text=next(replies), words=None)], None

        transcriber = Transcriber(device="cpu")
        transcriber._model = SimpleNamespace(transcribe=transcribe)
        return transcriber, prompts

    return make


def test_a_short_thank_you_is_what_silence_sounds_like(scripted):
    transcriber, _ = scripted(" Thank you.", " Thank you.")
    assert transcriber.transcribe(np.tile(SECOND, 2)).text == ""
    assert transcriber.transcribe(np.tile(SECOND, 5)).text == "Thank you."


def test_an_echo_of_the_prompt_is_decoded_again_without_one(scripted):
    transcriber, prompts = scripted(" Here is why, in short.", " Send the links.")
    assert transcriber.transcribe(SECOND).text == "Send the links."
    assert prompts == [STYLE_PROMPT, None]


def test_what_counts_as_an_echo():
    assert asr._echoes("The plan is simple.", STYLE_PROMPT)
    assert asr._echoes("here is why", STYLE_PROMPT)
    assert not asr._echoes("Send me the links tonight.", STYLE_PROMPT)
    assert not asr._echoes("The plan is simple " + "and we order the kitchen " * 3, STYLE_PROMPT)


def words(*timed):
    return [SimpleNamespace(word=w, start=start, end=end) for w, start, end in timed]


def test_a_window_is_cut_at_the_last_sentence_that_ends_at_a_pause():
    spoken = words((" One.", 0, 1), (" Two.", 2, 3), (" Three", 4, 5), (" four.", 5, 6))
    pauses = [int(1.5 * SAMPLE_RATE), int(3.5 * SAMPLE_RATE)]
    assert asr._last_sentence_end(spoken, pauses, 0) == (2, pauses[1])
    assert asr._last_sentence_end(spoken, pauses[:1], 0) == (1, pauses[0])


def test_a_window_is_not_cut_at_a_pause_further_away():
    # "Is it dry? No, it needs a day" with the only pause after the "No".
    spoken = words((" Dry?", 0, 1), (" No,", 1.1, 1.4), (" it", 1.9, 2.0))
    assert asr._last_sentence_end(spoken, [int(1.65 * SAMPLE_RATE)], 0) is None


def test_a_window_with_no_finished_sentence_has_no_cut():
    pauses = [int(1.5 * SAMPLE_RATE)]
    assert asr._last_sentence_end(words((" One", 0, 1), (" two", 2, 3)), pauses, 0) is None
    assert asr._last_sentence_end(words((" One...", 0, 1), (" two", 2, 3)), pauses, 0) is None
    assert asr._last_sentence_end(words((" One.", 0, 1), (" two", 2, 3)), [], 0) is None


# --- with the model -------------------------------------------------------

SCRIPT = """
I want to go over the plan for the new kitchen before we order anything, because the last time
we did this we ended up with cabinets that did not fit. The first thing is the sink, which has to
stay under the window unless we are willing to move the plumbing, and I really do not want to pay
for that. The second thing is the counter on the left side, where the outlet is currently hidden
behind the toaster and nobody can reach it. If the electrician comes on Monday then the tiles can
go up by the end of the week, but only if the paint is dry and the shelves are out of the way. I
asked my brother about the floor and he said the boards underneath are fine, so we can put the new
ones straight on top without pulling anything up. That saves us about two days and a lot of dust.
The part I am still not sure about is the lighting, since the lamp we liked is out of stock and
the replacement looks a little too large for the room. Could you find three other options that are
about the same size and send me the links tonight? The last thing is the budget, which is already
higher than we said it would be, so please do not add anything else until we have seen the final
number from the electrician.
"""


def tokens(text):
    """Each word, and whether a sentence ends on it."""
    split = [(re.sub(r"[^a-z0-9]", "", w.lower()), w[-1] in ".?!") for w in text.split()]
    return [token for token in split if token[0]]


@pytest.fixture(scope="module")
def read_script(tmp_path_factory):
    """SCRIPT read by a Windows voice that hesitates in the middle of sentences."""

    def read(rate, seed):
        rng = random.Random(seed)
        marked = []
        for word in SCRIPT.split():
            marked.append(word)
            if word[-1] in ".?!" or rng.random() < 0.07:
                marked.append(f'<silence msec="{rng.randint(350, 850)}"/>')
        return speak(" ".join(marked), tmp_path_factory.mktemp("speech") / "speech.wav", rate)

    return read


@pytest.mark.model
@pytest.mark.parametrize(("name", "expected"), [
    ("s1", "the quick brown fox jumps over the lazy dog while the team reviews the quarterly "
           "analytics dashboard"),
    ("s2", "please schedule a follow up with the hiring manager on thursday and send the revised "
           "resume"),
    ("s3", "we deployed the cuda build to production and latency dropped from 400 milliseconds "
           "to 90"),
])
def test_samples_are_transcribed(transcriber, sample, name, expected):
    heard = transcriber.transcribe(sample(name)).text.lower().replace("-", " ")
    heard = re.sub(r"[^a-z0-9 ]", "", heard).split()
    match = difflib.SequenceMatcher(None, expected.split(), heard, autojunk=False)
    assert match.ratio() > 0.9, " ".join(heard)


@pytest.mark.model
@pytest.mark.parametrize(("rate", "seed"), [(1, 1), (1, 2), (4, 3), (4, 4)])
def test_long_dictation_is_complete_and_punctuated(transcriber, read_script, rate, seed):
    clip = read_script(rate, seed)
    assert len(clip) > 1.5 * asr.CHUNK_SAMPLES  # it has to take more than one window
    said, heard = tokens(SCRIPT), tokens(transcriber.transcribe(clip).text)
    match = difflib.SequenceMatcher(None, [w for w, _ in said], [w for w, _ in heard], False)
    pairs = [
        (said[block.a + i][1], heard[block.b + i][1])
        for block in match.get_matching_blocks() for i in range(block.size)
    ]
    assert len(pairs) >= 0.95 * len(said)  # words
    assert heard[-1] == ("electrician", True)  # nothing is lost from the end
    sentences = sum(end for _, end in said)
    assert pairs.count((True, True)) >= sentences - 1
    assert pairs.count((False, True)) <= 6  # sentences broken at a hesitation


@pytest.mark.model
def test_silence_is_empty(transcriber):
    assert transcriber.transcribe(np.tile(SECOND, 3)).text == ""


@pytest.mark.model
def test_the_prompt_never_reaches_the_text(transcriber, read_script):
    # Quiet speech played backwards sounds like talking and says nothing, which
    # is what makes the model repeat its prompt.
    source = read_script(1, 1)
    rng = np.random.default_rng(1)
    length = int(2.35 * SAMPLE_RATE)
    provoked = 0
    for _ in range(20):
        at = rng.integers(0, len(source) - length)
        noise = source[at : at + length][::-1] * rng.choice([0.01, 0.03, 0.1])
        noise = (noise + rng.normal(0, 0.002, length)).astype(np.float32)
        raw = asr._join(transcriber._run_model(noise, 5, STYLE_PROMPT, False))
        provoked += asr._echoes(raw, STYLE_PROMPT)
        assert not asr._echoes(transcriber.transcribe(noise).text, STYLE_PROMPT)
    assert provoked, "no clip made the model echo, so this run proved nothing"
