"""Check that long dictation keeps its punctuation, and invents none of its own.

Two bugs live here, pulling in opposite directions. Decoded without a prompt,
Whisper returns long speech nearly unpunctuated. Decoded in windows with one,
it ends every window with a full stop, which lands mid-sentence unless the
window was cut where a sentence really ended.

The speech is synthesised by Windows SAPI with hesitations inside sentences, so
the right answer for every word boundary is known. Nothing is recorded and no
audio is kept.

Run:  .venv\\Scripts\\python.exe bench\\test_punctuation.py
"""

from __future__ import annotations

import difflib
import random
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faster_whisper.audio import decode_audio  # noqa: E402
from win32com.client import Dispatch  # noqa: E402

from localflow import asr  # noqa: E402
from localflow.models import SAMPLE_RATE  # noqa: E402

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

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        failures += 1


def speak(path: Path, rate: int, seed: int) -> np.ndarray:
    """Read SCRIPT aloud into a file, hesitating mid-sentence now and then."""
    rng = random.Random(seed)
    marked = []
    for word in SCRIPT.split():
        marked.append(word)
        if word[-1] in ".?!":
            marked.append(f'<silence msec="{rng.randint(350, 900)}"/>')
        elif rng.random() < 0.07:
            marked.append(f'<silence msec="{rng.randint(350, 800)}"/>')

    stream = Dispatch("SAPI.SpFileStream")
    stream.Format.Type = 18  # SAFT16kHz16BitMono
    stream.Open(str(path), 3)  # SSFMCreateForWrite
    voice = Dispatch("SAPI.SpVoice")
    voice.AudioOutputStream = stream
    voice.Rate = rate
    voice.Speak(" ".join(marked), 8)  # SVSFIsXML
    stream.Close()
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


def tokens(text: str) -> list[tuple[str, bool]]:
    """Each word, and whether a sentence ends on it."""
    found = [(re.sub(r"[^a-z0-9]", "", w.lower()), w[-1] in ".?!") for w in text.split()]
    return [t for t in found if t[0]]


def score(text: str) -> tuple[int, int]:
    """(sentence ends found, sentence ends invented)"""
    want, got = tokens(SCRIPT), tokens(text)
    matcher = difflib.SequenceMatcher(None, [w for w, _ in want], [w for w, _ in got], False)
    found = invented = 0
    for block in matcher.get_matching_blocks():
        for i in range(block.size):
            if got[block.b + i][1]:
                if want[block.a + i][1]:
                    found += 1
                else:
                    invented += 1
    return found, invented


transcriber = asr.Transcriber()
transcriber.load()
sentences = sum(end for _, end in tokens(SCRIPT))

print("long dictation with hesitations")
total_found = total_invented = 0
with tempfile.TemporaryDirectory() as tmp:
    for rate, seed in ((1, 1), (1, 2), (4, 3), (4, 4)):
        clip = speak(Path(tmp) / f"{rate}-{seed}.wav", rate, seed)
        found, invented = score(transcriber.transcribe(clip).text)
        print(f"  {len(clip) / SAMPLE_RATE:5.1f}s at rate {rate}: "
              f"{found}/{sentences} sentence ends found, {invented} invented")
        total_found += found
        total_invented += invented
check("nearly every sentence is ended", total_found >= 0.85 * 4 * sentences,
      f"({total_found} of {4 * sentences})")
check("few sentences are broken in the middle", total_invented <= 12, f"({total_invented})")

print("\nprompt echo")
P = asr.STYLE_PROMPT
check("the prompt minus its first word counts as an echo",
      asr._echoes(P.split(" ", 1)[1], P))
check("so does part of it", asr._echoes("Here is why.", P))
check("ordinary speech does not", not asr._echoes("Send me the links tonight.", P))
check("nor does a long passage that happens to share a phrase",
      not asr._echoes("The plan is simple " + "and we need to order the kitchen " * 3, P))

# Quiet reversed speech is speech-like noise with nothing in it, which is what
# makes the model fall back on its prompt.
rng = np.random.default_rng(1)
source = decode_audio(
    str(Path(__file__).parent / "samples" / "longform.wav"), sampling_rate=SAMPLE_RATE
)
length = int(2.35 * SAMPLE_RATE)
provoked = escaped = 0
for _ in range(40):
    at = int(rng.integers(0, len(source) - length))
    noise = source[at:at + length][::-1] * float(rng.choice([0.01, 0.03, 0.1]))
    noise = (noise + rng.normal(0, 0.002, length)).astype(np.float32)
    provoked += asr._echoes(asr._join(transcriber._run_model(noise, 5, P, False)), P)
    escaped += asr._echoes(transcriber.transcribe(noise).text, P)
print(f"  the model echoed its prompt on {provoked} of 40 noise clips")
check("none of them reach the transcript", escaped == 0, f"({escaped})")

print(f"\n{'punctuation is sound' if not failures else f'{failures} check(s) failed'}")
raise SystemExit(1 if failures else 0)
