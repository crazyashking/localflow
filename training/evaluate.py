"""Measure a trained wake model with the detection rule the app uses.

    .venv\\Scripts\\python.exe training\\evaluate.py hey_flow

Reads the held-out clips and validation features that setup.ps1 and train.py
leave behind, so it only works on the machine that did the training. The clips
are synthetic voices from the generator used in training. Real people score
lower: use tools/wake_meter.py for those.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from localflow.config import Settings  # noqa: E402
from localflow.wake import FRAME_SAMPLES, Trigger, find_model, load_model  # noqa: E402

CLIPS = ROOT / "training" / "output"
VALIDATION = ROOT / "training" / "data" / "validation_set_features.npy"

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FRAME_SECONDS = 0.08
WINDOW_FRAMES = 16  # how many feature frames the model sees at once


def clip_scores(model, directory: Path, limit: int) -> list[np.ndarray]:
    """The score of every frame of every clip."""
    rng = np.random.default_rng(0)
    scores = []
    for path in sorted(directory.glob("*.wav"))[:limit]:
        with wave.open(str(path)) as file:
            speech = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
        # The microphone keeps going after the phrase, and the score peaks a few
        # frames later, so a clip that stops with the voice is not a fair test.
        before, after = rng.normal(0, 20, (2, 12 * FRAME_SAMPLES)).astype(np.int16)
        audio = np.concatenate((before, speech, after))
        audio = audio[: len(audio) - len(audio) % FRAME_SAMPLES]
        model.reset()
        frames = audio.reshape(-1, FRAME_SAMPLES)
        scores.append(np.array([next(iter(model.predict(f).values())) for f in frames]))
    return scores


def validation_scores(phrase: str) -> np.ndarray:
    """The score of every frame of hours of audio that never contains the phrase."""
    features = np.load(VALIDATION).astype(np.float32)
    session = ort.InferenceSession(str(find_model(phrase)), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    windows = np.lib.stride_tricks.sliding_window_view(features, WINDOW_FRAMES, axis=0)
    windows = windows.transpose(0, 2, 1)
    return np.array([session.run(None, {name: window[None]})[0][0, 0] for window in windows])


def detections(scores: np.ndarray, threshold: float, settings: Settings) -> int:
    trigger = Trigger(threshold, settings.wake_patience, settings.wake_debounce_seconds)
    return sum(trigger.update(score, i * FRAME_SECONDS) for i, score in enumerate(scores))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phrase")
    parser.add_argument("--clips", type=int, default=500, help="how many of each kind to score")
    args = parser.parse_args()

    settings = Settings()
    model = load_model(args.phrase)
    said = clip_scores(model, CLIPS / args.phrase / "positive_test", args.clips)
    similar = clip_scores(model, CLIPS / args.phrase / "negative_test", args.clips)
    other = validation_scores(args.phrase)
    hours = len(other) * FRAME_SECONDS / 3600

    print(f"{len(said)} clips of the phrase, {len(similar)} of similar phrases, "
          f"{hours:.1f} hours of other audio")
    print("threshold   detected   similar accepted   false starts")
    for threshold in THRESHOLDS:
        hit, wrong = (
            np.mean([detections(scores, threshold, settings) > 0 for scores in clips])
            for clips in (said, similar)
        )
        false_starts = detections(other, threshold, settings)
        print(f"{threshold:9.1f} {hit:10.1%} {wrong:18.1%} "
              f"{false_starts:8d} ({false_starts / hours:.2f}/hour)")


if __name__ == "__main__":
    main()
