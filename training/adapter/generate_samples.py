"""Lets openWakeWord's trainer use the current piper-sample-generator.

setup.ps1 copies this into the generator's folder, because the trainer imports
`generate_samples` from there. It supplies the voice, which the trainer does not
pass, and converts the clips to 16 kHz, which the trainer requires and does not
do itself.
"""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from piper_sample_generator.__main__ import generate_samples as _generate_samples
from scipy.signal import resample_poly

VOICE = Path(__file__).parent / "models" / "en_US-libritts_r-medium.pt"

TARGET_SR = 16000


def _resample_file(path: Path) -> None:
    """Rewrite one clip at TARGET_SR."""
    data, sr = sf.read(path, dtype="int16")
    if sr == TARGET_SR:
        return
    g = np.gcd(sr, TARGET_SR)
    resampled = resample_poly(data.astype(np.float32), TARGET_SR // g, sr // g)
    sf.write(path, np.clip(resampled, -32768, 32767).astype(np.int16), TARGET_SR)


def resample_dir(output_dir: str | Path) -> None:
    """Bring every clip in a directory to 16 kHz."""
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(_resample_file, Path(output_dir).glob("*.wav")))


def generate_samples(
    text: list[str] | str,
    output_dir: str | Path,
    max_samples: int | None = None,
    file_names: Iterable[str] | None = None,
    batch_size: int = 1,
    **kwargs,
) -> None:
    if not VOICE.is_file():
        raise FileNotFoundError(f"{VOICE} is missing. Run training/setup.ps1 to download it.")

    # The trainer passes this, and the current generator does not accept it.
    kwargs.pop("auto_reduce_batch_size", None)
    _generate_samples(
        text=text,
        output_dir=str(output_dir),
        model=str(VOICE),
        max_samples=max_samples,
        file_names=file_names,
        batch_size=batch_size,
        **kwargs,
    )
    resample_dir(output_dir)
