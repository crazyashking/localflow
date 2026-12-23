"""Turn AudioSet's parquet files into the 16 kHz WAV files augmentation needs."""

import argparse
import io
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

REPO = "agkphysics/AudioSet"
TARGET_SR = 16000
DEFAULT_SHARDS = ["00", "01", "02", "03", "04"]

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training" / "data" / "background"
WAV_DIR = DATA / "wav"

# YouTube ids can hold characters that are not safe in a file name.
UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def _to_target_sr(mono: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return mono
    g = np.gcd(sr, TARGET_SR)
    return resample_poly(mono, TARGET_SR // g, sr // g)


def extract_shard(shard: str) -> int:
    path = hf_hub_download(
        repo_id=REPO,
        filename=f"data/bal_train/{shard}.parquet",
        repo_type="dataset",
        local_dir=str(DATA),
    )
    written = 0
    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(batch_size=32, columns=["video_id", "audio"]):
        for row in batch.to_pylist():
            name = UNSAFE.sub("_", row["video_id"]) or f"clip{written}"
            out = WAV_DIR / f"{shard}_{name}.wav"
            if out.exists():
                continue
            audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
            mono = _to_target_sr(audio.mean(axis=1), sr)
            if not mono.any():
                continue  # a few AudioSet clips are pure silence
            # Resampling can overshoot 1.0, which would wrap around in 16 bits.
            sf.write(out, (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16), TARGET_SR)
            written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", nargs="+", default=DEFAULT_SHARDS,
                    help="parquet shard numbers, two digits each (38 exist)")
    args = ap.parse_args()

    WAV_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for shard in args.shards:
        n = extract_shard(shard)
        total += n
        print(f"  shard {shard}: {n} clips")

    files = list(WAV_DIR.glob("*.wav"))
    seconds = sum(sf.info(f).duration for f in files)
    size = sum(f.stat().st_size for f in files) / 2**30
    print(f"\n{len(files)} wav files ({total} new), {seconds / 3600:.1f} hours, {size:.2f} GiB")


if __name__ == "__main__":
    main()
