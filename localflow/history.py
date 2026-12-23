"""One markdown transcript file per day."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .asr import Transcription


class TranscriptLog:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def append(self, result: Transcription, *, model: str, method: str, trigger: str) -> None:
        now = datetime.now()
        path = self.directory / f"{now:%Y-%m-%d}.md"
        header = "" if path.exists() else f"# LocalFlow transcript, {now:%A %d %B %Y}\n"
        with path.open("a", encoding="utf-8") as file:
            file.write(
                f"{header}\n## {now:%H:%M:%S}\n"
                f"`{model}` | {result.audio_seconds:.1f}s audio | "
                f"{result.decode_seconds:.2f}s decode ({result.speed:.0f}x) | "
                f"{method} | {trigger}\n"
                f"\n{result.text}\n"
            )
