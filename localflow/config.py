"""Settings, read from settings.json in the project folder. README.md explains each one."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "settings.json"

CHOICES = {
    "device": ("auto", "cuda", "cpu"),
    "inject_method": ("auto", "type", "paste"),
    "wake_end_mode": ("both", "silence", "hotkey"),
    "glow_monitors": ("primary", "all"),
    "glow_sweep_from": (
        "left", "right", "top", "bottom",
        "top-left", "top-right", "bottom-left", "bottom-right",
    ),
}


@dataclass
class Settings:
    hotkey_vk: int = 163  # Right Ctrl
    hotkey_suppress: bool = True
    start_on_login: bool = False

    input_device: str | int | None = None
    max_seconds: float = 600
    min_seconds: float = 0.3
    mic_level_ceiling: float = 0.14

    device: str = "auto"
    model: str = "auto"
    language: str | None = "en"
    beam_size: int = 5

    inject_method: str = "auto"
    paste_threshold_chars: int = 120
    transcript_dir: str = str(Path.home() / "Documents" / "LocalFlow" / "transcripts")
    save_transcripts: bool = True

    wake_word: bool = False
    wake_phrase: str = "hey_flow"
    # At 0.8 the author's voice always passed and four other people's never did.
    wake_threshold: float = 0.6
    wake_patience: int = 2
    wake_debounce_seconds: float = 3.0
    wake_check: bool = True
    # Long enough to catch the first word, short enough to miss the wake phrase,
    # which would otherwise be typed.
    wake_preroll_seconds: float = 0.3
    wake_end_mode: str = "both"
    # People pause for 1.5 to 2.5 seconds while composing a sentence, and closing
    # early costs them the rest of it.
    wake_endpoint_silence: float = 2.0

    overlay: bool = True
    overlay_bottom_margin: int = 130
    overlay_x: int | None = None
    overlay_y: int | None = None
    overlay_opacity: float = 0.78

    glow: bool = True
    glow_thickness: float = 0.11
    glow_opacity: float = 0.85
    glow_monitors: str = "primary"
    glow_sweep_from: str = "left"
    glow_sweep_seconds: float = 0.7
    glow_linger_seconds: float = 2.0

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> Settings:
        """Read the file over the defaults, reporting and skipping what is wrong in it."""
        try:
            data = _read(path)
        except (ValueError, OSError) as exc:
            print(f"[config] could not read {path.name} ({exc}); using defaults")
            return cls()
        good = {}
        for name, value in data.items():
            if problem := _problem(name, value):
                print(f"[config] {path.name}: ignoring {name!r}, {problem}")
            else:
                good[name] = value
        return cls(**good)


def update_file(path: Path = SETTINGS_PATH, **changes: Any) -> None:
    """Write these settings to the file, and any it is missing.

    Everything else is read back from disk first, so an edit made while the app
    is running survives. Raises ValueError, leaving the file alone, if it is not
    valid JSON.
    """
    current = _read(path)
    updated = {**asdict(Settings()), **current, **changes}
    updated.pop("glow_sweep_style", None)  # written by older versions
    if updated != current:
        path.write_text(json.dumps(updated, indent=2), encoding="utf-8")


def _problem(name: str, value: Any) -> str | None:
    kinds = get_type_hints(Settings)
    if name not in kinds:
        return "there is no such setting"
    kind = kinds[name]
    if not isinstance(value, kind) and not (kind is float and isinstance(value, int)):
        return f"{value!r} should be of type {kind.__name__ if isinstance(kind, type) else kind}"
    choices = CHOICES.get(name, (value,))
    if value not in choices:
        return f"{value!r} should be one of {', '.join(choices)}"
    return None


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    # utf-8-sig, because PowerShell and older Notepad add a byte order mark.
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data
