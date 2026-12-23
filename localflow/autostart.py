"""Start LocalFlow at login, through a shortcut in the user's Startup folder.

The Startup folder needs no admin rights, and the user can see the shortcut and
delete it without this app's help.
"""

from __future__ import annotations

import sys
from pathlib import Path

import win32con
from win32com.client import Dispatch

from .config import PROJECT_ROOT


def shortcut_path() -> Path:
    # Asked for, because the folder can be renamed or redirected.
    return Path(Dispatch("WScript.Shell").SpecialFolders("Startup")) / "LocalFlow.lnk"


def sync(enabled: bool) -> str:
    """Make the Startup folder match the setting. Returns a line for the banner.

    Runs at every launch, so a shortcut left behind by a moved project or a
    rebuilt venv is repaired. A failure here is reported and is not fatal.
    """
    try:
        path = shortcut_path()
        if enabled:
            _write(path)
            return "starts with Windows"
        if path.exists():
            path.unlink()
            return "removed from Windows startup"
        return ""
    except Exception as exc:
        return f"could not be changed ({exc})"


def _write(path: Path) -> None:
    # Loads the existing shortcut if there is one.
    link = Dispatch("WScript.Shell").CreateShortcut(str(path))
    # python.exe, because the console window is where status shows and closing it
    # is how to quit.
    wanted = (sys.executable, "-m localflow", str(PROJECT_ROOT))
    if (link.TargetPath, link.Arguments, link.WorkingDirectory) == wanted:
        return
    link.TargetPath, link.Arguments, link.WorkingDirectory = wanted
    link.WindowStyle = win32con.SW_SHOWMINNOACTIVE
    link.Description = "LocalFlow offline dictation"
    link.Save()
