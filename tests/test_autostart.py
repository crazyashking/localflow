import sys

import pytest
from win32com.client import Dispatch

from localflow import autostart
from localflow.config import PROJECT_ROOT


@pytest.fixture
def path(tmp_path, monkeypatch):
    """Stands in for the real Startup folder."""
    path = tmp_path / "LocalFlow.lnk"
    monkeypatch.setattr(autostart, "shortcut_path", lambda: path)
    return path


def read(path):
    link = Dispatch("WScript.Shell").CreateShortcut(str(path))
    return link.TargetPath.lower(), link.Arguments, link.WorkingDirectory.lower(), link.WindowStyle


EXPECTED = (sys.executable.lower(), "-m localflow", str(PROJECT_ROOT).lower(), 7)


def test_on_writes_a_shortcut_that_starts_this_copy(path):
    assert autostart.sync(True) == "starts with Windows"
    assert read(path) == EXPECTED


def test_a_shortcut_to_a_folder_that_moved_is_repaired(path):
    link = Dispatch("WScript.Shell").CreateShortcut(str(path))
    link.TargetPath = r"C:\gone\python.exe"
    link.Save()
    autostart.sync(True)
    assert read(path) == EXPECTED


def test_a_correct_shortcut_is_left_alone(path):
    autostart.sync(True)
    before = path.stat().st_mtime_ns
    autostart.sync(True)
    assert path.stat().st_mtime_ns == before


def test_off_removes_it(path):
    autostart.sync(True)
    assert autostart.sync(False) == "removed from Windows startup"
    assert not path.exists()
    assert autostart.sync(False) == ""


def test_a_failure_is_reported_and_not_raised(monkeypatch):
    def denied():
        raise OSError("access denied")

    monkeypatch.setattr(autostart, "shortcut_path", denied)
    assert "access denied" in autostart.sync(True)


def test_the_real_shortcut_goes_in_the_startup_folder():
    assert autostart.shortcut_path().parent.name.lower() == "startup"
