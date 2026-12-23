import json
from dataclasses import asdict

import pytest

from localflow.config import Settings, update_file


@pytest.fixture
def path(tmp_path):
    return tmp_path / "settings.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_no_file_gives_the_defaults(path):
    assert Settings.load(path) == Settings()


def test_the_file_overrides_defaults_and_unknown_keys_are_reported(path, capsys):
    path.write_text('{"language": "de", "langauge": "fr"}', encoding="utf-8")
    assert Settings.load(path) == Settings(language="de")
    assert "ignoring 'langauge', there is no such setting" in capsys.readouterr().out


@pytest.mark.parametrize(("name", "value"), [
    ("hotkey_vk", "163"), ("max_seconds", None), ("glow", "yes"), ("glow_thickness", "0.11"),
    ("overlay_x", 10.5), ("device", "CUDA"), ("glow_sweep_from", "sideways"),
    ("wake_end_mode", "never"), ("inject_method", "past"), ("glow_monitors", "secondary"),
])
def test_a_wrong_value_is_reported_and_only_that_one_is_skipped(path, name, value, capsys):
    path.write_text(json.dumps({"language": "de", name: value}), encoding="utf-8")
    assert Settings.load(path) == Settings(language="de")
    assert f"ignoring {name!r}" in capsys.readouterr().out


@pytest.mark.parametrize(("name", "value"), [
    ("input_device", 3), ("input_device", "USB"), ("input_device", None), ("language", None),
    ("max_seconds", 60), ("max_seconds", 60.5), ("overlay_x", -300), ("glow", False),
])
def test_right_values_are_accepted_silently(path, name, value, capsys):
    path.write_text(json.dumps({name: value}), encoding="utf-8")
    assert getattr(Settings.load(path), name) == value
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("text", ['{"language": "de" "device": "cpu"}', "[1, 2]", ""])
def test_a_broken_file_gives_the_defaults_and_is_never_overwritten(path, text, capsys):
    path.write_text(text, encoding="utf-8")
    assert Settings.load(path) == Settings()
    assert "could not read settings.json" in capsys.readouterr().out
    with pytest.raises(ValueError):
        update_file(path, overlay_x=1)
    assert path.read_text(encoding="utf-8") == text


def test_reads_the_byte_order_mark_powershell_writes(path):
    path.write_text('{"language": "de"}', encoding="utf-8-sig")
    assert Settings.load(path).language == "de"


def test_first_run_writes_every_setting(path):
    update_file(path)
    assert read(path) == asdict(Settings())


def test_saving_keeps_everything_else_in_the_file(path):
    path.write_text('{"language": "de", "note": "mine"}', encoding="utf-8")
    update_file(path, overlay_x=333)
    saved = read(path)
    assert (saved["language"], saved["note"], saved["overlay_x"]) == ("de", "mine", 333)
    assert saved["beam_size"] == Settings().beam_size


def test_a_setting_that_no_longer_exists_is_removed(path):
    update_file(path)
    current = path.read_bytes()
    path.write_text(json.dumps(read(path) | {"glow_sweep_style": "lap"}), encoding="utf-8")
    update_file(path)
    assert path.read_bytes() == current


def test_nothing_is_written_when_nothing_changes(path):
    update_file(path)
    path.write_text(json.dumps(read(path)), encoding="utf-8")  # reformat it
    before = path.read_bytes()
    update_file(path)
    assert path.read_bytes() == before
