from localflow.asr import Transcription
from localflow.history import TranscriptLog


def test_a_day_is_one_file_with_one_heading(tmp_path):
    log = TranscriptLog(tmp_path / "new" / "folder")
    for text in ("First, with “quotes”.", "Second."):
        log.append(Transcription(text, 4.0, 0.5), model="auto", method="type", trigger="hotkey")
    (path,) = log.directory.glob("*.md")
    body = path.read_text(encoding="utf-8")
    assert body.count("# LocalFlow transcript") == 1
    assert body.count("`auto` | 4.0s audio | 0.50s decode (8x) | type | hotkey") == 2
    assert body.index("First, with “quotes”.") < body.index("Second.")
