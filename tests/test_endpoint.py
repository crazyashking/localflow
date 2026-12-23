from localflow.endpoint import SPEECH_OFF, SPEECH_ON, SilenceEndpointer

BETWEEN = (SPEECH_ON + SPEECH_OFF) / 2


def endpointer(silence=2.0):
    endpointer = SilenceEndpointer(silence)
    endpointer.reset(0.0)
    return endpointer


def test_closes_after_the_silence_that_follows_speech():
    ep = endpointer()
    assert not ep.update(0.5, 3.0)
    assert not ep.update(0.0, 4.9)
    assert ep.update(0.0, 5.0)
    assert ep.heard_speech


def test_never_closes_in_the_first_second():
    ep = endpointer(silence=0.1)
    assert not ep.update(0.0, 0.9)
    assert ep.update(0.0, 1.0)


def test_a_level_between_the_thresholds_continues_speech():
    ep = endpointer()
    ep.update(0.5, 1.0)
    for i in range(100):
        assert not ep.update(BETWEEN, 1.0 + i * 0.05)


def test_a_level_between_the_thresholds_does_not_start_speech():
    ep = endpointer()
    assert ep.update(BETWEEN, 2.0)
    assert not ep.heard_speech


def test_reset_forgets_the_last_recording():
    ep = endpointer()
    ep.update(0.5, 1.0)
    ep.reset(10.0)
    assert not ep.heard_speech
    assert not ep.update(0.0, 11.9)
