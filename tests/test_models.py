import re

import ctranslate2
import pytest

from localflow import models
from localflow.models import REGISTRY, Device, resolve_device, resolve_model

GPU = Device("cuda", "")
CPU = Device("cpu", "")


@pytest.fixture
def gpu(monkeypatch):
    """Sets the reason the GPU cannot be used, or None for a working one."""
    return lambda problem: monkeypatch.setattr(models, "_gpu_problem", lambda: problem)


def test_auto_uses_the_gpu_when_there_is_one(gpu):
    gpu(None)
    assert resolve_device("auto").compute_type == "float16"


def test_auto_falls_back_to_the_cpu_and_says_why(gpu):
    gpu("no driver")
    device = resolve_device("auto")
    assert (device.name, device.compute_type) == ("cpu", "int8")
    assert device.reason == "no usable GPU: no driver"


def test_asking_for_a_gpu_that_does_not_work_is_an_error(gpu):
    gpu("no driver")
    with pytest.raises(RuntimeError, match="no driver"):
        resolve_device("cuda")


def test_cpu_is_used_when_asked_for(gpu):
    gpu(None)
    assert resolve_device("cpu").name == "cpu"


def test_a_missing_driver_is_a_reason_and_not_a_crash(monkeypatch):
    def no_driver():
        raise RuntimeError("driver version is insufficient")

    monkeypatch.setattr(models.cuda, "init", lambda: None)
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", no_driver)
    assert "insufficient" in resolve_device("auto").reason
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 0)
    assert not resolve_device("auto").is_gpu


@pytest.mark.parametrize(("types", "name"), [({"int8", "float16"}, "cuda"), ({"int8"}, "cpu")])
def test_a_card_without_float16_is_not_used(monkeypatch, types, name):
    monkeypatch.setattr(models.cuda, "init", lambda: None)
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(ctranslate2, "get_supported_compute_types", lambda _: types)
    assert resolve_device("auto").name == name


@pytest.mark.parametrize(("device", "language", "key"), [
    (GPU, "en", "large-v3-turbo"),
    (GPU, "de", "large-v3-turbo"),
    (CPU, "en", "small.en"),
    (CPU, "de", "small"),
    (CPU, None, "small"),
])
def test_auto_model(device, language, key):
    assert resolve_model("auto", device, language) is REGISTRY[key]


def test_a_named_model_is_used_on_any_device():
    assert resolve_model("base.en", GPU, "en") is REGISTRY["base.en"]


def test_unknown_model_lists_the_known_ones():
    with pytest.raises(ValueError, match=r"large-v3-turbo, small"):
        resolve_model("tiny", CPU, "en")


def test_an_english_model_with_another_language_warns(capsys):
    resolve_model("small.en", CPU, "de")
    assert "Use 'small' instead" in capsys.readouterr().out


def test_every_model_is_pinned_to_a_commit():
    assert all(re.fullmatch(r"[0-9a-f]{40}", spec.revision) for spec in REGISTRY.values())
