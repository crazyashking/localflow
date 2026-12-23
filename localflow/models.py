"""Which Whisper checkpoint to run, and on what.

Every checkpoint is pinned to an exact Hugging Face commit, so the weights
cannot change between runs. CTranslate2's model.bin is a plain tensor format, so
loading one does not unpickle Python objects.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import cuda

SAMPLE_RATE = 16000  # what Whisper expects

AUTO = "auto"


@dataclass(frozen=True)
class Device:
    name: str  # "cuda" or "cpu"
    reason: str

    @property
    def is_gpu(self) -> bool:
        return self.name == "cuda"

    @property
    def compute_type(self) -> str:
        # CTranslate2 has no float16 kernels for the CPU.
        return "float16" if self.is_gpu else "int8"

    def __str__(self) -> str:
        return f"{self.name} ({self.compute_type})"


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    label: str


REGISTRY = {
    "large-v3-turbo": ModelSpec(
        repo="deepdml/faster-whisper-large-v3-turbo-ct2",
        revision="4df90f75321148c3a29a9e2351b7ddf8f5b115a8",
        label="Whisper large-v3-turbo",
    ),
    "small": ModelSpec(
        repo="Systran/faster-whisper-small",
        revision="536b0662742c02347bc0e980a01041f333bce120",
        label="Whisper small (multilingual)",
    ),
    "small.en": ModelSpec(
        repo="Systran/faster-whisper-small.en",
        revision="d1d751a5f8271d482d14ca55d9e2deeebbae577f",
        label="Whisper small.en",
    ),
    "base": ModelSpec(
        repo="Systran/faster-whisper-base",
        revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        label="Whisper base (multilingual)",
    ),
    "base.en": ModelSpec(
        repo="Systran/faster-whisper-base.en",
        revision="3d3d5dee26484f91867d81cb899cfcf72b96be6c",
        label="Whisper base.en",
    ),
}


def resolve_device(preference: str) -> Device:
    """Turn the `device` setting into a device.

    "auto" falls back to the CPU when the GPU is unusable. "cuda" raises instead,
    for anyone who would rather know than run many times slower.
    """
    if preference == "cpu":
        return Device("cpu", "set in settings.json")

    problem = _gpu_problem()
    if problem is None:
        return Device("cuda", "GPU found")
    if preference == "cuda":
        raise RuntimeError(
            f'"device" is "cuda" in settings.json, but the GPU is not usable: {problem}.\n'
            'Set it to "auto" to fall back to the CPU.'
        )
    return Device("cpu", f"no usable GPU: {problem}")


def _gpu_problem() -> str | None:
    """Why the GPU cannot be used, or None."""
    if problem := cuda.init():
        return problem
    import ctranslate2  # here, so that doctor.py still runs when it cannot load

    try:
        if not ctranslate2.get_cuda_device_count():
            return "CTranslate2 found no CUDA device"
        # Cards before the RTX 20 series do not have it.
        if "float16" not in ctranslate2.get_supported_compute_types("cuda"):
            return "this card does not support float16"
    except RuntimeError as exc:  # no driver, or one that is too old
        return f"the CUDA driver is not available: {exc}"
    return None


def resolve_model(key: str, device: Device, language: str | None) -> ModelSpec:
    """Turn the `model` setting into a checkpoint that suits the device."""
    if key == AUTO:
        # large-v3-turbo only manages about real time on a CPU. The .en build is
        # more accurate, for English only.
        small = "small.en" if language == "en" else "small"
        key = "large-v3-turbo" if device.is_gpu else small
    elif key not in REGISTRY:
        raise ValueError(f"Unknown model {key!r}. Known models: {', '.join(REGISTRY)}")
    elif key.endswith(".en") and language != "en":
        print(f"[models] {key} only understands English, but language is {language!r}. "
              f"Use {key.removesuffix('.en')!r} instead.")
    return REGISTRY[key]
