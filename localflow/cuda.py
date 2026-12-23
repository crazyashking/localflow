"""Make the pip-installed NVIDIA libraries loadable."""

from __future__ import annotations

import os
import sys
from functools import cache
from pathlib import Path


@cache
def init() -> str | None:
    """Put cuBLAS and cuDNN on PATH. Returns why the GPU is unusable, or None.

    CTranslate2 loads them by name on the first encode, with a call that searches
    PATH and ignores os.add_dll_directory.
    """
    dirs = sorted({d for root in sys.path if root for d in Path(root).glob("nvidia/*/bin")})
    if not dirs:
        return "the NVIDIA libraries are not installed (requirements.txt has them)"

    # faster-whisper asks for both. Without cuBLAS, CTranslate2 still reports the
    # GPU and then fails on the first encode.
    missing = {"cublas", "cudnn"} - {d.parent.name for d in dirs}
    if missing:
        return f"cuBLAS and cuDNN are both needed, and this is missing: {', '.join(missing)}"

    os.environ["PATH"] = os.pathsep.join([*map(str, dirs), os.environ.get("PATH", "")])
    return None
