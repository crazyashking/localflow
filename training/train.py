"""Run openWakeWord's trainer with the patches it needs on Windows.

    training\\.venv\\Scripts\\python.exe training\\train.py \\
        --training_config training\\configs\\hey_flow.yml \\
        --generate_clips --augment_clips --train_model

openWakeWord 0.6.0 was written for Linux and for older versions of its own
dependencies, and `python -m openwakeword.train` cannot finish here. None of
these patches change what it computes.
"""

import os
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import onnx
import openwakeword.data
import openwakeword.utils
import soundfile as sf
import torch
import torchaudio
from numpy.lib.format import open_memmap
from speechbrain.utils.importutils import LazyModule
from tqdm import tqdm

# --- 1. speechbrain breaks torch's op registration ---------------------------
#
# While registering ops, torch asks every loaded module for its __file__.
# speechbrain's lazy modules answer by importing the real thing, one of which
# (k2) does not exist for Windows, and the ImportError ends the run.

_original_getattr = LazyModule.__getattr__


def _guarded_getattr(self, attr):
    if attr.startswith("__") and attr.endswith("__"):
        raise AttributeError(attr)
    return _original_getattr(self, attr)


LazyModule.__getattr__ = _guarded_getattr

# --- 2. torchaudio cannot read files without FFmpeg ---------------------------
#
# torchaudio 2.13 hands decoding to torchcodec, which needs FFmpeg installed.
# Everything read here is a WAV, which soundfile can do on its own.


def _sf_info(uri, *_args, **_kwargs):
    info = sf.info(str(uri))
    return SimpleNamespace(
        sample_rate=info.samplerate,
        num_frames=info.frames,
        num_channels=info.channels,
    )


def _sf_load(uri, frame_offset=0, num_frames=-1, normalize=True,
             channels_first=True, **_kwargs):
    # soundfile and torchaudio agree that -1 frames means "to the end".
    data, sample_rate = sf.read(
        str(uri), start=frame_offset, frames=num_frames,
        dtype="float32", always_2d=True,
    )
    tensor = torch.from_numpy(np.ascontiguousarray(data.T))  # [channels, samples]
    return (tensor if channels_first else tensor.T), sample_rate


torchaudio.info = _sf_info
torchaudio.load = _sf_load

# --- 3. trim_mmap deletes a file that is still open ---------------------------
#
# Windows refuses that. The file is mapped twice, once by trim_mmap and once by
# its caller, so maps are recorded as they are opened and closed before the swap.

_live_maps: dict[str, np.memmap] = {}
_original_open_memmap = openwakeword.utils.open_memmap


def _tracked_open_memmap(filename, *args, **kwargs):
    array = _original_open_memmap(filename, *args, **kwargs)
    _live_maps[os.path.abspath(filename)] = array
    return array


def _close_map(array) -> None:
    handle = getattr(array, "_mmap", None)
    if handle is not None and not handle.closed:
        handle.close()


def _trim_mmap(mmap_path) -> None:
    """Drop the all-zero rows at the end of an array file."""
    mmap_path = os.path.abspath(mmap_path)
    source = np.load(mmap_path, mmap_mode="r")

    last = -1
    while last >= -source.shape[0] and np.all(source[last, :, :] == 0):
        last -= 1
    n_new = source.shape[0] + last + 1

    temp_path = mmap_path.removesuffix(".npy") + ".trimmed.npy"
    dest = open_memmap(temp_path, mode="w+", dtype=np.float32,
                       shape=(n_new, source.shape[1], source.shape[2]))
    for i in tqdm(range(0, n_new, 1024), total=max(1, n_new // 1024),
                  desc="Trimming empty rows"):
        dest[i:i + 1024] = source[i:i + 1024]
    dest.flush()

    _close_map(dest)
    _close_map(source)
    tracked = _live_maps.pop(mmap_path, None)
    if tracked is not None:
        tracked.flush()
        _close_map(tracked)

    os.remove(mmap_path)
    os.rename(temp_path, mmap_path)


openwakeword.utils.open_memmap = _tracked_open_memmap
openwakeword.data.trim_mmap = _trim_mmap

# --- 4. worker processes cannot be started ------------------------------------
#
# Windows starts them by pickling the dataset, which contains lambdas. The
# batches are slices of memory-mapped arrays, so workers would gain little.


class _SingleProcessDataLoader(torch.utils.data.DataLoader):
    def __init__(self, *args, **kwargs):
        kwargs["num_workers"] = 0
        kwargs.pop("prefetch_factor", None)  # rejected outright when workers is 0
        super().__init__(*args, **kwargs)


torch.utils.data.DataLoader = _SingleProcessDataLoader

# --- 5. the exported model needs cleaning up ----------------------------------
#
# torch 2.13 writes the weights to a second file by default, and the model does
# not load without it. It also stores a stack trace with every node, which would
# publish the folder names of whoever trained the model.

_original_onnx_export = torch.onnx.export


def _clean_onnx_export(model, args, path, **kwargs):
    _original_onnx_export(model, args, path, external_data=False, **kwargs)
    exported = onnx.load(path)
    for node in exported.graph.node:
        del node.metadata_props[:]
    onnx.save(exported, path)


torch.onnx.export = _clean_onnx_export

# --- 6. the pronunciation model does not load ---------------------------------
#
# It is only used for words the CMU dictionary does not have. torch 2.6 and later
# refuse checkpoints that contain Python objects, so the check is switched off for
# this one file, which openWakeWord downloads from a fixed address.

_PHONEMIZER_CHECKPOINT = "en_us_cmudict_forward"
_original_torch_load = torch.load


def _torch_load(f, *args, **kwargs):
    if _PHONEMIZER_CHECKPOINT in str(f):
        kwargs["weights_only"] = False
    return _original_torch_load(f, *args, **kwargs)


torch.load = _torch_load

if __name__ == "__main__":
    sys.argv[0] = "openwakeword.train"
    try:
        runpy.run_module("openwakeword.train", run_name="__main__", alter_sys=True)
    except ModuleNotFoundError as exc:
        # The last thing the trainer does is convert the finished model to tflite,
        # through a package with no build for this Python. LocalFlow uses the .onnx.
        if exc.name != "onnx_tf":
            raise
        print("\nSkipped the tflite conversion. The .onnx file is finished.")
