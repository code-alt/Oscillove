"""Plays any VST3 instrument without a DAW. Each worker process holds its own copy of the plugin."""

import ctypes
import multiprocessing
import os
import struct
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .synth import CLIP_SECONDS, Phrase, note_times

VELOCITY = 100
WORKER_MEMORY = 0.6e9  # bytes, with some to spare
SPARE_MEMORY = 1e9  # left for everything else
_plugin = None


class VstHost:
    def __init__(self, path: str | Path, sample_rate: int = 48_000, workers: int | None = None):
        if not Path(path).exists():
            raise FileNotFoundError(f"no VST3 plugin at {path}")
        self.path, self.sample_rate = str(path), sample_rate
        self.workers = workers or _fitting()
        self._pool = self._start()

    def _start(self) -> ProcessPoolExecutor:
        # Otherwise numpy reserves 750 MB in every worker, for threads that none of them uses.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        return ProcessPoolExecutor(self.workers, initializer=_load, initargs=(self.path,))

    def render(self, states: Sequence[bytes], phrases: Sequence[Phrase]) -> Tensor:
        """Load state i, play phrase i. Returns (states, 2, samples). Goes on with fewer workers if memory runs out."""
        while True:
            try:
                chunk = 2 if len(states) > 2 * self.workers else 1
                clips = self._pool.map(_render, states, phrases, [self.sample_rate] * len(states), chunksize=chunk)
                return torch.from_numpy(np.stack(list(clips)))
            except (MemoryError, BrokenProcessPool):
                self._pool.shutdown(cancel_futures=True)
                if self.workers == 1:
                    raise MemoryError("not enough free memory to run the plugin; close some programs and try again") from None
                self.workers //= 2
                self._pool = self._start()

    def warm_up(self) -> None:
        """Open the plugin copies now, in the background, instead of when the first patch waits for them."""
        for _ in range(self.workers):
            self._pool.submit(_ready)

    def grow(self) -> None:
        """As many copies as fit, for a search that will play hundreds of patches."""
        if _fitting() > self.workers:
            self._pool.shutdown()
            self.workers = _fitting()
            self._pool = self._start()

    def close(self) -> None:
        self._pool.shutdown()


def _fitting() -> int:
    # Beyond about 12 copies, rendering stops getting faster.
    fitting = int(min(max((_free_memory() - SPARE_MEMORY) / WORKER_MEMORY, 1), 12))
    return min(fitting, max(1, (os.cpu_count() or 2) // 2))


def _free_memory() -> float:
    """Bytes of physical memory available. Unknown outside Windows, so assume plenty."""
    if os.name != "nt":
        return float("inf")

    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)]
        _fields_ += [(name, ctypes.c_ulonglong) for name in ("total", "free", "total_page", "free_page", "total_virtual", "free_virtual", "extended")]

    status = Status(size=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return float(min(status.free, status.free_page))


def vstpreset(class_id: str, component: bytes) -> bytes:
    """Wrap a plugin's own state in the standard .vstpreset container, which every VST3 host reads."""
    header = b"VST3" + struct.pack("<i", 1) + class_id.encode() + struct.pack("<q", 48 + len(component))
    return header + component + b"List" + struct.pack("<i", 1) + b"Comp" + struct.pack("<qq", 48, len(component))


def _load(path: str) -> None:
    global _plugin
    from pedalboard import load_plugin

    threading.Thread(target=_leave_with_parent, daemon=True).start()

    _plugin = load_plugin(path)


def _ready() -> None:
    time.sleep(0.2)  # long enough that no copy takes two of these, which would leave another unopened


def _leave_with_parent() -> None:
    """A worker whose parent was killed would wait for work forever, and keep its memory."""
    multiprocessing.parent_process().join()
    os._exit(0)


def _render(state: bytes, phrase: Phrase, sample_rate: int) -> np.ndarray:
    _plugin.preset_data = state
    midi = []
    for note, start, end in note_times(phrase):
        midi += [(bytes([0x90, note, VELOCITY]), start), (bytes([0x80, note, 0]), end)]
    return _plugin(midi, duration=CLIP_SECONDS, sample_rate=sample_rate, num_channels=2, reset=True)
