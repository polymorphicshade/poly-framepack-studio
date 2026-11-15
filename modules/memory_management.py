"""Keeping memory flat across a long queue of generations.

Each generation allocates (and frees) several GB of system RAM: the decoded video, the MP4
conversion, and on a GPU of 24 GB or less the transformer and text encoders swapping in and out.
These helpers make sure what one job used is given back before the next one starts.
"""

from __future__ import annotations

import ctypes
import gc
import sys
from collections import OrderedDict

# Distinct prompts whose text-encoder outputs are kept (about 4 MB each).
PROMPT_CACHE_SIZE = 32


class BoundedCache(OrderedDict):
    """A dict that keeps only the ``max_items`` most recently used entries."""

    def __init__(self, max_items: int = PROMPT_CACHE_SIZE):
        super().__init__()
        self.max_items = max_items

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.max_items:
            self.popitem(last=False)


def same_checkpoint(loaded, wanted) -> bool:
    """Whether generator ``wanted`` can take over ``loaded``'s transformer instead of loading its
    own: both use the same weights (Original, Original with Endframe and Video share one
    checkpoint; F1 and Video F1 the other)."""
    return (loaded is not None and wanted is not None and getattr(loaded, "transformer", None) is not None
            and getattr(loaded, "model_path", None) is not None
            and loaded.model_path == getattr(wanted, "model_path", None)
            and type(loaded.transformer).__name__ == "HunyuanVideoTransformer3DModelPacked")


def release_generator(generator) -> None:
    """Drop a generator's transformer (several GB) so a different one can be loaded in its place."""
    if generator is None or getattr(generator, "transformer", None) is None:
        return
    try:
        generator.unload_loras()
    except Exception as e:
        print(f"Could not unload LoRAs before releasing the transformer: {e}")
    generator.transformer = None
    release_memory()


def _trim_c_heap() -> None:
    """Give freed C heap memory back to the OS. glibc keeps it otherwise, and with the worker,
    MP4 writer and server threads each getting their own heap, the process grows job after job."""
    if not sys.platform.startswith("linux"):
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def memory_report() -> dict:
    """RAM (this process, and the system's free RAM) and VRAM in GB, to watch a long queue."""
    gb = 1024 ** 3
    report = {}
    try:
        import psutil
        report["process_ram_gb"] = round(psutil.Process().memory_info().rss / gb, 2)
        report["system_ram_available_gb"] = round(psutil.virtual_memory().available / gb, 2)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            report["vram_allocated_gb"] = round(torch.cuda.memory_allocated() / gb, 2)
            report["vram_reserved_gb"] = round(torch.cuda.memory_reserved() / gb, 2)
    except Exception:
        pass
    return report


def release_memory() -> None:
    """Collect garbage, empty the CUDA cache and return freed RAM to the OS. Call between jobs."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    _trim_c_heap()
