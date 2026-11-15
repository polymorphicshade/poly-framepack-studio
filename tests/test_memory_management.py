"""Memory kept flat across a queue of jobs (modules/memory_management.py): no GPU needed."""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import memory_management as mm  # noqa: E402


def test_prompt_cache_keeps_the_most_recently_used():
    cache = mm.BoundedCache(max_items=2)
    cache["a"], cache["b"] = 1, 2
    assert cache["a"] == 1  # a is now the most recent
    cache["c"] = 3
    assert list(cache) == ["a", "c"] and "b" not in cache


class HunyuanVideoTransformer3DModelPacked:  # stands in for the real transformer class
    pass


def generator(path, transformer=None):
    g = types.SimpleNamespace(model_path=path, transformer=transformer, unloaded=0)
    g.unload_loras = lambda: setattr(g, "unloaded", g.unloaded + 1)
    return g


def test_same_checkpoint():
    loaded = generator("lllyasviel/FramePackI2V_HY", HunyuanVideoTransformer3DModelPacked())
    assert mm.same_checkpoint(loaded, generator("lllyasviel/FramePackI2V_HY"))  # e.g. Original -> Original with Endframe
    assert not mm.same_checkpoint(loaded, generator("lllyasviel/FramePack_F1_I2V_HY_20250503"))
    assert not mm.same_checkpoint(generator("lllyasviel/FramePackI2V_HY"), generator("lllyasviel/FramePackI2V_HY"))  # nothing loaded
    assert not mm.same_checkpoint(None, generator("lllyasviel/FramePackI2V_HY"))


def test_release_generator_drops_the_transformer(monkeypatch):
    released = []
    monkeypatch.setattr(mm, "release_memory", lambda: released.append(True))
    g = generator("x", HunyuanVideoTransformer3DModelPacked())
    mm.release_generator(g)
    assert g.transformer is None and g.unloaded == 1 and released == [True]
    mm.release_generator(g)  # already released: nothing to do
    mm.release_generator(None)
    assert released == [True]


def test_queue_releases_memory_after_each_worker(monkeypatch):
    pytest = __import__("pytest")
    pytest.importorskip("torch")
    from modules import video_queue

    calls = []
    monkeypatch.setattr(video_queue, "release_memory", lambda: calls.append("release"))

    def worker(**params):
        calls.append("worker")
        raise RuntimeError("boom")  # released even when the worker fails

    with pytest.raises(RuntimeError):
        video_queue._run_and_release(worker, prompt_text="x")
    assert calls == ["worker", "release"]
