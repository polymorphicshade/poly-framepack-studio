"""Unloading every model, so that another app can use the GPU (``POST /api/unload`` and the toolbar button).

The transformer, the toolbox models and the prompt helpers are dropped and load again when next used.
The text encoders, image encoder and VAE only move to system RAM: they are loaded once, at startup.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

from modules.activity import BusyError, gpu_activity
from modules.api_jobs import TERMINAL, queue_kind, queue_status
from modules.memory_management import release_generator, release_memory


def unload_models(studio, wait: bool = False, also_busy: Callable[[], bool] = lambda: False) -> dict:
    """Free the GPU. ``studio`` is the studio.py module, which owns the models and the job queue.

    While jobs are queued or running: ``wait`` for them, or raise ``BusyError``. ``also_busy`` can
    report work that isn't in the studio's queue.
    """
    def has_jobs() -> bool:
        # A grid is only a container: its children are the jobs that run.
        return also_busy() or any(queue_status(job) not in TERMINAL and queue_kind(job) != "grid"
                                  for job in studio.job_queue.get_all_jobs())

    while True:
        with gpu_activity.idle(wait):
            if not has_jobs():
                return {"unloaded": _unload(studio), "vram": vram()}
        if not wait:
            raise BusyError()
        time.sleep(0.5)


def vram() -> dict | None:
    """The GPU's free and total memory, all apps included."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    free, total = torch.cuda.mem_get_info()
    return {"free_gb": round(free / 1024 ** 3, 2), "total_gb": round(total / 1024 ** 3, 2)}


def _on_gpu(model) -> bool:
    return any(p.is_cuda for p in model.parameters())


def _unload(studio) -> list[str]:
    names = []
    memory = sys.modules["diffusers_helper.memory"]

    generator, studio.current_generator = studio.current_generator, None
    transformer = getattr(generator, "transformer", None)
    if transformer is not None:
        names.append(generator.get_model_name())
        # Drop it rather than let unload_complete_models() copy it to RAM first.
        memory.gpu_complete_modules[:] = [m for m in memory.gpu_complete_modules if m is not transformer]
    del transformer
    release_generator(generator)

    shared = {"text encoder": studio.text_encoder, "text encoder 2": studio.text_encoder_2,
              "image encoder": studio.image_encoder, "VAE": studio.vae}
    names += [name for name, model in shared.items() if _on_gpu(model)]
    memory.unload_complete_models(*shared.values())

    # These modules are only loaded (and can only hold a model) in the full app.
    enhancer = sys.modules.get("modules.llm_enhancer")
    if enhancer is not None and enhancer.model is not None:
        names.append("prompt enhancer")
        enhancer.unload_enhancing_model()
    captioner = sys.modules.get("modules.llm_captioner")
    if captioner is not None and captioner.model is not None:
        names.append("captioner")
        captioner.unload_captioning_model()
    toolbox = sys.modules.get("modules.toolbox_app")
    if toolbox is not None:
        upscaler, rife = toolbox.tb_processor.esrgan_upscaler, toolbox.tb_processor.rife_handler
        names += list(upscaler.upsamplers) + (["GFPGAN"] if upscaler.face_enhancer is not None else [])
        upscaler.unload_all_models()
        if rife.rife_model is not None:
            names.append("RIFE")
            rife.unload_model()

    release_memory()
    return names


def describe(result: dict) -> str:
    """``unload_models()``'s result as a sentence for the UI."""
    text = f"Unloaded {', '.join(result['unloaded'])}." if result["unloaded"] else "No models were loaded."
    if result["vram"]:
        text += f" {result['vram']['free_gb']} of {result['vram']['total_gb']} GB VRAM free."
    return text
