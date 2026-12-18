"""Unloading the models (POST /api/unload), with the real queue and fake models."""

import sys
import threading
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from test_api import FakeToolbox, fake_worker  # sets up the environment for modules.*

from modules import model_unload
from modules.activity import BusyError, gpu_activity, uses_models
from modules.api import create_api
from modules.settings import Settings
from modules.video_queue import VideoJobQueue


class FakeModel:
    def __init__(self, on_gpu):
        self.on_gpu = on_gpu

    def parameters(self):
        return [types.SimpleNamespace(is_cuda=self.on_gpu)]


class FakeGenerator:
    def __init__(self):
        self.transformer = FakeModel(True)

    def get_model_name(self):
        return "Original"

    def unload_loras(self):
        pass


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the queue writes queue.json to the working directory
    memory = types.ModuleType("diffusers_helper.memory")
    memory.gpu_complete_modules, memory.moved = [], []

    def unload_complete_models(*models):
        for model in memory.gpu_complete_modules + list(models):
            model.on_gpu = False
            memory.moved.append(model)
        memory.gpu_complete_modules.clear()

    memory.unload_complete_models = unload_complete_models
    monkeypatch.setitem(sys.modules, "diffusers_helper.memory", memory)
    for name in ("modules.llm_enhancer", "modules.llm_captioner", "modules.toolbox_app"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    s = types.SimpleNamespace(
        job_queue=VideoJobQueue(), current_generator=FakeGenerator(), memory=memory,
        text_encoder=FakeModel(False), text_encoder_2=FakeModel(True), image_encoder=FakeModel(False), vae=FakeModel(True))
    memory.gpu_complete_modules[:] = [s.vae, s.current_generator.transformer]
    return s


@pytest.fixture()
def client(studio, tmp_path):
    api = create_api(studio.job_queue, None, Settings(), [], toolbox=FakeToolbox(tmp_path),
                     unload_models=lambda wait=False, also_busy=lambda: False: model_unload.unload_models(studio, wait, also_busy))
    app = FastAPI()
    app.mount("/api", api)
    client = TestClient(app)
    client.tools = api.state.tools
    return client


def test_unload_drops_the_transformer_and_moves_the_rest_to_ram(studio):
    generator, transformer = studio.current_generator, studio.current_generator.transformer
    assert model_unload.unload_models(studio)["unloaded"] == ["Original", "text encoder 2", "VAE"]
    assert studio.current_generator is None and generator.transformer is None
    assert transformer not in studio.memory.moved  # dropped, not copied to RAM
    assert not studio.vae.on_gpu and not studio.memory.gpu_complete_modules
    assert model_unload.unload_models(studio)["unloaded"] == []


def test_unload_covers_the_helper_models(studio, monkeypatch):
    helpers = {}
    for name, unload in (("llm_enhancer", "unload_enhancing_model"), ("llm_captioner", "unload_captioning_model")):
        helpers[name] = module = types.ModuleType(name)
        module.model = object()
        setattr(module, unload, lambda module=module: setattr(module, "model", None))
        monkeypatch.setitem(sys.modules, f"modules.{name}", module)
    upscaler = types.SimpleNamespace(upsamplers={"RealESRGAN_x2plus": {}}, face_enhancer=object())
    upscaler.unload_all_models = upscaler.upsamplers.clear
    rife = types.SimpleNamespace(rife_model=object())
    rife.unload_model = lambda: setattr(rife, "rife_model", None)
    toolbox = types.ModuleType("toolbox_app")
    toolbox.tb_processor = types.SimpleNamespace(esrgan_upscaler=upscaler, rife_handler=rife)
    monkeypatch.setitem(sys.modules, "modules.toolbox_app", toolbox)
    names = model_unload.unload_models(studio)["unloaded"]
    assert names[3:] == ["prompt enhancer", "captioner", "RealESRGAN_x2plus", "GFPGAN", "RIFE"]
    assert helpers["llm_enhancer"].model is helpers["llm_captioner"].model is rife.rife_model is None and not upscaler.upsamplers


def test_api_unload_waits_for_the_whole_queue(studio, client, tmp_path):
    release, seen = threading.Event(), []

    def worker(job_stream=None, **params):
        assert release.wait(10)
        seen.append(studio.current_generator is not None)
        fake_worker(job_stream=job_stream, **params)

    studio.job_queue.set_worker_function(worker)
    for _ in range(2):
        studio.job_queue.add_job({"model_type": "Original", "input_image": None, "prompt_text": "x", "seed": 1, "output_dir": str(tmp_path)})
    response = client.post("/api/unload")
    assert response.status_code == 409 and "in use" in response.json()["detail"]
    results = []
    waiter = threading.Thread(target=lambda: results.append(client.post("/api/unload", params={"wait": True}).json()))
    waiter.start()
    waiter.join(0.3)
    assert waiter.is_alive() and studio.current_generator is not None
    release.set()
    waiter.join(20)
    assert results and results[0]["unloaded"][0] == "Original" and seen == [True, True]


def test_unload_is_refused_while_a_helper_or_the_toolbox_runs(studio, client):
    started, release = threading.Event(), threading.Event()

    @uses_models
    def enhance():
        started.set()
        release.wait(10)

    thread = threading.Thread(target=enhance)
    thread.start()
    assert started.wait(10)
    with pytest.raises(BusyError):
        model_unload.unload_models(studio)
    release.set()
    thread.join(10)

    release.clear()
    job = client.tools.submit("upscale", {}, lambda progress: release.wait(10))
    assert client.post("/api/unload").status_code == 409
    release.set()
    job.done_event.wait(10)
    assert client.post("/api/unload").status_code == 200


def test_a_crashed_worker_does_not_block_unloading(studio):
    from modules.video_queue import _run_and_release

    def crash():
        raise ValueError("boom")

    with pytest.raises(ValueError):
        _run_and_release(crash)
    with gpu_activity.idle(wait=False):
        pass


def test_describe():
    assert model_unload.describe({"unloaded": [], "vram": None}) == "No models were loaded."
    text = model_unload.describe({"unloaded": ["F1", "VAE"], "vram": {"free_gb": 14.5, "total_gb": 16.0}})
    assert text == "Unloaded F1, VAE. 14.5 of 16.0 GB VRAM free."
