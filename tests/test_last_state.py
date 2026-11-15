"""The Restore button's saved state (modules/last_state.py): no GPU or Gradio needed."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import last_state  # noqa: E402


def test_round_trip_with_images_and_video(tmp_path):
    store = tmp_path / "state"
    video = tmp_path / "in.mp4"
    video.write_bytes(b"mp4")
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    last_state.save({"prompt": "a fox", "seed": np.int64(7), "loras": ["a"], "w": 0.5},
                    {"input_image": image, "input_video": str(video), "end_frame_image": None}, store)

    state = last_state.load(store)
    assert state["values"] == {"prompt": "a fox", "seed": 7, "loras": ["a"], "w": 0.5}
    assert np.array_equal(last_state.load_image(last_state.media_path(state, "input_image", store)), image)
    assert Path(last_state.media_path(state, "input_video", store)).read_bytes() == b"mp4"
    assert last_state.media_path(state, "end_frame_image", store) is None


def test_saving_again_replaces_the_old_files(tmp_path):
    store = tmp_path / "state"
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    last_state.save({"a": 1}, {"input_image": img}, store)
    last_state.save({"a": 2}, {"input_image": img + 1}, store)
    assert last_state.load(store)["values"] == {"a": 2}
    assert len(list(store.glob("input_image_*.png"))) == 1


def test_missing_or_broken_state(tmp_path):
    assert last_state.load(tmp_path) is None
    (tmp_path / last_state.STATE_FILE).write_text("{not json")
    assert last_state.load(tmp_path) is None
    (tmp_path / last_state.STATE_FILE).write_text('{"values": {}, "media": {"input_image": "gone.png"}}')
    assert last_state.load(tmp_path)["media"] == {"input_image": None}
