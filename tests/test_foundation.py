"""Stage 0 foundation tests: config, seeding, color transforms, and IO."""

from __future__ import annotations

import numpy as np

from src.config import SEED, get_profile
from src.utils import (
    linear_to_srgb,
    load_image_rgb,
    save_image_rgb,
    seed_everything,
    srgb_to_linear,
    stable_seed,
)


def test_seed_reproducibility():
    seed_everything(SEED)
    import torch

    values_a = [torch.rand(4), np.random.rand(4)]
    seed_everything(SEED)
    values_b = [torch.rand(4), np.random.rand(4)]
    assert torch.allclose(values_a[0], values_b[0])
    assert np.allclose(values_a[1], values_b[1])


def test_stable_seed_is_deterministic_and_key_dependent():
    assert stable_seed(SEED, "image.png") == stable_seed(SEED, "image.png")
    assert stable_seed(SEED, "image.png") != stable_seed(SEED, "other.png")


def test_srgb_linear_roundtrip():
    values = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    rgb = np.repeat(values[:, None, None], 3, axis=2)
    rgb = np.repeat(rgb, 4, axis=1)
    restored = linear_to_srgb(srgb_to_linear(rgb))
    assert restored.dtype == np.float32
    assert np.allclose(restored, rgb, atol=1e-5)


def test_linear_srgb_endpoints_and_range():
    rgb = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
    linear = srgb_to_linear(rgb)
    assert np.all(linear >= 0.0) and np.all(linear <= 1.0)
    assert np.isclose(linear[0, 0, 0], 0.0)
    assert np.isclose(linear[0, 0, 2], 1.0)
    restored = linear_to_srgb(linear)
    assert np.allclose(restored, rgb, atol=1e-5)


def test_image_io_roundtrip(tmp_path):
    image = np.zeros((8, 10, 3), dtype=np.float32)
    image[..., 0] = np.linspace(0.0, 1.0, 10, dtype=np.float32)
    image[..., 1] = 0.5
    path = tmp_path / "sample.png"
    save_image_rgb(path, image)
    loaded = load_image_rgb(path)
    assert loaded.shape == image.shape
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, image, atol=1.0 / 255.0)


def test_profiles_available():
    cpu_profile = get_profile("cpu_debug")
    gpu_profile = get_profile("gpu_full")
    assert cpu_profile["device"] == "cpu"
    assert gpu_profile["epochs"] > cpu_profile["epochs"]
