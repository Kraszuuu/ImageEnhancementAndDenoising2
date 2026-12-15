"""Gaussian-Poisson noise model in linear RGB."""

from __future__ import annotations

import numpy as np

from src.config import NOISE_MODEL, SEED
from src.utils import linear_to_srgb, srgb_to_linear, stable_seed


def get_noise_params(strength: str) -> dict:
    if strength not in NOISE_MODEL["strengths"]:
        raise ValueError(f"Unknown noise strength: {strength}")
    return dict(NOISE_MODEL["strengths"][strength])


def derive_noise_seed(key: str, condition: str, strength: str, base_seed: int = SEED) -> int:
    """Derive per-image noise seed from global seed and relative image path."""
    return stable_seed(base_seed, f"noise:{condition}:{strength}:{key}")


def apply_gaussian_poisson_noise(
    image_srgb: np.ndarray,
    eta: float,
    sigma: float,
    seed: int,
) -> np.ndarray:
    """Add signal-dependent Gaussian-Poisson noise in linear RGB and return sRGB [0, 1]."""
    image_srgb = np.asarray(image_srgb, dtype=np.float32)
    if image_srgb.ndim != 3 or image_srgb.shape[2] != 3:
        raise ValueError("Expected RGB image with shape (H, W, 3)")
    linear = srgb_to_linear(image_srgb)
    rng = np.random.default_rng(seed)
    poisson = rng.poisson(np.maximum(linear * float(eta), 0.0)).astype(np.float32) / float(eta)
    read = rng.normal(0.0, float(sigma), size=linear.shape).astype(np.float32)
    noisy_linear = np.clip(poisson + read, 0.0, 1.0)
    return linear_to_srgb(noisy_linear)


def add_noise_to_image(
    image_srgb: np.ndarray,
    strength: str,
    key: str,
    condition: str,
    base_seed: int = SEED,
) -> np.ndarray:
    params = get_noise_params(strength)
    seed = derive_noise_seed(key, condition, strength, base_seed)
    return apply_gaussian_poisson_noise(image_srgb, params["eta"], params["sigma"], seed)


def calibrate_noise_strengths(
    images_srgb: list[np.ndarray],
    strengths: tuple[str, ...] | None = None,
) -> dict[str, dict[str, float]]:
    """Measure mean PSNR for each configured strength on a sample of clean images."""
    from src.metrics.metrics import psnr

    strengths = strengths or tuple(NOISE_MODEL["strengths"].keys())
    results: dict[str, dict[str, float]] = {}
    for index, strength in enumerate(strengths):
        params = get_noise_params(strength)
        values = []
        for image_index, image in enumerate(images_srgb):
            noisy = apply_gaussian_poisson_noise(
                image,
                params["eta"],
                params["sigma"],
                seed=stable_seed(SEED, f"calibration:{strength}:{image_index}"),
            )
            values.append(float(psnr(noisy, image)))
        results[strength] = {
            "eta": params["eta"],
            "sigma": params["sigma"],
            "mean_psnr_db": float(np.mean(values)),
        }
    return results
