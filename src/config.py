"""Project configuration and shared constants."""

from __future__ import annotations

from pathlib import Path

SEED = 912600230
PROJECT_NAME = "Deep Learning-Based Low-Light Image Enhancement and Denoising"
AUTHOR = "Kacper Kurp"

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "rawData"
OUTPUTS = ROOT / "outputs"
DATASETS = OUTPUTS / "datasets"
PARAMS = OUTPUTS / "params"
CHECKPOINTS = OUTPUTS / "checkpoints"
RESULTS = OUTPUTS / "results"
FIGURES = OUTPUTS / "figures"

RAW_DATASET_DIRS = {
    "LOLv1": RAW_DATA / "LOLv1",
    "LOLv2_Real": RAW_DATA / "LOLv2" / "Real_captured",
    "LOLv2_Synthetic": RAW_DATA / "LOLv2" / "Synthetic",
}

SPLITS = ("train", "test")
SPLIT_DIRS = {"train": "Train", "test": "Test"}

CONDITIONS = ("dark", "noisy_only", "dark_noisy")
STRENGTHS = ("low", "medium", "high")
PRIMARY_STRENGTH = "medium"

NOISE_MODEL = {
    "space": "linear_rgb",
    "formula": "y = Poisson(x * eta) / eta + Normal(0, sigma^2), clipped to [0, 1]",
    "strengths": {
        "low": {"eta": 100.0, "sigma": 0.005},
        "medium": {"eta": 30.0, "sigma": 0.012},
        "high": {"eta": 10.0, "sigma": 0.022},
    },
    "calibration_note": (
        "eta/sigma calibrated on a 10-image sample of LOLv2 Real_captured Test "
        "to give distinct linear-space Gaussian-Poisson degradation levels; "
        "medium is the primary experimental condition."
    ),
}

ENHANCEMENT_FILTERS = ("gamma", "histeq", "clahe", "retinex", "lime", "msrcr")
DENOISING_FILTERS = ("gaussian", "median", "bilateral", "nlm", "bm3d")

NETWORK_TYPES = ("denoiser", "enhancer", "joint")
NETWORK_INPUT_CONDITION = {
    "denoiser": "noisy_only",
    "enhancer": "dark",
    "joint": "dark_noisy",
}

NUM_FOLDS = 5

PROFILES = {
    "cpu_debug": {
        "device": "cpu",
        "max_train_images": 24,
        "max_val_images": 8,
        "max_test_images": 8,
        "tuning_max_images": 8,
        "epochs": 3,
        "search_epochs": 2,
        "patches_per_epoch": 16,
        "patch_size": 64,
        "batch_size": 4,
        "base_channels": 8,
        "depth": 2,
        "val_patches": 8,
        "early_stopping_patience": 2,
        "search_budget": 2,
        "num_workers": 0,
        "mixed_precision": False,
    },
    "gpu_full": {
        "device": "auto",
        "max_train_images": None,
        "max_val_images": None,
        "max_test_images": None,
        "tuning_max_images": None,
        "epochs": 40,
        "search_epochs": 8,
        "patches_per_epoch": 512,
        "patch_size": 256,
        "batch_size": 8,
        "base_channels": 32,
        "depth": 3,
        "val_patches": 64,
        "early_stopping_patience": 6,
        "search_budget": 4,
        "num_workers": 0,
        "mixed_precision": True,
    },
}


def get_profile(name: str | None = None) -> dict:
    """Return a copy of a compute profile; choose gpu_full when CUDA is available."""
    if name is None:
        import torch

        name = "gpu_full" if torch.cuda.is_available() else "cpu_debug"
    if name not in PROFILES:
        raise ValueError(f"Unknown profile: {name}")
    return {"name": name, **PROFILES[name]}


DESCRIPTIONS = {
    "gamma": "Gamma correction brightening",
    "histeq": "Global luminance histogram equalization",
    "clahe": "Contrast-limited adaptive histogram equalization",
    "retinex": "Multi-scale Retinex",
    "lime": "Low-light image enhancement via illumination map refinement",
    "msrcr": "Multi-scale Retinex with color restoration",
    "gaussian": "Gaussian smoothing denoiser",
    "median": "Median denoiser",
    "bilateral": "Bilateral edge-preserving denoiser",
    "nlm": "Non-local means denoiser",
    "bm3d": "Block-matching and 3D filtering denoiser",
}
