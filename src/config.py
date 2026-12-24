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
MIXED_NOISE_PROTOCOL = "mixed_noise"
MIXED_STRENGTH = "mixed"
MIXED_STRENGTHS = STRENGTHS
MIXED_PARAMS = PARAMS / "mixed"
MIXED_TUNING_RESULTS = RESULTS / "mixed" / "tuning"
MIXED_TUNING_FIGURES = FIGURES / "mixed" / "tuning"
MIXED_CHECKPOINTS = CHECKPOINTS / "mixed_noise"
MIXED_STAGE_IV_RESULTS = RESULTS / "mixed_noise" / "stage_IV"
MIXED_STAGE_IV_FIGURES = FIGURES / "mixed_noise" / "stage_IV"
MIXED_STAGE_V_RESULTS = RESULTS / "mixed_noise" / "stage_V"
MIXED_STAGE_V_FIGURES = FIGURES / "mixed_noise" / "stage_V"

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
TRAINING_BUDGET_HOURS = 16.0

NETWORK_FIXED = {
    "norm": "groupnorm",
    "activation": "silu",
    "residual": True,
}

NETWORK_SEARCH_CANDIDATES = [
    {
        "name": "c01_baseline",
        "base_channels": 32,
        "depth": 3,
        "dropout": 0.10,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c02_lr_low",
        "base_channels": 32,
        "depth": 3,
        "dropout": 0.10,
        "lr": 2e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c03_lr_high",
        "base_channels": 32,
        "depth": 3,
        "dropout": 0.10,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c04_dropout_0",
        "base_channels": 32,
        "depth": 3,
        "dropout": 0.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c05_dropout_02",
        "base_channels": 32,
        "depth": 3,
        "dropout": 0.2,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c06_perceptual_low",
        "base_channels": 32,
        "depth": 3,
        "dropout": 0.10,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.01,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c07_perceptual_high",
        "base_channels": 32,
        "depth": 3,
        "dropout": 0.10,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.10,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c08_width_24",
        "base_channels": 24,
        "depth": 3,
        "dropout": 0.10,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c09_depth_4",
        "base_channels": 32,
        "depth": 4,
        "dropout": 0.10,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "c10_small_patch_batch",
        "base_channels": 32,
        "depth": 3,
        "dropout": 0.10,
        "lr": 5e-4,
        "weight_decay": 1e-5,
        "scheduler": "plateau",
        "lambda_perceptual": 0.05,
        "patch_size": 192,
        "batch_size": 12,
    },
]

NETWORK_COMPLEX_CANDIDATES = [
    {
        "name": "n01_w40_d3",
        "base_channels": 40,
        "depth": 3,
        "dropout": 0.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "n02_w48_d3",
        "base_channels": 48,
        "depth": 3,
        "dropout": 0.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "n03_w64_d3",
        "base_channels": 64,
        "depth": 3,
        "dropout": 0.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "n04_w32_d4",
        "base_channels": 32,
        "depth": 4,
        "dropout": 0.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "n05_w40_d4",
        "base_channels": 40,
        "depth": 4,
        "dropout": 0.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "n06_w48_d4",
        "base_channels": 48,
        "depth": 4,
        "dropout": 0.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
    {
        "name": "n07_w64_d4",
        "base_channels": 64,
        "depth": 4,
        "dropout": 0.0,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "lambda_perceptual": 0.05,
        "patch_size": 256,
        "batch_size": 8,
    },
]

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
        "tuning_max_images": 48,
        "epochs": 40,
        "search_epochs": 8,
        "patches_per_epoch": 512,
        "patch_size": 256,
        "batch_size": 8,
        "base_channels": 32,
        "depth": 3,
        "val_patches": 64,
        "early_stopping_patience": 6,
        "search_budget": 10,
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
