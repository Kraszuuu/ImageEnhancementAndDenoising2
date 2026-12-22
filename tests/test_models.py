"""Stage IV model, dataset, training, and ensemble tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import get_profile
from src.models.ensemble import load_ensemble
from src.models.losses import CombinedLoss
from src.models.train import (
    PairedPatchDataset,
    _predict_image,
    fit_model,
    resolve_search_candidates,
)
from src.models.unet import build_compact_unet
from src.utils import save_image_rgb


@pytest.mark.parametrize("size", [(64, 64), (65, 67), (48, 53)])
def test_compact_unet_forward_shape_and_range(size):
    torch.manual_seed(0)
    model = build_compact_unet(
        {
            "in_channels": 3,
            "out_channels": 3,
            "base_channels": 4,
            "depth": 2,
            "dropout": 0.0,
            "residual": True,
        }
    ).eval()
    inputs = torch.rand(2, 3, size[0], size[1])
    with torch.inference_mode():
        outputs = model(inputs)
    assert outputs.shape == inputs.shape
    assert torch.isfinite(outputs).all()
    assert float(outputs.min()) >= 0.0
    assert float(outputs.max()) <= 1.0


def test_compact_unet_non_residual_output_in_range():
    model = build_compact_unet(
        {"base_channels": 4, "depth": 1, "dropout": 0.0, "residual": False}
    ).eval()
    with torch.inference_mode():
        output = model(torch.rand(1, 3, 17, 19))
    assert output.shape == (1, 3, 17, 19)
    assert float(output.min()) >= 0.0
    assert float(output.max()) <= 1.0


def test_combined_loss_l1_only_backward():
    criterion = CombinedLoss(lambda_perceptual=0.0)
    prediction = torch.rand(2, 3, 16, 16, requires_grad=True)
    target = torch.rand(2, 3, 16, 16)
    total, parts = criterion(prediction, target)
    assert torch.isfinite(total)
    assert float(parts["perceptual"]) == 0.0
    total.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def _write_pairs(tmp_path, count=4):
    rng = np.random.default_rng(4)
    rows = []
    for index in range(count):
        noisy = rng.random((40, 44, 3), dtype=np.float32)
        clean = np.clip(noisy + 0.05, 0.0, 1.0).astype(np.float32)
        noisy_path = tmp_path / f"noisy_{index}.png"
        clean_path = tmp_path / f"clean_{index}.png"
        save_image_rgb(noisy_path, noisy)
        save_image_rgb(clean_path, clean)
        rows.append(
            {
                "image_id": f"image_{index}",
                "dataset_source": "synthetic_test",
                "noisy_only_medium_path": str(noisy_path),
                "clean_path": str(clean_path),
            }
        )
    return pd.DataFrame(rows)


def test_paired_patch_dataset_is_deterministic(tmp_path):
    rows = _write_pairs(tmp_path)
    dataset = PairedPatchDataset(
        rows,
        "noisy_only_medium_path",
        patch_size=16,
        num_patches=3,
        augment=True,
        seed_key="unit-test",
    )
    dataset.set_epoch(0)
    first_input, first_target = dataset[0]
    second_input, second_target = dataset[0]
    assert first_input.shape == (3, 16, 16)
    assert first_target.shape == (3, 16, 16)
    assert torch.equal(first_input, second_input)
    assert torch.equal(first_target, second_target)
    assert float(first_input.min()) >= 0.0 and float(first_input.max()) <= 1.0


def test_search_candidates_respect_profile_budget_and_debug_overrides():
    gpu_candidates = resolve_search_candidates(get_profile("gpu_full"))
    assert len(gpu_candidates) == 10
    assert gpu_candidates[0]["base_channels"] == 32
    cpu_candidates = resolve_search_candidates(get_profile("cpu_debug"))
    assert len(cpu_candidates) == 2
    assert all(candidate["base_channels"] == 8 for candidate in cpu_candidates)
    assert all(candidate["patch_size"] == 64 for candidate in cpu_candidates)


def test_fit_model_checkpoint_resume_and_metrics(tmp_path):
    rows = _write_pairs(tmp_path)
    profile = {
        "name": "unit_test",
        "device": "cpu",
        "patches_per_epoch": 4,
        "val_patches": 2,
        "epochs": 1,
        "search_epochs": 1,
        "mixed_precision": False,
        "num_workers": 0,
        "early_stopping_patience": 1,
    }
    candidate = {
        "name": "unit_candidate",
        "base_channels": 4,
        "depth": 1,
        "dropout": 0.0,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "scheduler": "cosine",
        "lambda_perceptual": 0.0,
        "patch_size": 16,
        "batch_size": 2,
    }
    checkpoint_dir = tmp_path / "checkpoint"
    result = fit_model(
        network="denoiser",
        candidate=candidate,
        profile=profile,
        train_rows=rows,
        val_rows=rows,
        fold=0,
        stage_label="unit",
        checkpoint_dir=checkpoint_dir,
        record_training_time=False,
    )
    assert len(result["history"]) == 1
    for filename in ("best.pt", "last.pt", "config.json", "history.csv"):
        assert (checkpoint_dir / filename).exists()
    config = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    assert config["arch"]["base_channels"] == 4
    assert config["seed"] == 912600230
    saved_state = {
        key: value.detach().cpu().clone() for key, value in result["model"].state_dict().items()
    }
    resumed = fit_model(
        network="denoiser",
        candidate=candidate,
        profile=profile,
        train_rows=rows,
        val_rows=rows,
        fold=0,
        stage_label="unit",
        checkpoint_dir=checkpoint_dir,
        record_training_time=False,
    )
    assert len(resumed["history"]) == 1
    assert resumed["elapsed_train_s"] == result["elapsed_train_s"]
    for key, value in resumed["model"].state_dict().items():
        assert torch.equal(value.detach().cpu(), saved_state[key])


def test_fold_ensemble_loading_and_mean_prediction(tmp_path):
    architecture = {
        "in_channels": 3,
        "out_channels": 3,
        "base_channels": 4,
        "depth": 1,
        "dropout": 0.0,
        "residual": True,
    }
    torch.manual_seed(1)
    model = build_compact_unet(architecture)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    network_dir = tmp_path / "checkpoints" / "denoiser"
    fold_dir = network_dir / "fold_0"
    fold_dir.mkdir(parents=True)
    checkpoint_path = fold_dir / "best.pt"
    torch.save(
        {"model_state": state, "architecture": architecture, "epoch": 0},
        checkpoint_path,
    )
    ensemble_path = network_dir / "ensemble.json"
    ensemble_path.write_text(
        json.dumps(
            {
                "network": "denoiser",
                "folds": [0],
                "fold_checkpoints": ["checkpoints/denoiser/fold_0/best.pt"],
            }
        ),
        encoding="utf-8",
    )
    ensemble = load_ensemble(
        "denoiser",
        device=torch.device("cpu"),
        ensemble_path=ensemble_path,
    )
    image = np.random.default_rng(2).random((27, 31, 3), dtype=np.float32)
    ensemble_prediction = ensemble.predict(image)
    model.eval()
    single_prediction = _predict_image(model, image, torch.device("cpu"), False)
    assert ensemble_prediction.shape == image.shape
    assert ensemble_prediction.dtype == np.float32
    assert np.allclose(ensemble_prediction, single_prediction, atol=1e-6)
    assert ensemble_prediction.min() >= 0.0
    assert ensemble_prediction.max() <= 1.0
    image_two = np.random.default_rng(3).random((27, 31, 3), dtype=np.float32)
    batch_predictions = ensemble.predict_many([image, image_two], batch_size=2)
    assert np.allclose(batch_predictions[0], ensemble_prediction, atol=2e-5)
    assert np.allclose(
        batch_predictions[1], ensemble.predict(image_two), atol=2e-5
    )
