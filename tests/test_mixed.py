"""Mixed-noise protocol tests for classical tuning and network training."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from src.config import (
    MIXED_CHECKPOINTS,
    MIXED_NOISE_PROTOCOL,
    MIXED_PARAMS,
    MIXED_STAGE_IV_RESULTS,
    MIXED_TUNING_RESULTS,
    STRENGTHS,
)
from src.experiments.scenarios import (
    _mixed_pipeline_params_path,
    _mixed_pipeline_tuning_config,
)
from src.filters.tuning import (
    _evaluate_predictor_mixed,
    _mixed_params_path,
    _mixed_tuning_config,
)
from src.models.train import (
    STAGE_DIR,
    PairedPatchDataset,
    _checkpoint_root,
    _extension_checkpoints,
    _extension_training_dir,
    _run_core_config,
    _stage_dir,
    evaluate_rows,
    fit_model,
    resolve_network_input_columns,
    summarize_metric_frame,
)
from src.models.unet import build_compact_unet
from src.utils import save_image_rgb


def _write_strength_pairs(tmp_path, count=2):
    rng = np.random.default_rng(7)
    rows = []
    for index in range(count):
        clean = rng.random((24, 24, 3), dtype=np.float32)
        clean_path = tmp_path / f"clean_{index}.png"
        save_image_rgb(clean_path, clean)
        row = {
            "image_id": f"image_{index}",
            "dataset_source": "synthetic_test",
            "clean_path": str(clean_path),
            "fold": 0,
        }
        for strength in STRENGTHS:
            noisy = np.clip(clean + 0.03, 0.0, 1.0).astype(np.float32)
            noisy_path = tmp_path / f"noisy_{strength}_{index}.png"
            save_image_rgb(noisy_path, noisy)
            row[f"noisy_only_{strength}_path"] = str(noisy_path)
        rows.append(row)
    return pd.DataFrame(rows)


def test_resolve_network_input_columns_separates_protocols():
    assert resolve_network_input_columns("denoiser", "medium") == [
        "noisy_only_medium_path"
    ]
    assert resolve_network_input_columns("denoiser", MIXED_NOISE_PROTOCOL) == [
        f"noisy_only_{strength}_path" for strength in STRENGTHS
    ]
    assert resolve_network_input_columns("joint", MIXED_NOISE_PROTOCOL) == [
        f"dark_noisy_{strength}_path" for strength in STRENGTHS
    ]
    assert resolve_network_input_columns("enhancer", MIXED_NOISE_PROTOCOL) == [
        "dark_path"
    ]


def test_mixed_patch_dataset_is_deterministic_and_balanced(tmp_path):
    row = {
        "image_id": "image_0",
        "dataset_source": "synthetic_test",
        "clean_path": "",
    }
    for strength, value in zip(STRENGTHS, (0.0, 0.5, 1.0)):
        image = np.full((16, 16, 3), value, dtype=np.float32)
        input_path = tmp_path / f"input_{strength}.png"
        save_image_rgb(input_path, image)
        row[f"noisy_only_{strength}_path"] = str(input_path)
    row["clean_path"] = row["noisy_only_low_path"]
    frame = pd.DataFrame([row])
    columns = [f"noisy_only_{strength}_path" for strength in STRENGTHS]
    dataset = PairedPatchDataset(
        frame,
        columns,
        patch_size=8,
        num_patches=9,
        augment=False,
        seed_key="mixed-balance",
    )
    dataset.set_epoch(0)
    means = [float(dataset[index][0].mean()) for index in range(9)]
    assert sum(mean < 0.25 for mean in means) == 3
    assert sum(0.25 <= mean < 0.75 for mean in means) == 3
    assert sum(mean >= 0.75 for mean in means) == 3
    repeated = [float(dataset[index][0].mean()) for index in range(9)]
    assert means == repeated
    dataset.set_epoch(1)
    shifted = [float(dataset[index][0].mean()) for index in range(9)]
    assert shifted != means


def test_mixed_validation_aggregation_is_equal_weight_per_image():
    frame = pd.DataFrame(
        [
            {
                "image_id": "a",
                "dataset_source": "synthetic",
                "noise_strength": strength,
                "psnr": psnr_value,
                "ssim": ssim_value,
                "lpips": lpips_value,
            }
            for strength, (psnr_value, ssim_value, lpips_value) in zip(
                STRENGTHS,
                ((10.0, 0.2, 0.4), (20.0, 0.5, 0.2), (30.0, 0.8, 0.1)),
            )
        ]
        + [
            {
                "image_id": "b",
                "dataset_source": "synthetic",
                "noise_strength": strength,
                "psnr": psnr_value,
                "ssim": ssim_value,
                "lpips": lpips_value,
            }
            for strength, (psnr_value, ssim_value, lpips_value) in zip(
                STRENGTHS,
                ((20.0, 0.4, 0.3), (40.0, 0.7, 0.1), (60.0, 1.0, 0.0)),
            )
        ]
    )
    summary = summarize_metric_frame(frame)
    assert summary["overall"]["n_images"] == 2
    assert np.isclose(summary["overall"]["psnr_mean"], 30.0)
    assert np.isclose(summary["overall"]["ssim_mean"], 0.6)
    assert set(summary["by_noise_strength"]) == set(STRENGTHS)
    assert summary["by_noise_strength"]["low"]["n_images"] == 2
    assert summary["worst_strength"]["psnr_strength"] == "low"
    assert np.isclose(summary["worst_strength"]["psnr_mean"], 15.0)
    assert summary["worst_strength"]["lpips_strength"] == "low"


def test_mixed_tuning_metric_record_and_paths(tmp_path):
    pairs_by_strength = {}
    for strength, offset in zip(STRENGTHS, (0.02, 0.1, 0.2)):
        rng = np.random.default_rng(10)
        target = rng.random((64, 64, 3), dtype=np.float32)
        input_image = np.clip(target + offset, 0.0, 1.0).astype(np.float32)
        pairs_by_strength[strength] = [
            {"input": input_image, "target": target},
            {"input": input_image, "target": target},
        ]
    record = _evaluate_predictor_mixed(
        pairs_by_strength,
        lambda image: image,
        torch.device("cpu"),
        "identity",
        {},
    )
    assert record["n_images"] == 2
    per_strength = json.loads(record["per_strength_json"])
    assert set(per_strength) == set(STRENGTHS)
    expected_psnr = np.mean([per_strength[s]["psnr_mean"] for s in STRENGTHS])
    assert np.isclose(record["mean_psnr"], expected_psnr)
    assert record["worst_psnr_strength"] == "high"
    assert _mixed_params_path("gamma", "dark") == MIXED_PARAMS / "gamma" / "dark.json"
    assert _mixed_params_path("gamma", "dark").is_relative_to(MIXED_PARAMS)
    assert _mixed_pipeline_params_path("gamma_then_bm3d") == (
        MIXED_PARAMS / "pipelines" / "gamma_then_bm3d" / "dark_noisy_mixed.json"
    )
    assert _mixed_tuning_config(
        {"name": "unit", "tuning_max_images": None}, ["a"]
    )["protocol"] == MIXED_NOISE_PROTOCOL
    assert _mixed_pipeline_tuning_config(
        {"name": "unit"}, ["a"]
    )["protocol"] == MIXED_NOISE_PROTOCOL
    assert MIXED_TUNING_RESULTS.name == "tuning"


def test_mixed_network_config_and_artifact_isolation(tmp_path):
    rows = _write_strength_pairs(tmp_path, count=1)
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
    medium_core = _run_core_config(
        "denoiser", candidate, profile, 0, "unit", 1, 1
    )
    mixed_core = _run_core_config(
        "denoiser",
        candidate,
        profile,
        0,
        "unit",
        1,
        1,
        noise_protocol=MIXED_NOISE_PROTOCOL,
    )
    assert "noise_protocol" not in medium_core
    assert mixed_core["noise_protocol"] == MIXED_NOISE_PROTOCOL
    assert mixed_core["noise_strengths"] == list(STRENGTHS)
    assert mixed_core["input_columns"] == [
        f"noisy_only_{strength}_path" for strength in STRENGTHS
    ]
    assert medium_core != mixed_core
    assert _stage_dir("medium") == STAGE_DIR
    assert _stage_dir(MIXED_NOISE_PROTOCOL) == MIXED_STAGE_IV_RESULTS
    assert _checkpoint_root("medium", "denoiser").parent.name == "checkpoints"
    assert _checkpoint_root(MIXED_NOISE_PROTOCOL, "denoiser") == (
        MIXED_CHECKPOINTS / "denoiser"
    )
    assert _extension_training_dir(MIXED_NOISE_PROTOCOL) == (
        MIXED_STAGE_IV_RESULTS / "extension" / "training"
    )
    assert _extension_checkpoints(MIXED_NOISE_PROTOCOL) == (
        MIXED_CHECKPOINTS / "stage_IV_extension"
    )

    checkpoint_dir = tmp_path / "mixed_checkpoint"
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
        noise_protocol=MIXED_NOISE_PROTOCOL,
    )
    assert len(result["history"]) == 1
    saved_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    assert saved_config["noise_protocol"] == MIXED_NOISE_PROTOCOL
    assert saved_config["noise_strengths"] == list(STRENGTHS)
    assert saved_config["sampling"] == "balanced_deterministic_cycle_per_image_epoch"


def test_evaluate_rows_mixed_reports_all_strengths(tmp_path):
    rows = _write_strength_pairs(tmp_path, count=2)
    model = build_compact_unet(
        {
            "in_channels": 3,
            "out_channels": 3,
            "base_channels": 4,
            "depth": 1,
            "dropout": 0.0,
            "residual": True,
        }
    ).eval()
    profile = {"mixed_precision": False}
    frame, summary = evaluate_rows(
        model,
        "denoiser",
        rows,
        torch.device("cpu"),
        profile,
        method="unit",
        noise_protocol=MIXED_NOISE_PROTOCOL,
    )
    assert len(frame) == 6
    assert set(frame["noise_strength"]) == set(STRENGTHS)
    assert summary["overall"]["n_images"] == 2
    assert set(summary["by_noise_strength"]) == set(STRENGTHS)
    assert "worst_strength" in summary
    medium_frame, medium_summary = evaluate_rows(
        model,
        "denoiser",
        rows,
        torch.device("cpu"),
        profile,
        method="unit",
        noise_protocol="medium",
    )
    assert len(medium_frame) == 2
    assert "noise_strength" not in medium_frame.columns
    assert "by_noise_strength" not in medium_summary
