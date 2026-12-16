"""Reporting helpers shared by the notebook and later experiment stages."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DENOISING_FILTERS,
    ENHANCEMENT_FILTERS,
    FIGURES,
    PARAMS,
    PRIMARY_STRENGTH,
)
from src.data.prepare_dataset import load_prepared_manifest, resolve_dataset_path
from src.filters.denoising import apply_denoising
from src.filters.enhancement import apply_enhancement
from src.utils import ensure_dir, load_image_rgb, load_json


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


def _param_text(params: dict) -> str:
    short = []
    for key, value in params.items():
        if isinstance(value, float):
            short.append(f"{key}={value:.2g}")
        elif isinstance(value, (list, tuple)):
            short.append(f"{key}={list(value)}")
        else:
            short.append(f"{key}={value}")
    return ", ".join(short)


def plot_classical_examples(
    manifest: pd.DataFrame | None = None,
    scenario: str = "dark",
    max_images: int = 1,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """Render tuned classical filter outputs against input and clean target."""
    if manifest is None:
        manifest = load_prepared_manifest()
    if scenario == "dark":
        families = list(ENHANCEMENT_FILTERS)
        condition_tag = "dark"
        input_column = "dark_path"
        apply_function = apply_enhancement
        title = "Enhancement"
    elif scenario in ("noisy_only", "noisy"):
        families = list(DENOISING_FILTERS)
        condition_tag = f"noisy_only_{PRIMARY_STRENGTH}"
        input_column = f"noisy_only_{PRIMARY_STRENGTH}_path"
        apply_function = apply_denoising
        title = "Denoising"
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    rows = manifest.loc[manifest["split"] == "test"].head(max_images)
    output_dir = ensure_dir(Path(output_dir) if output_dir else FIGURES / "tuning")
    written: list[Path] = []
    for _, row in rows.iterrows():
        input_image = load_image_rgb(resolve_dataset_path(row[input_column]))
        target_image = load_image_rgb(resolve_dataset_path(row["clean_path"]))
        panels = [("Input", input_image)]
        for family in families:
            params_path = PARAMS / family / f"{condition_tag}.json"
            if not params_path.exists():
                continue
            payload = load_json(params_path)
            result = apply_function(family, input_image, payload["params"])
            panels.append((f"{family}\n{_param_text(payload['params'])}", result))
        panels.append(("Clean target", target_image))
        ncols = min(4, len(panels))
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.2 * nrows))
        axes_array = np.atleast_1d(axes).ravel()
        for axis, (panel_title, panel_image) in zip(axes_array, panels):
            axis.imshow(np.clip(panel_image, 0.0, 1.0))
            axis.set_title(panel_title, fontsize=7)
            axis.axis("off")
        for axis in axes_array[len(panels) :]:
            axis.axis("off")
        fig.suptitle(f"{title} examples: {row['image_id']}")
        fig.tight_layout()
        output_path = output_dir / f"{scenario}_{_safe_name(row['image_id'])}.png"
        fig.savefig(output_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        written.append(output_path)
    return written


def plot_stage_iv_training_curves(
    network: str,
    output_dir: str | Path | None = None,
) -> Path:
    from src.config import CHECKPOINTS, NETWORK_TYPES

    if network not in NETWORK_TYPES:
        raise ValueError(f"Unknown network: {network}")
    output_dir = ensure_dir(Path(output_dir) if output_dir else FIGURES / "stage_IV")
    folds = [fold for fold in range(5) if (CHECKPOINTS / network / f"fold_{fold}" / "history.csv").exists()]
    if not folds:
        raise FileNotFoundError(f"No training histories found for {network}")
    fig, axes = plt.subplots(1, len(folds), figsize=(3.4 * len(folds), 3.2), squeeze=False)
    for axis, fold in zip(axes.ravel(), folds):
        history = pd.read_csv(CHECKPOINTS / network / f"fold_{fold}" / "history.csv")
        axis.plot(history["epoch"], history["train_loss"], label="train", marker="o", markersize=3)
        axis.plot(history["epoch"], history["val_loss"], label="val", marker="o", markersize=3)
        axis.set_title(f"Fold {fold}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("L1 + perceptual loss")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle(f"Stage IV {network} training curves")
    fig.tight_layout()
    output_path = output_dir / f"training_curves_{network}.png"
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_stage_iv_search_results(network: str) -> Path:
    from src.config import RESULTS

    search_path = RESULTS / "stage_IV" / f"search_{network}.csv"
    if not search_path.exists():
        raise FileNotFoundError(f"Missing search results: {search_path}")
    results = pd.read_csv(search_path)
    output_dir = ensure_dir(FIGURES / "stage_IV")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].scatter(results["mean_psnr"], results["mean_lpips"], s=45, alpha=0.8)
    for _, row in results.iterrows():
        axes[0].annotate(
            str(row["candidate_name"]).split("_", 1)[0],
            (row["mean_psnr"], row["mean_lpips"]),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )
    selected = results.loc[results["is_selected"] == True]  # noqa: E712
    if len(selected):
        axes[0].scatter(
            selected["mean_psnr"],
            selected["mean_lpips"],
            s=110,
            facecolors="none",
            edgecolors="red",
            linewidths=1.5,
            label="selected",
        )
        axes[0].legend(fontsize=8)
    axes[0].set_xlabel("Mean PSNR (higher is better)")
    axes[0].set_ylabel("Mean LPIPS (lower is better)")
    axes[0].set_title("PSNR vs LPIPS on validation subset")
    axes[0].grid(alpha=0.25)
    ordered = results.sort_values("mean_rank")
    axes[1].bar(ordered["candidate_name"], ordered["mean_rank"], color="#4C72B0")
    axes[1].set_ylabel("Mean rank (lower is better)")
    axes[1].set_title("Candidate ranking")
    axes[1].tick_params(axis="x", rotation=75, labelsize=7)
    axes[1].grid(alpha=0.25, axis="y")
    fig.suptitle(f"Stage IV hyperparameter search: {network}")
    fig.tight_layout()
    output_path = output_dir / f"search_{network}.png"
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_stage_iv_validation_comparison() -> Path:
    from src.config import RESULTS

    from src.config import NETWORK_TYPES

    rows = []
    for network in NETWORK_TYPES:
        path = RESULTS / "stage_IV" / f"{network}_validation_fold0.json"
        if not path.exists():
            continue
        payload = load_json(path)
        overall = payload["metrics"]["overall"]
        rows.append(
            {
                "network": network,
                "psnr": overall["psnr_mean"],
                "ssim": overall["ssim_mean"],
                "lpips": overall["lpips_mean"],
                "n_images": overall["n_images"],
            }
        )
    if not rows:
        raise FileNotFoundError("No Stage IV validation comparison artifacts found")
    frame = pd.DataFrame(rows)
    output_dir = ensure_dir(FIGURES / "stage_IV")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for axis, metric, title in zip(
        axes,
        ("psnr", "ssim", "lpips"),
        ("PSNR (higher)", "SSIM (higher)", "LPIPS (lower)"),
    ):
        axis.bar(frame["network"], frame[metric], color="#55A868")
        axis.set_title(title)
        axis.grid(alpha=0.25, axis="y")
    fig.suptitle("Stage IV fold-0 out-of-fold validation comparison")
    fig.tight_layout()
    output_path = output_dir / "validation_fold0_comparison.png"
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def stage_iv_validation_table(scope: str = "fold0") -> pd.DataFrame:
    from src.config import RESULTS

    suffix = "validation_fold0" if scope == "fold0" else "validation_oof"
    rows = []
    for network in ("denoiser", "enhancer", "joint"):
        path = RESULTS / "stage_IV" / f"{network}_{suffix}.json"
        if not path.exists():
            continue
        payload = load_json(path)
        overall = payload["metrics"]["overall"]
        rows.append(
            {
                "network": network,
                "scope": scope,
                "psnr_mean": overall["psnr_mean"],
                "psnr_std": overall["psnr_std"],
                "ssim_mean": overall["ssim_mean"],
                "ssim_std": overall["ssim_std"],
                "lpips_mean": overall["lpips_mean"],
                "lpips_std": overall["lpips_std"],
                "n_images": overall["n_images"],
            }
        )
    return pd.DataFrame(rows)


def stage_iv_search_table(network: str) -> pd.DataFrame:
    from src.config import RESULTS

    path = RESULTS / "stage_IV" / f"search_{network}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing search results: {path}")
    return pd.read_csv(path)
