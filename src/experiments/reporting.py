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


NETWORK_COLORS = {
    "denoiser": "red",
    "enhancer": "green",
    "joint": "blue",
}


def plot_stage_iv_search_results() -> Path:
    from src.config import RESULTS

    frames = []
    for network in ("denoiser", "enhancer", "joint"):
        search_path = RESULTS / "stage_IV" / f"search_{network}.csv"
        if not search_path.exists():
            raise FileNotFoundError(f"Missing search results: {search_path}")
        frame = pd.read_csv(search_path)
        frame["network"] = network
        frames.append(frame)
    results = pd.concat(frames, ignore_index=True)
    output_dir = ensure_dir(FIGURES / "stage_IV")
    fig, axis = plt.subplots(figsize=(8.0, 5.2))
    for network in ("denoiser", "enhancer", "joint"):
        subset = results.loc[results["network"] == network]
        axis.scatter(
            subset["mean_psnr"],
            subset["mean_lpips"],
            color=NETWORK_COLORS[network],
            s=55,
            alpha=0.85,
            label=network,
        )
        for _, row in subset.iterrows():
            axis.annotate(
                str(row["candidate_name"]).split("_", 1)[0],
                (row["mean_psnr"], row["mean_lpips"]),
                fontsize=7,
                xytext=(4, 4),
                textcoords="offset points",
            )
    selected = results.loc[results["is_selected"] == True]  # noqa: E712
    if len(selected):
        axis.scatter(
            selected["mean_psnr"],
            selected["mean_lpips"],
            s=130,
            facecolors="none",
            edgecolors="black",
            linewidths=1.5,
            label="selected",
        )
    axis.set_xlabel("Mean PSNR (higher is better)")
    axis.set_ylabel("Mean LPIPS (lower is better)")
    axis.set_title("CNN hyperparameter search: PSNR vs LPIPS")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    output_path = output_dir / "search_psnr_lpips.png"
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


def stage_iv_extension_search_table(network: str) -> pd.DataFrame:
    from src.config import RESULTS

    path = RESULTS / "stage_IV" / "extension" / f"search_{network}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing extension search results: {path}")
    return pd.read_csv(path).sort_values(["mean_rank", "mean_psnr"], ascending=[True, False])


def stage_iv_extension_training_table(scope: str = "oof") -> pd.DataFrame:
    from src.config import RESULTS

    suffix = "validation_fold0" if scope == "fold0" else "validation_oof"
    stage_dir = RESULTS / "stage_IV"
    training_dir = stage_dir / "extension" / "training"
    rows = []
    for network in ("denoiser", "enhancer", "joint"):
        baseline_path = stage_dir / f"{network}_{suffix}.json"
        if not baseline_path.exists():
            continue
        baseline = load_json(baseline_path)["metrics"]["overall"]
        rows.append(
            {
                "network": network,
                "model": "c04",
                "scope": scope,
                "n_images": baseline["n_images"],
                "psnr_mean": baseline["psnr_mean"],
                "ssim_mean": baseline["ssim_mean"],
                "lpips_mean": baseline["lpips_mean"],
                "delta_psnr": 0.0,
                "delta_ssim": 0.0,
                "delta_lpips": 0.0,
            }
        )
        prefix = f"{network}_"
        suffix_text = f"_{suffix}.json"
        for path in sorted(training_dir.glob(f"{prefix}*{suffix_text}")):
            candidate = path.name[len(prefix) : -len(suffix_text)]
            metrics = load_json(path)["metrics"]["overall"]
            rows.append(
                {
                    "network": network,
                    "model": candidate,
                    "scope": scope,
                    "n_images": metrics["n_images"],
                    "psnr_mean": metrics["psnr_mean"],
                    "ssim_mean": metrics["ssim_mean"],
                    "lpips_mean": metrics["lpips_mean"],
                    "delta_psnr": metrics["psnr_mean"] - baseline["psnr_mean"],
                    "delta_ssim": metrics["ssim_mean"] - baseline["ssim_mean"],
                    "delta_lpips": metrics["lpips_mean"] - baseline["lpips_mean"],
                }
            )
    return pd.DataFrame(rows)


def plot_stage_iv_extension_search_results() -> Path:
    from src.config import RESULTS

    frames = []
    baseline_rows = []
    for network in ("denoiser", "enhancer", "joint"):
        frame = stage_iv_extension_search_table(network)
        frame["network"] = network
        frames.append(frame)
        core_path = RESULTS / "stage_IV" / f"search_{network}.csv"
        if core_path.exists():
            core = pd.read_csv(core_path)
            baseline = core.loc[core["candidate_name"] == "c04_dropout_0"]
            if len(baseline):
                row = baseline.iloc[0].to_dict()
                row["network"] = network
                baseline_rows.append(row)
    results = pd.concat(frames, ignore_index=True)
    baseline_frame = pd.DataFrame(baseline_rows)
    output_dir = ensure_dir(FIGURES / "stage_IV")
    fig, axis = plt.subplots(figsize=(8.0, 5.2))
    for network in ("denoiser", "enhancer", "joint"):
        color = NETWORK_COLORS[network]
        subset = results.loc[results["network"] == network]
        axis.scatter(
            subset["mean_psnr"],
            subset["mean_lpips"],
            color=color,
            s=55,
            alpha=0.85,
            label=network,
        )
        for _, row in subset.iterrows():
            axis.annotate(
                str(row["candidate_name"]).split("_", 1)[0],
                (row["mean_psnr"], row["mean_lpips"]),
                fontsize=7,
                xytext=(4, 4),
                textcoords="offset points",
            )
        if len(baseline_frame):
            reference = baseline_frame.loc[baseline_frame["network"] == network]
            if len(reference):
                axis.scatter(
                    reference["mean_psnr"],
                    reference["mean_lpips"],
                    color=color,
                    s=130,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.8,
                    marker="s",
                )
                for _, row in reference.iterrows():
                    axis.annotate(
                        "c04",
                        (row["mean_psnr"], row["mean_lpips"]),
                        fontsize=8,
                        xytext=(6, 6),
                        textcoords="offset points",
                    )
    selected = results.loc[results["is_selected"] == True]  # noqa: E712
    if len(selected):
        axis.scatter(
            selected["mean_psnr"],
            selected["mean_lpips"],
            s=130,
            facecolors="none",
            edgecolors="black",
            linewidths=1.5,
            label="selected",
        )
    handles, labels = axis.get_legend_handles_labels()
    handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="gray",
            markerfacecolor="none",
            linestyle="None",
            markersize=9,
            label="c04 baseline reference",
        )
    )
    labels.append("c04 baseline reference")
    axis.legend(handles=handles, labels=labels, fontsize=8)
    if len(baseline_frame):
        lines = ["c04 baseline reference (PSNR / LPIPS)"]
        for network in ("denoiser", "enhancer", "joint"):
            reference = baseline_frame.loc[baseline_frame["network"] == network]
            if len(reference):
                row = reference.iloc[0]
                lines.append(
                    f"{network}: {row['mean_psnr']:.2f} / {row['mean_lpips']:.3f}"
                )
        axis.text(
            0.5,
            0.03,
            "\n".join(lines),
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "0.6", "alpha": 0.9},
            zorder=5,
        )
    axis.set_xlabel("Mean PSNR (higher is better)")
    axis.set_ylabel("Mean LPIPS (lower is better)")
    axis.set_title("CNN extension search: PSNR vs LPIPS")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    output_path = output_dir / "extension_search_psnr_lpips.png"
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path
