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
    MIXED_NOISE_PROTOCOL,
    MIXED_STAGE_IV_FIGURES,
    MIXED_STAGE_IV_RESULTS,
    MIXED_STAGE_V_FIGURES,
    MIXED_STAGE_V_RESULTS,
    MIXED_TUNING_FIGURES,
    MIXED_TUNING_RESULTS,
    PARAMS,
    PRIMARY_STRENGTH,
    STRENGTHS,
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

STAGE_V_SCENARIO_ORDER = (
    "V1_brightening_only",
    "V2_denoising_only",
    "V3_brighten_then_denoise",
    "V4_denoise_then_brighten",
)
STAGE_V_ROBUSTNESS_SCENARIO_ORDER = (
    "V2_denoising_only",
    "V3_brighten_then_denoise",
    "V4_denoise_then_brighten",
)
STAGE_V_ROBUSTNESS_ORDER = (*STRENGTHS, "mixed")
STAGE_V_ROBUSTNESS_LABELS = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "mixed": "Mixed",
}


def _is_mixed_stage_v(noise_protocol: str | None) -> bool:
    return noise_protocol == MIXED_NOISE_PROTOCOL


def _stage_v_results_dir(noise_protocol: str | None = None) -> Path:
    from src.config import RESULTS

    return MIXED_STAGE_V_RESULTS if _is_mixed_stage_v(noise_protocol) else RESULTS / "stage_V"


def _stage_v_figures_dir(noise_protocol: str | None = None) -> Path:
    return MIXED_STAGE_V_FIGURES if _is_mixed_stage_v(noise_protocol) else FIGURES / "stage_V"


def _stage_v_paths(noise_protocol: str | None = None):
    return _stage_v_results_dir(noise_protocol), _stage_v_figures_dir(noise_protocol)


def stage_v_display_table(
    scenario_id: str,
    dataset_source: str = "overall",
    noise_protocol: str | None = None,
) -> pd.DataFrame:
    """Return formatted Stage V metrics for one scenario and dataset source."""
    path = _stage_v_results_dir(noise_protocol) / f"{scenario_id}_aggregate.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V aggregate results: {path}")
    frame = pd.read_csv(path)
    subset = frame.loc[frame["dataset_source"] == dataset_source].copy()
    subset = subset.sort_values("method_order")
    rows = []
    for _, row in subset.iterrows():
        rows.append(
            {
                "Method": row["method_label"],
                "Group": row["group"],
                "PSNR": f"{row['psnr_mean']:.3f} +- {row['psnr_std']:.3f}",
                "SSIM": f"{row['ssim_mean']:.4f} +- {row['ssim_std']:.4f}",
                "LPIPS": f"{row['lpips_mean']:.4f} +- {row['lpips_std']:.4f}",
                "Inference ms": f"{row['inference_ms']:.2f}",
                "Images": int(row["n_images"]),
            }
        )
    return pd.DataFrame(rows)


def stage_v_source_table(
    scenario_id: str,
    metric: str = "psnr",
    formatted: bool = True,
    noise_protocol: str | None = None,
) -> pd.DataFrame:
    """Return per-dataset-source Stage V metrics in method-by-source form."""
    if metric not in ("psnr", "ssim", "lpips"):
        raise ValueError(f"Unknown metric: {metric}")
    path = _stage_v_results_dir(noise_protocol) / f"{scenario_id}_aggregate.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V aggregate results: {path}")
    frame = pd.read_csv(path)
    source_order = ["overall", "LOLv1", "LOLv2_Real", "LOLv2_Synthetic"]
    sources = [source for source in source_order if source in frame["dataset_source"].unique()]
    pivot_mean = frame.pivot(index="method_label", columns="dataset_source", values=f"{metric}_mean")
    pivot_std = frame.pivot(index="method_label", columns="dataset_source", values=f"{metric}_std")
    method_order = (
        frame.drop_duplicates("method_label").sort_values("method_order")["method_label"].tolist()
    )
    pivot_mean = pivot_mean.reindex(index=method_order, columns=sources)
    pivot_std = pivot_std.reindex(index=method_order, columns=sources)
    if formatted:
        decimals = 4 if metric == "ssim" else 3
        result = pd.DataFrame(index=method_order)
        for source in sources:
            result[source] = [
                f"{pivot_mean.loc[method, source]:.{decimals}f} +- {pivot_std.loc[method, source]:.{decimals}f}"
                for method in method_order
            ]
        result.index.name = "Method"
        result.columns = [
            "Overall" if source == "overall" else source for source in result.columns
        ]
        return result.reset_index()
    result = pivot_mean.reset_index()
    result.columns = [
        "Method" if col == "method_label" else ("Overall" if col == "overall" else col)
        for col in result.columns
    ]
    return result


def stage_v_pipeline_selection_table(noise_protocol: str | None = None) -> pd.DataFrame:
    """Return selected V.3 and V.4 pipeline parameters from validation tuning."""
    from src.utils import load_json

    path = (
        MIXED_TUNING_RESULTS / "pipeline_tuning_summary.json"
        if _is_mixed_stage_v(noise_protocol)
        else _stage_v_results_dir(noise_protocol) / "pipeline_tuning_summary.json"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V pipeline tuning summary: {path}")
    summary = load_json(path)
    rows = []
    for record in summary.get("selected_pipelines", []):
        steps = record["steps"]
        first = steps[0]
        second = steps[1]
        rows.append(
            {
                "Pipeline": f"{first['filter']} then {second['filter']} ({record['order']})",
                "First params": _param_text(first["params"]),
                "Second params": _param_text(second["params"]),
                "PSNR": f"{record['psnr_mean']:.3f}",
                "SSIM": f"{record['ssim_mean']:.4f}",
                "LPIPS": f"{record['lpips_mean']:.4f}",
            }
        )
    return pd.DataFrame(rows)


def stage_v_overall_table(noise_protocol: str | None = None) -> pd.DataFrame:
    """Return formatted cross-scenario overall metrics table."""
    path = _stage_v_results_dir(noise_protocol) / "all_methods_overall.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V overall results: {path}")
    frame = pd.read_csv(path)
    scenario_order = {scenario: index for index, scenario in enumerate(STAGE_V_SCENARIO_ORDER)}
    frame["_scenario_order"] = frame["scenario"].map(scenario_order)
    frame = frame.sort_values(["_scenario_order", "method_order"])
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "Scenario": row["scenario"],
                "Method": row["method_label"],
                "Group": row["group"],
                "PSNR": f"{row['psnr_mean']:.3f} +- {row['psnr_std']:.3f}",
                "SSIM": f"{row['ssim_mean']:.4f} +- {row['ssim_std']:.4f}",
                "LPIPS": f"{row['lpips_mean']:.4f} +- {row['lpips_std']:.4f}",
                "Inference ms": f"{row['inference_ms']:.2f}",
            }
        )
    return pd.DataFrame(rows)


def _stage_v_robustness_frame(
    scenario_id: str,
    noise_protocol: str | None = None,
) -> pd.DataFrame:
    path = _stage_v_results_dir(noise_protocol) / f"{scenario_id}_robustness_aggregate.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V robustness results: {path}")
    return pd.read_csv(path)


def stage_v_robustness_metric_table(
    scenario_id: str,
    metric: str = "psnr",
    dataset_source: str = "overall",
    formatted: bool = True,
    noise_protocol: str | None = None,
) -> pd.DataFrame:
    """Return method-by-strength Stage V robustness table for one metric."""
    if metric not in ("psnr", "ssim", "lpips"):
        raise ValueError(f"Unknown metric: {metric}")
    frame = _stage_v_robustness_frame(scenario_id, noise_protocol)
    subset = frame.loc[frame["dataset_source"] == dataset_source].copy()
    if subset.empty:
        raise ValueError(
            f"No Stage V robustness rows for {scenario_id}/{dataset_source}"
        )
    method_order = (
        subset.drop_duplicates("method_label")
        .sort_values("method_order")["method_label"]
        .tolist()
    )
    strengths = [
        strength
        for strength in STAGE_V_ROBUSTNESS_ORDER
        if strength in subset["noise_strength"].unique()
    ]
    pivot_mean = subset.pivot(
        index="method_label", columns="noise_strength", values=f"{metric}_mean"
    )
    pivot_std = subset.pivot(
        index="method_label", columns="noise_strength", values=f"{metric}_std"
    )
    pivot_mean = pivot_mean.reindex(index=method_order, columns=strengths)
    pivot_std = pivot_std.reindex(index=method_order, columns=strengths)
    if not formatted:
        result = pivot_mean.reset_index()
        result.columns = [
            "Method"
            if col == "method_label"
            else STAGE_V_ROBUSTNESS_LABELS.get(col, col)
            for col in result.columns
        ]
        return result
    decimals = 4 if metric == "ssim" else 3
    rows = []
    for method in method_order:
        row = {"Method": method}
        for strength in strengths:
            label = STAGE_V_ROBUSTNESS_LABELS.get(strength, strength)
            row[label] = (
                f"{pivot_mean.loc[method, strength]:.{decimals}f} +- "
                f"{pivot_std.loc[method, strength]:.{decimals}f}"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def stage_v_robustness_worst_table(
    scenario_id: str,
    dataset_source: str = "overall",
    noise_protocol: str | None = None,
) -> pd.DataFrame:
    """Return formatted worst-strength metrics for each Stage V robustness method."""
    path = _stage_v_results_dir(noise_protocol) / f"{scenario_id}_robustness_worst.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V robustness worst results: {path}")
    frame = pd.read_csv(path)
    subset = frame.loc[frame["dataset_source"] == dataset_source].copy()
    subset = subset.sort_values("method_order")
    rows = []
    for _, row in subset.iterrows():
        rows.append(
            {
                "Method": row["method_label"],
                "Group": row["group"],
                "Worst PSNR": f"{row['worst_psnr_mean']:.3f} ({row['worst_psnr_strength']})",
                "Worst SSIM": f"{row['worst_ssim_mean']:.4f} ({row['worst_ssim_strength']})",
                "Worst LPIPS": f"{row['worst_lpips_mean']:.4f} ({row['worst_lpips_strength']})",
            }
        )
    return pd.DataFrame(rows)


def stage_v_robustness_overall_table(
    dataset_source: str = "overall",
    noise_strength: str = "mixed",
    noise_protocol: str | None = None,
) -> pd.DataFrame:
    """Return formatted cross-scenario Stage V robustness metrics table."""
    path = _stage_v_results_dir(noise_protocol) / "all_methods_robustness.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V robustness overall results: {path}")
    frame = pd.read_csv(path)
    subset = frame.loc[
        (frame["dataset_source"] == dataset_source)
        & (frame["noise_strength"] == noise_strength)
    ].copy()
    scenario_order = {
        scenario: index for index, scenario in enumerate(STAGE_V_ROBUSTNESS_SCENARIO_ORDER)
    }
    subset["_scenario_order"] = subset["scenario"].map(scenario_order)
    subset = subset.sort_values(["_scenario_order", "method_order"])
    rows = []
    for _, row in subset.iterrows():
        rows.append(
            {
                "Scenario": row["scenario"],
                "Method": row["method_label"],
                "Group": row["group"],
                "Noise": row["noise_strength"],
                "PSNR": f"{row['psnr_mean']:.3f} +- {row['psnr_std']:.3f}",
                "SSIM": f"{row['ssim_mean']:.4f} +- {row['ssim_std']:.4f}",
                "LPIPS": f"{row['lpips_mean']:.4f} +- {row['lpips_std']:.4f}",
                "Inference ms": f"{row['inference_ms']:.2f}",
            }
        )
    return pd.DataFrame(rows)


def plot_stage_v_metrics(
    scenario_id: str,
    noise_protocol: str | None = None,
) -> Path:
    """Plot overall PSNR vs LPIPS scatter for one Stage V scenario."""
    path = _stage_v_results_dir(noise_protocol) / f"{scenario_id}_aggregate.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V aggregate results: {path}")
    frame = pd.read_csv(path)
    overall = frame.loc[frame["dataset_source"] == "overall"].sort_values("method_order")
    output_dir = ensure_dir(_stage_v_figures_dir(noise_protocol))
    group_colors = {
        "classical": "#4C72B0",
        "pipeline": "#DD8452",
        "network": "#55A868",
    }
    fig, axis = plt.subplots(figsize=(9.0, 5.8))
    for group, color in group_colors.items():
        subset = overall.loc[overall["group"] == group]
        if subset.empty:
            continue
        axis.scatter(
            subset["psnr_mean"],
            subset["lpips_mean"],
            color=color,
            s=60,
            alpha=0.9,
            label=group,
        )
    for _, row in overall.iterrows():
        axis.annotate(
            str(row["short_label"]),
            (row["psnr_mean"], row["lpips_mean"]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )
    axis.set_xlabel("Mean PSNR (higher is better)")
    axis.set_ylabel("Mean LPIPS (lower is better)")
    axis.set_title(f"Stage V {scenario_id}: overall PSNR vs LPIPS")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    output_path = output_dir / f"{scenario_id}_psnr_lpips.png"
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_stage_v_qualitative(
    scenario_id: str,
    noise_protocol: str | None = None,
) -> Path:
    """Plot a three-source qualitative comparison grid for one Stage V scenario."""
    from src.experiments.scenarios import (
        SCENARIO_DEFINITIONS,
        build_scenario_methods,
        _load_test_rows,
    )
    from src.utils import load_image_rgb

    summary_path = _stage_v_results_dir(noise_protocol) / f"{scenario_id}.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing Stage V scenario summary: {summary_path}")
    summary = load_json(summary_path)
    selected_ids = set(
        _qualitative_method_ids(scenario_id, per_group=2, noise_protocol=noise_protocol)
    )
    methods = [
        method
        for method in build_scenario_methods(
            scenario_id, noise_protocol=noise_protocol
        )
        if method["method"] in selected_ids
    ]
    manifest = load_prepared_manifest()
    test_rows = _load_test_rows(manifest)
    sample_rows = []
    for source in sorted(test_rows["dataset_source"].unique().tolist()):
        subset = test_rows.loc[test_rows["dataset_source"] == source]
        if len(subset):
            sample_rows.append(subset.iloc[0])
    input_column = summary["input_column"]
    outputs_by_source = []
    for row in sample_rows:
        input_image = load_image_rgb(resolve_dataset_path(row[input_column]))
        target_image = load_image_rgb(resolve_dataset_path(row["clean_path"]))
        panels = [("Input", input_image)]
        for method in methods:
            panels.append((method["short_label"], method["callable"](input_image)))
        panels.append(("Clean target", target_image))
        outputs_by_source.append((str(row["dataset_source"]), str(row["image_id"]), panels))
    ncols = len(outputs_by_source[0][2])
    nrows = len(outputs_by_source)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(max(12.0, 2.0 * ncols), max(3.0, 2.7 * nrows)),
        squeeze=False,
    )
    for row_index, (source, image_id, panels) in enumerate(outputs_by_source):
        for col_index, (panel_title, panel_image) in enumerate(panels):
            axis = axes[row_index, col_index]
            axis.imshow(np.clip(panel_image, 0.0, 1.0))
            if row_index == 0:
                axis.set_title(panel_title, fontsize=7)
            if col_index == 0:
                axis.set_ylabel(f"{source}\n{image_id.split('/')[-1]}", fontsize=7)
            axis.set_xticks([])
            axis.set_yticks([])
    output_dir = ensure_dir(_stage_v_figures_dir(noise_protocol))
    stage_label = "Stage V-M" if _is_mixed_stage_v(noise_protocol) else "Stage V"
    fig.suptitle(
        f"{stage_label} {SCENARIO_DEFINITIONS[scenario_id]['number']} qualitative grid: {summary['title']}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path = output_dir / f"{scenario_id}_qualitative.png"
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _robustness_method_ids(
    scenario_id: str,
    per_group: int = 2,
    noise_protocol: str | None = None,
) -> list[str]:
    frame = _stage_v_robustness_frame(scenario_id, noise_protocol)
    overall = frame.loc[
        (frame["dataset_source"] == "overall")
        & (frame["noise_strength"] == "mixed")
    ].copy()
    selected: list[str] = []
    for group in ("classical", "pipeline", "network"):
        subset = overall.loc[overall["group"] == group].copy()
        if subset.empty:
            continue
        subset["_rank_psnr"] = subset["psnr_mean"].rank(ascending=False, method="min")
        subset["_rank_ssim"] = subset["ssim_mean"].rank(ascending=False, method="min")
        subset["_rank_lpips"] = subset["lpips_mean"].rank(ascending=True, method="min")
        subset["_mean_rank"] = subset[
            ["_rank_psnr", "_rank_ssim", "_rank_lpips"]
        ].mean(axis=1)
        subset = subset.sort_values(
            ["_mean_rank", "psnr_mean", "method_order"],
            ascending=[True, False, True],
        )
        selected.extend(subset["method"].head(per_group).tolist())
    return selected


def plot_stage_v_robustness(
    scenario_id: str,
    noise_protocol: str | None = None,
) -> Path:
    """Plot Stage V LPIPS against PSNR across low/medium/high and mixed cases."""
    frame = _stage_v_robustness_frame(scenario_id, noise_protocol)
    selected_ids = set(
        _robustness_method_ids(scenario_id, per_group=2, noise_protocol=noise_protocol)
    )
    overall = frame.loc[frame["dataset_source"] == "overall"].copy()
    strength_markers = {
        "low": "^",
        "medium": "s",
        "high": "p",
        "mixed": "o",
    }
    palette = plt.get_cmap("tab10").colors
    fig, axis = plt.subplots(figsize=(10.0, 6.2))
    method_handles = []
    ordered_methods = sorted(
        selected_ids,
        key=lambda method_id: int(
            overall.loc[overall["method"] == method_id, "method_order"].iloc[0]
        ),
    )
    for index, method in enumerate(ordered_methods):
        method_frame = overall.loc[overall["method"] == method]
        first = method_frame.iloc[0]
        color = palette[index % len(palette)]
        method_handles.append(
            plt.Line2D(
                [0],
                [0],
                color=color,
                marker="o",
                linestyle="None",
                markersize=7,
                label=str(first["short_label"]),
            )
        )
        by_strength = method_frame.set_index("noise_strength")
        for strength in STAGE_V_ROBUSTNESS_ORDER:
            if strength not in by_strength.index:
                continue
            row = by_strength.loc[strength]
            axis.scatter(
                [float(row["psnr_mean"])],
                [float(row["lpips_mean"])],
                marker=strength_markers[strength],
                s=70,
                color=color,
                edgecolors="white",
                linewidths=0.5,
                alpha=0.95,
                zorder=3,
            )
    strength_handles = [
        plt.Line2D(
            [0],
            [0],
            color="0.25",
            marker=strength_markers[strength],
            linestyle="None",
            markersize=8,
            label=STAGE_V_ROBUSTNESS_LABELS.get(strength, strength),
        )
        for strength in STAGE_V_ROBUSTNESS_ORDER
    ]
    axis.set_xlabel("PSNR (dB, higher is better)")
    axis.set_ylabel("LPIPS (lower is better)")
    axis.grid(alpha=0.25)
    axis.set_title(f"Stage V {scenario_id}: robustness across noise strengths")
    method_legend = axis.legend(
        handles=method_handles,
        title="Method",
        loc="upper right",
        fontsize=7,
        title_fontsize=8,
        framealpha=0.9,
    )
    axis.add_artist(method_legend)
    axis.legend(
        handles=strength_handles,
        title="Noise strength",
        loc="lower left",
        fontsize=7,
        title_fontsize=8,
        framealpha=0.9,
    )
    output_dir = ensure_dir(_stage_v_figures_dir(noise_protocol))
    output_path = output_dir / f"{scenario_id}_robustness.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_stage_v_scenario(
    scenario_id: str,
    noise_protocol: str | None = None,
) -> list[Path]:
    """Generate both Stage V figures for one scenario."""
    return [
        plot_stage_v_metrics(scenario_id, noise_protocol),
        plot_stage_v_qualitative(scenario_id, noise_protocol),
    ]


def stage_v_robustness_figure_paths(
    scenario_id: str,
    noise_protocol: str | None = None,
) -> list[Path]:
    """Return existing Stage V robustness figure path for notebook display."""
    output_path = _stage_v_figures_dir(noise_protocol) / f"{scenario_id}_robustness.png"
    if not output_path.exists():
        raise FileNotFoundError(f"Missing Stage V robustness figure: {output_path}")
    return [output_path]


def stage_v_figure_paths(
    scenario_id: str,
    noise_protocol: str | None = None,
) -> list[Path]:
    """Return existing Stage V figure paths for notebook display."""
    output_dir = _stage_v_figures_dir(noise_protocol)
    paths = [
        output_dir / f"{scenario_id}_psnr_lpips.png",
        output_dir / f"{scenario_id}_qualitative.png",
    ]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Stage V figures: {missing}")
    return paths

def _qualitative_method_ids(
    scenario_id: str,
    per_group: int = 2,
    noise_protocol: str | None = None,
) -> list[str]:
    path = _stage_v_results_dir(noise_protocol) / f"{scenario_id}_aggregate.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage V aggregate results: {path}")
    frame = pd.read_csv(path)
    overall = frame.loc[frame["dataset_source"] == "overall"].copy()
    selected: list[str] = []
    for group in ("classical", "pipeline", "network"):
        subset = overall.loc[overall["group"] == group].copy()
        if subset.empty:
            continue
        subset["_rank_psnr"] = subset["psnr_mean"].rank(ascending=False, method="min")
        subset["_rank_ssim"] = subset["ssim_mean"].rank(ascending=False, method="min")
        subset["_rank_lpips"] = subset["lpips_mean"].rank(ascending=True, method="min")
        subset["_mean_rank"] = subset[
            ["_rank_psnr", "_rank_ssim", "_rank_lpips"]
        ].mean(axis=1)
        subset = subset.sort_values(
            ["_mean_rank", "psnr_mean", "method_order"],
            ascending=[True, False, True],
        )
        selected.extend(subset["method"].head(per_group).tolist())
    return selected


def mixed_stage_v_display_table(
    scenario_id: str, dataset_source: str = "overall"
) -> pd.DataFrame:
    return stage_v_display_table(
        scenario_id, dataset_source=dataset_source, noise_protocol=MIXED_NOISE_PROTOCOL
    )


def mixed_stage_v_source_table(
    scenario_id: str,
    metric: str = "psnr",
    formatted: bool = True,
) -> pd.DataFrame:
    return stage_v_source_table(
        scenario_id,
        metric=metric,
        formatted=formatted,
        noise_protocol=MIXED_NOISE_PROTOCOL,
    )


def mixed_stage_v_pipeline_selection_table() -> pd.DataFrame:
    return stage_v_pipeline_selection_table(noise_protocol=MIXED_NOISE_PROTOCOL)


def mixed_stage_v_overall_table() -> pd.DataFrame:
    return stage_v_overall_table(noise_protocol=MIXED_NOISE_PROTOCOL)


def mixed_stage_v_robustness_metric_table(
    scenario_id: str,
    metric: str = "psnr",
    dataset_source: str = "overall",
    formatted: bool = True,
) -> pd.DataFrame:
    return stage_v_robustness_metric_table(
        scenario_id,
        metric=metric,
        dataset_source=dataset_source,
        formatted=formatted,
        noise_protocol=MIXED_NOISE_PROTOCOL,
    )


def mixed_stage_v_robustness_worst_table(
    scenario_id: str, dataset_source: str = "overall"
) -> pd.DataFrame:
    return stage_v_robustness_worst_table(
        scenario_id, dataset_source=dataset_source, noise_protocol=MIXED_NOISE_PROTOCOL
    )


def mixed_stage_v_robustness_overall_table(
    dataset_source: str = "overall", noise_strength: str = "mixed"
) -> pd.DataFrame:
    return stage_v_robustness_overall_table(
        dataset_source=dataset_source,
        noise_strength=noise_strength,
        noise_protocol=MIXED_NOISE_PROTOCOL,
    )


def mixed_stage_v_figure_paths(scenario_id: str) -> list[Path]:
    return stage_v_figure_paths(scenario_id, noise_protocol=MIXED_NOISE_PROTOCOL)


def mixed_stage_v_robustness_figure_paths(scenario_id: str) -> list[Path]:
    return stage_v_robustness_figure_paths(
        scenario_id, noise_protocol=MIXED_NOISE_PROTOCOL
    )


def mixed_stage_v_comparison_table(
    noise_strength: str = "mixed",
    dataset_source: str = "overall",
    group: str | None = None,
    result_set: str | None = None,
) -> pd.DataFrame:
    """Return formatted mixed-vs-medium comparison rows from Stage V-M artifacts."""
    path = MIXED_STAGE_V_RESULTS / "mixed_vs_medium_robustness.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing mixed-vs-medium comparison: {path}")
    frame = pd.read_csv(path)
    frame = frame.loc[
        (frame["dataset_source"] == dataset_source)
        & (frame["noise_strength"] == noise_strength)
    ].copy()
    if group is not None:
        frame = frame.loc[frame["group"] == group]
    if result_set is not None:
        frame = frame.loc[frame["result_set"] == result_set]
    frame = frame.sort_values(
        ["result_set", "scenario", "method_order"], ascending=[True, True, True]
    )
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "Result set": row["result_set"],
                "Scenario": row["scenario"],
                "Method": row["method_label"],
                "Group": row["group"],
                "Noise": row["noise_strength"],
                "PSNR": f"{row['psnr_mean']:.3f} +- {row['psnr_std']:.3f}",
                "SSIM": f"{row['ssim_mean']:.4f} +- {row['ssim_std']:.4f}",
                "LPIPS": f"{row['lpips_mean']:.4f} +- {row['lpips_std']:.4f}",
                "Inference ms": f"{row['inference_ms']:.2f}",
                "Images": int(row["n_images"]),
            }
        )
    return pd.DataFrame(rows)


def mixed_classical_tuning_table(task: str = "denoising_mixed") -> pd.DataFrame:
    """Return selected mixed-tuning filter records for one task."""
    summary_path = MIXED_TUNING_RESULTS / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing mixed tuning summary: {summary_path}")
    summary = load_json(summary_path)
    records = summary.get("selected_by_task", {}).get(task)
    if records is None:
        key_by_task = {
            "enhancement_dark": "selected_enhancement",
            "denoising_mixed": "selected_denoising",
            "enhancement_dark_noisy_mixed": "selected_enhancement_dark_noisy",
        }
        records = summary.get(key_by_task.get(task, ""), [])
    return pd.DataFrame(records)


def mixed_pipeline_tuning_table() -> pd.DataFrame:
    summary_path = MIXED_TUNING_RESULTS / "pipeline_tuning_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing mixed pipeline tuning summary: {summary_path}")
    return pd.DataFrame(load_json(summary_path).get("selected_pipelines", []))


def mixed_stage_iv_search_table(network: str, tag: str | None = None) -> pd.DataFrame:
    output_dir = MIXED_STAGE_IV_RESULTS / tag if tag else MIXED_STAGE_IV_RESULTS
    path = output_dir / f"search_{network}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing mixed search results: {path}")
    return pd.read_csv(path).sort_values(
        ["mean_rank", "mean_psnr"], ascending=[True, False]
    )


def mixed_stage_iv_validation_table(scope: str = "fold0") -> pd.DataFrame:
    suffix = "validation_fold0" if scope == "fold0" else "validation_oof"
    rows = []
    for network in ("denoiser", "enhancer", "joint"):
        path = MIXED_STAGE_IV_RESULTS / f"{network}_{suffix}.json"
        if not path.exists():
            continue
        metrics = load_json(path)["metrics"]
        overall = metrics["overall"]
        row = {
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
        for strength, values in metrics.get("by_noise_strength", {}).items():
            for metric in ("psnr", "ssim", "lpips"):
                row[f"{strength}_{metric}_mean"] = values[f"{metric}_mean"]
        worst = metrics.get("worst_strength", {})
        row["worst_psnr"] = worst.get("psnr_mean")
        row["worst_psnr_strength"] = worst.get("psnr_strength")
        row["worst_ssim"] = worst.get("ssim_mean")
        row["worst_ssim_strength"] = worst.get("ssim_strength")
        row["worst_lpips"] = worst.get("lpips_mean")
        row["worst_lpips_strength"] = worst.get("lpips_strength")
        rows.append(row)
    return pd.DataFrame(rows)


def plot_mixed_tuning_summary() -> Path:
    """Plot selected mixed-noise classical family winners."""
    summary_path = MIXED_TUNING_RESULTS / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing mixed tuning summary: {summary_path}")
    summary = load_json(summary_path)
    output_dir = ensure_dir(MIXED_TUNING_FIGURES)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    task_specs = (
        ("denoising_mixed", "Mixed noisy-only denoising"),
        ("enhancement_dark_noisy_mixed", "Mixed dark+noisy enhancement"),
    )
    for axis, (task, title) in zip(axes, task_specs):
        records = summary.get("selected_by_task", {}).get(task, [])
        if not records:
            axis.set_title(f"{title} (no records)")
            axis.axis("off")
            continue
        for record in records:
            axis.scatter(
                float(record["psnr_mean"]),
                float(record["lpips_mean"]),
                s=70,
                alpha=0.85,
            )
            axis.annotate(
                str(record["family"]),
                (float(record["psnr_mean"]), float(record["lpips_mean"])),
                fontsize=8,
                xytext=(4, 4),
                textcoords="offset points",
            )
        axis.set_title(title)
        axis.set_xlabel("Mixed mean PSNR (higher is better)")
        axis.set_ylabel("Mixed mean LPIPS (lower is better)")
        axis.grid(alpha=0.25)
    fig.suptitle("Mixed-noise classical filter tuning (selected family winners)")
    fig.tight_layout()
    output_path = output_dir / "mixed_tuning_psnr_lpips.png"
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_mixed_stage_iv_search_results(tag: str | None = None) -> Path:
    frames = []
    for network in ("denoiser", "enhancer", "joint"):
        frame = mixed_stage_iv_search_table(network, tag=tag)
        frame["network"] = network
        frames.append(frame)
    results = pd.concat(frames, ignore_index=True)
    output_dir = ensure_dir(MIXED_STAGE_IV_FIGURES)
    fig, axis = plt.subplots(figsize=(8.0, 5.2))
    for network in ("denoiser", "enhancer", "joint"):
        subset = results.loc[results["network"] == network]
        color = NETWORK_COLORS.get(network, "gray")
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
    selected = results.loc[results.get("is_selected") == True]  # noqa: E712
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
    axis.set_xlabel("Mixed mean PSNR (higher is better)")
    axis.set_ylabel("Mixed mean LPIPS (lower is better)")
    axis.set_title("Mixed-noise CNN hyperparameter search: PSNR vs LPIPS")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    output_path = output_dir / "search_psnr_lpips.png"
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_mixed_stage_iv_validation(scope: str = "fold0") -> Path:
    frame = mixed_stage_iv_validation_table(scope=scope)
    if frame.empty:
        raise FileNotFoundError("No mixed Stage IV validation results available")
    output_dir = ensure_dir(MIXED_STAGE_IV_FIGURES)
    fig, axis = plt.subplots(figsize=(8.0, 4.8))
    labels = list(frame["network"])
    x = np.arange(len(labels))
    width = 0.25
    for offset, strength in enumerate(STRENGTHS):
        values = [
            row.get(f"{strength}_psnr_mean", np.nan) for _, row in frame.iterrows()
        ]
        axis.bar(
            x + (offset - 1) * width,
            values,
            width=width,
            label=strength.capitalize(),
        )
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Mean PSNR")
    axis.set_title(f"Mixed-noise Stage IV validation ({scope}) by strength")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    output_path = output_dir / f"validation_{scope}_by_strength.png"
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path
