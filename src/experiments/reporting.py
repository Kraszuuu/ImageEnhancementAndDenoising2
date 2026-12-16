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
