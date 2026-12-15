"""Stage II sanity checks on three sample pairs."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PRIMARY_STRENGTH, RESULTS
from src.data.prepare_dataset import get_input_column, load_prepared_manifest, resolve_dataset_path
from src.metrics.metrics import aggregate_results, compute_quality_metrics
from src.utils import ensure_dir, load_image_rgb, save_json

logger = logging.getLogger(__name__)


def run_sanity_check(n_images: int = 3, device=None) -> dict:
    manifest = load_prepared_manifest()
    test_rows = manifest.loc[manifest["split"] == "test"].head(n_images)
    records = []
    for _, row in test_rows.iterrows():
        target = load_image_rgb(resolve_dataset_path(row["clean_path"]))
        for label, column in [
            ("clean_vs_self", "clean_path"),
            ("clean_vs_noisy_normal", f"noisy_only_{PRIMARY_STRENGTH}_path"),
            ("clean_vs_dark", get_input_column("dark")),
        ]:
            prediction_path = resolve_dataset_path(row[column])
            prediction = load_image_rgb(prediction_path)
            metrics = compute_quality_metrics(prediction, target, device=device)
            records.append(
                {
                    "image_id": row["image_id"],
                    "dataset_source": row["dataset_source"],
                    "comparison": label,
                    **metrics,
                }
            )
    frame = pd.DataFrame(records)
    output_dir = ensure_dir(RESULTS / "sanity")
    frame.to_csv(output_dir / "sanity_checks.csv", index=False)
    summary = {
        "per_image": frame.to_dict(orient="records"),
        "aggregate": aggregate_results(
            frame.rename(columns={"comparison": "method"}).assign(scenario="sanity"),
            group_cols=("scenario", "method"),
        ).to_dict(orient="records"),
        "checks": {
            "identity_psnr_infinite_or_capped": bool(
                frame.loc[frame["comparison"] == "clean_vs_self", "psnr"].apply(np.isinf).all()
            ),
            "identity_ssim_one": bool(
                np.allclose(frame.loc[frame["comparison"] == "clean_vs_self", "ssim"], 1.0, atol=1e-6)
            ),
            "identity_lpips_zero": bool(
                np.allclose(frame.loc[frame["comparison"] == "clean_vs_self", "lpips"], 0.0, atol=1e-5)
            ),
            "degradation_ordering": bool(
                (
                    frame.loc[frame["comparison"] == "clean_vs_self", "psnr"].values
                    > frame.loc[frame["comparison"] == "clean_vs_noisy_normal", "psnr"].values
                ).all()
                and (
                    frame.loc[frame["comparison"] == "clean_vs_self", "ssim"].values
                    > frame.loc[frame["comparison"] == "clean_vs_noisy_normal", "ssim"].values
                ).all()
                and (
                    frame.loc[frame["comparison"] == "clean_vs_self", "lpips"].values
                    < frame.loc[frame["comparison"] == "clean_vs_noisy_normal", "lpips"].values
                ).all()
            ),
        },
    }
    save_json(summary, output_dir / "sanity_report.json")
    logger.info("Sanity check complete: %s", summary["checks"])
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_sanity_check()
