"""Stage V scenario construction and aggregation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.experiments.scenarios import (
    _aggregate_method_rows,
    build_pipeline_specs,
    select_top_filter_families,
)


def test_select_top_filter_families_uses_global_rank_and_psnr_tiebreak():
    summary = {
        "selected_enhancement": [
            {"family": "retinex", "global_mean_rank": 3.0, "psnr_mean": 19.0},
            {"family": "gamma", "global_mean_rank": 1.0, "psnr_mean": 18.0},
            {"family": "lime", "global_mean_rank": 2.0, "psnr_mean": 17.0},
            {"family": "clahe", "global_mean_rank": 2.0, "psnr_mean": 17.5},
        ],
        "selected_denoising": [
            {"family": "bilateral", "global_mean_rank": 2.0, "psnr_mean": 27.0},
            {"family": "bm3d", "global_mean_rank": 1.0, "psnr_mean": 30.0},
        ],
    }
    assert select_top_filter_families(summary, "enhancement", top_k=2) == ["gamma", "clahe"]
    assert select_top_filter_families(summary, "denoising", top_k=2) == ["bm3d", "bilateral"]


def test_build_pipeline_specs_contains_eight_ordered_pipelines():
    summary = {
        "selected_enhancement": [
            {"family": "gamma", "global_mean_rank": 1.0, "psnr_mean": 16.0},
            {"family": "lime", "global_mean_rank": 2.0, "psnr_mean": 15.0},
        ],
        "selected_denoising": [
            {"family": "bm3d", "global_mean_rank": 1.0, "psnr_mean": 30.0},
            {"family": "bilateral", "global_mean_rank": 2.0, "psnr_mean": 27.0},
        ],
    }
    specs = build_pipeline_specs(summary)
    ids = [spec["pipeline_id"] for spec in specs]
    assert ids == [
        "gamma_then_bm3d",
        "gamma_then_bilateral",
        "lime_then_bm3d",
        "lime_then_bilateral",
        "bm3d_then_gamma",
        "bm3d_then_lime",
        "bilateral_then_gamma",
        "bilateral_then_lime",
    ]
    assert specs[0]["order"] == "brighten_then_denoise"
    assert specs[-1]["order"] == "denoise_then_brighten"


def test_aggregate_method_rows_reports_overall_and_sources():
    methods = [
        {"method": "m1", "method_label": "Method 1", "short_label": "M1", "group": "classical", "family": "gamma"},
        {"method": "m2", "method_label": "Method 2", "short_label": "M2", "group": "network", "family": "enhancer"},
    ]
    records = [
        {"scenario": "V1", "method": "m1", "dataset_source": "LOLv1", "psnr": 10.0, "ssim": 0.5, "lpips": 0.4},
        {"scenario": "V1", "method": "m1", "dataset_source": "LOLv2_Real", "psnr": 14.0, "ssim": 0.7, "lpips": 0.2},
        {"scenario": "V1", "method": "m2", "dataset_source": "LOLv1", "psnr": 12.0, "ssim": 0.6, "lpips": 0.3},
        {"scenario": "V1", "method": "m2", "dataset_source": "LOLv2_Real", "psnr": 16.0, "ssim": 0.8, "lpips": 0.1},
    ]
    timings = {"m1": {"time_ms": 5.0}, "m2": {"time_ms": 10.0}}
    aggregate = _aggregate_method_rows(records, methods, timings)
    m1_overall = aggregate.loc[(aggregate["method"] == "m1") & (aggregate["dataset_source"] == "overall")].iloc[0]
    assert np.isclose(m1_overall["psnr_mean"], 12.0)
    assert np.isclose(m1_overall["psnr_std"], 2.0)
    assert np.isclose(m1_overall["inference_ms"], 5.0)
    assert int(m1_overall["n_images"]) == 2
    assert set(aggregate.loc[aggregate["method"] == "m1", "dataset_source"]) == {
        "overall",
        "LOLv2_Real",
        "LOLv1",
    }
    assert len(aggregate) == 6
