"""Stage V-M mixed-noise protocol construction, aggregation, and isolation tests."""

from __future__ import annotations

import pandas as pd
import pytest

import src.experiments.scenarios as scenarios
from src.config import MIXED_NOISE_PROTOCOL, STRENGTHS


def test_mixed_stage_v_methods_use_mixed_params_and_ensemble_paths(monkeypatch):
    monkeypatch.setattr(scenarios, "_load_filter_params", lambda *args, **kwargs: {})
    profile = {"name": "unit", "device": "cpu", "mixed_precision": False}

    v1 = {
        method["method"]: method
        for method in scenarios.build_scenario_methods(
            "V1_brightening_only",
            profile=profile,
            noise_protocol=MIXED_NOISE_PROTOCOL,
        )
    }
    gamma = v1["classical_gamma"]
    assert gamma["details"]["params_path"] == "outputs/params/mixed/gamma/dark.json"
    assert gamma["details"]["source_protocol"] == MIXED_NOISE_PROTOCOL

    mixed_enhancer = v1["cnn_enhancer_c04_mixed"]
    assert mixed_enhancer["details"]["source_protocol"] == MIXED_NOISE_PROTOCOL
    assert "checkpoints/mixed_noise/enhancer" in mixed_enhancer["details"]["ensemble_path"]

    mixed_joint = v1["cnn_joint_c04_mixed"]
    assert mixed_joint["details"]["out_of_condition"] is True

    medium_reference = v1["cnn_enhancer_c04"]
    assert medium_reference["details"]["reference_baseline"] is True
    assert medium_reference["details"]["source_protocol"] == "medium"
    assert "checkpoints/mixed_noise" not in medium_reference["details"]["ensemble_path"]

    v2 = {
        method["method"]: method
        for method in scenarios.build_scenario_methods(
            "V2_denoising_only",
            profile=profile,
            noise_protocol=MIXED_NOISE_PROTOCOL,
        )
    }
    bilateral = v2["classical_bilateral"]
    assert bilateral["details"]["params_path"] == "outputs/params/mixed/bilateral/noisy_only_mixed.json"
    assert v2["cnn_denoiser_c04_mixed"]["group"] == "network"
    assert v2["cnn_denoiser_c04"]["details"]["reference_baseline"] is True
    assert "cnn_enhancer" not in " ".join(v2)


def test_mixed_stage_v_aggregation_reuses_timings_and_equal_weights_strengths(
    monkeypatch, tmp_path
):
    scenario_id = "V2_denoising_only"
    test_rows = pd.DataFrame(
        {
            "image_id": ["a.png", "b.png"],
            "dataset_source": ["lol", "lol"],
        }
    )
    methods = [
        {
            "method": "classical_gaussian",
            "method_label": "Gaussian",
            "short_label": "Gaussian",
            "group": "classical",
            "family": "gaussian",
            "details": {},
            "callable": lambda image: image,
        }
    ]
    timing = {"time_ms": 1.5, "warmup": 0, "repeats": 1, "runs_ms": [1.5], "median_ms": 1.5}
    timings = {"classical_gaussian": timing}
    timings_measurements = []
    evaluation_calls = []
    strength_offsets = {"low": 0.0, "medium": 10.0, "high": 20.0}

    def fake_measure(selected_methods, rows, input_images, profile):
        timings_measurements.append(selected_methods)
        return timings

    def fake_load_strength_inputs(rows, condition, strength):
        return "input", [None, None], ["a.png", "b.png"], [None, None]

    def fake_evaluate(
        scenario_id,
        rows,
        selected_methods,
        input_images,
        input_paths,
        target_images,
        profile,
        noise_strength="low",
        timings_override=None,
        force=False,
        noise_protocol=None,
    ):
        evaluation_calls.append(
            {
                "strength": noise_strength,
                "noise_protocol": noise_protocol,
                "timings_override": timings_override,
            }
        )
        offset = strength_offsets[noise_strength]
        rows_out = []
        for index, image_id in enumerate(rows["image_id"]):
            rows_out.append(
                {
                    "scenario": scenario_id,
                    "method": "classical_gaussian",
                    "group": "classical",
                    "family": "gaussian",
                    "image_id": image_id,
                    "dataset_source": "lol",
                    "psnr": 10.0 + index + offset,
                    "ssim": 0.5 + 0.1 * index - offset / 100.0,
                    "lpips": 0.2 + 0.01 * index + offset / 100.0,
                }
            )
        return pd.DataFrame(rows_out), pd.DataFrame(), {}

    monkeypatch.setattr(scenarios, "_measure_method_timings_once", fake_measure)
    monkeypatch.setattr(scenarios, "_load_strength_inputs", fake_load_strength_inputs)
    monkeypatch.setattr(scenarios, "_evaluate_methods", fake_evaluate)

    summary = scenarios._evaluate_mixed_noisy_scenario(
        scenario_id,
        {"name": "unit", "device": "cpu", "mixed_precision": False},
        test_rows,
        methods,
        tmp_path,
        force=False,
    )

    assert len(timings_measurements) == 1
    assert [call["strength"] for call in evaluation_calls] == list(STRENGTHS)
    assert all(call["timings_override"] is timings for call in evaluation_calls)
    assert all(call["noise_protocol"] == MIXED_NOISE_PROTOCOL for call in evaluation_calls)

    combined = pd.read_csv(tmp_path / f"{scenario_id}_robustness_per_image.csv")
    assert len(combined) == len(methods) * len(STRENGTHS) * len(test_rows)

    robust = pd.read_csv(tmp_path / f"{scenario_id}_robustness_aggregate.csv")
    overall = robust.loc[
        (robust["dataset_source"] == "overall")
        & (robust["noise_strength"] == "mixed")
    ].iloc[0]
    assert overall["n_images"] == len(test_rows)
    assert overall["psnr_mean"] == pytest.approx(20.5)
    assert overall["ssim_mean"] == pytest.approx(0.45)
    assert overall["lpips_mean"] == pytest.approx(0.305)
    assert overall["inference_ms"] == pytest.approx(1.5)

    mixed_aggregate = pd.read_csv(tmp_path / f"{scenario_id}_aggregate.csv")
    assert "noise_strength" not in mixed_aggregate.columns
    assert mixed_aggregate.loc[
        mixed_aggregate["dataset_source"] == "overall", "psnr_mean"
    ].iloc[0] == pytest.approx(20.5)

    worst = pd.read_csv(tmp_path / f"{scenario_id}_robustness_worst.csv")
    worst_overall = worst.loc[worst["dataset_source"] == "overall"].iloc[0]
    assert worst_overall["worst_psnr_strength"] == "low"
    assert worst_overall["worst_ssim_strength"] == "high"
    assert worst_overall["worst_lpips_strength"] == "high"
    assert summary["noise_strength"] == "mixed"
    assert summary["protocol_details"]["retuned_on_test"] is False
    assert summary["n_images"] == len(test_rows)


def test_mixed_stage_v_summary_and_comparison_outputs_are_isolated(
    monkeypatch, tmp_path
):
    mixed_dir = tmp_path / "mixed_stage_v"
    medium_dir = tmp_path / "medium_stage_v"
    monkeypatch.setattr(scenarios, "MIXED_STAGE_V_RESULTS", mixed_dir)
    monkeypatch.setattr(scenarios, "STAGE_V_DIR", medium_dir)

    def write_aggregate(directory, scenario_id, psnr):
        directory.mkdir(parents=True, exist_ok=True)
        row = {
            "scenario": scenario_id,
            "method": "m1",
            "method_label": "M1",
            "short_label": "M1",
            "group": "classical",
            "family": "gamma",
            "method_order": 0,
            "dataset_source": "overall",
            "n_images": 215,
            "inference_ms": 1.0,
            "psnr_mean": psnr,
            "psnr_std": 0.1,
            "ssim_mean": 0.5,
            "ssim_std": 0.01,
            "lpips_mean": 0.2,
            "lpips_std": 0.02,
        }
        pd.DataFrame([row]).to_csv(directory / f"{scenario_id}_aggregate.csv", index=False)

    def write_robustness(directory, scenario_id):
        directory.mkdir(parents=True, exist_ok=True)
        row = {
            "scenario": scenario_id,
            "noise_strength": "mixed",
            "method": "m1",
            "method_label": "M1",
            "short_label": "M1",
            "group": "classical",
            "family": "gamma",
            "method_order": 0,
            "dataset_source": "overall",
            "n_images": 215,
            "inference_ms": 1.0,
            "psnr_mean": 20.0,
            "psnr_std": 0.1,
            "ssim_mean": 0.5,
            "ssim_std": 0.01,
            "lpips_mean": 0.2,
            "lpips_std": 0.02,
        }
        pd.DataFrame([row]).to_csv(
            directory / f"{scenario_id}_robustness_aggregate.csv", index=False
        )
        worst = dict(row)
        worst.update(
            {
                "worst_psnr": 19.0,
                "worst_psnr_strength": "low",
                "worst_ssim": 0.49,
                "worst_ssim_strength": "low",
                "worst_lpips": 0.21,
                "worst_lpips_strength": "high",
            }
        )
        pd.DataFrame([worst]).to_csv(
            directory / f"{scenario_id}_robustness_worst.csv", index=False
        )

    for scenario_id in scenarios.SCENARIO_ORDER:
        write_aggregate(mixed_dir, scenario_id, 21.0)
        write_robustness(mixed_dir, scenario_id)
        write_aggregate(medium_dir, scenario_id, 20.0)
        write_robustness(medium_dir, scenario_id)

    overall = scenarios.write_stage_v_overall_summary(noise_protocol=MIXED_NOISE_PROTOCOL)
    assert overall is not None
    assert overall["protocol"] == MIXED_NOISE_PROTOCOL
    assert overall["completed_scenarios"] == list(scenarios.SCENARIO_ORDER)
    assert (mixed_dir / "all_methods_overall.csv").exists()
    assert not (medium_dir / "all_methods_overall.csv").exists()

    robustness = scenarios.write_stage_v_robustness_summary(
        noise_protocol=MIXED_NOISE_PROTOCOL
    )
    assert robustness is not None
    assert robustness["protocol"]["noise_protocol"] == MIXED_NOISE_PROTOCOL
    assert robustness["completed_scenarios"] == list(scenarios.ROBUSTNESS_SCENARIO_ORDER)
    assert (mixed_dir / "all_methods_robustness.csv").exists()
    assert (mixed_dir / "all_methods_robustness_worst.csv").exists()
    assert not (medium_dir / "all_methods_robustness.csv").exists()

    scenarios.write_stage_v_overall_summary()
    scenarios.write_stage_v_robustness_summary()
    comparison = scenarios.write_mixed_stage_v_comparison()
    assert comparison["status"] == "complete"
    assert comparison["mixed_overall_available"] is True
    assert comparison["medium_overall_available"] is True
    assert comparison["overall_comparison_rows"] == 2 * len(scenarios.SCENARIO_ORDER)
    assert comparison["robustness_comparison_rows"] == 2 * len(
        scenarios.ROBUSTNESS_SCENARIO_ORDER
    )
    assert (mixed_dir / "mixed_vs_medium_overall.csv").exists()
    assert (mixed_dir / "mixed_vs_medium_robustness.csv").exists()
    assert (mixed_dir / "comparison_summary.json").exists()

    assert scenarios._method_cache_paths(
        "V1_brightening_only", {"method": "m1"}, "low", MIXED_NOISE_PROTOCOL
    )[0].parent == mixed_dir / "method_cache"
    assert scenarios._method_cache_paths(
        "V1_brightening_only", {"method": "m1"}, "low"
    )[0].parent == medium_dir / "method_cache"
