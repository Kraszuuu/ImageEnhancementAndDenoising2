"""Stage V: final scenario experiments and locked-test evaluation."""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CHECKPOINTS,
    DENOISING_FILTERS,
    DESCRIPTIONS,
    ENHANCEMENT_FILTERS,
    FIGURES,
    MIXED_CHECKPOINTS,
    MIXED_NOISE_PROTOCOL,
    MIXED_PARAMS,
    MIXED_STAGE_V_RESULTS,
    MIXED_STRENGTHS,
    MIXED_TUNING_RESULTS,
    PARAMS,
    PRIMARY_STRENGTH,
    RESULTS,
    ROOT,
    SEED,
    STRENGTHS,
)
from src.data.prepare_dataset import get_input_column, load_prepared_manifest, resolve_dataset_path
from src.filters.denoising import apply_denoising
from src.filters.enhancement import apply_enhancement
from src.filters.tuning import (
    TUNING_DIR,
    _evaluate_predictor_mixed,
    _load_validation_pairs,
    _load_validation_pairs_by_strength,
    _mixed_refinement_candidates,
    _rank_metrics,
    _rank_mixed_candidates,
    select_tuning_rows,
)
from src.metrics.metrics import lpips_distance_batch, psnr, ssim, time_inference
from src.utils import (
    config_hash,
    ensure_dir,
    get_device,
    load_image_rgb,
    load_json,
    save_json,
)

logger = logging.getLogger(__name__)

STAGE_V_DIR = RESULTS / "stage_V"
PIPELINE_TUNING_DIR = STAGE_V_DIR / "pipeline_tuning"
METHOD_CACHE_DIR = STAGE_V_DIR / "method_cache"
FIGURES_DIR = FIGURES / "stage_V"
STAGE_V_SUMMARY_PATH = STAGE_V_DIR / "summary.json"
PIPELINE_TUNING_SUMMARY_PATH = STAGE_V_DIR / "pipeline_tuning_summary.json"
PIPELINE_TUNING_CSV_PATH = STAGE_V_DIR / "pipeline_tuning.csv"
ALL_METHODS_OVERALL_PATH = STAGE_V_DIR / "all_methods_overall.csv"
ALL_METHODS_ROBUSTNESS_PATH = STAGE_V_DIR / "all_methods_robustness.csv"
ALL_METHODS_ROBUSTNESS_WORST_PATH = STAGE_V_DIR / "all_methods_robustness_worst.csv"
ROBUSTNESS_SUMMARY_PATH = STAGE_V_DIR / "robustness_summary.json"
METADATA_PATH = STAGE_V_DIR / "metadata.json"

PIPELINE_FAMILY_TOP_K = 2
PIPELINE_PARAM_TOP_K = 2
PIPELINE_TUNING_MAX_IMAGES = 12
TIMING_WARMUP = 1
TIMING_REPEATS = 5
MIXED_STRENGTH = "mixed"
ROBUSTNESS_STRENGTHS = tuple(strength for strength in STRENGTHS if strength != PRIMARY_STRENGTH)
ROBUSTNESS_STRENGTH_ORDER = (*STRENGTHS, MIXED_STRENGTH)
ROBUSTNESS_PARALLEL_THRESHOLD_S = 30.0
ROBUSTNESS_BM3D_THREADS = 1
NETWORK_EVAL_BATCH_SIZE = 4

SCENARIO_ORDER = (
    "V1_brightening_only",
    "V2_denoising_only",
    "V3_brighten_then_denoise",
    "V4_denoise_then_brighten",
)
ROBUSTNESS_SCENARIO_ORDER = (
    "V2_denoising_only",
    "V3_brighten_then_denoise",
    "V4_denoise_then_brighten",
)

SCENARIO_DEFINITIONS = {
    "V1_brightening_only": {
        "number": "V.1",
        "title": "Brightening only",
        "input_condition": "dark",
        "input_label": "Dark Low",
        "classical_kind": "enhancement",
        "pipeline_order": None,
    },
    "V2_denoising_only": {
        "number": "V.2",
        "title": "Denoising only",
        "input_condition": "noisy_only",
        "input_label": "Noisy Normal (medium)",
        "classical_kind": "denoising",
        "pipeline_order": None,
    },
    "V3_brighten_then_denoise": {
        "number": "V.3",
        "title": "Brightening then denoising",
        "input_condition": "dark_noisy",
        "input_label": "Dark + noisy (medium)",
        "classical_kind": None,
        "pipeline_order": "brighten_then_denoise",
    },
    "V4_denoise_then_brighten": {
        "number": "V.4",
        "title": "Denoising then brightening",
        "input_condition": "dark_noisy",
        "input_label": "Dark + noisy (medium)",
        "classical_kind": None,
        "pipeline_order": "denoise_then_brighten",
    },
}

NETWORK_VARIANTS = {
    ("denoiser", "c04_dropout_0"): {
        "candidate": "c04_dropout_0",
        "role": "baseline",
        "ensemble_path": CHECKPOINTS / "denoiser" / "ensemble.json",
        "label": "Denoiser U-Net c04 ensemble",
        "short_label": "Den c04",
    },
    ("denoiser", "n02_w48_d3"): {
        "candidate": "n02_w48_d3",
        "role": "selected_extension",
        "ensemble_path": CHECKPOINTS / "stage_IV_extension" / "denoiser" / "n02_w48_d3" / "ensemble.json",
        "label": "Denoiser U-Net n02 ensemble",
        "short_label": "Den n02",
    },
    ("enhancer", "c04_dropout_0"): {
        "candidate": "c04_dropout_0",
        "role": "baseline",
        "ensemble_path": CHECKPOINTS / "enhancer" / "ensemble.json",
        "label": "Enhancer U-Net c04 ensemble",
        "short_label": "Enh c04",
    },
    ("enhancer", "n02_w48_d3"): {
        "candidate": "n02_w48_d3",
        "role": "selected_extension",
        "ensemble_path": CHECKPOINTS / "stage_IV_extension" / "enhancer" / "n02_w48_d3" / "ensemble.json",
        "label": "Enhancer U-Net n02 ensemble",
        "short_label": "Enh n02",
    },
    ("joint", "c04_dropout_0"): {
        "candidate": "c04_dropout_0",
        "role": "baseline",
        "ensemble_path": CHECKPOINTS / "joint" / "ensemble.json",
        "label": "Joint U-Net c04 ensemble",
        "short_label": "Joint c04",
    },
    ("joint", "n03_w64_d3"): {
        "candidate": "n03_w64_d3",
        "role": "selected_extension",
        "ensemble_path": CHECKPOINTS / "stage_IV_extension" / "joint" / "n03_w64_d3" / "ensemble.json",
        "label": "Joint U-Net n03 ensemble",
        "short_label": "Joint n03",
    },
    ("joint", "n07_w64_d4"): {
        "candidate": "n07_w64_d4",
        "role": "comparison_extension",
        "ensemble_path": CHECKPOINTS / "stage_IV_extension" / "joint" / "n07_w64_d4" / "ensemble.json",
        "label": "Joint U-Net n07 ensemble",
        "short_label": "Joint n07",
    },
}

SCENARIO_NETWORKS = {
    "V1_brightening_only": [
        ("enhancer", "c04_dropout_0"),
        ("enhancer", "n02_w48_d3"),
        ("joint", "c04_dropout_0"),
        ("joint", "n03_w64_d3"),
        ("joint", "n07_w64_d4"),
    ],
    "V2_denoising_only": [
        ("denoiser", "c04_dropout_0"),
        ("denoiser", "n02_w48_d3"),
        ("joint", "c04_dropout_0"),
        ("joint", "n03_w64_d3"),
        ("joint", "n07_w64_d4"),
    ],
    "V3_brighten_then_denoise": [
        ("enhancer", "denoiser", "c04_dropout_0"),
        ("enhancer", "denoiser", "n02_w48_d3"),
        ("joint", "c04_dropout_0"),
        ("joint", "n03_w64_d3"),
        ("joint", "n07_w64_d4"),
    ],
    "V4_denoise_then_brighten": [
        ("denoiser", "enhancer", "c04_dropout_0"),
        ("denoiser", "enhancer", "n02_w48_d3"),
        ("joint", "c04_dropout_0"),
        ("joint", "n03_w64_d3"),
        ("joint", "n07_w64_d4"),
    ],
}

MIXED_NETWORK_VARIANTS = {
    ("denoiser", "c04_dropout_0"): {
        "candidate": "c04_dropout_0",
        "role": "mixed_baseline",
        "ensemble_path": MIXED_CHECKPOINTS / "denoiser" / "ensemble.json",
        "label": "Mixed Denoiser U-Net c04 ensemble",
        "short_label": "Mixed Den c04",
    },
    ("denoiser", "n02_w48_d3"): {
        "candidate": "n02_w48_d3",
        "role": "mixed_selected_extension",
        "ensemble_path": (
            MIXED_CHECKPOINTS
            / "stage_IV_extension"
            / "denoiser"
            / "n02_w48_d3"
            / "ensemble.json"
        ),
        "label": "Mixed Denoiser U-Net n02 ensemble",
        "short_label": "Mixed Den n02",
    },
    ("enhancer", "c04_dropout_0"): {
        "candidate": "c04_dropout_0",
        "role": "mixed_baseline",
        "ensemble_path": MIXED_CHECKPOINTS / "enhancer" / "ensemble.json",
        "label": "Mixed Enhancer U-Net c04 ensemble",
        "short_label": "Mixed Enh c04",
    },
    ("enhancer", "n02_w48_d3"): {
        "candidate": "n02_w48_d3",
        "role": "mixed_selected_extension",
        "ensemble_path": (
            MIXED_CHECKPOINTS
            / "stage_IV_extension"
            / "enhancer"
            / "n02_w48_d3"
            / "ensemble.json"
        ),
        "label": "Mixed Enhancer U-Net n02 ensemble",
        "short_label": "Mixed Enh n02",
    },
    ("joint", "c04_dropout_0"): {
        "candidate": "c04_dropout_0",
        "role": "mixed_baseline",
        "ensemble_path": MIXED_CHECKPOINTS / "joint" / "ensemble.json",
        "label": "Mixed Joint U-Net c04 ensemble",
        "short_label": "Mixed Joint c04",
    },
    ("joint", "n03_w64_d3"): {
        "candidate": "n03_w64_d3",
        "role": "mixed_selected_extension",
        "ensemble_path": (
            MIXED_CHECKPOINTS
            / "stage_IV_extension"
            / "joint"
            / "n03_w64_d3"
            / "ensemble.json"
        ),
        "label": "Mixed Joint U-Net n03 ensemble",
        "short_label": "Mixed Joint n03",
    },
    ("joint", "n07_w64_d4"): {
        "candidate": "n07_w64_d4",
        "role": "mixed_comparison_extension",
        "ensemble_path": (
            MIXED_CHECKPOINTS
            / "stage_IV_extension"
            / "joint"
            / "n07_w64_d4"
            / "ensemble.json"
        ),
        "label": "Mixed Joint U-Net n07 ensemble",
        "short_label": "Mixed Joint n07",
    },
}

MIXED_SCENARIO_NETWORKS = {
    "V1_brightening_only": [
        ("enhancer", "c04_dropout_0"),
        ("enhancer", "n02_w48_d3"),
        ("joint", "c04_dropout_0"),
    ],
    "V2_denoising_only": [
        ("denoiser", "c04_dropout_0"),
        ("denoiser", "n02_w48_d3"),
        ("joint", "c04_dropout_0"),
        ("joint", "n03_w64_d3"),
        ("joint", "n07_w64_d4"),
    ],
    "V3_brighten_then_denoise": [
        ("enhancer", "denoiser", "c04_dropout_0"),
        ("enhancer", "denoiser", "n02_w48_d3"),
        ("joint", "c04_dropout_0"),
        ("joint", "n03_w64_d3"),
        ("joint", "n07_w64_d4"),
    ],
    "V4_denoise_then_brighten": [
        ("denoiser", "enhancer", "c04_dropout_0"),
        ("denoiser", "enhancer", "n02_w48_d3"),
        ("joint", "c04_dropout_0"),
        ("joint", "n03_w64_d3"),
        ("joint", "n07_w64_d4"),
    ],
}

MIXED_OUT_OF_CONDITION_NETWORKS = {
    ("V1_brightening_only", "joint", "c04_dropout_0"),
}

SHORT_FILTER_LABELS = {
    "gamma": "Gamma",
    "histeq": "Hist eq",
    "clahe": "CLAHE",
    "retinex": "Retinex",
    "lime": "LIME",
    "msrcr": "MSRCR",
    "gaussian": "Gaussian",
    "median": "Median",
    "bilateral": "Bilateral",
    "nlm": "NLM",
    "bm3d": "BM3D",
}

_ENSEMBLE_CACHE: dict[tuple[str, str, str], object] = {}


def _is_mixed_noise_protocol(noise_protocol: str | None) -> bool:
    return noise_protocol == MIXED_NOISE_PROTOCOL


def _stage_v_dir(noise_protocol: str | None = None) -> Path:
    return MIXED_STAGE_V_RESULTS if _is_mixed_noise_protocol(noise_protocol) else STAGE_V_DIR


def _stage_v_config(
    profile: dict,
    scenario_ids: tuple[str, ...] = SCENARIO_ORDER,
    noise_protocol: str | None = None,
) -> dict:
    config = {
        "seed": SEED,
        "profile": profile["name"],
        "primary_strength": PRIMARY_STRENGTH,
        "scenario_ids": list(scenario_ids),
        "locked_test_rows": 215,
        "pipeline_family_top_k": PIPELINE_FAMILY_TOP_K,
        "pipeline_param_top_k": PIPELINE_PARAM_TOP_K,
        "pipeline_tuning_max_images": PIPELINE_TUNING_MAX_IMAGES,
        "timing_warmup": TIMING_WARMUP,
        "timing_repeats": TIMING_REPEATS,
        "selection_rule": (
            "validation-only mean rank across PSNR, SSIM, LPIPS with PSNR tie-break; "
            "locked test used once for final comparison"
        ),
    }
    if _is_mixed_noise_protocol(noise_protocol):
        config.update(
            {
                "noise_protocol": MIXED_NOISE_PROTOCOL,
                "noise_strengths": list(STRENGTHS),
                "mixed_strength": MIXED_STRENGTH,
                "primary_strength_reported": MIXED_STRENGTH,
                "retuned_on_test": False,
            }
        )
    return config


def _relative_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _params_path(kind: str, family: str, condition_tag: str) -> Path:
    return PARAMS / family / f"{condition_tag}.json"


def _pipeline_params_path(pipeline_id: str) -> Path:
    return PARAMS / "pipelines" / pipeline_id / f"dark_noisy_{PRIMARY_STRENGTH}.json"


def _protocol_params_path(
    kind: str,
    family: str,
    condition_tag: str,
    noise_protocol: str | None = None,
) -> Path:
    if _is_mixed_noise_protocol(noise_protocol):
        return MIXED_PARAMS / family / f"{condition_tag}.json"
    return _params_path(kind, family, condition_tag)


def _protocol_pipeline_params_path(
    pipeline_id: str,
    noise_protocol: str | None = None,
) -> Path:
    if _is_mixed_noise_protocol(noise_protocol):
        return MIXED_PARAMS / "pipelines" / pipeline_id / f"dark_noisy_{MIXED_STRENGTH}.json"
    return _pipeline_params_path(pipeline_id)


def _apply_filter(kind: str, family: str, image: np.ndarray, params: dict) -> np.ndarray:
    if kind == "enhancement":
        return apply_enhancement(family, image, params)
    if kind == "denoising":
        return apply_denoising(family, image, params)
    raise ValueError(f"Unknown filter kind: {kind}")


def _load_filter_params(
    kind: str,
    family: str,
    condition_tag: str,
    noise_protocol: str | None = None,
) -> dict:
    path = _protocol_params_path(kind, family, condition_tag, noise_protocol)
    if not path.exists():
        raise FileNotFoundError(f"Missing tuned filter parameters: {path}")
    return load_json(path)["params"]


def select_top_filter_families(tuning_summary: dict, kind: str, top_k: int = 2) -> list[str]:
    """Select top filter families using validation-only global mean rank."""
    key = "selected_enhancement" if kind == "enhancement" else "selected_denoising"
    records = tuning_summary.get(key, [])
    if not records:
        raise ValueError(f"No selected records for {kind} in tuning summary")
    ordered = sorted(
        records,
        key=lambda record: (
            float(record.get("global_mean_rank", float("inf"))),
            -float(record.get("psnr_mean", 0.0)),
            str(record.get("family", "")),
        ),
    )
    families = []
    for record in ordered:
        family = str(record["family"])
        if family not in families:
            families.append(family)
        if len(families) >= top_k:
            break
    return families


def _top_parameters_for_family(kind: str, family: str, top_k: int = 2) -> list[dict]:
    csv_name = "enhancement_dark.csv" if kind == "enhancement" else "denoising_noisy_only.csv"
    path = TUNING_DIR / csv_name
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage III tuning results: {path}")
    frame = pd.read_csv(path)
    subset = frame.loc[frame["family"] == family].copy()
    subset = subset.sort_values(
        ["within_family_mean_rank", "mean_psnr"], ascending=[True, False]
    )
    params = []
    seen = set()
    for value in subset["params_json"].tolist():
        if value in seen:
            continue
        seen.add(value)
        params.append(json.loads(value))
        if len(params) >= top_k:
            break
    if not params:
        raise ValueError(f"No tuned parameters found for {kind}/{family}")
    return params


def build_pipeline_specs(tuning_summary: dict | None = None) -> list[dict]:
    """Build the eight brighten/denoise and denoise/brighten pipeline specs."""
    if tuning_summary is None:
        tuning_summary = load_json(TUNING_DIR / "summary.json")
    top_enhancement = select_top_filter_families(
        tuning_summary, "enhancement", PIPELINE_FAMILY_TOP_K
    )
    top_denoising = select_top_filter_families(
        tuning_summary, "denoising", PIPELINE_FAMILY_TOP_K
    )
    specs = []
    orders = (
        ("brighten_then_denoise", "enhancement", top_enhancement, "denoising", top_denoising),
        ("denoise_then_brighten", "denoising", top_denoising, "enhancement", top_enhancement),
    )
    for order, first_kind, first_families, second_kind, second_families in orders:
        for first_family in first_families:
            for second_family in second_families:
                pipeline_id = f"{first_family}_then_{second_family}"
                steps = [
                    {"kind": first_kind, "filter": first_family},
                    {"kind": second_kind, "filter": second_family},
                ]
                specs.append(
                    {
                        "pipeline_id": pipeline_id,
                        "order": order,
                        "first_kind": first_kind,
                        "first_family": first_family,
                        "second_kind": second_kind,
                        "second_family": second_family,
                        "steps": steps,
                    }
                )
    return specs


def _pipeline_tuning_config(profile: dict, sample_ids: list[str]) -> dict:
    return {
        **_stage_v_config(profile, ("V3_brighten_then_denoise", "V4_denoise_then_brighten")),
        "tuning_condition": "dark_noisy",
        "tuning_sample_ids": sample_ids,
        "tuning_sample_count": len(sample_ids),
        "pipeline_family_top_k": PIPELINE_FAMILY_TOP_K,
        "pipeline_param_top_k": PIPELINE_PARAM_TOP_K,
        "pipeline_tuning_max_images": PIPELINE_TUNING_MAX_IMAGES,
    }


def _pipeline_tuning_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    profile = {"tuning_max_images": PIPELINE_TUNING_MAX_IMAGES}
    rows = select_tuning_rows(manifest, profile)
    return rows


def _load_pipeline_tuning_summary_if_valid(profile: dict) -> dict | None:
    if not PIPELINE_TUNING_SUMMARY_PATH.exists():
        return None
    summary = load_json(PIPELINE_TUNING_SUMMARY_PATH)
    params_paths = [
        _pipeline_params_path(spec["pipeline_id"]) for spec in build_pipeline_specs()
    ]
    if not all(path.exists() for path in params_paths):
        return None
    sample_ids = summary.get("tuning_sample_ids", [])
    config = _pipeline_tuning_config(profile, sample_ids)
    if config_hash(config) != summary.get("config_hash"):
        return None
    return summary


def run_stage_v_pipeline_tuning(
    profile: dict | str | None = None,
    force: bool = False,
) -> dict:
    """Tune best params for four ordered classical pipelines on validation dark+noisy data."""
    from src.config import get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    if not force:
        cached = _load_pipeline_tuning_summary_if_valid(profile)
        if cached is not None:
            logger.info("Stage V pipeline tuning already up to date; reusing artifacts")
            return cached

    ensure_dir(PIPELINE_TUNING_DIR)
    manifest = load_prepared_manifest()
    rows = _pipeline_tuning_rows(manifest)
    pairs = _load_validation_pairs(rows, "dark_noisy", PRIMARY_STRENGTH)
    targets = [pair["target"] for pair in pairs]
    device = get_device(profile["device"])
    tuning_summary = load_json(TUNING_DIR / "summary.json")
    specs = build_pipeline_specs(tuning_summary)
    sample_ids = rows["image_id"].tolist()
    config = _pipeline_tuning_config(profile, sample_ids)

    all_candidate_frames = []
    selected_records = []
    for spec in specs:
        pipeline_id = spec["pipeline_id"]
        first_candidates = _top_parameters_for_family(
            spec["first_kind"], spec["first_family"], PIPELINE_PARAM_TOP_K
        )
        second_candidates = _top_parameters_for_family(
            spec["second_kind"], spec["second_family"], PIPELINE_PARAM_TOP_K
        )
        logger.info(
            "Tuning pipeline %s (%d x %d candidates on %d validation images)",
            pipeline_id,
            len(first_candidates),
            len(second_candidates),
            len(pairs),
        )
        records = []
        for first_params in first_candidates:
            first_params_json = json.dumps(first_params, sort_keys=True)
            intermediates = [
                _apply_filter(spec["first_kind"], spec["first_family"], pair["input"], first_params)
                for pair in pairs
            ]
            for second_params in second_candidates:
                second_params_json = json.dumps(second_params, sort_keys=True)
                start = time.perf_counter()
                predictions = [
                    _apply_filter(
                        spec["second_kind"], spec["second_family"], image, second_params
                    )
                    for image in intermediates
                ]
                psnr_values = np.asarray(
                    [psnr(pred, target) for pred, target in zip(predictions, targets)]
                )
                ssim_values = np.asarray(
                    [ssim(pred, target) for pred, target in zip(predictions, targets)]
                )
                lpips_values = lpips_distance_batch(
                    predictions, targets, device=device, batch_size=4
                )
                elapsed = time.perf_counter() - start
                record = {
                    "pipeline_id": pipeline_id,
                    "order": spec["order"],
                    "first_kind": spec["first_kind"],
                    "first_filter": spec["first_family"],
                    "first_params_json": first_params_json,
                    "second_kind": spec["second_kind"],
                    "second_filter": spec["second_family"],
                    "second_params_json": second_params_json,
                    "params_json": json.dumps(
                        [
                            {
                                "kind": spec["first_kind"],
                                "filter": spec["first_family"],
                                "params": first_params,
                            },
                            {
                                "kind": spec["second_kind"],
                                "filter": spec["second_family"],
                                "params": second_params,
                            },
                        ],
                        sort_keys=True,
                    ),
                    "mean_psnr": float(np.mean(psnr_values)),
                    "std_psnr": float(np.std(psnr_values)),
                    "mean_ssim": float(np.mean(ssim_values)),
                    "std_ssim": float(np.std(ssim_values)),
                    "mean_lpips": float(np.mean(lpips_values)),
                    "std_lpips": float(np.std(lpips_values)),
                    "n_images": int(len(pairs)),
                    "elapsed_s": float(elapsed),
                }
                records.append(record)
                logger.info(
                    "%s candidate: PSNR %.3f SSIM %.4f LPIPS %.4f",
                    pipeline_id,
                    record["mean_psnr"],
                    record["mean_ssim"],
                    record["mean_lpips"],
                )
        ranked = _rank_metrics(pd.DataFrame(records)).sort_values(
            ["mean_rank", "mean_psnr"], ascending=[True, False]
        ).reset_index(drop=True)
        ranked["is_selected"] = False
        ranked.loc[0, "is_selected"] = True
        ranked["condition"] = f"dark_noisy_{PRIMARY_STRENGTH}"
        ranked["scan_order"] = spec["order"]
        ranked.to_csv(PIPELINE_TUNING_DIR / f"{pipeline_id}.csv", index=False)
        all_candidate_frames.append(ranked)
        best = ranked.iloc[0]
        first_params = json.loads(best["first_params_json"])
        second_params = json.loads(best["second_params_json"])
        params_path = _pipeline_params_path(pipeline_id)
        steps = [
            {
                "kind": spec["first_kind"],
                "filter": spec["first_family"],
                "params": first_params,
            },
            {
                "kind": spec["second_kind"],
                "filter": spec["second_family"],
                "params": second_params,
            },
        ]
        save_json(
            {
                "pipeline": pipeline_id,
                "order": spec["order"],
                "steps": steps,
                "input_condition": "dark_noisy",
                "noise_strength": PRIMARY_STRENGTH,
                "target": "clean_normal",
                "validation": {
                    "psnr_mean": float(best["mean_psnr"]),
                    "psnr_std": float(best["std_psnr"]),
                    "ssim_mean": float(best["mean_ssim"]),
                    "ssim_std": float(best["std_ssim"]),
                    "lpips_mean": float(best["mean_lpips"]),
                    "lpips_std": float(best["std_lpips"]),
                    "within_pipeline_rank_psnr": float(best["rank_psnr"]),
                    "within_pipeline_rank_ssim": float(best["rank_ssim"]),
                    "within_pipeline_rank_lpips": float(best["rank_lpips"]),
                    "within_pipeline_mean_rank": float(best["mean_rank"]),
                    "rank_scope": "within_pipeline",
                    "n_images": int(best["n_images"]),
                },
                "selection_rule": (
                    "within-pipeline mean rank across PSNR, SSIM, LPIPS; PSNR tie-break; "
                    "candidate pools from top validation-ranked Stage III parameters"
                ),
                "candidates_tested": int(len(ranked)),
                "tuning_sample_count": int(len(rows)),
                "tuning_sample_ids": sample_ids,
                "profile": profile["name"],
                "seed": SEED,
            },
            params_path,
        )
        selected_records.append(
            {
                "pipeline_id": pipeline_id,
                "order": spec["order"],
                "steps": steps,
                "psnr_mean": float(best["mean_psnr"]),
                "ssim_mean": float(best["mean_ssim"]),
                "lpips_mean": float(best["mean_lpips"]),
                "within_pipeline_mean_rank": float(best["mean_rank"]),
                "params_path": _relative_path(params_path),
            }
        )
    combined = pd.concat(all_candidate_frames, ignore_index=True)
    combined.to_csv(PIPELINE_TUNING_CSV_PATH, index=False)
    summary = {
        "status": "complete",
        "config_hash": config_hash(config),
        "config": config,
        "tuning_condition": "dark_noisy",
        "noise_strength": PRIMARY_STRENGTH,
        "tuning_sample_count": int(len(rows)),
        "tuning_sample_ids": sample_ids,
        "top_enhancement_families": select_top_filter_families(
            tuning_summary, "enhancement", PIPELINE_FAMILY_TOP_K
        ),
        "top_denoising_families": select_top_filter_families(
            tuning_summary, "denoising", PIPELINE_FAMILY_TOP_K
        ),
        "selected_pipelines": selected_records,
        "selection_source": (
            "Validation-only Stage III tuning summary global mean rank selects top-2 "
            "enhancement and denoising families; pipeline parameters are then tuned "
            "on the deterministic 12-image validation fold-0 dark+noisy subset."
        ),
    }
    save_json(summary, PIPELINE_TUNING_SUMMARY_PATH)
    return summary


MIXED_PIPELINE_TUNING_DIR = MIXED_TUNING_RESULTS / "pipeline_tuning"
MIXED_PIPELINE_TUNING_SUMMARY_PATH = MIXED_TUNING_RESULTS / "pipeline_tuning_summary.json"
MIXED_PIPELINE_TUNING_CSV_PATH = MIXED_TUNING_RESULTS / "pipeline_tuning.csv"


def _mixed_pipeline_params_path(pipeline_id: str) -> Path:
    return MIXED_PARAMS / "pipelines" / pipeline_id / "dark_noisy_mixed.json"


def _mixed_top_parameters_for_family(
    kind: str, family: str, top_k: int = 2
) -> list[dict]:
    csv_name = (
        "enhancement_dark_noisy_mixed.csv"
        if kind == "enhancement"
        else "denoising_noisy_only_mixed.csv"
    )
    path = MIXED_TUNING_RESULTS / csv_name
    if not path.exists() and kind == "enhancement":
        fallback = MIXED_TUNING_RESULTS / "enhancement_dark.csv"
        if fallback.exists():
            path = fallback
    if not path.exists():
        raise FileNotFoundError(f"Missing mixed Stage III tuning results: {path}")
    frame = pd.read_csv(path)
    subset = frame.loc[frame["family"] == family].copy()
    subset = subset.sort_values(
        ["within_family_mean_rank", "mean_psnr"], ascending=[True, False]
    )
    params = []
    seen = set()
    for value in subset["params_json"].tolist():
        if value in seen:
            continue
        seen.add(value)
        params.append(json.loads(value))
        if len(params) >= top_k:
            break
    if not params:
        raise ValueError(f"No mixed tuned parameters found for {kind}/{family}")
    return params


def _mixed_pipeline_tuning_config(profile: dict, sample_ids: list[str]) -> dict:
    return {
        "seed": SEED,
        "profile": profile["name"],
        "protocol": MIXED_NOISE_PROTOCOL,
        "noise_strengths": list(MIXED_STRENGTHS),
        "tuning_condition": "dark_noisy",
        "tuning_sample_ids": sample_ids,
        "tuning_sample_count": len(sample_ids),
        "pipeline_family_top_k": PIPELINE_FAMILY_TOP_K,
        "pipeline_param_top_k": PIPELINE_PARAM_TOP_K,
        "pipeline_tuning_max_images": PIPELINE_TUNING_MAX_IMAGES,
        "refinement": "bounded_local_perturbation_around_best_pipeline_candidate",
        "selection_rule": (
            "within-pipeline mean rank across equal-weight mixed PSNR, SSIM, LPIPS; "
            "PSNR tie-break; worst-strength metrics reported as secondary diagnostics"
        ),
    }


def _load_mixed_pipeline_tuning_summary_if_valid(profile: dict) -> dict | None:
    if not MIXED_PIPELINE_TUNING_SUMMARY_PATH.exists():
        return None
    summary = load_json(MIXED_PIPELINE_TUNING_SUMMARY_PATH)
    mixed_tuning_summary_path = MIXED_TUNING_RESULTS / "summary.json"
    if not mixed_tuning_summary_path.exists():
        return None
    mixed_tuning_summary = load_json(mixed_tuning_summary_path)
    try:
        specs = build_pipeline_specs(mixed_tuning_summary)
    except (KeyError, ValueError):
        return None
    params_paths = [_mixed_pipeline_params_path(spec["pipeline_id"]) for spec in specs]
    if not all(path.exists() for path in params_paths):
        return None
    sample_ids = summary.get("tuning_sample_ids", [])
    config = _mixed_pipeline_tuning_config(profile, sample_ids)
    if config_hash(config) != summary.get("config_hash"):
        return None
    return summary


def run_mixed_pipeline_tuning(
    profile: dict | str | None = None,
    force: bool = False,
) -> dict:
    """Tune ordered classical pipelines on balanced mixed dark+noisy validation data."""
    from src.config import get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    if not force:
        cached = _load_mixed_pipeline_tuning_summary_if_valid(profile)
        if cached is not None:
            logger.info("Mixed pipeline tuning already up to date; reusing artifacts")
            return cached

    mixed_tuning_summary_path = MIXED_TUNING_RESULTS / "summary.json"
    if not mixed_tuning_summary_path.exists():
        from src.filters.tuning import run_mixed_tuning

        run_mixed_tuning(force=False, profile=profile)
    tuning_summary = load_json(mixed_tuning_summary_path)
    ensure_dir(MIXED_PIPELINE_TUNING_DIR)
    manifest = load_prepared_manifest()
    rows = _pipeline_tuning_rows(manifest)
    pairs_by_strength = _load_validation_pairs_by_strength(
        rows, "dark_noisy", MIXED_STRENGTHS
    )
    device = get_device(profile["device"])
    specs = build_pipeline_specs(tuning_summary)
    sample_ids = rows["image_id"].tolist()
    config = _mixed_pipeline_tuning_config(profile, sample_ids)

    all_candidate_frames = []
    selected_records = []
    for spec in specs:
        pipeline_id = spec["pipeline_id"]
        first_candidates = _mixed_top_parameters_for_family(
            spec["first_kind"], spec["first_family"], PIPELINE_PARAM_TOP_K
        )
        second_candidates = _mixed_top_parameters_for_family(
            spec["second_kind"], spec["second_family"], PIPELINE_PARAM_TOP_K
        )
        logger.info(
            "Tuning mixed pipeline %s (%d x %d candidates across %d strengths)",
            pipeline_id,
            len(first_candidates),
            len(second_candidates),
            len(MIXED_STRENGTHS),
        )
        records = []
        seen_pairs = set()

        def evaluate_pair(first_params: dict, second_params: dict) -> None:
            first_params_json = json.dumps(first_params, sort_keys=True)
            second_params_json = json.dumps(second_params, sort_keys=True)
            pair_key = (first_params_json, second_params_json)
            if pair_key in seen_pairs:
                return
            seen_pairs.add(pair_key)
            pipeline_params = [
                {
                    "kind": spec["first_kind"],
                    "filter": spec["first_family"],
                    "params": first_params,
                },
                {
                    "kind": spec["second_kind"],
                    "filter": spec["second_family"],
                    "params": second_params,
                },
            ]

            def predictor(image: np.ndarray) -> np.ndarray:
                intermediate = _apply_filter(
                    spec["first_kind"], spec["first_family"], image, first_params
                )
                return _apply_filter(
                    spec["second_kind"],
                    spec["second_family"],
                    intermediate,
                    second_params,
                )

            record = _evaluate_predictor_mixed(
                pairs_by_strength,
                predictor,
                device,
                pipeline_id,
                pipeline_params,
            )
            record.update(
                {
                    "pipeline_id": pipeline_id,
                    "order": spec["order"],
                    "first_kind": spec["first_kind"],
                    "first_filter": spec["first_family"],
                    "first_params_json": first_params_json,
                    "second_kind": spec["second_kind"],
                    "second_filter": spec["second_family"],
                    "second_params_json": second_params_json,
                }
            )
            records.append(record)
            logger.info(
                "mixed %s candidate: PSNR %.3f SSIM %.4f LPIPS %.4f",
                pipeline_id,
                record["mean_psnr"],
                record["mean_ssim"],
                record["mean_lpips"],
            )

        for first_params in first_candidates:
            for second_params in second_candidates:
                evaluate_pair(first_params, second_params)
        ranked = _rank_mixed_candidates(pd.DataFrame(records)).sort_values(
            ["mean_rank", "mean_psnr"], ascending=[True, False]
        ).reset_index(drop=True)
        best_coarse = ranked.iloc[0]
        best_first = json.loads(best_coarse["first_params_json"])
        best_second = json.loads(best_coarse["second_params_json"])
        first_refined = _mixed_refinement_candidates(
            spec["first_kind"], spec["first_family"], best_first
        )
        second_refined = _mixed_refinement_candidates(
            spec["second_kind"], spec["second_family"], best_second
        )
        for refined_first in first_refined:
            evaluate_pair(refined_first, best_second)
        for refined_second in second_refined:
            evaluate_pair(best_first, refined_second)
        ranked = _rank_mixed_candidates(pd.DataFrame(records)).sort_values(
            ["mean_rank", "mean_psnr"], ascending=[True, False]
        ).reset_index(drop=True)
        ranked["is_selected"] = False
        ranked.loc[0, "is_selected"] = True
        ranked["condition"] = "dark_noisy_mixed"
        ranked["scan_order"] = spec["order"]
        ranked.to_csv(MIXED_PIPELINE_TUNING_DIR / f"{pipeline_id}.csv", index=False)
        all_candidate_frames.append(ranked)
        best = ranked.iloc[0]
        first_params = json.loads(best["first_params_json"])
        second_params = json.loads(best["second_params_json"])
        steps = [
            {
                "kind": spec["first_kind"],
                "filter": spec["first_family"],
                "params": first_params,
            },
            {
                "kind": spec["second_kind"],
                "filter": spec["second_family"],
                "params": second_params,
            },
        ]
        params_path = _mixed_pipeline_params_path(pipeline_id)
        save_json(
            {
                "pipeline": pipeline_id,
                "order": spec["order"],
                "steps": steps,
                "input_condition": "dark_noisy",
                "noise_strength": MIXED_STRENGTH,
                "noise_strengths": list(MIXED_STRENGTHS),
                "protocol": MIXED_NOISE_PROTOCOL,
                "target": "clean_normal",
                "validation": {
                    "psnr_mean": float(best["mean_psnr"]),
                    "psnr_std": float(best["std_psnr"]),
                    "ssim_mean": float(best["mean_ssim"]),
                    "ssim_std": float(best["std_ssim"]),
                    "lpips_mean": float(best["mean_lpips"]),
                    "lpips_std": float(best["std_lpips"]),
                    "worst_psnr": float(best.get("worst_psnr", best["mean_psnr"])),
                    "worst_psnr_strength": best.get("worst_psnr_strength"),
                    "worst_ssim": float(best.get("worst_ssim", best["mean_ssim"])),
                    "worst_ssim_strength": best.get("worst_ssim_strength"),
                    "worst_lpips": float(best.get("worst_lpips", best["mean_lpips"])),
                    "worst_lpips_strength": best.get("worst_lpips_strength"),
                    "within_pipeline_rank_psnr": float(best["rank_psnr"]),
                    "within_pipeline_rank_ssim": float(best["rank_ssim"]),
                    "within_pipeline_rank_lpips": float(best["rank_lpips"]),
                    "within_pipeline_mean_rank": float(best["mean_rank"]),
                    "worst_strength_mean_rank": float(
                        best.get("worst_strength_mean_rank", best["mean_rank"])
                    ),
                    "rank_scope": "within_pipeline",
                    "n_images": int(best["n_images"]),
                },
                "selection_rule": (
                    "within-pipeline mean rank across equal-weight mixed PSNR, SSIM, LPIPS; "
                    "PSNR tie-break; candidate pools from top mixed tuning parameters"
                ),
                "candidates_tested": int(len(ranked)),
                "tuning_sample_count": int(len(rows)),
                "tuning_sample_ids": sample_ids,
                "profile": profile["name"],
                "seed": SEED,
            },
            params_path,
        )
        selected_records.append(
            {
                "pipeline_id": pipeline_id,
                "order": spec["order"],
                "steps": steps,
                "psnr_mean": float(best["mean_psnr"]),
                "ssim_mean": float(best["mean_ssim"]),
                "lpips_mean": float(best["mean_lpips"]),
                "worst_psnr": float(best.get("worst_psnr", best["mean_psnr"])),
                "worst_psnr_strength": best.get("worst_psnr_strength"),
                "worst_ssim": float(best.get("worst_ssim", best["mean_ssim"])),
                "worst_ssim_strength": best.get("worst_ssim_strength"),
                "worst_lpips": float(best.get("worst_lpips", best["mean_lpips"])),
                "worst_lpips_strength": best.get("worst_lpips_strength"),
                "within_pipeline_mean_rank": float(best["mean_rank"]),
                "params_path": _relative_path(params_path),
            }
        )
    combined = pd.concat(all_candidate_frames, ignore_index=True)
    combined.to_csv(MIXED_PIPELINE_TUNING_CSV_PATH, index=False)
    summary = {
        "status": "complete",
        "protocol": MIXED_NOISE_PROTOCOL,
        "noise_strengths": list(MIXED_STRENGTHS),
        "config_hash": config_hash(config),
        "config": config,
        "tuning_condition": "dark_noisy",
        "noise_strength": MIXED_STRENGTH,
        "tuning_sample_count": int(len(rows)),
        "tuning_sample_ids": sample_ids,
        "top_enhancement_families": select_top_filter_families(
            tuning_summary, "enhancement", PIPELINE_FAMILY_TOP_K
        ),
        "top_denoising_families": select_top_filter_families(
            tuning_summary, "denoising", PIPELINE_FAMILY_TOP_K
        ),
        "selected_pipelines": selected_records,
        "selection_source": (
            "Validation-only mixed Stage III tuning summary global mean rank selects top-2 "
            "enhancement and denoising families; pipeline parameters are tuned on the "
            "deterministic 12-image validation fold-0 balanced mixed dark+noisy subset."
        ),
    }
    save_json(summary, MIXED_PIPELINE_TUNING_SUMMARY_PATH)
    return summary


def run_mixed_classical_tuning(
    profile: dict | str | None = None,
    force: bool = False,
) -> dict:
    """Run mixed filter tuning and mixed pipeline tuning as one Stage III extension."""
    from src.filters.tuning import run_mixed_tuning

    tuning_summary = run_mixed_tuning(force=force, profile=profile)
    pipeline_summary = run_mixed_pipeline_tuning(profile=profile, force=force)
    return {"tuning": tuning_summary, "pipeline_tuning": pipeline_summary}


def _variant_short_name(candidate: str) -> str:
    return str(candidate).split("_", 1)[0]


def _network_variant(
    network: str,
    candidate: str,
    noise_protocol: str | None = None,
) -> dict:
    variants = (
        MIXED_NETWORK_VARIANTS
        if _is_mixed_noise_protocol(noise_protocol)
        else NETWORK_VARIANTS
    )
    return variants[(network, candidate)]


def _network_details(
    network: str,
    candidate: str,
    noise_protocol: str | None = None,
) -> dict:
    variant = _network_variant(network, candidate, noise_protocol)
    return {
        "method_type": "network_ensemble",
        "network": network,
        "candidate": candidate,
        "role": variant["role"],
        "source_protocol": (
            MIXED_NOISE_PROTOCOL
            if _is_mixed_noise_protocol(noise_protocol)
            else "medium"
        ),
        "ensemble_path": _relative_path(variant["ensemble_path"]),
    }


def _get_ensemble(
    network: str,
    candidate: str,
    device,
    noise_protocol: str | None = None,
):
    from src.models.ensemble import load_ensemble

    variant = _network_variant(network, candidate, noise_protocol)
    key = (network, str(variant["ensemble_path"]), str(device))
    if key not in _ENSEMBLE_CACHE:
        _ENSEMBLE_CACHE[key] = load_ensemble(
            network,
            device=device,
            ensemble_path=variant["ensemble_path"],
        )
    return _ENSEMBLE_CACHE[key]


def _make_filter_callable(kind: str, family: str, params: dict):
    def run(image: np.ndarray) -> np.ndarray:
        return _apply_filter(kind, family, image, params)

    return run


def _make_pipeline_callable(steps: list[dict]):
    def run(image: np.ndarray) -> np.ndarray:
        output = image
        for step in steps:
            output = _apply_filter(step["kind"], step["filter"], output, step["params"])
        return output

    return run


def _make_network_callable(
    network: str,
    candidate: str,
    device,
    use_amp: bool,
    noise_protocol: str | None = None,
):
    def run(image: np.ndarray) -> np.ndarray:
        ensemble = _get_ensemble(network, candidate, device, noise_protocol)
        return ensemble.predict(image, use_amp=use_amp)

    return run


def _make_network_batch_callable(
    network: str,
    candidate: str,
    device,
    use_amp: bool,
    noise_protocol: str | None = None,
):
    def run_batch(images: list[np.ndarray]) -> list[np.ndarray]:
        ensemble = _get_ensemble(network, candidate, device, noise_protocol)
        return ensemble.predict_many(
            images, use_amp=use_amp, batch_size=NETWORK_EVAL_BATCH_SIZE
        )

    return run_batch


def build_scenario_methods(
    scenario_id: str,
    profile: dict | None = None,
    noise_protocol: str | None = None,
) -> list[dict]:
    """Construct all method definitions and callables for one Stage V scenario."""
    from src.config import get_profile

    if scenario_id not in SCENARIO_DEFINITIONS:
        raise ValueError(f"Unknown Stage V scenario: {scenario_id}")
    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    definition = SCENARIO_DEFINITIONS[scenario_id]
    device = get_device(profile["device"])
    use_amp = bool(profile.get("mixed_precision", False)) and device.type == "cuda"
    mixed_protocol = _is_mixed_noise_protocol(noise_protocol)
    methods: list[dict] = []

    if definition["classical_kind"] is not None:
        kind = definition["classical_kind"]
        families = (
            ENHANCEMENT_FILTERS if kind == "enhancement" else DENOISING_FILTERS
        )
        if mixed_protocol:
            condition_tag = "dark" if kind == "enhancement" else f"noisy_only_{MIXED_STRENGTH}"
        else:
            condition_tag = "dark" if kind == "enhancement" else f"noisy_only_{PRIMARY_STRENGTH}"
        for family in families:
            params = _load_filter_params(
                kind, family, condition_tag, noise_protocol=noise_protocol
            )
            params_path = _protocol_params_path(
                kind, family, condition_tag, noise_protocol=noise_protocol
            )
            methods.append(
                {
                    "method": f"classical_{family}",
                    "method_label": DESCRIPTIONS.get(family, family),
                    "short_label": SHORT_FILTER_LABELS.get(family, family),
                    "group": "classical",
                    "family": family,
                    "details": {
                        "method_type": "classical_filter",
                        "kind": kind,
                        "filter": family,
                        "params": params,
                        "params_path": _relative_path(params_path),
                        "source_protocol": (
                            MIXED_NOISE_PROTOCOL if mixed_protocol else "medium"
                        ),
                    },
                    "callable": _make_filter_callable(kind, family, params),
                }
            )
    else:
        order = definition["pipeline_order"]
        if mixed_protocol:
            tuning_summary_path = MIXED_TUNING_RESULTS / "summary.json"
            if not tuning_summary_path.exists():
                raise FileNotFoundError(
                    f"Missing mixed Stage III tuning summary: {tuning_summary_path}"
                )
            pipeline_specs = build_pipeline_specs(load_json(tuning_summary_path))
        else:
            pipeline_specs = build_pipeline_specs()
        for spec in pipeline_specs:
            if spec["order"] != order:
                continue
            params_path = _protocol_pipeline_params_path(
                spec["pipeline_id"], noise_protocol=noise_protocol
            )
            if not params_path.exists():
                if mixed_protocol:
                    run_mixed_pipeline_tuning(profile=profile, force=False)
                else:
                    run_stage_v_pipeline_tuning(profile=profile, force=False)
            payload = load_json(params_path)
            steps = payload["steps"]
            first_short = SHORT_FILTER_LABELS.get(steps[0]["filter"], steps[0]["filter"])
            second_short = SHORT_FILTER_LABELS.get(steps[1]["filter"], steps[1]["filter"])
            methods.append(
                {
                    "method": f"pipeline_{spec['pipeline_id']}",
                    "method_label": f"{first_short} then {second_short}",
                    "short_label": f"{first_short} then {second_short}",
                    "group": "pipeline",
                    "family": "pipeline",
                    "details": {
                        "method_type": "classical_pipeline",
                        "pipeline_id": spec["pipeline_id"],
                        "order": spec["order"],
                        "steps": steps,
                        "params_path": _relative_path(params_path),
                        "source_protocol": (
                            MIXED_NOISE_PROTOCOL if mixed_protocol else "medium"
                        ),
                    },
                    "callable": _make_pipeline_callable(steps),
                }
            )

    network_entries: list[tuple[tuple, str | None, bool, str]] = []
    if mixed_protocol:
        for entry in MIXED_SCENARIO_NETWORKS[scenario_id]:
            network_entries.append((entry, MIXED_NOISE_PROTOCOL, False, "_mixed"))
        for entry in SCENARIO_NETWORKS[scenario_id]:
            network_entries.append((entry, None, True, ""))
    else:
        for entry in SCENARIO_NETWORKS[scenario_id]:
            network_entries.append((entry, None, False, ""))

    for entry, variant_protocol, is_reference, method_suffix in network_entries:
        if len(entry) == 2:
            network, candidate = entry
            short = _variant_short_name(candidate)
            variant = _network_variant(network, candidate, variant_protocol)
            method_label = (
                f"Medium-trained {variant['label']}"
                if is_reference
                else variant["label"]
            )
            short_label = (
                f"Medium {variant['short_label']}"
                if is_reference
                else variant["short_label"]
            )
            details = _network_details(network, candidate, variant_protocol)
            if is_reference:
                details["reference_baseline"] = True
            if (
                mixed_protocol
                and not is_reference
                and (scenario_id, network, candidate)
                in MIXED_OUT_OF_CONDITION_NETWORKS
            ):
                details["out_of_condition"] = True
                method_label = f"{method_label} (out-of-condition reference)"
            methods.append(
                {
                    "method": f"cnn_{network}_{short}{method_suffix}",
                    "method_label": method_label,
                    "short_label": short_label,
                    "group": "network",
                    "family": network,
                    "details": details,
                    "callable": _make_network_callable(
                        network,
                        candidate,
                        device,
                        use_amp,
                        variant_protocol,
                    ),
                    "batch_callable": _make_network_batch_callable(
                        network,
                        candidate,
                        device,
                        use_amp,
                        variant_protocol,
                    ),
                }
            )
        else:
            first_network, second_network, candidate = entry
            short = _variant_short_name(candidate)
            first_variant = _network_variant(
                first_network, candidate, variant_protocol
            )
            second_variant = _network_variant(
                second_network, candidate, variant_protocol
            )
            first_callable = _make_network_callable(
                first_network, candidate, device, use_amp, variant_protocol
            )
            second_callable = _make_network_callable(
                second_network, candidate, device, use_amp, variant_protocol
            )
            first_batch_callable = _make_network_batch_callable(
                first_network, candidate, device, use_amp, variant_protocol
            )
            second_batch_callable = _make_network_batch_callable(
                second_network, candidate, device, use_amp, variant_protocol
            )

            def run_cascade(image: np.ndarray, first=first_callable, second=second_callable):
                return second(first(image))

            def run_cascade_batch(
                images: list[np.ndarray],
                first=first_batch_callable,
                second=second_batch_callable,
            ):
                return second(first(images))

            method_label = (
                f"{first_variant['label'].replace(' ensemble', '')} then "
                f"{second_variant['short_label']} ensemble"
            )
            short_label = (
                f"{first_variant['short_label']} then {second_variant['short_label']}"
            )
            if is_reference:
                method_label = f"Medium-trained {method_label}"
                short_label = f"Medium {short_label}"
            first_details = _network_details(
                first_network, candidate, variant_protocol
            )
            second_details = _network_details(
                second_network, candidate, variant_protocol
            )
            if is_reference:
                first_details["reference_baseline"] = True
                second_details["reference_baseline"] = True
            methods.append(
                {
                    "method": f"cnn_{first_network}_then_{second_network}_{short}{method_suffix}",
                    "method_label": method_label,
                    "short_label": short_label,
                    "group": "network",
                    "family": "cascade",
                    "details": {
                        "method_type": "network_cascade",
                        "steps": [first_details, second_details],
                    },
                    "callable": run_cascade,
                    "batch_callable": run_cascade_batch,
                }
            )
    return methods


def _load_test_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = manifest.loc[manifest["split"] == "test"].copy()
    rows = rows.sort_values("image_id").reset_index(drop=True)
    if len(rows) != 215:
        logger.warning("Expected 215 locked test images; found %d", len(rows))
    return rows


def _method_public_info(method: dict) -> dict:
    return {
        "method": method["method"],
        "method_label": method["method_label"],
        "short_label": method["short_label"],
        "group": method["group"],
        "family": method["family"],
        "details": method["details"],
    }


def _aggregate_method_rows(
    records: list[dict],
    methods: list[dict],
    timings: dict[str, dict],
) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    aggregate_rows = []
    source_order = sorted(frame["dataset_source"].unique().tolist())
    for order, method in enumerate(methods):
        method_id = method["method"]
        subset = frame.loc[frame["method"] == method_id]
        groups = [("overall", subset)]
        groups.extend((source, subset.loc[subset["dataset_source"] == source]) for source in source_order)
        for source, group in groups:
            row = {
                "scenario": group["scenario"].iloc[0],
                "method": method_id,
                "method_label": method["method_label"],
                "short_label": method["short_label"],
                "group": method["group"],
                "family": method["family"],
                "method_order": order,
                "dataset_source": source,
                "n_images": int(len(group)),
                "inference_ms": float(timings[method_id]["time_ms"]),
            }
            for metric in ("psnr", "ssim", "lpips"):
                values = group[metric].astype(float)
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = float(np.std(values.to_numpy(dtype=float), ddof=0))
            aggregate_rows.append(row)
    return pd.DataFrame(aggregate_rows)


def _method_cache_paths(
    scenario_id: str,
    method: dict,
    noise_strength: str = PRIMARY_STRENGTH,
    noise_protocol: str | None = None,
) -> tuple[Path, Path]:
    if noise_strength == PRIMARY_STRENGTH:
        stem = f"{scenario_id}__{method['method']}"
    else:
        stem = f"{scenario_id}__{noise_strength}__{method['method']}"
    cache_dir = _stage_v_dir(noise_protocol) / "method_cache"
    return cache_dir / f"{stem}.csv", cache_dir / f"{stem}.json"


def _method_cache_signature(
    scenario_id: str,
    method: dict,
    profile: dict,
    test_rows: pd.DataFrame,
    noise_strength: str = PRIMARY_STRENGTH,
    noise_protocol: str | None = None,
) -> str:
    payload = {
        "scenario": scenario_id,
        "method": _method_public_info(method),
        "profile": profile["name"],
        "seed": SEED,
        "test_ids": test_rows["image_id"].tolist(),
        "timing_warmup": TIMING_WARMUP,
        "timing_repeats": TIMING_REPEATS,
    }
    if noise_strength != PRIMARY_STRENGTH:
        payload["noise_strength"] = noise_strength
    if _is_mixed_noise_protocol(noise_protocol):
        payload["noise_protocol"] = MIXED_NOISE_PROTOCOL
    return config_hash(payload)


def _load_cached_method(
    scenario_id: str,
    method: dict,
    signature: str,
    noise_strength: str = PRIMARY_STRENGTH,
    noise_protocol: str | None = None,
) -> tuple[pd.DataFrame, dict] | None:
    csv_path, meta_path = _method_cache_paths(
        scenario_id, method, noise_strength, noise_protocol
    )
    if not csv_path.exists() or not meta_path.exists():
        return None
    meta = load_json(meta_path)
    if meta.get("signature") != signature:
        return None
    frame = pd.read_csv(csv_path)
    timing = meta["timing"]
    return frame, timing


def _save_cached_method(
    scenario_id: str,
    method: dict,
    signature: str,
    frame: pd.DataFrame,
    timing: dict,
    noise_strength: str = PRIMARY_STRENGTH,
    noise_protocol: str | None = None,
) -> None:
    cache_dir = _stage_v_dir(noise_protocol) / "method_cache"
    ensure_dir(cache_dir)
    csv_path, meta_path = _method_cache_paths(
        scenario_id, method, noise_strength, noise_protocol
    )
    frame.to_csv(csv_path, index=False)
    save_json(
        {
            "signature": signature,
            "scenario": scenario_id,
            "method": method["method"],
            "noise_strength": noise_strength,
            "noise_protocol": (
                MIXED_NOISE_PROTOCOL if _is_mixed_noise_protocol(noise_protocol) else "medium"
            ),
            "timing": timing,
        },
        meta_path,
    )


def _worker_filter_params(filter_name: str, params: dict) -> dict:
    if filter_name == "bm3d":
        return {**params, "num_threads": ROBUSTNESS_BM3D_THREADS}
    return params


def _classical_prediction_spec(method: dict) -> dict | None:
    details = method.get("details", {})
    method_type = details.get("method_type")
    if method_type == "classical_filter":
        return {
            "method_type": method_type,
            "kind": details["kind"],
            "filter": details["filter"],
            "params": _worker_filter_params(details["filter"], details["params"]),
        }
    if method_type == "classical_pipeline":
        return {
            "method_type": method_type,
            "steps": [
                {
                    "kind": step["kind"],
                    "filter": step["filter"],
                    "params": _worker_filter_params(step["filter"], step["params"]),
                }
                for step in details["steps"]
            ],
        }
    return None


def _worker_predict_filter(task: tuple[dict, str]) -> np.ndarray:
    spec, input_path = task
    image = load_image_rgb(input_path)
    if spec["method_type"] == "classical_filter":
        return _apply_filter(spec["kind"], spec["filter"], image, spec["params"])
    if spec["method_type"] == "classical_pipeline":
        output = image
        for step in spec["steps"]:
            output = _apply_filter(step["kind"], step["filter"], output, step["params"])
        return output
    raise ValueError(f"Unsupported prediction spec: {spec['method_type']}")


def _parallel_worker_count(task_count: int) -> int:
    override = os.environ.get("STAGE_V_ROBUSTNESS_WORKERS")
    if override:
        requested = max(1, int(override))
    else:
        requested = min(20, os.cpu_count() or 1)
    return max(1, min(requested, task_count))


def _should_parallelize_method(
    method: dict,
    timings_override: dict[str, dict] | None,
    n_images: int,
) -> bool:
    if method.get("batch_callable") or _classical_prediction_spec(method) is None:
        return False
    if not timings_override or method["method"] not in timings_override:
        return False
    if n_images < 4:
        return False
    estimated_seconds = (
        float(timings_override[method["method"]]["time_ms"]) * n_images / 1000.0
    )
    return estimated_seconds > ROBUSTNESS_PARALLEL_THRESHOLD_S


def _predict_method(
    scenario_id: str,
    method: dict,
    input_images: list[np.ndarray],
    input_paths: list[Path],
    timings_override: dict[str, dict] | None,
    executor: ProcessPoolExecutor | None,
) -> tuple[list[np.ndarray], ProcessPoolExecutor | None]:
    if method.get("batch_callable"):
        logger.info(
            "Stage V %s/%s batched inference for %d images",
            scenario_id,
            method["method"],
            len(input_images),
        )
        return method["batch_callable"](input_images), executor
    if _should_parallelize_method(method, timings_override, len(input_images)):
        spec = _classical_prediction_spec(method)
        if executor is None:
            executor = ProcessPoolExecutor(max_workers=_parallel_worker_count(len(input_images)))
        logger.info(
            "Stage V %s/%s parallel inference for %d images",
            scenario_id,
            method["method"],
            len(input_images),
        )
        try:
            predictions = list(
                executor.map(
                    _worker_predict_filter,
                    [(spec, path) for path in input_paths],
                    chunksize=1,
                )
            )
            return predictions, executor
        except Exception as error:  # pragma: no cover - fallback for process issues
            logger.warning(
                "Parallel evaluation failed for %s/%s; falling back to sequential: %s",
                scenario_id,
                method["method"],
                error,
            )
            executor.shutdown(wait=False, cancel_futures=True)
            executor = None
    predictions = []
    for index, image in enumerate(input_images):
        predictions.append(method["callable"](image))
        if (index + 1) % 25 == 0 or index + 1 == len(input_images):
            logger.info(
                "Stage V %s/%s prediction %d/%d",
                scenario_id,
                method["method"],
                index + 1,
                len(input_images),
            )
    return predictions, executor


def _evaluate_methods(
    scenario_id: str,
    test_rows: pd.DataFrame,
    methods: list[dict],
    input_images: list[np.ndarray],
    input_paths: list[Path],
    target_images: list[np.ndarray],
    profile: dict,
    noise_strength: str = PRIMARY_STRENGTH,
    timings_override: dict[str, dict] | None = None,
    force: bool = False,
    noise_protocol: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    device = get_device(profile["device"])
    records: list[dict] = []
    timings: dict[str, dict] = {}
    executor: ProcessPoolExecutor | None = None
    try:
        for method in methods:
            signature = _method_cache_signature(
                scenario_id,
                method,
                profile,
                test_rows,
                noise_strength,
                noise_protocol,
            )
            cached = None if force else _load_cached_method(
                scenario_id,
                method,
                signature,
                noise_strength,
                noise_protocol,
            )
            if cached is not None:
                frame, timing = cached
                logger.info(
                    "Stage V %s/%s/%s loaded from method cache",
                    scenario_id,
                    noise_strength,
                    method["method"],
                )
            else:
                logger.info(
                    "Stage V %s/%s/%s evaluating %d images",
                    scenario_id,
                    noise_strength,
                    method["method"],
                    len(test_rows),
                )
                predictions, executor = _predict_method(
                    scenario_id,
                    method,
                    input_images,
                    input_paths,
                    timings_override,
                    executor,
                )
                psnr_values = [
                    psnr(pred, target) for pred, target in zip(predictions, target_images)
                ]
                ssim_values = [
                    ssim(pred, target) for pred, target in zip(predictions, target_images)
                ]
                lpips_values = lpips_distance_batch(
                    predictions, target_images, device=device, batch_size=8
                )
                frame = pd.DataFrame(
                    [
                        {
                            "scenario": scenario_id,
                            "method": method["method"],
                            "group": method["group"],
                            "family": method["family"],
                            "image_id": row["image_id"],
                            "dataset_source": row["dataset_source"],
                            "psnr": float(psnr_values[index]),
                            "ssim": float(ssim_values[index]),
                            "lpips": float(lpips_values[index]),
                        }
                        for index, (_, row) in enumerate(test_rows.iterrows())
                    ]
                )
                if timings_override and method["method"] in timings_override:
                    timing = timings_override[method["method"]]
                else:
                    timing_image_index = 0
                    timing_device = device if method["group"] == "network" else "cpu"
                    timing_result = time_inference(
                        method["callable"],
                        input_images[timing_image_index],
                        device=timing_device,
                        warmup=TIMING_WARMUP,
                        repeats=TIMING_REPEATS,
                    )
                    timing = {
                        "time_ms": timing_result["time_ms"],
                        "time_mean_ms": timing_result["time_mean_ms"],
                        "time_std_ms": timing_result["time_std_ms"],
                        "warmup": TIMING_WARMUP,
                        "repeats": TIMING_REPEATS,
                        "timing_image_id": str(test_rows.iloc[timing_image_index]["image_id"]),
                        "device": str(timing_device),
                    }
                _save_cached_method(
                    scenario_id,
                    method,
                    signature,
                    frame,
                    timing,
                    noise_strength,
                    noise_protocol,
                )
            if timings_override and method["method"] in timings_override:
                timing = timings_override[method["method"]]
            timings[method["method"]] = timing
            records.extend(frame.to_dict(orient="records"))
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    per_image = pd.DataFrame(records)
    aggregate = _aggregate_method_rows(records, methods, timings)
    return per_image, aggregate, timings


def _prepare_test_rows(profile: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = load_prepared_manifest()
    test_rows = _load_test_rows(manifest)
    if profile.get("max_test_images") is not None:
        test_rows = test_rows.head(int(profile["max_test_images"])).reset_index(drop=True)
        logger.warning(
            "Stage V test evaluation capped to %d images by profile %s",
            len(test_rows),
            profile["name"],
        )
    return manifest, test_rows


def _load_strength_inputs(
    test_rows: pd.DataFrame,
    condition: str,
    noise_strength: str,
) -> tuple[str, list[np.ndarray], list[Path], list[np.ndarray]]:
    input_column = get_input_column(condition, noise_strength)
    input_paths = [
        resolve_dataset_path(row[input_column]) for _, row in test_rows.iterrows()
    ]
    input_images = [load_image_rgb(path) for path in input_paths]
    target_images = [
        load_image_rgb(resolve_dataset_path(row["clean_path"]))
        for _, row in test_rows.iterrows()
    ]
    return input_column, input_images, input_paths, target_images


def _public_methods_with_timings(
    methods: list[dict], timings: dict[str, dict]
) -> list[dict]:
    public_methods = []
    for method in methods:
        info = _method_public_info(method)
        info["timing"] = timings[method["method"]]
        public_methods.append(info)
    return public_methods


def _summary_metric_dict(records: pd.DataFrame) -> dict[str, dict]:
    return {
        row["method"]: {
            "method_label": row["method_label"],
            "group": row["group"],
            "family": row["family"],
            "psnr_mean": float(row["psnr_mean"]),
            "psnr_std": float(row["psnr_std"]),
            "ssim_mean": float(row["ssim_mean"]),
            "ssim_std": float(row["ssim_std"]),
            "lpips_mean": float(row["lpips_mean"]),
            "lpips_std": float(row["lpips_std"]),
            "inference_ms": float(row["inference_ms"]),
            "n_images": int(row["n_images"]),
        }
        for _, row in records.iterrows()
    }


def _measure_method_timings_once(
    methods: list[dict],
    test_rows: pd.DataFrame,
    input_images: list[np.ndarray],
    profile: dict,
) -> dict[str, dict]:
    """Measure median inference time once per method using the first test image."""
    device = get_device(profile["device"])
    timings: dict[str, dict] = {}
    timing_image = input_images[0]
    image_id = str(test_rows.iloc[0]["image_id"])
    for method in methods:
        timing_device = device if method["group"] == "network" else "cpu"
        timing_result = time_inference(
            method["callable"],
            timing_image,
            device=timing_device,
            warmup=TIMING_WARMUP,
            repeats=TIMING_REPEATS,
        )
        timings[method["method"]] = {
            "time_ms": timing_result["time_ms"],
            "time_mean_ms": timing_result["time_mean_ms"],
            "time_std_ms": timing_result["time_std_ms"],
            "warmup": TIMING_WARMUP,
            "repeats": TIMING_REPEATS,
            "timing_image_id": image_id,
            "device": str(timing_device),
        }
    return timings


def _mixed_scenario_input_label(definition: dict) -> str:
    return str(definition["input_label"]).replace("(medium)", "(mixed)")


def _evaluate_mixed_dark_scenario(
    scenario_id: str,
    profile: dict,
    test_rows: pd.DataFrame,
    methods: list[dict],
    output_dir: Path,
    force: bool,
) -> dict:
    definition = SCENARIO_DEFINITIONS[scenario_id]
    condition = definition["input_condition"]
    input_column, input_images, input_paths, target_images = _load_strength_inputs(
        test_rows, condition, PRIMARY_STRENGTH
    )
    timings = _measure_method_timings_once(methods, test_rows, input_images, profile)
    per_image, aggregate, timings = _evaluate_methods(
        scenario_id,
        test_rows,
        methods,
        input_images,
        input_paths,
        target_images,
        profile,
        noise_strength=PRIMARY_STRENGTH,
        timings_override=timings,
        force=force,
        noise_protocol=MIXED_NOISE_PROTOCOL,
    )
    per_image.to_csv(output_dir / f"{scenario_id}.csv", index=False)
    aggregate.to_csv(output_dir / f"{scenario_id}_aggregate.csv", index=False)
    public_methods = _public_methods_with_timings(methods, timings)
    overall = aggregate.loc[aggregate["dataset_source"] == "overall"].copy()
    summary = {
        "status": "complete",
        "protocol": MIXED_NOISE_PROTOCOL,
        "noise_protocol": MIXED_NOISE_PROTOCOL,
        "scenario": scenario_id,
        "number": definition["number"],
        "title": definition["title"],
        "scope": "locked_test",
        "input_condition": condition,
        "input_column": input_column,
        "input_label": definition["input_label"],
        "noise_strength": None,
        "noise_strengths": [],
        "target": "clean_normal",
        "n_images": int(len(test_rows)),
        "dataset_counts": test_rows["dataset_source"].value_counts().sort_index().to_dict(),
        "timing_protocol": {
            "warmup": TIMING_WARMUP,
            "repeats": TIMING_REPEATS,
            "batch_size": 1,
            "statistic": "median",
            "io_excluded": True,
            "measured_once_per_method": True,
        },
        "protocol_details": {
            "v1_reference_scenario": True,
            "retuned_on_test": False,
            "parameter_source": "mixed-tuned Stage III-M dark enhancement parameters",
            "network_source": (
                "mixed-trained Stage IV-M enhancer/joint ensembles plus "
                "medium-trained reference ensembles"
            ),
        },
        "methods": public_methods,
        "aggregate": aggregate.to_dict(orient="records"),
        "overall": _summary_metric_dict(overall),
        "by_dataset_source": {
            str(source): _summary_metric_dict(
                aggregate.loc[aggregate["dataset_source"] == source]
            )
            for source in sorted(aggregate["dataset_source"].unique().tolist())
            if source != "overall"
        },
    }
    save_json(summary, output_dir / f"{scenario_id}.json")
    return summary


def _evaluate_mixed_noisy_scenario(
    scenario_id: str,
    profile: dict,
    test_rows: pd.DataFrame,
    methods: list[dict],
    output_dir: Path,
    force: bool,
) -> dict:
    definition = SCENARIO_DEFINITIONS[scenario_id]
    condition = definition["input_condition"]
    strength_frames: dict[str, pd.DataFrame] = {}
    timings: dict[str, dict] | None = None
    for strength in STRENGTHS:
        input_column, input_images, input_paths, target_images = _load_strength_inputs(
            test_rows, condition, strength
        )
        if timings is None:
            timings = _measure_method_timings_once(
                methods, test_rows, input_images, profile
            )
        per_image, aggregate, _ = _evaluate_methods(
            scenario_id,
            test_rows,
            methods,
            input_images,
            input_paths,
            target_images,
            profile,
            noise_strength=strength,
            timings_override=timings,
            force=force,
            noise_protocol=MIXED_NOISE_PROTOCOL,
        )
        per_image.insert(1, "noise_strength", strength)
        per_image.to_csv(output_dir / f"{scenario_id}_{strength}.csv", index=False)
        aggregate.to_csv(
            output_dir / f"{scenario_id}_{strength}_aggregate.csv", index=False
        )
        strength_frames[strength] = per_image
    assert timings is not None
    combined = pd.concat([strength_frames[s] for s in STRENGTHS], ignore_index=True)
    combined = combined[
        [
            "scenario",
            "noise_strength",
            "method",
            "group",
            "family",
            "image_id",
            "dataset_source",
            "psnr",
            "ssim",
            "lpips",
        ]
    ]
    expected_rows = len(methods) * len(STRENGTHS) * int(len(test_rows))
    if len(combined) != expected_rows:
        raise ValueError(
            f"Mixed Stage V row mismatch for {scenario_id}: "
            f"expected {expected_rows}, got {len(combined)}"
        )
    combined.to_csv(
        output_dir / f"{scenario_id}_robustness_per_image.csv", index=False
    )
    mixed = (
        combined.groupby(
            ["scenario", "method", "group", "family", "image_id", "dataset_source"],
            as_index=False,
            sort=False,
        )[["psnr", "ssim", "lpips"]]
        .mean()
    )
    aggregate_frames = []
    for strength in (*STRENGTHS, MIXED_STRENGTH):
        frame = (
            mixed
            if strength == MIXED_STRENGTH
            else combined.loc[combined["noise_strength"] == strength]
        )
        aggregate = _aggregate_method_rows(
            frame.to_dict(orient="records"), methods, timings
        )
        aggregate.insert(1, "noise_strength", strength)
        aggregate_frames.append(aggregate)
    robustness_aggregate = pd.concat(aggregate_frames, ignore_index=True)
    robustness_aggregate.to_csv(
        output_dir / f"{scenario_id}_robustness_aggregate.csv", index=False
    )
    mixed_aggregate = robustness_aggregate.loc[
        robustness_aggregate["noise_strength"] == MIXED_STRENGTH
    ].drop(columns="noise_strength").reset_index(drop=True)
    mixed_aggregate.to_csv(output_dir / f"{scenario_id}_aggregate.csv", index=False)
    mixed.to_csv(output_dir / f"{scenario_id}.csv", index=False)
    worst = _compute_worst_strength_table(robustness_aggregate)
    worst.to_csv(output_dir / f"{scenario_id}_robustness_worst.csv", index=False)

    public_methods = _public_methods_with_timings(methods, timings)
    overall = mixed_aggregate.loc[
        mixed_aggregate["dataset_source"] == "overall"
    ].copy()
    summary = {
        "status": "complete",
        "protocol": MIXED_NOISE_PROTOCOL,
        "noise_protocol": MIXED_NOISE_PROTOCOL,
        "scenario": scenario_id,
        "number": definition["number"],
        "title": definition["title"],
        "scope": "locked_test",
        "input_condition": condition,
        "input_column": get_input_column(condition, PRIMARY_STRENGTH),
        "input_label": _mixed_scenario_input_label(definition),
        "noise_strength": MIXED_STRENGTH,
        "noise_strengths": list(STRENGTHS),
        "mixed_strength": MIXED_STRENGTH,
        "target": "clean_normal",
        "n_images": int(len(test_rows)),
        "dataset_counts": test_rows["dataset_source"].value_counts().sort_index().to_dict(),
        "timing_protocol": {
            "warmup": TIMING_WARMUP,
            "repeats": TIMING_REPEATS,
            "batch_size": 1,
            "statistic": "median",
            "io_excluded": True,
            "measured_once_per_method": True,
        },
        "protocol_details": {
            "retuned_on_test": False,
            "parameter_source": "mixed-tuned Stage III-M parameters",
            "network_source": (
                "mixed-trained Stage IV-M ensembles plus medium-trained reference ensembles"
            ),
            "mixed": (
                "equal-weight per-image macro-average across low, medium, and high "
                "before aggregation; n_images stays 215"
            ),
            "primary_strength": MIXED_STRENGTH,
            "inference_time_policy": (
                "measured once per method on the first low-strength test image and "
                "reused for all noise strengths"
            ),
        },
        "methods": public_methods,
        "aggregate": mixed_aggregate.to_dict(orient="records"),
        "overall": _summary_metric_dict(overall),
        "by_dataset_source": {
            str(source): _summary_metric_dict(
                mixed_aggregate.loc[mixed_aggregate["dataset_source"] == source]
            )
            for source in sorted(mixed_aggregate["dataset_source"].unique().tolist())
            if source != "overall"
        },
        "robustness": {
            "noise_strengths": list(STRENGTHS),
            "mixed_strength": MIXED_STRENGTH,
            "retuned": False,
            "worst_strength": worst.to_dict(orient="records"),
            "aggregate_file": _relative_path(
                output_dir / f"{scenario_id}_robustness_aggregate.csv"
            ),
        },
    }
    save_json(summary, output_dir / f"{scenario_id}.json")
    save_json(
        {
            "status": "complete",
            "protocol": MIXED_NOISE_PROTOCOL,
            "scenario": scenario_id,
            "noise_strengths": list(STRENGTHS),
            "mixed_strength": MIXED_STRENGTH,
            "retuned": False,
            "aggregate": robustness_aggregate.to_dict(orient="records"),
            "worst_strength": worst.to_dict(orient="records"),
        },
        output_dir / f"{scenario_id}_robustness.json",
    )
    return summary


def _evaluate_mixed_scenario(
    scenario_id: str,
    profile: dict,
    force: bool = False,
) -> dict:
    definition = SCENARIO_DEFINITIONS[scenario_id]
    if definition["pipeline_order"] is not None:
        run_mixed_pipeline_tuning(profile=profile, force=False)
    output_dir = ensure_dir(MIXED_STAGE_V_RESULTS)
    _, test_rows = _prepare_test_rows(profile)
    methods = build_scenario_methods(
        scenario_id, profile=profile, noise_protocol=MIXED_NOISE_PROTOCOL
    )
    logger.info(
        "Mixed Stage V %s: %d test images, %d methods, protocol %s",
        scenario_id,
        len(test_rows),
        len(methods),
        MIXED_NOISE_PROTOCOL,
    )
    if definition["input_condition"] == "dark":
        summary = _evaluate_mixed_dark_scenario(
            scenario_id, profile, test_rows, methods, output_dir, force
        )
    else:
        summary = _evaluate_mixed_noisy_scenario(
            scenario_id, profile, test_rows, methods, output_dir, force
        )
    write_mixed_stage_v_overall_summary()
    if definition["input_condition"] != "dark":
        write_mixed_stage_v_robustness_summary()
    try:
        from src.experiments.reporting import plot_stage_v_scenario

        plot_stage_v_scenario(scenario_id, noise_protocol=MIXED_NOISE_PROTOCOL)
        if definition["input_condition"] != "dark":
            from src.experiments.reporting import plot_stage_v_robustness

            plot_stage_v_robustness(scenario_id, noise_protocol=MIXED_NOISE_PROTOCOL)
    except Exception as error:  # pragma: no cover - plotting failure should not lose results
        logger.warning("Mixed Stage V plotting failed for %s: %s", scenario_id, error)
    return summary


def evaluate_scenario(
    scenario_id: str,
    profile: dict | None = None,
    force: bool = False,
    noise_protocol: str | None = None,
) -> dict:
    """Evaluate all methods for one scenario on the locked test split."""
    from src.config import get_profile

    if scenario_id not in SCENARIO_DEFINITIONS:
        raise ValueError(f"Unknown Stage V scenario: {scenario_id}")
    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    if _is_mixed_noise_protocol(noise_protocol):
        return _evaluate_mixed_scenario(scenario_id, profile, force=force)
    definition = SCENARIO_DEFINITIONS[scenario_id]
    if definition["pipeline_order"] is not None:
        run_stage_v_pipeline_tuning(profile=profile, force=False)

    _, test_rows = _prepare_test_rows(profile)
    condition = definition["input_condition"]
    input_column, input_images, input_paths, target_images = _load_strength_inputs(
        test_rows, condition, PRIMARY_STRENGTH
    )
    methods = build_scenario_methods(scenario_id, profile=profile)
    logger.info(
        "Stage V %s: %d test images, %d methods, input %s",
        scenario_id,
        len(test_rows),
        len(methods),
        input_column,
    )
    per_image, aggregate, timings = _evaluate_methods(
        scenario_id,
        test_rows,
        methods,
        input_images,
        input_paths,
        target_images,
        profile,
        noise_strength=PRIMARY_STRENGTH,
        force=force,
    )
    output_dir = ensure_dir(STAGE_V_DIR)
    per_image.to_csv(output_dir / f"{scenario_id}.csv", index=False)
    aggregate.to_csv(output_dir / f"{scenario_id}_aggregate.csv", index=False)

    public_methods = _public_methods_with_timings(methods, timings)
    overall_aggregate = aggregate.loc[aggregate["dataset_source"] == "overall"].copy()
    summary = {
        "status": "complete",
        "scenario": scenario_id,
        "number": definition["number"],
        "title": definition["title"],
        "scope": "locked_test",
        "input_condition": condition,
        "input_column": input_column,
        "input_label": definition["input_label"],
        "noise_strength": PRIMARY_STRENGTH,
        "target": "clean_normal",
        "n_images": int(len(test_rows)),
        "dataset_counts": test_rows["dataset_source"].value_counts().sort_index().to_dict(),
        "timing_protocol": {
            "warmup": TIMING_WARMUP,
            "repeats": TIMING_REPEATS,
            "batch_size": 1,
            "statistic": "median",
            "io_excluded": True,
        },
        "methods": public_methods,
        "aggregate": aggregate.to_dict(orient="records"),
        "overall": _summary_metric_dict(overall_aggregate),
        "by_dataset_source": {
            str(source): _summary_metric_dict(
                aggregate.loc[aggregate["dataset_source"] == source]
            )
            for source in sorted(aggregate["dataset_source"].unique().tolist())
            if source != "overall"
        },
    }
    save_json(summary, output_dir / f"{scenario_id}.json")
    write_stage_v_overall_summary()
    try:
        from src.experiments.reporting import plot_stage_v_scenario

        plot_stage_v_scenario(scenario_id)
    except Exception as error:  # pragma: no cover - plotting failure should not lose results
        logger.warning("Stage V plotting failed for %s: %s", scenario_id, error)
    return summary


def _evaluate_scenario_strength(
    scenario_id: str,
    noise_strength: str,
    profile: dict,
    timings_override: dict[str, dict],
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    definition = SCENARIO_DEFINITIONS[scenario_id]
    _, test_rows = _prepare_test_rows(profile)
    input_column, input_images, input_paths, target_images = _load_strength_inputs(
        test_rows, definition["input_condition"], noise_strength
    )
    methods = build_scenario_methods(scenario_id, profile=profile)
    logger.info(
        "Stage V %s robustness %s: %d test images, %d methods, input %s",
        scenario_id,
        noise_strength,
        len(test_rows),
        len(methods),
        input_column,
    )
    per_image, aggregate, _ = _evaluate_methods(
        scenario_id,
        test_rows,
        methods,
        input_images,
        input_paths,
        target_images,
        profile,
        noise_strength=noise_strength,
        timings_override=timings_override,
        force=force,
    )
    output_dir = ensure_dir(STAGE_V_DIR)
    per_image.to_csv(output_dir / f"{scenario_id}_{noise_strength}.csv", index=False)
    aggregate.to_csv(
        output_dir / f"{scenario_id}_{noise_strength}_aggregate.csv", index=False
    )
    return per_image, aggregate


def _compute_worst_strength_table(aggregate: pd.DataFrame) -> pd.DataFrame:
    per_strength = aggregate.loc[
        aggregate["noise_strength"].isin(STRENGTHS)
    ].copy()
    rows = []
    for (dataset_source, method), group in per_strength.groupby(
        ["dataset_source", "method"], sort=False
    ):
        first = group.iloc[0]
        psnr_row = group.loc[group["psnr_mean"].idxmin()]
        ssim_row = group.loc[group["ssim_mean"].idxmin()]
        lpips_row = group.loc[group["lpips_mean"].idxmax()]
        rows.append(
            {
                "scenario": first["scenario"],
                "dataset_source": dataset_source,
                "method": method,
                "method_label": first["method_label"],
                "short_label": first["short_label"],
                "group": first["group"],
                "family": first["family"],
                "method_order": int(first["method_order"]),
                "worst_psnr_strength": psnr_row["noise_strength"],
                "worst_psnr_mean": float(psnr_row["psnr_mean"]),
                "worst_ssim_strength": ssim_row["noise_strength"],
                "worst_ssim_mean": float(ssim_row["ssim_mean"]),
                "worst_lpips_strength": lpips_row["noise_strength"],
                "worst_lpips_mean": float(lpips_row["lpips_mean"]),
            }
        )
    worst = pd.DataFrame(rows)
    worst["_source_order"] = worst["dataset_source"].map(
        lambda source: 0 if source == "overall" else 1
    )
    worst = worst.sort_values(
        ["_source_order", "dataset_source", "method_order"]
    ).drop(columns="_source_order")
    return worst.reset_index(drop=True)


def _build_robustness_artifacts(
    scenario_id: str,
    primary_summary: dict,
) -> dict:
    output_dir = ensure_dir(STAGE_V_DIR)
    primary_path = output_dir / f"{scenario_id}.csv"
    if not primary_path.exists():
        raise FileNotFoundError(f"Missing Stage V primary per-image results: {primary_path}")
    strength_frames = []
    for strength in STRENGTHS:
        path = (
            primary_path
            if strength == PRIMARY_STRENGTH
            else output_dir / f"{scenario_id}_{strength}.csv"
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing Stage V {strength} results: {path}")
        frame = pd.read_csv(path)
        frame["noise_strength"] = strength
        strength_frames.append(frame)

    combined = pd.concat(strength_frames, ignore_index=True)
    columns = [
        "scenario",
        "noise_strength",
        "method",
        "group",
        "family",
        "image_id",
        "dataset_source",
        "psnr",
        "ssim",
        "lpips",
    ]
    combined = combined[columns]
    methods_public = primary_summary["methods"]
    expected_rows = len(methods_public) * len(STRENGTHS) * int(primary_summary["n_images"])
    if len(combined) != expected_rows:
        raise ValueError(
            f"Stage V robustness row mismatch for {scenario_id}: "
            f"expected {expected_rows}, got {len(combined)}"
        )
    combined.to_csv(output_dir / f"{scenario_id}_robustness_per_image.csv", index=False)

    mixed = (
        combined.groupby(
            ["scenario", "method", "group", "family", "image_id", "dataset_source"],
            as_index=False,
            sort=False,
        )[["psnr", "ssim", "lpips"]]
        .mean()
    )
    timings = {method["method"]: method["timing"] for method in methods_public}
    aggregate_frames = []
    for strength in ROBUSTNESS_STRENGTH_ORDER:
        frame = (
            mixed
            if strength == MIXED_STRENGTH
            else combined.loc[combined["noise_strength"] == strength]
        )
        aggregate = _aggregate_method_rows(
            frame.to_dict(orient="records"), methods_public, timings
        )
        aggregate.insert(1, "noise_strength", strength)
        aggregate_frames.append(aggregate)
    robustness_aggregate = pd.concat(aggregate_frames, ignore_index=True)
    robustness_aggregate.to_csv(
        output_dir / f"{scenario_id}_robustness_aggregate.csv", index=False
    )
    worst = _compute_worst_strength_table(robustness_aggregate)
    worst.to_csv(output_dir / f"{scenario_id}_robustness_worst.csv", index=False)

    definition = SCENARIO_DEFINITIONS[scenario_id]
    summary = {
        "status": "complete",
        "scenario": scenario_id,
        "number": definition["number"],
        "title": definition["title"],
        "scope": "locked_test",
        "input_condition": definition["input_condition"],
        "input_label": definition["input_label"],
        "noise_strengths": list(STRENGTHS),
        "mixed_strength": MIXED_STRENGTH,
        "target": "clean_normal",
        "n_images": int(primary_summary["n_images"]),
        "dataset_counts": primary_summary.get("dataset_counts", {}),
        "protocol": {
            "retuned": False,
            "parameter_source": (
                "medium-selected classical parameters, pipeline parameters, and "
                "network ensembles evaluated unchanged at all strengths"
            ),
            "mixed": (
                "equal-weight macro-average across low, medium, and high per image "
                "before aggregation; n_images stays 215"
            ),
            "primary_strength": PRIMARY_STRENGTH,
            "inference_time_source": "primary medium timing reused across strengths",
        },
        "methods": methods_public,
        "aggregate": robustness_aggregate.to_dict(orient="records"),
        "worst_strength": worst.to_dict(orient="records"),
    }
    save_json(summary, output_dir / f"{scenario_id}_robustness.json")
    return summary


def evaluate_scenario_robustness(
    scenario_id: str,
    profile: dict | str | None = None,
    force: bool = False,
    noise_protocol: str | None = None,
) -> dict:
    """Evaluate one noisy scenario at low/high/mixed without retuning."""
    from src.config import get_profile

    if scenario_id not in ROBUSTNESS_SCENARIO_ORDER:
        raise ValueError(f"Scenario has no noise-strength robustness evaluation: {scenario_id}")
    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    if _is_mixed_noise_protocol(noise_protocol):
        evaluate_scenario(
            scenario_id,
            profile=profile,
            force=force,
            noise_protocol=MIXED_NOISE_PROTOCOL,
        )
        robustness_path = (
            MIXED_STAGE_V_RESULTS / f"{scenario_id}_robustness.json"
        )
        if not robustness_path.exists():
            raise FileNotFoundError(
                f"Missing mixed Stage V robustness summary: {robustness_path}"
            )
        return load_json(robustness_path)
    primary_json = STAGE_V_DIR / f"{scenario_id}.json"
    primary_csv = STAGE_V_DIR / f"{scenario_id}.csv"
    if not primary_json.exists() or not primary_csv.exists():
        evaluate_scenario(scenario_id, profile=profile, force=force)
    primary_summary = load_json(primary_json)
    timings_override = {
        method["method"]: method["timing"] for method in primary_summary["methods"]
    }
    for noise_strength in ROBUSTNESS_STRENGTHS:
        _evaluate_scenario_strength(
            scenario_id,
            noise_strength,
            profile=profile,
            timings_override=timings_override,
            force=force,
        )
    summary = _build_robustness_artifacts(scenario_id, primary_summary)
    write_stage_v_robustness_summary()
    try:
        from src.experiments.reporting import plot_stage_v_robustness

        plot_stage_v_robustness(scenario_id)
    except Exception as error:  # pragma: no cover - plotting failure should not lose results
        logger.warning("Stage V robustness plotting failed for %s: %s", scenario_id, error)
    return summary


def run_stage_v_robustness(
    profile: dict | str | None = None,
    force: bool = False,
    noise_protocol: str | None = None,
) -> dict:
    """Evaluate low/high/mixed robustness for all noisy scenarios."""
    from src.config import get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    summaries = {}
    for scenario_id in ROBUSTNESS_SCENARIO_ORDER:
        summaries[scenario_id] = evaluate_scenario_robustness(
            scenario_id,
            profile=profile,
            force=force,
            noise_protocol=noise_protocol,
        )
    return write_stage_v_robustness_summary(noise_protocol=noise_protocol) or {
        "completed_scenarios": list(summaries.keys())
    }


def run_stage_v_scenario(
    scenario_id: str,
    profile: dict | str | None = None,
    force: bool = False,
    noise_protocol: str | None = None,
) -> dict:
    """Public entry point used by notebook scenario cells."""
    from src.config import get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    if _is_mixed_noise_protocol(noise_protocol):
        return evaluate_scenario(
            scenario_id,
            profile=profile,
            force=force,
            noise_protocol=MIXED_NOISE_PROTOCOL,
        )
    if SCENARIO_DEFINITIONS[scenario_id]["pipeline_order"] is not None:
        run_stage_v_pipeline_tuning(profile=profile, force=False)
    summary = evaluate_scenario(scenario_id, profile=profile, force=force)
    if scenario_id in ROBUSTNESS_SCENARIO_ORDER:
        summary["robustness"] = evaluate_scenario_robustness(
            scenario_id, profile=profile, force=force
        )
    return summary


def write_stage_v_overall_summary(
    noise_protocol: str | None = None,
) -> dict | None:
    mixed_protocol = _is_mixed_noise_protocol(noise_protocol)
    output_dir = _stage_v_dir(noise_protocol)
    records = []
    completed = []
    for scenario_id in SCENARIO_ORDER:
        path = output_dir / f"{scenario_id}_aggregate.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame = frame.loc[frame["dataset_source"] == "overall"].copy()
        records.extend(frame.to_dict(orient="records"))
        completed.append(scenario_id)
    if not records:
        return None
    overall_frame = pd.DataFrame(records)
    overall_frame.to_csv(output_dir / "all_methods_overall.csv", index=False)
    summary = {
        "completed_scenarios": completed,
        "scenario_order": list(SCENARIO_ORDER),
        "overall_methods": overall_frame.to_dict(orient="records"),
    }
    if mixed_protocol:
        summary.update(
            {
                "protocol": MIXED_NOISE_PROTOCOL,
                "noise_protocol": MIXED_NOISE_PROTOCOL,
                "noise_strengths": list(STRENGTHS),
                "mixed_strength": MIXED_STRENGTH,
                "scope": "locked_test",
            }
        )
    save_json(summary, output_dir / "summary.json")
    return summary


def write_mixed_stage_v_overall_summary() -> dict | None:
    return write_stage_v_overall_summary(noise_protocol=MIXED_NOISE_PROTOCOL)


def write_stage_v_robustness_summary(
    noise_protocol: str | None = None,
) -> dict | None:
    mixed_protocol = _is_mixed_noise_protocol(noise_protocol)
    output_dir = _stage_v_dir(noise_protocol)
    records = []
    worst_records = []
    completed = []
    for scenario_id in ROBUSTNESS_SCENARIO_ORDER:
        path = output_dir / f"{scenario_id}_robustness_aggregate.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        records.extend(
            frame.loc[frame["dataset_source"] == "overall"].to_dict(orient="records")
        )
        completed.append(scenario_id)
        worst_path = output_dir / f"{scenario_id}_robustness_worst.csv"
        if worst_path.exists():
            worst_frame = pd.read_csv(worst_path)
            worst_records.extend(
                worst_frame.loc[worst_frame["dataset_source"] == "overall"].to_dict(
                    orient="records"
                )
            )
    if not records:
        return None
    summary_frame = pd.DataFrame(records)
    summary_frame.to_csv(output_dir / "all_methods_robustness.csv", index=False)
    worst_all = pd.DataFrame(worst_records)
    if not worst_all.empty:
        worst_all.to_csv(
            output_dir / "all_methods_robustness_worst.csv", index=False
        )
    parameter_source = (
        "mixed-tuned Stage III-M classical/pipeline parameters and mixed-trained "
        "Stage IV-M network ensembles evaluated with medium-trained reference "
        "ensembles unchanged at all strengths"
        if mixed_protocol
        else (
            "medium-selected classical parameters, pipeline parameters, and "
            "network ensembles evaluated unchanged at all strengths"
        )
    )
    summary = {
        "completed_scenarios": completed,
        "scenario_order": list(ROBUSTNESS_SCENARIO_ORDER),
        "noise_strengths": list(STRENGTHS),
        "mixed_strength": MIXED_STRENGTH,
        "protocol": {
            "retuned": False,
            "parameter_source": parameter_source,
            "mixed": (
                "equal-weight macro-average across low, medium, and high per image "
                "before aggregation; n_images stays 215"
            ),
        },
        "overall_methods": summary_frame.to_dict(orient="records"),
        "worst_strength": worst_all.to_dict(orient="records"),
    }
    if mixed_protocol:
        summary["protocol"]["noise_protocol"] = MIXED_NOISE_PROTOCOL
        summary["protocol"]["parameter_sources"] = {
            "classical": "outputs/params/mixed/",
            "networks": "outputs/checkpoints/mixed_noise/",
            "medium_reference_networks": "outputs/checkpoints/",
        }
        summary["protocol"]["inference_time_policy"] = (
            "measured once per method and reused across low/medium/high/mixed"
        )
    save_json(summary, output_dir / "robustness_summary.json")
    return summary


def write_mixed_stage_v_robustness_summary() -> dict | None:
    return write_stage_v_robustness_summary(noise_protocol=MIXED_NOISE_PROTOCOL)


def write_mixed_stage_v_comparison() -> dict:
    """Build mixed-vs-medium comparison tables from Stage V result artifacts."""
    output_dir = ensure_dir(MIXED_STAGE_V_RESULTS)
    mixed_overall_path = output_dir / "all_methods_overall.csv"
    mixed_robustness_path = output_dir / "all_methods_robustness.csv"
    medium_overall_path = STAGE_V_DIR / "all_methods_overall.csv"
    medium_robustness_path = STAGE_V_DIR / "all_methods_robustness.csv"
    overall_rows = []
    for path, result_set, source in (
        (mixed_overall_path, "mixed_stage_V", "mixed_protocol"),
        (medium_overall_path, "medium_stage_V", "medium_protocol"),
    ):
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame.insert(0, "result_set", result_set)
        frame.insert(1, "result_protocol", source)
        overall_rows.append(frame)
    overall = (
        pd.concat(overall_rows, ignore_index=True)
        if overall_rows
        else pd.DataFrame()
    )
    overall.to_csv(output_dir / "mixed_vs_medium_overall.csv", index=False)

    robustness_rows = []
    for path, result_set, source in (
        (mixed_robustness_path, "mixed_stage_V", "mixed_protocol"),
        (medium_robustness_path, "medium_stage_V", "medium_protocol"),
    ):
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame.insert(0, "result_set", result_set)
        frame.insert(1, "result_protocol", source)
        robustness_rows.append(frame)
    robustness = (
        pd.concat(robustness_rows, ignore_index=True)
        if robustness_rows
        else pd.DataFrame()
    )
    robustness.to_csv(output_dir / "mixed_vs_medium_robustness.csv", index=False)
    summary = {
        "status": "complete" if not overall.empty else "incomplete",
        "protocol": MIXED_NOISE_PROTOCOL,
        "noise_strengths": list(STRENGTHS),
        "mixed_strength": MIXED_STRENGTH,
        "overall_comparison_rows": int(len(overall)),
        "robustness_comparison_rows": int(len(robustness)),
        "mixed_overall_available": mixed_overall_path.exists(),
        "mixed_robustness_available": mixed_robustness_path.exists(),
        "medium_overall_available": medium_overall_path.exists(),
        "medium_robustness_available": medium_robustness_path.exists(),
        "overall_comparison_path": _relative_path(
            output_dir / "mixed_vs_medium_overall.csv"
        ),
        "robustness_comparison_path": _relative_path(
            output_dir / "mixed_vs_medium_robustness.csv"
        ),
    }
    save_json(summary, output_dir / "comparison_summary.json")
    return summary


def _run_mixed_stage_v(profile: dict, force: bool = False) -> dict:
    from src.utils import environment_metadata

    ensure_dir(MIXED_STAGE_V_RESULTS)
    pipeline_summary = run_mixed_pipeline_tuning(profile=profile, force=force)
    scenario_summaries = {}
    for scenario_id in SCENARIO_ORDER:
        scenario_summaries[scenario_id] = run_stage_v_scenario(
            scenario_id,
            profile=profile,
            force=force,
            noise_protocol=MIXED_NOISE_PROTOCOL,
        )
    overall = write_mixed_stage_v_overall_summary()
    robustness = write_mixed_stage_v_robustness_summary()
    comparison = write_mixed_stage_v_comparison()
    config = _stage_v_config(profile, noise_protocol=MIXED_NOISE_PROTOCOL)
    config["artifact_root"] = _relative_path(MIXED_STAGE_V_RESULTS)
    config["parameter_sources"] = {
        "classical": _relative_path(MIXED_PARAMS),
        "networks": _relative_path(MIXED_CHECKPOINTS),
        "medium_reference_networks": _relative_path(CHECKPOINTS),
    }
    config["policy"] = {
        "locked_test_used_once": True,
        "retuned_on_test": False,
        "mixed": "equal-weight per-image macro-average across low/medium/high",
        "inference_time": "measured once per method and reused across strengths",
    }
    metadata = {
        "status": "complete",
        "protocol": MIXED_NOISE_PROTOCOL,
        "noise_protocol": MIXED_NOISE_PROTOCOL,
        "config_hash": config_hash(config),
        "config": config,
        "pipeline_tuning_summary": pipeline_summary,
        "scenario_summaries": list(scenario_summaries.keys()),
        "comparison": comparison,
        "robustness": {
            "noise_strengths": list(STRENGTHS),
            "mixed_strength": MIXED_STRENGTH,
            "retuned": False,
            "completed_scenarios": (
                robustness["completed_scenarios"] if robustness else []
            ),
            "summary_path": _relative_path(
                MIXED_STAGE_V_RESULTS / "robustness_summary.json"
            ),
        },
        "environment": environment_metadata(),
    }
    save_json(metadata, MIXED_STAGE_V_RESULTS / "metadata.json")
    return {
        "status": "complete",
        "protocol": MIXED_NOISE_PROTOCOL,
        "config_hash": metadata["config_hash"],
        "pipeline_tuning": pipeline_summary,
        "scenarios": scenario_summaries,
        "overall": overall,
        "robustness": robustness,
        "comparison": comparison,
    }


def run_stage_v(
    profile: dict | str | None = None,
    force: bool = False,
    noise_protocol: str | None = None,
) -> dict:
    """Run pipeline tuning and all four Stage V scenarios."""
    from src.config import get_profile
    from src.utils import environment_metadata

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    if _is_mixed_noise_protocol(noise_protocol):
        return _run_mixed_stage_v(profile, force=force)
    ensure_dir(STAGE_V_DIR)
    pipeline_summary = run_stage_v_pipeline_tuning(profile=profile, force=force)
    scenario_summaries = {}
    for scenario_id in SCENARIO_ORDER:
        scenario_summaries[scenario_id] = run_stage_v_scenario(
            scenario_id, profile=profile, force=force
        )
    overall = write_stage_v_overall_summary()
    robustness = write_stage_v_robustness_summary()
    config = _stage_v_config(profile)
    metadata = {
        "status": "complete",
        "config_hash": config_hash(config),
        "config": config,
        "pipeline_tuning_summary": pipeline_summary,
        "scenario_summaries": list(scenario_summaries.keys()),
        "robustness": {
            "noise_strengths": list(STRENGTHS),
            "mixed_strength": MIXED_STRENGTH,
            "retuned": False,
            "completed_scenarios": (
                robustness["completed_scenarios"] if robustness else []
            ),
            "summary_path": _relative_path(ROBUSTNESS_SUMMARY_PATH),
        },
        "environment": environment_metadata(),
    }
    save_json(metadata, METADATA_PATH)
    return {
        "status": "complete",
        "config_hash": metadata["config_hash"],
        "pipeline_tuning": pipeline_summary,
        "scenarios": scenario_summaries,
        "overall": overall,
        "robustness": robustness,
    }
