"""Stage III: classical filter parameter tuning on validation fold 0."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DENOISING_FILTERS,
    ENHANCEMENT_FILTERS,
    MIXED_NOISE_PROTOCOL,
    MIXED_PARAMS,
    MIXED_STRENGTH,
    MIXED_STRENGTHS,
    MIXED_TUNING_RESULTS,
    NUM_FOLDS,
    PARAMS,
    PRIMARY_STRENGTH,
    RESULTS,
    SEED,
    STRENGTHS,
)
from src.data.prepare_dataset import get_input_column, load_prepared_manifest, resolve_dataset_path
from src.filters.denoising import apply_denoising
from src.filters.enhancement import apply_enhancement
from src.metrics.metrics import lpips_distance_batch, psnr, ssim
from src.utils import (
    config_hash,
    ensure_dir,
    get_device,
    load_image_rgb,
    save_json,
    stable_seed,
)

logger = logging.getLogger(__name__)

TUNING_DIR = RESULTS / "tuning"
CACHE_DIR = TUNING_DIR / "cache"
TUNING_METADATA_PATH = TUNING_DIR / "tuning_metadata.json"

ENHANCEMENT_GRIDS = {
    "gamma": [
        {"gamma": value}
        for value in (0.2, 0.25, 0.3, 0.33, 0.35, 0.37, 0.4, 0.45, 0.5, 0.65, 0.8, 1.0)
    ],
    "histeq": [{}],
    "clahe": [
        {"clip_limit": clip, "tile_grid_size": tile}
        for clip, tile in (
            (1.0, 4),
            (2.0, 4),
            (2.0, 8),
            (4.0, 8),
            (2.0, 16),
            (4.0, 16),
            (6.0, 8),
            (6.0, 16),
            (8.0, 8),
            (8.0, 16),
            (5.0, 8),
            (7.0, 8),
        )
    ],
    "retinex": [
        {"sigmas": sigmas, "gain": gain, "offset": offset}
        for sigmas, gain, offset in (
            ([15.0, 80.0, 250.0], 1.0, 0.0),
            ([15.0, 80.0, 250.0], 1.1, 0.05),
            ([10.0, 50.0, 150.0], 1.0, 0.0),
            ([30.0, 120.0, 300.0], 1.0, 0.0),
            ([50.0, 200.0, 500.0], 1.0, 0.0),
            ([30.0, 150.0, 400.0], 1.0, 0.0),
            ([20.0, 100.0, 300.0], 1.0, 0.0),
            ([40.0, 150.0, 350.0], 1.0, 0.0),
            ([30.0, 120.0, 300.0], 0.9, 0.0),
            ([30.0, 120.0, 300.0], 1.05, 0.0),
            ([30.0, 120.0, 300.0], 1.0, -0.05),
            ([30.0, 120.0, 300.0], 1.0, 0.03),
            ([15.0, 80.0, 250.0], 0.9, 0.0),
            ([15.0, 80.0, 250.0], 1.0, -0.05),
            ([30.0, 120.0, 300.0], 0.9, -0.05),
            ([30.0, 120.0, 300.0], 0.95, -0.02),
        )
    ],
    "lime": [
        {"gamma": gamma, "radius": radius, "eps": eps}
        for gamma, radius, eps in (
            (0.4, 10, 1e-3),
            (0.4, 20, 1e-3),
            (0.6, 10, 1e-3),
            (0.6, 20, 1e-3),
            (0.5, 20, 1e-3),
            (0.7, 20, 1e-3),
            (0.8, 20, 1e-3),
            (0.9, 20, 1e-3),
            (1.0, 20, 1e-3),
            (0.6, 30, 1e-3),
            (0.6, 50, 1e-3),
            (0.6, 20, 1e-4),
            (0.6, 20, 1e-2),
            (0.7, 30, 1e-3),
            (0.8, 50, 1e-3),
            (0.55, 50, 1e-3),
            (0.65, 50, 1e-3),
            (0.6, 75, 1e-3),
            (0.6, 100, 1e-3),
            (0.6, 150, 1e-3),
        )
    ],
    "msrcr": [
        {"sigmas": sigmas, "alpha": alpha, "beta": beta, "gain": gain, "offset": offset}
        for sigmas, alpha, beta, gain, offset in (
            ([15.0, 80.0, 250.0], 125.0, 46.0, 1.0, 0.0),
            ([15.0, 80.0, 250.0], 125.0, 25.0, 1.0, 0.0),
            ([10.0, 50.0, 150.0], 125.0, 46.0, 1.0, 0.0),
            ([15.0, 80.0, 250.0], 125.0, 46.0, 1.1, 0.05),
            ([30.0, 120.0, 300.0], 125.0, 46.0, 1.1, 0.05),
            ([50.0, 200.0, 500.0], 125.0, 46.0, 1.1, 0.05),
            ([30.0, 150.0, 400.0], 125.0, 46.0, 1.1, 0.05),
            ([15.0, 80.0, 250.0], 125.0, 46.0, 1.2, 0.10),
            ([15.0, 80.0, 250.0], 125.0, 46.0, 1.3, 0.15),
            ([15.0, 80.0, 250.0], 50.0, 46.0, 1.1, 0.05),
            ([15.0, 80.0, 250.0], 200.0, 46.0, 1.1, 0.05),
            ([30.0, 120.0, 300.0], 125.0, 46.0, 1.0, 0.0),
            ([15.0, 80.0, 250.0], 125.0, 46.0, 1.4, 0.20),
            ([15.0, 80.0, 250.0], 125.0, 46.0, 1.5, 0.25),
            ([15.0, 80.0, 250.0], 125.0, 46.0, 1.3, 0.10),
        )
    ],
}

DENOISING_GRIDS = {
    "gaussian": [
        {"sigma": value, "kernel_size": 0}
        for value in (
            0.5,
            0.75,
            0.85,
            0.9,
            0.95,
            1.0,
            1.05,
            1.1,
            1.15,
            1.18,
            1.2,
            1.22,
            1.25,
            1.3,
            1.4,
            1.5,
        )
    ],
    "median": [{"kernel_size": value} for value in (3, 5, 7, 9, 11)],
    "bilateral": [
        {"d": 5, "sigma_color": 0.05, "sigma_space": 3.0},
        {"d": 7, "sigma_color": 0.08, "sigma_space": 5.0},
        {"d": 9, "sigma_color": 0.12, "sigma_space": 7.0},
        {"d": 5, "sigma_color": 0.12, "sigma_space": 5.0},
        {"d": 7, "sigma_color": 0.05, "sigma_space": 7.0},
        {"d": 9, "sigma_color": 0.12, "sigma_space": 9.0},
        {"d": 9, "sigma_color": 0.15, "sigma_space": 7.0},
        {"d": 11, "sigma_color": 0.12, "sigma_space": 7.0},
        {"d": 11, "sigma_color": 0.15, "sigma_space": 9.0},
        {"d": 13, "sigma_color": 0.12, "sigma_space": 7.0},
        {"d": 9, "sigma_color": 0.18, "sigma_space": 10.0},
        {"d": 11, "sigma_color": 0.18, "sigma_space": 10.0},
        {"d": 7, "sigma_color": 0.15, "sigma_space": 7.0},
        {"d": 13, "sigma_color": 0.15, "sigma_space": 10.0},
        {"d": 11, "sigma_color": 0.20, "sigma_space": 12.0},
        {"d": 11, "sigma_color": 0.20, "sigma_space": 15.0},
        {"d": 13, "sigma_color": 0.20, "sigma_space": 12.0},
        {"d": 13, "sigma_color": 0.20, "sigma_space": 15.0},
        {"d": 15, "sigma_color": 0.20, "sigma_space": 15.0},
        {"d": 11, "sigma_color": 0.25, "sigma_space": 15.0},
        {"d": 9, "sigma_color": 0.20, "sigma_space": 12.0},
    ],
    "nlm": [
        {"h": 8.0, "h_color": 8.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 12.0, "h_color": 12.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 14.0, "h_color": 14.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 16.0, "h_color": 16.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 20.0, "h_color": 20.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 10.0, "h_color": 15.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 15.0, "h_color": 10.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 24.0, "h_color": 24.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 28.0, "h_color": 28.0, "template_window_size": 7, "search_window_size": 21},
        {"h": 32.0, "h_color": 32.0, "template_window_size": 7, "search_window_size": 21},
    ]
    + [
        {
            "h": value,
            "h_color": value,
            "template_window_size": 7,
            "search_window_size": 21,
        }
        for value in (3.0, 5.0, 7.0, 10.0)
    ],
    "bm3d": [
        {"sigma": value, "profile": "np"}
        for value in (0.06, 0.08, 0.09, 0.095, 0.10, 0.105, 0.11, 0.12, 0.15)
    ],
}

TUNING_TASKS = {
    "enhancement": {
        "condition": "dark",
        "strength": None,
        "families": ENHANCEMENT_FILTERS,
        "grids": ENHANCEMENT_GRIDS,
        "input_label": "dark",
    },
    "denoising": {
        "condition": "noisy_only",
        "strength": PRIMARY_STRENGTH,
        "families": DENOISING_FILTERS,
        "grids": DENOISING_GRIDS,
        "input_label": "noisy_normal_medium",
    },
}


def _tuning_config(profile: dict, sample_ids: list[str]) -> dict:
    return {
        "seed": SEED,
        "profile": profile["name"],
        "tuning_max_images": profile["tuning_max_images"],
        "fold": 0,
        "num_folds": NUM_FOLDS,
        "primary_strength": PRIMARY_STRENGTH,
        "ranking_version": "within_family_and_family_winners_v3",
        "enhancement_grids": ENHANCEMENT_GRIDS,
        "denoising_grids": DENOISING_GRIDS,
        "sample_image_ids": sample_ids,
        "selection_rule": (
            "within-family mean rank across PSNR (higher), SSIM (higher), LPIPS (lower) "
            "for parameters; global mean rank among family winners for filter comparison"
        ),
    }


def select_tuning_rows(manifest: pd.DataFrame, profile: dict) -> pd.DataFrame:
    """Select a deterministic stratified subset of validation fold 0 if a budget is set."""
    rows = manifest.loc[(manifest["split"] == "train") & (manifest["fold"] == 0)].copy()
    max_images = profile.get("tuning_max_images")
    if max_images is None or len(rows) <= int(max_images):
        return rows.sort_values("image_id").reset_index(drop=True)
    target = int(max_images)
    rng = np.random.default_rng(stable_seed(SEED, f"tuning_sample_fold0_v1:{target}"))
    sources = sorted(rows["dataset_source"].unique().tolist())
    counts = rows["dataset_source"].value_counts().to_dict()
    total = sum(counts[source] for source in sources)
    allocations = {}
    remainders = []
    for source in sources:
        exact = target * counts[source] / total
        allocations[source] = max(1 if target >= len(sources) else 0, int(np.floor(exact)))
        remainders.append((exact - np.floor(exact), source))
    while sum(allocations.values()) > target:
        source = max(sources, key=lambda s: allocations[s])
        allocations[source] -= 1
    while sum(allocations.values()) < target:
        source = max(sources, key=lambda s: (remainders[sources.index(s)][0], counts[s]))
        allocations[source] += 1
    selected_indices = []
    for source in sources:
        local = rows.loc[rows["dataset_source"] == source, "image_id"].sort_values().to_numpy()
        take = min(allocations[source], len(local))
        chosen = rng.choice(local, size=take, replace=False)
        selected_indices.extend(chosen.tolist())
    selected = rows.loc[rows["image_id"].isin(selected_indices)].copy()
    if len(selected) < target:
        remaining = rows.loc[~rows["image_id"].isin(selected["image_id"])]
        extra_ids = remaining["image_id"].sort_values().head(target - len(selected)).tolist()
        selected = pd.concat(
            [selected, rows.loc[rows["image_id"].isin(extra_ids)]], ignore_index=True
        )
    return selected.sort_values("image_id").reset_index(drop=True)


def _load_validation_pairs(rows: pd.DataFrame, condition: str, strength: str | None) -> list[dict]:
    column = get_input_column(condition, strength or PRIMARY_STRENGTH)
    pairs = []
    for _, row in rows.iterrows():
        pairs.append(
            {
                "image_id": row["image_id"],
                "dataset_source": row["dataset_source"],
                "input": load_image_rgb(resolve_dataset_path(row[column])),
                "target": load_image_rgb(resolve_dataset_path(row["clean_path"])),
            }
        )
    return pairs


def _apply_filter(kind: str, family: str, params: dict, image: np.ndarray) -> np.ndarray:
    if kind == "enhancement":
        return apply_enhancement(family, image, params)
    if kind == "denoising":
        return apply_denoising(family, image, params)
    raise ValueError(f"Unknown filter kind: {kind}")


def _evaluate_candidate(
    pairs: list[dict],
    kind: str,
    family: str,
    params: dict,
    device,
    lpips_batch_size: int = 4,
) -> dict:
    start = time.perf_counter()
    predictions = [_apply_filter(kind, family, params, pair["input"]) for pair in pairs]
    targets = [pair["target"] for pair in pairs]
    psnr_values = np.asarray([psnr(pred, target) for pred, target in zip(predictions, targets)])
    ssim_values = np.asarray([ssim(pred, target) for pred, target in zip(predictions, targets)])
    lpips_values = lpips_distance_batch(
        predictions, targets, device=device, batch_size=lpips_batch_size
    )
    elapsed = time.perf_counter() - start
    return {
        "family": family,
        "params_json": json.dumps(params, sort_keys=True),
        "mean_psnr": float(np.mean(psnr_values)),
        "std_psnr": float(np.std(psnr_values)),
        "mean_ssim": float(np.mean(ssim_values)),
        "std_ssim": float(np.std(ssim_values)),
        "mean_lpips": float(np.mean(lpips_values)),
        "std_lpips": float(np.std(lpips_values)),
        "n_images": int(len(pairs)),
        "elapsed_s": float(elapsed),
    }


def _rank_metrics(results: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    ranked = results.copy()
    rank_psnr = ranked["mean_psnr"].rank(ascending=False, method="min")
    rank_ssim = ranked["mean_ssim"].rank(ascending=False, method="min")
    rank_lpips = ranked["mean_lpips"].rank(ascending=True, method="min")
    ranked[f"{prefix}rank_psnr"] = rank_psnr
    ranked[f"{prefix}rank_ssim"] = rank_ssim
    ranked[f"{prefix}rank_lpips"] = rank_lpips
    ranked[f"{prefix}mean_rank"] = (rank_psnr + rank_ssim + rank_lpips) / 3.0
    return ranked


def _rank_candidates(results: pd.DataFrame) -> pd.DataFrame:
    results = _rank_metrics(results)
    results["is_selected"] = False
    best_index = results.sort_values(
        ["mean_rank", "mean_psnr"], ascending=[True, False]
    ).index[0]
    results.loc[best_index, "is_selected"] = True
    return results.sort_values(["mean_rank", "mean_psnr"], ascending=[True, False]).reset_index(
        drop=True
    )


def _cache_path(kind: str, condition_tag: str, family: str) -> Path:
    return CACHE_DIR / f"{kind}_{condition_tag}_{family}.csv"


def _evaluate_family(
    kind: str,
    family: str,
    candidates: list[dict],
    pairs: list[dict],
    device,
    condition_tag: str,
    force: bool,
) -> pd.DataFrame:
    cache_path = _cache_path(kind, condition_tag, family)
    if force and cache_path.exists():
        cache_path.unlink()
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
    else:
        cached = pd.DataFrame()
    index_by_json = {
        json.dumps(candidate, sort_keys=True): index
        for index, candidate in enumerate(candidates)
    }
    candidate_jsons = set(index_by_json)
    records = (
        [
            record
            for record in cached.to_dict(orient="records")
            if record.get("params_json") in candidate_jsons
        ]
        if not cached.empty
        else []
    )
    for record in records:
        record["candidate_index"] = index_by_json[record["params_json"]]
    known = {record["params_json"] for record in records}
    for candidate_index, params in enumerate(candidates):
        params_json = json.dumps(params, sort_keys=True)
        if params_json in known:
            logger.info("%s/%s candidate %d cached", kind, family, candidate_index)
            continue
        logger.info(
            "%s/%s candidate %d/%d: %s", kind, family, candidate_index + 1, len(candidates), params
        )
        record = _evaluate_candidate(pairs, kind, family, params, device)
        record.update(
            {
                "kind": kind,
                "condition": condition_tag,
                "candidate_index": candidate_index,
            }
        )
        records.append(record)
        known.add(params_json)
        ensure_dir(cache_path.parent)
        pd.DataFrame(records).to_csv(cache_path, index=False)
    return pd.DataFrame(records)


def _params_path(family: str, condition_tag: str) -> Path:
    return PARAMS / family / f"{condition_tag}.json"


def _run_task(
    kind: str,
    task: dict,
    rows: pd.DataFrame,
    profile: dict,
    force: bool,
) -> tuple[pd.DataFrame, list[dict]]:
    condition = task["condition"]
    strength = task["strength"]
    condition_tag = condition if kind == "enhancement" else f"{condition}_{strength}"
    pairs = _load_validation_pairs(rows, condition, strength)
    device = get_device(profile["device"])
    all_results = []
    selected_records = []
    for family in task["families"]:
        candidates = task["grids"][family]
        family_results = _evaluate_family(
            kind, family, candidates, pairs, device, condition_tag, force
        )
        ranked = _rank_candidates(family_results)
        best = ranked.iloc[0]
        best_params = json.loads(best["params_json"])
        params_path = _params_path(family, condition_tag)
        save_json(
            {
                "filter": family,
                "kind": kind,
                "input_condition": condition,
                "noise_strength": strength,
                "target": "clean_normal",
                "params": best_params,
                "validation": {
                    "psnr_mean": float(best["mean_psnr"]),
                    "psnr_std": float(best["std_psnr"]),
                    "ssim_mean": float(best["mean_ssim"]),
                    "ssim_std": float(best["std_ssim"]),
                    "lpips_mean": float(best["mean_lpips"]),
                    "lpips_std": float(best["std_lpips"]),
                    "within_family_rank_psnr": float(best["rank_psnr"]),
                    "within_family_rank_ssim": float(best["rank_ssim"]),
                    "within_family_rank_lpips": float(best["rank_lpips"]),
                    "within_family_mean_rank": float(best["mean_rank"]),
                    "rank_scope": "within_family",
                    "n_images": int(best["n_images"]),
                },
                "selection_rule": (
                    "within-family mean rank across PSNR, SSIM, LPIPS; PSNR tie-break"
                ),
                "candidates_tested": int(len(ranked)),
                "profile": profile["name"],
                "seed": SEED,
            },
            params_path,
        )
        family_results = ranked.rename(
            columns={
                "rank_psnr": "within_family_rank_psnr",
                "rank_ssim": "within_family_rank_ssim",
                "rank_lpips": "within_family_rank_lpips",
                "mean_rank": "within_family_mean_rank",
                "is_selected": "is_family_selected",
            }
        ).copy()
        family_results["rank_scope"] = "within_family"
        family_results["condition_tag"] = condition_tag
        all_results.append(family_results)
        selected_records.append(
            {
                "family": family,
                "condition": condition_tag,
                "params": best_params,
                "psnr_mean": float(best["mean_psnr"]),
                "ssim_mean": float(best["mean_ssim"]),
                "lpips_mean": float(best["mean_lpips"]),
                "within_family_rank_psnr": float(best["rank_psnr"]),
                "within_family_rank_ssim": float(best["rank_ssim"]),
                "within_family_rank_lpips": float(best["rank_lpips"]),
                "within_family_mean_rank": float(best["mean_rank"]),
                "params_path": str(params_path.relative_to(PARAMS.parent)),
            }
        )
    combined_family = pd.concat(all_results, ignore_index=True)
    combined_family = _rank_metrics(combined_family, prefix="all_candidate_")
    selected_frame = pd.DataFrame(selected_records)
    if not selected_frame.empty:
        ranking_frame = _rank_metrics(
            selected_frame.rename(
                columns={
                    "psnr_mean": "mean_psnr",
                    "ssim_mean": "mean_ssim",
                    "lpips_mean": "mean_lpips",
                }
            )
        )
        for source, target in (
            ("rank_psnr", "global_rank_psnr"),
            ("rank_ssim", "global_rank_ssim"),
            ("rank_lpips", "global_rank_lpips"),
            ("mean_rank", "global_mean_rank"),
        ):
            selected_frame[target] = ranking_frame[source]
        selected_frame["is_selected"] = False
        best_index = selected_frame.sort_values(
            ["global_mean_rank", "psnr_mean"], ascending=[True, False]
        ).index[0]
        selected_frame.loc[best_index, "is_selected"] = True
        selected_frame["rank_scope"] = "among_family_winners"
        selected_frame = selected_frame.sort_values(
            ["global_mean_rank", "psnr_mean"], ascending=[True, False]
        ).reset_index(drop=True)
        selected_records = selected_frame.to_dict(orient="records")
    return combined_family, selected_records


def run_tuning(force: bool = False, profile: dict | None = None) -> dict:
    """Tune all classical filters on validation fold 0 and persist params/results."""
    from src.config import get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    ensure_dir(TUNING_DIR)
    manifest = load_prepared_manifest()
    rows = select_tuning_rows(manifest, profile)
    sample_ids = rows["image_id"].tolist()
    config = _tuning_config(profile, sample_ids)
    expected_hash = config_hash(config)
    if not force and TUNING_METADATA_PATH.exists():
        metadata = json.loads(TUNING_METADATA_PATH.read_text(encoding="utf-8"))
        summary_path = TUNING_DIR / "summary.json"
        if metadata.get("status") == "complete" and metadata.get("config_hash") == expected_hash:
            if summary_path.exists():
                logger.info("Tuning artifacts already up to date; reusing %s", summary_path)
                return json.loads(summary_path.read_text(encoding="utf-8"))

    logger.info(
        "Tuning on %d validation images with profile %s", len(rows), profile["name"]
    )
    all_frames = []
    selected = {"enhancement": [], "denoising": []}
    for kind, task in TUNING_TASKS.items():
        frame, selected_records = _run_task(kind, task, rows, profile, force)
        csv_path = TUNING_DIR / f"{kind}_{task['condition']}.csv"
        frame.to_csv(csv_path, index=False)
        all_frames.append(frame)
        selected[kind] = selected_records

    summary = {
        "status": "complete",
        "config_hash": expected_hash,
        "config": config,
        "tuning_sample_count": int(len(rows)),
        "tuning_sample_ids": sample_ids,
        "selected_enhancement": selected["enhancement"],
        "selected_denoising": selected["denoising"],
        "results_files": {
            kind: str((TUNING_DIR / f"{kind}_{TUNING_TASKS[kind]['condition']}.csv").relative_to(RESULTS.parent))
            for kind in TUNING_TASKS
        },
    }
    save_json(summary, TUNING_DIR / "summary.json")
    save_json(
        {
            "status": "complete",
            "config_hash": expected_hash,
            "config": config,
            "tuning_sample_count": int(len(rows)),
            "tuning_sample_ids": sample_ids,
        },
        TUNING_METADATA_PATH,
    )
    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(TUNING_DIR / "all_candidates.csv", index=False)
    logger.info("Tuning complete: %d selected records", sum(len(v) for v in selected.values()))
    return summary

MIXED_TUNING_DIR = MIXED_TUNING_RESULTS
MIXED_CACHE_DIR = MIXED_TUNING_DIR / "cache"
MIXED_TUNING_METADATA_PATH = MIXED_TUNING_DIR / "tuning_metadata.json"

MIXED_TUNING_TASKS = {
    "enhancement_dark": {
        "kind": "enhancement",
        "condition": "dark",
        "strengths": (None,),
        "families": ENHANCEMENT_FILTERS,
        "grids": ENHANCEMENT_GRIDS,
        "condition_tag": "dark",
        "input_label": "dark",
    },
    "denoising_mixed": {
        "kind": "denoising",
        "condition": "noisy_only",
        "strengths": STRENGTHS,
        "families": DENOISING_FILTERS,
        "grids": DENOISING_GRIDS,
        "condition_tag": "noisy_only_mixed",
        "input_label": "noisy_normal_mixed",
    },
    "enhancement_dark_noisy_mixed": {
        "kind": "enhancement",
        "condition": "dark_noisy",
        "strengths": STRENGTHS,
        "families": ENHANCEMENT_FILTERS,
        "grids": ENHANCEMENT_GRIDS,
        "condition_tag": "dark_noisy_mixed",
        "input_label": "dark_noisy_mixed",
    },
}


def _load_validation_pairs_by_strength(
    rows: pd.DataFrame,
    condition: str,
    strengths: tuple[str | None, ...],
) -> dict[str, list[dict]]:
    if condition == "dark":
        return {"dark": _load_validation_pairs(rows, condition, None)}
    return {
        str(strength): _load_validation_pairs(rows, condition, str(strength))
        for strength in strengths
        if strength is not None
    }


def _mixed_metric_record(
    family: str,
    params: dict,
    per_strength: dict[str, dict],
    elapsed: float,
    n_images: int,
) -> dict:
    strengths = list(per_strength)
    psnr_stack = np.stack([np.asarray(per_strength[s]["psnr_values"]) for s in strengths])
    ssim_stack = np.stack([np.asarray(per_strength[s]["ssim_values"]) for s in strengths])
    lpips_stack = np.stack([np.asarray(per_strength[s]["lpips_values"]) for s in strengths])
    mixed_psnr = psnr_stack.mean(axis=0)
    mixed_ssim = ssim_stack.mean(axis=0)
    mixed_lpips = lpips_stack.mean(axis=0)
    strength_summary = {}
    for strength in strengths:
        values = per_strength[strength]
        strength_summary[strength] = {
            "psnr_mean": float(np.mean(values["psnr_values"])),
            "psnr_std": float(np.std(values["psnr_values"])),
            "ssim_mean": float(np.mean(values["ssim_values"])),
            "ssim_std": float(np.std(values["ssim_values"])),
            "lpips_mean": float(np.mean(values["lpips_values"])),
            "lpips_std": float(np.std(values["lpips_values"])),
            "n_images": int(len(values["psnr_values"])),
        }
    worst_psnr_strength = min(strengths, key=lambda s: strength_summary[s]["psnr_mean"])
    worst_ssim_strength = min(strengths, key=lambda s: strength_summary[s]["ssim_mean"])
    worst_lpips_strength = max(strengths, key=lambda s: strength_summary[s]["lpips_mean"])
    record = {
        "family": family,
        "params_json": json.dumps(params, sort_keys=True),
        "mean_psnr": float(np.mean(mixed_psnr)),
        "std_psnr": float(np.std(mixed_psnr)),
        "mean_ssim": float(np.mean(mixed_ssim)),
        "std_ssim": float(np.std(mixed_ssim)),
        "mean_lpips": float(np.mean(mixed_lpips)),
        "std_lpips": float(np.std(mixed_lpips)),
        "n_images": int(n_images),
        "elapsed_s": float(elapsed),
        "worst_psnr": float(strength_summary[worst_psnr_strength]["psnr_mean"]),
        "worst_psnr_strength": worst_psnr_strength,
        "worst_ssim": float(strength_summary[worst_ssim_strength]["ssim_mean"]),
        "worst_ssim_strength": worst_ssim_strength,
        "worst_lpips": float(strength_summary[worst_lpips_strength]["lpips_mean"]),
        "worst_lpips_strength": worst_lpips_strength,
        "per_strength_json": json.dumps(strength_summary, sort_keys=True),
    }
    for strength in STRENGTHS:
        if strength in strength_summary:
            for metric in ("psnr", "ssim", "lpips"):
                record[f"{strength}_{metric}_mean"] = strength_summary[strength][f"{metric}_mean"]
                record[f"{strength}_{metric}_std"] = strength_summary[strength][f"{metric}_std"]
    return record


def _evaluate_predictor_mixed(
    pairs_by_strength: dict[str, list[dict]],
    predictor,
    device,
    family: str,
    params: dict,
    lpips_batch_size: int = 4,
) -> dict:
    start = time.perf_counter()
    per_strength = {}
    n_images = None
    for strength, pairs in pairs_by_strength.items():
        n_images = len(pairs)
        predictions = [predictor(pair["input"]) for pair in pairs]
        targets = [pair["target"] for pair in pairs]
        psnr_values = np.asarray(
            [psnr(pred, target) for pred, target in zip(predictions, targets)]
        )
        ssim_values = np.asarray(
            [ssim(pred, target) for pred, target in zip(predictions, targets)]
        )
        lpips_values = lpips_distance_batch(
            predictions, targets, device=device, batch_size=lpips_batch_size
        )
        per_strength[strength] = {
            "psnr_values": psnr_values,
            "ssim_values": ssim_values,
            "lpips_values": np.asarray(lpips_values),
        }
    elapsed = time.perf_counter() - start
    return _mixed_metric_record(family, params, per_strength, elapsed, int(n_images or 0))


def _evaluate_candidate_mixed(
    pairs_by_strength: dict[str, list[dict]],
    kind: str,
    family: str,
    params: dict,
    device,
    lpips_batch_size: int = 4,
) -> dict:
    def predictor(image: np.ndarray) -> np.ndarray:
        return _apply_filter(kind, family, params, image)

    return _evaluate_predictor_mixed(
        pairs_by_strength,
        predictor,
        device,
        family,
        params,
        lpips_batch_size=lpips_batch_size,
    )


def _mixed_cache_path(
    kind: str, condition_tag: str, family: str, cache_key: str = ""
) -> Path:
    suffix = f"_{cache_key}" if cache_key else ""
    return MIXED_CACHE_DIR / f"{kind}_{condition_tag}_{family}{suffix}.csv"


def _evaluate_mixed_family(
    kind: str,
    family: str,
    candidates: list[dict],
    pairs_by_strength: dict[str, list[dict]],
    device,
    condition_tag: str,
    force: bool,
    cache_key: str = "",
) -> pd.DataFrame:
    cache_path = _mixed_cache_path(kind, condition_tag, family, cache_key)
    if force and cache_path.exists():
        cache_path.unlink()
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
    else:
        cached = pd.DataFrame()
    index_by_json = {
        json.dumps(candidate, sort_keys=True): index
        for index, candidate in enumerate(candidates)
    }
    candidate_jsons = set(index_by_json)
    records = (
        [
            record
            for record in cached.to_dict(orient="records")
            if record.get("params_json") in candidate_jsons
        ]
        if not cached.empty
        else []
    )
    for record in records:
        record["candidate_index"] = index_by_json[record["params_json"]]
    known = {record["params_json"] for record in records}
    for candidate_index, params in enumerate(candidates):
        params_json = json.dumps(params, sort_keys=True)
        if params_json in known:
            logger.info("mixed %s/%s candidate %d cached", kind, family, candidate_index)
            continue
        logger.info(
            "mixed %s/%s candidate %d/%d: %s",
            kind,
            family,
            candidate_index + 1,
            len(candidates),
            params,
        )
        record = _evaluate_candidate_mixed(pairs_by_strength, kind, family, params, device)
        record.update(
            {
                "kind": kind,
                "condition": condition_tag,
                "candidate_index": candidate_index,
            }
        )
        records.append(record)
        known.add(params_json)
        ensure_dir(cache_path.parent)
        pd.DataFrame(records).to_csv(cache_path, index=False)
    return pd.DataFrame(records)


def _rank_mixed_candidates(results: pd.DataFrame) -> pd.DataFrame:
    ranked = _rank_candidates(results)
    if "worst_psnr" in ranked.columns:
        rank_worst_psnr = ranked["worst_psnr"].rank(ascending=False, method="min")
        rank_worst_ssim = ranked["worst_ssim"].rank(ascending=False, method="min")
        rank_worst_lpips = ranked["worst_lpips"].rank(ascending=True, method="min")
        ranked["rank_worst_psnr"] = rank_worst_psnr
        ranked["rank_worst_ssim"] = rank_worst_ssim
        ranked["rank_worst_lpips"] = rank_worst_lpips
        ranked["worst_strength_mean_rank"] = (
            rank_worst_psnr + rank_worst_ssim + rank_worst_lpips
        ) / 3.0
    return ranked


def _mixed_refinement_candidates(kind: str, family: str, params: dict) -> list[dict]:
    """Bounded local perturbations around the best coarse candidate."""
    candidates: list[dict] = []

    def add_variant(**changes) -> None:
        candidate = dict(params)
        candidate.update(changes)
        if candidate != params:
            candidates.append(candidate)

    if family == "gamma":
        base = float(params.get("gamma", 0.5))
        for factor in (0.95, 1.05):
            add_variant(gamma=float(np.clip(base * factor, 0.05, 2.0)))
    elif family == "clahe":
        clip = float(params.get("clip_limit", 2.0))
        for factor in (0.9, 1.1):
            add_variant(clip_limit=float(np.clip(clip * factor, 0.5, 12.0)))
    elif family == "retinex":
        gain = float(params.get("gain", 1.0))
        offset = float(params.get("offset", 0.0))
        for delta in (-0.05, 0.05):
            add_variant(gain=float(np.clip(gain + delta, 0.5, 2.0)))
        for delta in (-0.02, 0.02):
            add_variant(offset=float(np.clip(offset + delta, -0.25, 0.25)))
    elif family == "lime":
        gamma = float(params.get("gamma", 0.6))
        radius = int(params.get("radius", 20))
        for delta in (-0.05, 0.05):
            add_variant(gamma=float(np.clip(gamma + delta, 0.2, 1.2)))
        for factor in (0.9, 1.1):
            add_variant(radius=int(np.clip(round(radius * factor), 3, 200)))
    elif family == "msrcr":
        gain = float(params.get("gain", 1.0))
        offset = float(params.get("offset", 0.0))
        alpha = float(params.get("alpha", 125.0))
        for delta in (-0.05, 0.05):
            add_variant(gain=float(np.clip(gain + delta, 0.5, 2.0)))
        for delta in (-0.02, 0.02):
            add_variant(offset=float(np.clip(offset + delta, -0.25, 0.35)))
        for factor in (0.9, 1.1):
            add_variant(alpha=float(np.clip(alpha * factor, 10.0, 400.0)))
    elif family == "gaussian":
        sigma = float(params.get("sigma", 1.0))
        for factor in (0.97, 1.03):
            add_variant(sigma=float(np.clip(sigma * factor, 0.05, 5.0)))
    elif family == "median":
        kernel = int(params.get("kernel_size", 3))
        for delta in (-2, 2):
            new_kernel = int(np.clip(kernel + delta, 3, 21))
            if new_kernel % 2 == 0:
                new_kernel += 1
            add_variant(kernel_size=new_kernel)
    elif family == "bilateral":
        sigma_color = float(params.get("sigma_color", 0.08))
        sigma_space = float(params.get("sigma_space", 5.0))
        for factor in (0.9, 1.1):
            add_variant(sigma_color=float(np.clip(sigma_color * factor, 0.01, 1.0)))
            add_variant(sigma_space=float(np.clip(sigma_space * factor, 0.5, 30.0)))
    elif family == "nlm":
        h = float(params.get("h", 5.0))
        h_color = float(params.get("h_color", h))
        for factor in (0.9, 1.1):
            add_variant(h=float(np.clip(h * factor, 0.5, 100.0)))
            add_variant(h_color=float(np.clip(h_color * factor, 0.5, 100.0)))
    elif family == "bm3d":
        sigma = float(params.get("sigma", 0.1))
        for factor in (0.97, 1.03):
            add_variant(sigma=float(np.clip(sigma * factor, 0.001, 1.0)))

    unique = []
    seen = {json.dumps(params, sort_keys=True)}
    for candidate in candidates:
        key = json.dumps(candidate, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _mixed_params_path(family: str, condition_tag: str) -> Path:
    return MIXED_PARAMS / family / f"{condition_tag}.json"


def _mixed_tuning_config(profile: dict, sample_ids: list[str]) -> dict:
    return {
        "seed": SEED,
        "profile": profile["name"],
        "tuning_max_images": profile["tuning_max_images"],
        "fold": 0,
        "num_folds": NUM_FOLDS,
        "protocol": MIXED_NOISE_PROTOCOL,
        "noise_strengths": list(MIXED_STRENGTHS),
        "ranking_version": "mixed_equal_weight_with_worst_strength_diagnostics_v1",
        "enhancement_grids": ENHANCEMENT_GRIDS,
        "denoising_grids": DENOISING_GRIDS,
        "refinement": "bounded_local_perturbation_around_best_coarse_candidate",
        "sample_image_ids": sample_ids,
        "selection_rule": (
            "within-family mean rank across equal-weight mixed PSNR, SSIM, LPIPS; "
            "PSNR tie-break; worst-strength metrics reported as secondary diagnostics"
        ),
    }


def _run_mixed_task(
    task_name: str,
    task: dict,
    rows: pd.DataFrame,
    profile: dict,
    force: bool,
) -> tuple[pd.DataFrame, list[dict]]:
    kind = task["kind"]
    condition = task["condition"]
    condition_tag = task["condition_tag"]
    pairs_by_strength = _load_validation_pairs_by_strength(
        rows, condition, task["strengths"]
    )
    device = get_device(profile["device"])
    cache_key = config_hash(_mixed_tuning_config(profile, rows["image_id"].tolist()))[:12]
    all_results = []
    selected_records = []
    for family in task["families"]:
        candidates = list(task["grids"][family])
        family_results = _evaluate_mixed_family(
            kind,
            family,
            candidates,
            pairs_by_strength,
            device,
            condition_tag,
            force,
            cache_key=cache_key,
        )
        ranked = _rank_mixed_candidates(family_results)
        best = ranked.iloc[0]
        best_params = json.loads(best["params_json"])
        refined = _mixed_refinement_candidates(kind, family, best_params)
        if refined:
            family_results = _evaluate_mixed_family(
                kind,
                family,
                candidates + refined,
                pairs_by_strength,
                device,
                condition_tag,
                force,
                cache_key=cache_key,
            )
            ranked = _rank_mixed_candidates(family_results)
            best = ranked.iloc[0]
            best_params = json.loads(best["params_json"])
        params_path = _mixed_params_path(family, condition_tag)
        save_json(
            {
                "filter": family,
                "kind": kind,
                "input_condition": condition,
                "noise_strength": MIXED_STRENGTH if len(task["strengths"]) > 1 else None,
                "noise_strengths": [s for s in task["strengths"] if s is not None],
                "protocol": MIXED_NOISE_PROTOCOL if len(task["strengths"]) > 1 else "medium",
                "target": "clean_normal",
                "params": best_params,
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
                    "within_family_rank_psnr": float(best["rank_psnr"]),
                    "within_family_rank_ssim": float(best["rank_ssim"]),
                    "within_family_rank_lpips": float(best["rank_lpips"]),
                    "within_family_mean_rank": float(best["mean_rank"]),
                    "worst_strength_mean_rank": float(
                        best.get("worst_strength_mean_rank", best["mean_rank"])
                    ),
                    "rank_scope": "within_family",
                    "n_images": int(best["n_images"]),
                },
                "selection_rule": (
                    "within-family mean rank across equal-weight mixed PSNR, SSIM, LPIPS; "
                    "PSNR tie-break; worst-strength metrics reported as secondary diagnostics"
                ),
                "candidates_tested": int(len(ranked)),
                "profile": profile["name"],
                "seed": SEED,
            },
            params_path,
        )
        family_results = ranked.rename(
            columns={
                "rank_psnr": "within_family_rank_psnr",
                "rank_ssim": "within_family_rank_ssim",
                "rank_lpips": "within_family_rank_lpips",
                "mean_rank": "within_family_mean_rank",
                "is_selected": "is_family_selected",
            }
        ).copy()
        family_results["rank_scope"] = "within_family"
        family_results["condition_tag"] = condition_tag
        all_results.append(family_results)
        selected_records.append(
            {
                "family": family,
                "condition": condition_tag,
                "params": best_params,
                "psnr_mean": float(best["mean_psnr"]),
                "ssim_mean": float(best["mean_ssim"]),
                "lpips_mean": float(best["mean_lpips"]),
                "worst_psnr": float(best.get("worst_psnr", best["mean_psnr"])),
                "worst_psnr_strength": best.get("worst_psnr_strength"),
                "worst_ssim": float(best.get("worst_ssim", best["mean_ssim"])),
                "worst_ssim_strength": best.get("worst_ssim_strength"),
                "worst_lpips": float(best.get("worst_lpips", best["mean_lpips"])),
                "worst_lpips_strength": best.get("worst_lpips_strength"),
                "within_family_rank_psnr": float(best["rank_psnr"]),
                "within_family_rank_ssim": float(best["rank_ssim"]),
                "within_family_rank_lpips": float(best["rank_lpips"]),
                "within_family_mean_rank": float(best["mean_rank"]),
                "params_path": str(params_path.relative_to(PARAMS.parent)),
            }
        )
    combined_family = pd.concat(all_results, ignore_index=True)
    combined_family = _rank_metrics(combined_family, prefix="all_candidate_")
    selected_frame = pd.DataFrame(selected_records)
    if not selected_frame.empty:
        ranking_frame = _rank_metrics(
            selected_frame.rename(
                columns={
                    "psnr_mean": "mean_psnr",
                    "ssim_mean": "mean_ssim",
                    "lpips_mean": "mean_lpips",
                }
            )
        )
        for source, target in (
            ("rank_psnr", "global_rank_psnr"),
            ("rank_ssim", "global_rank_ssim"),
            ("rank_lpips", "global_rank_lpips"),
            ("mean_rank", "global_mean_rank"),
        ):
            selected_frame[target] = ranking_frame[source]
        selected_frame["is_selected"] = False
        best_index = selected_frame.sort_values(
            ["global_mean_rank", "psnr_mean"], ascending=[True, False]
        ).index[0]
        selected_frame.loc[best_index, "is_selected"] = True
        selected_frame["rank_scope"] = "among_family_winners"
        selected_frame = selected_frame.sort_values(
            ["global_mean_rank", "psnr_mean"], ascending=[True, False]
        ).reset_index(drop=True)
        selected_records = selected_frame.to_dict(orient="records")
    return combined_family, selected_records


def run_mixed_tuning(force: bool = False, profile: dict | None = None) -> dict:
    """Tune classical filters for the balanced mixed-noise protocol."""
    from src.config import get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    ensure_dir(MIXED_TUNING_DIR)
    manifest = load_prepared_manifest()
    rows = select_tuning_rows(manifest, profile)
    sample_ids = rows["image_id"].tolist()
    config = _mixed_tuning_config(profile, sample_ids)
    expected_hash = config_hash(config)
    if not force and MIXED_TUNING_METADATA_PATH.exists():
        metadata = json.loads(MIXED_TUNING_METADATA_PATH.read_text(encoding="utf-8"))
        summary_path = MIXED_TUNING_DIR / "summary.json"
        if metadata.get("status") == "complete" and metadata.get("config_hash") == expected_hash:
            if summary_path.exists():
                logger.info("Mixed tuning artifacts already up to date; reusing %s", summary_path)
                return json.loads(summary_path.read_text(encoding="utf-8"))

    logger.info(
        "Mixed tuning on %d validation images with profile %s", len(rows), profile["name"]
    )
    all_frames = []
    selected_by_task: dict[str, list[dict]] = {}
    results_files = {}
    for task_name, task in MIXED_TUNING_TASKS.items():
        frame, selected_records = _run_mixed_task(task_name, task, rows, profile, force)
        csv_path = MIXED_TUNING_DIR / f"{task['kind']}_{task['condition_tag']}.csv"
        frame.to_csv(csv_path, index=False)
        all_frames.append(frame)
        selected_by_task[task_name] = selected_records
        results_files[task_name] = str(csv_path.relative_to(RESULTS.parent))

    summary = {
        "status": "complete",
        "protocol": MIXED_NOISE_PROTOCOL,
        "noise_strengths": list(MIXED_STRENGTHS),
        "config_hash": expected_hash,
        "config": config,
        "tuning_sample_count": int(len(rows)),
        "tuning_sample_ids": sample_ids,
        "selected_enhancement": selected_by_task["enhancement_dark"],
        "selected_denoising": selected_by_task["denoising_mixed"],
        "selected_enhancement_dark_noisy": selected_by_task["enhancement_dark_noisy_mixed"],
        "selected_by_task": selected_by_task,
        "results_files": results_files,
    }
    save_json(summary, MIXED_TUNING_DIR / "summary.json")
    save_json(
        {
            "status": "complete",
            "protocol": MIXED_NOISE_PROTOCOL,
            "config_hash": expected_hash,
            "config": config,
            "tuning_sample_count": int(len(rows)),
            "tuning_sample_ids": sample_ids,
        },
        MIXED_TUNING_METADATA_PATH,
    )
    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(MIXED_TUNING_DIR / "all_candidates.csv", index=False)
    logger.info(
        "Mixed tuning complete: %d selected records",
        sum(len(v) for v in selected_by_task.values()),
    )
    return summary
