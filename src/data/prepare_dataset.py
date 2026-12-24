"""Stage I: dataset scanning, duplicate/leakage checks, noise generation, and manifests."""

from __future__ import annotations

import hashlib
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.config import (
    CONDITIONS,
    DATASETS,
    NOISE_MODEL,
    NUM_FOLDS,
    PRIMARY_STRENGTH,
    RAW_DATASET_DIRS,
    RAW_DATA,
    SEED,
    SPLIT_DIRS,
    SPLITS,
    STRENGTHS,
)
from src.data.noise import add_noise_to_image
from src.utils import (
    config_hash,
    ensure_dir,
    float_to_uint8,
    load_image_rgb,
    load_json,
    save_image_rgb,
    save_json,
)

logger = logging.getLogger(__name__)

DUP_SIM_THRESHOLD = 0.98
MANIFEST_PATH = DATASETS / "manifest.csv"
PREPARED_MANIFEST_PATH = DATASETS / "prepared_manifest.csv"
METADATA_PATH = DATASETS / "metadata.json"


def _pixel_hash(image_uint8: np.ndarray) -> str:
    return hashlib.md5(image_uint8.tobytes()).hexdigest()


def _thumbnail_vector(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Unable to read image: {path}")
    thumb = cv2.resize(image, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    thumb -= thumb.mean()
    norm = float(np.linalg.norm(thumb))
    return thumb / (norm + 1e-8)


def scan_raw_pairs() -> pd.DataFrame:
    """Scan raw LOL subsets and validate Low/Normal pair filenames."""
    rows = []
    for source, base in RAW_DATASET_DIRS.items():
        for split in SPLITS:
            split_dir = base / SPLIT_DIRS[split]
            low_dir = split_dir / "Low"
            normal_dir = split_dir / "Normal"
            low_files = {p.name for p in low_dir.glob("*.png") if p.is_file()}
            normal_files = {p.name for p in normal_dir.glob("*.png") if p.is_file()}
            if low_files != normal_files:
                missing_low = sorted(normal_files - low_files)[:5]
                missing_normal = sorted(low_files - normal_files)[:5]
                raise ValueError(
                    f"Filename mismatch in {split_dir}: missing_low={missing_low}, missing_normal={missing_normal}"
                )
            if not low_files:
                raise ValueError(f"No paired images found in {split_dir}")
            for filename in sorted(normal_files):
                normal_path = normal_dir / filename
                low_path = low_dir / filename
                from PIL import Image

                with Image.open(normal_path) as image:
                    width, height = image.size
                with Image.open(low_path) as low_image:
                    if low_image.size != (width, height):
                        raise ValueError(f"Size mismatch for {low_path} and {normal_path}")
                rows.append(
                    {
                        "dataset_source": source,
                        "split": split,
                        "filename": filename,
                        "image_id": f"{source}/{split}/{filename}",
                        "low_source_path": str(low_path.relative_to(RAW_DATA.parent)),
                        "normal_source_path": str(normal_path.relative_to(RAW_DATA.parent)),
                        "width": width,
                        "height": height,
                    }
                )
    return pd.DataFrame(rows)


def _scene_components(normal_paths: list[Path], threshold: float = DUP_SIM_THRESHOLD) -> np.ndarray:
    thumbs = np.stack([_thumbnail_vector(path) for path in normal_paths]).astype(np.float32)
    similarity = thumbs @ thumbs.T
    adjacency = similarity > threshold
    _, labels = connected_components(csr_matrix(adjacency), directed=False)
    return labels


def detect_duplicates_and_leakage(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Flag duplicate pairs and train images whose scene overlaps the locked test pool."""
    normal_paths = [Path(row) for row in df["normal_source_path"]]
    low_paths = [Path(row) for row in df["low_source_path"]]

    normal_hashes = []
    pair_hashes = []
    for low_path, normal_path in zip(low_paths, normal_paths):
        normal_image = load_image_rgb(normal_path)
        low_image = load_image_rgb(low_path)
        normal_u8 = float_to_uint8(normal_image)
        low_u8 = float_to_uint8(low_image)
        normal_hashes.append(_pixel_hash(normal_u8))
        combined = hashlib.md5(normal_u8.tobytes() + low_u8.tobytes()).hexdigest()
        pair_hashes.append(combined)
    df = df.copy()
    df["normal_hash"] = normal_hashes
    df["pair_hash"] = pair_hashes

    scene_labels = _scene_components(normal_paths, DUP_SIM_THRESHOLD)
    df["scene_group"] = [f"scene_{label:04d}" for label in scene_labels]

    test_scene_groups = set(df.loc[df["split"] == "test", "scene_group"])
    df["leak_overlap"] = (df["split"] == "train") & df["scene_group"].isin(test_scene_groups)

    train_mask = df["split"] == "train"
    df["kept"] = True
    df.loc[df["leak_overlap"], "kept"] = False

    duplicate_train = pd.Series(False, index=df.index)
    seen_pair_hashes: set[str] = set()
    for index, row in df.iterrows():
        if row["split"] != "train" or not row["kept"]:
            continue
        if row["pair_hash"] in seen_pair_hashes:
            duplicate_train.loc[index] = True
        else:
            seen_pair_hashes.add(row["pair_hash"])
    df["duplicate_train_removed"] = duplicate_train
    df.loc[duplicate_train, "kept"] = False

    def _hash_duplicate_groups(column: str) -> int:
        counts = Counter(df.loc[df[column].notna(), column])
        return int(sum(1 for value in counts.values() if value > 1))

    leak_hashes = set(df.loc[df["split"] == "test", "normal_hash"])
    exact_normal_leaks = df.loc[(df["split"] == "train") & df["normal_hash"].isin(leak_hashes)]
    report = {
        "raw_pair_count": int(len(df)),
        "raw_counts_by_source_split": {
            f"{source}/{split}": int(len(group))
            for (source, split), group in df.groupby(["dataset_source", "split"])
        },
        "scanned_counts_by_source": df["dataset_source"].value_counts().sort_index().to_dict(),
        "exact_normal_duplicate_groups": _hash_duplicate_groups("normal_hash"),
        "exact_pair_duplicate_groups": _hash_duplicate_groups("pair_hash"),
        "train_exact_normal_leaks_to_test": int(len(exact_normal_leaks)),
        "train_scene_overlap_removed": int(df["leak_overlap"].sum()),
        "train_exact_pair_duplicates_removed": int(duplicate_train.sum()),
        "train_removed_total": int((~df.loc[train_mask, "kept"]).sum()),
        "kept_counts_by_source_split": {
            f"{source}/{split}": int(len(group))
            for (source, split), group in df.loc[df["kept"]].groupby(["dataset_source", "split"])
        },
        "kept_train_count": int((df["kept"] & train_mask).sum()),
        "kept_test_count": int((df["kept"] & (df["split"] == "test")).sum()),
        "near_duplicate_similarity_threshold": DUP_SIM_THRESHOLD,
        "scene_group_count_kept_train": int(df.loc[df["kept"] & train_mask, "scene_group"].nunique()),
    }
    return df, report


def assign_scene_folds(df: pd.DataFrame, num_folds: int = NUM_FOLDS) -> pd.DataFrame:
    """Assign balanced folds without splitting a scene group across folds."""
    df = df.copy()
    df["fold"] = np.nan
    train_mask = df["split"] == "train"
    kept_train = df.loc[train_mask & df["kept"]]
    group_sizes = (
        kept_train.groupby("scene_group")["image_id"]
        .count()
        .sort_values(ascending=False)
        .reset_index(name="image_count")
    )
    loads = [0] * num_folds
    group_to_fold: dict[str, int] = {}
    for _, row in group_sizes.iterrows():
        fold = min(range(num_folds), key=lambda f: (loads[f], f))
        group_to_fold[row["scene_group"]] = fold
        loads[fold] += int(row["image_count"])
    for index, row in df.loc[train_mask & df["kept"]].iterrows():
        df.loc[index, "fold"] = int(group_to_fold[row["scene_group"]])
    return df


def _dataset_rel_paths(row: pd.Series) -> dict[str, str]:
    source = row["dataset_source"]
    split = row["split"]
    filename = row["filename"]
    base = Path("datasets")
    paths = {
        "clean_path": str(base / "clean" / split / source / filename),
        "dark_path": str(base / "dark" / split / source / filename),
    }
    for strength in STRENGTHS:
        paths[f"noisy_only_{strength}_path"] = str(
            base / "noisy_only" / strength / split / source / filename
        )
        paths[f"dark_noisy_{strength}_path"] = str(
            base / "dark_noisy" / strength / split / source / filename
        )
    return paths


def _has_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _prepare_row(task: tuple[dict, bool]) -> dict:
    row, force = task
    source = row["dataset_source"]
    split = row["split"]
    filename = row["filename"]
    clean_path = DATASETS / "clean" / split / source / filename
    dark_path = DATASETS / "dark" / split / source / filename
    clean_image = load_image_rgb(RAW_DATA.parent / row["normal_source_path"])
    dark_image = load_image_rgb(RAW_DATA.parent / row["low_source_path"])
    if force or not _has_nonempty_file(clean_path):
        save_image_rgb(clean_path, clean_image)
    if force or not _has_nonempty_file(dark_path):
        save_image_rgb(dark_path, dark_image)
    rel_key = f"{source}/{split}/{filename}"
    path_row = _dataset_rel_paths(pd.Series(row))
    for strength in STRENGTHS:
        noisy_path = DATASETS / "noisy_only" / strength / split / source / filename
        dark_noisy_path = DATASETS / "dark_noisy" / strength / split / source / filename
        if force or not _has_nonempty_file(noisy_path):
            noisy = add_noise_to_image(clean_image, strength, rel_key, "noisy_only", SEED)
            save_image_rgb(noisy_path, noisy)
        if force or not _has_nonempty_file(dark_noisy_path):
            dark_noisy = add_noise_to_image(
                dark_image, strength, rel_key, "dark_noisy", SEED
            )
            save_image_rgb(dark_noisy_path, dark_noisy)
    return {
        "dataset_source": source,
        "split": split,
        "filename": filename,
        "image_id": row["image_id"],
        "width": int(row["width"]),
        "height": int(row["height"]),
        "scene_group": row["scene_group"],
        "fold": row["fold"] if split == "train" else np.nan,
        **path_row,
    }


def _prepare_images(df: pd.DataFrame, force: bool, max_workers: int | None = None) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    import os

    kept = df.loc[df["kept"]].copy()
    tasks = [(row.to_dict(), force) for _, row in kept.iterrows()]
    workers = max_workers or min(8, os.cpu_count() or 1)
    if workers <= 1:
        records = [_prepare_row(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            records = list(executor.map(_prepare_row, tasks, chunksize=8))
    return pd.DataFrame(records)


def _validate_prepared(prepared: pd.DataFrame) -> dict:
    from src.metrics.metrics import psnr

    sample = prepared.loc[prepared["split"] == "test"].head(3)
    rankings = {}
    for strength in STRENGTHS:
        values = []
        for _, row in sample.iterrows():
            clean = load_image_rgb(DATASETS.parent / row["clean_path"])
            noisy = load_image_rgb(DATASETS.parent / row[f"noisy_only_{strength}_path"])
            values.append(float(psnr(noisy, clean)))
        rankings[strength] = float(np.mean(values))
    monotonic = rankings["low"] > rankings["medium"] > rankings["high"]
    return {
        "sample_noisy_only_mean_psnr_db": rankings,
        "noise_strength_monotonic_degradation": bool(monotonic),
        "prepared_rows": int(len(prepared)),
        "prepared_counts_by_split": prepared["split"].value_counts().to_dict(),
        "prepared_counts_by_source_split": {
            f"{source}/{split}": int(len(group))
            for (source, split), group in prepared.groupby(["dataset_source", "split"])
        },
    }


def _dataset_config() -> dict:
    return {
        "seed": SEED,
        "noise_model": NOISE_MODEL,
        "conditions": list(CONDITIONS),
        "strengths": list(STRENGTHS),
        "primary_strength": PRIMARY_STRENGTH,
        "dup_sim_threshold": DUP_SIM_THRESHOLD,
        "raw_dataset_dirs": {k: str(v.relative_to(RAW_DATA.parent)) for k, v in RAW_DATASET_DIRS.items()},
    }


def _check_idempotence(force: bool) -> bool:
    expected_hash = config_hash(_dataset_config())
    if force or not METADATA_PATH.exists() or not PREPARED_MANIFEST_PATH.exists():
        return False
    try:
        metadata = load_json(METADATA_PATH)
        return metadata.get("config_hash") == expected_hash and metadata.get("status") == "complete"
    except Exception:
        return False


def prepare_dataset(force: bool = False) -> dict:
    """Prepare the combined dataset, noise variants, manifests, folds, and metadata."""
    ensure_dir(DATASETS)
    if _check_idempotence(force):
        logger.info("Dataset artifacts already up to date; reusing %s", METADATA_PATH)
        return load_json(METADATA_PATH)

    logger.info("Scanning raw LOL pairs...")
    raw_df = scan_raw_pairs()
    logger.info("Scanned %d pairs", len(raw_df))
    df, duplicate_report = detect_duplicates_and_leakage(raw_df)
    df = assign_scene_folds(df)
    df.to_csv(MANIFEST_PATH, index=False)

    logger.info("Generating prepared images and noise variants...")
    prepared = _prepare_images(df, force=force)
    prepared.to_csv(PREPARED_MANIFEST_PATH, index=False)

    validation = _validate_prepared(prepared)
    config = _dataset_config()
    metadata = {
        "status": "complete",
        "config_hash": config_hash(config),
        "config": config,
        "duplicate_report": duplicate_report,
        "validation": validation,
        "fold_sizes": {
            int(fold): int(count)
            for fold, count in df.loc[df["kept"] & (df["split"] == "train"), "fold"]
            .astype(int)
            .value_counts()
            .sort_index()
            .items()
        },
        "classical_condition_mapping": {
            "dark": "dark_path",
            "noisy_only": {
                "low": "noisy_only_low_path",
                "medium": "noisy_only_medium_path",
                "high": "noisy_only_high_path",
            },
            "dark_noisy": {
                "low": "dark_noisy_low_path",
                "medium": "dark_noisy_medium_path",
                "high": "dark_noisy_high_path",
            },
        },
    }
    save_json(metadata, METADATA_PATH)
    logger.info("Dataset preparation complete: %d kept pairs", len(prepared))
    return metadata


def get_input_column(condition: str, strength: str = PRIMARY_STRENGTH) -> str:
    if condition == "dark":
        return "dark_path"
    if condition == "noisy_only":
        return f"noisy_only_{strength}_path"
    if condition == "dark_noisy":
        return f"dark_noisy_{strength}_path"
    raise ValueError(f"Unknown condition: {condition}")


def get_input_columns(
    condition: str, strengths: tuple[str, ...] = STRENGTHS
) -> list[str]:
    if condition == "dark":
        return [get_input_column(condition)]
    return [get_input_column(condition, strength) for strength in strengths]


def resolve_dataset_path(relative_path: str) -> Path:
    return DATASETS.parent / relative_path


def load_prepared_manifest() -> pd.DataFrame:
    if not PREPARED_MANIFEST_PATH.exists():
        raise FileNotFoundError("Prepared manifest missing; run prepare_dataset() first")
    return pd.read_csv(PREPARED_MANIFEST_PATH)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    prepare_dataset(force="--force" in sys.argv)
