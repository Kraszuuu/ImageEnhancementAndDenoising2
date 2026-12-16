"""Stage II: PSNR, SSIM, LPIPS, timing, and metric aggregation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as skimage_ssim

from src.utils import get_device, load_image_rgb

_LPIPS_CACHE: dict[tuple[str, str], object] = {}


def _as_rgb_float(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H,W,3), got shape {image.shape}")
    return np.clip(image, 0.0, 1.0)


def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    pred = _as_rgb_float(pred)
    target = _as_rgb_float(target)
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    if mse <= 1e-15:
        return float("inf")
    return float(10.0 * np.log10((data_range**2) / mse))


def ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    pred = _as_rgb_float(pred)
    target = _as_rgb_float(target)
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")
    min_dim = min(pred.shape[0], pred.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    if win_size < 3:
        win_size = 3
    return float(
        skimage_ssim(
            pred,
            target,
            channel_axis=-1,
            data_range=data_range,
            win_size=win_size,
        )
    )


def get_lpips_model(device=None):
    import lpips

    if device is None:
        device = get_device("auto")
    elif isinstance(device, str):
        device = get_device(device)
    key = ("vgg", str(device))
    if key not in _LPIPS_CACHE:
        model = lpips.LPIPS(net="vgg", verbose=False)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.to(device)
        _LPIPS_CACHE[key] = model
    return _LPIPS_CACHE[key], device


def _to_lpips_tensor(image: np.ndarray, device):
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(_as_rgb_float(image))).permute(2, 0, 1)
    tensor = tensor * 2.0 - 1.0
    return tensor.unsqueeze(0).to(device=device, dtype=torch.float32)


def lpips_distance(pred: np.ndarray, target: np.ndarray, device=None) -> float:
    import torch

    pred = _as_rgb_float(pred)
    target = _as_rgb_float(target)
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")
    model, device = get_lpips_model(device)
    with torch.inference_mode():
        value = model(_to_lpips_tensor(pred, device), _to_lpips_tensor(target, device))
    return float(max(0.0, value.detach().cpu().item()))


def lpips_distance_batch(
    preds: Iterable[np.ndarray],
    targets: Iterable[np.ndarray],
    device=None,
    batch_size: int = 4,
) -> np.ndarray:
    import torch

    preds = list(preds)
    targets = list(targets)
    if len(preds) != len(targets):
        raise ValueError("preds and targets must have the same length")
    if not preds:
        return np.asarray([], dtype=np.float64)
    model, device = get_lpips_model(device)
    prepared_preds = [_as_rgb_float(p) for p in preds]
    prepared_targets = [_as_rgb_float(t) for t in targets]
    for pred, target in zip(prepared_preds, prepared_targets):
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")
    values = np.zeros(len(prepared_preds), dtype=np.float64)
    groups: dict[tuple[int, int, int], list[int]] = {}
    for index, array in enumerate(prepared_preds):
        groups.setdefault(tuple(array.shape), []).append(index)
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            batch_pred = np.stack([prepared_preds[i] for i in batch_indices])
            batch_target = np.stack([prepared_targets[i] for i in batch_indices])
            pred_tensor = torch.from_numpy(batch_pred).permute(0, 3, 1, 2) * 2.0 - 1.0
            target_tensor = torch.from_numpy(batch_target).permute(0, 3, 1, 2) * 2.0 - 1.0
            pred_tensor = pred_tensor.to(device=device, dtype=torch.float32)
            target_tensor = target_tensor.to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                batch_values = model(pred_tensor, target_tensor)
            for position, value in zip(
                batch_indices, batch_values.detach().cpu().view(-1).tolist()
            ):
                values[position] = max(0.0, float(value))
    return values


def compute_quality_metrics(pred: np.ndarray, target: np.ndarray, device=None) -> dict:
    return {
        "psnr": psnr(pred, target),
        "ssim": ssim(pred, target),
        "lpips": lpips_distance(pred, target, device=device),
    }


def compute_quality_metrics_batch(
    preds: list[np.ndarray], targets: list[np.ndarray], device=None, lpips_batch_size: int = 4
) -> dict:
    psnrs = [psnr(pred, target) for pred, target in zip(preds, targets)]
    ssims = [ssim(pred, target) for pred, target in zip(preds, targets)]
    lpipss = lpips_distance_batch(preds, targets, device=device, batch_size=lpips_batch_size)
    return {
        "psnr": np.asarray(psnrs, dtype=np.float64),
        "ssim": np.asarray(ssims, dtype=np.float64),
        "lpips": lpipss,
    }


def _synchronize_if_needed(device) -> None:
    if isinstance(device, str):
        device = get_device(device)
    try:
        import torch

        if isinstance(device, torch.device) and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def time_inference(
    function: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    device=None,
    warmup: int = 1,
    repeats: int = 5,
) -> dict:
    """Time a batch-size-1 inference call, excluding file IO; return median/mean/std in ms."""
    if device is None:
        device = "cpu"
    for _ in range(max(0, warmup)):
        _synchronize_if_needed(device)
        function(image)
        _synchronize_if_needed(device)
    timings = []
    output = None
    for _ in range(max(1, repeats)):
        _synchronize_if_needed(device)
        start = time.perf_counter()
        output = function(image)
        _synchronize_if_needed(device)
        timings.append((time.perf_counter() - start) * 1000.0)
    return {
        "time_ms": float(np.median(timings)),
        "time_mean_ms": float(np.mean(timings)),
        "time_std_ms": float(np.std(timings)),
        "output": output,
    }


def load_pair(input_path: Path, target_path: Path) -> tuple[np.ndarray, np.ndarray]:
    return load_image_rgb(input_path), load_image_rgb(target_path)


def aggregate_results(
    rows: pd.DataFrame,
    group_cols: tuple[str, ...] = ("scenario", "method"),
    include_dataset_source: bool = True,
) -> pd.DataFrame:
    """Aggregate per-image metric rows into mean and std tables."""
    if rows.empty:
        raise ValueError("Cannot aggregate empty results frame")
    metric_cols = [col for col in ("psnr", "ssim", "lpips", "time_ms") if col in rows.columns]
    frames = []
    groups = list(group_cols)
    if include_dataset_source and "dataset_source" in rows.columns:
        base = rows.copy()
        agg = (
            base.groupby(list(group_cols) + ["dataset_source"], dropna=False)[metric_cols]
            .agg(["mean", "std"])
            .reset_index()
        )
        agg.columns = [
            "_".join(col).strip("_") if isinstance(col, tuple) else col for col in agg.columns
        ]
        agg["count"] = base.groupby(list(group_cols) + ["dataset_source"], dropna=False).size().values
        frames.append(agg)
        overall = base.copy()
        overall["dataset_source"] = "overall"
        agg_overall = (
            overall.groupby(list(group_cols) + ["dataset_source"], dropna=False)[metric_cols]
            .agg(["mean", "std"])
            .reset_index()
        )
        agg_overall.columns = [
            "_".join(col).strip("_") if isinstance(col, tuple) else col for col in agg_overall.columns
        ]
        agg_overall["count"] = (
            overall.groupby(list(group_cols) + ["dataset_source"], dropna=False).size().values
        )
        frames.append(agg_overall)
        return pd.concat(frames, ignore_index=True)
    agg = rows.groupby(list(group_cols), dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(col).strip("_") if isinstance(col, tuple) else col for col in agg.columns]
    agg["count"] = rows.groupby(list(group_cols), dropna=False).size().values
    return agg


def save_results(rows: pd.DataFrame, csv_path: Path, json_path: Path | None = None) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(csv_path, index=False)
    if json_path is not None:
        summary = {
            "per_image": rows.replace({"inf": None}).to_dict(orient="records"),
            "aggregate": aggregate_results(rows).to_dict(orient="records")
            if {"scenario", "method"}.issubset(rows.columns)
            else [],
        }
        from src.utils import save_json

        save_json(summary, json_path)
