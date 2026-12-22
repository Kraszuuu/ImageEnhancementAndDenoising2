"""Stage IV fold-model ensemble loading, prediction, and validation evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import CHECKPOINTS, NETWORK_INPUT_CONDITION, PRIMARY_STRENGTH
from src.data.prepare_dataset import get_input_column, resolve_dataset_path
from src.metrics.metrics import lpips_distance, psnr, ssim
from src.models.train import _load_rgb_fast, _predict_image, resolve_network_input_column
from src.models.unet import build_compact_unet
from src.utils import get_device, load_json

logger = logging.getLogger(__name__)


class FoldEnsemble:
    """Mean ensemble of fold U-Net checkpoints for one network type."""

    def __init__(self, network: str, models: list, device, metadata: dict):
        if not models:
            raise ValueError(f"Ensemble for {network} has no models")
        self.network = network
        self.models = models
        self.device = device
        self.metadata = metadata
        for model in self.models:
            model.eval()

    def predict(self, image: np.ndarray, use_amp: bool = False) -> np.ndarray:
        predictions = [
            _predict_image(model, image, self.device, use_amp) for model in self.models
        ]
        return np.clip(np.mean(predictions, axis=0).astype(np.float32), 0.0, 1.0)

    def predict_many(
        self,
        images: list[np.ndarray],
        use_amp: bool = False,
        batch_size: int = 4,
    ) -> list[np.ndarray]:
        if not images:
            return []
        results: list[np.ndarray | None] = [None] * len(images)
        groups: dict[tuple[int, ...], list[int]] = {}
        for index, image in enumerate(images):
            groups.setdefault(tuple(image.shape), []).append(index)
        for indices in groups.values():
            for start in range(0, len(indices), max(1, int(batch_size))):
                batch_indices = indices[start : start + max(1, int(batch_size))]
                batch = np.stack([images[index] for index in batch_indices], axis=0)
                tensor = (
                    torch.from_numpy(np.ascontiguousarray(batch))
                    .permute(0, 3, 1, 2)
                    .to(device=self.device, dtype=torch.float32)
                )
                total = None
                with torch.inference_mode():
                    with torch.amp.autocast(
                        device_type=self.device.type, enabled=use_amp
                    ):
                        for model in self.models:
                            prediction = model(tensor).clamp(0.0, 1.0)
                            total = (
                                prediction.float()
                                if total is None
                                else total + prediction.float()
                            )
                mean = (total / len(self.models)).clamp(0.0, 1.0)
                mean_np = mean.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
                for batch_index, image_index in enumerate(batch_indices):
                    results[image_index] = np.clip(
                        np.ascontiguousarray(mean_np[batch_index]), 0.0, 1.0
                    )
        return [result for result in results if result is not None]


def load_fold_model(checkpoint_path: str | Path, device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    architecture = checkpoint.get("architecture")
    if architecture is None:
        raise ValueError(f"Checkpoint missing architecture metadata: {checkpoint_path}")
    model = build_compact_unet(architecture)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def _resolve_fold_checkpoint(ensemble_path: Path, relative: str | Path) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute():
        return relative_path
    for base in (ensemble_path.parent, *ensemble_path.parent.parents):
        candidate = base / relative_path
        if candidate.exists():
            return candidate
    return CHECKPOINTS.parent / relative_path


def load_ensemble(
    network: str,
    device=None,
    ensemble_path: str | Path | None = None,
    profile: dict | None = None,
) -> FoldEnsemble:
    if profile is not None:
        device = get_device(profile.get("device", "auto"))
    elif device is None:
        device = get_device("auto")
    path = Path(ensemble_path) if ensemble_path is not None else CHECKPOINTS / network / "ensemble.json"
    if not path.exists():
        raise FileNotFoundError(f"Ensemble config not found: {path}")
    metadata = load_json(path)
    if metadata.get("network") != network:
        raise ValueError(
            f"Ensemble config network mismatch: expected {network}, got {metadata.get('network')}"
        )
    models = []
    for relative in metadata["fold_checkpoints"]:
        checkpoint_path = _resolve_fold_checkpoint(path, relative)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing fold checkpoint: {checkpoint_path}")
        models.append(load_fold_model(checkpoint_path, device))
    logger.info("Loaded %s-fold ensemble for %s on %s", len(models), network, device)
    return FoldEnsemble(network, models, device, metadata)


def evaluate_ensemble_rows(
    ensemble: FoldEnsemble,
    rows: pd.DataFrame,
    profile: dict,
    method: str = "ensemble",
    use_amp: bool | None = None,
) -> tuple[pd.DataFrame, dict]:
    input_column = resolve_network_input_column(ensemble.network)
    if use_amp is None:
        use_amp = bool(profile.get("mixed_precision", False)) and ensemble.device.type == "cuda"
    records = []
    for _, row in rows.iterrows():
        input_image = _load_rgb_fast(resolve_dataset_path(row[input_column]))
        target_image = _load_rgb_fast(resolve_dataset_path(row["clean_path"]))
        prediction = ensemble.predict(input_image, use_amp=use_amp)
        records.append(
            {
                "scenario": f"stage_IV_{ensemble.network}",
                "method": method,
                "image_id": row["image_id"],
                "dataset_source": row["dataset_source"],
                "fold": int(row["fold"]) if pd.notna(row.get("fold", np.nan)) else -1,
                "psnr": psnr(prediction, target_image),
                "ssim": ssim(prediction, target_image),
                "lpips": lpips_distance(prediction, target_image, device=ensemble.device),
            }
        )
    frame = pd.DataFrame(records)
    metric_cols = ["psnr", "ssim", "lpips"]
    overall = {
        f"{metric}_mean": float(frame[metric].mean()) for metric in metric_cols
    }
    overall.update(
        {f"{metric}_std": float(frame[metric].std(ddof=0)) for metric in metric_cols}
    )
    overall["n_images"] = int(len(frame))
    by_source = {}
    for source, group in frame.groupby("dataset_source"):
        by_source[str(source)] = {
            **{f"{metric}_mean": float(group[metric].mean()) for metric in metric_cols},
            **{f"{metric}_std": float(group[metric].std(ddof=0)) for metric in metric_cols},
            "n_images": int(len(group)),
        }
    return frame, {"overall": overall, "by_dataset_source": by_source}
