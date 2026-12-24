"""Stage IV: compact U-Net training, hyperparameter search, and 5-fold CV."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import (
    CHECKPOINTS,
    MIXED_CHECKPOINTS,
    MIXED_NOISE_PROTOCOL,
    MIXED_STAGE_IV_RESULTS,
    NETWORK_FIXED,
    NETWORK_INPUT_CONDITION,
    NETWORK_SEARCH_CANDIDATES,
    NETWORK_TYPES,
    NUM_FOLDS,
    PRIMARY_STRENGTH,
    RESULTS,
    SEED,
    STRENGTHS,
    TRAINING_BUDGET_HOURS,
)
from src.data.prepare_dataset import (
    get_input_column,
    get_input_columns,
    load_prepared_manifest,
    resolve_dataset_path,
)
from src.filters.tuning import _rank_candidates, select_tuning_rows
from src.metrics.metrics import lpips_distance, psnr, ssim
from src.models.losses import CombinedLoss
from src.models.unet import CompactUNet, build_compact_unet
from src.utils import (
    config_hash,
    ensure_dir,
    environment_metadata,
    get_device,
    load_json,
    save_json,
    seed_everything,
    stable_seed,
)

logger = logging.getLogger(__name__)

STAGE_DIR = RESULTS / "stage_IV"
TIME_STATE_PATH = STAGE_DIR / "training_time.json"
EXTENSION_DIR = STAGE_DIR / "extension"
EXTENSION_TRAINING_DIR = EXTENSION_DIR / "training"
EXTENSION_CHECKPOINTS = CHECKPOINTS / "stage_IV_extension"


def _is_mixed_protocol(noise_protocol: str) -> bool:
    return noise_protocol == MIXED_NOISE_PROTOCOL


def _stage_dir(noise_protocol: str) -> Path:
    return MIXED_STAGE_IV_RESULTS if _is_mixed_protocol(noise_protocol) else STAGE_DIR


def _checkpoint_root(noise_protocol: str, network: str) -> Path:
    root = MIXED_CHECKPOINTS if _is_mixed_protocol(noise_protocol) else CHECKPOINTS
    return root / network


def _extension_training_dir(noise_protocol: str) -> Path:
    return (
        MIXED_STAGE_IV_RESULTS / "extension" / "training"
        if _is_mixed_protocol(noise_protocol)
        else EXTENSION_TRAINING_DIR
    )


def _extension_checkpoints(noise_protocol: str) -> Path:
    return (
        MIXED_CHECKPOINTS / "stage_IV_extension"
        if _is_mixed_protocol(noise_protocol)
        else EXTENSION_CHECKPOINTS
    )


def _time_state_path(noise_protocol: str = "medium") -> Path:
    if _is_mixed_protocol(noise_protocol):
        return MIXED_STAGE_IV_RESULTS / "training_time.json"
    return TIME_STATE_PATH


def _read_training_time(noise_protocol: str = "medium") -> dict:
    path = _time_state_path(noise_protocol)
    if path.exists():
        try:
            return load_json(path)
        except Exception:
            pass
    return {"total_seconds": 0.0, "runs": {}}


def get_training_seconds(noise_protocol: str = "medium") -> float:
    return float(_read_training_time(noise_protocol).get("total_seconds", 0.0))


def _record_training_time(
    seconds: float, label: str, noise_protocol: str = "medium"
) -> None:
    state = _read_training_time(noise_protocol)
    state["total_seconds"] = float(state.get("total_seconds", 0.0)) + float(seconds)
    runs = state.setdefault("runs", {})
    runs[label] = float(runs.get(label, 0.0)) + float(seconds)
    save_json(state, _time_state_path(noise_protocol))


def _load_rgb_fast(path: str | Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image.astype(np.float32) / 255.0


def _pad_patch(image: np.ndarray, patch_size: int) -> np.ndarray:
    height, width = image.shape[:2]
    if height >= patch_size and width >= patch_size:
        return image
    pad_h = max(0, patch_size - height)
    pad_w = max(0, patch_size - width)
    mode = "reflect" if pad_h < height and pad_w < width else "edge"
    return np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)


class PairedPatchDataset(Dataset):
    def __init__(
        self,
        rows: pd.DataFrame,
        input_column: str | list[str] | tuple[str, ...],
        patch_size: int,
        num_patches: int,
        augment: bool,
        seed_key: str,
        base_seed: int = SEED,
    ):
        self.rows = rows.reset_index(drop=True)
        if isinstance(input_column, (list, tuple)):
            self.input_columns = list(input_column)
        else:
            self.input_columns = [input_column]
        if not self.input_columns:
            raise ValueError("PairedPatchDataset requires at least one input column")
        self.input_paths_by_column = [
            [
                str(resolve_dataset_path(path))
                for path in self.rows[column].tolist()
            ]
            for column in self.input_columns
        ]
        self.input_paths = self.input_paths_by_column[0]
        self.target_paths = [
            str(resolve_dataset_path(path)) for path in self.rows["clean_path"].tolist()
        ]
        if not self.input_paths:
            raise ValueError("PairedPatchDataset requires at least one row")
        self.patch_size = int(patch_size)
        self.num_patches = int(num_patches)
        self.augment = bool(augment)
        self.seed_key = seed_key
        self.base_seed = int(base_seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_patches

    def __getitem__(self, index: int):
        rng = np.random.default_rng(
            stable_seed(self.base_seed, f"{self.seed_key}:{self.epoch}:{index}")
        )
        row_index = int(rng.integers(0, len(self.rows)))
        if len(self.input_columns) > 1:
            column_index = (int(index) + int(self.epoch)) % len(self.input_columns)
        else:
            column_index = 0
        input_paths = self.input_paths_by_column[column_index]
        input_image = _pad_patch(_load_rgb_fast(input_paths[row_index]), self.patch_size)
        target_image = _pad_patch(_load_rgb_fast(self.target_paths[row_index]), self.patch_size)
        max_y = input_image.shape[0] - self.patch_size
        max_x = input_image.shape[1] - self.patch_size
        top = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        left = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        input_patch = input_image[top : top + self.patch_size, left : left + self.patch_size]
        target_patch = target_image[top : top + self.patch_size, left : left + self.patch_size]
        if self.augment:
            if rng.random() < 0.5:
                input_patch = input_patch[:, ::-1]
                target_patch = target_patch[:, ::-1]
            if rng.random() < 0.5:
                input_patch = input_patch[::-1, :]
                target_patch = target_patch[::-1, :]
            rotations = int(rng.integers(0, 4))
            if rotations:
                input_patch = np.rot90(input_patch, rotations)
                target_patch = np.rot90(target_patch, rotations)
        input_patch = np.ascontiguousarray(input_patch.transpose(2, 0, 1), dtype=np.float32)
        target_patch = np.ascontiguousarray(target_patch.transpose(2, 0, 1), dtype=np.float32)
        return torch.from_numpy(input_patch), torch.from_numpy(target_patch)


def resolve_network_input_column(network: str) -> str:
    if network not in NETWORK_INPUT_CONDITION:
        raise ValueError(f"Unknown network type: {network}")
    return get_input_column(NETWORK_INPUT_CONDITION[network], PRIMARY_STRENGTH)


def resolve_network_input_columns(
    network: str, noise_protocol: str = "medium"
) -> list[str]:
    if network not in NETWORK_INPUT_CONDITION:
        raise ValueError(f"Unknown network type: {network}")
    if _is_mixed_protocol(noise_protocol):
        return get_input_columns(NETWORK_INPUT_CONDITION[network], STRENGTHS)
    return [resolve_network_input_column(network)]


def resolve_search_candidates(profile: dict) -> list[dict]:
    budget = int(profile.get("search_budget", len(NETWORK_SEARCH_CANDIDATES)))
    candidates = []
    for raw in NETWORK_SEARCH_CANDIDATES[:budget]:
        candidate = dict(raw)
        if profile.get("name") == "cpu_debug":
            candidate["base_channels"] = int(profile["base_channels"])
            candidate["depth"] = int(profile["depth"])
            candidate["patch_size"] = int(profile["patch_size"])
            candidate["batch_size"] = int(profile["batch_size"])
        candidates.append(candidate)
    return candidates


def _architecture_config(candidate: dict) -> dict:
    return {
        "in_channels": 3,
        "out_channels": 3,
        "base_channels": int(candidate["base_channels"]),
        "depth": int(candidate["depth"]),
        "dropout": float(candidate.get("dropout", 0.0)),
        "residual": bool(NETWORK_FIXED.get("residual", True)),
    }


def _run_core_config(
    network: str,
    candidate: dict,
    profile: dict,
    fold: int,
    stage_label: str,
    epochs: int,
    early_stopping_patience: int,
    noise_protocol: str = "medium",
) -> dict:
    config = {
        "network": network,
        "fold": int(fold),
        "stage": stage_label,
        "seed": SEED,
        "profile": profile["name"],
        "candidate_name": candidate.get("name", "custom"),
        "arch": _architecture_config(candidate),
        "optimizer": {
            "name": "adam",
            "lr": float(candidate["lr"]),
            "weight_decay": float(candidate["weight_decay"]),
        },
        "scheduler": candidate.get("scheduler", "cosine"),
        "loss": {
            "l1_weight": 1.0,
            "lambda_perceptual": float(candidate["lambda_perceptual"]),
        },
        "patch_size": int(candidate["patch_size"]),
        "batch_size": int(candidate["batch_size"]),
        "patches_per_epoch": int(profile["patches_per_epoch"]),
        "val_patches": int(profile["val_patches"]),
        "epochs": int(epochs),
        "early_stopping_patience": int(early_stopping_patience),
        "mixed_precision": bool(profile.get("mixed_precision", False)),
        "num_workers": int(profile.get("num_workers", 0)),
        "residual": bool(NETWORK_FIXED.get("residual", True)),
    }
    if _is_mixed_protocol(noise_protocol):
        input_columns = resolve_network_input_columns(network, noise_protocol)
        config["noise_protocol"] = noise_protocol
        config["noise_strengths"] = (
            [] if len(input_columns) == 1 else list(STRENGTHS)
        )
        config["input_columns"] = input_columns
        config["sampling"] = "balanced_deterministic_cycle_per_image_epoch"
    return config


def _make_loader(dataset: Dataset, batch_size: int, device, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=False,
    )


def _validation_loss(model, loader, criterion, device, use_amp: bool) -> tuple[float, float, float]:
    loaders = loader if isinstance(loader, (list, tuple)) else [loader]
    model.eval()
    loss_sum = 0.0
    l1_sum = 0.0
    perceptual_sum = 0.0
    total = 0
    with torch.inference_mode():
        for current_loader in loaders:
            for inputs, targets in current_loader:
                inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
                targets = targets.to(device=device, dtype=torch.float32, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    predictions = model(inputs)
                    loss, parts = criterion(predictions, targets)
                batch_size = inputs.shape[0]
                loss_sum += float(loss.item()) * batch_size
                l1_sum += float(parts["l1"].item()) * batch_size
                perceptual_sum += float(parts["perceptual"].item()) * batch_size
                total += batch_size
    if total == 0:
        return 0.0, 0.0, 0.0
    return loss_sum / total, l1_sum / total, perceptual_sum / total


def _make_scheduler(name: str, optimizer, epochs: int, lr: float):
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.05
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, min_lr=float(lr) * 0.01
        )
    return None


def fit_model(
    network: str,
    candidate: dict,
    profile: dict,
    train_rows: pd.DataFrame,
    val_rows: pd.DataFrame,
    fold: int,
    stage_label: str,
    checkpoint_dir: Path | None = None,
    epochs: int | None = None,
    early_stopping_patience: int | None = None,
    resume: bool = True,
    record_training_time: bool = True,
    noise_protocol: str = "medium",
) -> dict:
    device = get_device(profile.get("device", "auto"))
    epochs = int(epochs if epochs is not None else profile["epochs"])
    patience = int(
        early_stopping_patience
        if early_stopping_patience is not None
        else profile["early_stopping_patience"]
    )
    seed_label = (
        f"{network}:{noise_protocol}:{stage_label}:fold_{fold}"
        if _is_mixed_protocol(noise_protocol)
        else f"{network}:{stage_label}:fold_{fold}"
    )
    run_seed = stable_seed(SEED, seed_label)
    architecture = _architecture_config(candidate)
    core = _run_core_config(
        network,
        candidate,
        profile,
        fold,
        stage_label,
        epochs,
        patience,
        noise_protocol=noise_protocol,
    )
    core_hash = config_hash(core)
    input_columns = resolve_network_input_columns(network, noise_protocol)

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        ensure_dir(checkpoint_dir)
        complete_path = checkpoint_dir / "complete.json"
        config_path = checkpoint_dir / "config.json"
        if resume and complete_path.exists():
            try:
                complete = load_json(complete_path)
                if complete.get("config_hash") == core_hash:
                    return {
                        "skipped": True,
                        "config_hash": core_hash,
                        "config": complete.get("config", core),
                        "history_path": checkpoint_dir / "history.csv",
                        "best_path": checkpoint_dir / "best.pt",
                        "complete": complete,
                    }
            except Exception:
                pass

    seed_everything(run_seed)
    use_amp = bool(profile.get("mixed_precision", False)) and device.type == "cuda"
    model = build_compact_unet(architecture).to(device)
    criterion = CombinedLoss(float(candidate["lambda_perceptual"])).to(device)
    criterion.train(False)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(candidate["lr"]),
        weight_decay=float(candidate["weight_decay"]),
    )
    scheduler = _make_scheduler(
        candidate.get("scheduler", "cosine"), optimizer, epochs, float(candidate["lr"])
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    dataset_prefix = (
        f"{noise_protocol}:{network}:{stage_label}:fold_{fold}"
        if _is_mixed_protocol(noise_protocol)
        else f"{network}:{stage_label}:fold_{fold}"
    )
    train_input = input_columns if len(input_columns) > 1 else input_columns[0]
    train_dataset = PairedPatchDataset(
        train_rows,
        train_input,
        patch_size=int(candidate["patch_size"]),
        num_patches=int(profile["patches_per_epoch"]),
        augment=True,
        seed_key=f"{dataset_prefix}:train",
    )
    val_datasets = [
        PairedPatchDataset(
            val_rows,
            column,
            patch_size=int(candidate["patch_size"]),
            num_patches=int(profile["val_patches"]),
            augment=False,
            seed_key=f"{dataset_prefix}:val",
        )
        for column in input_columns
    ]
    train_loader = _make_loader(
        train_dataset,
        int(candidate["batch_size"]),
        device,
        int(profile.get("num_workers", 0)),
    )
    val_loaders = [
        _make_loader(
            val_dataset,
            int(candidate["batch_size"]),
            device,
            int(profile.get("num_workers", 0)),
        )
        for val_dataset in val_datasets
    ]
    val_loader = val_loaders[0] if len(val_loaders) == 1 else val_loaders

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_state = None
    history: list[dict] = []
    elapsed_train_s = 0.0
    done = False
    last_path = checkpoint_dir / "last.pt" if checkpoint_dir is not None else None
    best_path = checkpoint_dir / "best.pt" if checkpoint_dir is not None else None
    config_path = checkpoint_dir / "config.json" if checkpoint_dir is not None else None

    if checkpoint_dir is not None and resume and last_path.exists():
        try:
            last = torch.load(last_path, map_location=device, weights_only=False)
            if last.get("config_hash") == core_hash:
                model.load_state_dict(last["model_state"])
                optimizer.load_state_dict(last["optimizer_state"])
                if last.get("scaler_state") is not None:
                    scaler.load_state_dict(last["scaler_state"])
                if scheduler is not None and last.get("scheduler_state") is not None:
                    scheduler.load_state_dict(last["scheduler_state"])
                start_epoch = int(last.get("epoch", -1)) + 1
                best_val_loss = float(last.get("best_val_loss", float("inf")))
                epochs_without_improvement = int(last.get("epochs_without_improvement", 0))
                history = list(last.get("history", []))
                elapsed_train_s = float(last.get("elapsed_train_s", 0.0))
                if last.get("best_state") is not None:
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in last["best_state"].items()
                    }
                if last.get("done", False):
                    done = True
        except Exception:
            start_epoch = 0
            best_val_loss = float("inf")
            epochs_without_improvement = 0
            history = []
            elapsed_train_s = 0.0
            best_state = None
            done = False

    if checkpoint_dir is not None:
        full_config = {
            **core,
            "config_hash": core_hash,
            "run_seed": run_seed,
            "device": str(device),
            "environment": environment_metadata(),
        }
        save_json(full_config, config_path)
        if best_state is not None and best_path is not None:
            torch.save(
                {
                    "model_state": best_state,
                    "architecture": architecture,
                    "epoch": None,
                    "config_hash": core_hash,
                },
                best_path,
            )

    if not done:
        for epoch in range(start_epoch, epochs):
            if record_training_time and get_training_seconds(noise_protocol) >= float(TRAINING_BUDGET_HOURS) * 3600.0:
                logger.warning(
                    "Global training budget reached before %s/%s epoch %d",
                    network,
                    stage_label,
                    epoch,
                )
                break
            epoch_start = time.perf_counter()
            train_dataset.set_epoch(epoch)
            model.train()
            criterion.train(False)
            train_loss_sum = 0.0
            train_l1_sum = 0.0
            train_perceptual_sum = 0.0
            train_count = 0
            for inputs, targets in train_loader:
                inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
                targets = targets.to(device=device, dtype=torch.float32, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    predictions = model(inputs)
                    loss, parts = criterion(predictions, targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                batch_size = inputs.shape[0]
                train_loss_sum += float(loss.item()) * batch_size
                train_l1_sum += float(parts["l1"].item()) * batch_size
                train_perceptual_sum += float(parts["perceptual"].item()) * batch_size
                train_count += batch_size
            train_loss = train_loss_sum / max(1, train_count)
            train_l1 = train_l1_sum / max(1, train_count)
            train_perceptual = train_perceptual_sum / max(1, train_count)
            val_loss, val_l1, val_perceptual = _validation_loss(
                model, val_loader, criterion, device, use_amp
            )
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()
            lr_now = float(optimizer.param_groups[0]["lr"])
            epoch_seconds = time.perf_counter() - epoch_start
            elapsed_train_s += epoch_seconds
            if record_training_time:
                _record_training_time(
                    epoch_seconds,
                    f"{network}/{stage_label}/fold_{fold}",
                    noise_protocol=noise_protocol,
                )
            if val_loss < best_val_loss - 1e-8:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                if best_path is not None:
                    torch.save(
                        {
                            "model_state": best_state,
                            "architecture": architecture,
                            "epoch": epoch,
                            "config_hash": core_hash,
                        },
                        best_path,
                    )
            else:
                epochs_without_improvement += 1
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_l1": train_l1,
                "val_l1": val_l1,
                "train_perceptual": train_perceptual,
                "val_perceptual": val_perceptual,
                "lr": lr_now,
                "epoch_time_s": epoch_seconds,
                "elapsed_train_s": elapsed_train_s,
            }
            history.append(row)
            done = (epoch + 1 >= epochs) or (epochs_without_improvement >= patience)
            if checkpoint_dir is not None:
                pd.DataFrame(history).to_csv(checkpoint_dir / "history.csv", index=False)
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                        "scaler_state": scaler.state_dict(),
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                        "epochs_without_improvement": epochs_without_improvement,
                        "best_state": best_state,
                        "history": history,
                        "elapsed_train_s": elapsed_train_s,
                        "config_hash": core_hash,
                        "done": done,
                    },
                    last_path,
                )
            if done:
                break

    if best_state is None:
        best_state = {
            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
        }
    model.load_state_dict(best_state)
    if checkpoint_dir is not None:
        pd.DataFrame(history).to_csv(checkpoint_dir / "history.csv", index=False)
        if best_path is not None and not best_path.exists():
            torch.save(
                {
                    "model_state": best_state,
                    "architecture": architecture,
                    "epoch": history[-1]["epoch"] if history else None,
                    "config_hash": core_hash,
                },
                best_path,
            )
        if last_path is not None and history:
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state": scaler.state_dict(),
                    "epoch": history[-1]["epoch"],
                    "best_val_loss": best_val_loss,
                    "epochs_without_improvement": epochs_without_improvement,
                    "best_state": best_state,
                    "history": history,
                    "elapsed_train_s": elapsed_train_s,
                    "config_hash": core_hash,
                    "done": True,
                },
                last_path,
            )
    return {
        "skipped": False,
        "config_hash": core_hash,
        "config": core,
        "model": model,
        "device": device,
        "history": history,
        "best_val_loss": float(best_val_loss),
        "elapsed_train_s": float(elapsed_train_s),
        "best_state": best_state,
    }


def _predict_image(model, image: np.ndarray, device, use_amp: bool) -> np.ndarray:
    tensor = (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )
    with torch.inference_mode():
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            prediction = model(tensor)
    prediction = prediction.clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return np.clip(prediction.astype(np.float32), 0.0, 1.0)


METRIC_COLS = ["psnr", "ssim", "lpips"]


def _metric_summary(group: pd.DataFrame) -> dict:
    summary = {
        f"{metric}_mean": float(group[metric].mean()) for metric in METRIC_COLS
    }
    summary.update(
        {f"{metric}_std": float(group[metric].std(ddof=0)) for metric in METRIC_COLS}
    )
    summary["n_images"] = int(len(group))
    return summary


def _worst_strength_summary(by_strength: dict[str, dict]) -> dict:
    strengths = list(by_strength)
    psnr_strength = min(
        strengths, key=lambda s: float(by_strength[s]["psnr_mean"])
    )
    ssim_strength = min(
        strengths, key=lambda s: float(by_strength[s]["ssim_mean"])
    )
    lpips_strength = max(
        strengths, key=lambda s: float(by_strength[s]["lpips_mean"])
    )
    return {
        "psnr_strength": psnr_strength,
        "psnr_mean": float(by_strength[psnr_strength]["psnr_mean"]),
        "ssim_strength": ssim_strength,
        "ssim_mean": float(by_strength[ssim_strength]["ssim_mean"]),
        "lpips_strength": lpips_strength,
        "lpips_mean": float(by_strength[lpips_strength]["lpips_mean"]),
    }


def _summarize_metric_frame(frame: pd.DataFrame) -> dict:
    if "noise_strength" in frame.columns:
        per_image = frame.groupby(
            ["image_id", "dataset_source"], as_index=False
        )[METRIC_COLS].mean()
        overall = _metric_summary(per_image)
        by_source = {
            str(source): _metric_summary(group)
            for source, group in per_image.groupby("dataset_source")
        }
        by_strength = {
            str(strength): _metric_summary(group)
            for strength, group in frame.groupby("noise_strength")
        }
        return {
            "overall": overall,
            "by_dataset_source": by_source,
            "by_noise_strength": by_strength,
            "worst_strength": _worst_strength_summary(by_strength),
        }
    overall = _metric_summary(frame)
    by_source = {
        str(source): _metric_summary(group)
        for source, group in frame.groupby("dataset_source")
    }
    return {"overall": overall, "by_dataset_source": by_source}


def evaluate_rows(
    model,
    network: str,
    rows: pd.DataFrame,
    device,
    profile: dict,
    method: str,
    noise_protocol: str = "medium",
) -> tuple[pd.DataFrame, dict]:
    input_columns = resolve_network_input_columns(network, noise_protocol)
    use_amp = bool(profile.get("mixed_precision", False)) and device.type == "cuda"
    model.eval()
    records = []
    for _, row in rows.iterrows():
        target_image = _load_rgb_fast(resolve_dataset_path(row["clean_path"]))
        for column_index, input_column in enumerate(input_columns):
            input_image = _load_rgb_fast(resolve_dataset_path(row[input_column]))
            prediction = _predict_image(model, input_image, device, use_amp)
            record = {
                "scenario": f"stage_IV_{network}",
                "method": method,
                "image_id": row["image_id"],
                "dataset_source": row["dataset_source"],
                "fold": int(row["fold"]) if pd.notna(row.get("fold", np.nan)) else -1,
                "psnr": psnr(prediction, target_image),
                "ssim": ssim(prediction, target_image),
                "lpips": lpips_distance(prediction, target_image, device=device),
            }
            if _is_mixed_protocol(noise_protocol):
                condition = NETWORK_INPUT_CONDITION[network]
                record["noise_strength"] = (
                    "dark" if condition == "dark" else STRENGTHS[column_index]
                )
            records.append(record)
    frame = pd.DataFrame(records)
    return frame, _summarize_metric_frame(frame)


def _cap_rows(rows: pd.DataFrame, max_images) -> pd.DataFrame:
    if max_images is None:
        return rows.reset_index(drop=True)
    return rows.sort_values("image_id").head(int(max_images)).reset_index(drop=True)


def _search_train_rows(manifest: pd.DataFrame, profile: dict) -> pd.DataFrame:
    rows = manifest.loc[(manifest["split"] == "train") & (manifest["fold"] != 0)].copy()
    return _cap_rows(rows, profile.get("max_train_images"))


def run_search(
    network: str,
    profile: dict,
    manifest: pd.DataFrame | None = None,
    force: bool = False,
    candidates: list[dict] | None = None,
    tag: str | None = None,
    noise_protocol: str = "medium",
) -> dict:
    if manifest is None:
        manifest = load_prepared_manifest()
    stage_dir = _stage_dir(noise_protocol)
    output_dir = ensure_dir(stage_dir / tag if tag else stage_dir)
    if candidates is None:
        candidates = resolve_search_candidates(profile)
    else:
        candidates = [dict(candidate) for candidate in candidates]
        if profile.get("name") == "cpu_debug":
            for candidate in candidates:
                candidate["base_channels"] = int(profile["base_channels"])
                candidate["depth"] = int(profile["depth"])
                candidate["patch_size"] = int(profile["patch_size"])
                candidate["batch_size"] = int(profile["batch_size"])
    search_rows = select_tuning_rows(manifest, profile)
    search_rows = _cap_rows(search_rows, profile.get("max_val_images"))
    train_rows = _search_train_rows(manifest, profile)
    search_config = {
        "network": network,
        "profile": profile["name"],
        "seed": SEED,
        "fold": 0,
        "search_epochs": int(profile["search_epochs"]),
        "patches_per_epoch": int(profile["patches_per_epoch"]),
        "val_patches": int(profile["val_patches"]),
        "sample_image_ids": search_rows["image_id"].tolist(),
        "candidates": candidates,
        "selection_rule": "mean rank across PSNR, SSIM, LPIPS on validation; PSNR tie-break",
    }
    if _is_mixed_protocol(noise_protocol):
        search_config.update(
            {
                "noise_protocol": noise_protocol,
                "noise_strengths": (
                    []
                    if network == "enhancer"
                    else list(STRENGTHS)
                ),
                "input_columns": resolve_network_input_columns(
                    network, noise_protocol
                ),
                "selection_rule": (
                    "mean rank across equal-weight mixed PSNR, SSIM, LPIPS on validation; "
                    "PSNR tie-break"
                ),
            }
        )
    search_hash = config_hash(search_config)
    csv_path = output_dir / f"search_{network}.csv"
    json_path = output_dir / f"search_{network}.json"
    if force:
        for path in (csv_path, json_path):
            if path.exists():
                path.unlink()
    existing_rows: list[dict] = []
    if csv_path.exists():
        try:
            cached = pd.read_csv(csv_path)
            if "search_hash" in cached.columns:
                existing_rows = cached.loc[cached["search_hash"] == search_hash].to_dict(
                    orient="records"
                )
        except Exception:
            existing_rows = []
    known_names = {str(row.get("candidate_name")) for row in existing_rows}
    logger.info(
        "Search %s: %d candidates on %d validation images (%d cached)",
        network,
        len(candidates),
        len(search_rows),
        len(known_names),
    )
    all_rows = list(existing_rows)
    for candidate_index, candidate in enumerate(candidates):
        name = str(candidate["name"])
        if name in known_names:
            logger.info("Search %s candidate %s cached", network, name)
            continue
        logger.info(
            "Search %s candidate %d/%d %s", network, candidate_index + 1, len(candidates), name
        )
        start = time.perf_counter()
        fit_result = fit_model(
            network=network,
            candidate=candidate,
            profile=profile,
            train_rows=train_rows,
            val_rows=search_rows,
            fold=0,
            stage_label="search",
            checkpoint_dir=None,
            epochs=int(profile["search_epochs"]),
            early_stopping_patience=int(profile["search_epochs"]) + 1,
            resume=False,
            noise_protocol=noise_protocol,
        )
        model = fit_result["model"]
        frame, evaluation_summary = evaluate_rows(
            model,
            network,
            search_rows,
            fit_result["device"],
            profile,
            method=f"search_{name}",
            noise_protocol=noise_protocol,
        )
        del frame
        overall = evaluation_summary["overall"]
        row = {
            "network": network,
            "candidate_index": int(candidate_index),
            "candidate_name": name,
            "candidate_json": json.dumps(candidate, sort_keys=True),
            "search_hash": search_hash,
            "profile": profile["name"],
            "mean_psnr": overall["psnr_mean"],
            "std_psnr": overall["psnr_std"],
            "mean_ssim": overall["ssim_mean"],
            "std_ssim": overall["ssim_std"],
            "mean_lpips": overall["lpips_mean"],
            "std_lpips": overall["lpips_std"],
            "n_images": overall["n_images"],
            "elapsed_s": time.perf_counter() - start,
            "train_elapsed_s": fit_result["elapsed_train_s"],
        }
        if _is_mixed_protocol(noise_protocol):
            worst = evaluation_summary.get("worst_strength", {})
            row.update(
                {
                    "worst_psnr": worst.get("psnr_mean"),
                    "worst_psnr_strength": worst.get("psnr_strength"),
                    "worst_ssim": worst.get("ssim_mean"),
                    "worst_ssim_strength": worst.get("ssim_strength"),
                    "worst_lpips": worst.get("lpips_mean"),
                    "worst_lpips_strength": worst.get("lpips_strength"),
                    "by_noise_strength_json": json.dumps(
                        evaluation_summary.get("by_noise_strength", {}),
                        sort_keys=True,
                    ),
                }
            )
        all_rows.append(row)
        pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    results = pd.DataFrame(all_rows)
    results["params_json"] = results["candidate_json"]
    ranked = _rank_candidates(results)
    ranked.to_csv(csv_path, index=False)
    best_row = ranked.iloc[0]
    best_candidate = json.loads(best_row["candidate_json"])
    summary = {
        "status": "complete",
        "search_hash": search_hash,
        "search_config": search_config,
        "network": network,
        "profile": profile["name"],
        "n_candidates": int(len(ranked)),
        "best_candidate_name": str(best_row["candidate_name"]),
        "best_candidate": best_candidate,
        "best_metrics": {
            "mean_psnr": float(best_row["mean_psnr"]),
            "std_psnr": float(best_row["std_psnr"]),
            "mean_ssim": float(best_row["mean_ssim"]),
            "std_ssim": float(best_row["std_ssim"]),
            "mean_lpips": float(best_row["mean_lpips"]),
            "std_lpips": float(best_row["std_lpips"]),
            "mean_rank": float(best_row["mean_rank"]),
            "n_images": int(best_row["n_images"]),
        },
        "results_csv": csv_path.relative_to(RESULTS.parent).as_posix(),
        "search_tag": tag,
        "selection_rule": search_config["selection_rule"],
        "total_train_elapsed_s": float(ranked["train_elapsed_s"].sum()),
    }
    if _is_mixed_protocol(noise_protocol):
        summary["noise_protocol"] = noise_protocol
        summary["noise_strengths"] = search_config["noise_strengths"]
        summary["best_metrics_by_noise_strength"] = json.loads(
            str(best_row.get("by_noise_strength_json", "{}"))
        )
        summary["best_worst_strength"] = {
            "worst_psnr": best_row.get("worst_psnr"),
            "worst_psnr_strength": best_row.get("worst_psnr_strength"),
            "worst_ssim": best_row.get("worst_ssim"),
            "worst_ssim_strength": best_row.get("worst_ssim_strength"),
            "worst_lpips": best_row.get("worst_lpips"),
            "worst_lpips_strength": best_row.get("worst_lpips_strength"),
        }
    save_json(summary, json_path)
    logger.info(
        "Search %s complete: best=%s PSNR=%.3f SSIM=%.4f LPIPS=%.4f",
        network,
        summary["best_candidate_name"],
        summary["best_metrics"]["mean_psnr"],
        summary["best_metrics"]["mean_ssim"],
        summary["best_metrics"]["mean_lpips"],
    )
    return summary


def run_complex_search(
    profile: dict | str | None = None,
    networks: tuple[str, ...] | None = None,
    candidates: list[dict] | None = None,
    force: bool = False,
    tag: str = "extension",
    noise_protocol: str = "medium",
) -> dict:
    from src.config import NETWORK_COMPLEX_CANDIDATES, get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    if networks is None:
        networks = NETWORK_TYPES
    if candidates is None:
        candidates = [dict(candidate) for candidate in NETWORK_COMPLEX_CANDIDATES]
    manifest = load_prepared_manifest()
    stage_dir = _stage_dir(noise_protocol)
    output_dir = ensure_dir(stage_dir / tag)
    result_networks = {}
    for network in networks:
        search_summary = run_search(
            network,
            profile,
            manifest=manifest,
            force=force,
            candidates=candidates,
            tag=tag,
            noise_protocol=noise_protocol,
        )
        baseline_path = stage_dir / f"search_{network}.json"
        result_networks[network] = {
            "search": search_summary,
            "baseline": load_json(baseline_path) if baseline_path.exists() else None,
        }
        payload = {
            "status": "running",
            "tag": tag,
            "profile": profile["name"],
            "seed": SEED,
            "candidates": candidates,
            "networks": result_networks,
            "training_time": _read_training_time(noise_protocol),
        }
        if _is_mixed_protocol(noise_protocol):
            payload["noise_protocol"] = noise_protocol
            payload["noise_strengths"] = list(STRENGTHS)
        save_json(payload, output_dir / "summary.json")
    summary = {
        "status": "complete",
        "tag": tag,
        "profile": profile["name"],
        "seed": SEED,
        "candidates": candidates,
        "networks": result_networks,
        "training_time": _read_training_time(noise_protocol),
    }
    if _is_mixed_protocol(noise_protocol):
        summary["noise_protocol"] = noise_protocol
        summary["noise_strengths"] = list(STRENGTHS)
    save_json(summary, output_dir / "summary.json")
    return summary


def train_one_fold(
    network: str,
    fold: int,
    selected_candidate: dict,
    profile: dict,
    manifest: pd.DataFrame,
    force: bool = False,
    checkpoint_dir: Path | None = None,
    stage_label: str = "final",
    noise_protocol: str = "medium",
) -> dict:
    checkpoint_dir = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else _checkpoint_root(noise_protocol, network) / f"fold_{fold}"
    )
    if force and checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)
    ensure_dir(checkpoint_dir)
    train_rows = manifest.loc[
        (manifest["split"] == "train") & (manifest["fold"] != fold)
    ].copy()
    train_rows = _cap_rows(train_rows, profile.get("max_train_images"))
    val_rows = manifest.loc[
        (manifest["split"] == "train") & (manifest["fold"] == fold)
    ].copy()
    val_rows = _cap_rows(val_rows, profile.get("max_val_images"))
    core = _run_core_config(
        network,
        selected_candidate,
        profile,
        fold,
        stage_label,
        int(profile["epochs"]),
        int(profile["early_stopping_patience"]),
        noise_protocol=noise_protocol,
    )
    core_hash = config_hash(core)
    complete_path = checkpoint_dir / "complete.json"
    metrics_csv = checkpoint_dir / "metrics.csv"
    metrics_json = checkpoint_dir / "metrics.json"
    if not force and complete_path.exists() and metrics_csv.exists() and metrics_json.exists():
        try:
            complete = load_json(complete_path)
            if complete.get("config_hash") == core_hash:
                logger.info("Fold %s/%d already complete; reusing", network, fold)
                return {
                    "skipped": True,
                    "config_hash": core_hash,
                    "metrics": load_json(metrics_json),
                    "metrics_csv": metrics_csv,
                    "metrics_json": metrics_json,
                    "history_path": checkpoint_dir / "history.csv",
                    "best_path": checkpoint_dir / "best.pt",
                    "epochs_run": int(complete.get("epochs_run", 0)),
                    "elapsed_train_s": float(complete.get("elapsed_train_s", 0.0)),
                }
        except Exception:
            pass
    fit_result = fit_model(
        network=network,
        candidate=selected_candidate,
        profile=profile,
        train_rows=train_rows,
        val_rows=val_rows,
        fold=fold,
        stage_label=stage_label,
        checkpoint_dir=checkpoint_dir,
        epochs=int(profile["epochs"]),
        early_stopping_patience=int(profile["early_stopping_patience"]),
        resume=not force,
        noise_protocol=noise_protocol,
    )
    if fit_result.get("skipped"):
        if metrics_json.exists() and metrics_csv.exists():
            return {
                "skipped": True,
                "config_hash": core_hash,
                "metrics": load_json(metrics_json),
                "metrics_csv": metrics_csv,
                "metrics_json": metrics_json,
                "history_path": checkpoint_dir / "history.csv",
                "best_path": checkpoint_dir / "best.pt",
                "epochs_run": 0,
                "elapsed_train_s": 0.0,
            }
        best_path = checkpoint_dir / "best.pt"
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        model = build_compact_unet(checkpoint["architecture"])
        model.load_state_dict(checkpoint["model_state"])
        device = get_device(profile.get("device", "auto"))
        model.to(device)
        history = []
        history_path = checkpoint_dir / "history.csv"
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict(orient="records")
        elapsed_train_s = float(history[-1]["elapsed_train_s"]) if history else 0.0
        epochs_run = len(history)
    else:
        model = fit_result["model"]
        device = fit_result["device"]
        history = fit_result["history"]
        elapsed_train_s = float(fit_result["elapsed_train_s"])
        epochs_run = len(history)
    frame, summary = evaluate_rows(
        model,
        network,
        val_rows,
        device,
        profile,
        method=f"fold_{fold}",
        noise_protocol=noise_protocol,
    )
    frame.to_csv(metrics_csv, index=False)
    save_json(summary, metrics_json)
    save_json(
        {
            "status": "complete",
            "config_hash": core_hash,
            "config": core,
            "epochs_run": int(epochs_run),
            "elapsed_train_s": float(elapsed_train_s),
            "metrics": summary,
        },
        complete_path,
    )
    return {
        "skipped": False,
        "config_hash": core_hash,
        "metrics": summary,
        "metrics_csv": metrics_csv,
        "metrics_json": metrics_json,
        "history_path": checkpoint_dir / "history.csv",
        "best_path": checkpoint_dir / "best.pt",
        "epochs_run": int(epochs_run),
        "elapsed_train_s": float(elapsed_train_s),
    }


def summarize_metric_frame(frame: pd.DataFrame) -> dict:
    return _summarize_metric_frame(frame)


def write_ensemble_config(
    network: str,
    selected_candidate: dict,
    profile: dict,
    checkpoint_root: Path | None = None,
    noise_protocol: str = "medium",
) -> Path:
    checkpoint_root = (
        Path(checkpoint_root)
        if checkpoint_root is not None
        else _checkpoint_root(noise_protocol, network)
    )
    ensemble_path = checkpoint_root / "ensemble.json"
    payload = {
        "network": network,
        "ensemble_type": "mean_fold_models",
        "folds": list(range(NUM_FOLDS)),
        "fold_checkpoints": [
            (checkpoint_root / f"fold_{fold}" / "best.pt")
            .relative_to(CHECKPOINTS.parent)
            .as_posix()
            for fold in range(NUM_FOLDS)
        ],
        "architecture": _architecture_config(selected_candidate),
        "candidate_name": selected_candidate.get("name", "custom"),
        "candidate": selected_candidate,
        "profile": profile["name"],
        "seed": SEED,
    }
    if _is_mixed_protocol(noise_protocol):
        payload.update(
            {
                "noise_protocol": noise_protocol,
                "noise_strengths": (
                    [] if network == "enhancer" else list(STRENGTHS)
                ),
                "input_columns": resolve_network_input_columns(
                    network, noise_protocol
                ),
            }
        )
    save_json(payload, ensemble_path)
    return ensemble_path


def train_all_folds(
    network: str,
    selected_candidate: dict,
    profile: dict,
    manifest: pd.DataFrame | None = None,
    force: bool = False,
    checkpoint_root: Path | None = None,
    results_dir: Path | None = None,
    stage_label: str = "final",
    artifact_suffix: str = "",
    noise_protocol: str = "medium",
) -> dict:
    if manifest is None:
        manifest = load_prepared_manifest()
    checkpoint_root = (
        Path(checkpoint_root)
        if checkpoint_root is not None
        else _checkpoint_root(noise_protocol, network)
    )
    results_dir = (
        ensure_dir(Path(results_dir))
        if results_dir is not None
        else ensure_dir(_stage_dir(noise_protocol))
    )
    ensure_dir(checkpoint_root)
    folds = {}
    for fold in range(NUM_FOLDS):
        logger.info("Training %s fold %d", network, fold)
        fold_result = train_one_fold(
            network,
            fold,
            selected_candidate,
            profile,
            manifest,
            force=force,
            checkpoint_dir=checkpoint_root / f"fold_{fold}",
            stage_label=stage_label,
            noise_protocol=noise_protocol,
        )
        folds[int(fold)] = {
            "metrics": fold_result["metrics"],
            "metrics_csv": str(fold_result["metrics_csv"].relative_to(RESULTS.parent)),
            "metrics_json": str(fold_result["metrics_json"].relative_to(RESULTS.parent)),
            "epochs_run": int(fold_result.get("epochs_run", 0)),
            "elapsed_train_s": float(fold_result.get("elapsed_train_s", 0.0)),
            "skipped": bool(fold_result.get("skipped", False)),
        }
    ensemble_path = write_ensemble_config(
        network,
        selected_candidate,
        profile,
        checkpoint_root=checkpoint_root,
        noise_protocol=noise_protocol,
    )
    fold_frames = []
    for fold in range(NUM_FOLDS):
        metrics_csv = checkpoint_root / f"fold_{fold}" / "metrics.csv"
        if metrics_csv.exists():
            fold_frames.append(pd.read_csv(metrics_csv))
    oof_csv = results_dir / f"{network}{artifact_suffix}_validation_oof.csv"
    oof_json = results_dir / f"{network}{artifact_suffix}_validation_oof.json"
    fold0_csv = checkpoint_root / "fold_0" / "metrics.csv"
    fold0_json = checkpoint_root / "fold_0" / "metrics.json"
    fold0_csv_out = results_dir / f"{network}{artifact_suffix}_validation_fold0.csv"
    fold0_json_out = results_dir / f"{network}{artifact_suffix}_validation_fold0.json"
    validation_oof = None
    validation_fold0 = None
    if fold_frames:
        oof_frame = pd.concat(fold_frames, ignore_index=True)
        oof_frame.to_csv(oof_csv, index=False)
        validation_oof = summarize_metric_frame(oof_frame)
        save_json(
            {
                "network": network,
                "scope": "out_of_fold_validation",
                "n_folds": NUM_FOLDS,
                "metrics": validation_oof,
                "per_fold": {
                    str(fold): folds[int(fold)]["metrics"] for fold in folds
                },
            },
            oof_json,
        )
    if fold0_csv.exists() and fold0_json.exists():
        fold0_frame = pd.read_csv(fold0_csv)
        fold0_frame.to_csv(fold0_csv_out, index=False)
        validation_fold0 = load_json(fold0_json)
        save_json(
            {
                "network": network,
                "scope": "fold_0_out_of_fold_validation",
                "metrics": validation_fold0,
                "selected_candidate": selected_candidate,
            },
            fold0_json_out,
        )
    return {
        "network": network,
        "candidate_name": selected_candidate.get("name", "custom"),
        "checkpoint_root": str(checkpoint_root.relative_to(CHECKPOINTS.parent)),
        "folds": folds,
        "ensemble_config": str(ensemble_path.relative_to(CHECKPOINTS.parent)),
        "validation_oof": validation_oof,
        "validation_fold0": validation_fold0,
        "validation_oof_csv": (
            str(oof_csv.relative_to(RESULTS.parent)) if oof_csv.exists() else None
        ),
        "validation_fold0_csv": (
            str(fold0_csv_out.relative_to(RESULTS.parent))
            if fold0_csv_out.exists()
            else None
        ),
        "total_fold_elapsed_s": float(
            sum(value["elapsed_train_s"] for value in folds.values())
        ),
    }


def run_extension_training(
    profile: dict | str | None = None,
    selection: dict[str, list[str]] | None = None,
    force: bool = False,
    noise_protocol: str = "medium",
) -> dict:
    from src.config import NETWORK_COMPLEX_CANDIDATES, get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    if selection is None:
        selection = {
            "denoiser": ["n02_w48_d3"],
            "enhancer": ["n02_w48_d3"],
            "joint": ["n03_w64_d3", "n07_w64_d4"],
        }
    candidate_map = {
        candidate["name"]: dict(candidate) for candidate in NETWORK_COMPLEX_CANDIDATES
    }
    manifest = load_prepared_manifest()
    extension_training_dir = _extension_training_dir(noise_protocol)
    extension_checkpoints = _extension_checkpoints(noise_protocol)
    ensure_dir(extension_training_dir)
    summary_path = extension_training_dir / "summary.json"
    extension_config = {
        "profile": profile["name"],
        "seed": SEED,
        "selection": selection,
        "epochs": int(profile["epochs"]),
        "early_stopping_patience": int(profile["early_stopping_patience"]),
        "patches_per_epoch": int(profile["patches_per_epoch"]),
        "num_folds": NUM_FOLDS,
    }
    if _is_mixed_protocol(noise_protocol):
        extension_config["noise_protocol"] = noise_protocol
        extension_config["noise_strengths"] = list(STRENGTHS)
    extension_hash = config_hash(extension_config)
    if not force and summary_path.exists():
        try:
            existing = load_json(summary_path)
            if (
                existing.get("extension_hash") == extension_hash
                and existing.get("status") == "complete"
            ):
                logger.info("Extension training already complete; reusing %s", summary_path)
                return existing
        except Exception:
            pass
    results = {}
    for network, names in selection.items():
        results[network] = {}
        for name in names:
            if name not in candidate_map:
                raise KeyError(f"Unknown complex candidate: {name}")
            candidate = dict(candidate_map[name])
            checkpoint_root = extension_checkpoints / network / name
            logger.info("Extension training %s %s", network, name)
            training_summary = train_all_folds(
                network,
                candidate,
                profile,
                manifest=manifest,
                force=force,
                checkpoint_root=checkpoint_root,
                results_dir=extension_training_dir,
                stage_label="extension",
                artifact_suffix=f"_{name}",
                noise_protocol=noise_protocol,
            )
            results[network][name] = training_summary
            save_json(
                {
                    "status": "running",
                    "extension_hash": extension_hash,
                    "extension_config": extension_config,
                    "networks": results,
                    "training_time": _read_training_time(noise_protocol),
                },
                summary_path,
            )
    summary = {
        "status": "complete",
        "extension_hash": extension_hash,
        "extension_config": extension_config,
        "networks": results,
        "training_time": _read_training_time(noise_protocol),
    }
    save_json(summary, summary_path)
    return summary


def run_stage_iv(
    profile: dict | str | None = None,
    force: bool = False,
    networks: tuple[str, ...] = NETWORK_TYPES,
    noise_protocol: str = "medium",
) -> dict:
    from src.config import get_profile

    if profile is None:
        profile = get_profile()
    elif isinstance(profile, str):
        profile = get_profile(profile)
    stage_dir = _stage_dir(noise_protocol)
    ensure_dir(stage_dir)
    manifest = load_prepared_manifest()
    summary_path = stage_dir / "summary.json"
    stage_config = {
        "profile": profile["name"],
        "seed": SEED,
        "networks": list(networks),
        "search_candidates": resolve_search_candidates(profile),
        "epochs": int(profile["epochs"]),
        "search_epochs": int(profile["search_epochs"]),
        "patches_per_epoch": int(profile["patches_per_epoch"]),
        "patch_size_profile": int(profile["patch_size"]),
        "batch_size_profile": int(profile["batch_size"]),
        "base_channels_profile": int(profile["base_channels"]),
        "depth_profile": int(profile["depth"]),
        "early_stopping_patience": int(profile["early_stopping_patience"]),
        "num_folds": NUM_FOLDS,
    }
    if _is_mixed_protocol(noise_protocol):
        stage_config.update(
            {
                "noise_protocol": noise_protocol,
                "noise_strengths": list(STRENGTHS),
                "sampling": "balanced_deterministic_cycle_per_image_epoch",
            }
        )
    stage_hash = config_hash(stage_config)
    if not force and summary_path.exists():
        try:
            existing = load_json(summary_path)
            if existing.get("stage_hash") == stage_hash and existing.get("status") == "complete":
                networks_complete = all(
                    network in existing.get("networks", {}) for network in networks
                )
                if networks_complete:
                    logger.info("Stage IV artifacts already up to date; reusing %s", summary_path)
                    return existing
        except Exception:
            pass
    result_networks = {}
    for network in networks:
        search_summary = run_search(
            network,
            profile,
            manifest=manifest,
            force=force,
            noise_protocol=noise_protocol,
        )
        selected = search_summary["best_candidate"]
        training_summary = train_all_folds(
            network,
            selected,
            profile,
            manifest=manifest,
            force=force,
            noise_protocol=noise_protocol,
        )
        result_networks[network] = {
            "search": search_summary,
            "training": training_summary,
        }
    summary = {
        "status": "complete",
        "stage_hash": stage_hash,
        "stage_config": stage_config,
        "networks": result_networks,
        "training_time": _read_training_time(noise_protocol),
    }
    if _is_mixed_protocol(noise_protocol):
        summary["noise_protocol"] = noise_protocol
    save_json(summary, summary_path)
    return summary
