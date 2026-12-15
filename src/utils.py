"""Shared utilities: seeding, IO, color conversion, metadata."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config import PROJECT_NAME, ROOT, SEED

logger = logging.getLogger(PROJECT_NAME)


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root.setLevel(level)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)

    def default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, default=default)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def stable_seed(base_seed: int, key: str) -> int:
    """Derive a deterministic 32-bit seed from a base seed and string key."""
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def seed_everything(seed: int = SEED, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except ImportError:
        pass


def get_device(preference: str = "auto"):
    import torch

    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda" or (preference == "auto" and torch.cuda.is_available()):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Exact piecewise sRGB inverse EOTF, preserving float32."""
    c = np.asarray(c, dtype=np.float32)
    c = np.clip(c, 0.0, 1.0)
    low = c <= 0.04045
    out = np.where(low, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return out.astype(np.float32)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    """Exact piecewise linear RGB to sRGB EOTF inverse, preserving float32."""
    c = np.asarray(c, dtype=np.float32)
    c = np.clip(c, 0.0, 1.0)
    low = c <= 0.0031308
    out = np.where(low, 12.92 * c, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load an image as RGB float32 in [0, 1]."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr)


def load_image_uint8(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    return np.ascontiguousarray(arr)


def float_to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.clip(image, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def save_image_rgb(path: str | Path, image: np.ndarray) -> None:
    """Save RGB float [0, 1] or uint8 image as PNG."""
    path = Path(path)
    ensure_dir(path.parent)
    if image.dtype != np.uint8:
        image = float_to_uint8(image)
    Image.fromarray(image, mode="RGB").save(path, format="PNG", compress_level=1, optimize=False)


def load_manifest(path: str | Path):
    import pandas as pd

    return pd.read_csv(path)


def resolve_from_outputs(relative_path: str) -> Path:
    return ROOT / "outputs" / relative_path


def config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def environment_metadata() -> dict:
    import platform
    import sys

    meta: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": SEED,
    }
    for package in ("numpy", "torch", "torchvision", "cv2", "skimage", "lpips", "bm3d", "pandas", "streamlit"):
        try:
            module = __import__(package)
            version = getattr(module, "__version__", "unknown")
            if package == "skimage":
                import skimage

                version = skimage.__version__
            if package == "bm3d":
                version = getattr(__import__("bm3d"), "__version__", "installed")
            meta[package] = str(version)
        except Exception:
            meta[package] = "unavailable"
    try:
        import torch

        meta["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            meta["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return meta


def load_checkpoint_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
