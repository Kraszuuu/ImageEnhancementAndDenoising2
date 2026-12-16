"""Six classical enhancement filters operating on sRGB float [0, 1]."""

from __future__ import annotations

import numpy as np
import cv2


def _clip_rgb(image: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)


def _ycbcr_channels(image: np.ndarray):
    rgb_u8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb)
    return ycrcb


def _ycrcb_to_rgb(ycrcb: np.ndarray) -> np.ndarray:
    rgb_u8 = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    return rgb_u8.astype(np.float32) / 255.0


def gamma_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    gamma = float(params.get("gamma", 0.5))
    image = _clip_rgb(image)
    return np.clip(np.power(image, gamma, dtype=np.float32), 0.0, 1.0).astype(np.float32)


def histeq_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    del params
    image = _clip_rgb(image)
    ycrcb = _ycbcr_channels(image)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return np.clip(_ycrcb_to_rgb(ycrcb), 0.0, 1.0).astype(np.float32)


def clahe_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    clip_limit = float(params.get("clip_limit", 2.0))
    tile = params.get("tile_grid_size", 8)
    if isinstance(tile, (list, tuple)):
        tile_size = (int(tile[0]), int(tile[1]))
    else:
        tile_size = (int(tile), int(tile))
    image = _clip_rgb(image)
    ycrcb = _ycbcr_channels(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    ycrcb[..., 0] = clahe.apply(ycrcb[..., 0])
    return np.clip(_ycrcb_to_rgb(ycrcb), 0.0, 1.0).astype(np.float32)


def _log_domain_retinex(image: np.ndarray, sigmas: list[float], eps: float = 1e-6) -> np.ndarray:
    image = _clip_rgb(image)
    log_image = np.log(image + eps)
    retinex = np.zeros_like(image, dtype=np.float32)
    for sigma in sigmas:
        sigma = float(max(sigma, 1e-3))
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
        retinex += log_image - np.log(np.maximum(blurred, 0.0) + eps)
    retinex /= float(max(1, len(sigmas)))
    return retinex.astype(np.float32)


def _normalize_channelwise(values: np.ndarray, lower: float = 0.0, upper: float = 100.0) -> np.ndarray:
    low = np.percentile(values, lower, axis=(0, 1), keepdims=True)
    high = np.percentile(values, upper, axis=(0, 1), keepdims=True)
    return np.clip((values - low) / np.maximum(high - low, 1e-6), 0.0, 1.0).astype(np.float32)


def _normalize_global(values: np.ndarray, lower: float = 0.0, upper: float = 100.0) -> np.ndarray:
    low = float(np.percentile(values, lower))
    high = float(np.percentile(values, upper))
    return np.clip((values - low) / max(high - low, 1e-6), 0.0, 1.0).astype(np.float32)


def retinex_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    sigmas = params.get("sigmas", [15.0, 80.0, 250.0])
    gain = float(params.get("gain", 1.0))
    offset = float(params.get("offset", 0.0))
    ret = _log_domain_retinex(image, list(sigmas))
    normalized = _normalize_channelwise(ret)
    out = np.clip(gain * normalized + offset, 0.0, 1.0)
    return out.astype(np.float32)


def _box_filter(x: np.ndarray, radius: int) -> np.ndarray:
    return cv2.boxFilter(
        x.astype(np.float32),
        ddepth=-1,
        ksize=(2 * radius + 1, 2 * radius + 1),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def guided_filter(guide: np.ndarray, source: np.ndarray, radius: int, eps: float) -> np.ndarray:
    guide = guide.astype(np.float32)
    source = source.astype(np.float32)
    mean_guide = _box_filter(guide, radius)
    mean_source = _box_filter(source, radius)
    corr_guide = _box_filter(guide * guide, radius)
    corr_guide_source = _box_filter(guide * source, radius)
    var_guide = corr_guide - mean_guide * mean_guide
    cov_guide_source = corr_guide_source - mean_guide * mean_source
    a = cov_guide_source / (var_guide + float(eps))
    b = mean_source - a * mean_guide
    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    return (mean_a * guide + mean_b).astype(np.float32)


def lime_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    gamma = float(params.get("gamma", 0.6))
    radius = int(params.get("radius", 15))
    eps = float(params.get("eps", 1e-3))
    image = _clip_rgb(image)
    illumination = np.max(image, axis=2).astype(np.float32)
    refined = guided_filter(illumination, illumination, radius=radius, eps=eps)
    refined = np.maximum(refined, 1e-4)
    illumination_gamma = np.power(refined, gamma).astype(np.float32)
    out = image / illumination_gamma[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def msrcr_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    sigmas = params.get("sigmas", [15.0, 80.0, 250.0])
    alpha = float(params.get("alpha", 125.0))
    beta = float(params.get("beta", 46.0))
    gain = float(params.get("gain", 1.0))
    offset = float(params.get("offset", 0.0))
    image = _clip_rgb(image)
    eps = 1e-6
    msr = _log_domain_retinex(image, list(sigmas), eps=eps)
    channel_sum = np.sum(image, axis=2, keepdims=True) + eps
    restoration = beta * (np.log(np.maximum(alpha * image, 0.0) + eps) - np.log(channel_sum))
    raw = restoration * msr
    normalized = _normalize_global(raw)
    out = np.clip(gain * normalized + offset, 0.0, 1.0)
    return out.astype(np.float32)


ENHANCEMENT_FUNCTIONS = {
    "gamma": gamma_filter,
    "histeq": histeq_filter,
    "clahe": clahe_filter,
    "retinex": retinex_filter,
    "lime": lime_filter,
    "msrcr": msrcr_filter,
}


def apply_enhancement(name: str, image: np.ndarray, params: dict | None = None) -> np.ndarray:
    if name not in ENHANCEMENT_FUNCTIONS:
        raise ValueError(f"Unknown enhancement filter: {name}")
    return ENHANCEMENT_FUNCTIONS[name](image, params or {})
