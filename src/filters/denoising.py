"""Five classical denoising filters operating on sRGB float [0, 1]."""

from __future__ import annotations

import math

import cv2
import numpy as np


def _clip_rgb(image: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)


def _to_u8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)


def gaussian_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    sigma = float(params.get("sigma", 1.0))
    image = _clip_rgb(image)
    kernel = int(params.get("kernel_size", 0) or 0)
    if kernel and kernel % 2 == 0:
        kernel += 1
    out = cv2.GaussianBlur(image, (kernel, kernel), sigmaX=sigma, sigmaY=sigma)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def median_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    kernel = int(params.get("kernel_size", 3))
    if kernel % 2 == 0:
        kernel += 1
    kernel = max(1, kernel)
    image_u8 = _to_u8(_clip_rgb(image))
    if kernel == 1:
        out = image_u8
    else:
        out = cv2.medianBlur(image_u8, kernel)
    return np.clip(out.astype(np.float32) / 255.0, 0.0, 1.0).astype(np.float32)


def bilateral_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    diameter = int(params.get("d", 7))
    sigma_color = float(params.get("sigma_color", 0.08))
    sigma_space = float(params.get("sigma_space", 5.0))
    image = _clip_rgb(image)
    out = cv2.bilateralFilter(
        image,
        d=diameter,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space,
        borderType=cv2.BORDER_REFLECT,
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def nlm_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    params = params or {}
    h = float(params.get("h", 5.0))
    h_color = float(params.get("h_color", h))
    template_window = int(params.get("template_window_size", 7))
    search_window = int(params.get("search_window_size", 21))
    image_u8 = _to_u8(_clip_rgb(image))
    out = cv2.fastNlMeansDenoisingColored(
        image_u8,
        None,
        h=h,
        hColor=h_color,
        templateWindowSize=template_window,
        searchWindowSize=search_window,
    )
    return np.clip(out.astype(np.float32) / 255.0, 0.0, 1.0).astype(np.float32)


def bm3d_filter(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    import bm3d

    params = params or {}
    sigma = float(params.get("sigma", 0.1))
    image = _clip_rgb(image)
    profile = params.get("profile", "np")
    if params.get("num_threads") is not None:
        profile = bm3d._select_profile(profile)
        profile.num_threads = int(params["num_threads"])
    out = bm3d.bm3d_rgb(image, sigma, profile=profile)
    return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0).astype(np.float32)


DENOISING_FUNCTIONS = {
    "gaussian": gaussian_filter,
    "median": median_filter,
    "bilateral": bilateral_filter,
    "nlm": nlm_filter,
    "bm3d": bm3d_filter,
}


def apply_denoising(name: str, image: np.ndarray, params: dict | None = None) -> np.ndarray:
    if name not in DENOISING_FUNCTIONS:
        raise ValueError(f"Unknown denoising filter: {name}")
    return DENOISING_FUNCTIONS[name](image, params or {})
