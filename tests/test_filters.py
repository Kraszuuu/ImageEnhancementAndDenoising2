"""Stage III filter tests: shape, range, determinism, and selection ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.filters.denoising import DENOISING_FUNCTIONS, apply_denoising
from src.filters.enhancement import ENHANCEMENT_FUNCTIONS, apply_enhancement
from src.filters.tuning import ENHANCEMENT_GRIDS, DENOISING_GRIDS, _rank_candidates


@pytest.fixture()
def sample_image():
    rng = np.random.default_rng(123)
    return rng.random((64, 64, 3), dtype=np.float32)


@pytest.mark.parametrize("family", sorted(ENHANCEMENT_FUNCTIONS))
def test_enhancement_shape_range_determinism(sample_image, family):
    params = ENHANCEMENT_GRIDS[family][0]
    first = apply_enhancement(family, sample_image, params)
    second = apply_enhancement(family, sample_image, params)
    assert first.shape == sample_image.shape
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    assert first.min() >= 0.0 and first.max() <= 1.0
    assert np.array_equal(first, second)


@pytest.mark.parametrize("family", sorted(DENOISING_FUNCTIONS))
def test_denoising_shape_range_determinism(sample_image, family):
    params = DENOISING_GRIDS[family][0]
    first = apply_denoising(family, sample_image, params)
    second = apply_denoising(family, sample_image, params)
    assert first.shape == sample_image.shape
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    assert first.min() >= 0.0 and first.max() <= 1.0
    if family == "bm3d":
        assert np.allclose(first, second, atol=1e-6, rtol=1e-5)
    else:
        assert np.array_equal(first, second)


def test_ranker_prefers_better_lpips_and_psnr_tie_break():
    frame = pd.DataFrame(
        {
            "mean_psnr": [25.0, 26.0, 26.0],
            "mean_ssim": [0.8, 0.85, 0.85],
            "mean_lpips": [0.2, 0.1, 0.1],
            "params_json": ["a", "b", "c"],
        }
    )
    ranked = _rank_candidates(frame)
    assert ranked.iloc[0]["is_selected"]
    assert ranked.iloc[0]["params_json"] in ("b", "c")
    assert ranked.iloc[0]["mean_rank"] <= ranked.iloc[1]["mean_rank"]
