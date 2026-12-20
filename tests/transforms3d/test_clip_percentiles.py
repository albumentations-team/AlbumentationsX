import json

import numpy as np
import pytest
import torch

import albumentations as A


@pytest.mark.parametrize("shape", [(1, 2, 5), (2, 3, 5, 2)])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_clip_percentiles_changes_only_the_tails(shape, as_tensor):
    volume = np.linspace(0, 1, np.prod(shape), dtype=np.float32).reshape(shape)
    original = volume.copy()
    source = torch.from_numpy(volume.reshape(*shape[:3], -1)).movedim(-1, 0) if as_tensor else volume
    pipeline = A.Compose([A.ClipPercentiles(percentiles=(20, 80), p=1)], save_applied_params=True)
    result = pipeline(volume=source)
    actual = result["volume"].movedim(0, -1).numpy().reshape(shape) if as_tensor else result["volume"]
    lower, upper = np.percentile(original, (20, 80))
    interior = (volume >= lower) & (volume <= upper)
    np.testing.assert_array_equal(actual[interior], original[interior])
    np.testing.assert_array_equal(actual, np.clip(original, np.float32(lower), np.float32(upper)))
    np.testing.assert_array_equal(volume, original)
    replay = A.Compose.from_applied_transforms(json.loads(json.dumps(result["applied_transforms"])))
    np.testing.assert_array_equal(replay(volume=source)["volume"], result["volume"])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.uint8])
def test_clip_percentiles_preserves_constants_and_ties(dtype):
    constant = 137 if dtype == np.uint8 else 0.5
    high = 255 if dtype == np.uint8 else 1.0
    volume = np.full((1, 2, 5, 2), constant, dtype=dtype)
    volume[0, 0, 0, 1] = 0
    volume[0, 1, 4, 1] = high
    pipeline = A.Compose([A.ClipPercentiles(percentiles=(25, 75), scope="channel", p=1)])
    actual = pipeline(volume=volume)["volume"]
    np.testing.assert_array_equal(actual, np.full_like(volume, constant))


def test_clip_percentiles_uses_linear_interpolation_and_rounds_uint8():
    volume = np.array([[[0, 3, 6, 9]]], dtype=np.uint8)
    result = A.Compose([A.ClipPercentiles(percentiles=(25, 75), p=1)])(volume=volume)
    np.testing.assert_array_equal(result["volume"], [[[2, 3, 6, 7]]])


@pytest.mark.parametrize("percentiles", [(-1, 90), (25, 101), (75, 25), (0, float("nan"))])
def test_clip_percentiles_rejects_invalid_bounds(percentiles):
    with pytest.raises(ValueError, match="percentiles"):
        A.ClipPercentiles(percentiles=percentiles)


@pytest.mark.parametrize("scope", ["volume", "channel"])
def test_clip_percentiles_large_half_histogram_matches_linear_quantiles(scope):
    rng = np.random.default_rng(137)
    volume = rng.integers(0, 256, (16, 128, 128, 2)).astype(np.float16) / np.float16(255)
    percentiles = (3.125, 97.625)
    lower, upper = np.percentile(
        volume.astype(np.float32), percentiles, axis=(0, 1, 2) if scope == "channel" else None
    ).astype(np.float16)
    result = A.Compose([A.ClipPercentiles(percentiles=percentiles, scope=scope, p=1)])(volume=volume)
    np.testing.assert_array_equal(result["volume"], volume.clip(lower, upper))


def test_clip_percentiles_interpolates_half_cutoffs_before_rounding():
    volume = np.array([[[0.1429443359375, 0.488037109375]]], dtype=np.float16)
    pipeline = A.Compose([A.ClipPercentiles(percentiles=(20, 80), p=1)])
    expected = np.percentile(volume.astype(np.float32), (20, 80)).astype(np.float16).reshape(volume.shape)
    np.testing.assert_array_equal(pipeline(volume=volume)["volume"], expected)
