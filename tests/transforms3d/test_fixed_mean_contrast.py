import json

import numpy as np
import pytest
import torch

import albumentations as A


@pytest.mark.parametrize("as_tensor", [False, True])
def test_fixed_mean_contrast_uses_one_center_across_slices_and_channels(as_tensor):
    volume = np.empty((2, 3, 5, 2), dtype=np.float32)
    volume[0] = (0.25, 0.375)
    volume[1] = (0.625, 0.75)
    source = torch.from_numpy(volume).movedim(-1, 0) if as_tensor else volume
    pipeline = A.Compose([A.FixedMeanContrast(factor_range=(2, 2), p=1)])
    augmented = pipeline(volume=source)["volume"]
    actual = augmented.movedim(0, -1).numpy() if as_tensor else augmented
    np.testing.assert_array_equal(actual[0, 0, 0], (0.0, 0.25))
    np.testing.assert_array_equal(actual[1, 0, 0], (0.75, 1.0))
    np.testing.assert_allclose(actual.mean(), volume.mean(), atol=1e-7)
    np.testing.assert_allclose(actual.std(), 2 * volume.std(), atol=1e-7)


@pytest.mark.parametrize("clip_to_input_bounds", [False, True])
def test_fixed_mean_contrast_replays_and_clips_skewed_single_slice(clip_to_input_bounds):
    volume = np.full((1, 3, 5), 0.25, dtype=np.float32)
    volume[..., -1] = 0.75
    pipeline = A.Compose(
        [A.FixedMeanContrast(factor_range=(2, 3), clip_to_input_bounds=clip_to_input_bounds, p=1)],
        seed=137,
        save_applied_params=True,
    )
    result = pipeline(volume=volume)
    captured = json.loads(json.dumps(result["applied_transforms"]))
    factor = captured[0][1]["factor_range"][0]
    center = volume.mean(dtype=np.float64)
    lower, upper = (volume.min(), volume.max()) if clip_to_input_bounds else (0, 1)
    np.testing.assert_allclose(result["volume"], (center + factor * (volume - center)).clip(lower, upper), atol=1e-7)
    restored = A.Compose.from_applied_transforms(captured)
    np.testing.assert_array_equal(restored(volume=volume)["volume"], result["volume"])


@pytest.mark.parametrize("dtype,value", [(np.uint8, 137), (np.float16, 0.375), (np.float32, 0.625)])
@pytest.mark.parametrize("factor", [0, 2, 1e10])
def test_fixed_mean_contrast_preserves_constant_volumes(dtype, value, factor):
    volume = np.full((1, 3, 5), value, dtype=dtype)
    pipeline = A.Compose([A.FixedMeanContrast(factor_range=(factor, factor), p=1)])
    result = pipeline(volume=volume)["volume"]
    np.testing.assert_array_equal(result, volume)
    assert result.dtype == dtype


@pytest.mark.parametrize("factor_range", [(-0.1, 1), (1, 0.5), (0, float("inf")), (float("nan"), 1)])
def test_fixed_mean_contrast_rejects_invalid_factor_ranges(factor_range):
    with pytest.raises(ValueError, match="factor_range"):
        A.FixedMeanContrast(factor_range=factor_range)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_fixed_mean_contrast_keeps_sub_ulp_mean_residual(dtype):
    middle = dtype(0.5)
    upper = np.nextafter(middle, dtype(1))
    volume = np.full((1, 1, 32768 if dtype == np.float16 else 49), middle, dtype=dtype)
    volume[..., -1] = upper
    result = A.Compose([A.FixedMeanContrast(factor_range=(1e10, 1e10), p=1)])(volume=volume)["volume"]
    expected = np.zeros_like(volume)
    expected[..., -1] = 1
    np.testing.assert_array_equal(result, expected)
