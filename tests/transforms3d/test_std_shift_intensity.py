import json

import numpy as np
import pytest
import torch

import albumentations as A


@pytest.mark.parametrize("scope", ["volume", "channel"])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_std_shift_intensity_uses_population_statistics(scope, as_tensor):
    volume = np.linspace(0.3, 0.5, 30, dtype=np.float32).reshape(2, 3, 5, 1)
    volume = np.concatenate((volume, volume * 0.5 + 0.25), axis=-1)
    source = torch.from_numpy(volume).movedim(-1, 0) if as_tensor else volume
    expected_std = volume.std(axis=(0, 1, 2) if scope == "channel" else None, dtype=np.float64)
    for factor in (-0.5, 0.5, 1.0):
        transform = A.Compose([A.StdShiftIntensity(factor_range=(factor, factor), scope=scope, p=1)])
        result = transform(volume=source)["volume"]
        actual = result.movedim(0, -1).numpy() if as_tensor else result
        np.testing.assert_allclose(actual - volume, np.broadcast_to(factor * expected_std, volume.shape), atol=1e-7)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_std_shift_intensity_leaves_constant_volume_unchanged(dtype):
    volume = np.full((1, 3, 5), 137 if dtype == np.uint8 else 0.5, dtype=dtype)
    pipeline = A.Compose([A.StdShiftIntensity(factor_range=(1e20, 1e20), p=1)])
    result = pipeline(volume=volume)["volume"]
    np.testing.assert_array_equal(result, volume)
    assert result.dtype == volume.dtype


def test_std_shift_intensity_clips_and_replays_a_single_slice():
    volume = np.linspace(0, 1, 15, dtype=np.float32).reshape(1, 3, 5)
    pipeline = A.Compose([A.StdShiftIntensity(factor_range=(2, 3), p=1)], seed=137, save_applied_params=True)
    result = pipeline(volume=volume)
    record = json.loads(json.dumps(result["applied_transforms"]))
    factor = record[0][1]["factor_range"][0]
    expected = np.clip(volume + factor * volume.std(dtype=np.float64), 0, 1)
    np.testing.assert_allclose(result["volume"], expected, atol=1e-7)
    replay = A.Compose.from_applied_transforms(record)
    np.testing.assert_array_equal(replay(volume=volume)["volume"], result["volume"])


@pytest.mark.parametrize("kwargs", [{"factor_range": (1, -1)}, {"factor_range": (-1e300, 1e300)}, {"scope": "image"}])
def test_std_shift_intensity_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        A.StdShiftIntensity(**kwargs)


def test_std_shift_intensity_uses_per_volume_statistics_in_batches():
    first = np.array([[[0.25, 0.75]]], dtype=np.float32)
    second = first / 2
    volumes = np.stack((first, second))
    pipeline = A.Compose([A.StdShiftIntensity(factor_range=(0.5, 0.5), p=1)])
    result = pipeline(volumes=volumes)["volumes"]
    np.testing.assert_array_equal(result[0], first + 0.125)
    np.testing.assert_array_equal(result[1], second + 0.0625)


def test_std_shift_intensity_truncates_uint8_offset_toward_zero():
    volume = np.array([[[10, 16]]], dtype=np.uint8)
    pipeline = A.Compose([A.StdShiftIntensity(factor_range=(-0.5, -0.5), p=1)])
    np.testing.assert_array_equal(pipeline(volume=volume)["volume"], [[[9, 15]]])
