import numpy as np
import pytest
import torch

import albumentations as A
import albumentations.augmentations.transforms3d.functional as fpad_3d


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 5])
def test_pad3d_fills_each_channel_with_its_value(dtype: type[np.generic], channels: int) -> None:
    volume = np.zeros((2, 4, 4, channels), dtype)
    pipeline = A.Compose([A.Pad3D(padding=1, fill=(1, 2, 3), fill_mask=(4, 5, 6))])

    result = pipeline(volume=volume, mask3d=volume)

    np.testing.assert_array_equal(result["volume"][0, 0, 0], np.resize((1, 2, 3), channels))
    np.testing.assert_array_equal(result["mask3d"][0, 0, 0], np.resize((4, 5, 6), channels))
    np.testing.assert_array_equal(result["volume"][1:-1, 1:-1, 1:-1], volume)


def test_pad_if_needed3d_per_channel_fill_matches_between_numpy_and_tensor() -> None:
    volume = np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3)
    pipeline = A.Compose([A.PadIfNeeded3D(min_zyx=(4, 6, 6), fill=(1, 2, 3))])

    expected = pipeline(volume=volume)["volume"]
    result = pipeline(volume=torch.from_numpy(volume.copy()).permute(3, 0, 1, 2))["volume"]

    np.testing.assert_array_equal(result.permute(1, 2, 3, 0).numpy(), expected)


@pytest.mark.parametrize("dtype", [np.float16, np.int32, np.int64, np.float64, np.int8, np.uint16])
@pytest.mark.parametrize("shape", [(5, 6, 7, 1), (4, 8, 8, 3), (1, 1, 1, 2)])
@pytest.mark.parametrize(
    "padding",
    [(1, 2, 3, 4, 5, 6), (0, 3, 0, 0, 0, 0), (0, 0, 2, 0, 0, 5), (2, 0, 0, 3, 1, 0), (0, 0, 0, 0, 1, 1)],
)
@pytest.mark.parametrize("value", [0, 7, -3, 5.5, -1.0])
def test_pad_3d_with_params_matches_np_pad_for_dtypes_outside_albucore(
    dtype: type[np.generic], shape: tuple[int, ...], padding: tuple[int, ...], value: float
) -> None:
    rng = np.random.default_rng(0)
    volume = (rng.random(shape) * 100).astype(dtype)
    before = volume.copy()

    result = fpad_3d.pad_3d_with_params(volume, padding, value)

    pad_width = [*zip(padding[::2], padding[1::2], strict=True), (0, 0)]
    np.testing.assert_array_equal(result, np.pad(volume, pad_width, constant_values=value))
    assert result.dtype == volume.dtype
    np.testing.assert_array_equal(volume, before)
    assert not np.shares_memory(result, volume)


@pytest.mark.parametrize(("value", "expected"), [(-1.0, 65535), (300000.0, 37856), (65536.0, 0)])
def test_pad_3d_with_params_wraps_out_of_range_fills_for_uint16_like_np_pad(value: float, expected: int) -> None:
    volume = np.ones((2, 3, 3, 1), dtype=np.uint16)

    result = fpad_3d.pad_3d_with_params(volume, (1, 1, 1, 1, 1, 1), value)

    assert result[0, 0, 0, 0] == expected
    assert result[-1, -1, -1, 0] == expected
    np.testing.assert_array_equal(result[1:-1, 1:-1, 1:-1], volume)
    pad_width = [(1, 1)] * 3 + [(0, 0)]
    np.testing.assert_array_equal(result, np.pad(volume, pad_width, constant_values=value))
