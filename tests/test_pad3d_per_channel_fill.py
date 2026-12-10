import numpy as np
import pytest
import torch

import albumentations as A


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
