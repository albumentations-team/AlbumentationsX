import numpy as np
import pytest

from albumentations.core.keypoints_utils import convert_keypoints_from_albumentations


@pytest.mark.parametrize("coord_format", ["xy", "xya"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tiny_negative_angle_wraps_to_zero(coord_format, dtype):
    keypoints = np.array([[1, 2, 0, -np.finfo(dtype).tiny, 0]], dtype=dtype)

    result = convert_keypoints_from_albumentations(keypoints, coord_format, (10, 10), check_validity=True)

    np.testing.assert_array_equal(result, np.array([[1, 2, 0]], dtype=dtype)[:, : len(coord_format)])


def test_scale_is_not_range_checked_as_an_angle_for_volumes():
    keypoints = np.array([[1, 2, 3, 0, 7]], dtype=np.float32)

    result = convert_keypoints_from_albumentations(keypoints, "xyz", (10, 10, 10), check_validity=True)

    np.testing.assert_array_equal(result, np.array([[1, 2, 3]], dtype=np.float32))
