import numpy as np

from albumentations.augmentations.pixel import functional as fpixel


def test_shared_drop_mask_of_a_2d_shape_is_drawn_per_pixel() -> None:
    mask = fpixel.get_drop_mask((16, 8), False, 0.5, np.random.default_rng(0))

    np.testing.assert_array_equal(mask, np.random.default_rng(0).random((16, 8)) < 0.5)


def test_drop_values_of_a_2d_array_use_the_first_value() -> None:
    values = fpixel.prepare_drop_values(np.zeros((4, 3), np.uint8), (1, 2), np.random.default_rng(0))

    np.testing.assert_array_equal(values, np.ones((4, 3), np.uint8))
