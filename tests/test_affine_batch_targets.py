import cv2
import numpy as np
import pytest

import albumentations as A


def _affine(border_mode: int, fill: float | tuple[float, ...]) -> A.Affine:
    return A.Affine(
        rotate=(-30, 30),
        scale=(0.8, 1.2),
        translate_percent=(-0.1, 0.1),
        border_mode=border_mode,
        fill=fill,
        fill_mask=2,
        p=1,
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("border_mode", [cv2.BORDER_CONSTANT, cv2.BORDER_REFLECT_101])
def test_affine_batch_targets_match_the_per_frame_results_and_keep_inputs(
    dtype: type, channels: int, border_mode: int
) -> None:
    rng = np.random.default_rng(channels)
    base = rng.random((3, 40, 50, channels), dtype=np.float32)
    images = (base * 255).astype(np.uint8) if dtype == np.uint8 else base.astype(dtype)
    masks = (rng.random((3, 40, 50, 2)) > 0.5).astype(np.uint8)
    images_before, masks_before = images.copy(), masks.copy()
    fill = tuple(range(1, channels + 1)) if channels > 1 else 7
    transform = A.Compose([_affine(border_mode, fill)], seed=3)

    batch = transform(images=images, masks=masks)

    np.testing.assert_array_equal(images, images_before, strict=True)
    np.testing.assert_array_equal(masks, masks_before, strict=True)
    assert not np.shares_memory(batch["images"], images)
    assert not np.shares_memory(batch["masks"], masks)
    single = A.Compose([_affine(border_mode, fill)], seed=3)(image=images[0], mask=masks[0])
    # Same matrix because the same seed samples once per call.
    np.testing.assert_array_equal(batch["images"][0], single["image"], strict=True)
    np.testing.assert_array_equal(batch["masks"][0], single["mask"], strict=True)


def test_affine_batch_masks_without_pixels_pass_through_compose() -> None:
    images = np.zeros((2, 8, 9, 3), dtype=np.uint8)
    masks = np.zeros((2, 0, 0, 1), dtype=np.uint8)

    result = A.Compose([A.Affine(rotate=(10, 10), p=1)], seed=1)(images=images, masks=masks)

    assert result["images"].shape == images.shape
    assert result["masks"].shape == masks.shape


def test_affine_apply_to_masks_guards_planes_without_pixels() -> None:
    # Compose passes pixel-less masks through, so the `masks.size` guard is covered by a direct call.
    masks = np.zeros((2, 0, 0, 1), dtype=np.uint8)

    result = A.Affine(rotate=(10, 10), p=1).apply_to_masks(masks, np.eye(3)[:2], (4, 5))

    assert result.shape == (2, 4, 5, 1)
    assert result.dtype == np.uint8
    assert np.count_nonzero(result) == 0
    assert result.size == 2 * 4 * 5


def test_affine_apply_to_masks_fills_pixels_mapped_from_outside_with_the_mask_fill() -> None:
    masks = np.ones((2, 6, 6, 1), dtype=np.uint8)
    far_translation = np.array([[1.0, 0.0, 100.0], [0.0, 1.0, 100.0]])

    result = A.Affine(fill_mask=5, border_mode=cv2.BORDER_CONSTANT, p=1).apply_to_masks(masks, far_translation, (6, 6))

    np.testing.assert_array_equal(result, np.full((2, 6, 6, 1), 5, dtype=np.uint8), strict=True)
