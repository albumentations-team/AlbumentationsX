"""Focused contract tests for :class:`GuidedCoarseDropout`."""

import numpy as np
import pytest

import albumentations as A
from albumentations.augmentations.dropout import functional as fdropout


def test_dropout_uses_top_level_binary_region_and_preserves_metadata() -> None:
    image = np.full((16, 16, 3), 255, dtype=np.uint8)
    region = np.zeros((16, 16), dtype=np.uint8)
    region[4:12, 4:12] = 1
    transform = A.Compose(
        [
            A.GuidedCoarseDropout(
                region_key="sal",
                num_holes_range=(8, 8),
                hole_height_range=(0.25, 0.25),
                hole_width_range=(0.25, 0.25),
                fill=0,
                p=1.0,
            ),
        ],
        seed=7,
        strict=True,
    )

    result = transform(image=image, sal=region)
    changed = np.any(result["image"] != image, axis=-1)

    assert changed.any()
    assert not changed[~region.astype(bool)].any()
    np.testing.assert_array_equal(result["sal"], region)


@pytest.mark.parametrize(
    "fill", [0, (137, 0, 13), "random", "random_uniform", "grayscale", "inpaint_telea", "inpaint_ns"]
)
def test_batch_dropout_matches_single_images_with_clipped_holes(fill: float | tuple[float, ...] | str) -> None:
    image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    region = np.zeros((16, 16), dtype=np.uint8)
    region[6:10, 6:10] = 1
    transform = A.Compose(
        [
            A.GuidedCoarseDropout(
                num_holes_range=(2, 2),
                hole_height_range=(0.5, 0.5),
                hole_width_range=(0.5, 0.5),
                fill=fill,
                p=1,
            )
        ],
        telemetry=False,
    )

    single = transform(image=image, dropout_region=region, invocation_seed=137)["image"]
    batch = transform(images=np.stack([image, image]), dropout_region=region, invocation_seed=137)["images"]

    assert np.any(single != image)
    np.testing.assert_array_equal(batch, np.stack([single, single]))
    np.testing.assert_array_equal(batch[:, region == 0], np.stack([image, image])[:, region == 0])


def test_direct_grayscale_batch_preserves_optional_channel_layout() -> None:
    images = np.full((2, 16, 16), 255, dtype=np.uint8)
    region = np.zeros((16, 16), dtype=np.uint8)
    region[6:10, 6:10] = 1
    transform = A.GuidedCoarseDropout(
        hole_height_range=(0.5, 0.5),
        hole_width_range=(0.5, 0.5),
        fill=0,
        p=1,
    )

    result = transform(images=images, dropout_region=region)

    assert result["images"].shape == images.shape
    assert np.any(result["images"] != images)
    np.testing.assert_array_equal(result["images"][:, region == 0], images[:, region == 0])


def test_mask_collection_respects_the_eligible_region() -> None:
    image = np.full((16, 16, 3), 255, dtype=np.uint8)
    masks = np.ones((2, 16, 16), dtype=np.uint8)
    region = np.zeros((16, 16), dtype=np.uint8)
    region[6:10, 6:10] = 1
    transform = A.Compose(
        [
            A.GuidedCoarseDropout(
                num_holes_range=(2, 2),
                hole_height_range=(0.5, 0.5),
                hole_width_range=(0.5, 0.5),
                fill_mask=0,
                p=1,
            )
        ],
        telemetry=False,
    )

    result = transform(image=image, masks=masks, dropout_region=region, invocation_seed=137)

    assert np.any(result["masks"] != masks)
    np.testing.assert_array_equal(result["masks"][:, region == 0], masks[:, region == 0])
    np.testing.assert_array_equal(result["masks"][0], result["masks"][1])


@pytest.mark.parametrize(
    "region",
    [
        np.ones((8, 8, 1), dtype=np.uint8),
        np.full((8, 8), 2, dtype=np.uint8),
        np.full((8, 8), np.nan, dtype=np.float32),
    ],
    ids=["three-dimensional", "non-binary", "non-finite"],
)
def test_invalid_dropout_region_drops_nothing(region: np.ndarray) -> None:
    transform = A.Compose([A.GuidedCoarseDropout(p=1.0)], strict=True)
    image = np.full((8, 8, 3), 137, dtype=np.uint8)

    with pytest.warns(UserWarning, match="GuidedCoarseDropout"):
        result = transform(image=image, dropout_region=region)["image"]

    np.testing.assert_array_equal(result, image, strict=True)


def test_dropout_region_is_required() -> None:
    transform = A.Compose([A.GuidedCoarseDropout(p=1.0)], strict=True)

    with pytest.raises(ValueError, match="requires"):
        transform(image=np.zeros((8, 8, 3), dtype=np.uint8))


@pytest.mark.parametrize(("margin", "error"), [(-0.1, ValueError), ((0.1, 0.1), TypeError)])
def test_protection_margin_must_be_a_nonnegative_float(margin: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="protection_margin"):
        A.GuidedCoarseDropout(protection_margin=margin)  # type: ignore[arg-type]


def test_protected_box_margin_is_clipped_at_image_border() -> None:
    image = np.full((12, 12, 3), 255, dtype=np.uint8)
    transform = A.Compose(
        [
            A.GuidedCoarseDropout(
                protected_bbox_labels=["cat"],
                protection_margin=0.5,
                num_holes_range=(40, 40),
                hole_height_range=(0.5, 0.5),
                hole_width_range=(0.5, 0.5),
                fill=0,
                p=1.0,
            ),
        ],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=5,
        strict=True,
    )

    result = transform(
        image=image,
        dropout_region=np.ones((12, 12), dtype=np.uint8),
        bboxes=np.array([[0, 0, 4, 4]], dtype=np.float32),
        labels=["cat"],
    )

    np.testing.assert_array_equal(result["image"][:6, :6], image[:6, :6])
    assert np.any(result["image"][6:] != image[6:])


def test_fully_protected_region_is_a_no_op() -> None:
    image = np.full((12, 12, 3), 255, dtype=np.uint8)
    transform = A.Compose(
        [A.GuidedCoarseDropout(protected_bbox_labels=[1], fill=0, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        strict=True,
    )

    result = transform(
        image=image,
        dropout_region=np.ones((12, 12), dtype=np.uint8),
        bboxes=np.array([[0, 0, 12, 12]], dtype=np.float32),
        labels=[1],
    )

    np.testing.assert_array_equal(result["image"], image)


def test_odd_hole_dimensions_are_preserved() -> None:
    holes = A.GuidedCoarseDropout._centers_to_holes(
        np.array([[5, 5]], dtype=np.int32),
        np.array([3], dtype=np.int32),
        np.array([5], dtype=np.int32),
        (12, 12),
    )

    np.testing.assert_array_equal(holes, np.array([[3, 4, 8, 7]], dtype=np.int32))


def test_mask_and_bboxes_follow_the_actual_dropout_mask() -> None:
    image = np.full((12, 12, 3), 255, dtype=np.uint8)
    mask = np.ones((12, 12), dtype=np.uint8)
    transform = A.Compose(
        [
            A.GuidedCoarseDropout(
                num_holes_range=(1, 1),
                hole_height_range=(0.5, 0.5),
                hole_width_range=(0.5, 0.5),
                fill=0,
                fill_mask=7,
                p=1.0,
            ),
        ],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"], min_visibility=1.0),
        seed=3,
        strict=True,
    )

    result = transform(
        image=image,
        mask=mask,
        dropout_region=np.ones((12, 12), dtype=np.uint8),
        bboxes=np.array([[0, 0, 12, 12]], dtype=np.float32),
        labels=[1],
    )
    changed = np.any(result["image"] != image, axis=-1)

    np.testing.assert_array_equal(result["mask"] == 7, changed)
    assert len(result["bboxes"]) == 0


def test_random_uniform_uses_one_value_per_original_hole() -> None:
    image = np.zeros((2, 6, 3), dtype=np.uint8)
    holes = np.array([[0, 0, 2, 2], [4, 0, 6, 2]], dtype=np.int32)
    dropout_mask = np.zeros((2, 6), dtype=bool)
    dropout_mask[:, :2] = True
    dropout_mask[:, 4:] = True

    result = fdropout.fill_masked_holes(
        image,
        holes,
        dropout_mask,
        "random_uniform",
        np.random.default_rng(0),
    )

    np.testing.assert_array_equal(result[:, :2], np.broadcast_to(result[0, 0], result[:, :2].shape))
    np.testing.assert_array_equal(result[:, 4:], np.broadcast_to(result[0, 4], result[:, 4:].shape))
    assert not np.array_equal(result[0, 0], result[0, 4])
