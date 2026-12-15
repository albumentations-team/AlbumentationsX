"""The faster dropout and mixing paths must return what the replaced NumPy code returned."""

import cv2
import numpy as np
import pytest

import albumentations as A
from albumentations.augmentations.dropout import functional as fdropout
from albumentations.augmentations.mixing import functional as fmixing

IMAGE_DTYPES = (np.uint8, np.float16, np.float32)
CHANNELS = (1, 3, 5, 128, 130)


def assert_same(result: np.ndarray, expected: np.ndarray) -> None:
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


def random_image(rng: np.random.Generator, shape: tuple[int, ...], dtype: type) -> np.ndarray:
    image = rng.integers(0, 256, shape, np.uint8)
    return image if dtype == np.uint8 else (image / 255).astype(dtype)


@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
@pytest.mark.parametrize("channels", CHANNELS)
def test_copy_and_paste_blend(dtype: type, channels: int) -> None:
    rng = np.random.default_rng(137)
    base = random_image(rng, (20, 30, channels), dtype)
    overlay = random_image(rng, (7, 9, channels), dtype)
    mask = rng.integers(0, 3, (7, 9), np.uint8)
    expected = base.copy()
    rows, columns = np.nonzero(mask > 0)
    expected[rows + 4, columns + 5] = overlay[rows, columns]
    original = base.copy()

    assert_same(fmixing.copy_and_paste_blend(base, overlay, mask, (4, 5)), expected)
    np.testing.assert_array_equal(base, original)

    rows, columns = np.nonzero(mask[::-1] > 0)
    expected = base.copy()
    expected[rows + 4, columns + 5] = overlay[::-1][rows, columns]
    result = fmixing.copy_and_paste_blend(base, overlay[::-1], mask[::-1], (4, 5), inplace=True)
    assert result is base
    assert_same(base, expected)


def test_copy_and_paste_blend_casts_a_different_overlay_dtype() -> None:
    base = np.zeros((6, 6, 3), np.float32)
    overlay = np.full((2, 2, 3), 7, np.uint8)
    result = fmixing.copy_and_paste_blend(base, overlay, np.ones((2, 2), np.uint8), (1, 1))
    assert result.dtype == np.float32
    assert result.sum() == 7 * 4 * 3


@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
@pytest.mark.parametrize("channels", CHANNELS)
def test_hard_alpha_blend(dtype: type, channels: int) -> None:
    rng = np.random.default_rng(137)
    base = random_image(rng, (20, 30, channels), dtype)
    donor = random_image(rng, (20, 30, channels), dtype)
    alpha = rng.integers(0, 2, (20, 30)).astype(np.float32)
    expected = base.copy()
    expected[alpha > 0] = donor[alpha > 0]

    assert_same(fmixing.blend_images_using_alpha(base, donor, alpha), expected)


@pytest.mark.parametrize("dtype", (*IMAGE_DTYPES, np.int32))
@pytest.mark.parametrize("channels", CHANNELS)
@pytest.mark.parametrize("fill", [0, 3])
def test_fill_masked_pixels(dtype: type, channels: int, fill: int) -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 100, (20, 30, channels)).astype(dtype)
    mask = rng.random((20, 30)) < 0.3
    expected = image.copy()
    expected[mask] = fill

    assert_same(fdropout.fill_masked_pixels(image, mask, fill), expected)
    # A reversed view is a valid input and the result stays C-contiguous.
    result = fdropout.fill_masked_pixels(image[::-1], mask[::-1], fill)
    assert result.flags.c_contiguous
    assert_same(result, expected[::-1])


@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize(
    "rows, columns",
    [(slice(0), slice(0)), (7, 11), (slice(None), 29), (19, slice(None)), (slice(3, 9), slice(4, 8))],
)
def test_fill_masked_pixels_in_a_small_region(channels: int, rows: int | slice, columns: int | slice) -> None:
    image = random_image(np.random.default_rng(137), (20, 30, channels), np.uint8)
    mask = np.zeros((20, 30), bool)
    mask[rows, columns] = True
    expected = image.copy()
    expected[mask] = 3

    assert_same(fdropout.fill_masked_pixels(image, mask, 3), expected)


@pytest.mark.parametrize("shape", [(0, 5, 3), (5, 0, 1)])
def test_fill_masked_pixels_keeps_empty_images(shape: tuple[int, int, int]) -> None:
    image = np.zeros(shape, np.uint8)

    assert_same(fdropout.fill_masked_pixels(image, np.zeros(shape[:2], bool), 1), image)


@pytest.mark.parametrize("seed", range(40))
def test_mask_to_rects_covers_exactly_the_zero_pixels_in_sorted_order(seed: int) -> None:
    rng = np.random.default_rng(seed)
    height, width = rng.integers(1, 40, 2)
    mask = (rng.random((height, width)) > rng.random()).astype(np.uint8)

    rects = fdropout.mask_to_rects(mask)

    assert rects.dtype == np.int32
    covered = np.zeros_like(mask)
    for x1, y1, x2, y2 in rects.tolist():
        covered[y1:y2, x1:x2] += 1
    np.testing.assert_array_equal(covered, mask == 0)
    assert rects.tolist() == sorted(rects.tolist(), key=lambda r: (r[0], r[2], r[1]))


def reference_filter_bboxes_by_holes(
    bboxes: np.ndarray, holes: np.ndarray, shape: tuple[int, int], min_area: float, min_visibility: float
) -> np.ndarray:
    hole_mask = np.zeros(shape, np.uint8)
    for x1, y1, x2, y2 in holes:
        hole_mask[y1:y2, x1:x2] = 1
    passed, kept = False, []
    for box in bboxes:
        x1, y1, x2, y2 = box[:4].astype(int)
        area = (x2 - x1) * (y2 - y1)
        remaining = area - int(hole_mask[y1:y2, x1:x2].sum())
        if not (remaining > 0 and remaining >= min_area and remaining / area >= min_visibility):
            continue
        passed = True
        ys, xs = np.nonzero(hole_mask[y1:y2, x1:x2] == 0)
        if len(ys):
            new_box = box.copy()
            new_box[:4] = x1 + xs.min(), y1 + ys.min(), x1 + xs.max() + 1, y1 + ys.max() + 1
            kept.append(new_box)
    if not passed:
        return np.empty((0, bboxes.shape[1]))
    return np.array(kept) if kept else np.zeros((0, bboxes.shape[1]), bboxes.dtype)


@pytest.mark.parametrize("seed", range(60))
def test_filter_bboxes_by_holes(seed: int) -> None:
    rng = np.random.default_rng(seed)
    starts = rng.uniform(-10, 90, (8, 2))
    bboxes = np.concatenate([starts, starts + rng.uniform(0, 40, (8, 2)), np.arange(8)[:, None]], 1).astype(np.float32)
    corners = rng.integers(0, 70, (int(rng.integers(1, 12)), 2))
    holes = np.concatenate([corners, corners + int(rng.integers(3, 60))], 1)
    min_area, min_visibility = float(rng.choice([0, 1, 100])), float(rng.choice([0, 0.5]))

    assert_same(
        fdropout.filter_bboxes_by_holes(bboxes, holes, (100, 100), min_area, min_visibility),
        reference_filter_bboxes_by_holes(bboxes, holes, (100, 100), min_area, min_visibility),
    )


@pytest.mark.parametrize("mask_dtype", [np.uint8, np.bool_, np.float32])
def test_instance_visibility(mask_dtype: type) -> None:
    rng = np.random.default_rng(137)
    masks = (rng.integers(0, 4, (6, 20, 30)) * (rng.random((6, 20, 30)) < 0.5)).astype(mask_dtype)
    masks[2] = 0
    paste = rng.random((20, 30)) < 0.4
    areas = [np.count_nonzero(m) for m in masks]
    expected = [(a - np.count_nonzero((m > 0) & paste)) / a if a else 1.0 for m, a in zip(masks, areas, strict=True)]

    assert_same(fmixing.compute_instance_visibility(masks, paste), np.array(expected))


@pytest.mark.parametrize("fill", [0, 9])
def test_mosaic_instance_mask_canvas(fill: int) -> None:
    cells = {
        (0, 0, 4, 3): {"masks": np.full((2, 3, 4), 1, np.uint8)},
        (4, 0, 10, 3): {"masks": np.empty((0, 3, 6), np.uint8)},
        (0, 3, 4, 8): {},
        (4, 3, 10, 8): {"masks": np.full((1, 5, 6, 1), 2, np.uint8)},
    }
    expected = np.full((3, 8, 10, 1), fill, np.uint8)
    expected[:2, 0:3, 0:4] = 1
    expected[2, 3:8, 4:10] = 2

    assert_same(fmixing.assemble_mosaic_instance_masks_stack(cells, (8, 10), np.dtype(np.uint8), fill), expected)


@pytest.mark.parametrize("mask_dtype", [np.uint8, np.float32, np.bool_])
@pytest.mark.parametrize("min_visibility", [0.0, 0.9])
def test_copy_and_paste_erases_existing_masks_without_mutating_them(mask_dtype: type, min_visibility: float) -> None:
    rng = np.random.default_rng(137)
    masks = rng.integers(0, 2, (3, 40, 50)).astype(mask_dtype)
    masks[1] = 0
    original = masks.copy()
    donor_mask = np.zeros((40, 50), np.uint8)
    donor_mask[5:35, 5:45] = 1
    donor = {"image": np.full((40, 50, 3), 200, np.uint8), "mask": donor_mask}
    transform = A.Compose([A.CopyAndPaste(min_visibility_after_paste=min_visibility, p=1)], seed=137)

    result = transform(image=np.zeros((40, 50, 3), np.uint8), masks=masks, copy_paste_metadata=[donor, donor])

    region = (result["image"] == 200).all(axis=-1)
    visibility = [(m & ~region).sum() / m.sum() if m.any() else 1.0 for m in masks > 0]
    survivors = masks[[value >= min_visibility for value in visibility]]
    survivors[:, region] = 0
    assert result["masks"].dtype == masks.dtype
    np.testing.assert_array_equal(result["masks"][: len(survivors)], survivors)
    pasted = result["masks"][len(survivors) :] > 0
    # The second donor covers most of the first, which keeps only its visible part or, below the threshold, nothing.
    assert len(pasted) == (2 if min_visibility == 0.0 else 1)
    assert pasted.sum(axis=0).max() == 1
    assert not (pasted.any(axis=0) & ~region).any()
    if min_visibility == 0.0:
        np.testing.assert_array_equal(pasted.any(axis=0), region)
    np.testing.assert_array_equal(masks, original)


@pytest.mark.parametrize("channels", [1, 3, 5])
def test_mosaic_replicated_cells_do_not_alias_or_mutate_the_primary(channels: int) -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, (32, 32, channels), np.uint8)
    mask = rng.integers(0, 3, (32, 32), np.uint8)
    bboxes = np.array([[2, 2, 30, 30]], np.float32)
    transform = A.Compose(
        [A.Mosaic(cell_shape=(32, 32), target_size=(48, 48), center_range=(0.5, 0.5), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        seed=137,
    )
    original = image.copy(), mask.copy(), bboxes.copy()

    result = transform(image=image, mask=mask, bboxes=bboxes, mosaic_metadata=[])

    assert result["image"].shape == (48, 48, channels)
    assert len(result["bboxes"]) == 4
    for value, before in zip((image, mask, bboxes), original, strict=True):
        np.testing.assert_array_equal(value, before)


def test_overlay_elements_pastes_every_item_without_mutating_the_input() -> None:
    image = np.zeros((40, 40, 3), np.uint8)
    items = [
        {"image": np.full((10, 10, 3), value, np.uint8), "bbox": (x, x, x + 0.25, x + 0.25)}
        for value, x in [(10, 0.0), (20, 0.5)]
    ]
    transform = A.Compose([A.OverlayElements(metadata_key="overlay", p=1)], seed=137)

    result = transform(image=image, overlay=items)["image"]

    assert not image.any()
    assert result[5, 5, 0] == 10
    assert result[25, 25, 0] == 20


def test_rotated_grid_mask_holes_match_the_rasterized_lines() -> None:
    holes = fdropout.generate_grid_mask_holes((64, 96), 4, 0.3, 0.4, np.random.default_rng(137))
    image = np.full((64, 96, 3), 200, np.uint8)

    result = fdropout.cutout(image, holes, 0, np.random.default_rng(0))

    zeros = (result == 0).all(-1)
    assert 0 < zeros.sum() < zeros.size
    np.testing.assert_array_equal(fdropout.mask_to_rects((~zeros).astype(np.uint8)), holes)
    assert cv2.countNonZero(zeros.view(np.uint8)) == sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in holes.tolist())


@pytest.mark.parametrize("channels", [5, 6, 128])
@pytest.mark.parametrize(("min_visibility", "kept"), [(0.3, 2), (0.7, 0)])
def test_pixel_dropout_filters_bboxes_of_many_channel_images(channels: int, min_visibility: float, kept: int) -> None:
    image = np.ones((40, 50, channels), np.uint8)
    bboxes = np.array([[2, 2, 30, 30], [10, 5, 45, 35]], np.float32)
    transform = A.Compose(
        [A.PixelDropout(dropout_prob=0.5, p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", min_visibility=min_visibility),
        seed=137,
    )

    # About half of every box stays visible, and filtering does not change the boxes it keeps.
    np.testing.assert_allclose(transform(image=image, bboxes=bboxes)["bboxes"], bboxes[:kept])


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [1, 3])
def test_mask_dropout_inpainting_keeps_shape_and_dtype(dtype: type, channels: int) -> None:
    image = random_image(np.random.default_rng(137), (40, 40, channels), dtype)
    mask = np.zeros((40, 40), np.uint8)
    mask[5:15, 5:15] = 1

    result = A.Compose([A.MaskDropout(fill="inpaint_telea", p=1)], seed=137)(image=image, mask=mask)["image"]

    assert result.dtype == image.dtype
    assert result.shape == image.shape
    assert not np.array_equal(result[5:15, 5:15], image[5:15, 5:15])


@pytest.mark.parametrize("fit_mode", ["cover", "contain"])
@pytest.mark.parametrize("mask_dtype", [np.uint8, np.int32, np.float32])
def test_mosaic_instance_masks_follow_the_mask_settings(fit_mode: str, mask_dtype: type) -> None:
    rng = np.random.default_rng(137)
    image = rng.integers(0, 256, (40, 60, 3), np.uint8)
    mask = np.zeros((40, 60), mask_dtype)
    mask[7:33, 11:49] = 1
    transform = A.Compose(
        [
            A.Mosaic(
                cell_shape=(53, 53),
                target_size=(64, 64),
                center_range=(0.5, 0.5),
                fit_mode=fit_mode,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                fill=114,
                fill_mask=0,
                p=1,
            ),
        ],
        seed=137,
    )

    result = transform(image=image, mask=mask, masks=np.stack([mask, 1 - mask]), mosaic_metadata=[])

    # Every cell replicates the primary, so each of its instances matches the semantic mask inside that cell.
    instances = result["masks"]
    assert instances.dtype == mask_dtype
    assert instances.shape == (8, 64, 64)
    np.testing.assert_array_equal(instances[::2].max(axis=0), result["mask"])
    assert set(np.unique(instances).tolist()) <= {0, 1}


@pytest.mark.parametrize("channels", [1, 3, 5])
def test_mosaic_keeps_multi_channel_instance_masks(channels: int) -> None:
    image = np.zeros((40, 60, 3), np.uint8)
    masks = np.ones((2, 40, 60, channels), np.uint8)
    transform = A.Compose([A.Mosaic(cell_shape=(53, 53), target_size=(64, 64), p=1)], seed=137)

    result = transform(image=image, masks=masks, mosaic_metadata=[])["masks"]

    assert result.shape == (8, 64, 64, channels)
    assert result.any(axis=(1, 2)).all()


@pytest.mark.parametrize(
    ("channels", "donor_shape"), [(1, (40, 60)), (1, (40, 60, 1)), (3, (40, 60, 3)), (5, (40, 60))]
)
def test_copy_and_paste_writes_multi_channel_semantic_masks(channels: int, donor_shape: tuple[int, ...]) -> None:
    image = np.zeros((40, 60, 3), np.uint8)
    donor_mask = np.zeros((40, 60), np.uint8)
    donor_mask[:10, :10] = 1
    donor = {"image": image + 200, "mask": donor_mask, "semantic_mask": np.full(donor_shape, 7, np.uint8)}
    transform = A.Compose([A.CopyAndPaste(p=1)], seed=137)

    result = transform(image=image, mask=np.zeros((40, 60, channels), np.uint8), copy_paste_metadata=[donor])

    pasted = (result["image"] == 200).all(axis=-1)
    assert pasted.sum() == 100
    np.testing.assert_array_equal(result["mask"], np.repeat(pasted[..., None] * np.uint8(7), channels, axis=-1))


def test_copy_and_paste_keeps_an_hw_semantic_mask() -> None:
    image = np.zeros((40, 60, 3), np.uint8)
    donor_mask = np.zeros((40, 60), np.uint8)
    donor_mask[:10, :10] = 1
    donor = {"image": image + 200, "mask": donor_mask, "semantic_mask": np.full((40, 60), 7, np.uint8)}

    pipeline = A.Compose([A.CopyAndPaste(p=1)], seed=0)
    result = pipeline(image=image, mask=np.zeros((40, 60), np.uint8), copy_paste_metadata=[donor])["mask"]

    assert result.shape == (40, 60)
    assert (result == 7).sum() == 100


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("transform_class", [A.MaskDropout, A.CoarseDropout])
def test_inpainting_leaves_float_pixels_outside_the_dropout_untouched(
    transform_class: type, channels: int, dtype: type
) -> None:
    image = np.random.default_rng(137).random((40, 40, channels)).astype(dtype)
    mask = np.zeros((40, 40), np.uint8)
    mask[5:15, 5:15] = 1
    transform = A.Compose([transform_class(fill="inpaint_telea", p=1)], seed=137)

    result = transform(image=image, mask=mask)

    changed = (result["image"] != image).any(axis=-1)
    assert result["image"].dtype == dtype
    assert 0 < changed.sum() < 800
    if transform_class is A.MaskDropout:
        assert not changed[mask == 0].any()


def test_mask_dropout_inpaints_one_float32_channel_without_rounding() -> None:
    image = np.random.default_rng(137).random((40, 40, 1)).astype(np.float32)
    mask = np.zeros((40, 40), np.uint8)
    mask[5:15, 5:15] = 1

    result = A.Compose([A.MaskDropout(fill="inpaint_ns", p=1)], seed=137)(image=image, mask=mask)["image"]

    np.testing.assert_array_equal(result[..., 0], cv2.inpaint(image, mask, 3, cv2.INPAINT_NS))


def _mosaic_cells(dtype: type, counts: tuple[int, ...]) -> dict[tuple[int, int, int, int], dict[str, np.ndarray]]:
    rng = np.random.default_rng(len(counts))
    corners = [(0, 0, 20, 20), (20, 0, 40, 20), (0, 20, 20, 40), (20, 20, 40, 40)]
    return {
        corner: {"masks": (rng.random((count, 20, 20, 1)) * 9).astype(dtype)}
        for corner, count in zip(corners, counts, strict=False)
    }


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("fill", [0, 3])
@pytest.mark.parametrize("counts", [(3, 0, 2, 4), (1, 1, 1, 1), (5,)])
@pytest.mark.parametrize("pattern", ["all", "none", "alternating", "random"])
def test_assemble_mosaic_masks_with_keep_equals_assembling_then_selecting(
    dtype: type, fill: int, counts: tuple[int, ...], pattern: str
) -> None:
    cells = _mosaic_cells(dtype, counts)
    total = sum(counts)
    keep = {
        "all": np.ones(total, dtype=bool),
        "none": np.zeros(total, dtype=bool),
        "alternating": np.arange(total) % 2 == 0,
        "random": np.random.default_rng(total).random(total) > 0.5,
    }[pattern]

    full = fmixing.assemble_mosaic_instance_masks_stack(cells, (40, 40), np.dtype(dtype), fill, 1)
    filtered = fmixing.assemble_mosaic_instance_masks_stack(cells, (40, 40), np.dtype(dtype), fill, 1, keep=keep)

    np.testing.assert_array_equal(filtered, full[keep], strict=True)


def test_assemble_mosaic_masks_ignores_a_keep_vector_of_the_wrong_length() -> None:
    cells = _mosaic_cells(np.uint8, (3, 2))

    full = fmixing.assemble_mosaic_instance_masks_stack(cells, (40, 40), np.dtype(np.uint8), 0, 1)
    mismatched = fmixing.assemble_mosaic_instance_masks_stack(
        cells, (40, 40), np.dtype(np.uint8), 0, 1, keep=np.ones(4, dtype=bool)
    )

    np.testing.assert_array_equal(mismatched, full, strict=True)


def _sample_centers_with_full_coordinate_vectors(
    eligible_mask: np.ndarray, num_holes: int, random_generator: np.random.Generator
) -> np.ndarray:
    ys, xs = np.nonzero(eligible_mask)
    indices = random_generator.integers(0, len(ys), size=num_holes)
    return np.column_stack((xs[indices], ys[indices])).astype(np.int32)


@pytest.mark.parametrize(
    ("shape", "density"),
    [((1, 1), 1.0), ((7, 3), 0.5), ((64, 48), 0.9), ((100, 100), 0.05), ((33, 129), 1.0)],
)
@pytest.mark.parametrize("num_holes", [1, 5, 40])
def test_guided_coarse_dropout_uniform_centers_match_the_full_coordinate_oracle(
    shape: tuple[int, int], density: float, num_holes: int
) -> None:
    rng = np.random.default_rng(0)
    eligible = rng.random(shape) < density
    eligible.flat[rng.integers(0, eligible.size)] = True

    actual_generator = np.random.default_rng(7)
    expected_generator = np.random.default_rng(7)
    actual = A.GuidedCoarseDropout._sample_centers_uniform(eligible, num_holes, actual_generator)
    expected = _sample_centers_with_full_coordinate_vectors(eligible, num_holes, expected_generator)

    assert actual.dtype == np.int32
    np.testing.assert_array_equal(actual, expected)
    assert actual_generator.integers(0, 2**32) == expected_generator.integers(0, 2**32)  # identical stream consumption


def _fill_mask_with_grayscale_full_image(img: np.ndarray, dropout_mask: np.ndarray) -> np.ndarray:
    """Oracle: the previous implementation, which converted the whole image before masking."""
    img = img.copy()
    dropout_mask = dropout_mask.astype(bool, copy=False)
    num_channels = img.shape[-1]
    if num_channels == 1:
        return img
    grayscale = fdropout.grayscale_to_multichannel(fdropout.to_gray_average(img), num_channels)
    img[dropout_mask] = grayscale[dropout_mask]
    return img


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float16])
@pytest.mark.parametrize("shape", [(40, 50, 1), (40, 50, 2), (40, 50, 3), (30, 30, 5), (1, 1, 3)])
@pytest.mark.parametrize("coverage", [0.0, 0.05, 0.5, 1.0])
def test_fill_mask_with_grayscale_matches_the_full_image_oracle(
    dtype: type, shape: tuple[int, int, int], coverage: float
) -> None:
    rng = np.random.default_rng(0)
    img = (
        (rng.random(shape) * 255).astype(np.uint8)
        if dtype is np.uint8
        else rng.random(shape, dtype=np.float32).astype(dtype)
    )
    mask = rng.random(shape[:2]) < coverage if coverage < 1 else np.ones(shape[:2], dtype=bool)
    before = img.copy()

    result = fdropout.fill_mask_with_grayscale(img, mask)

    np.testing.assert_array_equal(result, _fill_mask_with_grayscale_full_image(img, mask))
    np.testing.assert_array_equal(img, before)
    assert result.dtype == img.dtype
    assert not np.shares_memory(result, img)


def _cutout_on_volume_inpaint_via_list(volume: np.ndarray, holes: np.ndarray, fill: str) -> np.ndarray:
    """Oracle: the previous implementation, which copied the volume and stacked a Python list of slices."""
    volume = volume.copy()
    return np.array([fdropout.apply_inpainting(img, holes, fill) for img in volume]).reshape(volume.shape)


@pytest.mark.parametrize("fill", ["inpaint_telea", "inpaint_ns"])
@pytest.mark.parametrize("shape", [(3, 40, 50, 3), (4, 32, 32, 1), (2, 64, 48, 3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float16])
def test_cutout_on_volume_inpaint_matches_the_list_oracle_and_keeps_the_input(
    fill: str, shape: tuple[int, ...], dtype: type
) -> None:
    rng = np.random.default_rng(0)
    if dtype is np.uint8:
        volume = rng.integers(0, 256, shape, dtype=np.uint8)
    else:
        volume = rng.random(shape, dtype=np.float32).astype(dtype)
    holes = np.array([[4, 4, 20, 20], [25, 10, 40, 30]], dtype=np.int32)
    before = volume.copy()

    result = fdropout.cutout_on_volume(volume, holes, fill, np.random.default_rng(0))

    np.testing.assert_array_equal(result, _cutout_on_volume_inpaint_via_list(volume, holes, fill))
    np.testing.assert_array_equal(volume, before)
    assert result.shape == volume.shape
    assert result.dtype == volume.dtype
    assert not np.shares_memory(result, volume)
