"""A sample a transform cannot handle must not stop training: the transform adapts it or passes it through."""

from __future__ import annotations

import warnings
from typing import Any

import cv2
import numpy as np
import pytest
import torch

import albumentations as A
from albumentations.augmentations.transforms3d import functional as f3d


def _image(shape: tuple[int, ...] = (32, 40, 3), dtype: type[np.generic] = np.uint8) -> np.ndarray:
    values = np.random.default_rng(137).integers(0, 200, shape)
    return (values / 255).astype(dtype) if np.issubdtype(dtype, np.floating) else values.astype(dtype)


def _rows(*rows: tuple[float, ...]) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


def _run(transform: A.BasicTransform, **data: Any) -> dict[str, Any]:
    return A.Compose([transform], seed=137, strict=True)(**data)


@pytest.mark.parametrize(
    ("transform", "image"),
    [
        (A.ToGray(p=1), _image((32, 40, 5))),
        (A.ToRGB(p=1), _image((32, 40, 4))),
        (A.ToSepia(p=1), _image((32, 40, 4))),
        (A.CLAHE(p=1), _image((32, 40, 4))),
        (A.ISONoise(p=1), _image((32, 40, 1))),
        (A.RandomFog(p=1), _image((32, 40, 4))),
        (A.RandomSunFlare(p=1), _image((32, 40, 1))),
        (A.PlanckianJitter(p=1), _image((32, 40, 4))),
        (A.AtmosphericFog(p=1), _image((32, 40, 3), np.uint16)),
        (A.GaussNoise(p=1), _image((32, 40, 3), np.uint16)),
        (A.HEStain(method="macenko", p=1), np.full((32, 40, 3), 255, dtype=np.uint8)),
    ],
    ids=lambda value: type(value).__name__,
)
def test_input_a_transform_cannot_process_is_returned_unchanged(transform: A.BasicTransform, image: np.ndarray) -> None:
    with pytest.warns(UserWarning, match="returned unchanged"):
        result = _run(transform, image=image)["image"]

    np.testing.assert_array_equal(result, image, strict=True)


@pytest.mark.parametrize("target", ["image", "images", "volume", "volumes"])
def test_normalize_repeats_too_few_statistics_cyclically(target: str) -> None:
    shape = {"image": (4, 5, 5), "images": (2, 4, 5, 5), "volume": (2, 4, 5, 5), "volumes": (2, 2, 4, 5, 5)}[target]
    data = _image(shape)
    mean, std = (0.1, 0.2, 0.3), (0.5, 0.6, 0.7)

    with pytest.warns(UserWarning, match="Normalize.*3 values for 5 channels"):
        result = _run(A.Normalize(mean=mean, std=std, p=1), **{target: data})[target]

    expected = (data / 255 - np.resize(mean, 5)) / np.resize(std, 5)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("mean", "std"), [((0.1, 0.2), (0.5, 0.6, 0.7)), ((), (0.5,)), ((0.1,), ())])
def test_normalize_checks_statistics_at_construction(mean: tuple[float, ...], std: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="mean"):
        A.Normalize(mean=mean, std=std)


def test_grid_elastic_deform_accepts_any_channel_count() -> None:
    image = _image((32, 40, 5), np.float32)

    result = _run(A.GridElasticDeform(num_grid_xy=(3, 3), magnitude=4, p=1), image=image)["image"]

    assert result.shape == image.shape
    assert not np.array_equal(result, image)


@pytest.mark.parametrize(
    ("transform", "extra"),
    [
        (A.AtLeastOneBBoxRandomCrop(height=48, width=64, p=1), {}),
        (A.CropNonEmptyMaskIfExists(height=48, width=64, p=1), {"mask": np.eye(32, 40, dtype=np.uint8)}),
        (A.Crop(x_max=64, y_max=48, p=1), {}),
    ],
    ids=lambda value: type(value).__name__,
)
def test_crop_larger_than_the_image_pads_it(transform: A.BasicTransform, extra: dict[str, Any]) -> None:
    pipeline = A.Compose([transform], bbox_params=A.BboxParams(coord_format="pascal_voc"), seed=137)

    result = pipeline(image=_image(), bboxes=_rows((2, 3, 12, 13)), **extra)

    assert result["image"].shape == (48, 64, 3)
    assert len(result["bboxes"]) == 1


def test_random_crop_3d_pads_a_smaller_volume() -> None:
    result = _run(A.RandomCrop3D(size=(4, 40, 48), p=1), volume=_image((3, 32, 40, 1)))["volume"]

    assert result.shape == (4, 40, 48, 1)


@pytest.mark.parametrize("box", [(10, 10, 10, 20), (30, 20, 5, 8)])
def test_random_crop_near_degenerate_box_returns_a_crop(box: tuple[int, int, int, int]) -> None:
    transform = A.RandomCropNearBBox(max_part_shift=(0, 0), p=1)

    result = _run(transform, image=_image(), cropping_bbox=box)["image"]

    assert 0 < result.shape[0] <= 32
    assert 0 < result.shape[1] <= 40


def test_random_crop_near_box_outside_the_image_keeps_the_image() -> None:
    image = _image()

    with pytest.warns(UserWarning, match="does not overlap"):
        result = _run(A.RandomCropNearBBox(p=1), image=image, cropping_bbox=(100, 100, 120, 120))["image"]

    np.testing.assert_array_equal(result, image, strict=True)


def test_dropout_fill_is_repeated_to_the_channel_count() -> None:
    transform = A.CoarseDropout(
        num_holes_range=(1, 1), hole_height_range=(32, 32), hole_width_range=(40, 40), fill=(1, 2, 3), p=1
    )

    with pytest.warns(UserWarning, match="3 values for 5 channels"):
        result = _run(transform, image=_image((32, 40, 5)))["image"]

    np.testing.assert_array_equal(result, np.broadcast_to(np.array([1, 2, 3, 1, 2], np.uint8), (32, 40, 5)))


@pytest.mark.parametrize("fill", ["inpaint_telea", "inpaint_ns"])
def test_dropout_inpaints_any_channel_count(fill: str) -> None:
    image = _image((32, 40, 5))

    result = _run(A.CoarseDropout(fill=fill, p=1), image=image)["image"]

    assert result.shape == image.shape


def test_grid_dropout_clamps_unit_size_to_the_image() -> None:
    with pytest.warns(UserWarning, match="unit_size_range"):
        result = _run(A.GridDropout(unit_size_range=(50, 60), p=1), image=_image())["image"]

    assert result.shape == (32, 40, 3)


@pytest.mark.parametrize("transform_class", [A.HistogramMatching, A.FDA, A.PixelDistributionAdaptation])
def test_domain_adaptation_without_a_reference_keeps_the_image(transform_class: type[A.BasicTransform]) -> None:
    image = _image()
    transform = transform_class(metadata_key="reference", p=1)

    with pytest.warns(UserWarning, match="returned unchanged"):
        result = _run(transform, image=image, reference=[])["image"]

    np.testing.assert_array_equal(result, image, strict=True)


@pytest.mark.parametrize("bbox", [(0.5, 0.5, 1.5, 0.9), (0.9, 0.1, 0.2, 0.5), (0.5, 0.5, 0.5, 0.9)])
def test_overlay_skips_an_unusable_bbox(bbox: tuple[float, ...]) -> None:
    image = _image()

    with pytest.warns(UserWarning, match="OverlayElements"):
        result = _run(A.OverlayElements(p=1), image=image, overlay_metadata=[{"image": _image(), "bbox": bbox}])

    np.testing.assert_array_equal(result["image"], image, strict=True)


@pytest.mark.parametrize(
    "labels",
    [{}, {"bbox_labels": {"classes": 1}}, {"bbox_labels": {"classes": 1}, "keypoint_labels": {"parts": [1, 2]}}],
    ids=["no-labels", "no-keypoint-labels", "wrong-keypoint-count"],
)
def test_copy_and_paste_skips_a_donor_with_unusable_labels(labels: dict[str, Any]) -> None:
    pipeline = A.Compose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["classes"]),
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["parts"]),
        seed=137,
    )
    image = _image()
    donor = {"image": _image(), "bbox": (1, 2, 9, 10), "keypoints": _rows((3, 4)), **labels}

    with pytest.warns(UserWarning, match="CopyAndPaste skipped a donor"):
        result = pipeline(
            image=image,
            bboxes=_rows((2, 3, 12, 13)),
            classes=[7],
            keypoints=_rows((5, 6)),
            parts=[8],
            copy_paste_metadata=[donor],
        )

    np.testing.assert_array_equal(result["image"], image, strict=True)
    assert list(result["classes"]) == [7]
    assert list(result["parts"]) == [8]


@pytest.mark.parametrize("labels", [{}, {"classes": [1, 2]}], ids=["missing", "wrong-count"])
def test_mosaic_skips_a_donor_with_unusable_labels(labels: dict[str, Any]) -> None:
    data = {"image": _image(), "bboxes": _rows((2, 3, 12, 13)), "classes": [7]}
    donor = {"image": _image(), "bboxes": _rows((1, 2, 9, 10)), **labels}
    transform, without_donor = (
        A.Compose(
            [A.Mosaic(cell_shape=(32, 40), target_size=(32, 40), p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["classes"]),
            seed=137,
        )
        for _ in range(2)
    )

    with pytest.warns(UserWarning, match="Mosaic skipped a donor"):
        result = transform(**data, mosaic_metadata=[donor])

    expected = without_donor(**data, mosaic_metadata=[])
    np.testing.assert_array_equal(result["image"], expected["image"], strict=True)
    assert list(result["classes"]) == list(expected["classes"])


@pytest.mark.parametrize("target", ["volume", "volumes"])
@pytest.mark.parametrize(
    "transform",
    [
        A.AtLeastOneBBoxRandomCrop(height=48, width=64, p=1),
        A.CropNonEmptyMaskIfExists(height=48, width=64, p=1),
        A.RandomCrop(height=48, width=64, pad_if_needed=True, p=1),
    ],
    ids=lambda value: type(value).__name__,
)
def test_crop_larger_than_a_volume_pads_every_slice(transform: A.BasicTransform, target: str) -> None:
    shape = (2, 32, 40, 1) if target == "volume" else (2, 2, 32, 40, 1)

    result = _run(transform, **{target: _image(shape)})[target]

    assert result.shape == (*shape[:-3], 48, 64, 1)


def test_crop_non_empty_mask_ignores_a_mask_without_pixels() -> None:
    image = _image()

    result = _run(A.CropNonEmptyMaskIfExists(height=16, width=20, p=1), image=image, mask=np.zeros((0, 0, 1), np.uint8))

    assert result["image"].shape == (16, 20, 3)
    assert result["mask"].shape == (0, 0, 1)
    assert any(
        np.array_equal(result["image"], image[top : top + 16, left : left + 20])
        for top in range(17)
        for left in range(21)
    )


@pytest.mark.parametrize("transform_class", [A.LongestMaxSize, A.SmallestMaxSize])
def test_max_size_without_any_side_is_rejected_at_construction(transform_class: type[A.BasicTransform]) -> None:
    with pytest.raises(ValueError, match="max_size_hw"):
        transform_class(max_size=None, max_size_hw=(None, None))


def test_copy_and_paste_keeps_a_donor_with_no_keypoints() -> None:
    pipeline = A.Compose(
        [A.CopyAndPaste(p=1)], keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["parts"]), seed=137
    )
    image = _image()
    mask = np.zeros((32, 40), np.uint8)
    mask[4:12, 4:12] = 1
    donor = {"image": np.zeros_like(image), "mask": mask, "keypoints": [], "keypoint_labels": {"parts": []}}

    result = pipeline(image=image, keypoints=_rows((5, 6)), parts=[8], copy_paste_metadata=[donor])

    assert not np.array_equal(result["image"], image)
    assert len(result["keypoints"]) == len(result["parts"])


def test_mosaic_repeats_a_short_fill_in_the_padded_cell() -> None:
    transform = A.Mosaic(grid_yx=(1, 1), cell_shape=(8, 8), target_size=(8, 8), fit_mode="contain", fill=(1, 2), p=1)

    with pytest.warns(UserWarning, match="Mosaic fill has 2 values for 3 channels"):
        result = _run(transform, image=_image((4, 8, 3)), mosaic_metadata=[])["image"]

    np.testing.assert_array_equal(result[0], np.broadcast_to(np.array([1, 2, 1], np.uint8), (8, 3)))


def test_temporal_subsample_keeps_empty_bound_annotations_empty() -> None:
    pipeline = A.Compose([A.UniformTemporalSubsample(num_frames=2)], frame_binding=["images", "masks"])

    result = pipeline(images=np.empty((0, 5, 6, 3), np.uint8), masks=np.empty((0, 5, 6), np.uint8))

    assert len(result["images"]) == 0
    assert len(result["masks"]) == 0


def test_rgb_shift_warns_for_an_unsupported_dtype() -> None:
    image = _image(dtype=np.uint16)

    with pytest.warns(UserWarning, match="RGBShift"):
        result = _run(A.RGBShift(p=1), image=image)["image"]

    np.testing.assert_array_equal(result, image, strict=True)


@pytest.mark.parametrize(
    "transform",
    [
        A.RandomCrop(16, 20, p=1),
        A.Resize(16, 20, p=1),
        A.Rotate(p=1),
        A.ElasticTransform(p=1),
        A.PadIfNeeded(64, 64, p=1),
    ],
    ids=lambda value: type(value).__name__,
)
@pytest.mark.parametrize("shape", [(0, 0), (0, 0, 1), (0, 40, 1)])
def test_mask_without_pixels_is_passed_through(transform: A.BasicTransform, shape: tuple[int, ...]) -> None:
    mask = np.zeros(shape, np.uint8)

    result = _run(transform, image=_image(), mask=mask)

    np.testing.assert_array_equal(result["mask"], mask, strict=True)


def test_mask3d_without_pixels_is_passed_through() -> None:
    mask3d = np.zeros((4, 0, 0, 1), np.uint8)

    result = _run(A.RandomCrop3D(size=(2, 16, 20), p=1), volume=_image((4, 32, 40, 1)), mask3d=mask3d)

    np.testing.assert_array_equal(result["mask3d"], mask3d, strict=True)


def test_tensor_conversion_still_converts_a_mask_without_pixels() -> None:
    result = _run(A.ToTensorV2(p=1), image=_image(), mask=np.zeros((0, 0, 1), np.uint8))

    assert isinstance(result["mask"], torch.Tensor)


@pytest.mark.parametrize("box", [(20, 10, 21, 11), (20.5, 10.5, 20.75, 10.75), (0, 0, 1, 1), (39, 31, 40, 32)])
def test_fully_eroded_crop_always_overlaps_the_box(box: tuple[float, ...]) -> None:
    pipeline = A.Compose(
        [A.AtLeastOneBBoxRandomCrop(height=8, width=10, erosion_factor=1.0, p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        seed=137,
    )

    for _ in range(300):
        assert len(pipeline(image=_image(), bboxes=_rows(box))["bboxes"]) == 1


@pytest.mark.parametrize(
    "transform",
    [
        A.Pad(padding=8, fill=(101, 102), fill_mask=(103, 104), p=1),
        A.RandomCrop(48, 48, pad_if_needed=True, fill=(101, 102), fill_mask=(103, 104), p=1),
        A.LetterBox(size=(48, 48), interpolation=cv2.INTER_NEAREST, fill=(101, 102), fill_mask=(103, 104), p=1),
        A.Affine(translate_px=(16, 16), interpolation=cv2.INTER_NEAREST, fill=(101, 102), fill_mask=(103, 104), p=1),
        A.Rotate(angle_range=(45, 45), interpolation=cv2.INTER_NEAREST, fill=(101, 102), fill_mask=(103, 104), p=1),
        A.Perspective(
            scale=(0.3, 0.3),
            fit_output=True,
            interpolation=cv2.INTER_NEAREST,
            fill=(101, 102),
            fill_mask=(103, 104),
            p=1,
        ),
        A.GridDistortion(
            distort_range=(0.4, 0.4),
            normalized=False,
            border_mode=0,
            interpolation=cv2.INTER_NEAREST,
            fill=(101, 102),
            fill_mask=(103, 104),
            p=1,
        ),
    ],
    ids=lambda value: type(value).__name__,
)
@pytest.mark.parametrize("channels", [1, 4, 5])
def test_short_fill_is_repeated_cyclically_for_every_channel_count(
    transform: A.BasicTransform,
    channels: int,
) -> None:
    image = np.full((32, 40, channels), 7, np.uint8)
    targets = {"image": image, "images": np.stack([image] * 2), "mask": image.copy(), "masks": np.stack([image] * 2)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = A.Compose([transform], seed=137)(**targets)
    # The two-value fill is short only above two channels; one channel drops the extra value silently.
    assert any("repeated cyclically" in str(warning.message) for warning in caught) == (channels > 2)

    for key, fill in (("image", (101, 102)), ("images", (101, 102)), ("mask", (103, 104)), ("masks", (103, 104))):
        pixels = result[key].reshape(-1, channels)
        filled = np.unique(pixels[(pixels != 7).any(axis=1)], axis=0)
        np.testing.assert_array_equal(filled, [np.resize(fill, channels)], err_msg=key)


@pytest.mark.parametrize(
    "transform",
    [
        A.PadIfNeeded3D(min_zyx=(6, 48, 48), fill=(101, 102), fill_mask=(103, 104), p=1),
        A.Affine3D(
            translate_percent_range={"x": (0.5, 0.5), "y": (0, 0), "z": (0, 0)},
            interpolation=cv2.INTER_NEAREST,
            fill=(101, 102),
            fill_mask=(103, 104),
            p=1,
        ),
        A.CoarseDropout3D(fill=(101, 102), fill_mask=(103, 104), p=1),
    ],
    ids=lambda value: type(value).__name__,
)
def test_short_fill_is_repeated_cyclically_for_volumes(transform: A.BasicTransform) -> None:
    volume = np.full((4, 32, 40, 5), 7, np.uint8)

    with pytest.warns(UserWarning, match="repeated cyclically"):
        result = _run(transform, volume=volume, mask3d=volume.copy())

    for key, fill in (("volume", (101, 102)), ("mask3d", (103, 104))):
        pixels = result[key].reshape(-1, 5)
        filled = np.unique(pixels[(pixels != 7).any(axis=1)], axis=0)
        np.testing.assert_array_equal(filled, [np.resize(fill, 5)], err_msg=key)


@pytest.mark.parametrize(
    ("transform", "plane"),
    [
        (A.Resize3D(size=(2, 16, 20), p=1), (16, 20)),
        (A.RandomResizedCrop3D(size=(2, 16, 20), p=1), (16, 20)),
        (A.Affine3D(rotate_range={"x": (10, 10), "y": (0, 0), "z": (0, 0)}, p=1), (32, 40)),
        (A.ElasticTransform3D(p=1), (32, 40)),
    ],
    ids=lambda value: type(value).__name__,
)
def test_mask3d_without_slices_keeps_no_slices(transform: A.BasicTransform, plane: tuple[int, int]) -> None:
    result = _run(
        transform,
        volume=_image((4, 32, 40, 1)),
        mask3d=np.zeros((0, 32, 40, 1), np.uint8),
        masks3d=np.zeros((2, 0, 32, 40, 1), np.uint8),
    )

    assert result["mask3d"].shape == (0, *plane, 1)
    assert result["masks3d"].shape == (2, 0, *plane, 1)


def test_crop_beyond_the_image_keeps_the_requested_region() -> None:
    image = _image()

    result = _run(A.Crop(x_min=20, y_min=10, x_max=60, y_max=42, p=1), image=image)["image"]

    np.testing.assert_array_equal(result[:22, :20], image[10:, 20:])
    assert not result[22:].any()
    assert not result[:, 20:].any()


def test_mosaic_accepts_an_empty_fill_for_targets_with_different_channels() -> None:
    pipeline = A.Compose(
        [A.Mosaic(grid_yx=(1, 1), cell_shape=(8, 8), target_size=(8, 8), fill=(), p=1)],
        additional_targets={"gray": "image"},
        seed=137,
    )

    with pytest.warns(UserWarning, match="its first value is used"):
        result = pipeline(image=_image((8, 8, 3)), gray=_image((8, 8, 1)), mosaic_metadata=[])

    assert result["image"].shape == (8, 8, 3)


def test_mosaic_instance_fill_follows_the_donor_stack_when_the_primary_one_is_empty() -> None:
    transform = A.Mosaic(
        grid_yx=(1, 2),
        cell_shape=(4, 4),
        target_size=(4, 8),
        fit_mode="cover",
        fill_mask=(1, 2, 3),
        p=1,
    )
    donor = {"image": _image((4, 4, 3)), "masks": np.zeros((1, 4, 4, 3), np.uint8)}

    result = _run(transform, image=_image((4, 4, 3)), masks=np.zeros((0, 4, 4, 1), np.uint8), mosaic_metadata=[donor])

    assert np.unique(result["masks"][0].reshape(-1, 3), axis=0).tolist() == [[0, 0, 0], [1, 2, 3]]


def test_rgb_shift_records_the_shifts_of_the_first_supported_target() -> None:
    pipeline = A.Compose(
        [A.RGBShift(p=1)],
        additional_targets={"other": "image"},
        save_applied_params=True,
        seed=137,
    )

    with pytest.warns(UserWarning, match="RGBShift"):
        result = pipeline(image=_image(dtype=np.uint16), other=_image())

    shifts = result["applied_transforms"][0][1]
    assert isinstance(shifts["r_shift_range"], float)


@pytest.mark.parametrize(
    "transform",
    [
        A.Pad(padding=2, fill=(0.4, 1.6, 254.6, -0.3, 127.5), p=1),
        A.RandomCrop(8, 8, pad_if_needed=True, fill=(0.4, 1.6, 254.6, -0.3, 127.5), p=1),
    ],
    ids=lambda value: type(value).__name__,
)
def test_batch_padding_rounds_a_fractional_fill_like_image_padding(transform: A.BasicTransform) -> None:
    image = _image((4, 4, 5))

    result = A.Compose([transform], seed=137)(image=image, images=np.stack([image]))

    np.testing.assert_array_equal(result["images"][0], result["image"], strict=True)


def test_cutout3d_fills_a_volume_without_a_channel_axis() -> None:
    result = f3d.cutout3d(np.zeros((2, 3, 6), np.uint8), np.array([[0, 0, 1, 1, 2, 3]]), (7,))

    assert result.sum() == 7 * 4


@pytest.mark.parametrize(
    ("target", "shape", "expected"),
    [("mask3d", (1, 0, 8, 9), (1, 0, 9, 8)), ("mask", (1, 8, 0), (1, 8, 0))],
)
def test_tensor_mask_is_passed_through_only_for_an_empty_plane(
    target: str,
    shape: tuple[int, ...],
    expected: tuple[int, ...],
) -> None:
    result = A.Transpose(p=1)(**{target: torch.empty(shape, dtype=torch.uint8)})

    assert tuple(result[target].shape) == expected


@pytest.mark.parametrize("shape", [(8, 0), (0, 8)])
def test_frame_mask_without_pixels_is_passed_through(shape: tuple[int, int]) -> None:
    pipeline = A.Compose([A.Transpose(p=1)], frame_binding=["images", "frame_annotations"])

    result = pipeline(
        images=np.zeros((1, 8, 9, 3), np.uint8),
        frame_annotations=[{"mask": np.zeros(shape, np.uint8)}],
    )

    assert result["frame_annotations"][0]["mask"].shape == shape


@pytest.mark.parametrize(
    ("transform", "plane"),
    [(A.Affine(rotate=(10, 10), p=1), (0, 40)), (A.SafeRotate(p=1), (32, 40))],
    ids=["affine-samples-per-raster", "safe-rotate"],
)
def test_warped_mask_stack_without_pixels_stays_background(
    transform: A.BasicTransform,
    plane: tuple[int, int],
) -> None:
    result = _run(transform, image=_image(), masks=np.zeros((2, 0, 40, 1), np.uint8))["masks"]

    assert result.shape == (2, *plane, 1)
    assert not result.any()


def test_mask3d_stack_with_an_empty_plane_is_passed_through() -> None:
    masks3d = np.zeros((2, 4, 0, 0, 1), np.uint8)

    result = _run(A.Resize3D(size=(2, 16, 20), p=1), volume=_image((4, 32, 40, 1)), masks3d=masks3d)

    np.testing.assert_array_equal(result["masks3d"], masks3d, strict=True)


def test_mosaic_instance_fill_ignores_a_semantic_mask_without_width() -> None:
    transform = A.Mosaic(grid_yx=(1, 2), cell_shape=(4, 4), target_size=(4, 8), fill_mask=(1, 2, 3), p=1)
    donor = {"image": _image((4, 4, 3)), "masks": np.zeros((1, 4, 4, 3), np.uint8)}

    result = _run(
        transform,
        image=_image((4, 4, 3)),
        mask=np.zeros((4, 0, 1), np.uint8),
        masks=np.zeros((0, 4, 4, 1), np.uint8),
        mosaic_metadata=[donor],
    )

    assert np.unique(result["masks"][0].reshape(-1, 3), axis=0).tolist() == [[0, 0, 0], [1, 2, 3]]


def test_volume_fill_keeps_a_large_integer_exact() -> None:
    large = 2**53 + 1

    result = f3d.pad_3d_with_params(np.zeros((1, 1, 1, 1), np.int64), (0, 0, 0, 0, 0, 1), (large,))

    assert result[0, 0, 1, 0] == large


def test_mosaic_passes_through_a_semantic_alias_without_pixels() -> None:
    pipeline = A.Compose(
        [A.Mosaic(grid_yx=(1, 2), cell_shape=(8, 8), target_size=(8, 16), p=1)],
        additional_targets={"aux": "mask"},
        seed=137,
    )
    aux = np.zeros((0, 8, 1), np.uint8)
    donor = {"image": _image((8, 8, 3)), "mask": np.ones((8, 8, 1), np.uint8)}

    result = pipeline(
        image=_image((8, 8, 3)),
        mask=np.ones((8, 8, 1), np.uint8),
        aux=aux,
        mosaic_metadata=[donor],
    )

    np.testing.assert_array_equal(result["aux"], aux, strict=True)
    assert result["mask"].shape == (8, 16, 1)


def test_temporal_subsample_selects_frame_masks_without_pixels() -> None:
    pipeline = A.Compose(
        [A.UniformTemporalSubsample(num_frames=5, p=1)],
        frame_binding=["images", "frame_annotations"],
    )

    result = pipeline(
        images=np.zeros((3, 8, 9, 3), np.uint8),
        frame_annotations=[{"mask": np.zeros((8, 0), np.uint8)} for _ in range(3)],
    )

    assert [frame["mask"].shape for frame in result["frame_annotations"]] == [(8, 0)] * 5


@pytest.mark.parametrize(
    "transform",
    [
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), p=1),
        A.PadIfNeeded(min_height=8, min_width=8, border_mode=cv2.BORDER_CONSTANT, fill=(1, 2, 3), p=1),
        A.Rotate(limit=(45, 45), border_mode=cv2.BORDER_CONSTANT, fill=(1, 2, 3), p=1),
        A.CoarseDropout(fill=(1, 2, 3), p=1),
        A.PixelDropout(dropout_prob=0.5, drop_value=(1, 2, 3), p=1),
    ],
    ids=lambda transform: type(transform).__name__,
)
def test_extra_per_channel_values_are_dropped_without_a_warning(transform: A.BasicTransform) -> None:
    pipeline = A.Compose([transform], seed=137)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = pipeline(image=np.zeros((4, 4, 1), np.uint8))

    assert result["image"].shape[-1] == 1
