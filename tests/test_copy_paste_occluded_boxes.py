"""CopyAndPaste boxes follow the masks of partly occluded instances (#856)."""

from typing import Any

import numpy as np
import pytest

import albumentations as A

_SHAPE = (100, 100)
# Spanning the full height, placed at a random column: always covers columns 30..70.
_DONOR = {
    "image": np.full((100, 70, 3), 9, np.uint8),
    "mask": np.ones((100, 70), np.uint8),
    "bbox_labels": {"labels": 9},
}


def _masks(boxes: list[list[int]], dtype: type = np.uint8, channels: int | None = None) -> np.ndarray:
    masks = np.zeros((len(boxes), *_SHAPE), dtype)
    for mask, (x_min, y_min, x_max, y_max) in zip(masks, boxes, strict=True):
        mask[y_min:y_max, x_min:x_max] = 1
    return masks if channels is None else np.repeat(masks[..., np.newaxis], channels, axis=-1)


def _mask_box(mask: np.ndarray) -> list[int]:
    rows, columns = np.nonzero(mask if mask.ndim == 2 else mask.any(axis=-1))
    return [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]


def _pipeline(**kwargs: Any) -> A.Compose:
    return A.Compose(
        [A.CopyAndPaste(p=1, **kwargs)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=137,
    )


@pytest.mark.parametrize(("dtype", "channels"), [(np.uint8, None), (bool, None), (np.float32, None), (np.uint8, 3)])
def test_partly_occluded_boxes_follow_their_masks(dtype: type, channels: int | None) -> None:
    # Occluded on the right, occluded on the left, and out of the paste's reach with a loose box.
    shapes = [[0, 10, 40, 50], [60, 20, 100, 60], [0, 0, 1, 5]]
    boxes = np.array([shapes[0], shapes[1], [0, 0, 7, 8]], np.float32)

    out = _pipeline()(
        image=np.zeros((*_SHAPE, 3), np.uint8),
        masks=_masks(shapes, dtype, channels),
        bboxes=boxes,
        labels=[1, 2, 3],
        copy_paste_metadata=[_DONOR],
    )

    assert out["labels"] == [1, 2, 3, 9]
    for index in range(2):
        assert _mask_box(out["masks"][index]) != shapes[index]
        np.testing.assert_allclose(out["bboxes"][index], _mask_box(out["masks"][index]), atol=1e-4)
    np.testing.assert_array_equal(out["bboxes"][2], boxes[2])


def test_dropped_instance_does_not_shift_recomputed_boxes() -> None:
    shapes = [[45, 10, 55, 20], [0, 10, 40, 50]]
    out = _pipeline()(
        image=np.zeros((*_SHAPE, 3), np.uint8),
        masks=_masks(shapes),
        bboxes=np.array(shapes, np.float32),
        labels=[1, 2],
        copy_paste_metadata=[_DONOR],
    )

    assert out["labels"] == [2, 9]
    np.testing.assert_allclose(out["bboxes"][0], _mask_box(out["masks"][0]), atol=1e-4)
    assert out["bboxes"][0].tolist() != shapes[1]


def test_instance_binding_boxes_follow_masks_after_rows_were_filtered() -> None:
    shapes = [[0, 0, 4, 4], [5, 10, 40, 50]]
    transform = A.Compose(
        [A.Crop(x_min=5, y_min=0, x_max=100, y_max=100), A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=["masks", "bboxes", "keypoints"],
        seed=137,
    )
    instances = [
        {"mask": mask, "bbox": np.array(box, np.float32), "keypoints": np.array([[box[2] - 1, box[3] - 1]], np.float32)}
        for mask, box in zip(_masks(shapes), shapes, strict=True)
    ]
    donor = {"image": np.full((100, 70, 3), 9, np.uint8), "mask": np.ones((100, 70), np.uint8)}

    out = transform(image=np.zeros((*_SHAPE, 3), np.uint8), instances=instances, copy_paste_metadata=[donor])

    survivor = out["instances"][0]
    np.testing.assert_allclose(survivor["bbox"], _mask_box(survivor["mask"]), atol=1e-4)
    assert survivor["bbox"].tolist() != [0, 10, 35, 50]
    # Occlusion neither moves nor removes the keypoints of a surviving instance.
    np.testing.assert_allclose(survivor["keypoints"], [[34, 49]])


def test_fully_occluded_instance_kept_by_zero_visibility_keeps_its_box() -> None:
    shapes = [[45, 10, 55, 20]]
    out = _pipeline(min_visibility_after_paste=0.0)(
        image=np.zeros((*_SHAPE, 3), np.uint8),
        masks=_masks(shapes),
        bboxes=np.array(shapes, np.float32),
        labels=[1],
        copy_paste_metadata=[_DONOR],
    )

    assert not out["masks"][0].any()
    np.testing.assert_array_equal(out["bboxes"][0], shapes[0])


@pytest.mark.parametrize("box_count", [1, 3])
def test_boxes_without_one_mask_each_are_kept(box_count: int) -> None:
    # Without instance binding, rows are matched by position only when the counts agree.
    boxes = np.array([[0, 10, 40, 50], [1, 1, 5, 5], [2, 2, 6, 6]], np.float32)[:box_count]
    out = _pipeline()(
        image=np.zeros((*_SHAPE, 3), np.uint8),
        masks=_masks([[0, 10, 40, 50], [0, 0, 1, 5]]),
        bboxes=boxes,
        labels=list(range(box_count)),
        copy_paste_metadata=[_DONOR],
    )

    np.testing.assert_array_equal(out["bboxes"][0], boxes[0])


@pytest.mark.parametrize("with_primary_boxes", [True, False], ids=["with-bboxes", "alias-only"])
def test_bbox_alias_is_not_refitted_to_the_primary_masks(with_primary_boxes: bool) -> None:
    shapes = [[0, 10, 40, 50]]
    pipeline = A.Compose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        additional_targets={"other_bboxes": "bboxes"},
        seed=137,
    )
    other = np.array([[90, 0, 95, 5]], np.float32)
    data = {
        "image": np.zeros((*_SHAPE, 3), np.uint8),
        "masks": _masks(shapes),
        "other_bboxes": other,
        "copy_paste_metadata": [_DONOR],
    }
    if with_primary_boxes:
        data["bboxes"] = np.array(shapes, np.float32)

    out = pipeline(**data)

    np.testing.assert_array_equal(out["other_bboxes"][0], other[0])
    if with_primary_boxes:
        np.testing.assert_allclose(out["bboxes"][0], _mask_box(out["masks"][0]), atol=1e-4)


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, bool])
@pytest.mark.parametrize("region_kind", ["empty", "full", "corner", "scattered", "single_pixel"])
def test_zero_out_paste_region_matches_a_full_frame_multiply(region_kind: str, dtype: type, channels: int) -> None:
    height, width = 37, 53
    rng = np.random.default_rng(2)
    region = np.zeros((height, width), dtype=bool)
    if region_kind == "full":
        region[:] = True
    elif region_kind == "corner":
        region[30:, 40:] = True
    elif region_kind == "scattered":
        region[3, 4] = region[33, 50] = region[10:12, 20:22] = True
    elif region_kind == "single_pixel":
        region[36, 52] = True
    surviving = rng.integers(0, 2, (4, height, width, channels)).astype(dtype)
    expected = surviving * ~region[..., np.newaxis]

    A.CopyAndPaste._zero_out_paste_region(surviving, region)

    np.testing.assert_array_equal(surviving, expected.astype(dtype))
