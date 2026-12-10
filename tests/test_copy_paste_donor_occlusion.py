"""CopyAndPaste donors occlude the donors pasted before them (#893)."""

from typing import Any

import numpy as np
import pytest

import albumentations as A

_SHAPE = (100, 100)


def _donor(value: int, columns: slice, label: int, channel_value: int | None = None) -> dict[str, Any]:
    # The two corner pixels make every footprint span the target, so each donor is pasted at the origin.
    mask = np.zeros(_SHAPE, np.uint8)
    mask[:, columns] = 1
    mask[0, 0] = mask[-1, -1] = 1
    if channel_value is not None:
        mask = np.repeat(mask[..., np.newaxis], 2, axis=-1) * np.uint8(channel_value)
    return {
        "image": np.full((*_SHAPE, 3), value, np.uint8),
        "mask": mask,
        "bbox_labels": {"labels": label},
        "keypoints": np.array([[label, 50]], np.float32),
        "keypoint_labels": {"names": label},
    }


def _run(donors: list[dict[str, Any]], masks: np.ndarray | None = None, **kwargs: Any) -> dict[str, Any]:
    pipeline = A.Compose(
        [A.CopyAndPaste(p=1, **kwargs)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["names"]),
        seed=137,
    )
    data = {
        "image": np.zeros((*_SHAPE, 3), np.uint8),
        "bboxes": np.zeros((0, 4), np.float32),
        "labels": [],
        "keypoints": np.zeros((0, 2), np.float32),
        "names": [],
        "copy_paste_metadata": donors,
    }
    if masks is not None:
        data["masks"] = masks
    return pipeline(**data)


@pytest.mark.parametrize("channel_value", [None, 5])
def test_later_donor_cuts_the_mask_and_box_of_an_earlier_one(channel_value: int | None) -> None:
    channels = () if channel_value is None else (2,)
    first = _donor(10, slice(0, 100), 1, channel_value)
    second = _donor(20, slice(0, 60), 2, channel_value)

    out = _run([first, second], np.zeros((0, *_SHAPE, *channels), np.uint8))

    lower, upper = (mask if channel_value is None else mask[..., 0] for mask in out["masks"])
    assert not (lower & upper).any()
    assert set(np.unique(out["image"][lower > 0])) == {10}
    assert set(np.unique(out["image"][upper > 0])) == {20}
    assert set(np.unique(out["masks"])) == {0, channel_value or 1}
    np.testing.assert_allclose(out["bboxes"], [[60, 0, 100, 100], [0, 0, 100, 100]], atol=1e-4)
    assert out["labels"] == [1, 2]
    assert out["names"] == [1, 2]


@pytest.mark.parametrize("with_masks", [True, False], ids=["masks", "boxes-only"])
def test_donor_below_the_visibility_threshold_takes_its_annotations_with_it(with_masks: bool) -> None:
    donors = [_donor(10, slice(0, 100), 1), _donor(20, slice(0, 60), 2)]
    masks = np.zeros((0, *_SHAPE), np.uint8) if with_masks else None

    out = _run(donors, masks, min_visibility_after_paste=0.5)

    assert out["labels"] == [2]
    assert out["names"] == [2]
    np.testing.assert_allclose(out["keypoints"], [[2, 50]])
    assert len(out["bboxes"]) == 1
    if with_masks:
        assert len(out["masks"]) == 1
    # The hidden donor's visible pixels stay in the image, as those of a dropped primary instance do.
    assert 10 in out["image"]


def test_every_later_donor_counts_against_an_earlier_one() -> None:
    donors = [_donor(10, slice(0, 100), 1), _donor(20, slice(0, 30), 2), _donor(30, slice(70, 100), 3)]

    out = _run(donors, min_visibility_after_paste=0.5)

    assert out["labels"] == [2, 3]


def test_fully_hidden_donor_kept_by_zero_visibility_keeps_its_box() -> None:
    donors = [_donor(10, slice(20, 40), 1), _donor(20, slice(0, 100), 2)]

    out = _run(donors, np.zeros((0, *_SHAPE), np.uint8), min_visibility_after_paste=0.0)

    assert not out["masks"][0].any()
    np.testing.assert_allclose(out["bboxes"][0], [0, 0, 100, 100], atol=1e-4)
    assert out["labels"] == [1, 2]


@pytest.mark.parametrize(("threshold", "kept"), [(0.05, [1, 2]), (0.5, [2]), (0.0, [2])])
def test_instance_binding_instances_of_donors_follow_occlusion(threshold: float, kept: list[int]) -> None:
    pipeline = A.Compose(
        [A.CopyAndPaste(p=1, min_visibility_after_paste=threshold)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=["masks", "bboxes", "keypoints"],
        seed=137,
    )
    # At threshold 0.0 the second donor covers the first completely; binding drops empty instances.
    second_columns = slice(0, 100) if threshold == 0 else slice(0, 60)
    donors = [_donor(10, slice(0, 100), 1), _donor(20, second_columns, 2)]
    for donor in donors:
        del donor["bbox_labels"], donor["keypoint_labels"]

    out = pipeline(image=np.zeros((*_SHAPE, 3), np.uint8), instances=[], copy_paste_metadata=donors)

    assert [int(instance["keypoints"][0][0]) for instance in out["instances"]] == kept
    for instance in out["instances"]:
        rows, columns = np.nonzero(instance["mask"])
        np.testing.assert_allclose(
            instance["bbox"], [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1], atol=1e-4
        )
