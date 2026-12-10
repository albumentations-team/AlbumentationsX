"""Tuple labels come back as tuples, not flattened into their items."""

import numpy as np
import pytest

import albumentations as A


@pytest.mark.parametrize("labels", [[(0, 1)], [(0, 1), (2, 3)], [("eye", "left"), ("eye", "right")]], ids=repr)
def test_tuple_labels_survive_compose(labels: list[tuple[object, ...]]) -> None:
    pipeline = A.Compose(
        [A.NoOp()],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["names"]),
    )

    result = pipeline(
        image=np.zeros((9, 9, 3), np.uint8),
        bboxes=np.array([[1, 1, 5, 5]] * len(labels), np.float32),
        labels=labels,
        keypoints=np.array([[1, 1]] * len(labels), np.float32),
        names=labels,
    )

    assert result["labels"] == labels
    assert result["names"] == labels
