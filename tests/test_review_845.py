import numpy as np
import pytest

import albumentations as A

_PASCAL = A.BboxParams(coord_format="pascal_voc")


def test_instance_binding_rejects_mask_together_with_masks_for_adding_transforms() -> None:
    with pytest.raises(ValueError, match="cannot contain both"):
        A.Compose([A.CopyAndPaste()], instance_binding=["mask", "masks", "bboxes"], bbox_params=_PASCAL)


@pytest.mark.parametrize("transpose_mask", [False, True])
def test_packed_mask_binding_keeps_hw_instance_masks_with_copy_and_paste(transpose_mask: bool) -> None:
    donor = {"image": np.full((8, 8, 3), 9, np.uint8), "mask": np.ones((8, 8), np.uint8)}
    pipeline = A.Compose(
        [A.CopyAndPaste(p=1), A.ToTensorV2(transpose_mask=transpose_mask)],
        instance_binding=["mask", "bboxes"],
        bbox_params=_PASCAL,
        seed=1,
    )

    instances = pipeline(
        image=np.zeros((64, 64, 3), np.uint8),
        instances=[{"mask": np.ones((64, 64), np.uint8), "bbox": np.array([0, 0, 32, 32], np.float32)}],
        copy_paste_metadata=[donor],
    )["instances"]

    assert [tuple(instance["mask"].shape) for instance in instances] == [(64, 64), (64, 64)]


@pytest.mark.parametrize("coord_format", ["albumentations", "pascal_voc"])
def test_float32_output_keeps_a_thin_box_positive(coord_format: str) -> None:
    box = np.array([[0.41, 0.4, 0.4101, 0.6]], np.float32)
    if coord_format == "pascal_voc":
        box = box * 100
    pipeline = A.Compose(
        [A.Affine(scale={"x": (0.0001, 0.0001), "y": (1, 1)}, keep_ratio=False, p=1)],
        bbox_params=A.BboxParams(coord_format),
    )

    result = pipeline(image=np.zeros((100, 100, 3), np.uint8), bboxes=box)["bboxes"]

    assert result.dtype == np.float32
    assert result[0, 2] > result[0, 0]
    assert result[0, 3] > result[0, 1]
