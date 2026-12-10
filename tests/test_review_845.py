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


def _packed_pipeline(binding: str) -> A.Compose:
    return A.Compose(
        [A.CopyAndPaste(p=0), A.ToTensorV2(transpose_mask=True)],
        instance_binding=[binding, "bboxes"],
        bbox_params=_PASCAL,
    )


def test_rebuilt_pipeline_keeps_the_requested_mask_binding() -> None:
    rebuilt = _packed_pipeline("mask") + A.NoOp()
    instance = {"mask": np.ones((8, 8), np.uint8), "bbox": np.array([0, 0, 4, 4], np.float32)}

    result = rebuilt(image=np.zeros((8, 8, 3), np.uint8), instances=[instance])["instances"]

    assert tuple(result[0]["mask"].shape) == (8, 8)
    assert A.to_dict(rebuilt)["transform"]["instance_binding"] == ["bboxes", "mask"]


@pytest.mark.parametrize(("binding", "shape"), [("mask", (4, 1)), ("masks", (1, 4, 1))])
def test_one_column_instance_mask_keeps_its_width(binding: str, shape: tuple[int, ...]) -> None:
    instance = {"mask": np.ones((4, 1), np.uint8), "bbox": np.array([0, 0, 1, 4], np.float32)}

    result = _packed_pipeline(binding)(image=np.zeros((4, 1, 3), np.uint8), instances=[instance])["instances"]

    assert tuple(result[0]["mask"].shape) == shape


@pytest.mark.parametrize(("transpose_mask", "shape"), [(False, (1, 1)), (True, (1, 1, 1))])
def test_one_pixel_instance_mask_follows_transpose_mask(transpose_mask: bool, shape: tuple[int, ...]) -> None:
    pipeline = A.Compose(
        [A.NoOp(), A.ToTensorV2(transpose_mask=transpose_mask)],
        instance_binding=["masks", "bboxes"],
        bbox_params=_PASCAL,
    )
    instance = {"mask": np.ones((1, 1), np.uint8), "bbox": np.array([0, 0, 1, 1], np.float32)}

    result = pipeline(image=np.zeros((1, 1, 3), np.uint8), instances=[instance])["instances"]

    assert tuple(result[0]["mask"].shape) == shape


@pytest.mark.parametrize("size", [(4, 6), (1, 6), (6, 1)])
def test_unused_transposing_converter_does_not_change_the_instance_layout(size: tuple[int, int]) -> None:
    pipeline = A.Compose(
        [A.OneOf([A.ToTensorV2(p=1), A.ToTensorV2(transpose_mask=True, p=0)], p=1)],
        instance_binding=["masks", "bboxes"],
        bbox_params=_PASCAL,
    )
    height, width = size
    instance = {"mask": np.ones(size, np.uint8), "bbox": np.array([0, 0, width, height], np.float32)}

    result = pipeline(image=np.zeros((*size, 3), np.uint8), instances=[instance])["instances"]

    assert tuple(result[0]["mask"].shape) == size


def test_packed_mask_binding_reads_the_size_of_a_batch_without_image() -> None:
    pipeline = A.Compose(
        [A.CopyAndPaste(p=0), A.ToTensorV2(transpose_mask=True)],
        instance_binding=["mask", "bboxes"],
        bbox_params=_PASCAL,
    )
    instance = {"mask": np.ones((4, 6), np.uint8), "bbox": np.array([0, 0, 6, 4], np.float32)}

    result = pipeline(images=np.zeros((2, 4, 6, 3), np.uint8), instances=[instance])["instances"]

    assert tuple(result[0]["mask"].shape) == (4, 6)
