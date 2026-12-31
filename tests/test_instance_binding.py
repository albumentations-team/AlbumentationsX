from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import albumentations as A
from albumentations.core.bbox_utils import BboxProcessor
from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import SampledParams, TargetSet


def _make_image(height: int = 100, width: int = 100) -> np.ndarray:
    return np.random.default_rng(137).integers(0, 256, (height, width, 3), dtype=np.uint8)


def _make_mask(height: int = 100, width: int = 100, region: tuple[int, int, int, int] | None = None) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if region is not None:
        y1, y2, x1, x2 = region
        mask[y1:y2, x1:x2] = 1
    return mask


@pytest.mark.parametrize("check_each_transform", [True, False])
def test_instance_binding_filters_bboxes_once_per_root_call(
    monkeypatch: pytest.MonkeyPatch,
    check_each_transform: bool,
) -> None:
    """The root binding pass and processor postprocess share one final bbox filter."""
    calls = 0
    original_filter = BboxProcessor.filter_with_keep_mask

    def count_filter(
        processor: BboxProcessor,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal calls
        calls += 1
        return original_filter(processor, data, shape)

    monkeypatch.setattr(BboxProcessor, "filter_with_keep_mask", count_filter)
    transform = A.Compose(
        [A.NoOp(p=1.0)],
        bbox_params=A.BboxParams("pascal_voc", check_each_transform=check_each_transform),
        instance_binding=["masks", "bboxes"],
        telemetry=False,
    )

    result = transform(
        image=np.zeros((16, 16, 3), dtype=np.uint8),
        instances=[
            {
                "mask": np.ones((16, 16), dtype=np.uint8),
                "bbox": np.array([2, 2, 14, 14], dtype=np.float32),
            },
        ],
    )

    assert calls == 1
    assert len(result["instances"]) == 1


class TestInstanceBindingInit:
    def test_valid_binding(self) -> None:
        t = A.Compose(
            [A.HorizontalFlip(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
        )
        assert t._instance_binding == frozenset({"masks", "bboxes"})

    def test_binding_requires_at_least_two(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            A.Compose(
                [A.HorizontalFlip(p=1)],
                bbox_params=A.BboxParams(coord_format="pascal_voc"),
                instance_binding=["bboxes"],
            )

    def test_invalid_target_name(self) -> None:
        with pytest.raises(ValueError, match="Invalid instance_binding"):
            A.Compose(
                [A.HorizontalFlip(p=1)],
                instance_binding=["masks", "invalid_target"],
            )

    def test_mask_and_masks_mutually_exclusive(self) -> None:
        with pytest.raises(ValueError, match="both 'mask' and 'masks'"):
            A.Compose(
                [A.HorizontalFlip(p=1)],
                bbox_params=A.BboxParams(coord_format="pascal_voc"),
                instance_binding=["mask", "masks", "bboxes"],
            )

    def test_bboxes_requires_bbox_params(self) -> None:
        with pytest.raises(ValueError, match="bbox_params must be set"):
            A.Compose(
                [A.HorizontalFlip(p=1)],
                instance_binding=["masks", "bboxes"],
            )

    def test_keypoints_requires_keypoint_params(self) -> None:
        with pytest.raises(ValueError, match="keypoint_params must be set"):
            A.Compose(
                [A.HorizontalFlip(p=1)],
                bbox_params=A.BboxParams(coord_format="pascal_voc"),
                instance_binding=["masks", "bboxes", "keypoints"],
            )

    def test_none_binding(self) -> None:
        t = A.Compose([A.HorizontalFlip(p=1)])
        assert t._instance_binding is None


class TestUnpackRepack:
    @pytest.mark.parametrize("check_each_transform", [True, False])
    @pytest.mark.parametrize("mask_target", [None, "mask", "masks"])
    def test_input_box_filter_keeps_bound_instance(self, check_each_transform: bool, mask_target: str | None) -> None:
        binding = ["bboxes", "keypoints"]
        if mask_target is not None:
            binding.append(mask_target)
        with pytest.warns(UserWarning, match="Got processor"):
            pipeline = A.Compose(
                [],
                bbox_params=A.BboxParams(
                    "pascal_voc",
                    filter_invalid_bboxes=True,
                    check_each_transform=check_each_transform,
                ),
                keypoint_params=A.KeypointParams("xy", label_fields=["name"]),
                instance_binding=binding,
                telemetry=False,
            )

        surviving_mask = _make_mask(region=(20, 40, 20, 40))
        instances = [
            {
                "bbox": np.array([8, 8, 4, 4], dtype=np.float32),
                "keypoints": np.array([[6, 6]], dtype=np.float32),
                "keypoint_labels": {"name": ["discarded"]},
                "mask": _make_mask(region=(4, 8, 4, 8)),
            },
            {
                "bbox": np.array([20, 20, 40, 40], dtype=np.float32),
                "keypoints": np.array([[30, 30]], dtype=np.float32),
                "keypoint_labels": {"name": ["kept"]},
                "mask": surviving_mask,
            },
        ]

        result = pipeline(image=_make_image(), instances=instances)["instances"]

        assert len(result) == 1
        np.testing.assert_array_equal(result[0]["bbox"], [20, 20, 40, 40])
        np.testing.assert_array_equal(result[0]["keypoints"], [[30, 30]])
        assert list(result[0]["keypoint_labels"]["name"]) == ["kept"]
        if mask_target is not None:
            np.testing.assert_array_equal(result[0]["mask"], surviving_mask)

    def test_basic_roundtrip(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"]),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                "keypoints": np.array([[20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
                "bbox_labels": {"class_id": "cat"},
            },
            {
                "mask": _make_mask(region=(60, 90, 60, 90)),
                "bbox": np.array([60, 60, 90, 90], dtype=np.float32),
                "keypoints": np.array([[70.0, 70.0]], dtype=np.float32),
                "bbox_labels": {"class_id": "dog"},
            },
        ]

        result = transform(image=image, instances=instances)
        assert len(result["instances"]) == 2
        assert result["instances"][0]["mask"].shape == (100, 100)
        assert result["instances"][0]["bbox_labels"]["class_id"] == "cat"
        assert result["instances"][1]["bbox_labels"]["class_id"] == "dog"
        assert result["instances"][0]["keypoints"].shape == (2, 2)
        assert result["instances"][1]["keypoints"].shape == (1, 2)

    def test_variable_keypoints_per_instance(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                "keypoints": np.array([[20.0, 20.0]] * 17, dtype=np.float32),
            },
            {
                "mask": _make_mask(region=(60, 90, 60, 90)),
                "bbox": np.array([60, 60, 90, 90], dtype=np.float32),
                "keypoints": np.array([[70.0, 70.0]], dtype=np.float32),
            },
        ]

        result = transform(image=image, instances=instances)
        assert result["instances"][0]["keypoints"].shape == (17, 2)
        assert result["instances"][1]["keypoints"].shape == (1, 2)


@pytest.mark.parametrize("check_each_transform", [True, False])
def test_hbb_minimum_bound_survivors(check_each_transform: bool) -> None:
    transform = A.Compose(
        [A.NoOp(p=1)],
        bbox_params=A.BboxParams(
            coord_format="pascal_voc",
            min_area=4096,
            label_fields=["ids"],
            check_each_transform=check_each_transform,
        ),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=["masks", "bboxes", "keypoints"],
        telemetry=False,
    )
    instances = []
    for label, (start, end) in enumerate(((0, 64), (384, 448), (384, 447), (384, 449)), 1):
        mask = np.zeros((640, 640), dtype=np.uint8)
        mask[start:end, start:end] = label
        instances.append(
            {
                "bbox": np.array([start, start, end, end], dtype=np.float32),
                "bbox_labels": {"ids": label},
                "mask": mask,
                "keypoints": np.array([[start + label, start + 1]], dtype=np.float32),
            }
        )
    result = transform(image=np.zeros((640, 640, 3), dtype=np.uint8), instances=instances)
    assert [item["bbox_labels"]["ids"] for item in result["instances"]] == [1, 2, 4]
    for item, index in zip(result["instances"], (0, 1, 3), strict=True):
        for field in ("bbox", "mask", "keypoints"):
            np.testing.assert_array_equal(item[field], instances[index][field])


class TestBboxFiltering:
    @pytest.mark.parametrize(
        ("mask_target", "transpose_mask"),
        [
            ("masks", None),
            ("mask", None),
            pytest.param("masks", False, marks=pytest.mark.pytorch),
            pytest.param("mask", False, marks=pytest.mark.pytorch),
            pytest.param("masks", True, marks=pytest.mark.pytorch),
            pytest.param("mask", True, marks=pytest.mark.pytorch),
        ],
    )
    def test_empty_mask_after_affine_removes_bound_instance(
        self,
        mask_target: str,
        transpose_mask: bool | None,
    ) -> None:
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        y_coordinates, x_coordinates = np.ogrid[:128, :128]
        mask = ((x_coordinates - 104) ** 2 + (y_coordinates - 64) ** 2 <= 12**2).astype(np.uint8)
        surviving_mask = ((x_coordinates - 64) ** 2 + (y_coordinates - 64) ** 2 <= 12**2).astype(np.uint8)
        instances = [
            {
                "mask": mask,
                "bbox": np.array([92, 52, 117, 77], dtype=np.float32),
                "keypoints": np.array([[104, 64]], dtype=np.float32),
                "bbox_labels": {"class_id": "disk"},
            },
            {
                "mask": surviving_mask,
                "bbox": np.array([52, 52, 77, 77], dtype=np.float32),
                "keypoints": np.array([[64, 64]], dtype=np.float32),
                "bbox_labels": {"class_id": "survivor"},
            },
        ]
        transforms: list[A.BasicTransform] = [
            A.Affine(
                rotate=(-80, -80),
                translate_px={"x": (-20, -20), "y": (36, 36)},
                p=1,
            ),
        ]
        if transpose_mask is not None:
            transforms.append(A.ToTensorV2(transpose_mask=transpose_mask))

        transform = A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                coord_format="pascal_voc",
                label_fields=["class_id"],
                min_area=0,
                min_visibility=0,
            ),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=[mask_target, "bboxes", "keypoints"],
            telemetry=False,
        )

        result = transform(image=image, instances=instances)

        assert len(result["instances"]) == 1
        assert result["instances"][0]["bbox_labels"]["class_id"] == "survivor"
        result_mask = result["instances"][0]["mask"]
        assert bool(result_mask.any())
        if transpose_mask is not None:
            import torch

            assert isinstance(result_mask, torch.Tensor)
            expected_shape = (1, 128, 128) if mask_target == "masks" and transpose_mask else (128, 128)
            assert result_mask.shape == expected_shape

    @pytest.mark.pytorch
    @pytest.mark.parametrize("transpose_mask", [False, True])
    def test_tensor_mask_axis_when_instance_count_matches_spatial_shape(self, transpose_mask: bool) -> None:
        transform = A.Compose(
            [A.ToTensorV2(transpose_mask=transpose_mask)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["mask", "bboxes"],
            telemetry=False,
        )
        instances = [
            {"mask": np.zeros((2, 2), dtype=np.uint8), "bbox": np.array([0, 0, 1, 1], dtype=np.float32)},
            {"mask": np.ones((2, 2), dtype=np.uint8), "bbox": np.array([0, 0, 2, 2], dtype=np.float32)},
        ]

        result = transform(image=np.zeros((2, 2, 3), dtype=np.uint8), instances=instances)

        assert len(result["instances"]) == 1
        result_mask = result["instances"][0]["mask"]
        assert result_mask.shape == (2, 2)
        assert result_mask.sum() == 4

    @pytest.mark.pytorch
    @pytest.mark.parametrize("transpose_mask", [False, True])
    def test_tensor_mask_axis_with_to_tensor_subclass(self, transpose_mask: bool) -> None:
        class CustomToTensorV2(A.ToTensorV2):
            pass

        transform = A.Compose(
            [CustomToTensorV2(transpose_mask=transpose_mask)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["mask", "bboxes"],
            telemetry=False,
        )
        instances = [
            {"mask": np.zeros((2, 2), dtype=np.uint8), "bbox": np.array([0, 0, 1, 1], dtype=np.float32)},
            {"mask": np.ones((2, 2), dtype=np.uint8), "bbox": np.array([0, 0, 2, 2], dtype=np.float32)},
        ]

        result = transform(image=np.zeros((2, 2, 3), dtype=np.uint8), instances=instances)

        assert len(result["instances"]) == 1
        result_mask = result["instances"][0]["mask"]
        assert result_mask.shape == (2, 2)
        assert result_mask.sum() == 4

    @pytest.mark.pytorch
    @pytest.mark.parametrize("mask_target", ["masks", "mask"])
    @pytest.mark.parametrize("transpose_mask", [False, True])
    def test_tensor_empty_masks_remove_all_bound_instances(
        self,
        mask_target: str,
        transpose_mask: bool,
    ) -> None:
        transform = A.Compose(
            [A.ToTensorV2(transpose_mask=transpose_mask)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=[mask_target, "bboxes"],
            telemetry=False,
        )
        empty_mask = np.zeros((8, 8), dtype=np.uint8)
        instances = [
            {"mask": empty_mask, "bbox": np.array([0, 0, 2, 2], dtype=np.float32)},
            {"mask": empty_mask, "bbox": np.array([4, 4, 6, 6], dtype=np.float32)},
        ]

        result = transform(image=np.zeros((8, 8, 3), dtype=np.uint8), instances=instances)

        assert result["instances"] == []

    @pytest.mark.parametrize("check_each_transform", [True, False])
    @pytest.mark.parametrize("mask_target", ["masks", "mask"])
    @pytest.mark.parametrize(
        "transpose_mask",
        [
            None,
            pytest.param(False, marks=pytest.mark.pytorch),
            pytest.param(True, marks=pytest.mark.pytorch),
        ],
    )
    def test_final_bbox_filter_keeps_bound_instance_targets_aligned(
        self,
        check_each_transform: bool,
        mask_target: str,
        transpose_mask: bool | None,
    ) -> None:
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        outside_mask = np.zeros((128, 128), dtype=np.uint8)
        outside_mask[:4, :4] = 1
        surviving_mask = np.zeros((128, 128), dtype=np.uint8)
        surviving_mask[40:80, 40:80] = 3
        instances = [
            {
                "mask": outside_mask,
                "bbox": np.array([0, 0, 4, 4], dtype=np.float32),
                "keypoints": np.array([[2, 2]], dtype=np.float32),
                "bbox_labels": {"class_id": 11},
            },
            {
                "mask": surviving_mask,
                "bbox": np.array([40, 40, 80, 80], dtype=np.float32),
                "keypoints": np.array([[50, 50]], dtype=np.float32),
                "bbox_labels": {"class_id": 33},
            },
        ]
        transforms: list[A.BasicTransform] = [A.Crop(x_min=32, y_min=32, x_max=96, y_max=96, p=1)]
        if transpose_mask is not None:
            transforms.append(A.ToTensorV2(transpose_mask=transpose_mask))

        transform = A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                coord_format="pascal_voc",
                label_fields=["class_id"],
                min_visibility=0,
                check_each_transform=check_each_transform,
            ),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=[mask_target, "bboxes", "keypoints"],
            telemetry=False,
        )

        result = transform(image=image, instances=instances)

        assert len(result["instances"]) == 1
        instance = result["instances"][0]
        assert instance["bbox_labels"]["class_id"] == 33
        np.testing.assert_array_equal(instance["bbox"], [8, 8, 48, 48])
        assert instance["mask"].sum() == 4800
        assert instance["mask"].max() == 3
        expected_mask_shape = (1, 64, 64) if mask_target == "masks" and transpose_mask else (64, 64)
        assert instance["mask"].shape == expected_mask_shape
        np.testing.assert_array_equal(instance["keypoints"], [[18, 18]])

    def test_removed_bbox_removes_mask_and_keypoints(self) -> None:
        transform = A.Compose(
            [A.Crop(x_min=0, y_min=0, x_max=55, y_max=55, p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"], min_area=1),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                "keypoints": np.array([[20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
                "bbox_labels": {"class_id": "cat"},
            },
            {
                "mask": _make_mask(region=(60, 90, 60, 90)),
                "bbox": np.array([60, 60, 90, 90], dtype=np.float32),
                "keypoints": np.array([[70.0, 70.0]], dtype=np.float32),
                "bbox_labels": {"class_id": "dog"},
            },
        ]

        result = transform(image=image, instances=instances)
        assert len(result["instances"]) == 1
        assert result["instances"][0]["bbox_labels"]["class_id"] == "cat"
        assert result["instances"][0]["keypoints"].shape[0] == 2

    def test_mask_repack_uses_original_instance_index(self) -> None:
        """When instance 0 is bbox-filtered but instance 1 survives, mask must index stack by old id."""
        transform = A.Compose(
            [A.Crop(x_min=40, y_min=40, x_max=60, y_max=60, p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=1),
            instance_binding=["masks", "bboxes"],
        )
        image = _make_image()
        instances = [
            {
                "mask": np.zeros((100, 100), dtype=np.uint8),
                "bbox": np.array([10.0, 10.0, 15.0, 15.0], dtype=np.float32),
            },
            {
                "mask": _make_mask(region=(42, 58, 42, 58)),
                "bbox": np.array([45.0, 45.0, 55.0, 55.0], dtype=np.float32),
            },
        ]
        result = transform(image=image, instances=instances)
        assert len(result["instances"]) == 1
        assert result["instances"][0]["mask"].sum() > 50

    def test_all_bboxes_removed(self) -> None:
        transform = A.Compose(
            [A.Crop(x_min=40, y_min=40, x_max=60, y_max=60, p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=100),
            instance_binding=["masks", "bboxes"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 20, 10, 20)),
                "bbox": np.array([10, 10, 20, 20], dtype=np.float32),
            },
        ]

        result = transform(image=image, instances=instances)
        assert result["instances"] == []


class TestEmptyInput:
    def test_empty_instances_list(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
        )

        image = _make_image()
        result = transform(image=image, instances=[])
        assert result["instances"] == []

    def test_instance_with_zero_keypoints(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                "keypoints": np.zeros((0, 2), dtype=np.float32),
            },
        ]

        result = transform(image=image, instances=instances)
        assert len(result["instances"]) == 1
        assert result["instances"][0]["keypoints"].shape == (0, 2)

    def test_zero_keypoints_with_label_fields_no_keypoint_labels_required(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"]),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["name"]),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                "keypoints": np.empty((0, 2), dtype=np.float32),
                "bbox_labels": {"class_id": 1},
            },
        ]

        result = transform(image=image, instances=instances)
        np.testing.assert_array_equal(
            result["instances"][0]["keypoints"],
            np.empty((0, 2), dtype=np.float32),
        )

    def test_empty_instances_obb_bbox_processor_shape(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb"),
            instance_binding=["masks", "bboxes"],
        )
        image = _make_image()
        result = transform(image=image, instances=[])
        assert result["instances"] == []


class TestParamsIsolation:
    def test_shared_bbox_params_not_mutated_by_instance_binding(self) -> None:
        shared = A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"])
        A.Compose(
            [A.NoOp(p=1)],
            bbox_params=shared,
            instance_binding=["masks", "bboxes"],
        )
        assert shared.label_fields == ["class_id"]

    def test_shared_keypoint_params_not_mutated_by_instance_binding(self) -> None:
        shared = A.KeypointParams(coord_format="xy", remove_invisible=True, check_each_transform=True)
        A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=shared,
            instance_binding=["masks", "bboxes", "keypoints"],
        )
        assert shared.remove_invisible is True
        assert shared.check_each_transform is True
        assert shared.label_fields is None


class TestKeypoints:
    def test_out_of_bounds_keypoints_preserved(self) -> None:
        transform = A.Compose(
            [A.Crop(x_min=20, y_min=20, x_max=80, y_max=80, p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(20, 80, 20, 80)),
                "bbox": np.array([20, 20, 80, 80], dtype=np.float32),
                "keypoints": np.array(
                    [
                        [50.0, 50.0],
                        [5.0, 5.0],
                    ],
                    dtype=np.float32,
                ),
            },
        ]

        result = transform(image=image, instances=instances)
        assert len(result["instances"]) == 1
        assert result["instances"][0]["keypoints"].shape[0] == 2

    def test_label_mapping_uses_public_keypoint_label_field_names(self) -> None:
        transform = A.Compose(
            [A.HorizontalFlip(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["name"],
                label_mapping={
                    "HorizontalFlip": {
                        "name": {
                            "left_eye": "right_eye",
                            "right_eye": "left_eye",
                        },
                    },
                },
            ),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                "keypoints": np.array([[20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
                "keypoint_labels": {"name": ["left_eye", "right_eye"]},
            },
        ]

        result = transform(image=image, instances=instances)
        assert result["instances"][0]["keypoint_labels"]["name"] == ["left_eye", "right_eye"]
        np.testing.assert_allclose(result["instances"][0]["keypoints"][:, :2], [[69, 30], [79, 20]])

    def test_label_mapping_does_not_swap_keypoints_between_instances(self) -> None:
        transform = A.Compose(
            [A.HorizontalFlip(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["name"],
                label_mapping={
                    "HorizontalFlip": {
                        "name": {
                            "left_eye": "right_eye",
                            "right_eye": "left_eye",
                        },
                    },
                },
            ),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 30, 10, 30)),
                "bbox": np.array([10, 10, 30, 30], dtype=np.float32),
                "keypoints": np.array([[20.0, 20.0]], dtype=np.float32),
                "keypoint_labels": {"name": ["left_eye"]},
            },
            {
                "mask": _make_mask(region=(60, 80, 60, 80)),
                "bbox": np.array([60, 60, 80, 80], dtype=np.float32),
                "keypoints": np.array([[70.0, 70.0]], dtype=np.float32),
                "keypoint_labels": {"name": ["right_eye"]},
            },
        ]

        result = transform(image=image, instances=instances)

        assert len(result["instances"]) == 2
        assert result["instances"][0]["keypoint_labels"]["name"] == ["right_eye"]
        assert result["instances"][1]["keypoint_labels"]["name"] == ["left_eye"]
        np.testing.assert_allclose(result["instances"][0]["keypoints"][:, :2], np.array([[79.0, 20.0]]))
        np.testing.assert_allclose(result["instances"][1]["keypoints"][:, :2], np.array([[29.0, 70.0]]))


class TestOverlappingLabelNames:
    def test_same_label_name_bbox_and_keypoint(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class"]),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["class"]),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                "keypoints": np.array([[20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
                "bbox_labels": {"class": "cat"},
                "keypoint_labels": {"class": ["left_eye", "right_eye"]},
            },
        ]

        result = transform(image=image, instances=instances)
        assert result["instances"][0]["bbox_labels"]["class"] == "cat"
        assert result["instances"][0]["keypoint_labels"]["class"] == ["left_eye", "right_eye"]


class TestValidation:
    def test_missing_instances_key(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
        )
        image = _make_image()
        with pytest.raises(ValueError, match="`instances` must be provided"):
            transform(image=image)

    def test_missing_mask(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
        )

        image = _make_image()
        with pytest.raises(ValueError, match="missing required key 'mask'"):
            transform(
                image=image,
                instances=[{"bbox": np.array([10, 10, 50, 50], dtype=np.float32)}],
            )

    def test_missing_bbox(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
        )

        image = _make_image()
        with pytest.raises(ValueError, match="missing required key 'bbox'"):
            transform(
                image=image,
                instances=[{"mask": _make_mask()}],
            )

    def test_missing_keypoints_when_bound(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=["masks", "bboxes", "keypoints"],
        )
        image = _make_image()
        with pytest.raises(ValueError, match="missing required key 'keypoints'"):
            transform(
                image=image,
                instances=[
                    {
                        "mask": _make_mask(),
                        "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                    },
                ],
            )

    def test_missing_bbox_labels(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"]),
            instance_binding=["masks", "bboxes"],
        )

        image = _make_image()
        with pytest.raises(ValueError, match="missing 'bbox_labels'"):
            transform(
                image=image,
                instances=[
                    {
                        "mask": _make_mask(),
                        "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                    },
                ],
            )

    def test_missing_bbox_label_key(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id", "score"]),
            instance_binding=["masks", "bboxes"],
        )

        image = _make_image()
        with pytest.raises(ValueError, match="missing keys"):
            transform(
                image=image,
                instances=[
                    {
                        "mask": _make_mask(),
                        "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                        "bbox_labels": {"class_id": "cat"},
                    },
                ],
            )

    def test_keypoint_label_length_mismatch(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["name"]),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        with pytest.raises(ValueError, match="values but keypoints has"):
            transform(
                image=image,
                instances=[
                    {
                        "mask": _make_mask(),
                        "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                        "keypoints": np.array([[20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
                        "keypoint_labels": {"name": ["left_eye"]},
                    },
                ],
            )


class TestWithoutBboxes:
    def test_masks_and_keypoints_only(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=["masks", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "keypoints": np.array([[20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
            },
            {
                "mask": _make_mask(region=(60, 90, 60, 90)),
                "keypoints": np.array([[70.0, 70.0]], dtype=np.float32),
            },
        ]

        result = transform(image=image, instances=instances)
        assert len(result["instances"]) == 2


class TestSerialization:
    def test_to_dict_excludes_hidden_fields(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"]),
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["name"],
                label_mapping={"HorizontalFlip": {"name": {"left_eye": "right_eye"}}},
            ),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        d = transform.to_dict_private()
        bbox_label_fields = d["bbox_params"]["label_fields"]
        kp_label_fields = d["keypoint_params"]["label_fields"]
        kp_label_mapping = d["keypoint_params"]["label_mapping"]

        assert "_bbox_instance_id" not in bbox_label_fields
        assert "_ibl_bbox_class_id" not in bbox_label_fields
        assert "_kp_instance_id" not in kp_label_fields
        assert "_ibl_kp_name" not in kp_label_mapping["HorizontalFlip"]
        assert "class_id" in bbox_label_fields
        assert "name" in kp_label_fields
        assert "name" in kp_label_mapping["HorizontalFlip"]
        assert d["instance_binding"] == ["bboxes", "keypoints", "masks"]

    def test_to_dict_includes_binding_when_none(self) -> None:
        transform = A.Compose([A.NoOp(p=1)])
        d = transform.to_dict_private()
        assert d["instance_binding"] is None

    def test_reconstruction_kwargs_clean(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"]),
            instance_binding=["masks", "bboxes"],
        )

        params = transform._get_reconstruction_kwargs()
        bbox_params = params["bbox_params"]
        assert "_bbox_instance_id" not in (bbox_params["label_fields"] or [])
        assert params["instance_binding"] == ["bboxes", "masks"]

    def test_reconstruction_kwargs_masks_keypoints_preserves_bbox_params(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"]),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["name"]),
            instance_binding=["masks", "keypoints"],
        )

        params = transform._get_reconstruction_kwargs()
        assert params["bbox_params"]["label_fields"] == ["class_id"]

    def test_reconstruction_kwargs_masks_bboxes_preserves_keypoint_params(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["name"],
                remove_invisible=False,
                check_each_transform=False,
            ),
            instance_binding=["masks", "bboxes"],
        )

        params = transform._get_reconstruction_kwargs()
        assert params["keypoint_params"]["label_fields"] == ["name"]
        assert params["keypoint_params"]["remove_invisible"] is False
        assert params["keypoint_params"]["check_each_transform"] is False

    def test_reconstruction_kwargs_keypoints_binding_reflects_runtime_flags(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                remove_invisible=True,
                check_each_transform=True,
            ),
            instance_binding=["masks", "bboxes", "keypoints"],
        )
        params = transform._get_reconstruction_kwargs()
        kp = params["keypoint_params"]
        assert kp["remove_invisible"] is False
        assert kp["check_each_transform"] is False


class TestNestedComposeInstanceBinding:
    def test_inner_compose_preprocess_after_unpack(self) -> None:
        inner = A.Compose([A.NoOp(p=1)])
        transform = A.Compose(
            [inner],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
        )
        image = _make_image()
        out = transform(
            image=image,
            instances=[
                {
                    "mask": _make_mask(region=(10, 50, 10, 50)),
                    "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                },
            ],
        )
        assert len(out["instances"]) == 1


class TestInstanceUnpackCollisions:
    def test_rejects_existing_masks_key(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
        )
        image = _make_image()
        existing = np.zeros((1, 100, 100), dtype=np.uint8)
        with pytest.raises(ValueError, match="would overwrite existing data keys"):
            transform(
                image=image,
                masks=existing,
                instances=[
                    {
                        "mask": _make_mask(),
                        "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                    },
                ],
            )


class TestInstanceBindingCallState:
    def test_state_cleared_when_transform_raises(self) -> None:
        def boom(img: np.ndarray, **kwargs: Any) -> np.ndarray:
            msg = "intentional"
            raise RuntimeError(msg)

        transform = A.Compose(
            [A.NoOp(p=1), A.Lambda(image=boom, p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=["masks", "bboxes", "keypoints"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
                "keypoints": np.array([[20.0, 20.0]], dtype=np.float32),
            },
        ]

        with pytest.raises(RuntimeError, match="intentional"):
            transform(image=image, instances=instances)

        assert not getattr(transform, "_repack_after_processors", False)
        assert not hasattr(transform, "_instance_count")


class TestChannelMask:
    @staticmethod
    def _filtering_data() -> tuple[np.ndarray, list[dict[str, Any]]]:
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        outside_mask = np.zeros((128, 128), dtype=np.uint8)
        outside_mask[:4, :4] = 1
        surviving_mask = np.zeros((128, 128), dtype=np.uint8)
        surviving_mask[40:80, 40:80] = 3
        instances = [
            {
                "mask": outside_mask,
                "bbox": np.array([0, 0, 4, 4], dtype=np.float32),
                "bbox_labels": {"class_id": 11},
            },
            {
                "mask": surviving_mask,
                "bbox": np.array([40, 40, 80, 80], dtype=np.float32),
                "bbox_labels": {"class_id": 33},
            },
        ]
        return image, instances

    def test_mask_channel_binding(self) -> None:
        transform = A.Compose(
            [A.NoOp(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["mask", "bboxes"],
        )

        image = _make_image()
        instances = [
            {
                "mask": _make_mask(region=(10, 50, 10, 50)),
                "bbox": np.array([10, 10, 50, 50], dtype=np.float32),
            },
            {
                "mask": _make_mask(region=(60, 90, 60, 90)),
                "bbox": np.array([60, 60, 90, 90], dtype=np.float32),
            },
        ]

        result = transform(image=image, instances=instances)
        assert len(result["instances"]) == 2
        assert result["instances"][0]["mask"].shape == (100, 100)

    @pytest.mark.parametrize("check_each_transform", [True, False])
    def test_bbox_filter_keeps_mask_channels_aligned(self, check_each_transform: bool) -> None:
        image, instances = self._filtering_data()
        transform = A.Compose(
            [A.Crop(x_min=32, y_min=32, x_max=96, y_max=96, p=1)],
            bbox_params=A.BboxParams(
                coord_format="pascal_voc",
                label_fields=["class_id"],
                check_each_transform=check_each_transform,
            ),
            instance_binding=["mask", "bboxes"],
            telemetry=False,
        )

        result = transform(image=image, instances=instances)

        assert len(result["instances"]) == 1
        instance = result["instances"][0]
        assert instance["bbox_labels"]["class_id"] == 33
        np.testing.assert_array_equal(instance["bbox"], [8, 8, 48, 48])
        assert instance["mask"].sum() == 4800
        assert instance["mask"].max() == 3

    @pytest.mark.parametrize("check_each_transform", [True, False])
    @pytest.mark.parametrize("mask_target", ["mask", "masks"])
    @pytest.mark.parametrize("first_kept", [1, 3])
    def test_transform_and_processor_keep_bound_rows_aligned(
        self,
        check_each_transform: bool,
        mask_target: str,
        first_kept: int,
    ) -> None:
        def drop_bbox_prefix(bboxes: np.ndarray, **params: Any) -> np.ndarray:
            return bboxes[first_kept:]

        image, instances = self._filtering_data()
        instances[0]["keypoints"] = np.array([[2, 2]], dtype=np.float32)
        instances[1]["keypoints"] = np.array([[50, 48]], dtype=np.float32)
        instances.insert(
            1,
            {
                "mask": _make_mask(128, 128, (8, 12, 8, 12)),
                "bbox": np.array([8, 8, 12, 12], dtype=np.float32),
                "bbox_labels": {"class_id": 22},
                "keypoints": np.array([[10, 10]], dtype=np.float32),
            },
        )
        transform = A.Compose(
            [A.Sequential([A.Lambda(bboxes=drop_bbox_prefix, p=1), A.HorizontalFlip(p=1)], p=1)],
            bbox_params=A.BboxParams(
                coord_format="pascal_voc",
                label_fields=["class_id"],
                min_area=32,
                check_each_transform=check_each_transform,
            ),
            keypoint_params=A.KeypointParams(coord_format="xy"),
            instance_binding=[mask_target, "bboxes", "keypoints"],
            telemetry=False,
        )

        result = transform(image=image, instances=instances)

        if first_kept == len(instances):
            assert result["instances"] == []
            return

        assert len(result["instances"]) == 1
        instance = result["instances"][0]
        assert instance["bbox_labels"]["class_id"] == 33
        np.testing.assert_array_equal(instance["bbox"], [48, 40, 88, 80])
        np.testing.assert_array_equal(instance["keypoints"], [[77, 48]])
        np.testing.assert_array_equal(instance["mask"], instances[2]["mask"][:, ::-1])


class TestMixingTransformsInstanceBinding:
    def test_mosaic_instance_binding_masks_one_cell(self) -> None:
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(1, 1),
                    target_size=(64, 64),
                    cell_shape=(64, 64),
                    center_range=(0.5, 0.5),
                    p=1.0,
                ),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        image = _make_image(64, 64)
        m1 = _make_mask(64, 64, (10, 40, 10, 40))
        m2 = _make_mask(64, 64, (45, 60, 45, 60))
        instances = [
            {
                "mask": m1,
                "bbox": np.array([10, 10, 40, 40], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
            {
                "mask": m2,
                "bbox": np.array([45, 45, 60, 60], dtype=np.float32),
                "bbox_labels": {"cid": 2},
            },
        ]
        result = transform(image=image, instances=instances, mosaic_metadata=[])
        assert len(result["instances"]) == 2
        assert result["instances"][0]["mask"].shape == (64, 64)
        assert result["instances"][1]["mask"].shape == (64, 64)

    def test_mosaic_instance_binding_two_sources_two_instances(self) -> None:
        ch, cw = 64, 64
        rng = np.random.default_rng(137)
        img_p = rng.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        img_m = rng.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 36, 4, 36)),
                "bbox": np.array([4, 4, 36, 36], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        mosaic_metadata = [
            {
                "image": img_m,
                "masks": np.stack([_make_mask(ch, cw, (8, 44, 8, 44))]),
                "bboxes": np.array([[8.0, 8.0, 44.0, 44.0]], dtype=np.float32),
                "bbox_labels": {"cid": [2]},
            },
        ]
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(2, 1),
                    target_size=(ch * 2, cw),
                    cell_shape=(ch, cw),
                    center_range=(0.5, 0.5),
                    fit_mode="cover",
                    p=1.0,
                ),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=img_p, instances=instances, mosaic_metadata=mosaic_metadata)
        assert len(result["instances"]) == 2
        assert result["instances"][0]["mask"].shape == (ch * 2, cw)
        assert result["instances"][1]["mask"].shape == (ch * 2, cw)
        cids = {result["instances"][i]["bbox_labels"]["cid"] for i in range(2)}
        assert cids == {1, 2}

    def test_copy_paste_instance_binding_keypoints_survive_by_instance_id(self) -> None:
        """Full-cover paste deterministically occludes all primaries; only the PASTED instance
        survives. The binding contract still has to allocate the pasted ID without IndexError.
        """
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        m0 = _make_mask(80, 80, (5, 30, 5, 30))
        m1 = _make_mask(80, 80, (50, 75, 50, 75))
        instances = [
            {
                "mask": m0,
                "bbox": np.array([5, 5, 30, 30], dtype=np.float32),
                "bbox_labels": {"cid": 1},
                "keypoints": np.array([[10.0, 10.0], [15.0, 15.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [1, 1]},
            },
            {
                "mask": m1,
                "bbox": np.array([50, 50, 75, 75], dtype=np.float32),
                "bbox_labels": {"cid": 2},
                "keypoints": np.array([[60.0, 60.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [2]},
            },
        ]
        # Full-cover donor: deterministic paste over the entire 80x80 target.
        obj: dict[str, Any] = {
            "image": np.full((80, 80, 3), 200, dtype=np.uint8),
            "mask": np.ones((80, 80), dtype=np.uint8),
            "bbox": [0, 0, 80, 80],
            "bbox_labels": {"cid": 99},
            "keypoints": np.array([[20.0, 20.0]], dtype=np.float32),
            "keypoint_labels": {"vis": [9]},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=0.05, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["vis"]),
            instance_binding=["masks", "bboxes", "keypoints"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[obj])
        assert len(result["instances"]) == 1
        assert result["instances"][0]["bbox_labels"]["cid"] == 99
        assert result["instances"][0]["keypoints"].shape == (1, 2)


# ---------------------------------------------------------------------------
# Mixing transforms × instance binding — matrix + corner cases
# ---------------------------------------------------------------------------


@pytest.fixture
def rng_137() -> np.random.Generator:
    return np.random.default_rng(137)


def _instances_by_cid(instances: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    return {inst["bbox_labels"]["cid"]: inst for inst in instances}


def _make_mosaic_compose(
    *,
    grid_yx: tuple[int, int],
    target_size: tuple[int, int],
    cell_shape: tuple[int, int],
    fit_mode: str = "cover",
    strict: bool = False,
    instance_binding: list[str] | None = None,
    with_keypoints: bool = False,
) -> A.Compose:
    binding = instance_binding if instance_binding is not None else ["masks", "bboxes"]
    kp_params = None
    if with_keypoints or "keypoints" in binding:
        kp_params = A.KeypointParams(coord_format="xy", label_fields=["vis"])
    return A.Compose(
        [
            A.Mosaic(
                grid_yx=grid_yx,
                target_size=target_size,
                cell_shape=cell_shape,
                center_range=(0.5, 0.5),
                fit_mode=fit_mode,
                p=1.0,
            ),
        ],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
        keypoint_params=kp_params,
        instance_binding=binding,
        seed=137,
        strict=strict,
    )


def _two_source_mosaic_payload(
    *,
    ch: int,
    cw: int,
    layout: str,
    rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    list[dict[str, Any]],
    list[dict[str, Any]],
    tuple[int, int],
    tuple[int, int],
]:
    """Primary + metadata for a 2-cell mosaic; layout is 'vertical' (2,1) or 'horizontal' (1,2)."""
    img_p = rng.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
    img_m = rng.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
    instances = [
        {
            "mask": _make_mask(ch, cw, (4, 36, 4, 36)),
            "bbox": np.array([4, 4, 36, 36], dtype=np.float32),
            "bbox_labels": {"cid": 1},
        },
    ]
    mosaic_metadata = [
        {
            "image": img_m,
            "masks": np.stack([_make_mask(ch, cw, (8, 44, 8, 44))]),
            "bboxes": np.array([[8.0, 8.0, 44.0, 44.0]], dtype=np.float32),
            "bbox_labels": {"cid": [2]},
        },
    ]
    if layout == "vertical":
        target_size, grid_yx = (ch * 2, cw), (2, 1)
    elif layout == "horizontal":
        target_size, grid_yx = (ch, cw * 2), (1, 2)
    else:
        raise ValueError(layout)
    return img_p, instances, mosaic_metadata, target_size, grid_yx


class TestMosaicInstanceBindingExhaustive:
    @pytest.mark.parametrize("strict", [False, True], ids=["loose", "strict"])
    def test_strict_compose_accepts_mosaic_with_masks(self, strict: bool, rng_137: np.random.Generator) -> None:
        ch, cw = 48, 48
        transform = _make_mosaic_compose(
            grid_yx=(1, 1),
            target_size=(ch, cw),
            cell_shape=(ch, cw),
            strict=strict,
        )
        image = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (5, 25, 5, 25)),
                "bbox": np.array([5, 5, 25, 25], dtype=np.float32),
                "bbox_labels": {"cid": 7},
            },
        ]
        result = transform(image=image, instances=instances, mosaic_metadata=[])
        assert len(result["instances"]) == 1
        assert result["instances"][0]["bbox_labels"]["cid"] == 7
        assert result["instances"][0]["mask"].shape == (ch, cw)

    @pytest.mark.parametrize(
        ("fit_mode", "layout"),
        [
            ("cover", "vertical"),
            ("cover", "horizontal"),
            ("contain", "vertical"),
            ("contain", "horizontal"),
        ],
        ids=["cv", "ch", "ktv", "kth"],
    )
    def test_two_cell_mosaic_fit_mode_and_layout(
        self,
        fit_mode: str,
        layout: str,
        rng_137: np.random.Generator,
    ) -> None:
        ch, cw = 56, 56
        img_p, instances, mosaic_metadata, target_size, grid_yx = _two_source_mosaic_payload(
            ch=ch,
            cw=cw,
            layout=layout,
            rng=rng_137,
        )
        transform = _make_mosaic_compose(
            grid_yx=grid_yx,
            target_size=target_size,
            cell_shape=(ch, cw),
            fit_mode=fit_mode,
        )
        result = transform(image=img_p, instances=instances, mosaic_metadata=mosaic_metadata)
        assert len(result["instances"]) == 2
        th, tw = target_size
        for inst in result["instances"]:
            assert inst["mask"].shape == (th, tw)
        assert _instances_by_cid(result["instances"]).keys() == {1, 2}

    def test_mosaic_triple_binding_keypoint_counts_per_instance(self, rng_137: np.random.Generator) -> None:
        ch, cw = 48, 48
        img_p = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        img_m = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 30, 4, 30)),
                "bbox": np.array([4, 4, 30, 30], dtype=np.float32),
                "bbox_labels": {"cid": 10},
                "keypoints": np.array([[12.0, 12.0], [18.0, 18.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [1, 1]},
            },
        ]
        mosaic_metadata = [
            {
                "image": img_m,
                "masks": np.stack([_make_mask(ch, cw, (6, 40, 6, 40))]),
                "bboxes": np.array([[6.0, 6.0, 40.0, 40.0]], dtype=np.float32),
                "bbox_labels": {"cid": [20]},
                "keypoints": np.array([[22.0, 22.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [2]},
            },
        ]
        transform = _make_mosaic_compose(
            grid_yx=(2, 1),
            target_size=(ch * 2, cw),
            cell_shape=(ch, cw),
            with_keypoints=True,
            instance_binding=["masks", "bboxes", "keypoints"],
        )
        result = transform(image=img_p, instances=instances, mosaic_metadata=mosaic_metadata)
        assert len(result["instances"]) == 2
        by_cid = _instances_by_cid(result["instances"])
        assert by_cid[10]["keypoints"].shape == (2, 2)
        assert by_cid[20]["keypoints"].shape == (1, 2)
        np.testing.assert_array_equal(by_cid[10]["keypoint_labels"]["vis"], np.array([1, 1]))
        np.testing.assert_array_equal(by_cid[20]["keypoint_labels"]["vis"], np.array([2]))

    def test_mosaic_masks_plus_bboxes_only_no_keypoints_in_binding(self, rng_137: np.random.Generator) -> None:
        ch, cw = 40, 40
        img_p = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (5, 25, 5, 25)),
                "bbox": np.array([5, 5, 25, 25], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
            {
                "mask": _make_mask(ch, cw, (28, 38, 28, 38)),
                "bbox": np.array([28, 28, 38, 38], dtype=np.float32),
                "bbox_labels": {"cid": 2},
            },
        ]
        transform = _make_mosaic_compose(
            grid_yx=(1, 1),
            target_size=(ch, cw),
            cell_shape=(ch, cw),
            instance_binding=["masks", "bboxes"],
        )
        result = transform(image=img_p, instances=instances, mosaic_metadata=[])
        assert len(result["instances"]) == 2
        assert "keypoints" not in result["instances"][0]

    def test_mosaic_empty_metadata_replicates_primary_into_both_cells(self, rng_137: np.random.Generator) -> None:
        """Two cells, no donors: primary is cloned into each cell → two bbox/mask rows after fuse."""
        ch, cw = 32, 32
        transform = _make_mosaic_compose(
            grid_yx=(2, 1),
            target_size=(ch * 2, cw),
            cell_shape=(ch, cw),
        )
        img = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 20, 4, 20)),
                "bbox": np.array([4, 4, 20, 20], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        result = transform(image=img, instances=instances, mosaic_metadata=[])
        assert len(result["instances"]) == 2
        for inst in result["instances"]:
            assert inst["mask"].shape == (ch * 2, cw)
            assert int(inst["bbox_labels"]["cid"]) == 1

    def test_mosaic_zero_instances_returns_empty(self) -> None:
        transform = _make_mosaic_compose(
            grid_yx=(1, 1),
            target_size=(24, 24),
            cell_shape=(24, 24),
        )
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        result = transform(image=image, instances=[], mosaic_metadata=[])
        assert result["instances"] == []

    def test_mosaic_chained_with_crop_repacks_instances(self, rng_137: np.random.Generator) -> None:
        ch, cw = 48, 48
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(1, 1),
                    target_size=(ch, cw),
                    cell_shape=(ch, cw),
                    center_range=(0.5, 0.5),
                    p=1.0,
                ),
                A.Crop(x_min=0, y_min=0, x_max=32, y_max=32, p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"], min_area=1),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        image = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (5, 30, 5, 30)),
                "bbox": np.array([5, 5, 30, 30], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        result = transform(image=image, instances=instances, mosaic_metadata=[])
        assert len(result["instances"]) >= 1
        assert result["instances"][0]["mask"].shape == (32, 32)


class TestCopyPasteInstanceBindingExhaustive:
    @pytest.fixture
    def base_two_instance_payload(self) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Shared primary image + two non-overlapping instances for CopyAndPaste matrices."""
        image = np.zeros((72, 72, 3), dtype=np.uint8)
        m0 = _make_mask(72, 72, (6, 34, 6, 34))
        m1 = _make_mask(72, 72, (40, 68, 40, 68))
        instances = [
            {
                "mask": m0,
                "bbox": np.array([6, 6, 34, 34], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
            {
                "mask": m1,
                "bbox": np.array([40, 40, 68, 68], dtype=np.float32),
                "bbox_labels": {"cid": 2},
            },
        ]
        return image, instances

    def test_masks_bboxes_only_pasted_labels_and_counts(
        self,
        base_two_instance_payload: tuple[np.ndarray, list[dict[str, Any]]],
    ) -> None:
        image, instances = base_two_instance_payload
        paste_mask = np.zeros((72, 72), dtype=np.uint8)
        paste_mask[:28, :28] = 1
        donor: dict[str, Any] = {
            "image": np.full((72, 72, 3), 99, dtype=np.uint8),
            "mask": paste_mask,
            "bbox": [0, 0, 28, 28],
            "bbox_labels": {"cid": 77},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=0.05, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        by_cid = _instances_by_cid(result["instances"])
        assert 77 in by_cid
        assert by_cid[77]["bbox_labels"]["cid"] == 77
        assert len(result["instances"]) >= 2

    @pytest.mark.parametrize("min_vis", [0.0, 0.45, 0.9], ids=["v0", "v045", "v09"])
    def test_copy_paste_min_visibility_param_survival_matrix(
        self,
        base_two_instance_payload: tuple[np.ndarray, list[dict[str, Any]]],
        min_vis: float,
    ) -> None:
        image, instances = base_two_instance_payload
        paste_mask = np.zeros((72, 72), dtype=np.uint8)
        paste_mask[:20, :20] = 1
        donor: dict[str, Any] = {
            "image": np.full((72, 72, 3), 50, dtype=np.uint8),
            "mask": paste_mask,
            "bbox": [0, 0, 20, 20],
            "bbox_labels": {"cid": 900},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=min_vis, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        assert len(result["instances"]) >= 1
        cids = {inst["bbox_labels"]["cid"] for inst in result["instances"]}
        assert 900 in cids

    def test_all_primaries_occluded_only_paste_remains(self) -> None:
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        full = np.ones((64, 64), dtype=np.uint8)
        instances = [
            {
                "mask": full,
                "bbox": np.array([0, 0, 64, 64], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        paste_mask = np.ones((64, 64), dtype=np.uint8)
        donor: dict[str, Any] = {
            "image": np.full((64, 64, 3), 200, dtype=np.uint8),
            "mask": paste_mask,
            "bbox": [0, 0, 64, 64],
            "bbox_labels": {"cid": 500},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=0.99, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        assert len(result["instances"]) == 1
        assert result["instances"][0]["bbox_labels"]["cid"] == 500

    def test_two_donors_distinct_cids_and_mask_stack(self) -> None:
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        m0 = _make_mask(80, 80, (50, 78, 50, 78))
        instances = [
            {
                "mask": m0,
                "bbox": np.array([50, 50, 78, 78], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        d1_mask = np.zeros((80, 80), dtype=np.uint8)
        d1_mask[0:15, 0:15] = 1
        d2_mask = np.zeros((80, 80), dtype=np.uint8)
        d2_mask[0:15, 20:35] = 1
        meta = [
            {
                "image": np.full((80, 80, 3), 10, dtype=np.uint8),
                "mask": d1_mask,
                "bbox": [0, 0, 15, 15],
                "bbox_labels": {"cid": 101},
            },
            {
                "image": np.full((80, 80, 3), 20, dtype=np.uint8),
                "mask": d2_mask,
                "bbox": [20, 0, 35, 15],
                "bbox_labels": {"cid": 102},
            },
        ]
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=0.0, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=meta)
        cids = {inst["bbox_labels"]["cid"] for inst in result["instances"]}
        assert {1, 101, 102}.issubset(cids)
        stacked = np.stack([inst["mask"] for inst in result["instances"]], axis=0)
        assert stacked.shape[0] == len(result["instances"])

    def test_empty_metadata_no_paste_instances_unchanged_count(self) -> None:
        image = _make_image(48, 48)
        instances = [
            {
                "mask": _make_mask(48, 48, (5, 30, 5, 30)),
                "bbox": np.array([5, 5, 30, 30], dtype=np.float32),
                "bbox_labels": {"cid": 3},
            },
        ]
        transform = A.Compose(
            [A.CopyAndPaste(p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[])
        assert len(result["instances"]) == 1
        assert result["instances"][0]["bbox_labels"]["cid"] == 3

    def test_donor_mask_empty_skipped(self) -> None:
        image = _make_image(40, 40)
        instances = [
            {
                "mask": _make_mask(40, 40, (5, 25, 5, 25)),
                "bbox": np.array([5, 5, 25, 25], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        donor: dict[str, Any] = {
            "image": np.zeros((40, 40, 3), dtype=np.uint8),
            "mask": np.zeros((40, 40), dtype=np.uint8),
            "bbox": [0, 0, 1, 1],
            "bbox_labels": {"cid": 99},
        }
        transform = A.Compose(
            [A.CopyAndPaste(p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        assert len(result["instances"]) == 1

    def test_triple_binding_assert_pasted_keypoint_row_and_survivor_cids(self) -> None:
        image = np.zeros((88, 88, 3), dtype=np.uint8)
        m0 = _make_mask(88, 88, (8, 40, 8, 40))
        m1 = _make_mask(88, 88, (52, 84, 52, 84))
        instances = [
            {
                "mask": m0,
                "bbox": np.array([8, 8, 40, 40], dtype=np.float32),
                "bbox_labels": {"cid": 1},
                "keypoints": np.array([[12.0, 12.0], [20.0, 20.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [1, 1]},
            },
            {
                "mask": m1,
                "bbox": np.array([52, 52, 84, 84], dtype=np.float32),
                "bbox_labels": {"cid": 2},
                "keypoints": np.array([[70.0, 70.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [2]},
            },
        ]
        paste_mask = np.zeros((88, 88), dtype=np.uint8)
        paste_mask[:44, :44] = 1
        donor: dict[str, Any] = {
            "image": np.full((88, 88, 3), 123, dtype=np.uint8),
            "mask": paste_mask,
            "bbox": [0, 0, 44, 44],
            "bbox_labels": {"cid": 999},
            "keypoints": np.array([[22.0, 22.0], [30.0, 30.0]], dtype=np.float32),
            "keypoint_labels": {"vis": [8, 8]},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=0.05, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["vis"]),
            instance_binding=["masks", "bboxes", "keypoints"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        by_cid = _instances_by_cid(result["instances"])
        assert 999 in by_cid
        assert by_cid[999]["keypoints"].shape[0] == 2
        np.testing.assert_array_equal(by_cid[999]["keypoint_labels"]["vis"], np.array([8, 8]))
        assert 2 in by_cid
        assert by_cid[2]["keypoints"].shape[0] == 1

    def test_copy_paste_min_visibility_one_excludes_all_primaries(self) -> None:
        """min_visibility_after_paste=1.0 requires untouched masks — any overlap removes instance."""
        image = np.zeros((56, 56, 3), dtype=np.uint8)
        m = _make_mask(56, 56, (10, 46, 10, 46))
        instances = [
            {
                "mask": m,
                "bbox": np.array([10, 10, 46, 46], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        paste = np.zeros((56, 56), dtype=np.uint8)
        paste[20:30, 20:30] = 1
        donor: dict[str, Any] = {
            "image": np.ones((56, 56, 3), dtype=np.uint8),
            "mask": paste,
            "bbox": [20, 20, 30, 30],
            "bbox_labels": {"cid": 88},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=1.0, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        assert len(result["instances"]) == 1
        assert int(result["instances"][0]["bbox_labels"]["cid"]) == 88

    @pytest.mark.parametrize("dtype_mask", [np.uint8, np.int32], ids=["u8", "i32"])
    def test_copy_paste_mask_dtype_variants(self, dtype_mask: np.dtype) -> None:
        image = np.zeros((50, 50, 3), dtype=np.uint8)
        m = np.zeros((50, 50), dtype=dtype_mask)
        m[10:30, 10:30] = 1
        instances = [
            {
                "mask": m,
                "bbox": np.array([10, 10, 30, 30], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        paste = np.zeros((50, 50), dtype=dtype_mask)
        paste[:12, :12] = 1
        donor: dict[str, Any] = {
            "image": np.ones((50, 50, 3), dtype=np.uint8),
            "mask": paste,
            "bbox": [0, 0, 12, 12],
            "bbox_labels": {"cid": 2},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=0.0, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        assert len(result["instances"]) == 2


class TestMixingInstanceBindingRegression:
    def test_mosaic_then_horizontal_flip_deterministic_seed(self, rng_137: np.random.Generator) -> None:
        ch, cw = 40, 40
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(1, 1),
                    target_size=(ch, cw),
                    cell_shape=(ch, cw),
                    p=1.0,
                ),
                A.HorizontalFlip(p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        image = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (5, 25, 5, 30)),
                "bbox": np.array([5, 5, 30, 25], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        r1 = transform(image=image.copy(), instances=instances, mosaic_metadata=[])
        r2 = transform(image=image.copy(), instances=instances, mosaic_metadata=[])
        assert len(r1["instances"]) == len(r2["instances"]) == 1
        np.testing.assert_array_equal(r1["instances"][0]["mask"], r2["instances"][0]["mask"])


class TestMosaicCopyPasteInstanceBinding:
    """Mosaic then CopyAndPaste: fused mosaic stack must flow through paste visibility + repack."""

    def test_mosaic_then_copy_paste_masks_bboxes_occluded_primary_dropped_pasted_kept(
        self,
        rng_137: np.random.Generator,
    ) -> None:
        ch, cw = 48, 48
        th, tw = ch * 2, cw
        img_p = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        img_m = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 40, 4, 40)),
                "bbox": np.array([4, 4, 40, 40], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        mosaic_metadata = [
            {
                "image": img_m,
                "masks": np.stack([_make_mask(ch, cw, (6, 42, 6, 42))]),
                "bboxes": np.array([[6.0, 6.0, 42.0, 42.0]], dtype=np.float32),
                "bbox_labels": {"cid": [2]},
            },
        ]
        # Full-cover donor: deterministic paste over the entire mosaic canvas; both primaries
        # are occluded and only the pasted instance survives.
        donor: dict[str, Any] = {
            "image": np.full((th, tw, 3), 222, dtype=np.uint8),
            "mask": np.ones((th, tw), dtype=np.uint8),
            "bbox": [0, 0, int(tw), int(th)],
            "bbox_labels": {"cid": 900},
        }
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(2, 1),
                    target_size=(th, tw),
                    cell_shape=(ch, cw),
                    center_range=(0.5, 0.5),
                    fit_mode="cover",
                    p=1.0,
                ),
                A.CopyAndPaste(min_visibility_after_paste=0.05, p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(
            image=img_p,
            instances=instances,
            mosaic_metadata=mosaic_metadata,
            copy_paste_metadata=[donor],
        )
        cids = {int(inst["bbox_labels"]["cid"]) for inst in result["instances"]}
        assert cids == {900}
        for inst in result["instances"]:
            assert inst["mask"].shape == (th, tw)

    def test_mosaic_then_copy_paste_triple_binding_keypoints_follow_survivors(
        self,
        rng_137: np.random.Generator,
    ) -> None:
        ch, cw = 48, 48
        th, tw = ch * 2, cw
        img_p = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        img_m = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 40, 4, 40)),
                "bbox": np.array([4, 4, 40, 40], dtype=np.float32),
                "bbox_labels": {"cid": 1},
                "keypoints": np.array([[12.0, 12.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [1]},
            },
        ]
        mosaic_metadata = [
            {
                "image": img_m,
                "masks": np.stack([_make_mask(ch, cw, (6, 42, 6, 42))]),
                "bboxes": np.array([[6.0, 6.0, 42.0, 42.0]], dtype=np.float32),
                "bbox_labels": {"cid": [2]},
                "keypoints": np.array([[24.0, 24.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [2]},
            },
        ]
        # Full-cover donor for deterministic paste; both primaries get occluded, leaving only
        # the pasted instance + its keypoints.
        donor: dict[str, Any] = {
            "image": np.full((th, tw, 3), 111, dtype=np.uint8),
            "mask": np.ones((th, tw), dtype=np.uint8),
            "bbox": [0, 0, int(tw), int(th)],
            "bbox_labels": {"cid": 900},
            "keypoints": np.array([[8.0, 8.0]], dtype=np.float32),
            "keypoint_labels": {"vis": [9]},
        }
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(2, 1),
                    target_size=(th, tw),
                    cell_shape=(ch, cw),
                    center_range=(0.5, 0.5),
                    fit_mode="cover",
                    p=1.0,
                ),
                A.CopyAndPaste(min_visibility_after_paste=0.05, p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["vis"]),
            instance_binding=["masks", "bboxes", "keypoints"],
            seed=137,
        )
        result = transform(
            image=img_p,
            instances=instances,
            mosaic_metadata=mosaic_metadata,
            copy_paste_metadata=[donor],
        )
        assert len(result["instances"]) == 1
        by_cid = _instances_by_cid(result["instances"])
        assert set(by_cid) == {900}
        assert by_cid[900]["keypoints"].shape == (1, 2)
        np.testing.assert_array_equal(by_cid[900]["keypoint_labels"]["vis"], np.array([9]))


# ---------------------------------------------------------------------------
# CopyAndPaste regression tests for ID-driven survivor selection.
# These pin the contract that mask rows stay row-aligned with surviving
# bboxes (and that pasted IDs cannot collide with existing instance IDs)
# even when an upstream transform has filtered some bboxes.
# ---------------------------------------------------------------------------


def _three_instance_payload(
    side: int = 80,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Three non-overlapping instances laid out along the diagonal: A (top-left), B (middle), C (bottom-right)."""
    image = np.zeros((side, side, 3), dtype=np.uint8)
    third = side // 3
    a = _make_mask(side, side, (2, third - 2, 2, third - 2))
    b = _make_mask(side, side, (third + 2, 2 * third - 2, third + 2, 2 * third - 2))
    c = _make_mask(side, side, (2 * third + 2, side - 2, 2 * third + 2, side - 2))
    instances = [
        {
            "mask": a,
            "bbox": np.array([2, 2, third - 2, third - 2], dtype=np.float32),
            "bbox_labels": {"cid": "A"},
        },
        {
            "mask": b,
            "bbox": np.array([third + 2, third + 2, 2 * third - 2, 2 * third - 2], dtype=np.float32),
            "bbox_labels": {"cid": "B"},
        },
        {
            "mask": c,
            "bbox": np.array([2 * third + 2, 2 * third + 2, side - 2, side - 2], dtype=np.float32),
            "bbox_labels": {"cid": "C"},
        },
    ]
    return image, instances


def _mask_matches_cid_region(
    mask: np.ndarray,
    expected_region: tuple[int, int, int, int],
) -> bool:
    """Return True iff every non-zero pixel of `mask` falls inside `expected_region` (y1, y2, x1, x2)."""
    nz = np.argwhere(mask > 0)
    if nz.size == 0:
        return False
    y1, y2, x1, x2 = expected_region
    inside = (nz[:, 0] >= y1) & (nz[:, 0] < y2) & (nz[:, 1] >= x1) & (nz[:, 1] < x2)
    return bool(inside.all())


class TestCopyPasteBindingRegression:
    """Regression tests for the ID-vs-position alignment bug between CopyAndPaste and instance binding."""

    def test_crop_filters_then_copy_paste_no_indexerror(self) -> None:
        """Crop drops middle instance B by min_area; CopyAndPaste then occludes A. Should survive C + paste."""
        side = 90
        image = np.zeros((side, side, 3), dtype=np.uint8)
        third = side // 3
        # A and C are big (area 676); B is intentionally tiny (area 4) so min_area filters only B.
        a_region = (2, third - 2, 2, third - 2)
        b_region = (third + 14, third + 16, third + 14, third + 16)
        c_region = (2 * third + 2, side - 2, 2 * third + 2, side - 2)
        instances = [
            {
                "mask": _make_mask(side, side, a_region),
                "bbox": np.array([2, 2, third - 2, third - 2], dtype=np.float32),
                "bbox_labels": {"cid": "A"},
            },
            {
                "mask": _make_mask(side, side, b_region),
                "bbox": np.array([third + 14, third + 14, third + 16, third + 16], dtype=np.float32),
                "bbox_labels": {"cid": "B"},
            },
            {
                "mask": _make_mask(side, side, c_region),
                "bbox": np.array([2 * third + 2, 2 * third + 2, side - 2, side - 2], dtype=np.float32),
                "bbox_labels": {"cid": "C"},
            },
        ]
        # Full-cover donor → deterministic paste over the entire post-crop canvas. Combined with
        # min_area filtering of B, this exercises the id-allocation path when the binding mask
        # row count is reduced before the pasted instance is appended.
        donor: dict[str, Any] = {
            "image": np.full((side, side, 3), 200, dtype=np.uint8),
            "mask": np.ones((side, side), dtype=np.uint8),
            "bbox": [0, 0, side, side],
            "bbox_labels": {"cid": "PASTED"},
        }
        transform = A.Compose(
            [
                A.Crop(x_min=0, y_min=0, x_max=side, y_max=side, p=1.0),
                A.CopyAndPaste(min_visibility_after_paste=0.3, p=1.0),
            ],
            bbox_params=A.BboxParams(
                coord_format="pascal_voc",
                label_fields=["cid"],
                min_area=10,
            ),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        cids = {inst["bbox_labels"]["cid"] for inst in result["instances"]}
        assert cids == {"PASTED"}, "B filtered by min_area; A and C fully occluded by paste"
        for inst in result["instances"]:
            assert inst["mask"].shape == (side, side)

    def test_copy_paste_full_cover_drops_all_primaries_with_binding(self) -> None:
        """Full-cover paste deterministically drops every primary; binding must allocate the
        pasted id without IndexError, and the lone surviving instance is the pasted one with
        a mask matching the full target footprint.
        """
        side = 90
        image, instances = _three_instance_payload(side)
        donor: dict[str, Any] = {
            "image": np.full((side, side, 3), 100, dtype=np.uint8),
            "mask": np.ones((side, side), dtype=np.uint8),
            "bbox": [0, 0, side, side],
            "bbox_labels": {"cid": "PASTED"},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=0.3, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        by_cid = _instances_by_cid(result["instances"])
        assert set(by_cid) == {"PASTED"}
        assert by_cid["PASTED"]["mask"].sum() == side * side

    def test_copy_paste_id_collision_when_crop_drops_low_id_instance(self) -> None:
        """After Crop drops A (id 0), pasted IDs must allocate above N_masks-1 to avoid colliding with B/C ids."""
        side = 96
        image, instances = _three_instance_payload(side)
        third = side // 3
        crop_offset = third + 1
        cropped_side = side - crop_offset
        # Full-cover donor in post-crop coordinates; deterministic paste over everything.
        donor: dict[str, Any] = {
            "image": np.full((cropped_side, cropped_side, 3), 50, dtype=np.uint8),
            "mask": np.ones((cropped_side, cropped_side), dtype=np.uint8),
            "bbox": [0, 0, cropped_side, cropped_side],
            "bbox_labels": {"cid": "PASTED"},
        }
        transform = A.Compose(
            [
                A.Crop(x_min=crop_offset, y_min=crop_offset, x_max=side, y_max=side, p=1.0),
                A.CopyAndPaste(min_visibility_after_paste=0.3, p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        cids = {inst["bbox_labels"]["cid"] for inst in result["instances"]}
        assert cids == {"PASTED"}, "A cropped, B and C fully occluded by paste"
        for inst in result["instances"]:
            assert inst["mask"].shape[:2] == (cropped_side, cropped_side)

    def test_copy_paste_keypoint_id_filter_uses_ids_not_positions(self) -> None:
        """Triple binding: Crop drops A, paste occludes B. Keypoints must follow C and the pasted donor."""
        side = 96
        image = np.zeros((side, side, 3), dtype=np.uint8)
        third = side // 3
        instances = [
            {
                "mask": _make_mask(side, side, (2, third - 2, 2, third - 2)),
                "bbox": np.array([2, 2, third - 2, third - 2], dtype=np.float32),
                "bbox_labels": {"cid": "A"},
                "keypoints": np.array([[10.0, 10.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [1]},
            },
            {
                "mask": _make_mask(side, side, (third + 2, 2 * third - 2, third + 2, 2 * third - 2)),
                "bbox": np.array(
                    [third + 2, third + 2, 2 * third - 2, 2 * third - 2],
                    dtype=np.float32,
                ),
                "bbox_labels": {"cid": "B"},
                "keypoints": np.array([[third + 5.0, third + 5.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [2]},
            },
            {
                "mask": _make_mask(side, side, (2 * third + 2, side - 2, 2 * third + 2, side - 2)),
                "bbox": np.array(
                    [2 * third + 2, 2 * third + 2, side - 2, side - 2],
                    dtype=np.float32,
                ),
                "bbox_labels": {"cid": "C"},
                "keypoints": np.array([[2 * third + 5.0, 2 * third + 5.0]], dtype=np.float32),
                "keypoint_labels": {"vis": [3]},
            },
        ]
        crop_offset = third + 1
        cropped_side = side - crop_offset
        # Full-cover donor in post-crop coordinates; A is cropped out, B and C are fully occluded
        # by the paste. Only the pasted instance and its keypoint should survive.
        donor: dict[str, Any] = {
            "image": np.full((cropped_side, cropped_side, 3), 99, dtype=np.uint8),
            "mask": np.ones((cropped_side, cropped_side), dtype=np.uint8),
            "bbox": [0, 0, cropped_side, cropped_side],
            "bbox_labels": {"cid": "PASTED"},
            "keypoints": np.array([[3.0, 3.0]], dtype=np.float32),
            "keypoint_labels": {"vis": [9]},
        }
        transform = A.Compose(
            [
                A.Crop(x_min=crop_offset, y_min=crop_offset, x_max=side, y_max=side, p=1.0),
                A.CopyAndPaste(min_visibility_after_paste=0.3, p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["vis"]),
            instance_binding=["masks", "bboxes", "keypoints"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        by_cid = _instances_by_cid(result["instances"])
        assert set(by_cid) == {"PASTED"}
        np.testing.assert_array_equal(by_cid["PASTED"]["keypoint_labels"]["vis"], np.array([9]))

    def test_copy_paste_min_visibility_zero_drops_fully_occluded_primaries_with_binding(self) -> None:
        """Empty primary masks remove their bound instances even when the visibility threshold is zero."""
        side = 64
        image, instances = _three_instance_payload(side)
        paste_mask = np.ones((side, side), dtype=np.uint8)
        donor: dict[str, Any] = {
            "image": np.full((side, side, 3), 200, dtype=np.uint8),
            "mask": paste_mask,
            "bbox": [0, 0, side, side],
            "bbox_labels": {"cid": "PASTED"},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=0.0, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        cids = [inst["bbox_labels"]["cid"] for inst in result["instances"]]
        assert cids == ["PASTED"]

    def test_copy_paste_min_visibility_one_drops_all_primaries_with_binding(self) -> None:
        """min_visibility_after_paste=1.0 with any overlap removes all primaries; only pasted survives."""
        side = 64
        image, instances = _three_instance_payload(side)
        paste_mask = np.ones((side, side), dtype=np.uint8)
        donor: dict[str, Any] = {
            "image": np.full((side, side, 3), 200, dtype=np.uint8),
            "mask": paste_mask,
            "bbox": [0, 0, side, side],
            "bbox_labels": {"cid": "PASTED"},
        }
        transform = A.Compose(
            [A.CopyAndPaste(min_visibility_after_paste=1.0, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances, copy_paste_metadata=[donor])
        assert [inst["bbox_labels"]["cid"] for inst in result["instances"]] == ["PASTED"]


class TestMosaicBindingRegression:
    """Mosaic edge cases that can stress the ID/position invariant in masks vs bboxes."""

    def test_mosaic_min_area_filters_some_cells_then_repack_ok(self, rng_137: np.random.Generator) -> None:
        """Mosaic with bbox min_area drops a tiny instance; remaining mask rows still attach to right ids."""
        ch, cw = 64, 64
        th, tw = ch * 2, cw
        img_p = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        img_m = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 30, 4, 30)),
                "bbox": np.array([4, 4, 30, 30], dtype=np.float32),
                "bbox_labels": {"cid": "P_BIG"},
            },
            {
                "mask": _make_mask(ch, cw, (60, 62, 60, 62)),
                "bbox": np.array([60, 60, 62, 62], dtype=np.float32),
                "bbox_labels": {"cid": "P_TINY"},
            },
        ]
        mosaic_metadata = [
            {
                "image": img_m,
                "masks": np.stack([_make_mask(ch, cw, (5, 28, 5, 28))]),
                "bboxes": np.array([[5, 5, 28, 28]], dtype=np.float32),
                "bbox_labels": {"cid": ["M_BIG"]},
            },
        ]
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(2, 1),
                    target_size=(th, tw),
                    cell_shape=(ch, cw),
                    center_range=(0.5, 0.5),
                    fit_mode="cover",
                    p=1.0,
                ),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"], min_area=100),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=img_p, instances=instances, mosaic_metadata=mosaic_metadata)
        cids = {inst["bbox_labels"]["cid"] for inst in result["instances"]}
        assert "P_TINY" not in cids
        assert {"P_BIG", "M_BIG"}.issubset(cids)
        for inst in result["instances"]:
            assert inst["mask"].shape == (th, tw)

    def test_mosaic_obb_with_binding(self, rng_137: np.random.Generator) -> None:
        """Mosaic must preserve the angle column on OBB bboxes when instance binding is active."""
        ch, cw = 48, 48
        th, tw = ch * 2, cw
        img_p = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        img_m = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 40, 4, 40)),
                "bbox": np.array([4, 4, 40, 40, 0.0], dtype=np.float32),
                "bbox_labels": {"cid": 1},
            },
        ]
        mosaic_metadata = [
            {
                "image": img_m,
                "masks": np.stack([_make_mask(ch, cw, (6, 42, 6, 42))]),
                "bboxes": np.array([[6.0, 6.0, 42.0, 42.0, 0.0]], dtype=np.float32),
                "bbox_labels": {"cid": [2]},
            },
        ]
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(2, 1),
                    target_size=(th, tw),
                    cell_shape=(ch, cw),
                    center_range=(0.5, 0.5),
                    fit_mode="cover",
                    p=1.0,
                ),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"], bbox_type="obb"),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=img_p, instances=instances, mosaic_metadata=mosaic_metadata)
        for inst in result["instances"]:
            assert inst["bbox"].shape[-1] == 5

    def test_mosaic_then_crop_then_copy_paste_chain(self, rng_137: np.random.Generator) -> None:
        """3-step chain that historically tripped the IndexError; all three exercise ID remapping."""
        ch, cw = 64, 64
        th, tw = ch * 2, cw
        img_p = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        img_m = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 30, 4, 30)),
                "bbox": np.array([4, 4, 30, 30], dtype=np.float32),
                "bbox_labels": {"cid": "P0"},
            },
            {
                "mask": _make_mask(ch, cw, (40, 60, 40, 60)),
                "bbox": np.array([40, 40, 60, 60], dtype=np.float32),
                "bbox_labels": {"cid": "P1"},
            },
        ]
        mosaic_metadata = [
            {
                "image": img_m,
                "masks": np.stack([_make_mask(ch, cw, (8, 36, 8, 36))]),
                "bboxes": np.array([[8.0, 8.0, 36.0, 36.0]], dtype=np.float32),
                "bbox_labels": {"cid": ["M0"]},
            },
        ]
        crop_h = th // 2 + ch // 4
        paste_mask = np.zeros((crop_h, tw), dtype=np.uint8)
        paste_mask[: ch // 2, : cw // 2] = 1
        donor: dict[str, Any] = {
            "image": np.full((crop_h, tw, 3), 200, dtype=np.uint8),
            "mask": paste_mask,
            "bbox": [0, 0, cw // 2, ch // 2],
            "bbox_labels": {"cid": "PASTED"},
        }
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(2, 1),
                    target_size=(th, tw),
                    cell_shape=(ch, cw),
                    center_range=(0.5, 0.5),
                    fit_mode="cover",
                    p=1.0,
                ),
                A.Crop(x_min=0, y_min=0, x_max=tw, y_max=crop_h, p=1.0),
                A.CopyAndPaste(min_visibility_after_paste=0.3, p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(
            image=img_p,
            instances=instances,
            mosaic_metadata=mosaic_metadata,
            copy_paste_metadata=[donor],
        )
        cids = {inst["bbox_labels"]["cid"] for inst in result["instances"]}
        assert "PASTED" in cids
        for inst in result["instances"]:
            assert inst["mask"].shape == (crop_h, tw)


class TestMosaicCopyPasteFourInstanceOcclusion:
    """Mosaic emits 4 instances; full-cover CopyAndPaste occludes all of them.
    The pasted instance must still be allocated a fresh id without IndexError, and any
    surviving (non-pasted) mask rows must remain positionally aligned to their owners.
    """

    def test_mosaic_4_instances_full_cover_paste(self, rng_137: np.random.Generator) -> None:
        ch, cw = 48, 48
        th, tw = ch * 2, cw * 2
        img_p = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        img_m = rng_137.integers(0, 256, (ch, cw, 3), dtype=np.uint8)
        instances = [
            {
                "mask": _make_mask(ch, cw, (4, 40, 4, 40)),
                "bbox": np.array([4, 4, 40, 40], dtype=np.float32),
                "bbox_labels": {"cid": "P0"},
            },
        ]
        mosaic_metadata = [
            {
                "image": img_m,
                "masks": np.stack([_make_mask(ch, cw, (4, 40, 4, 40))]),
                "bboxes": np.array([[4.0, 4.0, 40.0, 40.0]], dtype=np.float32),
                "bbox_labels": {"cid": [f"M{i}"]},
            }
            for i in range(3)
        ]
        # Full-cover donor: deterministic paste over the entire mosaic canvas.
        donor: dict[str, Any] = {
            "image": np.full((th, tw, 3), 88, dtype=np.uint8),
            "mask": np.ones((th, tw), dtype=np.uint8),
            "bbox": [0, 0, tw, th],
            "bbox_labels": {"cid": "PASTED"},
        }
        transform = A.Compose(
            [
                A.Mosaic(
                    grid_yx=(2, 2),
                    target_size=(th, tw),
                    cell_shape=(ch, cw),
                    center_range=(0.5, 0.5),
                    fit_mode="cover",
                    p=1.0,
                ),
                A.CopyAndPaste(min_visibility_after_paste=0.3, p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"]),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(
            image=img_p,
            instances=instances,
            mosaic_metadata=mosaic_metadata,
            copy_paste_metadata=[donor],
        )
        cids = [inst["bbox_labels"]["cid"] for inst in result["instances"]]
        assert cids == ["PASTED"]
        pasted = result["instances"][0]
        assert pasted["mask"].shape == (th, tw)
        assert pasted["mask"].sum() == th * tw


class TestFilteringTransformBinding:
    """Generic sweep: filtering transforms must keep mask rows positionally aligned to instance ids."""

    @staticmethod
    def _three_inline_instances(side: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """A in left third, B in middle (will be filtered), C in right third."""
        image = np.zeros((side, side, 3), dtype=np.uint8)
        third = side // 3
        instances = [
            {
                "mask": _make_mask(side, side, (10, side - 10, 2, third - 2)),
                "bbox": np.array([2, 10, third - 2, side - 10], dtype=np.float32),
                "bbox_labels": {"cid": "A"},
            },
            {
                "mask": _make_mask(side, side, (10, side - 10, third + 2, 2 * third - 2)),
                "bbox": np.array([third + 2, 10, 2 * third - 2, side - 10], dtype=np.float32),
                "bbox_labels": {"cid": "B"},
            },
            {
                "mask": _make_mask(side, side, (10, side - 10, 2 * third + 2, side - 2)),
                "bbox": np.array([2 * third + 2, 10, side - 2, side - 10], dtype=np.float32),
                "bbox_labels": {"cid": "C"},
            },
        ]
        return image, instances

    @pytest.mark.parametrize(
        ("transform_factory", "expected_dropped"),
        [
            pytest.param(
                lambda side: A.Crop(x_min=0, y_min=0, x_max=side // 3, y_max=side, p=1.0),
                {"B", "C"},
                id="crop-keep-A",
            ),
            pytest.param(
                lambda side: A.CenterCrop(height=side // 3 - 2, width=side // 3 - 2, p=1.0),
                {"A", "C"},
                id="center-crop-keep-B",
            ),
        ],
    )
    def test_crop_family_drops_some_instances_with_binding(
        self,
        transform_factory: Any,
        expected_dropped: set[str],
    ) -> None:
        side = 90
        image, instances = self._three_inline_instances(side)
        transform = A.Compose(
            [transform_factory(side)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"], min_area=10),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances)
        cids = {inst["bbox_labels"]["cid"] for inst in result["instances"]}
        expected_survivors = {"A", "B", "C"} - expected_dropped
        assert cids == expected_survivors, (
            f"survivors mismatch: got {cids}, expected {expected_survivors} (dropped={expected_dropped})"
        )
        for inst in result["instances"]:
            label = inst["bbox_labels"]["cid"]
            mask = inst["mask"]
            assert mask.shape[:2] == result["image"].shape[:2]
            nz = np.argwhere(mask > 0)
            if nz.size == 0:
                continue
            x_min = float(inst["bbox"][0])
            x_max = float(inst["bbox"][2])
            assert nz[:, 1].min() + 0.5 >= x_min - 1, (
                f"Mask of instance {label} has pixels left of its bbox - row was attached to wrong instance id."
            )
            assert nz[:, 1].max() <= x_max + 1, (
                f"Mask of instance {label} has pixels right of its bbox - row was attached to wrong instance id."
            )

    def test_coarse_dropout_with_binding_filters_instance_under_hole(self, rng_137: np.random.Generator) -> None:
        """A hole over instance B drops B from bboxes; A and C must keep their original masks."""
        side = 96
        image, instances = self._three_inline_instances(side)
        third = side // 3
        # Force the dropout hole to fully cover B by making it large and well-positioned.
        transform = A.Compose(
            [
                A.CoarseDropout(
                    num_holes_range=(1, 1),
                    hole_height_range=(side - 20, side - 20),
                    hole_width_range=(third - 2, third - 2),
                    fill=0,
                    p=1.0,
                ),
            ],
            bbox_params=A.BboxParams(
                coord_format="pascal_voc",
                label_fields=["cid"],
                min_area=10,
                min_visibility=0.5,
            ),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = transform(image=image, instances=instances)
        for inst in result["instances"]:
            label = inst["bbox_labels"]["cid"]
            x_min = float(inst["bbox"][0])
            x_max = float(inst["bbox"][2])
            assert x_min >= 0 and x_max <= side
            nz = np.argwhere(inst["mask"] > 0)
            if nz.size > 0:
                assert nz[:, 1].min() + 0.5 >= x_min - 1, (
                    f"Mask of instance {label} bleeds left of bbox - id/position mismatch in dropout path."
                )
                assert nz[:, 1].max() <= x_max + 1, (
                    f"Mask of instance {label} bleeds right of bbox - id/position mismatch in dropout path."
                )

    def test_keypoint_binding_through_crop(self) -> None:
        """Crop drops B by leaving it outside the crop region; A and C survive with right keypoints attached."""
        side = 90
        image, instances = self._three_inline_instances(side)
        third = side // 3
        for inst, kp_xy in zip(
            instances,
            [(10.0, 10.0), (third + 5.0, 10.0), (2 * third + 5.0, 10.0)],
            strict=True,
        ):
            inst["keypoints"] = np.array([list(kp_xy)], dtype=np.float32)
            inst["keypoint_labels"] = {"vis": [int(inst["bbox_labels"]["cid"] != "B")]}
        transform = A.Compose(
            [A.Crop(x_min=0, y_min=0, x_max=third + 4, y_max=side, p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["cid"], min_area=10),
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["vis"]),
            instance_binding=["masks", "bboxes", "keypoints"],
            seed=137,
        )
        result = transform(image=image, instances=instances)
        by_cid = _instances_by_cid(result["instances"])
        assert "A" in by_cid
        assert by_cid["A"]["keypoints"].shape[0] == 1
        np.testing.assert_array_equal(by_cid["A"]["keypoint_labels"]["vis"], np.array([1]))


class TestStackedMasksThroughGeometric:
    """Regression tests for stacked instance masks (N, H, W) flowing through geometric transforms
    when instance_binding is active. Mosaic emits (N, H, W) masks; downstream Affine and friends
    used to crash on `masks.shape[3]`.
    """

    @staticmethod
    def _two_corner_instances() -> tuple[np.ndarray, list[dict[str, Any]]]:
        image = _make_image()
        return image, [
            {"mask": _make_mask(region=(10, 50, 10, 50)), "bbox": np.array([10, 10, 50, 50], dtype=np.float32)},
            {"mask": _make_mask(region=(60, 90, 60, 90)), "bbox": np.array([60, 60, 90, 90], dtype=np.float32)},
        ]

    @staticmethod
    def _mosaic_extras(n: int = 3) -> list[dict[str, Any]]:
        return [
            {
                "image": _make_image(),
                "masks": np.stack(
                    [_make_mask(region=(0, 30, 0, 30)), _make_mask(region=(40, 80, 40, 80))],
                ),
                "bboxes": np.array([[0, 0, 30, 30], [40, 40, 80, 80]], dtype=np.float32),
            }
            for _ in range(n)
        ]

    @pytest.mark.parametrize(
        "transform",
        [
            A.Affine(p=1.0),
            A.ShiftScaleRotate(p=1.0),
            A.Perspective(scale=(0.05, 0.1), p=1.0),
        ],
    )
    def test_geometric_after_mosaic_handles_stacked_masks(self, transform: A.BasicTransform) -> None:
        image, instances = self._two_corner_instances()
        aug = A.Compose(
            [
                A.Mosaic(grid_yx=(2, 2), target_size=(100, 100), cell_shape=(100, 100), p=1.0),
                transform,
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
            seed=137,
        )
        result = aug(image=image, instances=instances, mosaic_metadata=self._mosaic_extras())
        for inst in result["instances"]:
            assert inst["mask"].ndim == 2
            assert inst["mask"].shape == (100, 100)


class TestCopyAndPasteInstanceBindingDownstream:
    """Regression: after CopyAndPaste, downstream transforms that drop bboxes (e.g. Perspective)
    used to crash inside `Compose._repack_mask_into` with IndexError because pasted instance ids
    were assigned `max(existing) + 1` and never matched mask-row positions.
    """

    @staticmethod
    def _edge_instances() -> tuple[np.ndarray, list[dict[str, Any]]]:
        # Place several instances near the corners so Perspective is likely to drop bboxes.
        image = _make_image()
        regions = [(0, 10, 0, 10), (90, 100, 0, 10), (0, 10, 90, 100), (90, 100, 90, 100), (40, 60, 40, 60)]
        instances = []
        for y1, y2, x1, x2 in regions:
            instances.append(
                {
                    "mask": _make_mask(region=(y1, y2, x1, x2)),
                    "bbox": np.array([x1, y1, x2, y2], dtype=np.float32),
                },
            )
        return image, instances

    @staticmethod
    def _donors() -> list[dict[str, Any]]:
        return [
            {"image": _make_image(), "mask": _make_mask(region=(0, 30, 0, 30))},
            {"image": _make_image(), "mask": _make_mask(region=(70, 100, 70, 100))},
            {"image": _make_image(), "mask": _make_mask(region=(20, 40, 60, 80))},
        ]

    def test_perspective_after_copy_and_paste_does_not_desync_mask_ids(self) -> None:
        # Sweep seeds because the desync only manifests when Perspective drops a pasted bbox.
        # Seed 14 was the first reproducer for the original IndexError.
        image, instances = self._edge_instances()
        donors = self._donors()
        for seed in range(50):
            aug = A.Compose(
                [
                    A.CopyAndPaste(p=1.0),
                    A.Perspective(scale=(0.1, 0.4), p=1.0, keep_size=False, fit_output=False),
                ],
                bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=1),
                instance_binding=["masks", "bboxes"],
                seed=seed,
            )
            result = aug(image=image, instances=instances, copy_paste_metadata=donors)
            for inst in result["instances"]:
                assert inst["mask"].ndim == 2

    def test_mosaic_then_perspective_then_copy_and_paste_no_indexerror(self) -> None:
        """Regression: Mosaic → Perspective → CopyAndPaste used to crash with IndexError in
        `Compose._resync_masks_to_bboxes` when the bbox processor dropped one of CopyAndPaste's
        emitted positions and the resync's fancy-index assumed `masks` was id-indexed.

        Mosaic emits id-indexed masks (positions == ids). After CopyAndPaste, mask rows are
        position-indexed but ids are sparse (`[0,1,2,3,donor_id]`). The post-CopyAndPaste bbox
        processor drop then breaks the implicit `masks[id]` assumption.
        """
        H = W = 100
        img = np.zeros((H, W, 3), dtype=np.uint8)
        primary = [
            {
                "mask": np.ones((H, W), np.uint8),
                "bbox": np.array([10, 10, 30, 30], np.float32),
                "bbox_labels": {"c": "a"},
            },
            {
                "mask": np.ones((H, W), np.uint8),
                "bbox": np.array([40, 40, 80, 80], np.float32),
                "bbox_labels": {"c": "b"},
            },
        ]
        mosaic_meta = [
            {
                "image": img,
                "masks": np.ones((1, H, W), np.uint8),
                "bboxes": np.array([[10, 10, 30, 30]], np.float32),
                "bbox_labels": {"c": ["a"]},
            },
        ]
        cp_meta = [{"image": img, "mask": np.ones((H, W), np.uint8), "bbox_labels": {"c": "donor"}}]

        aug = A.Compose(
            [
                A.Mosaic(grid_yx=(2, 2), target_size=(2 * H, 2 * W), cell_shape=(2 * H, 2 * W), p=1.0),
                A.Perspective(scale=(0.05, 0.1), p=1.0),
                A.CopyAndPaste(scale_range=(0.4, 1.0), p=1.0),
            ],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["c"]),
            instance_binding=["masks", "bboxes"],
            seed=0,
        )
        result = aug(image=img, instances=primary, mosaic_metadata=mosaic_meta, copy_paste_metadata=cp_meta)
        for inst in result["instances"]:
            assert inst["mask"].ndim == 2

    def test_copy_and_paste_remaps_kp_instance_ids_to_match_bbox_ids(self) -> None:
        image, instances = self._edge_instances()
        for inst in instances:
            inst["keypoints"] = np.array(
                [[float(inst["bbox"][0]) + 1.0, float(inst["bbox"][1]) + 1.0]],
                dtype=np.float32,
            )
        donors = [
            {
                "image": _make_image(),
                "mask": _make_mask(region=(20, 50, 20, 50)),
                "keypoints": np.array([[25.0, 25.0]], dtype=np.float32),
            },
        ]
        aug = A.Compose(
            [A.CopyAndPaste(p=1.0), A.Perspective(scale=(0.1, 0.3), p=1.0, keep_size=False)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=1),
            keypoint_params=A.KeypointParams(coord_format="xy", remove_invisible=True),
            instance_binding=["masks", "bboxes", "keypoints"],
            seed=14,
        )
        result = aug(image=image, instances=instances, copy_paste_metadata=donors)
        for inst in result["instances"]:
            # Each surviving instance must have its keypoints attached (and not re-attached to
            # the wrong instance via stale _kp_instance_id values).
            assert "keypoints" in inst
            assert inst["mask"].ndim == 2


class TestPipelineInvariantsHypothesis:
    """Property-based tests that fuzz `pre + mix + post` pipeline composition and verify the
    structural invariants enforced by the Compose hook + StackedMasks4D brand:

    1. Every output `inst["mask"]` is 2-D (Compose strips the canonical trailing dim on output).
    2. Output instance count matches `len(bboxes)` returned by the pipeline.
    3. No transform crashes regardless of how `pre`, `mix`, and `post` are composed.
    """

    @staticmethod
    def _instances() -> tuple[np.ndarray, list[dict[str, Any]]]:
        image = _make_image()
        regions = [(0, 20, 0, 20), (80, 100, 0, 20), (0, 20, 80, 100), (80, 100, 80, 100), (40, 60, 40, 60)]
        instances = [
            {"mask": _make_mask(region=r), "bbox": np.array([r[2], r[0], r[3], r[1]], dtype=np.float32)}
            for r in regions
        ]
        return image, instances

    @staticmethod
    def _mosaic_extras() -> list[dict[str, Any]]:
        return [
            {
                "image": _make_image(),
                "masks": np.stack(
                    [_make_mask(region=(0, 30, 0, 30)), _make_mask(region=(40, 80, 40, 80))],
                ),
                "bboxes": np.array([[0, 0, 30, 30], [40, 40, 80, 80]], dtype=np.float32),
            }
            for _ in range(3)
        ]

    @staticmethod
    def _donors() -> list[dict[str, Any]]:
        return [
            {"image": _make_image(), "mask": _make_mask(region=(0, 30, 0, 30))},
            {"image": _make_image(), "mask": _make_mask(region=(70, 100, 70, 100))},
            {"image": _make_image(), "mask": _make_mask(region=(20, 40, 60, 80))},
        ]

    @staticmethod
    def _build(name: str) -> A.BasicTransform:
        builders: dict[str, Callable[[], A.BasicTransform]] = {
            "affine": lambda: A.Affine(p=1.0),
            "shift_scale_rotate": lambda: A.ShiftScaleRotate(p=1.0),
            "perspective": lambda: A.Perspective(scale=(0.05, 0.2), p=1.0, keep_size=True),
            "horizontal_flip": lambda: A.HorizontalFlip(p=1.0),
            "rotate": lambda: A.Rotate(p=1.0),
            "random_crop": lambda: A.RandomCrop(80, 80, p=1.0),
            "mosaic": lambda: A.Mosaic(grid_yx=(2, 2), target_size=(100, 100), cell_shape=(100, 100), p=1.0),
            "copy_and_paste": lambda: A.CopyAndPaste(p=1.0),
            "coarse_dropout": lambda: A.CoarseDropout(
                num_holes_range=(1, 3),
                hole_height_range=(10, 20),
                hole_width_range=(10, 20),
                fill=0,
                p=1.0,
            ),
        }
        builder = builders.get(name)
        if builder is None:
            raise ValueError(name)
        return builder()

    @settings(
        max_examples=100,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
    )
    @given(
        seed=st.integers(0, 100_000),
        pre=st.lists(
            st.sampled_from(
                ["affine", "perspective", "shift_scale_rotate", "horizontal_flip", "rotate", "random_crop"],
            ),
            min_size=0,
            max_size=2,
        ),
        mix=st.sampled_from(["mosaic", "copy_and_paste"]),
        post=st.lists(
            st.sampled_from(
                ["affine", "perspective", "shift_scale_rotate", "horizontal_flip", "rotate", "random_crop"],
            ),
            min_size=0,
            max_size=3,
        ),
    )
    def test_pipeline_preserves_mask_shape_and_alignment(
        self,
        seed: int,
        pre: list[str],
        mix: str,
        post: list[str],
    ) -> None:
        image, instances = self._instances()
        transforms = [self._build(n) for n in pre] + [self._build(mix)] + [self._build(n) for n in post]
        aug = A.Compose(
            transforms,
            bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=1),
            instance_binding=["masks", "bboxes"],
            seed=seed,
        )
        kwargs: dict[str, Any] = {"image": image, "instances": instances}
        if mix == "mosaic":
            kwargs["mosaic_metadata"] = self._mosaic_extras()
        else:
            kwargs["copy_paste_metadata"] = self._donors()
        result = aug(**kwargs)
        for inst in result["instances"]:
            assert inst["mask"].ndim == 2
            assert "bbox" in inst

    @example(
        seed=757,
        pre=["perspective", "shift_scale_rotate"],
        mix="mosaic",
        post=["perspective", "perspective", "shift_scale_rotate"],
    )
    @settings(
        max_examples=100,
        deadline=2_000,
        suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
    )
    @given(
        seed=st.integers(0, 100_000),
        pre=st.lists(
            st.sampled_from(
                [
                    "affine",
                    "perspective",
                    "shift_scale_rotate",
                    "horizontal_flip",
                    "rotate",
                    "random_crop",
                    "coarse_dropout",
                ],
            ),
            min_size=0,
            max_size=2,
        ),
        mix=st.sampled_from(["mosaic", "copy_and_paste"]),
        post=st.lists(
            st.sampled_from(
                [
                    "affine",
                    "perspective",
                    "shift_scale_rotate",
                    "horizontal_flip",
                    "rotate",
                    "random_crop",
                    "coarse_dropout",
                ],
            ),
            min_size=0,
            max_size=3,
        ),
    )
    def test_pipeline_invariant_after_every_transform(
        self,
        seed: int,
        pre: list[str],
        mix: str,
        post: list[str],
        monkeypatch: Any,
    ) -> None:
        """Phase 6 invariant fuzz. Wraps `Compose._resync_instance_ids` to assert the
        structural contract — `len(masks) == len(bboxes)`, dense `_bbox_instance_id`
        going INTO the next transform, no orphan keypoint ids — after every transform
        boundary, not just at pipeline end. Failure surfaces as either an explicit
        assertion or a `RuntimeError` raised from inside the resync itself.
        """
        from albumentations.core.composition import (
            _BBOX_INSTANCE_ID,
            _KP_INSTANCE_ID,
            Compose,
        )

        violations: list[str] = []

        # `monkeypatch` is function-scoped, but Hypothesis re-enters the test body without
        # re-running fixture setup/teardown. Without `monkeypatch.context()` the patch
        # accumulates: example N captures the wrapper from example N-1 as `original_resync`,
        # eventually causing recursion and masking the real method. The context manager
        # reverts the patch at the end of every example.
        with monkeypatch.context() as mp:
            original_resync = Compose._resync_instance_ids

            def asserting_resync(self: Compose, data: dict[str, Any]) -> None:
                original_resync(self, data)
                bboxes = data.get("bboxes")
                if not isinstance(bboxes, np.ndarray):
                    return
                n = bboxes.shape[0]
                if n > 0 and not np.array_equal(bboxes[:, -1], np.arange(n, dtype=bboxes.dtype)):
                    violations.append("_bbox_instance_id not arange(N) after resync")
                masks = data.get("masks")
                if isinstance(masks, np.ndarray) and len(masks) != n:
                    violations.append(f"len(masks)={len(masks)} != len(bboxes)={n} after resync")
                kps = data.get("keypoints")
                if isinstance(kps, np.ndarray) and kps.shape[0] > 0:
                    surviving = set(bboxes[:, -1].astype(np.int64).tolist())
                    kp_ids = set(kps[:, -1].astype(np.int64).tolist())
                    orphans = kp_ids - surviving
                    if orphans:
                        violations.append(f"orphan keypoint ids after resync: {orphans}")
                for ferry_key, arr_key in ((_BBOX_INSTANCE_ID, "bboxes"), (_KP_INSTANCE_ID, "keypoints")):
                    if ferry_key in data and isinstance(data.get(arr_key), np.ndarray):
                        if len(data[ferry_key]) != data[arr_key].shape[0]:
                            violations.append(
                                f"ferry key {ferry_key!r} length {len(data[ferry_key])} != "
                                f"{arr_key} rows {data[arr_key].shape[0]}",
                            )

            mp.setattr(Compose, "_resync_instance_ids", asserting_resync)

            image, instances = self._instances()
            transforms = [self._build(n) for n in pre] + [self._build(mix)] + [self._build(n) for n in post]
            aug = A.Compose(
                transforms,
                bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=1),
                instance_binding=["masks", "bboxes"],
                seed=seed,
            )
            kwargs: dict[str, Any] = {"image": image, "instances": instances}
            if mix == "mosaic":
                kwargs["mosaic_metadata"] = self._mosaic_extras()
            else:
                kwargs["copy_paste_metadata"] = self._donors()

            aug(**kwargs)

            assert not violations, "\n".join(violations[:10])


class _MaskRowDroppingDualTransform(A.DualTransform):
    """Deliberately broken: returns one fewer mask row than bbox row to verify the
    `_resync_instance_ids` `RuntimeError` contract (Phase 6b).
    """

    _targets = A.HorizontalFlip._targets

    def __init__(self, p: float = 1.0) -> None:
        super().__init__(p=p)

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        return img

    def apply_to_mask(self, mask: np.ndarray, **params: Any) -> np.ndarray:
        return mask

    def apply_to_masks(self, masks: np.ndarray, **params: Any) -> np.ndarray:
        # Drop the last mask row without telling bboxes — the exact contract violation
        # `_resync_instance_ids` is supposed to catch.
        if len(masks) <= 1:
            return masks
        return masks[:-1]

    def apply_to_bboxes(self, bboxes: np.ndarray, **params: Any) -> np.ndarray:
        return bboxes

    def apply_to_keypoints(self, keypoints: np.ndarray, **params: Any) -> np.ndarray:
        return keypoints


class _PackedMaskChannelDroppingDualTransform(_MaskRowDroppingDualTransform):
    """Deliberately drop one packed mask channel without dropping its bbox row."""

    def apply_to_mask(self, mask: np.ndarray, **params: Any) -> np.ndarray:
        if mask.ndim < 3 or mask.shape[-1] <= 1:
            return mask
        return mask[..., :-1]


class TestStructuralInvariantContract:
    """Phase 6b: a transform whose `apply_to_masks` violates the row-alignment contract
    must surface as a `RuntimeError` from `_resync_instance_ids` in strict mode (the
    default), and as a `UserWarning` in legacy mode.
    """

    @staticmethod
    def _instances() -> tuple[np.ndarray, list[dict[str, Any]]]:
        image = _make_image()
        regions = [(0, 30, 0, 30), (40, 70, 40, 70)]
        return image, [
            {"mask": _make_mask(region=r), "bbox": np.array([r[2], r[0], r[3], r[1]], dtype=np.float32)}
            for r in regions
        ]

    def test_strict_mode_raises_runtime_error_on_mask_row_drop(self) -> None:
        image, instances = self._instances()
        aug = A.Compose(
            [_MaskRowDroppingDualTransform(p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["masks", "bboxes"],
            seed=0,
        )
        with pytest.raises(RuntimeError, match="Instance-binding invariant violated"):
            aug(image=image, instances=instances)

    def test_strict_mode_raises_runtime_error_on_packed_mask_channel_drop(self) -> None:
        image, instances = self._instances()
        aug = A.Compose(
            [_PackedMaskChannelDroppingDualTransform(p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            instance_binding=["mask", "bboxes"],
            seed=0,
        )

        with pytest.raises(RuntimeError, match=r"packed mask instance count=1 != len\(bboxes\)=2"):
            aug(image=image, instances=instances)


_VALID_INSTANCE = {
    "mask": np.ones((16, 16), dtype=np.uint8),
    "bbox": np.array([2, 2, 14, 14], dtype=np.float32),
    "keypoints": np.array([[4, 5]], dtype=np.float32),
}


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("bbox", [2, 2, 14, 14], r"\['bbox'\] must be a one-dimensional np\.ndarray.*got list"),
        ("bbox", np.array([[2, 2, 14, 14]], dtype=np.float32), r"\['bbox'\].*got array of shape \(1, 4\)"),
        ("keypoints", [[4, 5]], r"\['keypoints'\] must be a np\.ndarray of shape \(rows, columns\).*got list"),
        ("keypoints", [], r"\['keypoints'\].*got list"),
        ("keypoints", np.empty((0,), dtype=np.float32), r"\['keypoints'\].*got array of shape \(0,\)"),
    ],
)
def test_instance_annotations_require_numpy_arrays(key: str, value: Any, message: str) -> None:
    transform = A.Compose(
        [A.NoOp(p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=["masks", "bboxes", "keypoints"],
        telemetry=False,
    )
    instance = {**_VALID_INSTANCE, key: value}

    with pytest.raises(TypeError, match=message):
        transform(image=np.zeros((16, 16, 3), dtype=np.uint8), instances=[instance])


def test_instance_without_keypoints_uses_two_dimensional_empty_array() -> None:
    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=["masks", "bboxes", "keypoints"],
        telemetry=False,
    )
    instance = {**_VALID_INSTANCE, "keypoints": np.empty((0, 2), dtype=np.float32)}

    result = transform(image=np.zeros((16, 16, 3), dtype=np.uint8), instances=[instance])

    assert result["instances"][0]["keypoints"].shape == (0, 2)
    np.testing.assert_allclose(result["instances"][0]["bbox"], [2, 2, 14, 14])


_TILED_MODES = [cv2.BORDER_WRAP, cv2.BORDER_REFLECT_101, cv2.BORDER_REFLECT]
_BORDER_COPY_TRANSFORMS = [
    (A.Pad, {"padding": (150, 130)}),
    (A.CropAndPad, {"px": (70, 50, 60, -4), "keep_size": False}),
    (A.CropAndPad, {"px": (50, 40, 30, 20), "keep_size": True}),
    (A.RandomCrop, {"height": 220, "width": 260, "pad_if_needed": True}),
    (A.Affine, {"scale": (0.5, 0.5), "rotate": (25, 25)}),
    (A.SafeRotate, {"angle_range": (30, 30)}),
    (A.Rotate, {"angle_range": (25, 25), "crop_border": True}),
]


def _l_shaped_instances() -> list[dict[str, Any]]:
    first = _make_mask(96, 128, (10, 50, 8, 20)) | _make_mask(96, 128, (40, 50, 8, 50))
    second = _make_mask(96, 128, (60, 90, 90, 128))
    rows = [(first, [8, 10, 50, 50], [[12, 14], [45, 45]], "l"), (second, [90, 60, 128, 90], [[100, 70]], "rect")]
    return [
        {
            "mask": mask,
            "bbox": np.array(bbox, dtype=np.float32),
            "keypoints": np.array(keypoints, dtype=np.float32),
            "bbox_labels": {"label": label},
        }
        for mask, bbox, keypoints, label in rows
    ]


class _ExplicitRotate(A.SafeRotate):
    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        matrix: np.ndarray,
        scale: dict[str, float],
        shape: tuple[int, int],
        output_shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        return super().apply_to_keypoints(keypoints.copy(), matrix, scale, shape, output_shape)


class _StrideRotate(A.SafeRotate):
    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        sample = super().sample_parameters(params, data, targets, sampling)
        return SampledParams(params={**sample.params, "stride": 2})


@pytest.mark.parametrize("rotate", [A.SafeRotate, _ExplicitRotate, _StrideRotate])
@pytest.mark.parametrize(("border_mode", "expected_count"), [(cv2.BORDER_REFLECT, 5), (cv2.BORDER_WRAP, 4)])
def test_safe_rotate_bound_border_copies_keep_keypoints(
    border_mode: int, expected_count: int, rotate: type[A.SafeRotate]
) -> None:
    # At 15 degrees the second tile above this frame can retain a clipped box
    # even though its keypoint lands outside the image. No mask should cull it.
    image = _make_image(16, 64)
    box = np.array([0, 12, 16, 16], dtype=np.float32)
    point = np.array([[8, 14]], dtype=np.float32)
    transform = rotate(angle_range=(15, 15), border_mode=border_mode, p=1)
    boxes = A.Compose([transform], bbox_params=A.BboxParams("pascal_voc"))(image=image, bboxes=box[None])["bboxes"]
    bound = A.Compose(
        [transform],
        bbox_params=A.BboxParams("pascal_voc"),
        keypoint_params=A.KeypointParams("xy", label_fields=["name"]),
        instance_binding=["bboxes", "keypoints"],
    )
    instance = {"bbox": box, "keypoints": point, "keypoint_labels": {"name": ["tip"]}}

    copies = bound(image=image, instances=[instance])["instances"]

    assert len(copies) == len(boxes) == expected_count
    assert copies[0]["bbox"][3] < 1
    # Rotate (8, 14 - 2 * 16) about (31.5, 7.5), then scale the offsets by 64/65 and 16/32.
    np.testing.assert_allclose(copies[0]["keypoints"], [[2.651613, -1.774431]], rtol=0, atol=1e-5)
    for copy, expected_box in zip(copies, boxes, strict=True):
        np.testing.assert_allclose(copy["bbox"], expected_box)
        assert copy["keypoints"].shape == (1, 2)
        assert list(copy["keypoint_labels"]["name"]) == ["tip"]


@pytest.mark.parametrize("rotate", [A.SafeRotate, _ExplicitRotate, _StrideRotate])
@pytest.mark.parametrize("angle", [0, 1e-7, 1.55e-7, -1.55e-7, 2e-7])
def test_safe_rotate_bound_copies_near_identity(angle: float, rotate: type[A.SafeRotate]) -> None:
    # For ±1.55e-7 only the pixel matrix falls within the identity tolerance.
    transform = A.Compose(
        [rotate(angle_range=(angle, angle), border_mode=cv2.BORDER_REFLECT_101, p=1)],
        bbox_params=A.BboxParams("pascal_voc"),
        keypoint_params=A.KeypointParams("xy"),
        instance_binding=["bboxes", "keypoints"],
    )
    instance = {"bbox": np.array([0, 2, 2, 5], np.float32), "keypoints": np.array([[0, 3]], np.float32)}

    copies = transform(image=_make_image(8, 8), instances=[instance])["instances"]

    # The left reflection shares pixel zero with the original.
    expected_boxes = [[0, 2, 2, 5]] if abs(angle) <= 1e-7 else [[0, 2, 1, 5], [0, 2, 2, 5]]
    np.testing.assert_allclose([copy["bbox"] for copy in copies], expected_boxes, rtol=0, atol=1e-6)
    for copy in copies:
        np.testing.assert_allclose(copy["keypoints"], [[0, 3]], rtol=0, atol=1e-6)


def test_safe_rotate_bound_quarter_turn_keeps_shared_edge_point() -> None:
    transform = A.Compose(
        [A.SafeRotate(angle_range=(-90, -90), border_mode=cv2.BORDER_REFLECT_101, p=1)],
        bbox_params=A.BboxParams("pascal_voc"),
        keypoint_params=A.KeypointParams("xy"),
        instance_binding=["bboxes", "keypoints"],
    )
    instance = {"bbox": np.array([0, 2, 5, 7], np.float32), "keypoints": np.array([[0, 3]], np.float32)}

    copies = transform(image=_make_image(10, 100), instances=[instance])["instances"]

    assert len(copies) == 2
    for copy in copies:
        np.testing.assert_allclose(copy["keypoints"], [[64.5, -0.45]], rtol=0, atol=1e-5)


@pytest.mark.parametrize("mask_target", ["mask", "masks"])
@pytest.mark.parametrize("border_mode", _TILED_MODES)
@pytest.mark.parametrize("rotation", [A.SafeRotate, _ExplicitRotate])
def test_safe_rotate_mask_bound_keypoints_and_free_alias(
    mask_target: str, border_mode: int, rotation: type[A.SafeRotate]
) -> None:
    image = _make_image(8, 64)
    points = np.array([[0, 1e38], [1, 1]], np.float32)
    instance = {"mask": _make_mask(8, 64, (0, 6, 0, 8)), "keypoints": points.copy()}
    rotate = rotation(angle_range=(90, 90), border_mode=border_mode, p=1)
    free = A.Compose([rotate], keypoint_params=A.KeypointParams("xy", remove_invisible=False))
    bound = A.Compose(
        [rotate],
        keypoint_params=A.KeypointParams("xy"),
        instance_binding=[mask_target, "keypoints"],
        additional_targets={"spare": "keypoints"},
    )

    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        expected = free(image=image, keypoints=points.copy())["keypoints"]
        result = bound(image=image, instances=[instance], spare=points.copy())

    np.testing.assert_array_equal(result["spare"], expected)
    # Border copies stay in the same mask. Only its original row needs the fallback.
    (survivor,) = result["instances"]
    retained = survivor["keypoints"]
    original = retained[:, 1] == points[0, 1]
    np.testing.assert_array_equal(retained[original], points[:1])
    np.testing.assert_array_equal(retained[~original], expected)


@pytest.mark.parametrize("mask_target", ["mask", "masks"])
@pytest.mark.parametrize("border_mode", _TILED_MODES)
def test_safe_rotate_preserves_mask_bound_keypoints_after_overflow(mask_target: str, border_mode: int) -> None:
    image = _make_image(8, 64)
    points = np.array([[0, 1e38], [1, 1]], np.float32)
    instance = {
        "mask": _make_mask(8, 64, (0, 6, 0, 8)),
        "keypoints": points.copy(),
        "keypoint_labels": {"name": ["far", "near"]},
    }
    pipeline = A.ReplayCompose(
        [
            A.SafeRotate(angle_range=(90, 90), border_mode=cv2.BORDER_CONSTANT, p=1),
            A.SafeRotate(angle_range=(0, 0), border_mode=border_mode, p=1),
        ],
        keypoint_params=A.KeypointParams("xy", label_fields=["name"]),
        instance_binding=[mask_target, "keypoints"],
    )

    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        result = pipeline(image=image, instances=[instance])
    with np.errstate(over="raise", invalid="raise"), pytest.warns(UserWarning, match="SafeRotate"):
        replay = A.ReplayCompose.replay(result["replay"], image=image.copy(), instances=[instance])

    for output in (result, replay):
        (survivor,) = output["instances"]
        assert list(survivor["keypoint_labels"]["name"]) == ["far", "near"]
        # Keep the original when the quarter turn cannot represent its position. Transform its neighbor normally.
        np.testing.assert_array_equal(survivor["keypoints"][0], points[0])
        np.testing.assert_array_equal(survivor["keypoints"][1], [11.5, 7.3125])
    np.testing.assert_array_equal(instance["keypoints"], points)


@pytest.mark.parametrize("mask_target", ["mask", "masks"])
@pytest.mark.parametrize("border_mode", _TILED_MODES)
@pytest.mark.parametrize(("transform_class", "kwargs"), _BORDER_COPY_TRANSFORMS)
def test_border_copies_become_separate_instances(
    transform_class: type[A.DualTransform],
    kwargs: dict[str, Any],
    border_mode: int,
    mask_target: str,
) -> None:
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    transform = transform_class(**kwargs, border_mode=border_mode, p=1.0)
    bound = A.Compose(
        [transform],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["label"]),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=[mask_target, "bboxes", "keypoints"],
        seed=137,
    )
    result = bound(image=image, instances=_l_shaped_instances())
    # OpenCV can round one nearest-neighbor pixel differently for a packed mask, so compare the same layout.
    source_masks = [i["mask"] for i in _l_shaped_instances()]
    plain_input = (
        {"mask": np.stack(source_masks, axis=-1)} if mask_target == "mask" else {"masks": np.stack(source_masks)}
    )
    plain = A.Compose([transform], seed=137)(image=image, **plain_input)

    instances = result["instances"]
    assert len(instances) >= 2
    height, width = result["image"].shape[:2]
    keypoint_counts = {"l": 2, "rect": 1}
    for instance in instances:
        mask = np.asarray(instance["mask"]).squeeze()
        rows, cols = np.nonzero(mask)
        x_min, y_min, x_max, y_max = instance["bbox"][:4]
        assert x_min - 2 <= cols.min() <= cols.max() + 1 <= x_max + 2
        assert y_min - 2 <= rows.min() <= rows.max() + 1 <= y_max + 2
        keypoints = np.asarray(instance["keypoints"])
        assert len(keypoints) == keypoint_counts[instance["bbox_labels"]["label"]]
        for x, y in keypoints[:, :2]:
            if 3 <= x < width - 3 and 3 <= y < height - 3:
                assert mask[int(y) - 3 : int(y) + 4, int(x) - 3 : int(x) + 4].any()
    union = np.any([np.asarray(i["mask"]).squeeze() > 0 for i in instances], axis=0)
    expected = plain[mask_target].any(axis=-1 if mask_target == "mask" else 0)
    assert not (union & ~expected).any()
    assert (expected & ~union).sum() <= 60


@pytest.mark.parametrize("border_mode", _TILED_MODES)
def test_border_copies_in_bound_video_and_tensor_pipelines(border_mode: int) -> None:
    pipeline = A.Compose(
        [A.Pad(padding=100, border_mode=border_mode, p=1.0), A.ToTensorV2()],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["label"]),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        instance_binding=["masks", "bboxes", "keypoints"],
        frame_binding=["images", "frame_annotations"],
    )
    instances = _l_shaped_instances()
    result = pipeline(
        images=np.zeros((2, 96, 128, 3), dtype=np.uint8),
        frame_annotations=[{"instances": instances[:1]}, {"instances": instances[1:]}],
    )

    for frame, label in zip(result["frame_annotations"], ["l", "rect"], strict=True):
        copies = frame["instances"]
        assert len(copies) > 1
        for instance in copies:
            assert instance["bbox_labels"]["label"] == label
            rows, cols = np.nonzero(np.asarray(instance["mask"]).squeeze())
            x_min, y_min, x_max, y_max = instance["bbox"][:4]
            assert x_min - 2 <= cols.min() <= cols.max() + 1 <= x_max + 2
            assert y_min - 2 <= rows.min() <= rows.max() + 1 <= y_max + 2


@pytest.mark.parametrize("border_mode", _TILED_MODES)
@pytest.mark.parametrize(
    "transform_class_and_kwargs",
    [
        (A.Pad, {"padding": 60}),
        (A.Affine, {"scale": (0.5, 0.5)}),
        (A.CenterCrop, {"height": 90, "width": 300, "pad_if_needed": True}),
    ],
)
def test_border_modes_respect_remove_invisible(
    border_mode: int,
    transform_class_and_kwargs: tuple[type[A.DualTransform], dict[str, Any]],
) -> None:
    transform_class, kwargs = transform_class_and_kwargs
    outside = [-100.0, 48.0]
    results = {}
    for mode in (border_mode, cv2.BORDER_CONSTANT):
        pipeline = A.Compose(
            [transform_class(**kwargs, border_mode=mode, p=1.0)],
            keypoint_params=A.KeypointParams(coord_format="xy", remove_invisible=False),
        )
        results[mode] = pipeline(image=_make_image(96, 128), keypoints=np.array([outside], dtype=np.float32))

    result = results[border_mode]
    source = results[cv2.BORDER_CONSTANT]["keypoints"]
    height, width = result["image"].shape[:2]
    points = result["keypoints"][:, :2]
    assert np.isclose(points, source[:, :2]).all(axis=1).any()
    copies = points[~np.isclose(points, source[:, :2]).all(axis=1)]
    assert ((copies >= -0.5) & (copies <= [width - 0.5, height - 0.5])).all()


@pytest.mark.parametrize("border_mode", _TILED_MODES)
def test_crop_padding_treats_mask_stacks_like_images(border_mode: int) -> None:
    image = _make_image(32, 40)
    result = A.Compose(
        [A.CenterCrop(height=90, width=100, pad_if_needed=True, border_mode=border_mode, p=1.0)],
    )(image=image, images=image[None], masks=np.moveaxis(image, -1, 0))

    np.testing.assert_array_equal(result["images"][0], result["image"])
    np.testing.assert_array_equal(np.moveaxis(result["masks"], 0, -1), result["image"])


@pytest.mark.parametrize("border_mode", _TILED_MODES)
def test_border_copies_with_aliased_bboxes(border_mode: int) -> None:
    pipeline = A.Compose(
        [A.Pad(padding=100, border_mode=border_mode, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["label"]),
        instance_binding=["masks", "bboxes"],
        additional_targets={"other_boxes": "bboxes"},
    )
    instances = [{k: v for k, v in i.items() if k != "keypoints"} for i in _l_shaped_instances()]
    result = pipeline(
        image=np.zeros((96, 128, 3), dtype=np.uint8),
        instances=instances,
        other_boxes=np.array([[10, 10, 30, 30, 7], [40, 40, 60, 60, 8]], dtype=np.float32),
    )

    assert len(result["instances"]) > 2
    assert {i["bbox_labels"]["label"] for i in result["instances"]} == {"l", "rect"}
    assert set(result["other_boxes"][:, -1]) == {7.0, 8.0}


def test_resized_border_copies_keep_the_masks_that_nearest_resizing_samples() -> None:
    def column_instance(column: int, label: str) -> dict[str, Any]:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[3:7, column] = 1
        return {
            "mask": mask,
            "bbox": np.array([column, 3, column + 1, 7], dtype=np.float32),
            "bbox_labels": {"label": label},
        }

    transform = A.CropAndPad(px=(0, 1, 0, 0), border_mode=cv2.BORDER_WRAP, keep_size=True, p=1.0)
    result = A.Compose(
        [transform],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["label"]),
        instance_binding=["mask", "bboxes"],
        seed=0,
    )(image=np.zeros((10, 10, 3), dtype=np.uint8), instances=[column_instance(0, "a"), column_instance(9, "b")])
    plain = A.Compose([transform], seed=0)(
        image=np.zeros((10, 10, 3), dtype=np.uint8),
        mask=np.stack([column_instance(0, "a")["mask"], column_instance(9, "b")["mask"]], axis=-1),
    )["mask"]

    expected = {"a": plain[..., 0], "b": plain[..., 1]}
    assert {instance["bbox_labels"]["label"] for instance in result["instances"]} == set(expected)
    for instance in result["instances"]:
        actual = np.asarray(instance["mask"]).squeeze() > 0
        np.testing.assert_array_equal(actual, expected[instance["bbox_labels"]["label"]] > 0)


@pytest.mark.parametrize("binding", ["mask", "masks"])
def test_crop_and_pad_keeps_masks_aligned_when_the_crop_removes_a_leading_instance(binding: str) -> None:
    def instance(x_min: int, label: str) -> dict[str, Any]:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:20, x_min : x_min + 10] = 1
        return {
            "mask": mask,
            "bbox": np.array([x_min, 10, x_min + 10, 20], dtype=np.float32),
            "bbox_labels": {"label": label},
        }

    result = A.Compose(
        [A.CropAndPad(px=(0, 1, 0, -50), border_mode=cv2.BORDER_WRAP, keep_size=False, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["label"]),
        instance_binding=[binding, "bboxes"],
        seed=0,
    )(image=np.zeros((100, 100, 3), dtype=np.uint8), instances=[instance(10, "removed"), instance(60, "kept")])

    assert [item["bbox_labels"]["label"] for item in result["instances"]] == ["kept"]
    assert np.asarray(result["instances"][0]["mask"]).sum() == 100


@pytest.mark.parametrize("instance_count", [0, 1])
@pytest.mark.parametrize(
    ("transform", "metadata_key", "metadata", "added"),
    [
        (
            A.CopyAndPaste(p=1),
            "copy_paste_metadata",
            [{"image": _make_image(8, 8), "mask": np.ones((8, 8), np.uint8)}],
            1,
        ),
        (
            A.Mosaic(grid_yx=(2, 2), target_size=(100, 100), cell_shape=(100, 100), p=1),
            "mosaic_metadata",
            [
                {
                    "image": _make_image(),
                    "masks": _make_mask(region=(20, 60, 20, 60))[None],
                    "bboxes": np.array([[20, 20, 60, 60]]),
                }
            ]
            * 3,
            3,
        ),
    ],
    ids=["copy_paste", "mosaic"],
)
def test_packed_mask_binding_with_transforms_that_add_instances(
    instance_count: int,
    transform: A.BasicTransform,
    metadata_key: str,
    metadata: list[dict[str, Any]],
    added: int,
) -> None:
    pipeline = A.Compose(
        [A.OneOf([transform], p=1)],
        instance_binding=["mask", "bboxes"],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        seed=137,
    )
    instance = {"mask": _make_mask(region=(20, 60, 20, 60)), "bbox": np.array([20, 20, 60, 60], np.float32)}

    result = pipeline(image=_make_image(), instances=[instance] * instance_count, **{metadata_key: metadata})

    assert len(result["instances"]) >= added
    assert all(item["mask"].shape[:2] == (100, 100) and item["mask"].any() for item in result["instances"])
