import enum
import warnings
from typing import Any
from unittest import mock
from unittest.mock import MagicMock, Mock, call, patch

import cv2
import numpy as np
import pytest

import albumentations as A
from albumentations.core.bbox_utils import check_bboxes
from albumentations.core.composition import (
    BaseCompose,
    BboxParams,
    Compose,
    KeypointParams,
    OneOf,
    OneOrOther,
    RandomOrder,
    ReplayCompose,
    Sequential,
    SomeOf,
)
from albumentations.core.invocation import SamplingContext
from albumentations.core.label_manager import LabelManager, has_values_beyond_float32, restore_label_array
from albumentations.core.transform_params import SampledParams, TargetSet
from albumentations.core.transforms_interface import DualTransform, ImageOnlyTransform, NoOp
from tests.conftest import (
    IMAGES,
    SQUARE_UINT8_IMAGE,
)
from tests.helpers import TransformTestHelper

from .utils import (
    get_primary_2d_transform_params,
    get_primary_dual_transform_params,
    get_primary_filtered_transform_params,
    get_primary_image_only_transform_params,
    set_seed,
)


def test_one_or_other():
    first = MagicMock()
    second = MagicMock()
    augmentation = OneOrOther(first, second, p=1)
    image = np.ones((8, 8))
    augmentation(image=image)
    assert first.called != second.called


def test_compose():
    first = MagicMock(available_keys={"image"})
    second = MagicMock(available_keys={"image"})
    augmentation = Compose([first, second], p=1)
    image = np.ones((8, 8))
    augmentation(image=image)
    assert first.called
    assert second.called


@pytest.mark.parametrize("with_mask", [False, True], ids=["image", "image-and-mask"])
def test_empty_compose_returns_original_arrays(with_mask: bool) -> None:
    image = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)[:, 1:-1]
    targets = {"image": image}
    if with_mask:
        targets["mask"] = np.eye(*image.shape[:2], dtype=np.uint8, order="F")
    expected = {name: array.copy() for name, array in targets.items()}

    pipeline = Compose([])
    with patch.object(pipeline, "_new_invocation_context") as new_invocation:
        result = pipeline(**targets)

    new_invocation.assert_not_called()
    for name, original in targets.items():
        assert result[name] is original
        np.testing.assert_array_equal(result[name], expected[name])


@pytest.mark.parametrize("probability", [1.0, 0.5])
def test_direct_call_to_nested_empty_compose_preserves_optional_channels(probability: float) -> None:
    inner = Compose([], p=probability)
    Compose([inner])  # Register it as a child before calling it directly.
    image = np.arange(24, dtype=np.uint8).reshape(4, 6)
    mask = np.eye(*image.shape, dtype=np.uint8, order="F")
    expected_image = image.copy()
    expected_mask = mask.copy()

    ordinary = inner(image=image, mask=mask, invocation_seed=137)
    assert ordinary["image"] is image
    assert ordinary["mask"] is mask
    np.testing.assert_array_equal(ordinary["image"], expected_image)
    np.testing.assert_array_equal(ordinary["mask"], expected_mask)

    traced = inner.run_with_trace(image=image, mask=mask, invocation_seed=137)
    assert [(record.node_path, record.status) for record in traced.records] == [((), "applied")]
    assert traced.data["image"] is image
    assert traced.data["mask"] is mask
    np.testing.assert_array_equal(traced.data["image"], expected_image)
    np.testing.assert_array_equal(traced.data["mask"], expected_mask)


@pytest.mark.parametrize(
    ("probability", "force_apply", "status", "labels"),
    [(1.0, False, "applied", [2]), (0.0, False, "skipped_probability", [1, 2]), (0.0, True, "applied", [2])],
)
def test_empty_compose_preserves_root_processing(
    probability: float,
    force_apply: bool,
    status: str,
    labels: list[int],
) -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8, order="F")
    with pytest.warns(UserWarning, match="Got processor"):
        pipeline = Compose(
            [],
            p=probability,
            bbox_params=BboxParams("pascal_voc", min_area=4, label_fields=["labels"]),
            additional_targets={"other_mask": "mask"},
            save_applied_params=True,
        )

    other_mask = mask.copy(order="F")
    targets = {
        "image": image,
        "mask": mask,
        "other_mask": other_mask,
        "bboxes": np.array([[0, 0, 1, 1], [0, 0, 3, 3]], dtype=np.float32),
        "labels": [1, 2],
    }
    traced = pipeline.run_with_trace(**targets, force_apply=force_apply)

    assert [record.status for record in traced.records] == [status]
    for result in (pipeline(**targets, force_apply=force_apply), traced.data):
        assert result["labels"] == labels
        assert result["applied_transforms"] == []
        assert result["mask"] is mask
        assert result["other_mask"] is other_mask


@pytest.mark.parametrize("target_as_params", ([], ["image"], ["image", "mask"], ["image", "mask", "keypoints"]))
def test_one_of(target_as_params):
    transforms = [
        Mock(
            p=1,
            side_effect=lambda **kwargs: {"image": kwargs["image"]},
            available_keys={"image"},
            targets_as_params=target_as_params,
        )
        for _ in range(10)
    ]
    augmentation = OneOf(transforms, p=1)
    image = np.ones((8, 8))
    result = augmentation(image=image)
    assert sum(transform.call_count for transform in transforms) == 1
    np.testing.assert_array_equal(result["image"], image)


@pytest.mark.parametrize("N", [0, 1, 2, 5, 10, 12])
@pytest.mark.parametrize("replace", [True, False])
@pytest.mark.parametrize("target_as_params", ([], ["image"], ["image", "mask"], ["image", "mask", "keypoints"]))
@pytest.mark.parametrize("aug", [SomeOf, RandomOrder])
def test_n_of(N, replace, target_as_params, aug):
    """Test for SomeOf and RandomOrder"""
    transforms = [
        Mock(
            p=1,
            side_effect=lambda **kw: {"image": kw["image"]},
            available_keys={"image"},
            targets_as_params=target_as_params,
        )
        for _ in range(10)
    ]
    augmentation = aug(transforms, N, p=1, replace=replace)
    image = np.ones((8, 8))
    augmentation(image=image)
    call_count = sum([transform.call_count for transform in transforms])
    if not replace:
        expected_count = min(N, 10)
        assert call_count == expected_count
        assert len([transform for transform in transforms if transform.called]) == call_count
    else:
        assert call_count == N


@pytest.mark.parametrize("target_as_params", ([], ["image"], ["image", "mask"], ["image", "mask", "keypoints"]))
def test_sequential(target_as_params):
    transforms = [
        Mock(side_effect=lambda **kw: kw, available_keys={"image"}, targets_as_params=target_as_params)
        for _ in range(10)
    ]
    augmentation = Sequential(transforms, p=1)
    image = np.ones((8, 8))
    augmentation(image=image)
    assert len([transform for transform in transforms if transform.called]) == len(transforms)


@pytest.mark.parametrize("image", IMAGES)
def test_image_only_transform(image):
    mask = image.copy()
    _height, _width = image.shape[:2]
    with mock.patch.object(ImageOnlyTransform, "apply") as mocked_apply:
        with mock.patch.object(
            ImageOnlyTransform,
            "sample_parameters",
            return_value=SampledParams(params={"interpolation": cv2.INTER_LINEAR}),
        ):
            aug = ImageOnlyTransform(p=1)
            data = aug(image=image, mask=mask)
            mocked_apply.assert_called_once_with(
                image,
                interpolation=cv2.INTER_LINEAR,
                shape=image.shape,
            )
            np.testing.assert_array_equal(data["mask"], mask)


@pytest.mark.parametrize(
    ("handler_name", "shape"),
    [
        ("apply_to_images", (2, 5, 7, 1)),
        ("apply_to_volume", (2, 5, 7, 1)),
    ],
)
def test_base_batch_handlers_forward_positional_parameters(handler_name: str, shape: tuple[int, ...]) -> None:
    class TransformWithRequiredArguments(DualTransform):
        def apply(self, image: np.ndarray, multiplier: int, offset: int, **params: Any) -> np.ndarray:
            return image * multiplier + offset

    source = np.ones(shape, dtype=np.int16)
    actual = getattr(TransformWithRequiredArguments(p=1.0), handler_name)(source, 2, 137)

    np.testing.assert_array_equal(actual, source * 2 + 137)


@pytest.mark.parametrize("image", IMAGES)
def test_dual_transform(image):
    mask = image.copy()

    with mock.patch.object(DualTransform, "apply") as mocked_apply:
        with mock.patch.object(DualTransform, "sample_parameters", return_value=SampledParams(params={})):
            aug = DualTransform(p=1)
            aug(image=image, mask=mask)

            calls = mocked_apply.call_args_list
            assert len(calls) == 2  # Should be called twice

            # Check each call has correct structure
            for call_args in calls:
                args, kwargs = call_args

                # Check kwargs contain correct keys and values
                assert "shape" in kwargs
                assert kwargs["shape"] == image.shape

                # Check input array is either image or mask
                input_array = args[0]
                assert np.array_equal(input_array, image) or np.array_equal(input_array, mask)


@pytest.mark.parametrize("image", IMAGES)
def test_additional_targets(image):
    mask = image.copy()
    image_call = call(
        image,
        interpolation=cv2.INTER_LINEAR,
        shape=image.shape,
    )
    image2_call = call(
        mask,
        interpolation=cv2.INTER_LINEAR,
        shape=mask.shape,
    )
    with mock.patch.object(DualTransform, "apply") as mocked_apply:
        with mock.patch.object(
            DualTransform,
            "sample_parameters",
            return_value=SampledParams(params={"interpolation": cv2.INTER_LINEAR}),
        ):
            aug = DualTransform(p=1)
            aug.add_targets({"image2": "image"})
            aug(image=image, image2=mask)
            mocked_apply.assert_has_calls([image_call, image2_call], any_order=True)


def test_check_bboxes_with_correct_values():
    check_bboxes(np.array([[0.1, 0.5, 0.8, 1.0, 1], [0.2, 0.5, 0.5, 0.6, 99]]))


def test_check_bboxes_with_values_less_than_zero():
    with pytest.raises(ValueError) as exc_info:
        check_bboxes(np.array([[0.2, 0.5, 0.5, 0.6, 99], [-0.1, 0.5, 0.8, 1.0, 0]]))
    message = "Expected x_min for bbox [-0.1  0.5  0.8  1.   0. ] to be in the range [0.0, 1.0], got -0.1."
    assert str(exc_info.value) == message


def test_check_bboxes_with_values_greater_than_one():
    with pytest.raises(ValueError) as exc_info:
        check_bboxes(np.array([[0.2, 0.5, 1.5, 0.6, 99], [0.1, 0.5, 0.8, 1.0, 0]]))
    message = "Expected x_max for bbox [ 0.2  0.5  1.5  0.6 99. ] to be in the range [0.0, 1.0], got 1.5."
    assert str(exc_info.value) == message


def test_check_bboxes_with_end_greater_that_start():
    with pytest.raises(ValueError) as exc_info:
        check_bboxes(np.array([[0.8, 0.5, 0.7, 0.6, 99], [0.1, 0.5, 0.8, 1.0, 0]]))
    message = "x_max is less than or equal to x_min for bbox [ 0.8  0.5  0.7  0.6 99. ]."
    assert str(exc_info.value) == message


def test_deterministic_oneof() -> None:
    """Test ReplayCompose determinism with OneOf using random images."""
    import hypothesis.strategies as st
    from hypothesis import given, settings
    from hypothesis.extra import numpy as npst

    @given(npst.arrays(dtype=np.uint8, shape=(8, 8, 3), elements=st.integers(0, 255)))
    @settings(max_examples=20, deadline=2000)
    def property_test(image):
        aug = ReplayCompose([OneOf([A.HorizontalFlip(p=1), A.Blur(p=1)])], p=1)
        image2 = np.copy(image)
        data = aug(image=image)
        assert "replay" in data
        data2 = ReplayCompose.replay(data["replay"], image=image2)
        np.testing.assert_array_equal(data["image"], data2["image"])

    property_test()


def test_deterministic_one_or_other() -> None:
    """Test ReplayCompose determinism with OneOrOther using random images."""
    import hypothesis.strategies as st
    from hypothesis import given, settings
    from hypothesis.extra import numpy as npst

    @given(npst.arrays(dtype=np.uint8, shape=(8, 8, 3), elements=st.integers(0, 255)))
    @settings(max_examples=20, deadline=2000)
    def property_test(image):
        aug = ReplayCompose([OneOrOther(A.HorizontalFlip(p=1), A.Blur(p=1))], p=1)
        image2 = np.copy(image)
        data = aug(image=image)
        assert "replay" in data
        data2 = ReplayCompose.replay(data["replay"], image=image2)
        np.testing.assert_array_equal(data["image"], data2["image"])

    property_test()


def test_deterministic_sequential() -> None:
    """Test ReplayCompose determinism with Sequential using random images."""
    import hypothesis.strategies as st
    from hypothesis import given, settings
    from hypothesis.extra import numpy as npst

    @given(npst.arrays(dtype=np.uint8, shape=(8, 8, 3), elements=st.integers(0, 255)))
    @settings(max_examples=20, deadline=2000)
    def property_test(image):
        aug = ReplayCompose([Sequential([A.HorizontalFlip(p=1), A.Blur(p=1)])], p=1)
        image2 = np.copy(image)
        data = aug(image=image)
        assert "replay" in data
        data2 = ReplayCompose.replay(data["replay"], image=image2)
        np.testing.assert_array_equal(data["image"], data2["image"])

    property_test()


def test_replay_compose_reproducibility():
    image = (np.random.random((8, 8)) * 255).astype(np.uint8)
    aug1 = A.ReplayCompose([A.MultiplicativeNoise((0.7, 1.3), p=1.0), A.HorizontalFlip(p=0.5)], seed=137)
    actual1 = aug1(image=image)["image"]

    aug2 = A.ReplayCompose([A.MultiplicativeNoise((0.7, 1.3), p=1.0), A.HorizontalFlip(p=0.5)], seed=137)
    actual2 = aug2(image=image)["image"]

    np.testing.assert_allclose(actual1, actual2)

    aug3 = A.ReplayCompose([A.MultiplicativeNoise((0.7, 1.3), p=1.0), A.HorizontalFlip(p=0.5)], seed=17)
    actual3 = aug3(image=image)["image"]

    assert not np.array_equal(actual1, actual3)


def test_named_args():
    image = np.empty([100, 100, 3], dtype=np.uint8)
    aug = A.HorizontalFlip(p=1)

    with pytest.raises(TypeError) as exc_info:
        aug(image)
    assert str(exc_info.value) == (
        "You have to pass data to augmentations as named arguments, for example: aug(image=image)"
    )


@pytest.mark.parametrize(
    ["targets", "additional_targets", "err_message"],
    [
        [{"image": None}, None, "image must be a NumPy array or torch.Tensor"],
        [
            {"image": np.empty([100, 100, 3], np.uint8), "mask": None},
            None,
            "mask must be a NumPy array or torch.Tensor",
        ],
        [
            {"images": [np.empty([100, 100, 3], np.uint8)]},
            None,
            "images must be a NumPy array or torch.Tensor",
        ],
        [
            {"masks": [np.empty([100, 100], np.uint8)]},
            None,
            "masks must be a NumPy array or torch.Tensor",
        ],
        [
            {"image": np.empty([100, 100, 3], np.uint8), "image1": None},
            {"image1": "image"},
            "image1 must be a NumPy array or torch.Tensor",
        ],
        [
            {"image": np.empty([100, 100, 3], np.uint8), "mask1": None},
            {"mask1": "mask"},
            "mask1 must be a NumPy array or torch.Tensor",
        ],
    ],
)
def test_targets_type_check(targets, additional_targets, err_message):
    aug = Compose([A.NoOp()], additional_targets=additional_targets, strict=True)

    with pytest.raises(TypeError) as exc_info:
        aug(**targets)
    assert str(exc_info.value).startswith(err_message)

    aug = Compose([A.NoOp()], strict=True)
    aug.add_targets(additional_targets)
    with pytest.raises(TypeError) as exc_info:
        aug(**targets)
    assert str(exc_info.value).startswith(err_message)


@pytest.mark.parametrize(
    ["targets", "bbox_params", "keypoint_params", "expected"],
    [
        [
            {"keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]]},
            None,
            KeypointParams("xy", check_each_transform=False),
            {"keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25},
        ],
        [
            {"keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]]},
            None,
            KeypointParams("xy", check_each_transform=True),
            {"keypoints": np.array([[10, 10]]) + 25},
        ],
        [
            {"bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]]},
            BboxParams("pascal_voc", check_each_transform=False),
            None,
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]]},
        ],
        [
            {"bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]]},
            BboxParams("pascal_voc", check_each_transform=True),
            None,
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]]},
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=True),
            KeypointParams("xy", check_each_transform=True),
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]], "keypoints": np.array([[10, 10]]) + 25},
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=False),
            KeypointParams("xy", check_each_transform=True),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]],
                "keypoints": np.array([[10, 10]]) + 25,
            },
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=True),
            KeypointParams("xy", check_each_transform=False),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]],
                "keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25,
            },
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=False),
            KeypointParams("xy", check_each_transform=False),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]],
                "keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25,
            },
        ],
    ],
)
def test_check_each_transform(targets, bbox_params, keypoint_params, expected):
    image = np.empty([100, 100], dtype=np.uint8)
    augs = Compose(
        [A.Crop(0, 0, 50, 50), A.PadIfNeeded(100, 100, border_mode=cv2.BORDER_CONSTANT, fill=0)],
        bbox_params=bbox_params,
        keypoint_params=keypoint_params,
        seed=137,
    )
    res = augs(image=image, **{key: np.array(value, dtype=np.float32) for key, value in targets.items()})

    for key, item in expected.items():
        np.testing.assert_allclose(np.array(item), np.array(res[key]), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ["targets", "bbox_params", "keypoint_params", "expected"],
    [
        [
            {"keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]]},
            None,
            KeypointParams("xy", check_each_transform=False),
            {"keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25},
        ],
        [
            {"keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]]},
            None,
            KeypointParams("xy", check_each_transform=True),
            {"keypoints": np.array([[10, 10]]) + 25},
        ],
        [
            {"bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]]},
            BboxParams("pascal_voc", check_each_transform=False),
            None,
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]]},
        ],
        [
            {"bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]]},
            BboxParams("pascal_voc", check_each_transform=True),
            None,
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]]},
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=True),
            KeypointParams("xy", check_each_transform=True),
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]], "keypoints": np.array([[10, 10]]) + 25},
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=False),
            KeypointParams("xy", check_each_transform=True),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]],
                "keypoints": np.array([[10, 10]]) + 25,
            },
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=True),
            KeypointParams("xy", check_each_transform=False),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]],
                "keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25,
            },
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=False),
            KeypointParams("xy", check_each_transform=False),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]],
                "keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25,
            },
        ],
    ],
)
def test_check_each_transform_compose(targets, bbox_params, keypoint_params, expected):
    """Test if compose inside compose"""
    image = np.empty([100, 100], dtype=np.uint8)

    augs = Compose(
        [Compose([A.Crop(0, 0, 50, 50), A.PadIfNeeded(100, 100, border_mode=cv2.BORDER_CONSTANT, fill=0)])],
        bbox_params=bbox_params,
        keypoint_params=keypoint_params,
        seed=137,
    )
    res = augs(image=image, **{key: np.array(value, dtype=np.float32) for key, value in targets.items()})

    for key, item in expected.items():
        np.testing.assert_allclose(np.array(item), np.array(res[key]), rtol=1e-6, atol=1e-6)


def test_nested_compose_reuses_the_root_preprocess_and_postprocess_boundary() -> None:
    nested = Compose([A.NoOp(p=1.0)], seed=137)
    pipeline = Compose([nested], seed=137)
    image = np.zeros((5, 7, 3), dtype=np.uint8)

    with mock.patch.object(nested, "preprocess", wraps=nested.preprocess) as preprocess:
        with mock.patch.object(nested, "postprocess", wraps=nested.postprocess) as postprocess:
            result = pipeline(image=image)

    np.testing.assert_array_equal(result["image"], image)
    preprocess.assert_not_called()
    postprocess.assert_not_called()


@pytest.mark.parametrize(
    ["targets", "bbox_params", "keypoint_params", "expected"],
    [
        [
            {"keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]]},
            None,
            KeypointParams("xy", check_each_transform=False),
            {"keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25},
        ],
        [
            {"keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]]},
            None,
            KeypointParams("xy", check_each_transform=True),
            {"keypoints": np.array([[10, 10]]) + 25},
        ],
        [
            {"bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]]},
            BboxParams("pascal_voc", check_each_transform=False),
            None,
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]]},
        ],
        [
            {"bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]]},
            BboxParams("pascal_voc", check_each_transform=True),
            None,
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]]},
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=True),
            KeypointParams("xy", check_each_transform=True),
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]], "keypoints": np.array([[10, 10]]) + 25},
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=False),
            KeypointParams("xy", check_each_transform=True),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]],
                "keypoints": np.array([[10, 10]]) + 25,
            },
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=True),
            KeypointParams("xy", check_each_transform=False),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]],
                "keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25,
            },
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=False),
            KeypointParams("xy", check_each_transform=False),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]],
                "keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25,
            },
        ],
    ],
)
def test_check_each_transform_sequential(targets, bbox_params, keypoint_params, expected):
    """Test if sequential inside compose"""
    image = np.empty([100, 100], dtype=np.uint8)

    augs = Compose(
        [Sequential([A.Crop(0, 0, 50, 50), A.PadIfNeeded(100, 100, border_mode=cv2.BORDER_CONSTANT, fill=0)], p=1.0)],
        bbox_params=bbox_params,
        keypoint_params=keypoint_params,
    )
    res = augs(image=image, **{key: np.array(value, dtype=np.float32) for key, value in targets.items()})

    for key, item in expected.items():
        np.testing.assert_allclose(np.array(item), np.array(res[key]), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ["targets", "bbox_params", "keypoint_params", "expected"],
    [
        [
            {"keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]]},
            None,
            KeypointParams("xy", check_each_transform=False),
            {"keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25},
        ],
        [
            {"keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]]},
            None,
            KeypointParams("xy", check_each_transform=True),
            {"keypoints": np.array([[10, 10]]) + 25},
        ],
        [
            {"bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]]},
            BboxParams("pascal_voc", check_each_transform=False),
            None,
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]]},
        ],
        [
            {"bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]]},
            BboxParams("pascal_voc", check_each_transform=True),
            None,
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]]},
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=True),
            KeypointParams("xy", check_each_transform=True),
            {"bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]], "keypoints": np.array([[10, 10]]) + 25},
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=False),
            KeypointParams("xy", check_each_transform=True),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]],
                "keypoints": np.array([[10, 10]]) + 25,
            },
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=True),
            KeypointParams("xy", check_each_transform=False),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 75, 75, 0]],
                "keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25,
            },
        ],
        [
            {
                "bboxes": [[0, 0, 10, 10, 0], [5, 5, 70, 70, 0], [60, 60, 70, 70, 0]],
                "keypoints": [[10, 10], [70, 70], [10, 70], [70, 10]],
            },
            BboxParams("pascal_voc", check_each_transform=False),
            KeypointParams("xy", check_each_transform=False),
            {
                "bboxes": [[25, 25, 35, 35, 0], [30, 30, 95, 95, 0], [85, 85, 95, 95, 0]],
                "keypoints": np.array([[10, 10], [70, 70], [10, 70], [70, 10]]) + 25,
            },
        ],
    ],
)
def test_check_each_transform_someof(targets, bbox_params, keypoint_params, expected):
    """Test if someof inside compose"""
    image = np.empty([100, 100], dtype=np.uint8)

    augs = Compose(
        [
            SomeOf([A.Crop(0, 0, 50, 50)], n=1, replace=False, p=1.0),
            SomeOf([A.PadIfNeeded(100, 100, border_mode=cv2.BORDER_CONSTANT, fill=0)], n=1, replace=False, p=1.0),
        ],
        bbox_params=bbox_params,
        keypoint_params=keypoint_params,
    )
    res = augs(image=image, **{key: np.array(value, dtype=np.float32) for key, value in targets.items()})

    for key, item in expected.items():
        np.testing.assert_allclose(np.array(item), np.array(res[key]), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("image", IMAGES)
def test_bbox_params_is_not_set(image, bboxes):
    t = Compose([A.NoOp(p=1.0)], strict=True)
    with pytest.raises(ValueError) as exc_info:
        t(image=image, bboxes=bboxes)
    assert str(exc_info.value) == "bbox_params must be specified for bbox transformations"


@pytest.mark.parametrize(
    "compose_transform",
    get_primary_filtered_transform_params((BaseCompose,), custom_arguments={SomeOf: {"n": 1}}),
)
@pytest.mark.parametrize(
    "inner_transform",
    [
        (A.Normalize, {}),
        (A.Resize, {"height": 100, "width": 100}),
        *get_primary_filtered_transform_params(
            (BaseCompose,),
            custom_arguments={
                SomeOf: {"n": 1},
                OneOrOther: {"transforms": [A.NoOp(), A.NoOp()]},
            },
        ),
    ],  # type: ignore
)
def test_single_transform_compose(
    compose_transform: tuple[type[BaseCompose], dict],
    inner_transform: tuple[type[BaseCompose] | type[A.BasicTransform], dict],
):
    compose_cls, compose_kwargs = compose_transform
    cls, kwargs = inner_transform
    kwargs = TransformTestHelper.safe_copy_params(kwargs)
    if issubclass(cls, BaseCompose):
        kwargs.setdefault("transforms", [])
    transform = cls(**kwargs)

    with pytest.warns(UserWarning):
        res_transform = compose_cls(transforms=transform, **compose_kwargs)  # type: ignore
    assert isinstance(res_transform.transforms, tuple)


@pytest.mark.parametrize(
    ["augmentation_cls", "params"],
    get_primary_dual_transform_params(
        custom_arguments={},
        except_augmentations={
            A.FDA,
            A.HistogramMatching,
            A.Lambda,
            A.RandomSizedBBoxSafeCrop,
            A.CropNonEmptyMaskIfExists,
            A.BBoxSafeRandomCrop,
            A.OverlayElements,
            A.RandomCropNearBBox,
            A.Mosaic,
            A.MaskDropout,
            A.ConstrainedCoarseDropout,
            A.GuidedCoarseDropout,
            A.BBoxSubsetSafeRandomCrop,
        },
    ),
)
def test_non_contiguous_input_dual(augmentation_cls, params):
    set_seed(42)
    image = np.ones([3, 100, 100], dtype=np.uint8).transpose(1, 2, 0)
    mask = np.ones([2, 100, 100], dtype=np.uint8).transpose(1, 2, 0)

    # check preconditions
    assert not image.flags["C_CONTIGUOUS"]
    assert not mask.flags["C_CONTIGUOUS"]

    transform = augmentation_cls(p=1, **params)

    data = {"image": image, "mask": mask}
    if augmentation_cls in (A.MaskDropout, A.ConstrainedCoarseDropout):
        mask = np.zeros_like(image)[:, :, 0]
        mask[:20, :20] = 1
        data["mask"] = mask
    elif augmentation_cls == A.CopyAndPaste:
        data["copy_paste_metadata"] = []
    elif augmentation_cls == A.GuidedCoarseDropout:
        data["dropout_region"] = np.ones(image.shape[:2], dtype=np.uint8)

    # pipeline gracefully handles non-contiguous inputs
    data = transform(**data)

    # Confirm output for mask and image
    assert "image" in data
    assert "mask" in data
    assert isinstance(data["image"], np.ndarray)
    assert isinstance(data["mask"], np.ndarray)


NON_CONTIGUOUS_VOLUMETRIC_CASES = get_primary_dual_transform_params(
    custom_arguments={},
    except_augmentations={
        A.FDA,
        A.HistogramMatching,
        A.Lambda,
        A.RandomSizedBBoxSafeCrop,
        A.CropNonEmptyMaskIfExists,
        A.BBoxSafeRandomCrop,
        A.OverlayElements,
        A.CopyAndPaste,
        A.RandomCropNearBBox,
        A.Mosaic,
        A.MaskDropout,
        A.ConstrainedCoarseDropout,
        A.GuidedCoarseDropout,
        A.PixelDropout,
        A.BBoxSubsetSafeRandomCrop,
    },
)

NON_CONTIGUOUS_MASK3D_COMPOSE_SHAPES = [
    pytest.param((3, 100, 120), id="grayscale"),
    pytest.param((3, 100, 120, 3), id="multichannel"),
]


def _create_non_contiguous_mask3d(shape: tuple[int, ...]) -> np.ndarray:
    source_mask3d = np.zeros(shape, dtype=np.uint8)
    source_mask3d[:, 20:80, 30:90] = 1
    return source_mask3d.swapaxes(1, 2)


@pytest.mark.parametrize(["augmentation_cls", "params"], NON_CONTIGUOUS_VOLUMETRIC_CASES)
def test_non_contiguous_input_volume(augmentation_cls, params):
    set_seed(42)
    # create non-contiguous volume (D, H, W, C)
    volume = np.ones([3, 100, 100, 3], dtype=np.uint8).transpose(0, 2, 1, 3)

    assert not volume.flags["C_CONTIGUOUS"]

    transform = augmentation_cls(p=1, **params)
    data = {"volume": volume}
    if augmentation_cls == A.CopyAndPaste:
        data["copy_paste_metadata"] = []

    data = transform(**data)
    assert "volume" in data
    assert isinstance(data["volume"], np.ndarray)


@pytest.mark.parametrize(["augmentation_cls", "params"], NON_CONTIGUOUS_VOLUMETRIC_CASES)
def test_non_contiguous_input_mask3d(augmentation_cls, params):
    set_seed(137)
    mask3d = _create_non_contiguous_mask3d((3, 100, 120, 3))

    assert not mask3d.flags["C_CONTIGUOUS"]

    transform = augmentation_cls(p=1, **params)
    data = {"mask3d": mask3d}
    if augmentation_cls == A.CopyAndPaste:
        data["copy_paste_metadata"] = []

    result = transform(**data)
    transformed_mask3d = result["mask3d"]

    assert isinstance(transformed_mask3d, np.ndarray)
    assert transformed_mask3d.ndim == mask3d.ndim
    assert transformed_mask3d.shape[0] == mask3d.shape[0]
    assert all(dimension > 0 for dimension in transformed_mask3d.shape)
    assert transformed_mask3d.dtype == mask3d.dtype


@pytest.mark.parametrize("mask3d_shape", NON_CONTIGUOUS_MASK3D_COMPOSE_SHAPES)
def test_compose_preserves_non_contiguous_mask3d(mask3d_shape):
    mask3d = _create_non_contiguous_mask3d(mask3d_shape)

    assert not mask3d.flags["C_CONTIGUOUS"]

    transform = A.Compose([A.NoOp(p=1)], seed=137, strict=True)
    transformed_mask3d = transform(mask3d=mask3d)["mask3d"]

    np.testing.assert_array_equal(transformed_mask3d, mask3d)
    assert transformed_mask3d.shape == mask3d.shape
    assert transformed_mask3d.dtype == mask3d.dtype


@pytest.mark.parametrize(
    ["augmentation_cls", "params"],
    get_primary_image_only_transform_params(
        except_augmentations={
            A.Lambda,
            A.RandomSizedBBoxSafeCrop,
            A.CropNonEmptyMaskIfExists,
            A.OverlayElements,
            A.FromFloat,
            A.Mosaic,
        },
    ),
)
def test_non_contiguous_input_imageonly(augmentation_cls, params):
    set_seed(137)
    image = np.zeros([3, 100, 100], dtype=np.uint8).transpose(1, 2, 0)

    # check preconditions
    assert not image.flags["C_CONTIGUOUS"]

    transform = augmentation_cls(p=1, **params)

    data = {
        "image": image,
    }
    if augmentation_cls in TransformTestHelper.METADATA_KEYS:
        data[TransformTestHelper.METADATA_KEYS[augmentation_cls]] = [image]

    # pipeline gracefully handles non-contiguous inputs
    data = transform(**data)

    assert "image" in data
    assert isinstance(data["image"], np.ndarray)


@pytest.mark.parametrize(
    "targets",
    [
        {"image": np.ones((20, 20, 3), dtype=np.uint8), "mask": np.ones((30, 20))},
        {"image": np.ones((20, 20, 3), dtype=np.uint8), "masks": np.stack([np.ones((30, 20))])},
    ],
)
@pytest.mark.parametrize("transforms", [[], [A.NoOp()]], ids=["empty", "noop"])
def test_compose_image_mask_equal_size(targets, transforms):
    pipeline = Compose(transforms)

    with pytest.raises(ValueError) as exc_info:
        pipeline(**targets)

    assert "image (20, 20)" in str(exc_info.value)
    assert "(30, 20) must match" in str(exc_info.value)
    assert "is_check_shapes=False" in str(exc_info.value)
    # test after disabling shapes check
    pipeline = Compose(transforms, is_check_shapes=False)
    pipeline(**targets)


def test_additional_targets_overwrite():
    """Check add_target rises error if trying add existing target."""
    transforms = Compose([], additional_targets={"image2": "image"})
    # add same name, same target, OK
    transforms.add_targets({"image2": "image"})
    with pytest.raises(ValueError) as exc_info:
        transforms.add_targets({"image2": "mask"})
    assert (
        str(exc_info.value) == "Trying to overwrite existed additional targets. Key=image2 Exists=image New value: mask"
    )


# Test 1: Probability 1 with HorizontalFlip
@pytest.mark.parametrize("image", IMAGES)
def test_sequential_with_horizontal_flip_prob_1(image):
    mask = image.copy()
    transform = Sequential([A.HorizontalFlip(p=1)], p=1)
    expected_transform = Compose([A.HorizontalFlip(p=1)])

    with patch("random.random", return_value=0.1):  # Mocking probability less than 1
        result = transform(image=image, mask=mask)
        expected = expected_transform(image=image, mask=mask)

    np.testing.assert_array_equal(result["image"], expected["image"])
    np.testing.assert_array_equal(result["mask"], expected["mask"])


# Test 2: Probability 0 with HorizontalFlip
@pytest.mark.parametrize("image", IMAGES)
def test_sequential_with_horizontal_flip_prob_0(image):
    mask = image.copy()
    transform = Sequential([A.HorizontalFlip(p=1)], p=0)

    with patch("random.random", return_value=0.99):  # Mocking probability greater than 0
        result = transform(image=image, mask=mask)

    np.testing.assert_array_equal(result["image"], image)
    np.testing.assert_array_equal(result["mask"], mask)


# Test 3: Multiple flips and Transpose with probability 1
@pytest.mark.parametrize("image", IMAGES)
@pytest.mark.parametrize("aug", [A.HorizontalFlip, A.VerticalFlip, A.Transpose])
def test_sequential_multiple_transformations(image, aug):
    mask = image.copy()

    transform = A.Sequential(
        [
            aug(p=1),
            aug(p=1),
        ],
        p=1,
    )

    with patch("random.random", return_value=0.1):  # Ensuring all transforms are applied
        result = transform(image=image, mask=mask)

    # Since HorizontalFlip, VerticalFlip, and Transpose are all applied twice, the image should be the same
    np.testing.assert_array_equal(result["image"], image)
    np.testing.assert_array_equal(result["mask"], mask)


@pytest.mark.parametrize(
    "transforms",
    [
        [  # image only
            A.Blur(p=1),
            A.MedianBlur(p=1),
            A.ToGray(p=1),
            A.CLAHE(p=1),
            A.RandomBrightnessContrast(p=1),
            A.RandomGamma(p=1),
            A.ImageCompression(quality_range=(75, 100), p=1),
        ],
        [  # with dual
            A.Blur(p=1),
            A.MedianBlur(p=1),
            A.ToGray(p=1),
            A.CLAHE(p=1),
            A.RandomBrightnessContrast(p=1),
            A.RandomGamma(p=1),
            A.ImageCompression(quality_range=(75, 100), p=1),
            A.Crop(x_max=50, y_max=50),
        ],
        [],  # empty
    ],
)
@pytest.mark.parametrize(
    ["compose_args", "args"],
    [
        [
            {},
            {"image": np.empty([100, 100, 3], dtype=np.uint8)},
        ],
        [
            {},
            {
                "image": np.empty([100, 100, 3], dtype=np.uint8),
                "mask": np.empty([100, 100, 3], dtype=np.uint8),
            },
        ],
        [
            {},
            {
                "image": np.empty([100, 100, 3], dtype=np.uint8),
                "masks": np.stack([np.empty([100, 100, 3], dtype=np.uint8)] * 3),
            },
        ],
        [
            dict(bbox_params=A.BboxParams(coord_format="yolo", label_fields=["class_labels"])),
            {
                "image": np.empty([100, 100, 3], dtype=np.uint8),
                "bboxes": np.array([[0.5, 0.5, 0.1, 0.1]]),
                "class_labels": [1],
            },
        ],
        [
            dict(keypoint_params=A.KeypointParams(coord_format="xy")),
            {
                "image": np.empty([100, 100, 3], dtype=np.uint8),
                "keypoints": np.array([[10, 20]]),
            },
        ],
        [
            dict(
                bbox_params=A.BboxParams(coord_format="yolo", label_fields=["class_labels_1"]),
                keypoint_params=A.KeypointParams(coord_format="xy"),
            ),
            {
                "image": np.empty([100, 100, 3], dtype=np.uint8),
                "mask": np.empty([100, 100, 3], dtype=np.uint8),
                "bboxes": np.array([[0.5, 0.5, 0.1, 0.1]]),
                "class_labels_1": [1],
                "keypoints": np.array([[10, 20]]),
            },
        ],
    ],
)
def test_common_pipeline_validity(transforms: list, compose_args: dict, args: dict):
    # Just check that everything is fine - no errors

    pipeline = A.Compose(transforms, **compose_args)

    res = pipeline(**args)
    for k in args:
        assert k in res


def test_compose_non_available_keys() -> None:
    """Check that non available keys raises error, except `mask` and `masks`"""
    mock_transform = MagicMock()
    mock_transform.available_keys = {"image"}
    mock_transform.invalid_args = []  # Add this line to set up _invalid_args

    transform = A.Compose(
        [mock_transform],
        strict=True,
        seed=137,
    )

    image = np.empty([10, 10, 3], dtype=np.uint8)
    mask = np.empty([10, 10], dtype=np.uint8)
    _ = transform(image=image, mask=mask)
    _ = transform(image=image, masks=np.stack([mask]))
    with pytest.raises(ValueError) as exc_info:
        _ = transform(image=image, image_2=mask)

    expected_msg = "Key image_2 is not in available keys."
    assert str(exc_info.value) == expected_msg

    # strict=False should not raise error
    transform = A.Compose(
        [MagicMock(available_keys={"image"})],
        strict=False,
    )
    _ = transform(image=image, mask=mask)
    _ = transform(image=image, masks=np.stack([mask]))
    _ = transform(image=image, image_2=mask)


def test_compose_additional_targets_in_available_keys() -> None:
    """Check whether `available_keys` always contains everything in `additional_targets`"""
    first = MagicMock(available_keys={"image"})
    second = MagicMock(available_keys={"image"})
    image = np.ones((8, 8))

    # non-empty `transforms`
    augmentation = Compose(
        [first, second],
        p=1,
        additional_targets={"additional_target_1": "image", "additional_target_2": "image"},
        strict=False,
    )
    augmentation(image=image, additional_target_1=image, additional_target_2=image)  # will raise exception if not
    # strict=False should not raise error without additional_targets
    augmentation = Compose([first, second], p=1, strict=False)
    augmentation(image=image, additional_target_1=image, additional_target_2=image)

    # empty `transforms`
    augmentation = Compose(
        [],
        p=1,
        additional_targets={"additional_target_1": "image", "additional_target_2": "image"},
        strict=True,
    )
    augmentation(image=image, additional_target_1=image, additional_target_2=image)  # will raise exception if not
    # strict=False should not raise error without additional_targets
    augmentation = Compose([], p=1, strict=False)
    augmentation(image=image, additional_target_1=image, additional_target_2=image)


@pytest.mark.parametrize(
    ["augmentation_cls", "params"],
    get_primary_2d_transform_params(
        custom_arguments={},
        except_augmentations={
            A.Lambda,
            A.RandomSizedBBoxSafeCrop,
            A.CropNonEmptyMaskIfExists,
            A.BBoxSafeRandomCrop,
            A.OverlayElements,
            A.RandomCropNearBBox,
            A.Pad,
            A.Mosaic,
            A.CopyAndPaste,
            A.FDA,
            A.HistogramMatching,
            A.PixelDistributionAdaptation,
            A.BBoxSubsetSafeRandomCrop,
        },
    ),
)
@pytest.mark.parametrize("shape", [(101, 99, 3), (101, 99)])
def test_images_as_target(augmentation_cls, params, shape):
    # Use helper for RGB-only check
    if len(shape) == 2 and TransformTestHelper.is_rgb_only(augmentation_cls):
        pytest.skip(f"{augmentation_cls.__name__} is not applicable to grayscale images")

    # Use helper to adjust params for grayscale safely
    if len(shape) == 2:
        params = TransformTestHelper.adjust_params_for_grayscale(params)

    # Use original method for deterministic behavior with resize transforms
    # The specific pixel values affect OpenCV interpolation rounding
    image = (
        np.random.uniform(0, 255, shape).astype(np.float32)
        if augmentation_cls == A.FromFloat
        else np.random.randint(0, 255, shape, dtype=np.uint8)
    )

    # Stack images into a single array
    images = np.stack([image] * 2)
    data = {"images": images}

    # Use helper to add mask if needed
    if TransformTestHelper.requires_mask(augmentation_cls):
        mask = np.zeros_like(image)[:, :, 0]
        mask[:20, :20] = 1
        data["mask"] = mask

    if augmentation_cls == A.CopyAndPaste:
        data["copy_paste_metadata"] = []
    elif augmentation_cls == A.GuidedCoarseDropout:
        data["dropout_region"] = np.ones(image.shape[:2], dtype=np.uint8)

    aug = A.Compose(
        [augmentation_cls(p=1, **params)],
        p=1,
        strict=True,
        seed=137,
    )

    transformed = aug(**data)

    # SciPy can round equal float32 batch FFTs differently; uint8 conversion changes at most one LSB.
    atol = 1 if augmentation_cls == A.KSpaceSpikeNoise else 0
    np.testing.assert_allclose(transformed["images"][0], transformed["images"][1], atol=atol)

    # Check output format matches input format

    assert isinstance(transformed["images"], np.ndarray)

    assert transformed["images"].ndim == len(shape) + 1, (
        f"Expected {len(shape) + 1} dimensions, got {transformed['images'].ndim}"
    )

    # Verify exact shape matches expected dimensions
    N, H, W = transformed["images"].shape[:3]
    assert N == 2  # Two images as input
    if len(shape) == 3:
        assert transformed["images"].shape[-1] == image.shape[2]  # Channels match input

    # Use helper for dimension-changing check
    if not TransformTestHelper.changes_dimensions(augmentation_cls):
        assert image.shape[:2] == (H, W)


@pytest.mark.parametrize(
    ["augmentation_cls", "params"],
    get_primary_2d_transform_params(
        except_augmentations={
            A.RandomCropNearBBox,
            A.MaskDropout,
        },
    ),
)
def test_non_contiguous_input_with_compose(augmentation_cls, params, bboxes):
    image = np.ones((3, 100, 100), dtype=np.uint8).transpose(1, 2, 0)
    mask = np.zeros((3, 100, 100), dtype=np.uint8).transpose(1, 2, 0)
    mask[:10, :10] = 1

    # check preconditions
    assert not image.flags["C_CONTIGUOUS"]
    assert not mask.flags["C_CONTIGUOUS"]

    data = {
        "image": image,
        "mask": mask,
    }

    if augmentation_cls == A.RandomCropNearBBox:
        # requires "cropping_bbox" arg
        aug = A.Compose([augmentation_cls(p=1, **params)], strict=True, seed=137)

        data["cropping_bbox"] = bboxes[0]
    elif augmentation_cls in [A.RandomSizedBBoxSafeCrop, A.BBoxSafeRandomCrop, A.BBoxSubsetSafeRandomCrop]:
        # requires "bboxes" arg
        aug = A.Compose(
            [augmentation_cls(p=1, **params)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            strict=True,
            seed=137,
        )
        data["bboxes"] = bboxes
    elif augmentation_cls == A.OverlayElements:
        # requires "metadata" arg
        aug = A.Compose([augmentation_cls(p=1, **params)], strict=True, seed=137)
        data["overlay_metadata"] = []
    elif augmentation_cls == A.Mosaic:
        aug = A.Compose([augmentation_cls(p=1, **params)], strict=True, seed=137)
        data["mosaic_metadata"] = [
            {
                "image": image,
                "mask": mask,
            },
        ]
    elif augmentation_cls == A.CopyAndPaste:
        aug = A.Compose([augmentation_cls(p=1, **params)], strict=True, seed=137)
        data["copy_paste_metadata"] = []
    elif augmentation_cls == A.GuidedCoarseDropout:
        aug = A.Compose([augmentation_cls(p=1, **params)], p=1, strict=True, seed=137)
        data["dropout_region"] = np.ones(image.shape[:2], dtype=np.uint8)
    elif augmentation_cls in TransformTestHelper.METADATA_KEYS:
        data[TransformTestHelper.METADATA_KEYS[augmentation_cls]] = [image]
        aug = A.Compose([augmentation_cls(p=1, **params)], p=1, strict=True, seed=137)
    else:
        # standard args: image and mask
        if augmentation_cls == A.FromFloat:
            # requires float image
            image = (image / 255).astype(np.float32)
            assert not image.flags["C_CONTIGUOUS"]
        elif augmentation_cls in (A.MaskDropout, A.ConstrainedCoarseDropout):
            # requires single channel mask
            mask = mask[:, :, 0]

        aug = A.Compose([augmentation_cls(p=1, **params)], p=1, strict=True, seed=137)

    transformed = aug(**data)

    # Check if the augmentation is not an ImageOnlyTransform and mask is in the output
    if not issubclass(augmentation_cls, ImageOnlyTransform) and "mask" in transformed:
        assert isinstance(transformed["mask"], np.ndarray)


@pytest.mark.parametrize(
    ["augmentation_cls", "params"],
    get_primary_dual_transform_params(
        except_augmentations={
            A.Lambda,
            A.RandomSizedBBoxSafeCrop,
            A.CropNonEmptyMaskIfExists,
            A.BBoxSafeRandomCrop,
            A.OverlayElements,
            A.FromFloat,
            A.MaskDropout,
            A.RandomCropNearBBox,
            A.PadIfNeeded,
            A.Mosaic,
            A.BBoxSubsetSafeRandomCrop,
        },
    ),
)
@pytest.mark.parametrize(
    "masks",
    [
        np.stack([np.random.randint(0, 2, (100, 100), dtype=np.uint8)] * 3),
    ],
)
def test_masks_as_target(augmentation_cls, params, masks):
    image = SQUARE_UINT8_IMAGE

    data = {
        "image": image,
        "masks": masks,
    }

    if augmentation_cls == A.CopyAndPaste:
        data["copy_paste_metadata"] = []
    elif augmentation_cls == A.GuidedCoarseDropout:
        data["dropout_region"] = np.ones(image.shape[:2], dtype=np.uint8)

    aug = A.Compose(
        [augmentation_cls(p=1, **params)],
        seed=42,
        strict=True,
    )

    transformed = aug(**data)

    np.testing.assert_array_equal(transformed["masks"][0], transformed["masks"][1])

    assert transformed["masks"][0].dtype == masks[0].dtype


@pytest.mark.parametrize(
    ["augmentation_cls", "params"],
    get_primary_dual_transform_params(
        custom_arguments={},
        except_augmentations={
            A.PixelDropout,
            A.RandomCrop,
            A.Crop,
            A.CenterCrop,
            A.FDA,
            A.HistogramMatching,
            A.Lambda,
            A.BBoxSafeRandomCrop,
            A.OverlayElements,
            A.FromFloat,
            A.MaskDropout,
            A.XYMasking,
            A.TimeMasking,
            A.FrequencyMasking,
            A.Erasing,
            A.RandomCropNearBBox,
            A.GridDropout,
            A.CoarseDropout,
            A.ConstrainedCoarseDropout,
            A.RandomRotate90,
            A.D4,
            A.HorizontalFlip,
            A.VerticalFlip,
            A.Transpose,
            A.NoOp,
            A.RandomSizedBBoxSafeCrop,
            A.RandomRotate90,
            A.TimeReverse,
            A.TimeMasking,
            A.Mosaic,
            A.BBoxSubsetSafeRandomCrop,
        },
    ),
)
@pytest.mark.parametrize(
    "interpolation",
    [
        cv2.INTER_NEAREST,
        cv2.INTER_NEAREST_EXACT,
        cv2.INTER_LINEAR,
        cv2.INTER_CUBIC,
        cv2.INTER_AREA,
        cv2.INTER_LANCZOS4,
        cv2.INTER_LINEAR_EXACT,
    ],
)
def test_mask_interpolation_all_cv_interpolation_modes(augmentation_cls, params, interpolation, image):
    mask = image.copy()
    # Use helper for interpolation restriction check
    if augmentation_cls in TransformTestHelper.INTERPOLATION_RESTRICTED_TRANSFORMS and interpolation in {
        cv2.INTER_NEAREST_EXACT,
        cv2.INTER_LINEAR_EXACT,
    }:
        return

    # Use helper for safe param copying
    params = TransformTestHelper.safe_copy_params(params)
    params["interpolation"] = interpolation
    params["mask_interpolation"] = interpolation
    params["border_mode"] = cv2.BORDER_CONSTANT
    params["fill"] = 10
    params["fill_mask"] = 10

    aug = A.Compose([augmentation_cls(**params, p=1)], seed=137, strict=False)

    call_kw: dict[str, Any] = {"image": image, "mask": mask}
    if augmentation_cls == A.CopyAndPaste:
        call_kw["copy_paste_metadata"] = []
    elif augmentation_cls == A.GuidedCoarseDropout:
        call_kw["dropout_region"] = np.ones(image.shape[:2], dtype=np.uint8)
    transformed = aug(**call_kw)

    np.testing.assert_array_equal(transformed["mask"], transformed["image"])


@pytest.mark.parametrize(
    "interpolation",
    [
        cv2.INTER_NEAREST,
        cv2.INTER_LINEAR,
        cv2.INTER_CUBIC,
        cv2.INTER_AREA,
    ],
)
@pytest.mark.parametrize("compose", [A.Compose, A.OneOf, A.Sequential, A.SomeOf])
def test_mask_interpolation_someof(interpolation, compose):
    transform = A.Compose(
        [compose([A.Affine(p=1), A.RandomSizedCrop(min_max_height=(4, 8), size=(113, 103), p=1)], p=1)],
        mask_interpolation=interpolation,
        strict=True,
    )

    image = SQUARE_UINT8_IMAGE
    mask = image.copy()

    transform(image=image, mask=mask)


@pytest.mark.parametrize(
    ["transform", "expected_params_keys"],
    [
        (A.HorizontalFlip(p=1), {"shape"}),
        (A.VerticalFlip(p=1), {"shape"}),
        (
            A.RandomBrightnessContrast(p=1),
            {"shape", "alpha", "beta"},
        ),
        (
            A.Rotate(p=1),
            {
                "shape",
                "x_min",
                "x_max",
                "y_min",
                "y_max",
                "matrix",
                "bbox_matrix",
                "interpolation",
                "fill",
                "fill_mask",
            },
        ),
    ],
)
def test_transform_returns_params(transform, expected_params_keys):
    image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    transform(image=image)
    params = transform.get_applied_params()
    assert isinstance(params, dict)
    assert set(params) == {"parameter_schema", "target_schema", "params", "target_params"}
    assert expected_params_keys.issubset(params["params"])


@pytest.mark.parametrize(
    ["transforms", "expected_names"],
    [
        # Simple sequential transforms
        (
            [A.HorizontalFlip(p=1), A.Blur(p=1)],
            ["HorizontalFlip", "Blur"],
        ),
        # OneOf inside Compose
        (
            [
                A.OneOf(
                    [
                        A.HorizontalFlip(p=1),
                        A.VerticalFlip(p=1),
                    ],
                    p=1,
                ),
                A.Blur(p=1),
            ],
            ["HorizontalFlip|VerticalFlip", "Blur"],  # One of these will be applied
        ),
        # Nested Sequential
        (
            [
                A.Sequential(
                    [
                        A.HorizontalFlip(p=1),
                        A.Blur(p=1),
                    ],
                    p=1,
                ),
                A.RandomBrightnessContrast(p=1),
            ],
            ["HorizontalFlip", "Blur", "RandomBrightnessContrast"],
        ),
        # Complex nesting
        (
            [
                A.OneOf(
                    [
                        A.Sequential(
                            [
                                A.HorizontalFlip(p=1),
                                A.Blur(p=1),
                            ],
                            p=1,
                        ),
                        A.Sequential(
                            [
                                A.VerticalFlip(p=1),
                                A.RandomBrightnessContrast(p=1),
                            ],
                            p=1,
                        ),
                    ],
                    p=1,
                ),
            ],
            ["HorizontalFlip,Blur|VerticalFlip,RandomBrightnessContrast"],  # One sequence will be applied
        ),
    ],
)
def test_transform_tracking(image, transforms, expected_names):
    transform = A.Compose(transforms, p=1, save_applied_params=True, strict=True)
    result = transform(image=image)

    assert "applied_transforms" in result
    applied_names = [t[0] for t in result["applied_transforms"]]

    if "|" in expected_names[0]:
        # Handle OneOf case where one of multiple possibilities will be applied
        possible_names = expected_names[0].split("|")
        if "," in possible_names[0]:
            # Handle nested sequence case
            possible_sequences = [sequence.split(",") for sequence in possible_names]
            assert applied_names in possible_sequences
        else:
            assert applied_names[0] in possible_names
            assert len(applied_names) == len(expected_names)
    else:
        assert applied_names == expected_names


@pytest.mark.parametrize(
    ["transform_class", "transform_params"],
    [
        (A.Blur, {"blur_range": (3, 3)}),
        (A.RandomBrightnessContrast, {"brightness_range": (-0.2, 0.2), "contrast_range": (-0.2, 0.2)}),
        (A.HorizontalFlip, {}),
    ],
)
def test_params_content(image, transform_class, transform_params):
    transform = A.Compose([transform_class(p=1, **transform_params)], save_applied_params=True, strict=True)
    result = transform(image=image)

    assert len(result["applied_transforms"]) == 1
    transform_name, _params = result["applied_transforms"][0]

    assert transform_name == transform_class.__name__


def test_no_param_tracking():
    """Test that params are not tracked when save_applied_params=False"""
    transform = A.Compose(
        [
            A.HorizontalFlip(p=1),
            A.Blur(p=1),
        ],
        p=1,
        save_applied_params=False,
        strict=True,
    )

    result = transform(image=np.zeros((100, 100, 3), dtype=np.uint8))
    assert "applied_transforms" not in result


def test_probability_control():
    """Test that transforms are only tracked when they are actually applied"""
    transform = A.Compose(
        [
            A.HorizontalFlip(p=0),  # Will not be applied
            A.Blur(p=1),  # Will be applied
        ],
        p=1,
        save_applied_params=True,
        strict=True,
    )

    result = transform(image=np.zeros((100, 100, 3), dtype=np.uint8))
    applied_names = [t[0] for t in result["applied_transforms"]]
    assert "HorizontalFlip" not in applied_names
    assert "Blur" in applied_names


def test_compose_probability():
    """Test that no transforms are tracked when compose probability is 0"""
    transform = A.Compose(
        [
            A.HorizontalFlip(p=1),
            A.Blur(p=1),
        ],
        p=0,
        save_applied_params=True,
        strict=True,
    )

    result = transform(image=np.zeros((100, 100, 3), dtype=np.uint8))

    assert len(result["applied_transforms"]) == 0


@pytest.mark.parametrize(
    ["labels", "expected_type", "expected_dtype"],
    [
        # Numpy arrays should stay numpy arrays
        (np.array([1, 2, 3], dtype=np.int32), np.ndarray, np.int32),
        (np.array([1, 2, 3], dtype=np.int64), np.ndarray, np.int64),
        (np.array([1.0, 2.0, 3.0], dtype=np.float32), np.ndarray, np.float32),
        (np.array([1.0, 2.0, 3.0], dtype=np.float64), np.ndarray, np.float64),
        # Lists should stay lists
        ([1, 2, 3], list, None),
        ([1.0, 2.0, 3.0], list, None),
    ],
)
def test_label_type_preservation(labels, expected_type, expected_dtype):
    """Test that both type (list/ndarray) and dtype are preserved."""
    transform = Compose(
        [NoOp(p=1.0)],
        bbox_params=BboxParams(
            coord_format="pascal_voc",
            label_fields=["labels"],
        ),
        strict=True,
    )

    transformed = transform(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bboxes=np.array([[0, 0, 10, 10], [10, 10, 20, 20], [20, 20, 30, 30]], dtype=np.float32),
        labels=labels,
    )

    result_labels = transformed["labels"]
    assert isinstance(result_labels, expected_type)
    if expected_dtype is not None:
        assert result_labels.dtype == expected_dtype
    if expected_type is list:
        assert result_labels == labels
    else:
        np.testing.assert_array_equal(result_labels, labels)


class _Visibility(enum.IntEnum):
    HIDDEN = 1
    SHOWN = 2


@pytest.mark.parametrize(
    "labels",
    [
        [1, 2],
        (True, False),
        [1, 2.5],
        [True, 2],
        [_Visibility.HIDDEN, _Visibility.SHOWN],
        [np.float64(1), np.float64(2)],
    ],
    ids=["int", "bool-tuple", "int-float", "bool-int", "int-enum", "float64"],
)
@pytest.mark.parametrize("target", ["bboxes", "keypoints"])
def test_label_sequences_keep_their_element_types(target, labels):
    coord_format = "pascal_voc" if target == "bboxes" else "xy"
    rows = [[0, 0, 5, 5], [1, 1, 6, 6]]
    compose = A.Compose([A.HorizontalFlip(p=1)], **_annotation_params(target, coord_format, ["labels"]))
    columns = 4 if target == "bboxes" else 2

    result = compose(
        image=np.zeros((9, 9, 3), np.uint8),
        **{target: np.array(rows, np.float32)[:, :columns]},
        labels=labels,
    )["labels"]

    assert [(type(label), label) for label in result] == [(type(label), label) for label in labels]


@pytest.mark.parametrize(
    ("primary", "donor", "expected"),
    [
        ([1, 2], [3.0], [1, 2, 3]),
        ([1, 2], [2.5], [1, 2, 2.5]),
        ([1, 2], [float("nan")], [1, 2, float("nan")]),
        ([True, False], [1], [True, False, True]),
        ([True, False], [2], [True, False, 2]),
    ],
)
def test_donor_labels_follow_the_primary_element_type(primary, donor, expected):
    image = np.zeros((100, 100, 3), np.uint8)
    boxes = np.array([[10, 10, 90, 90]] * 2, np.float32)
    compose = A.ReplayCompose(
        [A.Mosaic(grid_yx=(1, 2), target_size=(100, 100), cell_shape=(100, 100), p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    metadata = [{"image": image, "bboxes": boxes[:1], "labels": donor}]
    data = {"image": image, "bboxes": boxes, "labels": primary, "mosaic_metadata": metadata}

    first = compose(**data)
    replayed = A.ReplayCompose.replay(first["replay"], **data)

    for labels in (first["labels"], replayed["labels"]):
        assert sorted(map(repr, labels)) == sorted(map(repr, expected))


@pytest.mark.parametrize("donor", [3, True], ids=["int", "bool"])
def test_replay_keeps_the_element_type_of_donor_only_labels(donor):
    image = np.zeros((100, 100, 3), np.uint8)
    compose = A.ReplayCompose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 20:60] = 1
    data = {
        "image": image,
        "bboxes": np.empty((0, 4), np.float32),
        "labels": [],
        "copy_paste_metadata": [{"image": image, "mask": mask, "bbox_labels": {"labels": donor}}],
    }

    first = compose(**data)
    replayed = A.ReplayCompose.replay(first["replay"], **data)

    for labels in (first["labels"], replayed["labels"]):
        assert [(type(label), label) for label in labels] == [(type(donor), donor)]


def _typed(labels):
    return [(type(label), label) for label in labels]


@pytest.mark.parametrize(
    "labels",
    [
        ["a", 1, True],
        ["a", 1.0, 1],
        [np.int64(1), 1],
        [True, 1, 1.0],
        ["a", np.str_("a")],
        np.array(["a", 0, False, 0.0], dtype=object),
    ],
    ids=["str-int-bool", "str-float-int", "int64-int", "numbers", "str-subclass", "object-array"],
)
def test_equal_labels_of_different_types_keep_their_types(labels):
    compose = A.Compose([A.NoOp()], keypoint_params=A.KeypointParams("xy", label_fields=["labels"]))

    result = compose(
        image=np.zeros((9, 9, 3), np.uint8),
        keypoints=np.zeros((len(labels), 2), np.float32),
        labels=labels,
    )["labels"]

    assert _typed(result) == _typed(labels)


def test_donor_label_equal_to_a_primary_label_keeps_its_type():
    image = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 20:60] = 1
    compose = A.ReplayCompose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    data = {
        "image": image,
        "bboxes": np.array([[70, 70, 90, 90]] * 2, np.float32),
        "labels": ["a", 1],
        "copy_paste_metadata": [{"image": image, "mask": mask, "bbox_labels": {"labels": True}}],
    }

    first = compose(**data)
    replayed = A.ReplayCompose.replay(first["replay"], **data)

    for result in (first, replayed):
        assert _typed(result["labels"]) == _typed(["a", 1, True])


def test_label_mapping_applies_to_every_type_of_an_equal_label():
    compose = A.Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy", label_fields=["labels"], label_mapping={"HorizontalFlip": {"labels": {1: "one", "a": 1.0}}}
        ),
    )

    result = compose(
        image=np.zeros((9, 9, 3), np.uint8),
        keypoints=np.zeros((4, 2), np.float32),
        labels=[1, True, 1.0, "a"],
    )["labels"]

    assert _typed(result) == _typed(["one", "one", "one", 1.0])


@pytest.mark.parametrize(
    "transform",
    [
        A.ConstrainedCoarseDropout(
            bbox_labels=[1], num_holes_range=(1, 1), hole_height_range=(1.0, 1.0), hole_width_range=(1.0, 1.0), p=1
        ),
        A.GuidedCoarseDropout(
            protected_bbox_labels=[1],
            num_holes_range=(50, 50),
            hole_height_range=(0.25, 0.25),
            hole_width_range=(0.125, 0.125),
            p=1,
        ),
    ],
    ids=["constrained", "guided"],
)
def test_dropout_selects_boxes_of_every_type_of_an_equal_label(transform):
    compose = A.Compose([transform], bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]), seed=137)

    result = compose(
        image=np.full((20, 40, 3), 255, np.uint8),
        bboxes=np.array([[0, 0, 10, 20], [20, 0, 30, 20], [30, 0, 40, 20]], np.float32),
        labels=[True, 1.0, "a"],
        dropout_region=np.ones((20, 40), np.uint8),
    )["image"]

    selected = result[:, np.r_[0:10, 20:30]]
    assert (selected == (0 if isinstance(transform, A.ConstrainedCoarseDropout) else 255)).all()
    assert (result[:, 30:] == (255 if isinstance(transform, A.ConstrainedCoarseDropout) else 0)).any()


@pytest.mark.parametrize(
    ("primary", "donor", "expected"),
    [
        (np.empty(0, np.int64), 3, np.array([3], np.int64)),
        (np.empty(0, np.float64), 3, np.array([3], np.float64)),
        (np.empty(0, np.int64), 2.5, np.array([2.5], np.float64)),
        (np.empty(0, np.int64), 900100012345, np.array([900100012345], np.int64)),
        (np.empty(0, np.uint8), 900100012345, np.array([900100012345], np.float64)),
        (np.empty(0, bool), True, np.array([True])),
        (np.empty(0, bool), 3, np.array([3], object)),
        (np.empty(0, np.float64), "cat", np.array(["cat"], object)),
        (np.empty(0, str), "cat", np.array(["cat"])),
        (np.empty(0, object), 3, np.array([3], object)),
        ([], 3, [3]),
    ],
    ids=[
        "int64",
        "float64",
        "fraction",
        "large-id",
        "out-of-range",
        "bool",
        "not-bool",
        "str-donor",
        "str",
        "object",
        "list",
    ],
)
def test_empty_primary_label_container_takes_donor_labels(primary, donor, expected):
    image = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 20:60] = 1
    compose = A.ReplayCompose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    data = {
        "image": image,
        "bboxes": np.empty((0, 4), np.float32),
        "labels": primary,
        "copy_paste_metadata": [{"image": image, "mask": mask, "bbox_labels": {"labels": donor}}],
    }

    first = compose(**data)
    replayed = A.ReplayCompose.replay(first["replay"], **data)

    for result in (first["labels"], replayed["labels"]):
        assert type(result) is type(expected)
        np.testing.assert_array_equal(result, expected, strict=isinstance(expected, np.ndarray))


@pytest.mark.parametrize("rows", [0, 1], ids=["no-rows", "all-rows-cropped"])
@pytest.mark.parametrize("target", ["bboxes", "keypoints"])
def test_label_array_without_rows_stays_an_array(target, rows):
    coord_format = "pascal_voc" if target == "bboxes" else "xy"
    columns = 4 if target == "bboxes" else 2
    compose = A.Compose(
        [A.Crop(x_min=5, y_min=5, x_max=9, y_max=9)], **_annotation_params(target, coord_format, ["labels"])
    )

    result = compose(
        image=np.zeros((9, 9, 3), np.uint8),
        **{target: np.array([[0, 0, 2, 2]] * rows, np.float32).reshape(-1, 4)[:, :columns]},
        labels=np.ones(rows, np.int16),
    )["labels"]

    np.testing.assert_array_equal(result, np.empty(0, np.int16), strict=True)


@pytest.mark.parametrize(
    ("transform", "selected_value", "other_value"),
    [
        (
            A.ConstrainedCoarseDropout(
                bbox_labels=["dog", "cat"],
                num_holes_range=(1, 1),
                hole_height_range=(1.0, 1.0),
                hole_width_range=(1.0, 1.0),
                p=1,
            ),
            0,
            255,
        ),
        (
            A.GuidedCoarseDropout(
                protected_bbox_labels=["dog", "cat"],
                num_holes_range=(50, 50),
                hole_height_range=(0.25, 0.25),
                hole_width_range=(0.125, 0.125),
                p=1,
            ),
            255,
            0,
        ),
    ],
    ids=["constrained", "guided"],
)
def test_dropout_ignores_requested_labels_that_the_sample_lacks(transform, selected_value, other_value):
    compose = A.Compose([transform], bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]), seed=137)

    result = compose(
        image=np.full((20, 40, 3), 255, np.uint8),
        bboxes=np.array([[0, 0, 10, 20]], np.float32),
        labels=["cat"],
        dropout_region=np.ones((20, 40), np.uint8),
    )["image"]

    assert (result[:, :10] == selected_value).all()
    assert (result[:, 10:] == other_value).any()


@pytest.mark.parametrize(
    ("primary", "donor", "expected"),
    [
        (np.array([1]), 2.5, np.array([1, 2.5], np.float64)),
        (np.array([1], np.uint8), 300, np.array([1, 300], np.float64)),
        (np.array([1], np.uint8), -1, np.array([1, -1], np.float64)),
        (np.array([1]), "cat", np.array([1, "cat"], object)),
        (np.array([1.5], np.float32), "cat", np.array([1.5, "cat"], object)),
        (np.array([1], np.uint8), np.int64(2), np.array([1, 2], np.uint8)),
        ([1], 2.5, [1, 2.5]),
        ([1], "cat", [1, "cat"]),
        ([1], "3", [1, "3"]),
        ([True], "cat", [True, "cat"]),
        ([1.5], None, [1.5, None]),
        (np.array([900100012345]), 2.5, np.array([900100012345, 2.5], np.float64)),
        (np.array([2**53 + 1]), 2.5, np.array([2**53 + 1, 2.5], object)),
    ],
    ids=[
        "fraction",
        "above-uint8",
        "below-uint8",
        "str-into-int",
        "str-into-float",
        "fits",
        "list-fraction",
        "list-str",
        "list-numeric-str",
        "list-bool",
        "list-none",
        "large-id-field",
        "beyond-float64",
    ],
)
def test_donor_labels_that_the_field_type_cannot_hold_keep_their_values(primary, donor, expected):
    image = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 20:60] = 1
    compose = A.ReplayCompose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    data = {
        "image": image,
        "bboxes": np.array([[70, 70, 90, 90]], np.float32),
        "labels": primary,
        "copy_paste_metadata": [{"image": image, "mask": mask, "bbox_labels": {"labels": donor}}],
    }

    first = compose(**data)
    replayed = A.ReplayCompose.replay(first["replay"], **data)

    for result in (first["labels"], replayed["labels"]):
        assert type(result) is type(expected)
        if isinstance(expected, np.ndarray):
            assert result.dtype == expected.dtype
            assert result.tolist() == expected.tolist()
        else:
            assert _typed(result) == _typed(expected)


@pytest.mark.parametrize("keep_donor", [True, False], ids=["kept", "cropped-out"])
def test_numeric_label_array_with_a_string_donor_label_depends_on_the_remaining_rows(keep_donor):
    image = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 20:60] = 1
    transforms = [A.CopyAndPaste(p=1)]
    if not keep_donor:
        transforms.append(A.Crop(x_min=60, y_min=60, x_max=100, y_max=100))
    compose = A.Compose(transforms, bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]), seed=137)

    result = compose(
        image=image,
        bboxes=np.array([[70, 70, 90, 90]], np.float32),
        labels=np.array([1]),
        copy_paste_metadata=[{"image": image, "mask": mask, "bbox_labels": {"labels": "cat"}}],
    )["labels"]

    assert result.tolist() == ([1, "cat"] if keep_donor else [1])
    assert result.dtype == (object if keep_donor else np.int64)


@pytest.mark.parametrize("frame_binding", [None, ["images", "frame_annotations"]], ids=["single", "frames"])
def test_label_mapping_value_that_an_integer_label_array_cannot_hold_is_kept(frame_binding):
    compose = A.Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy", label_fields=["labels"], label_mapping={"HorizontalFlip": {"labels": {1: 2.5}}}
        ),
        frame_binding=frame_binding,
    )
    image = np.zeros((9, 9, 3), np.uint8)
    annotations = {"keypoints": np.array([[1, 1]], np.float32), "labels": np.array([1])}

    if frame_binding is None:
        result = compose(image=image, **annotations)["labels"]
    else:
        result = compose(images=image[None], frame_annotations=[annotations])["frame_annotations"][0]["labels"]

    assert result.dtype == np.float64
    assert result.tolist() == [2.5]


@pytest.mark.parametrize("remaining_rows", [True, False], ids=["kept", "cropped-out"])
def test_empty_primary_label_list_stays_a_list_with_array_donor_labels(remaining_rows):
    image = np.zeros((100, 100, 3), np.uint8)
    transforms = [A.Mosaic(grid_yx=(1, 2), target_size=(100, 200), cell_shape=(100, 100), center_range=(0.5, 0.5), p=1)]
    if not remaining_rows:
        transforms.append(A.Crop(x_min=0, y_min=0, x_max=5, y_max=5))
    compose = A.Compose(transforms, bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]), seed=137)
    box = np.array([[10, 10, 90, 90]], np.float32)

    result = compose(
        image=image,
        bboxes=np.empty((0, 4), np.float32),
        labels=[],
        mosaic_metadata=[{"image": image, "bboxes": box, "bbox_labels": {"labels": np.array([3], np.int16)}}],
    )["labels"]

    assert _typed(result) == _typed([3] if remaining_rows else [])


def test_empty_primary_label_list_takes_float_donor_labels_with_nan():
    image = np.zeros((100, 100, 3), np.uint8)
    compose = A.Compose(
        [A.Mosaic(grid_yx=(1, 2), target_size=(100, 200), cell_shape=(100, 100), center_range=(0.5, 0.5), p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    boxes = np.array([[10, 10, 90, 90]] * 2, np.float32)

    result = compose(
        image=image,
        bboxes=np.empty((0, 4), np.float32),
        labels=[],
        mosaic_metadata=[{"image": image, "bboxes": boxes, "bbox_labels": {"labels": np.array([0.1, np.nan])}}],
    )["labels"]

    np.testing.assert_array_equal(result, [0.1, np.nan])


@pytest.mark.parametrize(
    ("labels", "dtype"),
    [([np.int64(2**53 + 1), 2.5], np.int64), ([np.float64(2**63)], np.int64)],
    ids=["integer-beyond-float64", "float-beyond-int64"],
)
def test_numpy_scalar_labels_are_compared_exactly(labels, dtype):
    result = restore_label_array(np.array(labels, dtype=object), np.dtype(dtype))

    assert [int(label) for label in result] == [int(label) for label in labels]


def test_label_swap_groups_equal_labels_of_different_types():
    compose = A.Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy", label_fields=["labels"], label_mapping={"HorizontalFlip": {"labels": {1: "a", "a": 1}}}
        ),
    )
    data = {
        "image": np.zeros((9, 9, 3), np.uint8),
        "keypoints": np.array([[0, 0], [1, 0], [2, 0], [3, 0]], np.float32),
    }

    typed = compose(**data, labels=[True, 1, "a", "a"])
    plain = compose(**data, labels=[1, 1, "a", "a"])

    np.testing.assert_array_equal(typed["keypoints"], plain["keypoints"])
    assert typed["labels"] == plain["labels"]


def test_replay_keeps_the_types_of_equal_primary_labels_of_the_replayed_call():
    image = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 20:60] = 1
    compose = A.ReplayCompose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    data = {
        "image": image,
        "bboxes": np.array([[70, 70, 90, 90]] * 3, np.float32),
        "labels": ["a", 1, True],
        "copy_paste_metadata": [{"image": image, "mask": mask, "bbox_labels": {"labels": "b"}}],
    }
    record = compose(**data)["replay"]

    replayed = A.ReplayCompose.replay(record, **{**data, "labels": ["a", True, 1]})["labels"]

    assert _typed(replayed) == _typed(["a", True, 1, "b"])


def test_repeated_donor_strings_share_one_reserved_code():
    manager = LabelManager()
    manager.process_field("bboxes", "labels", [1, 2])

    column = manager.process_field("bboxes", "labels", ["cat", "dog", "cat"])

    assert column[0] == column[2] != column[1]
    assert manager.restore_field("bboxes", "labels", column[:, 0]) == ["cat", "dog", "cat"]


LARGE_IDS = [16777216, 16777217, 900100012345]


@pytest.mark.parametrize("ids", [LARGE_IDS, np.array(LARGE_IDS, dtype=np.int64)], ids=["list", "int64"])
def test_bbox_integer_labels_above_float32_range_are_exact(ids):
    """Integer ids above 2**24 must survive the label round trip unchanged."""
    transform = Compose(
        [A.HorizontalFlip(p=1)],
        bbox_params=BboxParams(coord_format="pascal_voc", label_fields=["ids"]),
        strict=True,
    )

    result = transform(
        image=np.zeros((64, 64, 3), dtype=np.uint8),
        bboxes=np.array([[0, 0, 5, 5], [1, 1, 6, 6], [2, 2, 7, 7]], dtype=np.float32),
        ids=ids,
    )

    assert type(result["ids"]) is type(ids)
    if isinstance(ids, np.ndarray):
        assert result["ids"].dtype == ids.dtype
    assert list(result["ids"]) == LARGE_IDS
    assert all(isinstance(value, int) for value in np.asarray(result["ids"]).tolist())


def test_keypoint_integer_labels_above_float32_range_are_exact():
    track_ids = [123456789, 123456790]
    transform = Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=KeypointParams(coord_format="xy", label_fields=["track_ids"]),
        strict=True,
    )

    result = transform(
        image=np.zeros((64, 64, 3), dtype=np.uint8),
        keypoints=np.array([[1, 1], [2, 2]], dtype=np.float32),
        track_ids=track_ids,
    )

    assert result["track_ids"] == track_ids


@pytest.mark.parametrize(
    ("primary", "donor", "expected"),
    [
        ([1], [900100012345], [1, 900100012345]),
        ([1], [np.int64(16777217)], [1, 16777217]),
        (np.array([1]), [900100012345], np.array([1, 900100012345])),
        ([1], np.array([[16777217]]), [1, 16777217]),
        (np.array([1], np.int32), [900100012345], np.array([1, 900100012345], np.float64)),
        (np.array([1], np.float32), [16777217], np.array([1, 16777217], np.float64)),
        (np.array([1], np.float16), [100000], np.array([1, 100000], np.float64)),
        (np.array([0.5], np.float16), [0.1, np.nan], np.array([0.5, 0.1, np.nan], np.float16)),
        (np.array([0.5], np.float16), [70000.5], np.array([0.5, 70000.5], np.float64)),
        ([1], [0.1], [1, 0.1]),
        ([0.5], np.array([900100012345]), [0.5, 900100012345]),
        (np.array([1]), [2**53 + 1], np.array([1, 2**53 + 1])),
        (np.array([1.5]), [2**53 + 1], np.array([1.5, 2**53 + 1], object)),
        (np.array([0.5], np.float32), [0.1], np.array([0.5, 0.1], np.float32)),
        (np.array([0.5], np.float32), np.array([np.nan, 16777217.0]), np.array([0.5, np.nan, 16777217.0], np.float64)),
    ],
    ids=[
        "list",
        "numpy-scalar",
        "int64-array",
        "column-donor",
        "int32-array",
        "float32-array",
        "float16-array",
        "float16-array-fraction-and-nan",
        "float16-array-fraction-out-of-range",
        "fraction",
        "float-list",
        "int64-beyond-float64",
        "float64-array-beyond-float64",
        "float32-array-fraction",
        "float32-array-nan-and-id",
    ],
)
def test_donor_numbers_that_float32_cannot_hold_are_returned_exactly(primary, donor, expected):
    manager = LabelManager()
    columns = [manager.process_field("bboxes", "ids", labels) for labels in (primary, donor)]

    restored = manager.restore_field("bboxes", "ids", np.concatenate(columns).ravel())

    if isinstance(expected, np.ndarray):
        assert restored.dtype == expected.dtype
        np.testing.assert_array_equal(restored, expected)
    else:
        assert restored == expected


@pytest.mark.parametrize(
    ("labels", "mapping", "expected"),
    [
        ([1, 2], {1: 900100012345}, [900100012345, 2]),
        ([1, 2], {"1": "900100012345"}, [900100012345, 2]),
        (np.array([1, 2]), {1: 900100012345}, [900100012345, 2]),
        (np.array([0.1, 0.5], np.float32), {0.1: 2.0}, [2.0, 0.5]),
        ([1, 2], {16777217: 5, 2: 16777217}, [1, 16777217]),
        ([16777216, 2], {16777216: 7, 16777216.5: 8}, [7, 2]),
    ],
    ids=["target", "json-strings", "array", "float32-source", "rounded-source-does-not-match", "explicit-source-wins"],
)
def test_numeric_label_mapping_keeps_values_that_float32_cannot_hold(labels, mapping, expected):
    compose = A.Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy", label_fields=["ids"], label_mapping={"HorizontalFlip": {"ids": mapping}}
        ),
    )

    keypoints = np.array([[1, 1], [5, 5]], np.float32)

    result = compose(image=np.zeros((9, 9, 3), np.uint8), keypoints=keypoints, ids=labels)["ids"]

    assert sorted(result) == sorted(expected)


@pytest.mark.parametrize("donor_id", [16777217, 900100012345])
def test_label_mapping_matches_a_large_donor_id(donor_id):
    image = np.zeros((100, 100, 3), np.uint8)
    compose = A.Compose(
        [
            A.Mosaic(grid_yx=(1, 2), target_size=(100, 200), cell_shape=(100, 100), center_range=(0.5, 0.5), p=1),
            A.HorizontalFlip(p=1),
        ],
        keypoint_params=A.KeypointParams(
            "xy",
            label_fields=["ids"],
            label_mapping={"HorizontalFlip": {"ids": {donor_id: 7}}},
        ),
        seed=137,
    )
    donor = {"image": image, "keypoints": np.array([[50, 50]], np.float32), "keypoint_labels": {"ids": [donor_id]}}

    keypoints = np.array([[50, 50]], np.float32)

    result = compose(image=image, keypoints=keypoints, ids=[16777216], mosaic_metadata=[donor])["ids"]

    assert sorted(result) == [7, 16777216]


@pytest.mark.parametrize(
    "dropout",
    [
        A.ConstrainedCoarseDropout(
            bbox_labels=[900100012345],
            num_holes_range=(1, 1),
            hole_height_range=(0.5, 0.5),
            hole_width_range=(0.5, 0.5),
            fill=255,
            p=1,
        ),
        A.GuidedCoarseDropout(
            protected_bbox_labels=[900100012345],
            num_holes_range=(20, 20),
            hole_height_range=(0.2, 0.2),
            hole_width_range=(0.2, 0.2),
            fill=255,
            p=1,
        ),
    ],
    ids=["constrained", "guided"],
)
def test_dropout_label_selection_matches_a_large_donor_id(dropout):
    image = np.zeros((100, 100, 3), np.uint8)
    compose = A.Compose(
        [
            A.Mosaic(grid_yx=(1, 2), target_size=(100, 200), cell_shape=(100, 100), center_range=(0.5, 0.5), p=1),
            dropout,
        ],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["ids"]),
        seed=137,
    )
    box = np.array([[10, 10, 90, 90]], np.float32)
    donor = {"image": image, "bboxes": box, "bbox_labels": {"ids": [900100012345]}}

    region = np.ones((100, 200), np.uint8)

    result = compose(image=image, bboxes=box, ids=[1], mosaic_metadata=[donor], dropout_region=region)

    donor_box = result["bboxes"][result["ids"].index(900100012345)]
    x_min, y_min, x_max, y_max = donor_box.astype(int)
    holes_in_donor_box = (result["image"][y_min:y_max, x_min:x_max] == 255).any()
    assert holes_in_donor_box == isinstance(dropout, A.ConstrainedCoarseDropout)


def test_float32_label_array_keeps_its_precision_for_added_fractions():
    result = restore_label_array(np.array([np.float32(0.5), 0.1], dtype=object), np.dtype(np.float32))

    assert result.dtype == np.float32


def test_float16_label_array_widens_for_a_fraction_out_of_its_range():
    result = restore_label_array(np.array([0.5, 70000.5], dtype=object), np.dtype(np.float16))

    assert result.tolist() == [0.5, 70000.5]


@pytest.mark.parametrize("selection", [["cat"], ["cat", np.int64(1)]], ids=["string", "string-and-number"])
@pytest.mark.parametrize("label_fields", [["labels"], None], ids=["numeric-field", "label-column"])
@pytest.mark.parametrize("transform_cls", [A.ConstrainedCoarseDropout, A.GuidedCoarseDropout])
def test_dropout_string_selection_of_numeric_labels_does_not_raise(transform_cls, label_fields, selection):
    image = np.zeros((100, 100, 3), np.uint8)
    argument = "bbox_labels" if transform_cls is A.ConstrainedCoarseDropout else "protected_bbox_labels"
    compose = A.Compose(
        [transform_cls(**{argument: selection}, num_holes_range=(1, 1), p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=label_fields),
        seed=137,
    )
    data = {"image": image, "bboxes": np.array([[10, 10, 90, 90, 1]], np.float32)}
    if label_fields:
        data = {"image": image, "bboxes": data["bboxes"][:, :4], "labels": [1]}

    with pytest.warns(UserWarning, match="not numbers"):
        result = compose(**data, dropout_region=np.ones((100, 100), np.uint8))

    assert len(result["bboxes"]) == 1


def test_replay_restores_large_donor_ids():
    image = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 20:60] = 1
    compose = A.ReplayCompose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["ids"]),
        seed=137,
    )
    data = {
        "image": image,
        "bboxes": np.array([[70, 70, 90, 90]], np.float32),
        "ids": [1],
        "copy_paste_metadata": [{"image": image, "mask": mask, "bbox_labels": {"ids": 900100012345}}],
    }
    first = compose(**data)

    replayed = A.ReplayCompose.replay(first["replay"], **data)

    assert replayed["ids"] == first["ids"] == [1, 900100012345]


def test_donor_ids_beyond_original_dtype_are_not_wrapped():
    manager = LabelManager()
    encoded = manager.process_field("bboxes", "ids", np.array([16777217], dtype=np.int32))
    donor = manager.process_field("bboxes", "ids", [3_000_000_000])

    restored = manager.restore_field("bboxes", "ids", np.concatenate([encoded, donor]).ravel())

    assert restored.tolist() == [16777217, 3_000_000_000]


def test_constrained_coarse_dropout_accepts_empty_label_fields():
    transform = A.Compose(
        [A.ConstrainedCoarseDropout(bbox_labels=[1], p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=[]),
        strict=True,
    )

    result = transform(
        image=np.zeros((64, 64, 3), dtype=np.uint8),
        bboxes=np.array([[10, 10, 30, 30, 1]], dtype=np.float32),
    )

    assert len(result["bboxes"]) == 1


def test_empty_numeric_label_mapping_is_accepted():
    transform = A.Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=["ids"],
            label_mapping={"HorizontalFlip": {"ids": {}}},
        ),
        strict=True,
    )

    result = transform(
        image=np.zeros((64, 64, 3), dtype=np.uint8),
        keypoints=np.array([[1, 1]], dtype=np.float32),
        ids=[1],
    )

    assert result["ids"] == [1]


def test_float32_key_does_not_hide_large_integer_mapping_value():
    assert has_values_beyond_float32([np.float32(16777216), 16777217])


def test_string_labels():
    bboxes = np.array([[0, 0, 10, 10], [10, 10, 20, 20], [20, 20, 30, 30]], dtype=np.float32)
    labels = ["cat", "dog", "bird"]

    transform = Compose(
        [NoOp(p=1.0)],
        bbox_params=BboxParams(
            coord_format="pascal_voc",
            label_fields=["labels"],
        ),
        strict=True,
    )

    transformed = transform(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bboxes=bboxes,
        labels=labels,
    )

    # Check that string labels are preserved exactly
    assert transformed["labels"] == labels


def test_empty_labels():
    transform = Compose(
        [NoOp(p=1.0)],
        bbox_params=BboxParams(
            coord_format="pascal_voc",
            label_fields=["labels"],
        ),
        strict=True,
    )

    transformed = transform(
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        bboxes=np.empty((0, 4), dtype=np.float32),
        labels=[],
    )

    assert transformed["labels"] == []


@pytest.mark.parametrize(
    ["transforms_config", "strict", "should_raise"],
    [
        # Valid parameters, no error expected
        (
            [
                NoOp(p=0.5),
                OneOf([NoOp(p=0.7)], p=1.0),
                Sequential([NoOp(p=0.3)], p=1.0),
            ],
            True,
            False,
        ),
        # Invalid param in root level, should raise with strict=True
        (
            [
                NoOp(p=0.5, invalid_param=123),
                OneOf([NoOp(p=0.7)], p=1.0),
                Sequential([NoOp(p=0.3)], p=1.0),
            ],
            True,
            True,
        ),
        # Invalid param in OneOf, should raise with strict=True
        (
            [
                NoOp(p=0.5),
                OneOf([NoOp(p=0.7, invalid_param=123)], p=1.0),
                Sequential([NoOp(p=0.3)], p=1.0),
            ],
            True,
            True,
        ),
        # Multiple invalid params, should raise with strict=True
        (
            [
                NoOp(p=0.5, invalid1=123),
                OneOf([NoOp(p=0.7, invalid2=456)], p=1.0),
                Sequential([NoOp(p=0.3, invalid3=789)], p=1.0),
            ],
            True,
            True,
        ),
        # Invalid params but strict=False, should only warn
        (
            [
                NoOp(p=0.5, invalid1=123),
                OneOf([NoOp(p=0.7, invalid2=456)], p=1.0),
                Sequential([NoOp(p=0.3, invalid3=789)], p=1.0),
            ],
            False,
            False,
        ),
    ],
)
def test_strict_validation_in_compose(
    transforms_config: list[Any],
    strict: bool,
    should_raise: bool,
) -> None:
    """Test that strict parameter properly validates unknown parameters."""
    if should_raise:
        with pytest.raises(ValueError, match="are not valid for transform"):
            Compose(transforms_config, strict=strict)
    else:
        with warnings.catch_warnings(record=True) as w:
            Compose(transforms_config, strict=strict)
            if not strict and any("invalid" in str(t) for t in transforms_config):
                assert len(w) > 0
                assert any("are not valid for transform" in str(warn.message) for warn in w)


def test_transform_strict_mode_raises_error():
    with pytest.raises(ValueError, match="Argument\\(s\\) 'invalid_param' are not valid for transform Blur"):
        A.Blur(strict=True, invalid_param=123)


def test_transform_non_strict_mode_shows_warning():
    with pytest.warns(UserWarning, match="Argument\\(s\\) 'invalid_param' are not valid for transform Blur"):
        transform = A.Blur(invalid_param=123)
        assert transform.p == 0.5  # Check that transform was still created with default values


def test_transform_valid_params_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Convert warnings to errors to ensure none are raised
        transform = A.Blur(p=0.7, blur_range=(3, 5))
        assert transform.p == 0.7
        assert transform.blur_range == (3, 5)


def test_transform_multiple_invalid_params():
    with pytest.raises(ValueError, match="Argument\\(s\\) 'invalid1, invalid2' are not valid for transform Blur"):
        A.Blur(strict=True, invalid1=123, invalid2=456)


def test_transform_strict_with_valid_params():
    transform = A.Blur(strict=True, p=0.7, blur_range=(3, 5))
    assert transform.p == 0.7
    assert transform.blur_range == (3, 5)


@pytest.mark.parametrize(
    ["augmentation_cls", "params"],
    get_primary_dual_transform_params(
        custom_arguments={},
        except_augmentations={
            A.PixelDropout,
            A.RandomCrop,
            A.Crop,
            A.CenterCrop,
            A.FDA,
            A.HistogramMatching,
            A.Lambda,
            A.BBoxSafeRandomCrop,
            A.OverlayElements,
            A.FromFloat,
            A.MaskDropout,
            A.XYMasking,
            A.TimeMasking,
            A.FrequencyMasking,
            A.Erasing,
            A.RandomCropNearBBox,
            A.GridDropout,
            A.CoarseDropout,
            A.ConstrainedCoarseDropout,
            A.RandomRotate90,
            A.D4,
            A.HorizontalFlip,
            A.VerticalFlip,
            A.Transpose,
            A.NoOp,
            A.RandomSizedBBoxSafeCrop,
            A.RandomRotate90,
            A.TimeReverse,
            A.TimeMasking,
            A.ThinPlateSpline,
            A.ElasticTransform,
            A.PiecewiseAffine,
            A.ShiftScaleRotate,
            A.RandomScale,
            A.Resize,
            A.RandomResizedCrop,
            A.RandomGridShuffle,
            A.OpticalDistortion,
            A.Morphological,
            A.AtLeastOneBBoxRandomCrop,
            A.Mosaic,
            A.BBoxSubsetSafeRandomCrop,
        },
    ),
)
@pytest.mark.parametrize(
    "border_mode",
    [
        cv2.BORDER_CONSTANT,
        cv2.BORDER_REPLICATE,
        cv2.BORDER_REFLECT,
        cv2.BORDER_WRAP,
        cv2.BORDER_REFLECT_101,
        cv2.BORDER_REFLECT101,
    ],
)
def test_mask_interpolation(augmentation_cls, params, border_mode, image):
    mask = image.copy()

    # Use helper for safe param copying
    params = TransformTestHelper.safe_copy_params(params)
    params["interpolation"] = cv2.INTER_LINEAR
    params["mask_interpolation"] = cv2.INTER_LINEAR
    params["border_mode"] = border_mode
    params["fill"] = 10
    params["fill_mask"] = 10

    transform = A.Compose([augmentation_cls(**params, p=1)], seed=137, strict=False)

    call_kw: dict[str, Any] = {"image": image, "mask": mask}
    if augmentation_cls == A.CopyAndPaste:
        call_kw["copy_paste_metadata"] = []
    elif augmentation_cls == A.GuidedCoarseDropout:
        call_kw["dropout_region"] = np.ones(image.shape[:2], dtype=np.uint8)
    transform(**call_kw)


@pytest.mark.parametrize(
    "params, strict, expected_outcome, expected_error_params",
    [
        # Valid cases
        ({"rotate": (45, 45)}, False, "valid", []),
        ({"rotate": (45, 45), "p": 0.5}, False, "valid", []),
        # Invalid parameter names (affected by strict)
        ({"rotate": (45, 45), "invalid_param": 123}, False, "warning", []),
        ({"rotate": (45, 45), "invalid_param": 123}, True, "error", ["invalid_param"]),
        ({"rotate": (45, 45), "wrong_param": 0.5, "bad_param": 30}, False, "warning", []),
        # Invalid parameter values (always error, regardless of strict)
        ({"rotate": (45, 45), "p": 1.5}, False, "value_error", ["p"]),
        ({"rotate": (45, 45), "p": -0.5}, False, "value_error", ["p"]),
        # Multiple invalid values
        (
            {"interpolation": -1, "mask_interpolation": -1, "p": 1.5},
            False,
            "value_error",
            ["interpolation", "mask_interpolation", "p"],
        ),
    ],
)
def test_affine_invalid_parameters(params, strict, expected_outcome, expected_error_params):
    if expected_outcome == "valid":
        transform = A.Affine(**params)
        assert transform is not None
        assert not hasattr(transform, "invalid_args") or not transform.invalid_args

    elif expected_outcome == "warning":
        transform = A.Affine(strict=strict, **params)
        assert hasattr(transform, "invalid_args")
        invalid_params = set(params.keys()) - {
            "rotate",
            "p",
            "scale",
            "translate_percent",
            "translate_px",
            "interpolation",
            "mask_interpolation",
            "mode",
            "fit_output",
            "keep_ratio",
        }
        assert set(transform.invalid_args) == invalid_params

    elif expected_outcome == "error":
        with pytest.raises(ValueError) as excinfo:
            A.Affine(strict=strict, **params)
        error_msg = str(excinfo.value)
        for param in expected_error_params:
            assert param in error_msg

    elif expected_outcome == "value_error":
        with pytest.raises(ValueError) as excinfo:
            A.Affine(strict=strict, **params)
        error_msg = str(excinfo.value)

        # Verify that ALL expected error parameters are in the message
        for param in expected_error_params:
            assert param in error_msg

        if len(expected_error_params) > 1:
            # Count unique parameters mentioned in the error
            error_params = {param for param in expected_error_params if param in error_msg}

            assert len(error_params) == len(expected_error_params), (
                f"Expected validation errors for {expected_error_params}, got errors for {error_params}"
            )


@pytest.mark.parametrize(
    ["bbox_format", "bboxes"],
    [
        ("coco", [[15, 12, 30, 40], [50, 50, 15, 40]]),
        ("pascal_voc", [[15, 12, 45, 52], [50, 50, 65, 90]]),
        ("albumentations", [[0.15, 0.12, 0.45, 0.52], [0.5, 0.5, 0.65, 0.9]]),
        (
            "yolo",
            [
                [(15 + 30 / 2) / 100, (12 + 40 / 2) / 100, 30 / 100, 40 / 100],
                [(50 + 15 / 2) / 100, (50 + 40 / 2) / 100, 15 / 100, 40 / 100],
            ],
        ),
    ],
)
def test_bbox_hflip_hflip_no_labels(bbox_format: str, bboxes: list[list[float]]):
    """Check applying HorizontalFlip twice returns the original bboxes without labels."""
    image = np.ones((100, 100, 3))
    original_bboxes = np.array(bboxes, dtype=np.float32)

    aug = A.Compose(
        [A.HorizontalFlip(p=1.0), A.HorizontalFlip(p=1.0)],
        bbox_params=A.BboxParams(coord_format=bbox_format),  # No label_fields specified
        strict=True,
    )
    transformed = aug(image=image, bboxes=original_bboxes)

    np.testing.assert_allclose(transformed["bboxes"], original_bboxes, atol=1e-6, rtol=1e-5, equal_nan=False)


def test_bbox_hflip_idempotence_property():
    """Property test: HorizontalFlip twice with random valid bboxes."""
    import hypothesis.strategies as st
    from hypothesis import given, settings

    @given(
        st.lists(
            st.tuples(
                st.floats(
                    0.0,
                    0.7,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                ),  # x_min
                st.floats(
                    0.0,
                    0.7,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                ),  # y_min
                st.floats(
                    0.3,
                    1.0,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                ),  # x_max
                st.floats(
                    0.3,
                    1.0,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                ),  # y_max
            ).filter(lambda x: x[2] > x[0] + 0.01 and x[3] > x[1] + 0.01),
            min_size=1,
            max_size=10,
        ),
    )
    @settings(max_examples=50, deadline=2000)
    def property_test(bboxes_list):
        if not bboxes_list:
            return

        image = np.ones((100, 100, 3), dtype=np.uint8)
        original_bboxes = np.array(bboxes_list, dtype=np.float32)

        aug = A.Compose(
            [A.HorizontalFlip(p=1.0), A.HorizontalFlip(p=1.0)],
            bbox_params=A.BboxParams(coord_format="albumentations"),
            strict=True,
        )
        transformed = aug(image=image, bboxes=original_bboxes)

        np.testing.assert_allclose(transformed["bboxes"], original_bboxes, atol=1e-6, rtol=1e-5, equal_nan=False)

    property_test()


@pytest.mark.parametrize(
    ["kp_format", "keypoints"],
    [
        ("xy", [[15, 12], [50, 50]]),  # Standard (x, y)
        ("yx", [[12, 15], [50, 50]]),  # Reversed (y, x)
        ("xya", [[15, 12, 90], [50, 50, 45]]),  # With angle
        ("xys", [[15, 12, 1.5], [50, 50, 0.8]]),  # With scale
        ("xyz", [[15, 12, 5], [50, 50, 10]]),  # With z-coordinate
    ],
)
def test_keypoint_hflip_hflip_no_labels(kp_format: str, keypoints: list[list[float]]):
    """Check applying HorizontalFlip twice returns the original keypoints without labels."""
    image = np.ones((100, 100, 3))
    original_keypoints = np.array(keypoints, dtype=np.float32)

    aug = A.Compose(
        [A.HorizontalFlip(p=1.0), A.HorizontalFlip(p=1.0)],
        keypoint_params=A.KeypointParams(coord_format=kp_format),  # No label_fields specified
        strict=True,
    )
    transformed = aug(image=image, keypoints=original_keypoints)

    np.testing.assert_allclose(transformed["keypoints"], original_keypoints, atol=1e-6, rtol=1e-5, equal_nan=False)


def test_keypoint_hflip_idempotence_property():
    """Property test: HorizontalFlip twice with random valid keypoints.

    Note: Keypoints near edges (>= image dimensions) or duplicates may be filtered out.
    This tests that remaining keypoints preserve idempotence property.
    """
    import hypothesis.strategies as st
    from hypothesis import given, settings

    @given(
        st.lists(
            st.tuples(
                st.floats(
                    5.0,
                    94.99,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                ),  # x (well inside bounds)
                st.floats(
                    5.0,
                    94.99,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                ),  # y (well inside bounds)
            ),
            min_size=1,
            max_size=20,
            unique=True,  # avoid duplicates which may be filtered
        ),
    )
    @settings(max_examples=50, deadline=2000)
    def property_test(keypoints_list):
        if not keypoints_list:
            return

        image = np.ones((100, 100, 3), dtype=np.uint8)
        original_keypoints = np.array(keypoints_list, dtype=np.float32)

        aug = A.Compose(
            [A.HorizontalFlip(p=1.0), A.HorizontalFlip(p=1.0)],
            keypoint_params=A.KeypointParams(coord_format="xy"),
            strict=True,
        )
        transformed = aug(image=image, keypoints=original_keypoints)

        # Result keypoints should match original (idempotence)
        # Some might be filtered if invalid, but shape and values should match
        assert transformed["keypoints"].shape == original_keypoints.shape
        np.testing.assert_allclose(transformed["keypoints"], original_keypoints, atol=1e-5, rtol=1e-5, equal_nan=False)

    property_test()


def test_compose_with_empty_masks():
    """Test that Compose can handle an empty masks array."""
    transform = Compose(
        [
            A.Resize(288, 384),
            A.ToFloat(max_value=255),
        ],
    )
    image = np.zeros((288, 384, 3), dtype=np.uint8)
    result = transform(image=image, masks=np.array([]))
    # Verify that the result contains an empty masks array
    assert "masks" in result
    assert isinstance(result["masks"], np.ndarray)
    assert len(result["masks"]) == 0


def test_grayscale_image_handling():
    """Test that grayscale images are handled correctly."""
    grayscale_image = np.random.rand(100, 200).astype(np.float32)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.RandomBrightnessContrast(p=1.0),
        ],
    )

    result = transform(image=grayscale_image)

    # Check that output has same shape as input
    assert result["image"].shape == grayscale_image.shape
    assert result["image"].ndim == 2


def test_grayscale_images_batch_handling():
    """Test that batches of grayscale images are handled correctly."""
    batch_size = 4
    grayscale_images = np.random.rand(batch_size, 100, 200).astype(np.float32)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.RandomBrightnessContrast(p=1.0),
        ],
    )

    result = transform(images=grayscale_images)

    # Check that output has same shape as input
    assert result["images"].shape == grayscale_images.shape
    assert result["images"].ndim == 3


def test_grayscale_volume_handling():
    """Test that grayscale volume data is handled correctly."""
    grayscale_volume = np.random.rand(50, 100, 200).astype(np.float32)

    transform = A.Compose(
        [
            A.NoOp(p=1.0),  # NoOp supports all canonical targets
        ],
    )

    result = transform(volume=grayscale_volume)

    # Check that output has same shape as input
    assert result["volume"].shape == grayscale_volume.shape
    assert result["volume"].ndim == 3


def test_mixed_grayscale_rgb_handling():
    """Test that mixed grayscale and RGB data are handled correctly."""
    grayscale_image = np.random.rand(100, 200).astype(np.float32)
    rgb_mask = np.random.rand(100, 200, 3).astype(np.float32)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
        ],
    )

    result = transform(image=grayscale_image, mask=rgb_mask)

    assert result["image"].shape == grayscale_image.shape
    assert result["mask"].shape == rgb_mask.shape


def test_grayscale_with_channel_dimension():
    """Test that data with explicit channel dimension is preserved."""
    image_with_channel = np.random.rand(100, 200, 1).astype(np.float32)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.RandomBrightnessContrast(p=1.0),
        ],
    )

    result = transform(image=image_with_channel)

    # Check that shape is preserved (channel dimension remains)
    assert result["image"].shape == image_with_channel.shape
    assert result["image"].ndim == 3


def test_grayscale_array_handling():
    """Test that arrays of grayscale images are handled correctly."""
    grayscale_array = np.random.rand(3, 100, 200).astype(np.float32)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
        ],
    )

    result = transform(images=grayscale_array)

    # Check the output
    assert "images" in result
    assert isinstance(result["images"], np.ndarray)
    assert result["images"].shape == grayscale_array.shape  # Still (N, H, W)
    assert result["images"].ndim == 3


def test_uint8_grayscale_handling():
    """Test that uint8 grayscale images work correctly."""
    grayscale_uint8 = np.random.randint(0, 256, (100, 200), dtype=np.uint8)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.RandomBrightnessContrast(brightness_range=(-0.2, 0.2), contrast_range=(-0.2, 0.2), p=1.0),
        ],
    )

    result = transform(image=grayscale_uint8)

    assert result["image"].shape == grayscale_uint8.shape
    assert result["image"].dtype == np.uint8


def test_grayscale_with_transforms_expecting_channels():
    """Test transforms that expect channel information work with grayscale."""
    grayscale_image = np.random.rand(100, 200).astype(np.float32)

    # Create transform that typically expects channels
    transform = A.Compose(
        [
            A.ChannelShuffle(p=1.0),  # Should handle single channel gracefully
            A.ToGray(p=1.0),  # Should detect it's already grayscale
        ],
    )

    result = transform(image=grayscale_image)

    assert result["image"].shape == grayscale_image.shape


def test_grayscale_shape_check_with_strict():
    """Test that shape checking works correctly with grayscale images."""
    grayscale_image = np.random.rand(100, 200).astype(np.float32)
    grayscale_mask = np.random.rand(100, 200).astype(np.float32)

    # This should work - same H,W dimensions
    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
        ],
        strict=True,
        is_check_shapes=True,
    )

    result = transform(image=grayscale_image, mask=grayscale_mask)
    assert result["image"].shape == grayscale_image.shape
    assert result["mask"].shape == grayscale_mask.shape

    # Create mask with different H,W - should fail
    wrong_mask = np.random.rand(150, 200).astype(np.float32)

    with pytest.raises(ValueError, match=r"image \(100, 200\).*mask \(150, 200\)"):
        transform(image=grayscale_image, mask=wrong_mask)


def test_grayscale_with_bbox_params():
    """Test that grayscale images work correctly with bbox transformations."""
    grayscale_image = np.random.rand(100, 200).astype(np.float32)
    bboxes = np.array([[10, 10, 50, 50]], dtype=np.float32)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
        ],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
    )

    result = transform(image=grayscale_image, bboxes=bboxes)

    assert result["image"].shape == grayscale_image.shape
    assert result["image"].ndim == 2
    # Check that bboxes were transformed
    assert len(result["bboxes"]) == len(bboxes)


def test_grayscale_with_keypoint_params():
    """Test that grayscale images work correctly with keypoint transformations."""
    grayscale_image = np.random.rand(100, 200).astype(np.float32)
    keypoints = np.array([[30, 40], [150, 80]], dtype=np.float32)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
        ],
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )

    result = transform(image=grayscale_image, keypoints=keypoints)

    assert result["image"].shape == grayscale_image.shape
    assert result["image"].ndim == 2
    assert len(result["keypoints"]) == len(keypoints)


def test_grayscale_mask_handling():
    """Test that grayscale masks are handled correctly."""
    grayscale_mask = np.random.randint(0, 2, (100, 200)).astype(np.uint8)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.Rotate(angle_range=(-45, 45), p=1.0),
        ],
    )

    result = transform(mask=grayscale_mask)

    # Check that output has same shape as input
    assert result["mask"].shape == grayscale_mask.shape
    assert result["mask"].ndim == 2


def test_grayscale_masks_batch_handling():
    """Test that batches of grayscale masks are handled correctly."""
    batch_size = 4
    grayscale_masks = np.random.randint(0, 2, (batch_size, 100, 200)).astype(np.uint8)

    transform = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.Rotate(angle_range=(-45, 45), p=1.0),
        ],
    )

    result = transform(masks=grayscale_masks)

    # Check that output has same shape as input
    assert result["masks"].shape == grayscale_masks.shape
    assert result["masks"].ndim == 3


def test_grayscale_mask3d_handling():
    """Test that grayscale 3D masks are handled correctly."""
    grayscale_mask3d = np.random.randint(0, 2, (50, 100, 200)).astype(np.uint8)

    transform = A.Compose(
        [
            A.NoOp(p=1.0),  # NoOp supports all targets including mask3d
        ],
    )

    result = transform(mask3d=grayscale_mask3d)

    # Check that output has same shape as input
    assert result["mask3d"].shape == grayscale_mask3d.shape
    assert result["mask3d"].ndim == 3


# --- user_data target tests ---


def test_user_data_passthrough_by_default() -> None:
    """user_data passes through unchanged when no transform overrides apply_to_user_data."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    payload = {"caption": "a dog on the left", "count": 137}

    transform = A.Compose([A.HorizontalFlip(p=1.0)])
    result = transform(image=image, user_data=payload)

    assert result["user_data"] is payload


def test_user_data_custom_override() -> None:
    """A custom transform can mutate user_data via apply_to_user_data."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class FlipAwareFlip(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: dict, **params: Any) -> dict:
            return {**data, "flipped": True}

    transform = A.Compose([FlipAwareFlip(p=1.0)])
    result = transform(image=image, user_data={"flipped": False})

    assert result["user_data"]["flipped"] is True


def test_user_data_survives_multi_transform_pipeline() -> None:
    """user_data is preserved through a multi-transform pipeline."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    call_log: list[str] = []

    class LoggingFlip(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            call_log.append("flip")
            return [*data, "flip"]

    class LoggingBlur(A.GaussianBlur):
        _targets = (*A.GaussianBlur._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            call_log.append("blur")
            return [*data, "blur"]

    transform = A.Compose([LoggingFlip(p=1.0), LoggingBlur(p=1.0)])
    result = transform(image=image, user_data=[])

    assert result["user_data"] == ["flip", "blur"]


def test_user_data_none_passthrough() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    transform = A.Compose([A.HorizontalFlip(p=1.0)])
    result = transform(image=image, user_data=None)
    assert result["user_data"] is None


@pytest.mark.parametrize(
    "payload",
    [
        "plain string",
        137,
        [1, 2, 3],
        {"nested": {"key": "value"}},
        (1, 2, 3),
    ],
)
def test_user_data_arbitrary_types(payload: Any) -> None:
    """user_data supports arbitrary Python types."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    transform = A.Compose([A.NoOp(p=1.0)])
    result = transform(image=image, user_data=payload)
    assert result["user_data"] == payload


def test_user_data_passthrough_when_transform_skipped_p0() -> None:
    """user_data passes through when transform has p=0 and does not run."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    payload = {"value": 137}

    class MutatingFlip(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: dict, **params: Any) -> dict:
            return {**data, "mutated": True}

    transform = A.Compose([MutatingFlip(p=0.0)])
    result = transform(image=image, user_data=payload)

    assert result["user_data"] == payload
    assert "mutated" not in result["user_data"]


def test_user_data_oneof() -> None:
    """user_data flows through OneOf; only the selected transform mutates it."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class FlipMutator(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            return [*data, "flip"]

    class BlurMutator(A.GaussianBlur):
        _targets = (*A.GaussianBlur._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            return [*data, "blur"]

    transform = A.Compose(
        [A.OneOf([FlipMutator(p=1.0), BlurMutator(p=1.0)], p=1.0)],
    )
    result = transform(image=image, user_data=[])

    assert len(result["user_data"]) == 1
    assert result["user_data"][0] in ("flip", "blur")


def test_user_data_someof() -> None:
    """user_data flows through SomeOf; each selected transform mutates it."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class FlipMutator(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            return [*data, "flip"]

    class BlurMutator(A.GaussianBlur):
        _targets = (*A.GaussianBlur._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            return [*data, "blur"]

    transform = A.Compose(
        [A.SomeOf([FlipMutator(p=1.0), BlurMutator(p=1.0)], n=2, p=1.0)],
    )
    result = transform(image=image, user_data=[])

    assert set(result["user_data"]) == {"flip", "blur"}


def test_user_data_sequential() -> None:
    """user_data flows through Sequential in order."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class A1(A.NoOp):
        _targets = (*A.NoOp._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            return [*data, "a"]

    class B1(A.NoOp):
        _targets = (*A.NoOp._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            return [*data, "b"]

    transform = A.Compose([A.Sequential([A1(p=1.0), B1(p=1.0)], p=1.0)])
    result = transform(image=image, user_data=[])

    assert result["user_data"] == ["a", "b"]


def test_user_data_random_order() -> None:
    """user_data flows through RandomOrder; order depends on selection."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class FlipMutator(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            return [*data, "flip"]

    class BlurMutator(A.GaussianBlur):
        _targets = (*A.GaussianBlur._targets, "user_data")

        def apply_to_user_data(self, data: list, **params: Any) -> list:
            return [*data, "blur"]

    transform = A.Compose(
        [A.RandomOrder([FlipMutator(p=1.0), BlurMutator(p=1.0)], n=2, replace=False, p=1.0)],
    )
    result = transform(image=image, user_data=[])

    assert set(result["user_data"]) == {"flip", "blur"}


def test_user_data_replay_compose() -> None:
    """user_data survives ReplayCompose record and replay."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class FlipMutator(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: dict, **params: Any) -> dict:
            return {**data, "flipped": True}

    transform = A.ReplayCompose([FlipMutator(p=1.0)])
    result = transform(image=image, user_data={"flipped": False})

    assert result["user_data"]["flipped"] is True
    saved = result["replay"]

    replayed = A.ReplayCompose.replay(saved, image=image, user_data={"flipped": False})
    assert replayed["user_data"]["flipped"] is True


@pytest.mark.parametrize("custom_handler", [False, True])
def test_user_data_additional_targets(custom_handler: bool) -> None:
    """Aliases preserve user_data unless the transform declares a custom handler."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class FlipMutator(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: dict, **params: Any) -> dict:
            return {**data, "mutated": True}

    transform = A.Compose(
        [FlipMutator(p=1.0) if custom_handler else A.HorizontalFlip(p=1.0)],
        additional_targets={"caption": "user_data"},
        strict=True,
    )
    result = transform(image=image, caption={"mutated": False})

    assert result["caption"] == {"mutated": custom_handler}


@pytest.mark.parametrize("custom_handler", [False, True])
def test_user_data_strict_mode(custom_handler: bool) -> None:
    """Strict validation accepts user_data independently of active target support."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class FlipMutator(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: dict, **params: Any) -> dict:
            return {**data, "flipped": True}

    transform = A.Compose(
        [FlipMutator(p=1.0) if custom_handler else A.HorizontalFlip(p=1.0)],
        strict=True,
    )
    result = transform(image=image, user_data={"flipped": False})
    assert result["user_data"] == {"flipped": custom_handler}
    assert ("user_data" in transform.transforms[0].available_keys) == custom_handler


def test_user_data_with_bboxes() -> None:
    """user_data flows alongside bbox_params."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bboxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
    labels = [1]

    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
    )
    result = transform(
        image=image,
        bboxes=bboxes,
        labels=labels,
        user_data={"caption": "car"},
    )

    assert result["user_data"] == {"caption": "car"}
    assert len(result["bboxes"]) == 1
    assert result["labels"] == [1]


def test_user_data_with_keypoints() -> None:
    """user_data flows alongside keypoint_params."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    keypoints = np.array([[50, 50]], dtype=np.float32)
    labels = [0]

    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["labels"]),
    )
    result = transform(
        image=image,
        keypoints=keypoints,
        labels=labels,
        user_data={"note": "center"},
    )

    assert result["user_data"] == {"note": "center"}
    assert len(result["keypoints"]) == 1


def test_user_data_batch_images() -> None:
    """Single user_data value applies to whole batch of images."""
    images = np.zeros((3, 50, 50, 3), dtype=np.uint8)

    class BatchMutator(A.NoOp):
        _targets = (*A.NoOp._targets, "user_data")

        def apply_to_user_data(self, data: dict, **params: Any) -> dict:
            return {**data, "batch_count": data.get("batch_count", 0) + 1}

    transform = A.Compose([BatchMutator(p=1.0)])
    result = transform(images=images, user_data={"batch_count": 0})

    assert result["user_data"]["batch_count"] == 1


def test_user_data_exception_propagates() -> None:
    """Exception in apply_to_user_data propagates to caller."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class FailingTransform(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: Any, **params: Any) -> Any:
            raise ValueError("user_data error")

    transform = A.Compose([FailingTransform(p=1.0)])
    with pytest.raises(ValueError, match="user_data error"):
        transform(image=image, user_data={"x": 1})


def test_user_data_passthrough_returns_same_object() -> None:
    """Default passthrough returns the same object (identity)."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    payload = {"mutable": []}

    transform = A.Compose([A.HorizontalFlip(p=1.0)])
    result = transform(image=image, user_data=payload)

    assert result["user_data"] is payload


def test_user_data_custom_override_returns_new_object() -> None:
    """Custom override can return a new object."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    payload = {"x": 1}

    class NewObjTransform(A.HorizontalFlip):
        _targets = (*A.HorizontalFlip._targets, "user_data")

        def apply_to_user_data(self, data: dict, **params: Any) -> dict:
            return {"x": data["x"] + 1}

    transform = A.Compose([NewObjTransform(p=1.0)])
    result = transform(image=image, user_data=payload)

    assert result["user_data"] is not payload
    assert result["user_data"]["x"] == 2


def test_user_data_targets_as_params() -> None:
    """sample_parameters receives user_data when it is in targets_as_params."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    class UserDataAwareTransform(A.NoOp):
        _targets = (*A.NoOp._targets, "user_data")

        targets_as_params = ("user_data",)

        def sample_parameters(
            self,
            params: dict[str, Any],
            data: dict[str, Any],
            targets: TargetSet,
            sampling: SamplingContext,
        ) -> SampledParams:
            ud = data.get("user_data")
            return SampledParams(params={"seen_user_data": ud is not None, "ud_value": ud})

        def apply_to_user_data(self, data: Any, **params: Any) -> Any:
            return {**data, "seen": params.get("seen_user_data", False)}

    transform = A.Compose([UserDataAwareTransform(p=1.0)])
    result = transform(image=image, user_data={"x": 137})

    assert result["user_data"]["seen"] is True
    assert result["user_data"]["x"] == 137


# ── applied_config tests ──────────────────────────────────────────────────────


def _make_test_image() -> np.ndarray:
    return np.random.default_rng(137).integers(0, 256, (100, 100, 3), dtype=np.uint8)


def test_applied_config_empty_when_skipped():
    """applied_config is empty when transform is skipped (p=0)."""
    image = _make_test_image()
    aug = A.Blur(blur_range=(3, 7), p=0.0)
    aug(image=image)
    assert aug.applied_config == {}


def test_applied_config_reset_between_calls():
    """applied_config from previous call doesn't bleed into skipped call."""
    image = _make_test_image()
    aug = A.Blur(blur_range=(3, 7), p=1.0)
    aug(image=image)
    assert aug.applied_config  # was applied

    aug.p = 0.0
    aug(image=image)
    assert aug.applied_config == {}  # now skipped


def test_applied_config_invalid_key_raises():
    """Transforms that set invalid applied_config keys must raise ValueError."""

    class BadTransform(A.NoOp):
        def sample_parameters(
            self,
            params: dict[str, Any],
            data: dict[str, Any],
            targets: TargetSet,
            sampling: SamplingContext,
        ) -> SampledParams:
            sampling.applied_overrides["not_a_real_constructor_param_xyz"] = 42
            return SampledParams(params={})

    aug = BadTransform(p=1.0)
    with pytest.raises(ValueError, match="not_a_real_constructor_param_xyz"):
        aug(image=_make_test_image())


def test_custom_transform_uses_its_concrete_applied_replay_class_by_default() -> None:
    """Custom transforms require no replay-class declaration unless they are semantic aliases."""

    class CustomNoOp(A.NoOp):
        pass

    assert CustomNoOp().get_applied_replay_class() is CustomNoOp


def test_transform_init_args_names_are_cached():
    """Repeated applied_config builds should not re-run signature introspection."""

    class CacheProbeTransform(ImageOnlyTransform):
        def __init__(self, alpha: int = 137, p: float = 1.0):
            super().__init__(p=p)
            self.alpha = alpha

        def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
            return img

    CacheProbeTransform._transform_init_args_names_cache = None
    aug = CacheProbeTransform(alpha=138)

    assert "alpha" in aug.get_transform_init_args_names()

    with mock.patch("inspect.signature", side_effect=AssertionError("signature should be cached")):
        assert "alpha" in aug.get_transform_init_args_names()
        assert aug.get_transform_init_args()["alpha"] == 138


def test_from_applied_transforms_reproduces_output():
    """Compose.from_applied_transforms() produces identical output to the original run."""
    image = _make_test_image()

    pipeline = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Blur(blur_range=(3, 7), p=1.0),
            A.RandomBrightnessContrast(brightness_range=(-0.3, 0.3), contrast_range=(-0.3, 0.3), p=1.0),
            A.Rotate(angle_range=(-45, 45), p=1.0),
        ],
        save_applied_params=True,
        seed=137,
    )

    result = pipeline(image=image)
    applied = result["applied_transforms"]

    replay = A.Compose.from_applied_transforms(applied)
    replay_result = replay(image=image)

    np.testing.assert_array_equal(result["image"], replay_result["image"])


def test_from_applied_transforms_empty():
    """from_applied_transforms with empty list returns identity Compose."""
    image = _make_test_image()
    replay = A.Compose.from_applied_transforms([])
    result = replay(image=image)
    np.testing.assert_array_equal(image, result["image"])


def test_applied_transforms_tracking_excludes_skipped():
    """Skipped transforms (p=0) must not appear in applied_transforms."""
    image = _make_test_image()
    pipeline = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.Blur(p=0.0),
            A.RandomBrightnessContrast(p=1.0),
        ],
        save_applied_params=True,
    )
    result = pipeline(image=image)
    names = [name for name, _ in result["applied_transforms"]]
    assert "Blur" not in names
    assert "HorizontalFlip" in names
    assert "RandomBrightnessContrast" in names


# ── applied_config: range params must resolve to sampled scalars ─────────────
#
# These transforms unconditionally sample exactly one scalar from a `_range`
# constructor parameter on every apply (e.g., `self.py_random.uniform(*self.foo_range)`).
# Per the get_applied_config contract, the sampled scalar must be recorded in
# `applied_config[range_param_name]` so that replay/debug shows the concrete
# value, not the original input range.
#
# Format: (transform_class, range_param_name, init_kwargs)
# init_kwargs MUST set the range parameter to a non-degenerate range
# (low != high) so we can distinguish "scalar sample" from "original tuple".
SINGLE_SAMPLE_RANGE_RESOLUTIONS: list[tuple[type, str, dict[str, Any]]] = [
    (A.Blur, "blur_range", {"blur_range": (3, 9)}),
    (A.GaussianBlur, "blur_range", {"blur_range": (3, 9)}),
    (A.MedianBlur, "blur_range", {"blur_range": (3, 9)}),
    (A.MotionBlur, "blur_range", {"blur_range": (3, 9)}),
    (A.Enhance, "alpha_range", {"alpha_range": (0.3, 0.9)}),
    (A.PlasmaShadow, "shadow_intensity_range", {"shadow_intensity_range": (0.2, 0.8)}),
]


@pytest.mark.parametrize(("aug_cls", "range_param", "init_kwargs"), SINGLE_SAMPLE_RANGE_RESOLUTIONS)
def test_applied_config_resolves_range_param_to_scalar(aug_cls, range_param, init_kwargs):
    """Single-sample `_range` params must be recorded as the sampled scalar in applied_config.

    Catches the bug pattern where parameter generation samples from a range but forgets to record the
    scalar — leaving `applied_config[range]` as the original input tuple, which silently
    breaks replay/debug consumers of get_applied_config().
    """
    image = _make_test_image()
    aug = aug_cls(**init_kwargs, p=1.0)
    original_range = init_kwargs[range_param]
    low, high = original_range
    assert low != high, "test setup error: pick a non-degenerate range to distinguish scalar from tuple"

    data = TransformTestHelper.prepare_test_data(aug_cls, image)
    aug(**data)

    sampled = aug.applied_config.get(range_param)
    assert sampled is not None, f"{aug_cls.__name__}.applied_config missing key {range_param!r}"
    assert not isinstance(sampled, (tuple, list)), (
        f"{aug_cls.__name__}.applied_config[{range_param!r}] is still a tuple {sampled!r}; "
        f"parameter generation likely sampled but forgot to record the scalar via "
        f"`applied_overrides[{range_param!r}] = sampled_value`"
    )
    assert isinstance(sampled, (int, float, np.integer, np.floating)), (
        f"{aug_cls.__name__}.applied_config[{range_param!r}] should be a scalar, got {type(sampled).__name__}"
    )
    assert low <= sampled <= high, (
        f"{aug_cls.__name__}.applied_config[{range_param!r}]={sampled} outside input range [{low}, {high}]"
    )


@pytest.mark.parametrize(("aug_cls", "range_param", "init_kwargs"), SINGLE_SAMPLE_RANGE_RESOLUTIONS)
def test_applied_config_range_param_refreshes_each_call(aug_cls, range_param, init_kwargs):
    """applied_config[range_param] must reflect the *most recent* sample, not stale state.

    Guards against a "sample once, reuse forever" regression where a transform instance
    caches the first sampled value across subsequent calls. Runs the transform 8 times
    with a wide range and asserts (a) every call produces a scalar in-range, and
    (b) at least two distinct values appear (probabilistic; range is wide enough that
    the false-positive rate is negligible).
    """
    image = _make_test_image()
    aug = aug_cls(**init_kwargs, p=1.0)
    low, high = init_kwargs[range_param]

    samples = []
    for _ in range(8):
        data = TransformTestHelper.prepare_test_data(aug_cls, image)
        aug(**data)
        sampled = aug.applied_config.get(range_param)
        assert isinstance(sampled, (int, float, np.integer, np.floating)), (
            f"{aug_cls.__name__}.applied_config[{range_param!r}] not a scalar on repeat call: {sampled!r}"
        )
        assert low <= sampled <= high
        samples.append(float(sampled))

    assert len(set(samples)) > 1, (
        f"{aug_cls.__name__}.applied_config[{range_param!r}] returned the same value across 8 calls: {samples!r}; "
        f"likely cached/stale state instead of per-call resampling"
    )


def test_applied_config_resolves_copy_and_paste_blend_sigma_range():
    """CopyAndPaste.blend_sigma_range must resolve to a sampled scalar (special case: needs metadata)."""
    image = _make_test_image()
    mask = np.zeros((100, 100), dtype=np.uint8)
    overlay = {
        "image": np.full((40, 40, 3), 200, dtype=np.uint8),
        "mask": np.ones((40, 40), dtype=np.uint8),
    }

    aug = A.CopyAndPaste(blend_mode="gaussian", blend_sigma_range=(0.5, 2.0), p=1.0)
    aug(image=image, mask=mask, copy_paste_metadata=[overlay])

    sampled = aug.applied_config.get("blend_sigma_range")
    assert isinstance(sampled, float), (
        f"CopyAndPaste.applied_config['blend_sigma_range'] should be a float scalar, got {sampled!r}"
    )
    assert 0.5 <= sampled <= 2.0


def test_strict_setter_stores_value_after_construction():
    transform = A.HorizontalFlip(p=1)
    assert transform.strict is False
    transform.strict = True
    assert transform.strict is True
    transform.strict = False
    assert transform.strict is False


_DTYPE_TARGETS = (
    ("bboxes", "pascal_voc", [[10, 10, 50, 50], [20, 20, 60, 60]]),
    ("bboxes", "albumentations", [[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]]),
    ("keypoints", "xy", [[10, 10], [20, 20]]),
)


def _annotation_params(target: str, coord_format: str, label_fields: list[str]) -> dict[str, Any]:
    if target == "bboxes":
        return {"bbox_params": A.BboxParams(coord_format, label_fields=label_fields)}
    return {"keypoint_params": A.KeypointParams(coord_format, label_fields=label_fields)}


@pytest.mark.parametrize(("target", "coord_format", "rows"), _DTYPE_TARGETS)
@pytest.mark.parametrize(("input_dtype", "output_dtype"), [(np.float16, np.float32), (np.float64, np.float64)])
@pytest.mark.parametrize("labels", [None, ["a", "b"], [1, 2], [0.1, 0.7], [2**62 + 1, 3]])
@pytest.mark.parametrize(
    "transform",
    [A.NoOp(), A.Affine(rotate=(10, 10), p=1)],  # Affine computes boxes in float64.
    ids=["noop", "affine"],
)
def test_annotation_dtype_depends_only_on_the_input_dtype(
    target, coord_format, rows, input_dtype, output_dtype, labels, transform
):
    compose = A.Compose([transform], **_annotation_params(target, coord_format, [] if labels is None else ["labels"]))
    data = {"image": np.zeros((100, 100, 3), np.uint8), target: np.array(rows, input_dtype)}
    if labels is not None:
        data["labels"] = labels

    result = compose(**data)

    assert result[target].dtype == output_dtype
    if labels is not None:
        assert result["labels"] == labels


@pytest.mark.parametrize(("target", "coord_format", "rows"), _DTYPE_TARGETS)
@pytest.mark.parametrize("labels", [np.array([0.1, np.nan]), np.array([1e300, -0.3]), [float("nan"), 0.1]])
def test_float_labels_beyond_float32_survive_exactly(target, coord_format, rows, labels):
    compose = A.Compose([A.HorizontalFlip(p=1)], **_annotation_params(target, coord_format, ["labels"]))

    result = compose(image=np.zeros((100, 100, 3), np.uint8), **{target: np.array(rows, np.float32)}, labels=labels)[
        "labels"
    ]

    assert type(result) is type(labels)
    np.testing.assert_array_equal(result, labels)


@pytest.mark.parametrize(("target", "coord_format", "rows"), _DTYPE_TARGETS)
def test_frame_binding_keeps_the_dtype_of_each_frame(target, coord_format, rows):
    compose = A.Compose(
        [A.Affine(rotate=(10, 10), p=1)],
        frame_binding=["images", "frame_annotations"],
        **_annotation_params(target, coord_format, []),
    )
    frames = [{target: np.array(rows, dtype)} for dtype in (np.float32, np.float64)]

    result = compose(images=np.zeros((2, 100, 100, 3), np.uint8), frame_annotations=frames)["frame_annotations"]

    assert [frame[target].dtype for frame in result] == [np.float32, np.float64]


@pytest.mark.parametrize(("primary_dtype", "donor_dtype"), [(np.float32, np.float64), (np.float64, np.float32)])
def test_donor_annotations_do_not_change_the_output_dtype(primary_dtype, donor_dtype):
    image = np.zeros((100, 100, 3), np.uint8)
    compose = A.Compose(
        [A.Mosaic(grid_yx=(1, 2), target_size=(100, 100), cell_shape=(100, 100), p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    donor = {"image": image, "bboxes": np.array([[10, 10, 90, 90]], donor_dtype), "labels": ["donor"]}

    result = compose(
        image=image,
        bboxes=np.array([[10, 10, 90, 90]], primary_dtype),
        labels=["primary"],
        mosaic_metadata=[donor],
    )

    assert sorted(result["labels"]) == ["donor", "primary"]
    assert result["bboxes"].dtype == primary_dtype


def test_extended_precision_coordinates_return_float32():
    compose = A.Compose([A.NoOp()], keypoint_params=A.KeypointParams("xy"))

    result = compose(image=np.zeros((9, 9, 3), np.uint8), keypoints=np.array([[1, 1]], np.longdouble))

    # np.longdouble is an alias of float64 precision on Windows and Apple Silicon.
    assert result["keypoints"].dtype == (np.float64 if np.dtype(np.longdouble).itemsize == 8 else np.float32)


def test_donor_replay_accepts_new_nan_label_objects():
    image = np.zeros((100, 100, 3), np.uint8)
    boxes = np.array([[10, 10, 90, 90]] * 2, np.float32)
    donor = {"image": image, "bboxes": boxes[:1], "labels": [0.7]}
    compose = A.ReplayCompose(
        [A.Mosaic(grid_yx=(1, 2), target_size=(100, 100), cell_shape=(100, 100), p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        seed=137,
    )

    def data() -> dict[str, Any]:
        return {"image": image, "bboxes": boxes, "labels": [float("nan"), 0.1], "mosaic_metadata": [donor]}

    first = compose(**data())

    replayed = A.ReplayCompose.replay(first["replay"], **data())

    np.testing.assert_array_equal(replayed["labels"], first["labels"])


def _shared_label_compose(transforms: list[Any], **kwargs: Any) -> A.Compose:
    return A.Compose(
        transforms,
        bbox_params=A.BboxParams("pascal_voc", label_fields=["label"]),
        keypoint_params=A.KeypointParams("xy", label_fields=["label"], **kwargs),
        additional_targets={"bboxes2": "bboxes", "keypoints2": "keypoints"},
    )


@pytest.mark.parametrize("labels", [["cat", "dog"], np.array(["cat", "dog"]), [137, 138]])
@pytest.mark.parametrize(
    ["targets", "kept_row"],
    [
        (("bboxes", "keypoints"), 1),
        (("bboxes2", "keypoints"), 1),
        (("bboxes",), 1),
        (("keypoints",), 0),
        (("keypoints2",), 0),
    ],
)
def test_shared_label_field_returns_bbox_labels(labels, targets, kept_row):
    # The crop keeps the second box and the first point.
    rows = {
        "bboxes": np.array([[0, 0, 4, 4], [10, 0, 14, 4]], np.float32),
        "keypoints": np.array([[12, 2], [2, 2]], np.float32),
    }
    compose = _shared_label_compose([A.Crop(x_min=8, y_min=0, x_max=16, y_max=8)])

    result = compose(
        image=np.zeros((8, 16, 3), np.uint8),
        label=labels,
        **{name: rows[name.rstrip("2")] for name in targets},
    )

    assert [len(result[name]) for name in targets] == [1] * len(targets)
    np.testing.assert_array_equal(result["label"], [labels[kept_row]])
    assert type(result["label"]) is type(labels)


def test_shared_label_field_ignores_keypoint_label_mapping_when_boxes_are_passed():
    compose = _shared_label_compose([A.HorizontalFlip(p=1)], label_mapping={"HorizontalFlip": {"label": {"l": "r"}}})
    image = np.zeros((8, 16, 3), np.uint8)
    points = np.array([[2, 2]], np.float32)

    with_boxes = compose(image=image, bboxes=np.array([[0, 0, 4, 4]], np.float32), keypoints=points, label=["l"])
    without_boxes = compose(image=image, keypoints=points, label=["l"])

    assert with_boxes["label"] == ["l"]
    assert without_boxes["label"] == ["r"]


def test_shared_label_field_with_empty_targets():
    compose = _shared_label_compose([A.NoOp()])

    result = compose(
        image=np.zeros((8, 16, 3), np.uint8),
        bboxes=np.empty((0, 4), np.float32),
        keypoints=np.empty((0, 2), np.float32),
        label=[],
    )

    assert result["label"] == []


def test_shared_label_field_needs_one_label_per_keypoint():
    compose = _shared_label_compose([A.NoOp()])

    with pytest.raises(ValueError, match="keypoints and label do not match"):
        compose(
            image=np.zeros((8, 16, 3), np.uint8),
            bboxes=np.array([[0, 0, 4, 4]], np.float32),
            keypoints=np.array([[1, 1], [2, 2]], np.float32),
            label=["cat"],
        )


@pytest.mark.parametrize("instance_binding", [None, ["bboxes", "masks"]])
def test_shared_label_field_mosaic_donor_keeps_labels_per_target(instance_binding):
    image = np.zeros((20, 100, 3), np.uint8)
    box = np.array([0, 0, 100, 20], np.float32)
    point = np.array([[50, 5]], np.float32)
    donor = {"image": image, "keypoints": point, "keypoint_labels": {"label": ["point"]}}
    primary: dict[str, Any] = {"image": image, "keypoints": np.empty((0, 2), np.float32), "label": []}
    if instance_binding is None:
        donor |= {"bboxes": box[None], "bbox_labels": {"label": ["box"]}}
        primary["bboxes"] = np.empty((0, 4), np.float32)
    else:
        mask = np.ones((20, 100), np.uint8)
        donor |= {"masks": mask[None], "bboxes": box[None], "bbox_labels": {"label": ["box"]}}
        primary = {"image": image, "instances": [], "keypoints": primary["keypoints"], "label": []}
    compose = A.Compose(
        [A.Mosaic(grid_yx=(1, 2), target_size=(20, 200), cell_shape=(20, 100), center_range=(0.5, 0.5), p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["label"]),
        keypoint_params=A.KeypointParams("xy", label_fields=["label"]),
        instance_binding=instance_binding,
    )

    result = compose(**primary, mosaic_metadata=[donor])

    if instance_binding is None:
        assert result["label"] == ["box"]
    else:
        assert [instance["bbox_labels"] for instance in result["instances"]] == [{"label": "box"}]
        assert result["label"] == ["point"]


def test_mosaic_instance_binding_does_not_write_into_donor_metadata():
    image = np.zeros((20, 100, 3), np.uint8)
    donor = {
        "image": image,
        "masks": np.ones((1, 20, 100), np.uint8),
        "bboxes": np.array([[0, 0, 100, 20]], np.float32),
        "label": ["cat"],
    }
    compose = A.Compose(
        [A.Mosaic(grid_yx=(1, 2), target_size=(20, 200), cell_shape=(20, 100), p=1)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["label"]),
        instance_binding=["bboxes", "masks"],
    )
    keys = set(donor)
    compose(image=image, instances=[], mosaic_metadata=[donor])
    donor["label"] = ["dog"]

    result = compose(image=image, instances=[], mosaic_metadata=[donor])

    assert set(donor) == keys
    assert [instance["bbox_labels"] for instance in result["instances"]] == [{"label": "dog"}]


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_dropout_box_filtering_ignores_nan_coded_label_columns() -> None:
    bboxes = np.array([[0, 0, 10, 10, np.nan]], np.float32)
    holes = np.array([[0, 0, 5, 10]], np.int32)

    kept = A.augmentations.dropout.functional.filter_bboxes_by_holes(bboxes, holes, (20, 20), 1, 0.1)

    assert len(kept) == 1


@pytest.mark.parametrize(
    "weights",
    [
        [1.0, 1.0],
        [0.1, 0.9, 0.3],
        [1.0] * 7,
        [0.2],
        [0.5, 0.0, 0.5],
        [1e-9, 1.0],
        np.array([0.5, 2**-12, 0.5 - 2**-12], dtype=np.float16),
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 137])
def test_one_of_select_index_matches_generator_choice_and_stream(weights: list[float], seed: int) -> None:
    one_of = A.OneOf([A.NoOp(p=w) for w in weights], p=1.0)
    chosen = np.random.default_rng(seed)
    reference = np.random.default_rng(seed)

    indexes = [one_of.select_index(chosen) for _ in range(2000)]
    expected = [int(reference.choice(len(weights), p=one_of.transforms_ps)) for _ in range(2000)]

    assert indexes == expected
    assert chosen.random() == reference.random()
    assert all(isinstance(index, int) for index in indexes)
    assert 1 not in indexes or weights[1] > 0


def test_one_of_in_compose_keeps_seeded_selection() -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    pipeline = A.Compose(
        [A.OneOf([A.InvertImg(p=0.7), A.HorizontalFlip(p=0.3), A.NoOp(p=1.0)], p=0.9)],
        seed=11,
        save_applied_params=True,
    )

    applied = [[name for name, _ in pipeline(image=image)["applied_transforms"]] for _ in range(60)]

    assert len({name for names in applied for name in names}) > 1


def test_one_of_selection_cdf_is_float64_for_low_precision_weights() -> None:
    weights = np.array([0.5, 2**-12, 0.5 - 2**-12], dtype=np.float16)
    children = [A.NoOp(p=1.0) for _ in weights]
    for child, weight in zip(children, weights, strict=True):
        child.p = weight
    one_of = A.OneOf(children, p=1.0)

    expected = np.cumsum(np.asarray(one_of.transforms_ps, dtype=np.float64))
    expected /= expected[-1]

    assert one_of._selection_cdf.dtype == np.float64
    np.testing.assert_array_equal(one_of._selection_cdf, expected, strict=True)
    assert np.all(np.diff(one_of._selection_cdf) > 0)
