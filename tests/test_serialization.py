import copy
import inspect
import io
import json
from io import StringIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from deepdiff import DeepDiff

import albumentations as A
import albumentations.augmentations.geometric.functional as fgeometric
from albumentations.core.serialization import SERIALIZABLE_REGISTRY, shorten_class_name
from albumentations.core.transforms_interface import ImageOnlyTransform
from tests.conftest import IMAGES, SQUARE_FLOAT_IMAGE, SQUARE_UINT8_IMAGE
from tests.helpers.contract_assertions import assert_contract_values_equal
from tests.helpers.transform_cases import (
    PRIMARY_TRANSFORM_CONTRACT_CASES,
    TRANSFORM_CONTRACT_CASES,
    TransformContractCase,
)

images = []


## Can use several seeds, but just too slow.
TEST_SEEDS = (137,)


def _make_case_pipeline(case: TransformContractCase, seed: int) -> A.Compose:
    transform = case.transform_cls(p=1.0, **copy.deepcopy(dict(case.init_kwargs)))
    return A.Compose(
        [transform],
        seed=seed,
        **copy.deepcopy(dict(case.primary_compose_kwargs)),
    )


def _assert_case_roundtrip(
    case: TransformContractCase,
    original: A.Compose,
    restored: A.Compose,
    seed: int,
) -> None:
    original.set_random_seed(seed)
    restored.set_random_seed(seed)
    original_data = case.make_data(np.random.default_rng(seed))
    restored_data = case.make_data(np.random.default_rng(seed))
    assert_contract_values_equal(original(**original_data), restored(**restored_data), "result")


@pytest.mark.parametrize("case", TRANSFORM_CONTRACT_CASES, ids=lambda case: case.case_id)
@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_transform_case_dict_serialization(case: TransformContractCase, seed: int) -> None:
    original = _make_case_pipeline(case, seed)
    restored = A.from_dict(A.to_dict(original))

    assert isinstance(restored, A.Compose)
    _assert_case_roundtrip(case, original, restored, seed)


@pytest.mark.parametrize("case", TRANSFORM_CONTRACT_CASES, ids=lambda case: case.case_id)
@pytest.mark.parametrize("seed", TEST_SEEDS)
@pytest.mark.parametrize("data_format", ("yaml", "json"))
def test_transform_case_file_serialization(
    case: TransformContractCase,
    seed: int,
    data_format: str,
) -> None:
    buffer = StringIO()
    original = _make_case_pipeline(case, seed)
    A.save(original, buffer, data_format=data_format)
    buffer.seek(0)
    restored = A.load(buffer, data_format=data_format)

    assert isinstance(restored, A.Compose)
    _assert_case_roundtrip(case, original, restored, seed)


_DUAL_SERIALIZATION_CASES = tuple(
    case
    for case in PRIMARY_TRANSFORM_CONTRACT_CASES
    if issubclass(case.transform_cls, A.DualTransform)
    and not issubclass(case.transform_cls, A.Transform3D)
    and case.transform_cls
    not in {
        A.CoarseDropout,
        A.CropNonEmptyMaskIfExists,
        A.OverlayElements,
        A.Mosaic,
        A.CopyAndPaste,
    }
)


@pytest.mark.parametrize("case", _DUAL_SERIALIZATION_CASES, ids=lambda case: case.case_id)
@pytest.mark.parametrize("p", [0.5, 1])
@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_augmentations_for_bboxes_serialization(
    case: TransformContractCase,
    p,
    seed,
    albumentations_bboxes,
):
    augmentation_cls = case.transform_cls
    image = SQUARE_FLOAT_IMAGE if augmentation_cls == A.FromFloat else SQUARE_UINT8_IMAGE
    transform = augmentation_cls(p=p, **copy.deepcopy(dict(case.init_kwargs)))
    aug = A.Compose(
        [transform],
        bbox_params={"coord_format": "pascal_voc"},
    )
    aug.set_random_seed(seed)
    data = case.make_data(np.random.default_rng(seed))
    data.update(image=image, bboxes=albumentations_bboxes)
    data.pop("bbox_labels", None)
    if augmentation_cls is A.GuidedCoarseDropout:
        data[transform.region_key] = np.ones(image.shape[:2], dtype=np.uint8)
    if "mask" in data:
        data["mask"] = np.zeros((*image.shape[:2], 1), dtype=np.uint8)
        data["mask"][:20, :20] = 1

    serialized_aug = A.to_dict(aug)
    deserialized_aug = A.from_dict(serialized_aug)
    deserialized_aug.set_random_seed(seed)
    aug_data = aug(**data)
    deserialized_aug_data = deserialized_aug(**data)
    np.testing.assert_array_equal(aug_data["image"], deserialized_aug_data["image"])
    np.testing.assert_array_equal(aug_data["bboxes"], deserialized_aug_data["bboxes"])


_KEYPOINT_SERIALIZATION_CASES = tuple(
    case
    for case in _DUAL_SERIALIZATION_CASES
    if case.transform_cls
    not in {
        A.CropNonEmptyMaskIfExists,
        A.RandomSizedBBoxSafeCrop,
        A.BBoxSafeRandomCrop,
    }
)


@pytest.mark.parametrize("case", _KEYPOINT_SERIALIZATION_CASES, ids=lambda case: case.case_id)
@pytest.mark.parametrize("p", [0.5])
@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_augmentations_for_keypoints_serialization(
    case: TransformContractCase,
    p,
    seed,
    keypoints,
):
    augmentation_cls = case.transform_cls
    image = SQUARE_FLOAT_IMAGE if augmentation_cls == A.FromFloat else SQUARE_UINT8_IMAGE
    aug = augmentation_cls(p=p, **copy.deepcopy(dict(case.init_kwargs)))
    aug.set_random_seed(seed)
    data = case.make_data(np.random.default_rng(seed))
    data.update(image=image, keypoints=keypoints)
    if augmentation_cls is A.GuidedCoarseDropout:
        data[aug.region_key] = np.ones(image.shape[:2], dtype=np.uint8)
    if "mask" in data:
        data["mask"] = np.zeros((*image.shape[:2], 1), dtype=np.uint8)
        data["mask"][:20, :20] = 1

    serialized_aug = A.to_dict(aug)
    deserialized_aug = A.from_dict(serialized_aug)
    deserialized_aug.set_random_seed(seed)
    aug_data = aug(**data)
    deserialized_aug_data = deserialized_aug(**data)
    np.testing.assert_array_equal(aug_data["image"], deserialized_aug_data["image"])
    np.testing.assert_array_equal(
        aug_data["keypoints"],
        deserialized_aug_data["keypoints"],
    )


@pytest.mark.parametrize("seed", TEST_SEEDS)
@pytest.mark.parametrize("image", IMAGES)
def test_transform_pipeline_serialization(seed, image):
    mask = image.copy()
    aug = A.Compose(
        [
            A.OneOrOther(
                A.Compose(
                    [
                        A.Resize(1024, 1024),
                        A.RandomSizedCrop(
                            min_max_height=(256, 1024),
                            size=(512, 512),
                            p=1,
                        ),
                        A.OneOf(
                            [
                                A.RandomSizedCrop(
                                    min_max_height=(256, 512),
                                    size=(384, 384),
                                    p=0.5,
                                ),
                                A.RandomSizedCrop(
                                    min_max_height=(256, 512),
                                    size=(512, 512),
                                    p=0.5,
                                ),
                            ],
                        ),
                    ],
                ),
                A.Compose(
                    [
                        A.Resize(1024, 1024),
                        A.RandomSizedCrop(
                            min_max_height=(256, 1025),
                            size=(256, 256),
                            p=1,
                        ),
                        A.OneOf([A.HueSaturationValue(p=0.5), A.RGBShift(p=0.7)], p=1),
                    ],
                ),
            ),
            A.SomeOf(
                [
                    A.HorizontalFlip(p=1),
                    A.D4(p=1),
                    A.HueSaturationValue(p=0.5),
                    A.RandomBrightnessContrast(p=0.5),
                ],
                2,
                replace=False,
            ),
        ],
    )
    aug.set_random_seed(seed)
    serialized_aug = A.to_dict(aug)
    deserialized_aug = A.from_dict(serialized_aug)
    deserialized_aug.set_random_seed(seed)
    aug_data = aug(image=image, mask=mask)
    deserialized_aug_data = deserialized_aug(image=image, mask=mask)
    np.testing.assert_array_equal(aug_data["image"], deserialized_aug_data["image"])
    np.testing.assert_array_equal(aug_data["mask"], deserialized_aug_data["mask"])


@pytest.mark.parametrize(
    ["bboxes", "bbox_format", "labels"],
    [
        ([(20, 30, 40, 50)], "coco", [1]),
        ([(20, 30, 40, 50, 99), (10, 40, 30, 20, 9)], "coco", [1, 2]),
        ([(20, 30, 60, 80)], "pascal_voc", [2]),
        ([(20, 30, 60, 80, 99)], "pascal_voc", [1]),
        ([(0.2, 0.3, 0.4, 0.5)], "yolo", [2]),
        ([(0.2, 0.3, 0.4, 0.5, 99)], "yolo", [1]),
    ],
)
@pytest.mark.parametrize("seed", TEST_SEEDS)
@pytest.mark.parametrize("image", IMAGES)
def test_transform_pipeline_serialization_with_bboxes(
    seed,
    image,
    bboxes,
    bbox_format,
    labels,
):
    aug = A.Compose(
        [
            A.OneOrOther(
                A.Compose(
                    [
                        A.RandomRotate90(),
                        A.OneOf([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)]),
                    ],
                ),
                A.Compose(
                    [
                        A.Rotate(p=0.5),
                        A.OneOf([A.HueSaturationValue(p=0.5), A.RGBShift(p=0.7)], p=1),
                    ],
                ),
            ),
            A.SomeOf(
                [
                    A.HorizontalFlip(p=1),
                    A.D4(p=1),
                    A.HueSaturationValue(p=0.5),
                    A.RandomBrightnessContrast(p=0.5),
                ],
                n=5,
            ),
        ],
        bbox_params={"coord_format": bbox_format, "label_fields": ["labels"]},
    )
    aug.set_random_seed(seed)
    serialized_aug = A.to_dict(aug)
    deserialized_aug = A.from_dict(serialized_aug)
    deserialized_aug.set_random_seed(seed)
    bboxes = np.array(bboxes, dtype=np.float32)
    aug_data = aug(image=image, bboxes=bboxes, labels=labels)
    deserialized_aug_data = deserialized_aug(image=image, bboxes=bboxes, labels=labels)
    np.testing.assert_array_equal(aug_data["image"], deserialized_aug_data["image"])
    np.testing.assert_array_equal(aug_data["bboxes"], deserialized_aug_data["bboxes"])


@pytest.mark.parametrize(
    ["keypoints", "keypoint_format", "labels"],
    [
        ([(20, 30, 40, 50)], "xyas", [1]),
        ([(20, 30, 40, 50, 99), (10, 40, 30, 20, 9)], "xy", [1, 2]),
        ([(20, 30, 60, 80)], "yx", [2]),
        ([(20, 30, 60, 80, 99)], "xys", [1]),
    ],
)
@pytest.mark.parametrize("seed", TEST_SEEDS)
@pytest.mark.parametrize("image", IMAGES)
def test_transform_pipeline_serialization_with_keypoints(
    seed,
    image,
    keypoints,
    keypoint_format,
    labels,
):
    aug = A.Compose(
        [
            A.OneOrOther(
                A.Compose(
                    [
                        A.RandomRotate90(),
                        A.OneOf([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)]),
                    ],
                ),
                A.Compose(
                    [
                        A.Rotate(p=0.5),
                        A.OneOf([A.HueSaturationValue(p=0.5), A.RGBShift(p=0.7)], p=1),
                    ],
                ),
            ),
            A.SomeOf(
                n=2,
                transforms=[
                    A.HorizontalFlip(p=1),
                    A.Transpose(p=1),
                    A.HueSaturationValue(p=0.5),
                    A.RandomBrightnessContrast(p=0.5),
                ],
                replace=False,
            ),
        ],
        keypoint_params={"coord_format": keypoint_format, "label_fields": ["labels"]},
        seed=seed,
    )

    serialized_aug = A.to_dict(aug)
    deserialized_aug = A.from_dict(serialized_aug)
    deserialized_aug.set_random_seed(seed)

    keypoints = np.array(keypoints, dtype=np.float32)
    aug_data = aug(image=image, keypoints=keypoints, labels=labels)
    deserialized_aug_data = deserialized_aug(
        image=image,
        keypoints=keypoints,
        labels=labels,
    )

    np.testing.assert_array_equal(aug_data["image"], deserialized_aug_data["image"])
    np.testing.assert_array_equal(
        aug_data["keypoints"],
        deserialized_aug_data["keypoints"],
    )


_IMAGE_ONLY_SERIALIZATION_CASES = tuple(
    case for case in PRIMARY_TRANSFORM_CONTRACT_CASES if issubclass(case.transform_cls, A.ImageOnlyTransform)
)


@pytest.mark.parametrize("case", _IMAGE_ONLY_SERIALIZATION_CASES, ids=lambda case: case.case_id)
@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_additional_targets_for_image_only_serialization(
    case: TransformContractCase,
    seed,
):
    augmentation_cls = case.transform_cls
    data = case.make_data(np.random.default_rng(seed))
    image = data["image"]
    aug = A.Compose(
        [augmentation_cls(p=1.0, **copy.deepcopy(dict(case.init_kwargs)))],
        additional_targets={"image2": "image"},
        seed=seed,
        strict=True,
    )

    data["image2"] = image.copy()

    serialized_aug = A.to_dict(aug)
    deserialized_aug = A.from_dict(serialized_aug)
    deserialized_aug.set_random_seed(seed)

    aug_data = aug(**data)
    deserialized_aug_data = deserialized_aug(**data)

    np.testing.assert_array_equal(aug_data["image"], deserialized_aug_data["image"])
    np.testing.assert_array_equal(aug_data["image2"], deserialized_aug_data["image2"])


@pytest.mark.parametrize("seed", TEST_SEEDS)
@pytest.mark.parametrize("p", [1])
@pytest.mark.parametrize("image", IMAGES)
def test_lambda_serialization(image, albumentations_bboxes, keypoints, seed, p):
    def vflip_image(image, **kwargs):
        return fgeometric.vflip(image)

    def vflip_mask(mask, **kwargs):
        return fgeometric.vflip(mask)

    def vflip_bbox(bboxes, **kwargs):
        return fgeometric.bboxes_vflip(bboxes, bbox_type=kwargs["bbox_type"])

    def vflip_keypoint(keypoints, **kwargs):
        return fgeometric.keypoints_vflip(keypoints, kwargs["shape"][0])

    mask = image.copy()

    aug = A.Compose(
        [
            A.Lambda(
                name="vflip",
                image=vflip_image,
                mask=vflip_mask,
                bboxes=vflip_bbox,
                keypoints=vflip_keypoint,
                p=p,
            ),
        ],
        bbox_params=A.BboxParams(coord_format="albumentations"),
        keypoint_params=A.KeypointParams(coord_format="xyas"),
    )
    aug.set_random_seed(seed)
    serialized_aug = A.to_dict(aug)
    deserialized_aug = A.from_dict(serialized_aug, nonserializable={"vflip": aug.transforms[0]})
    deserialized_aug.set_random_seed(seed)
    aug_data = aug(
        image=image,
        mask=mask,
        bboxes=albumentations_bboxes,
        keypoints=keypoints,
    )
    deserialized_aug_data = deserialized_aug(
        image=image,
        mask=mask,
        bboxes=albumentations_bboxes,
        keypoints=keypoints,
    )
    np.testing.assert_array_equal(aug_data["image"], deserialized_aug_data["image"])
    np.testing.assert_array_equal(aug_data["mask"], deserialized_aug_data["mask"])
    np.testing.assert_array_equal(aug_data["bboxes"], deserialized_aug_data["bboxes"])
    np.testing.assert_array_equal(
        aug_data["keypoints"],
        deserialized_aug_data["keypoints"],
    )


@pytest.mark.parametrize(
    "transform_file_name",
    [
        "transform_serialization_v2_without_totensor.json",
    ],
)
@pytest.mark.parametrize("data_format", ("yaml", "json"))
@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_serialization_conversion_without_totensor(
    transform_file_name,
    data_format,
    seed,
):
    image = SQUARE_UINT8_IMAGE

    current_directory = Path(__file__).resolve().parent
    files_directory = current_directory / "files"
    transform_file_path = files_directory / transform_file_name
    transform = A.load(transform_file_path, data_format="json")
    transform.set_random_seed(seed)
    buffer = io.StringIO()
    A.save(transform, buffer, data_format=data_format)
    buffer.seek(0)  # Reset buffer position to the beginning

    transform_from_buffer = A.load(buffer, data_format=data_format)
    transform_from_buffer.set_random_seed(seed)
    # Ensure the buffer is closed after use
    buffer.close()

    assert (
        DeepDiff(
            transform.to_dict(),
            transform_from_buffer.to_dict(),
            ignore_type_in_groups=[(tuple, list)],
        )
        == {}
    ), (
        f"The loaded transform is not equal to the original one {DeepDiff(transform.to_dict(), transform_from_buffer.to_dict(), ignore_type_in_groups=[(tuple, list)])}"
    )

    image1 = transform(image=image)["image"]
    image2 = transform_from_buffer(image=image)["image"]

    np.testing.assert_array_equal(
        image1,
        image2,
        err_msg=f"The transformed images are not equal {(image1 - image2).mean()}",
    )


@pytest.mark.pytorch
@pytest.mark.parametrize(
    "transform_file_name",
    [
        "transform_serialization_v2_with_totensor.json",
    ],
)
@pytest.mark.parametrize("data_format", ("yaml", "json"))
@pytest.mark.parametrize("seed", TEST_SEEDS)
def test_serialization_conversion_with_totensor(
    transform_file_name: str,
    data_format: str,
    seed: int,
) -> None:
    image = SQUARE_UINT8_IMAGE

    current_directory = Path(__file__).resolve().parent
    files_directory = current_directory / "files"
    transform_file_path = files_directory / transform_file_name

    transform = A.load(transform_file_path, data_format="json")
    transform.set_random_seed(seed)

    buffer = io.StringIO()
    A.save(transform, buffer, data_format=data_format)
    buffer.seek(0)  # Reset buffer position to the beginning

    transform_from_buffer = A.load(buffer, data_format=data_format)
    transform_from_buffer.set_random_seed(seed)
    buffer.close()  # Ensure the buffer is closed after use

    assert (
        DeepDiff(
            transform.to_dict(),
            transform_from_buffer.to_dict(),
            ignore_type_in_groups=[(tuple, list)],
        )
        == {}
    ), (
        f"The loaded transform is not equal to the original one {DeepDiff(transform.to_dict(), transform_from_buffer.to_dict(), ignore_type_in_groups=[(tuple, list)])}"
    )

    image1 = transform(image=image)["image"]
    image2 = transform_from_buffer(image=image)["image"]

    (
        np.testing.assert_array_equal(image1, image2),
        f"The transformed images are not equal {(image1 - image2).mean()}",
    )


def test_custom_transform_with_overlapping_name():
    class HorizontalFlip(ImageOnlyTransform):
        pass

    assert SERIALIZABLE_REGISTRY["HorizontalFlip"] == A.HorizontalFlip
    assert SERIALIZABLE_REGISTRY["tests.test_serialization.HorizontalFlip"] == HorizontalFlip


def test_serialization_v2_to_dict() -> None:
    transform = A.Compose([A.HorizontalFlip()])
    transform_dict = A.to_dict(transform)["transform"]
    assert transform_dict == {
        "__class_fullname__": "Compose",
        "p": 1.0,
        "transforms": [{"__class_fullname__": "HorizontalFlip", "p": 0.5}],
        "bbox_params": None,
        "keypoint_params": None,
        "additional_targets": {},
        "semantic_mask_label_mappings": None,
        "is_check_shapes": True,
        "strict": False,
        "mask_interpolation": None,
        "seed": None,
        "save_applied_params": False,
        "telemetry": True,
        "instance_binding": None,
        "frame_binding": None,
    }


def test_compose_roundtrip_preserves_all_behavioral_constructor_state() -> None:
    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        bbox_params=A.BboxParams(
            coord_format="pascal_voc",
            filter_invalid_bboxes=True,
        ),
        keypoint_params=A.KeypointParams(coord_format="xy"),
        additional_targets={"image2": "image"},
        p=0.75,
        is_check_shapes=False,
        strict=True,
        mask_interpolation=cv2.INTER_LINEAR,
        seed=137,
        save_applied_params=True,
        telemetry=False,
        semantic_mask_label_mappings={"HorizontalFlip": {2: 3, 3: 2}},
    )

    restored = A.from_dict(A.to_dict(transform))

    assert isinstance(restored, A.Compose)
    assert restored.p == 0.75
    assert restored.is_check_shapes is False
    assert restored.strict is True
    assert restored.mask_interpolation == cv2.INTER_LINEAR
    assert restored.seed == 137
    assert restored.save_applied_params is True
    assert restored.telemetry is False
    assert restored.additional_targets == {"image2": "image"}
    assert restored.semantic_mask_label_mappings == {"HorizontalFlip": {2: 3, 3: 2}}
    assert restored.processors["bboxes"].params.filter_invalid_bboxes is True


@pytest.mark.parametrize("data_format", ("json", "yaml"))
@pytest.mark.parametrize(
    "marker_shaped_mapping",
    (
        {
            "__albumentations_serialized_type__": "mapping",
            "items": {"left": "right"},
        },
        {
            "__albumentations_serialized_type__": "mapping",
            "items": [["left", "right"]],
            "__albumentations_serialized_mapping_version__": 1,
        },
    ),
)
def test_mapping_codec_preserves_marker_shaped_label_mappings(
    data_format: str,
    marker_shaped_mapping: dict[str, object],
) -> None:
    pipeline = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=["label"],
            label_mapping={"HorizontalFlip": {"label": marker_shaped_mapping}},
        ),
    )

    restored_from_dict = A.from_dict(A.to_dict(pipeline))
    assert isinstance(restored_from_dict, A.Compose)
    assert restored_from_dict.processors["keypoints"].params.label_mapping == {
        "HorizontalFlip": {"label": marker_shaped_mapping},
    }

    buffer = StringIO()
    A.save(pipeline, buffer, data_format=data_format)
    buffer.seek(0)
    restored_from_file = A.load(buffer, data_format=data_format)

    assert isinstance(restored_from_file, A.Compose)
    assert restored_from_file.processors["keypoints"].params.label_mapping == {
        "HorizontalFlip": {"label": marker_shaped_mapping},
    }


def test_from_dict_preserves_raw_mapping_escape_prefix_keys() -> None:
    escape_prefix = "__albumentations_escaped_mapping_key__"
    additional_targets = {f"{escape_prefix}image2": "image"}
    pipeline = A.Compose([A.NoOp(p=1.0)], additional_targets=additional_targets)
    payload = A.to_dict(pipeline)
    canonical_restored = A.from_dict(payload)
    payload["transform"]["additional_targets"] = additional_targets

    restored = A.from_dict(payload)

    assert isinstance(canonical_restored, A.Compose)
    assert canonical_restored.additional_targets == additional_targets
    assert isinstance(restored, A.Compose)
    assert restored.additional_targets == additional_targets


def test_compose_roundtrip_preserves_mask_validation_and_applied_output_behavior() -> None:
    transform = A.Compose(
        [
            A.Rotate(
                angle_range=(45, 45),
                interpolation=cv2.INTER_NEAREST,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=1.0,
            ),
        ],
        strict=True,
        mask_interpolation=cv2.INTER_LINEAR,
        save_applied_params=True,
        seed=137,
    )
    restored = A.from_dict(A.to_dict(transform))
    image = np.zeros((5, 5, 3), dtype=np.uint8)
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 255

    expected = transform(image=image, mask=mask)
    actual = restored(image=image, mask=mask)

    np.testing.assert_array_equal(actual["mask"], expected["mask"])
    assert set(actual["mask"].ravel()) - {0, 255}
    assert actual["applied_transforms"] == expected["applied_transforms"]
    for pipeline in (transform, restored):
        with pytest.raises(ValueError, match="Key unexpected is not in available keys"):
            pipeline(image=image, unexpected=np.zeros((5, 5), dtype=np.uint8))


def test_composition_subclasses_preserve_class_policy_in_roundtrip_and_operators() -> None:
    selective = A.SelectiveChannelTransform(
        [A.InvertImg(p=1.0)],
        channels=[1],
        p=0.8,
    )
    some_of = A.SomeOf(
        [A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)],
        n=2,
        replace=True,
        p=0.9,
    )
    replay = A.ReplayCompose(
        [selective, some_of],
        p=0.75,
        save_key="replay_state",
        strict=True,
        mask_interpolation=cv2.INTER_LINEAR,
        save_applied_params=True,
        telemetry=False,
        seed=137,
    )

    restored = A.from_dict(A.to_dict(replay))
    extended = replay + A.VerticalFlip(p=1.0)

    assert isinstance(restored, A.ReplayCompose)
    assert restored.save_key == "replay_state"
    assert restored.strict is True
    assert restored.mask_interpolation == cv2.INTER_LINEAR
    assert restored.save_applied_params is True
    assert restored.telemetry is False
    assert restored.transforms[0].channels == [1]
    assert restored.transforms[1].n == 2
    assert restored.transforms[1].replace is True
    assert isinstance(extended, A.ReplayCompose)
    assert extended.strict is True
    assert extended.transforms[0].channels == [1]


def test_replay_without_donor_labels_preserves_new_input_labels() -> None:
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    pipeline = A.ReplayCompose(
        [A.HorizontalFlip(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=137,
        telemetry=False,
    )
    recorded = pipeline(image=image, bboxes=np.array([[16, 12, 64, 48]], dtype=np.float32), labels=["cat"])
    replayed = A.ReplayCompose.replay(
        recorded["replay"],
        image=image,
        bboxes=np.array([[16, 12, 64, 48]], dtype=np.float32),
        labels=["dog"],
    )

    assert replayed["labels"] == ["dog"]
    np.testing.assert_array_equal(replayed["bboxes"], recorded["bboxes"])
    assert recorded["replay"]["params"] is None


@pytest.mark.parametrize("empty_primary", [False, True])
def test_replay_donor_label_state_survives_transport_and_later_calls(empty_primary: bool) -> None:
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    bboxes = np.array([[16, 12, 64, 48]], dtype=np.float32)
    pipeline = A.ReplayCompose(
        [A.Mosaic(target_size=(192, 256), cell_shape=(96, 128), center_range=(0.5, 0.5), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=137,
        telemetry=False,
    )
    recordings = []
    for primary_label, donor_label in (("zebra", "ant"), ("dog", "horse")):
        data = {
            "image": image,
            "bboxes": np.empty((0, 4), dtype=np.float32) if empty_primary else bboxes,
            "labels": [] if empty_primary else [primary_label],
            "mosaic_metadata": [
                {"image": image.copy(), "bboxes": bboxes, "bbox_labels": {"labels": np.array([donor_label])}},
            ],
        }
        result = pipeline(**data)
        saved = copy.deepcopy(result["replay"])
        saved["params"] = json.loads(json.dumps(saved["params"]))
        recordings.append((data, result, saved))

    for data, result, saved in recordings:
        for _ in range(2):
            replayed = A.ReplayCompose.replay(saved, **data)
            for field in ("image", "bboxes", "labels"):
                assert_contract_values_equal(replayed[field], result[field], field)
        assert_contract_values_equal(saved, result["replay"], "replay")
    assert pipeline._configured_processors["bboxes"].label_manager.metadata == {}


@pytest.mark.parametrize(
    ("recorded_labels", "donor_labels", "replayed_labels"),
    [
        (["cat"], ["elephant"], ["dog"]),
        (["cat"], ["cat"], ["dog"]),
        (["cat", "dog"], ["elephant"], ["dog"]),
        ([1], [2], ["z"]),
        (["a"], [2], [7]),
        ([1], [2], [900100012345]),
        ([1], [900100012345], ["z"]),
        ([900100012345], [2], [1]),
        ([1], ["cat"], [True]),
        (["a", 1, True], [True], ["a", True, 1]),
        (["a", float("nan")], ["b"], [float("nan"), "c"]),
        (np.array([1]), [2], np.array(["z"])),
        (np.array(["a"]), ["b"], np.array([5], np.int32)),
        (np.array([1], np.int32), np.array([2.5]), np.array([3.5])),
        ([], [2], ["z"]),
        (["a"], ["b"], []),
        ([1], [2], np.empty(0, "U1")),
    ],
    ids=[
        "other-string",
        "donor-equals-primary",
        "fewer-rows",
        "numeric-record-string-primary",
        "string-record-numeric-primary",
        "large-id-primary",
        "large-donor-string-primary",
        "table-record-small-primary",
        "bool-primary",
        "equal-labels-swapped-types",
        "nan",
        "string-array-primary",
        "numeric-array-primary",
        "float-array-primary",
        "empty-record",
        "empty-primary",
        "empty-string-array-primary",
    ],
)
def test_replay_keeps_primary_labels_and_recorded_donor_labels(recorded_labels, donor_labels, replayed_labels) -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    pipeline = A.ReplayCompose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=137,
        telemetry=False,
    )
    donors = []
    for index, label in enumerate(donor_labels):
        mask = np.zeros((100, 100), np.uint8)
        mask[10:20, 20 * index : 20 * index + 10] = 1
        donors.append({"image": image, "mask": mask, "bbox_labels": {"labels": label}})

    def data(labels):
        boxes = np.array([[70, 70, 90, 90]] * len(labels), np.float32).reshape(-1, 4)
        return {"image": image, "bboxes": boxes, "labels": labels, "copy_paste_metadata": donors}

    saved = pipeline(**data(recorded_labels))["replay"]
    saved["params"] = json.loads(json.dumps(saved["params"]))

    replayed = A.ReplayCompose.replay(saved, **data(replayed_labels))["labels"]

    assert isinstance(replayed, np.ndarray) == isinstance(replayed_labels, np.ndarray)
    expected = [*replayed_labels, *donor_labels]
    assert [repr(_plain(label)) for label in replayed] == [repr(_plain(label)) for label in expected]


def _plain(label):
    return label.item() if isinstance(label, np.generic) else label


@pytest.mark.parametrize(
    ("recorded_labels", "replayed_labels"),
    [(["cat"], ["dog"]), ([1], ["z"]), (["a"], [7]), ([1], [])],
    ids=["other-string", "numeric-record", "string-record", "empty-primary"],
)
def test_mosaic_replay_returns_the_recorded_labels_of_its_recorded_canvas(recorded_labels, replayed_labels) -> None:
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    box = np.array([[16, 12, 64, 48]], dtype=np.float32)
    pipeline = A.ReplayCompose(
        [A.Mosaic(grid_yx=(1, 2), target_size=(96, 256), cell_shape=(96, 128), center_range=(0.5, 0.5), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=137,
        telemetry=False,
    )
    donor = {"image": image, "bboxes": box, "bbox_labels": {"labels": [2]}}

    def data(labels):
        return {"image": image, "bboxes": np.repeat(box, len(labels), 0), "labels": labels, "mosaic_metadata": [donor]}

    recorded = pipeline(**data(recorded_labels))

    replayed = A.ReplayCompose.replay(recorded["replay"], **data(replayed_labels))

    assert replayed["labels"] == recorded["labels"]


@pytest.mark.parametrize(
    ("recorded_labels", "replayed_labels", "mapping"),
    [
        (["left"], ["right"], {"left": "right", "right": "left"}),
        ([1], ["right"], {1: 2, "right": "left", "left": "right"}),
        (["left"], [900100012345], {900100012345: 7, "left": "right", "right": "left"}),
    ],
    ids=["other-string", "numeric-record", "large-id-primary"],
)
def test_replay_on_other_keypoint_labels_applies_label_mapping(recorded_labels, replayed_labels, mapping) -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    mask[10:30, 10:30] = 1
    pipeline = A.ReplayCompose(
        [A.CopyAndPaste(p=1), A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy",
            label_fields=["labels"],
            label_mapping={"HorizontalFlip": {"labels": mapping}},
        ),
        seed=137,
        telemetry=False,
    )
    donor = {
        "image": image,
        "mask": mask,
        "keypoints": np.array([[20, 20]], np.float32),
        "keypoint_labels": {"labels": recorded_labels},
    }
    data = {"image": image, "keypoints": np.array([[70, 70]], np.float32), "copy_paste_metadata": [donor]}
    saved = pipeline(**data, labels=recorded_labels)["replay"]
    if recorded_labels == [1]:
        # JSON turns the numeric sources of the mapping into strings.
        saved["keypoint_params"] = json.loads(json.dumps(saved["keypoint_params"]))

    replayed = A.ReplayCompose.replay(saved, **data, labels=replayed_labels)["labels"]

    # A swapped pair also swaps rows, so compare the labels without their order.
    assert sorted(replayed, key=repr) == sorted([mapping[replayed_labels[0]], mapping[recorded_labels[0]]], key=repr)


@pytest.mark.parametrize("replayed_labels", [["dog"], [7], []], ids=["fewer-rows", "numbers", "empty"])
def test_mosaic_replay_of_replicated_primary_cells_returns_the_recorded_labels(replayed_labels) -> None:
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    box = np.array([[16, 12, 64, 48]], dtype=np.float32)
    pipeline = A.ReplayCompose(
        [A.Mosaic(grid_yx=(1, 2), target_size=(96, 256), cell_shape=(96, 128), center_range=(0.5, 0.5), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=137,
        telemetry=False,
    )

    def data(labels):
        return {"image": image, "bboxes": np.repeat(box, len(labels), 0), "labels": labels, "mosaic_metadata": []}

    recorded = pipeline(**data(["cat", "bird"]))

    replayed = A.ReplayCompose.replay(recorded["replay"], **data(replayed_labels))

    assert replayed["labels"] == recorded["labels"]


@pytest.mark.parametrize(
    "labels",
    [[900100012345], [0.1], [1], ["1"], [True]],
    ids=["large-id", "fraction", "small-int", "numeric-string", "bool"],
)
def test_replay_record_keeps_label_mapping_keys_through_json(labels) -> None:
    pipeline = A.ReplayCompose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy",
            label_fields=["labels"],
            label_mapping={"HorizontalFlip": {"labels": {labels[0]: 7}}},
        ),
        telemetry=False,
    )
    data = {"image": np.zeros((9, 9, 3), np.uint8), "keypoints": np.array([[1, 1]], np.float32), "labels": labels}
    recorded = pipeline(**data)

    transported = json.loads(json.dumps(recorded["replay"]))

    assert A.ReplayCompose.replay(transported, **data)["labels"] == recorded["labels"] == [7]


def test_replay_accepts_a_record_with_plain_label_mapping_keys() -> None:
    mapping = {"HorizontalFlip": {"labels": {900100012345: 7}}}
    pipeline = A.ReplayCompose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams("xy", label_fields=["labels"], label_mapping=mapping),
        telemetry=False,
    )
    data = {
        "image": np.zeros((9, 9, 3), np.uint8),
        "keypoints": np.array([[1, 1]], np.float32),
        "labels": [900100012345],
    }
    saved = pipeline(**data)["replay"]
    saved["keypoint_params"]["label_mapping"] = mapping

    assert A.ReplayCompose.replay(saved, **data)["labels"] == [7]


@pytest.mark.parametrize("missing_processors", [("bboxes",), ("keypoints",), ("bboxes", "keypoints")])
def test_replay_donor_labels_reject_missing_processors(missing_processors: tuple[str, ...]) -> None:
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    data = {
        "image": image,
        "bboxes": np.array([[16, 12, 64, 48]], dtype=np.float32),
        "classes": ["cat"],
        "keypoints": np.array([[32, 24]], dtype=np.float32),
        "landmarks": ["head"],
        "mosaic_metadata": [
            {
                "image": image.copy(),
                "bboxes": np.array([[16, 12, 64, 48]], dtype=np.float32),
                "bbox_labels": {"classes": ["elephant"]},
                "keypoints": np.array([[32, 24]], dtype=np.float32),
                "keypoint_labels": {"landmarks": ["paw"]},
            },
        ],
    }
    pipeline = A.ReplayCompose(
        [A.Mosaic(target_size=(192, 256), cell_shape=(96, 128), center_range=(0.5, 0.5), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["classes"]),
        keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["landmarks"], label_mapping={}),
        seed=137,
        telemetry=False,
    )
    recorded = pipeline(**data)
    modified = copy.deepcopy(recorded["replay"])
    for name in missing_processors:
        modified["bbox_params" if name == "bboxes" else "keypoint_params"] = None

    names = ", ".join(missing_processors)
    with pytest.raises(ValueError, match=f"missing annotation processors: {names}"):
        A.ReplayCompose.replay(modified, **data)

    replayed = A.ReplayCompose.replay(recorded["replay"], **data)
    for field in ("image", "bboxes", "classes", "keypoints", "landmarks"):
        assert_contract_values_equal(replayed[field], recorded[field], field)


@pytest.mark.parametrize(
    ["class_fullname", "expected_short_class_name"],
    [
        ["albumentations.augmentations.transforms.HorizontalFlip", "HorizontalFlip"],
        ["HorizontalFlip", "HorizontalFlip"],
        ["some_module.HorizontalFlip", "some_module.HorizontalFlip"],
    ],
)
def test_shorten_class_name(class_fullname, expected_short_class_name):
    assert shorten_class_name(class_fullname) == expected_short_class_name


@pytest.mark.parametrize("case", TRANSFORM_CONTRACT_CASES, ids=lambda case: case.case_id)
def test_serialized_fields_match_public_constructor(case: TransformContractCase) -> None:
    instance = case.transform_cls(**copy.deepcopy(dict(case.init_kwargs)))
    signature = inspect.signature(case.transform_cls.__init__)
    public_fields = {
        name
        for name, parameter in signature.parameters.items()
        if name not in {"self", "strict"}
        and parameter.kind in {parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY}
    }
    serialized_fields = set(instance.to_dict()["transform"]) - {"__class_fullname__"}

    assert serialized_fields <= public_fields | {"p"}


def test_serialization_includes_compose_strict_but_excludes_transform_strict() -> None:
    transform = A.Compose([A.HorizontalFlip()])
    transform_dict = A.to_dict(transform)["transform"]
    assert transform_dict["strict"] is False
    assert "strict" not in transform_dict["transforms"][0]

    transform = A.HorizontalFlip(strict=True)
    transform_dict = A.to_dict(transform)["transform"]
    assert "strict" not in transform_dict


def test_serialization_from_float() -> None:
    dtype = "uint8"
    max_value = 137
    transform = A.FromFloat(dtype=dtype, max_value=max_value)
    transform_dict = A.to_dict(transform)["transform"]
    assert transform_dict["dtype"] == dtype
    assert transform_dict["max_value"] == max_value


def test_invert_img_alias_loads_legacy_recipe_and_writes_canonical_name():
    assert A.InvertImg is A.Invert
    restored = A.from_dict({"transform": {"__class_fullname__": "InvertImg", "p": 1.0}})
    assert restored.method == "midpoint"
    image = np.array([[[13], [137]]], dtype=np.uint8)
    np.testing.assert_array_equal(restored(image=image)["image"], 255 - image)
    assert A.to_dict(restored)["transform"]["__class_fullname__"] == "Invert"
