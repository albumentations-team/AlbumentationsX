"""A configured child can still be the root of a separate public call."""

from typing import Any

import numpy as np
import pytest

import albumentations as A


def _run(pipeline: A.Compose, traced: bool, **data: Any) -> dict[str, Any]:
    return pipeline.run_with_trace(**data).data if traced else pipeline(**data)


def _replays(pipeline: A.Compose, result: dict[str, Any], **data: np.ndarray) -> tuple[dict[str, Any], ...]:
    if not isinstance(pipeline, A.ReplayCompose):
        return ()
    return (
        A.ReplayCompose.replay(result["replay"], **{key: value.copy() for key, value in data.items()}),
        A.ReplayCompose.replay_with_trace(result["replay"], **{key: value.copy() for key, value in data.items()}).data,
    )


@pytest.mark.parametrize("compose_type", [A.Compose, A.ReplayCompose])
@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_direct_call_processes_boxes_after_nesting(
    compose_type: type[A.Compose], traced: bool, probability: float
) -> None:
    def build() -> A.Compose:
        return compose_type(
            [A.HorizontalFlip(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc"),
            p=probability,
        )

    image = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)
    boxes = np.array([[1, 1, 3, 3]], dtype=np.float32)
    expected = np.array([[5, 1, 7, 3]], dtype=np.float32) if probability else boxes.copy()
    child = build()
    before = _run(child, traced, image=image.copy(), bboxes=boxes.copy())
    parent = A.Compose([child], bbox_params=A.BboxParams(coord_format="pascal_voc"))

    direct = _run(child, traced, image=image, bboxes=boxes)
    fresh = _run(build(), traced, image=image.copy(), bboxes=boxes.copy())
    nested = _run(parent, traced, image=image.copy(), bboxes=boxes.copy())

    np.testing.assert_array_equal(boxes, [[1, 1, 3, 3]])
    for result in (before, direct, fresh, nested, *_replays(child, direct, image=image, bboxes=boxes)):
        np.testing.assert_array_equal(result["bboxes"], expected, strict=True)


@pytest.mark.parametrize("compose_type", [A.Compose, A.ReplayCompose])
@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("step", [None, A.NoOp, A.HorizontalFlip])
@pytest.mark.parametrize("shape", [(4, 6), (4, 6, 1), (4, 6, 3)])
def test_direct_call_restores_only_implicit_channels(
    compose_type: type[A.Compose], traced: bool, step: type[A.BasicTransform] | None, shape: tuple[int, ...]
) -> None:
    child = compose_type([] if step is None else [step(p=1)])
    A.Compose([child])
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    mask = image % 5
    original = {"image": image.copy(), "mask": mask.copy()}

    direct = _run(child, traced, image=image, mask=mask)

    np.testing.assert_array_equal(image, original["image"])
    np.testing.assert_array_equal(mask, original["mask"])
    for result in (direct, *_replays(child, direct, **original)):
        for key, value in original.items():
            expected = value[:, ::-1] if step is A.HorizontalFlip else value
            np.testing.assert_array_equal(result[key], expected, strict=True)


@pytest.mark.parametrize("compose_type", [A.Compose, A.ReplayCompose])
@pytest.mark.parametrize("traced", [False, True])
def test_direct_call_preserves_strict_validation_and_seeded_retry(compose_type: type[A.Compose], traced: bool) -> None:
    def build() -> A.Compose:
        return compose_type([A.RandomBrightnessContrast(p=1)], strict=True, seed=137)

    child = build()
    config = A.to_dict(child)
    parent = A.Compose([child], strict=False)
    image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    with pytest.raises(ValueError, match="Key unexpected is not in available keys"):
        _run(child, traced, image=image, unexpected=137)
    retry = _run(child, traced, image=image)
    np.testing.assert_array_equal(retry["image"], _run(build(), traced, image=image)["image"])
    assert A.to_dict(child) == config
    restored = A.from_dict(A.to_dict(parent))
    with pytest.raises(ValueError, match="Key unexpected is not in available keys"):
        restored[0](image=image, unexpected=137)

    nested = _run(parent, traced, image=image, unexpected=137, mask=None, gradient=None)
    assert nested["unexpected"] == 137
    assert nested["mask"] is None
    assert nested["gradient"] is None


@pytest.mark.parametrize("compose_type", [A.Compose, A.ReplayCompose])
@pytest.mark.parametrize("traced", [False, True])
def test_only_the_public_caller_starts_an_applied_log(compose_type: type[A.Compose], traced: bool) -> None:
    child = compose_type([A.HorizontalFlip(p=1)], save_applied_params=True)
    parent = A.Compose([A.VerticalFlip(p=1), child], save_applied_params=True)
    image = np.arange(24, dtype=np.uint8).reshape(4, 6)

    direct = _run(child, traced, image=image)
    nested = _run(parent, traced, image=image)

    assert [name for name, _ in direct["applied_transforms"]] == ["HorizontalFlip"]
    assert [name for name, _ in nested["applied_transforms"]] == ["VerticalFlip", "HorizontalFlip"]
    assert "applied_transforms" not in _run(A.Compose([child]), traced, image=image)


@pytest.mark.parametrize("traced", [False, True])
def test_each_call_uses_its_own_filters_through_sequential(traced: bool) -> None:
    child = A.Compose(
        [A.Sequential([A.HorizontalFlip(p=1)], p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )
    parent = A.Compose(
        [child],
        bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=5),
        keypoint_params=A.KeypointParams(coord_format="xy"),
    )
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    boxes = np.array([[1, 1, 3, 3]], dtype=np.float32)
    points = np.array([[1, 2]], dtype=np.float32)

    nested = _run(parent, traced, image=image, bboxes=boxes.copy(), keypoints=points.copy())
    direct = _run(child, traced, image=image, bboxes=boxes, keypoints=points)

    assert nested["bboxes"].shape == (0, 4)
    np.testing.assert_array_equal(direct["bboxes"], [[5, 1, 7, 3]])
    for result in (direct, nested):
        np.testing.assert_array_equal(result["keypoints"], [[6, 2]])
