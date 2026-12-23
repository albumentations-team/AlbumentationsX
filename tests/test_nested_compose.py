"""A configured child can still be the root of a separate public call."""

from copy import deepcopy
from typing import Any

import numpy as np
import pytest

import albumentations as A


class _DelegatingCompose(A.Compose):
    def check_data_post_transform(self, data: dict[str, Any]) -> dict[str, Any]:
        return super().check_data_post_transform(data)


def _run(pipeline: A.Compose, traced: bool, **data: Any) -> dict[str, Any]:
    return pipeline.run_with_trace(**data).data if traced else pipeline(**data)


def _replays(pipeline: A.Compose, result: dict[str, Any], **data: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(pipeline, A.ReplayCompose):
        return ()
    return (
        A.ReplayCompose.replay(result["replay"], **deepcopy(data)),
        A.ReplayCompose.replay_with_trace(result["replay"], **deepcopy(data)).data,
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


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("trace_replay", [False, True])
def test_replay_skipped_root_preserves_small_boxes_after_nesting(traced: bool, trace_replay: bool) -> None:
    def params() -> A.BboxParams:
        return A.BboxParams(coord_format="pascal_voc", min_area=5, label_fields=["labels"])

    child = A.ReplayCompose([A.HorizontalFlip(p=1)], p=0, bbox_params=params(), save_key="saved")
    parent = A.Compose([child], bbox_params=params())
    image = np.arange(32, dtype=np.uint8).reshape(4, 8)
    boxes = np.array([[1, 1, 3, 3]], np.float32)

    # The parent runs its processors even when its only child skips.
    nested = _run(parent, traced, image=image, bboxes=boxes.copy(), labels=["small"])
    assert nested["bboxes"].shape == (0, 4)
    assert nested["labels"] == []

    direct = _run(child, traced, image=image, bboxes=boxes, labels=["small"])
    np.testing.assert_array_equal(direct["bboxes"], [[1, 1, 3, 3]])
    assert direct["labels"] == ["small"]

    # Replay the child's own skipped call on a different area-four box.
    sample = {"image": image.copy(), "bboxes": np.array([[4, 1, 6, 3]], np.float32), "labels": ["new"]}
    if trace_replay:
        replayed = A.ReplayCompose.replay_with_trace(direct["saved"], **sample).data
    else:
        replayed = A.ReplayCompose.replay(direct["saved"], **sample)
    np.testing.assert_array_equal(replayed["bboxes"], [[4, 1, 6, 3]])
    assert replayed["labels"] == ["new"]
    for name, value in sample.items():
        assert replayed[name] is value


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


@pytest.mark.parametrize("traced", [False, True])
def test_delegated_filter_uses_root_min_area(traced: bool) -> None:
    child = _DelegatingCompose(
        [A.HorizontalFlip(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=5),
    )
    parent = A.Compose([child], bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=0))
    image = np.zeros((4, 8), dtype=np.uint8)
    boxes = np.array([[1, 1, 3, 3]], dtype=np.float32)

    nested = _run(parent, traced, image=image, bboxes=boxes)
    direct = _run(child, traced, image=image, bboxes=boxes)

    np.testing.assert_array_equal(nested["bboxes"], [[5, 1, 7, 3]])
    assert direct["bboxes"].shape == (0, 4)
    np.testing.assert_array_equal(boxes, [[1, 1, 3, 3]])


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("check_each_transform", [True, False])
def test_delegated_filter_respects_parent_crop_boundary(traced: bool, check_each_transform: bool) -> None:
    child = _DelegatingCompose([A.Crop(0, 0, 50, 50), A.PadIfNeeded(100, 100)])
    parent = A.Compose(
        [child],
        bbox_params=A.BboxParams(
            coord_format="pascal_voc", label_fields=["labels"], check_each_transform=check_each_transform
        ),
    )
    boxes = np.array([[0, 0, 10, 10], [60, 60, 70, 70]], dtype=np.float32)
    result = _run(parent, traced, image=np.zeros((100, 100), np.uint8), bboxes=boxes, labels=["inside", "outside"])

    # Padding brings the second box back into the image only when filtering is deferred.
    expected = [[25, 25, 35, 35]] if check_each_transform else [[25, 25, 35, 35], [85, 85, 95, 95]]
    np.testing.assert_array_equal(result["bboxes"], np.array(expected, dtype=np.float32), strict=True)
    assert result["labels"] == (["inside"] if check_each_transform else ["inside", "outside"])


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("each", [False, True])
def test_delegated_filter_recognizes_parent_aliases(traced: bool, each: bool) -> None:
    class ForwardingCompose(_DelegatingCompose):
        def add_targets(self, additional_targets: dict[str, str] | None) -> None:
            # Let the leaves transform the aliases without storing them on this container.
            if additional_targets:
                for step in self.transforms:
                    step.add_targets(additional_targets)

    child = ForwardingCompose([A.Crop(0, 0, 50, 50), A.PadIfNeeded(100, 100)])
    parent = A.Compose(
        [child],
        bbox_params=A.BboxParams("pascal_voc", check_each_transform=each),
        keypoint_params=A.KeypointParams("xy", check_each_transform=each),
        additional_targets={"boxes": "bboxes", "points": "keypoints"},
    )
    assert not child.additional_targets
    result = _run(
        parent,
        traced,
        image=np.zeros((100, 100, 1), np.uint8),
        boxes=np.array([[0, 0, 10, 10], [60, 60, 70, 70]], np.float32),
        points=np.array([[3, 4], [64, 64]], np.float32),
    )
    count = 1 if each else 2
    np.testing.assert_array_equal(result["boxes"], [[25, 25, 35, 35], [85, 85, 95, 95]][:count])
    np.testing.assert_array_equal(result["points"], [[28, 29], [89, 89]][:count])


@pytest.mark.parametrize("traced", [False, True])
def test_delegated_filter_waits_for_geometry_before_checking_area(traced: bool) -> None:
    visited = []

    class ObservingCompose(A.Compose):
        def check_data_post_transform(self, data: dict[str, Any]) -> dict[str, Any]:
            visited.append(data["image"].shape[:2])
            return super().check_data_post_transform(data)

    child = ObservingCompose([A.InvertImg(p=1), A.Resize(8, 16, p=1)])
    parent = A.Compose(
        [child],
        bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=5, label_fields=["labels"]),
    )
    result = _run(
        parent,
        traced,
        image=np.zeros((4, 8, 3), np.uint8),
        bboxes=np.array([[1, 1, 3, 3]], np.float32),
        labels=["x"],
    )

    assert visited == [(4, 8), (8, 16)]
    np.testing.assert_array_equal(result["bboxes"], [[2, 2, 6, 6]])
    assert result["labels"] == ["x"]


@pytest.mark.parametrize("each", [True, False])
def test_delegated_filter_checks_replaced_keypoint_alias_before_padding(each: bool) -> None:
    class MovingCompose(A.Compose):
        def check_data_post_transform(self, data: dict[str, Any]) -> dict[str, Any]:
            if data["image"].shape[1] == 8:
                points = data["points"].copy()
                points[0, 0] = 9
                data = {**data, "points": points}
            return super().check_data_post_transform(data)

    child = MovingCompose([A.InvertImg(p=1), A.PadIfNeeded(4, 16)])
    parent = A.Compose(
        [child],
        additional_targets={"points": "keypoints"},
        keypoint_params=A.KeypointParams("xy", check_each_transform=each),
    )
    points = np.array([[1, 2]], np.float32)
    result = parent(image=np.zeros((4, 8, 3), np.uint8), points=points)
    np.testing.assert_array_equal(points, [[1, 2]])
    np.testing.assert_array_equal(result["points"], np.empty((0, 2)) if each else [[13, 2]])


@pytest.mark.parametrize("each", [True, False])
def test_delegated_full_check_respects_deferred_filters(each: bool) -> None:
    class CheckingCompose(A.Compose):
        def check_data_post_transform(self, data: dict[str, Any]) -> dict[str, Any]:
            return super().check_data_post_transform(data, check_all=True)

    child = CheckingCompose([A.InvertImg(p=1), A.Resize(8, 16)])
    parent = A.Compose([child], bbox_params=A.BboxParams("pascal_voc", min_area=5, check_each_transform=each))
    result = parent(image=np.zeros((4, 8, 3), np.uint8), bboxes=np.array([[1, 1, 3, 3]], np.float32))
    np.testing.assert_array_equal(result["bboxes"], np.empty((0, 4)) if each else [[2, 2, 6, 6]])


class _NarrowingCompose(A.Compose):
    def check_data_post_transform(self, data: dict[str, Any]) -> dict[str, Any]:
        if data["image"].shape[0] == 4:
            boxes = data["bboxes"]
            boxes[0, 2] = (boxes[0, 0] + boxes[0, 2]) / 2
        return super().check_data_post_transform(data)


@pytest.mark.parametrize("each", [True, False])
@pytest.mark.parametrize("traced", [False, True])
def test_delegated_filter_checks_edited_boxes_before_resize(each: bool, traced: bool) -> None:
    child = _NarrowingCompose([A.InvertImg(p=1), A.Resize(8, 16)])
    parent = A.Compose(
        [child], bbox_params=A.BboxParams("pascal_voc", min_area=5, check_each_transform=each, label_fields=["labels"])
    )
    boxes = np.array([[1, 1, 5, 3]], np.float32)
    result = _run(parent, traced, image=np.zeros((4, 8, 3), np.uint8), bboxes=boxes, labels=["x"])

    # The hook reduces the area to 4. Resize can only rescue it if checks are deferred.
    np.testing.assert_array_equal(boxes, [[1, 1, 5, 3]])
    assert result["labels"] == ([] if each else ["x"])
    np.testing.assert_array_equal(result["bboxes"], np.empty((0, 4)) if each else [[2, 2, 6, 6]])


@pytest.mark.parametrize("traced", [False, True])
def test_delegated_filter_keeps_bound_keypoints_with_surviving_box(traced: bool) -> None:
    with pytest.warns(UserWarning, match="Got processor for"):
        pipeline = _NarrowingCompose(
            [A.InvertImg(p=1)],
            bbox_params=A.BboxParams("pascal_voc", min_area=5, label_fields=["name"]),
            keypoint_params=A.KeypointParams("xy"),
            instance_binding=["masks", "bboxes", "keypoints"],
        )
    instances = [
        {
            "bbox": np.array([left, 1, left + 4, 3], np.float32),
            "bbox_labels": {"name": name},
            "mask": np.full((4, 8), value, np.uint8),
            "keypoints": np.array([[left + 1, 2]], np.float32),
        }
        for left, name, value in [(0, "first", 1), (4, "second", 2)]
    ]
    result = _run(pipeline, traced, image=np.zeros((4, 8, 3), np.uint8), instances=instances)
    (kept,) = result["instances"]
    assert kept["bbox_labels"] == {"name": "second"}
    for key in ("bbox", "mask", "keypoints"):
        np.testing.assert_array_equal(kept[key], instances[1][key])


@pytest.mark.parametrize("nested", [False, True])
def test_delegated_filter_allows_final_check_after_override_changes_boxes(nested: bool) -> None:
    class NarrowingCompose(A.Compose):
        def check_data_post_transform(self, data: dict[str, Any]) -> dict[str, Any]:
            result = super().check_data_post_transform(data)
            boxes = result["bboxes"].copy()
            boxes[:, 2] = (boxes[:, 0] + boxes[:, 2]) / 2
            return {**result, "bboxes": boxes}

    params = A.BboxParams(coord_format="pascal_voc", min_area=5)
    child = NarrowingCompose([A.HorizontalFlip(p=1)], bbox_params=params)
    pipeline = A.Compose([A.VerticalFlip(p=1), child], bbox_params=params) if nested else child
    result = pipeline(image=np.zeros((4, 8), np.uint8), bboxes=np.array([[1, 1, 5, 3]], np.float32))

    # The box passes the first check at area 8, then the override reduces it to area 4.
    assert result["bboxes"].shape == (0, 4)


@pytest.mark.parametrize("compose_type", [A.Compose, _DelegatingCompose])
@pytest.mark.parametrize("traced", [False, True])
def test_child_binding_cannot_remove_independent_parent_masks(compose_type: type[A.Compose], traced: bool) -> None:
    child = compose_type(
        [A.HorizontalFlip(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", check_each_transform=False),
        instance_binding=["masks", "bboxes"],
    )
    parent = A.Compose([child], bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=5))
    image = np.zeros((4, 8, 3), np.uint8)
    masks = np.arange(32, dtype=np.uint8).reshape(1, 4, 8)
    boxes = np.array([[1, 1, 3, 3]], np.float32)

    nested = _run(parent, traced, image=image, bboxes=boxes, masks=masks)
    direct = _run(child, traced, image=image, instances=[{"bbox": boxes[0], "mask": masks[0]}])

    assert nested["bboxes"].shape == (0, 4)
    np.testing.assert_array_equal(nested["masks"], masks[:, :, ::-1], strict=True)
    np.testing.assert_array_equal(direct["instances"][0]["bbox"], [5, 1, 7, 3])
    np.testing.assert_array_equal(direct["instances"][0]["mask"], masks[0, :, ::-1], strict=True)


@pytest.mark.parametrize("compose_type", [A.Compose, _DelegatingCompose])
@pytest.mark.parametrize("traced", [False, True])
def test_final_filter_keeps_frame_owners_and_labels_together(compose_type: type[A.Compose], traced: bool) -> None:
    with pytest.warns(UserWarning, match="Got processor for bboxes"):
        child = compose_type(
            [A.InvertImg(p=1)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", min_area=5, label_fields=["labels"]),
            frame_binding=["images", "frame_annotations"],
        )
    A.Compose([child])
    annotations = [
        {"bboxes": np.array([[1, 1, 3, 3]], np.float32), "labels": ["small"]},
        {"bboxes": np.array([[1, 1, 5, 3]], np.float32), "labels": ["big"]},
    ]
    result = _run(child, traced, images=np.zeros((2, 4, 8, 3), np.uint8), frame_annotations=annotations)

    first, second = result["frame_annotations"]
    assert first["bboxes"].shape == (0, 4)
    assert first["labels"] == []
    np.testing.assert_array_equal(second["bboxes"], [[1, 1, 5, 3]])
    assert second["labels"] == ["big"]


@pytest.mark.parametrize("compose_type", [A.Compose, _DelegatingCompose, A.ReplayCompose])
@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("check_each_transform", [True, False])
@pytest.mark.parametrize("crop", [False, True], ids=["pad", "crop"])
def test_frame_xyz_filter_uses_transformed_volume(
    compose_type: type[A.Compose], traced: bool, check_each_transform: bool, crop: bool
) -> None:
    step = A.CenterCrop3D(size=(2, 4, 8), p=1) if crop else A.Pad3D(padding=(0, 0, 2), p=1)
    child = compose_type(
        [step],
        frame_binding=["images", "frame_annotations"],
        keypoint_params=A.KeypointParams(
            coord_format="xyz", check_each_transform=check_each_transform, label_fields=["labels"]
        ),
    )
    A.Compose([child])
    sample = {
        "images": np.zeros((2, 4, 8, 1), np.uint8),
        "volume": np.zeros((4, 4, 8, 1), np.uint8),
        "frame_annotations": [
            {"keypoints": np.array([[6, 1, 0]], np.float32), "labels": ["a"]},
            {"keypoints": np.array([[2, 2, 1]], np.float32), "labels": ["b"]},
        ],
    }
    direct = _run(child, traced, **deepcopy(sample))

    for result in (direct, *_replays(child, direct, **sample)):
        assert result["volume"].shape == ((2, 4, 8, 1) if crop else (4, 4, 12, 1))
        first, second = result["frame_annotations"]
        if crop:
            assert first["keypoints"].shape == (0, 3)
            assert first["labels"] == []
        else:
            np.testing.assert_array_equal(first["keypoints"], [[8, 1, 0]])
            assert first["labels"] == ["a"]
        np.testing.assert_array_equal(second["keypoints"], [[2, 2, 0]] if crop else [[4, 2, 1]])
        assert second["labels"] == ["b"]


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("target", ["volume", "volumes"])
@pytest.mark.parametrize("check_each_transform", [True, False])
def test_delegated_xyz_filter_uses_padded_width_with_images(
    traced: bool, target: str, check_each_transform: bool
) -> None:
    child = _DelegatingCompose([A.Pad3D(padding=(0, 0, 2), p=1)])
    parent = A.Compose(
        [child],
        keypoint_params=A.KeypointParams(
            coord_format="xyz", label_fields=["labels"], check_each_transform=check_each_transform
        ),
    )
    volume = np.zeros((4, 4, 8, 1), np.uint8)
    result = _run(
        parent,
        traced,
        images=np.zeros((2, 4, 8, 1), np.uint8),
        keypoints=np.array([[6, 1, 0], [2, 2, 1]], np.float32),
        labels=["a", "b"],
        **{target: volume if target == "volume" else np.stack([volume, volume])},
    )

    assert result[target].shape[-4:] == (4, 4, 12, 1)
    np.testing.assert_array_equal(result["keypoints"], np.array([[8, 1, 0], [4, 2, 1]], np.float32), strict=True)
    assert result["labels"] == ["a", "b"]


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("check_each_transform", [True, False])
def test_delegated_xyz_filter_respects_parent_depth_crop(traced: bool, check_each_transform: bool) -> None:
    child = _DelegatingCompose([A.CenterCrop3D(size=(2, 4, 8), p=1), A.Pad3D(padding=(1, 0, 0), p=1)])
    parent = A.Compose(
        [child],
        keypoint_params=A.KeypointParams(
            coord_format="xyz", check_each_transform=check_each_transform, label_fields=["labels"]
        ),
    )
    points = np.array([[6, 1, 0], [2, 2, 1]], np.float32)
    result = _run(parent, traced, volume=np.zeros((4, 4, 8, 1), np.uint8), keypoints=points.copy(), labels=["a", "b"])

    # The first point is outside the cropped volume until padding restores its depth.
    np.testing.assert_array_equal(result["keypoints"], points[1:] if check_each_transform else points, strict=True)
    assert result["labels"] == (["b"] if check_each_transform else ["a", "b"])
