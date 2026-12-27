"""Tests for Compose additional target source requirements and routing."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

import albumentations as A


@pytest.mark.parametrize(
    ("additional_targets", "data", "alias", "target"),
    [
        (
            {"image2": "image"},
            {"image2": np.zeros((4, 5, 3), dtype=np.uint8)},
            "image2",
            "image",
        ),
        (
            {"mask2": "mask"},
            {
                "image": np.zeros((4, 5, 3), dtype=np.uint8),
                "mask2": np.zeros((4, 5), dtype=np.uint8),
            },
            "mask2",
            "mask",
        ),
        (
            {"scan": "volume"},
            {"scan": np.zeros((3, 4, 5, 1), dtype=np.uint8)},
            "scan",
            "volume",
        ),
        (
            {"segmentation": "mask3d"},
            {"segmentation": np.zeros((3, 4, 5), dtype=np.uint8)},
            "segmentation",
            "mask3d",
        ),
    ],
)
def test_additional_target_requires_canonical_source(
    additional_targets: dict[str, str],
    data: dict[str, np.ndarray],
    alias: str,
    target: str,
) -> None:
    transform = A.Compose([A.NoOp(p=1.0)], additional_targets=additional_targets, strict=True)

    with pytest.raises(
        ValueError,
        match=rf"Additional target '{alias}' requires canonical target '{target}' to be present",
    ):
        transform(**data)


def test_unused_additional_target_does_not_require_its_source() -> None:
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    transform = A.Compose([A.NoOp(p=1.0)], additional_targets={"image2": "image"}, strict=True)

    result = transform(image=image)

    assert result["image"] is image


def test_additional_image_is_transformed_with_its_canonical_source() -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4, 1)
    image2 = np.arange(12, 24, dtype=np.uint8).reshape(3, 4, 1)
    transform = A.Compose([A.HorizontalFlip(p=1.0)], additional_targets={"image2": "image"})

    result = transform(image=image, image2=image2)

    np.testing.assert_array_equal(result["image"], image[:, ::-1])
    np.testing.assert_array_equal(result["image2"], image2[:, ::-1])


def test_grayscale_additional_image_restores_its_original_shape() -> None:
    image = np.zeros((3, 4, 1), dtype=np.uint8)
    image2 = np.arange(12, dtype=np.uint8).reshape(3, 4)
    transform = A.Compose([A.HorizontalFlip(p=1.0)], additional_targets={"image2": "image"})

    result = transform(image=image, image2=image2)

    assert result["image2"].shape == image2.shape
    np.testing.assert_array_equal(result["image2"], image2[:, ::-1])


def test_alias_name_can_mean_another_target_type_in_another_compose() -> None:
    image = np.zeros((20, 100, 3), dtype=np.uint8)
    crop = A.Crop(x_min=0, y_min=0, x_max=50, y_max=20, p=1.0)
    boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)
    points = np.array([[10, 5]], dtype=np.float32)
    with_boxes = A.Compose(
        [crop],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        additional_targets={"other": "bboxes"},
    )
    with_points = A.Compose(
        [A.Crop(x_min=0, y_min=0, x_max=50, y_max=20, p=1.0)],
        keypoint_params=A.KeypointParams(coord_format="xy"),
        additional_targets={"other": "keypoints"},
    )

    np.testing.assert_array_equal(with_boxes(image=image, bboxes=boxes, other=boxes)["other"], boxes)
    np.testing.assert_array_equal(with_points(image=image, keypoints=points, other=points)["other"], points)


def _target_state(node: A.BaseCompose | A.BasicTransform) -> tuple[Any, ...]:
    """Snapshot routing tables by value, including handlers and processor field order."""
    aliases = node._additional_targets.copy()
    keys = node.available_keys.copy()
    if isinstance(node, A.BasicTransform):
        return aliases, keys, node._key2func.copy()
    processors = {
        name: (processor._additional_targets.copy(), processor.data_fields.copy())
        for name, processor in node.processors.items()
    }
    return aliases, keys, processors, [_target_state(child) for child in node.transforms]


def _reject_conflict(node: A.BaseCompose | A.BasicTransform, targets: dict[str, str]) -> None:
    before = _target_state(node)
    with pytest.raises(ValueError) as exc:
        node.add_targets(targets)
    assert str(exc.value) == "Trying to overwrite existed additional targets. Key=extra Exists=image New value: mask"
    assert _target_state(node) == before


@pytest.mark.parametrize("compose", [A.Compose, A.ReplayCompose])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("conflict_first", [False, True])
def test_add_targets_conflict_preserves_calls_and_replay(
    compose: type[A.Compose], strict: bool, conflict_first: bool
) -> None:
    def build() -> A.Compose:
        block = A.Compose([A.NoOp(p=1)], additional_targets={"extra": "image"})
        flip = A.HorizontalFlip(p=1)
        return compose([block, flip] if conflict_first else [flip, block], strict=strict, seed=137)

    image = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)
    extra = image.copy()
    original = image.copy()
    pipeline, control = build(), build()
    config = A.to_dict(pipeline)
    before = pipeline(image=image, extra=extra)
    _reject_conflict(pipeline, {"extra": "mask"})
    assert A.to_dict(pipeline) == config
    after = pipeline(image=image, extra=extra)
    restored = A.from_dict(A.to_dict(pipeline))
    for result in (before, after, restored(image=image, extra=extra), control(image=image, extra=extra)):
        np.testing.assert_array_equal(result["extra"], original, strict=True)
        np.testing.assert_array_equal(result["image"], original[:, ::-1], strict=True)

    if isinstance(pipeline, A.ReplayCompose):
        for record in (before["replay"], after["replay"]):
            transported = json.loads(json.dumps(A.ReplayCompose.to_json_ready(record), allow_nan=False))
            replayed = A.ReplayCompose.replay(record, image=image, extra=extra)
            traced = A.ReplayCompose.replay_with_trace(transported, image=image, extra=extra).data
            for result in (replayed, traced):
                np.testing.assert_array_equal(result["extra"], original, strict=True)
                np.testing.assert_array_equal(result["image"], original[:, ::-1], strict=True)

    for graph in (pipeline, control):
        graph.add_targets({"extra": "image"})
        np.testing.assert_array_equal(graph(image=image, extra=extra)["extra"], original[:, ::-1], strict=True)
    np.testing.assert_array_equal(image, original, strict=True)
    np.testing.assert_array_equal(extra, original, strict=True)


@pytest.mark.parametrize("owner", ["root", "nested", "leaf", "direct"])
@pytest.mark.parametrize("targets", [{"new": "image", "extra": "mask"}, {"extra": "mask", "new": "image"}])
def test_add_targets_conflict_rejects_whole_batch(owner: str, targets: dict[str, str]) -> None:
    leaf = A.HorizontalFlip(p=1)
    nested = A.Sequential([leaf], p=1)
    root = A.Compose([A.NoOp(p=1), nested])
    registered = {"root": root, "nested": nested, "leaf": leaf, "direct": leaf}[owner]
    registered.add_targets({"extra": "image"})
    caller = leaf if owner == "direct" else root
    _reject_conflict(caller, targets)
    caller.add_targets({"extra": "image", "new": "image"})
    image = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)
    result = caller(image=image, extra=image, new=image)
    for name in ("extra", "new"):
        np.testing.assert_array_equal(result[name], image[:, ::-1], strict=True)


def test_add_targets_conflict_preserves_earlier_bbox_processor() -> None:
    first = A.Compose([A.HorizontalFlip(p=1)], bbox_params=A.BboxParams(coord_format="pascal_voc"))
    last = A.Compose([A.NoOp(p=1)], additional_targets={"extra": "image"})
    root = A.Compose(
        [first, last], bbox_params=A.BboxParams(coord_format="pascal_voc"), additional_targets={"old": "bboxes"}
    )
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    boxes = np.array([[1, 1, 3, 3]], dtype=np.float32)
    _reject_conflict(root, {"other_boxes": "bboxes", "extra": "mask"})
    np.testing.assert_allclose(root(image=image, bboxes=boxes, old=boxes)["old"], [[5, 1, 7, 3]])

    for _ in range(2):
        root.add_targets({"other_boxes": "bboxes", "extra": "image"})
    for node in (root, first):
        assert node.processors["bboxes"].data_fields == ["bboxes", "old", "other_boxes"]
        assert "other_boxes" in node.available_keys
    result = root(image=image, bboxes=boxes, old=boxes, other_boxes=boxes)
    for name in ("bboxes", "old", "other_boxes"):
        np.testing.assert_allclose(result[name], [[5, 1, 7, 3]])


def test_add_targets_conflict_preserves_seeded_stream() -> None:
    def build() -> A.ReplayCompose:
        tail = A.Compose([A.NoOp(p=1)], additional_targets={"extra": "image"})
        return A.ReplayCompose([A.RandomBrightnessContrast(p=1), tail], seed=137)

    pipeline, control = build(), build()
    image = np.arange(120, dtype=np.uint8).reshape(10, 4, 3)
    for graph in (pipeline, control):
        graph(image=image)
    _reject_conflict(pipeline, {"extra": "mask"})
    actual = pipeline(image=image)
    expected = control(image=image)
    assert actual["replay"] == expected["replay"]
    np.testing.assert_array_equal(actual["image"], expected["image"], strict=True)


def test_add_targets_checks_target_kinds_before_conflicts_in_graph_order() -> None:
    first = A.Compose([], additional_targets={"extra": "image"})
    last = A.Compose([], additional_targets={"other": "image"})
    root = A.Compose([first, last])
    with pytest.raises(ValueError, match="unknown target 'missing'"):
        root.add_targets({"extra": "mask", "other": "missing"})
    _reject_conflict(root, {"other": "mask", "extra": "mask"})


def test_add_targets_preserves_copy_and_paste_on_conflict() -> None:
    paste = A.CopyAndPaste(p=1)
    paste.add_targets({"extra": "image"})
    graph = A.Compose([A.NoOp(p=1), paste])
    _reject_conflict(graph, {"new": "bboxes", "extra": "mask"})


def test_add_targets_supports_custom_target_in_one_branch_and_preserves_on_conflict() -> None:
    class HeatmapFlip(A.HorizontalFlip):
        @property
        def targets(self) -> dict[str, Any]:
            return {**super().targets, "heatmap": self.apply}

    tail = A.NoOp(p=1)
    tail.add_targets({"extra": "image"})
    graph = A.Compose([A.Sequential([A.NoOp(p=1)], p=1), HeatmapFlip(p=1), tail], strict=True, seed=137)
    _reject_conflict(graph, {"aux": "heatmap", "extra": "mask"})

    image = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)
    for _ in range(2):
        graph.add_targets({"aux": "heatmap", "extra": "image"})
    result = graph(image=image, aux=image.copy(), extra=image.copy())
    np.testing.assert_array_equal(result["aux"], image[:, ::-1], strict=True)
    np.testing.assert_array_equal(result["extra"], image[:, ::-1], strict=True)


def test_add_targets_conflict_with_existing_processor_alias_preserves_graph() -> None:
    graph = A.Compose([A.HorizontalFlip(p=1)], bbox_params=A.BboxParams(coord_format="pascal_voc"))
    graph.processors["bboxes"].add_targets({"extra": "bboxes"})
    before = _target_state(graph)
    with pytest.raises(ValueError, match="Key=extra Exists=bboxes New value: keypoints"):
        graph.add_targets({"new": "image", "extra": "keypoints"})
    assert _target_state(graph) == before


def test_add_targets_ignores_none_and_empty_mapping() -> None:
    graph = A.Compose([A.HorizontalFlip(p=1)])
    before = _target_state(graph)
    graph.add_targets(None)
    graph.add_targets({})
    assert _target_state(graph) == before
