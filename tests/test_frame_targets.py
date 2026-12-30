"""`images` frames receive the same augmentation as `image`, with annotations sampled once (#1322)."""

from typing import Any

import numpy as np
import pytest
import torch

import albumentations as A

FRAMES = np.stack([np.random.default_rng(seed).integers(1, 256, (24, 32, 3), dtype=np.uint8) for seed in (1, 2, 3)])
MASK = np.zeros((24, 32), dtype=np.uint8)
MASK[4:18, 6:22] = 1
DONOR_MASK = np.zeros((12, 16), dtype=np.uint8)
DONOR_MASK[2:10, 3:13] = 1
DONOR = {"image": np.full((12, 16, 3), 7, dtype=np.uint8), "mask": DONOR_MASK}


def _cases() -> list[Any]:
    return [
        pytest.param(lambda: A.MaskDropout(p=1), {}, id="mask_dropout"),
        pytest.param(
            lambda: A.ConstrainedCoarseDropout(
                mask_indices=[1],
                hole_height_range=(0.5, 0.5),
                hole_width_range=(0.5, 0.5),
                p=1,
            ),
            {},
            id="constrained_dropout",
        ),
        pytest.param(lambda: A.CropNonEmptyMaskIfExists(height=12, width=16, p=1), {}, id="crop_non_empty"),
        pytest.param(
            lambda: A.OverlayElements(p=1),
            {"overlay_metadata": {"image": np.zeros((6, 6, 3), dtype=np.uint8), "mask_id": 9}},
            id="overlay",
        ),
        pytest.param(
            lambda: A.Mosaic(grid_yx=(1, 2), target_size=(24, 32), cell_shape=(24, 24), p=1),
            {"mosaic_metadata": [DONOR]},
            id="mosaic",
        ),
        pytest.param(lambda: A.CopyAndPaste(p=1), {"copy_paste_metadata": [DONOR]}, id="copy_paste"),
        pytest.param(
            lambda: A.CopyAndPaste(blend_mode="gaussian", blend_sigma_range=(2, 2), p=1),
            {"copy_paste_metadata": [DONOR]},
            id="copy_paste_gaussian",
        ),
    ]


def _run(transform: Any, extra: dict[str, Any], **data: Any) -> dict[str, Any]:
    pipeline = A.Compose([transform()], additional_targets={"other": "image"}, seed=137)
    return pipeline(**{name: value.copy() for name, value in data.items()}, **extra)


@pytest.mark.filterwarnings("ignore:CopyAndPaste received a `mask` target")
@pytest.mark.parametrize(("transform", "extra"), _cases())
def test_each_frame_matches_the_single_image_route(transform: Any, extra: dict[str, Any]) -> None:
    expected = [_run(transform, extra, image=frame, mask=MASK) for frame in FRAMES]

    batch = _run(transform, extra, images=FRAMES, mask=MASK)
    both = _run(transform, extra, image=FRAMES[0], images=FRAMES, mask=MASK)

    for result in (batch, both):
        np.testing.assert_array_equal(result["images"], np.stack([item["image"] for item in expected]), strict=True)
        np.testing.assert_array_equal(result["mask"], expected[0]["mask"], strict=True)
    np.testing.assert_array_equal(both["image"], expected[0]["image"], strict=True)


@pytest.mark.filterwarnings("ignore:CopyAndPaste received a `mask` target")
@pytest.mark.parametrize(("transform", "extra"), _cases())
def test_image_alias_does_not_receive_primary_pixels(transform: Any, extra: dict[str, Any]) -> None:
    donors = extra.get("mosaic_metadata")
    if donors is not None:
        extra = {"mosaic_metadata": [{**donor, "other": donor["image"]} for donor in donors]}

    alias = _run(transform, extra, image=FRAMES[0], other=FRAMES[1], mask=MASK)["other"]
    direct = _run(transform, extra, image=FRAMES[1], other=FRAMES[1], mask=MASK)["image"]

    np.testing.assert_array_equal(alias, direct, strict=True)


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(lambda: A.MaskDropout(p=1), id="mask_dropout"),
        pytest.param(
            lambda: A.ConstrainedCoarseDropout(
                mask_indices=[1],
                hole_height_range=(0.5, 0.5),
                hole_width_range=(0.5, 0.5),
                fill_mask=5,
                p=1,
            ),
            id="constrained_dropout",
        ),
        pytest.param(lambda: A.CropNonEmptyMaskIfExists(height=12, width=16, p=1), id="crop_non_empty"),
    ],
)
def test_each_mask_in_a_stack_matches_the_single_mask_route(transform: Any) -> None:
    masks = np.stack((MASK, MASK * 3, np.ones_like(MASK)))

    result = _run(transform, {}, image=FRAMES[0], mask=MASK, masks=masks)

    # The one sampled from `mask` geometry applies to every plane.
    for plane, output in zip(masks, result["masks"], strict=True):
        single = A.Compose([transform()], additional_targets={"probe": "mask"}, seed=137)
        expected = single(image=FRAMES[0].copy(), mask=MASK.copy(), probe=plane.copy())["probe"]
        np.testing.assert_array_equal(output, expected, strict=True)
    np.testing.assert_array_equal(result["masks"][0], result["mask"], strict=True)


def test_overlay_writes_its_mask_id_into_every_mask() -> None:
    extra = {"overlay_metadata": {"image": np.zeros((6, 6, 3), dtype=np.uint8), "mask_id": 9}}
    masks = np.stack((MASK, np.zeros_like(MASK)))

    result = _run(lambda: A.OverlayElements(p=1), extra, image=FRAMES[0], mask=MASK, masks=masks)

    np.testing.assert_array_equal(result["masks"][0], result["mask"], strict=True)
    assert (result["masks"][1] == 9).sum() == 36


def test_mask_dropout_without_a_mask_changes_nothing() -> None:
    with pytest.warns(UserWarning, match="no objects to drop"):
        result = A.Compose([A.MaskDropout(p=1)])(image=FRAMES[0], masks=MASK[None])

    np.testing.assert_array_equal(result["image"], FRAMES[0], strict=True)
    np.testing.assert_array_equal(result["masks"], MASK[None], strict=True)


@pytest.mark.parametrize(
    ("transform", "extra"),
    [
        pytest.param(
            lambda: A.Mosaic(grid_yx=(1, 2), target_size=(24, 32), cell_shape=(24, 24), p=1),
            {"mosaic_metadata": [DONOR]},
            id="mosaic",
        ),
        pytest.param(lambda: A.CopyAndPaste(p=1), {"copy_paste_metadata": [DONOR]}, id="copy_paste"),
    ],
)
def test_mixing_frames_replay(transform: Any, extra: dict[str, Any]) -> None:
    pipeline = A.ReplayCompose([transform()], seed=137)
    first = pipeline(images=FRAMES.copy(), **extra)

    replayed = A.ReplayCompose.replay(first["replay"], images=FRAMES.copy(), **extra)

    np.testing.assert_array_equal(replayed["images"], first["images"], strict=True)
    assert first["images"].shape == (3, 24, 32, 3)


@pytest.mark.parametrize(
    ("transform", "extra"),
    [
        pytest.param(
            lambda: A.OverlayElements(p=1),
            {"overlay_metadata": {"image": np.zeros((6, 6), dtype=np.uint8)}},
            id="overlay",
        ),
        pytest.param(
            lambda: A.CopyAndPaste(p=1),
            {"copy_paste_metadata": [{**DONOR, "image": DONOR["image"][..., 0]}]},
            id="copy_paste",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:CopyAndPaste received a `mask` target")
def test_grayscale_target_takes_a_two_dimensional_donor(transform: Any, extra: dict[str, Any]) -> None:
    gray = FRAMES[0, ..., 0]

    result = A.Compose([transform()], seed=137)(image=gray.copy(), mask=MASK.copy(), **extra)

    assert result["image"].shape == gray.shape
    assert (result["image"] != gray).any()


@pytest.mark.parametrize("other", ["images", "alias"])
@pytest.mark.parametrize(
    ("transform", "extra"),
    [
        pytest.param(
            lambda: A.Mosaic(grid_yx=(1, 2), target_size=(24, 32), cell_shape=(24, 24), p=1),
            {"mosaic_metadata": [DONOR]},
            id="mosaic",
        ),
        pytest.param(lambda: A.CopyAndPaste(p=1), {"copy_paste_metadata": [DONOR]}, id="copy_paste"),
        pytest.param(
            lambda: A.OverlayElements(p=1),
            {"overlay_metadata": {"image": np.zeros((6, 6, 3), dtype=np.uint8)}},
            id="overlay",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:CopyAndPaste received a `mask` target")
def test_donor_that_does_not_fit_every_image_target_is_skipped(
    transform: Any,
    extra: dict[str, Any],
    other: str,
) -> None:
    gray = FRAMES[..., 0]
    if other == "alias" and "mosaic_metadata" in extra:
        extra = {"mosaic_metadata": [{**DONOR, "other": DONOR["image"]}]}
    data = {"images": gray.copy()} if other == "images" else {"other": gray[0].copy()}
    pipeline = A.Compose([transform()], additional_targets={"other": "image"}, seed=137)

    with pytest.warns(UserWarning, match="skipped"):
        result = pipeline(image=FRAMES[0].copy(), mask=MASK.copy(), **data, **extra)

    assert result["image"].shape == FRAMES[0].shape
    assert result["images" if other == "images" else "other"].shape == data[next(iter(data))].shape


@pytest.mark.parametrize(
    ("transform", "metadata_key"),
    [
        pytest.param(lambda: A.CopyAndPaste(p=1), "copy_paste_metadata", id="copy_paste"),
        pytest.param(lambda: A.OverlayElements(p=1), "overlay_metadata", id="overlay"),
    ],
)
@pytest.mark.filterwarnings("ignore:CopyAndPaste received a `mask` target")
def test_grayscale_donor_broadcasts_over_rgb_frames(transform: Any, metadata_key: str) -> None:
    donor = {"image": np.zeros((6, 6, 1), dtype=np.uint8), "mask": np.ones((6, 6), dtype=np.uint8)}
    extra = {metadata_key: [donor] if metadata_key == "copy_paste_metadata" else {"image": donor["image"]}}

    result = _run(transform, extra, image=FRAMES[0], images=FRAMES, mask=MASK)

    assert (result["image"] == 0).any()
    np.testing.assert_array_equal(result["images"][0], result["image"], strict=True)


def _mosaic() -> A.Mosaic:
    return A.Mosaic(grid_yx=(1, 2), target_size=(24, 32), cell_shape=(24, 24), p=1)


def test_mosaic_float_frames_take_a_uint8_donor_like_the_image_route() -> None:
    frames = FRAMES.astype(np.float32) / 255
    extra = {"mosaic_metadata": [DONOR]}

    single = _run(_mosaic, extra, image=frames[0], mask=MASK)
    batch = _run(_mosaic, extra, images=frames, mask=MASK)

    np.testing.assert_array_equal(batch["images"][0], single["image"], strict=True)


def test_mosaic_alias_named_like_a_frame_keeps_its_own_pixels() -> None:
    alias = FRAMES[1].copy()
    alias_donor = np.full((12, 16, 3), 50, dtype=np.uint8)
    pipeline = A.Compose([_mosaic()], additional_targets={"images:0": "image"}, seed=137)

    result = pipeline(
        image=FRAMES[0].copy(),
        images=FRAMES.copy(),
        mask=MASK.copy(),
        mosaic_metadata=[{**DONOR, "images:0": alias_donor}],
        **{"images:0": alias},
    )

    np.testing.assert_array_equal(result["images"][0], result["image"], strict=True)
    direct = _run(_mosaic, {"mosaic_metadata": [{**DONOR, "image": alias_donor}]}, image=alias, mask=MASK)
    np.testing.assert_array_equal(result["images:0"], direct["image"], strict=True)


def _rectangle_mask(top: int, left: int, height: int, width: int) -> np.ndarray:
    mask = np.zeros((24, 32), dtype=np.uint8)
    mask[top : top + height, left : left + width] = 1
    return mask


# Rectangles (top, left, height, width) per frame: different counts and positions, so occlusion and crops differ.
OBJECTS = [[(1, 1, 10, 12), (12, 16, 10, 14)], [(4, 6, 16, 18)], []]
BOUND_DONOR = {
    **DONOR,
    "semantic_mask": DONOR_MASK * 7,
    "mask": DONOR_MASK,
    "bbox_labels": {"classes": "donor"},
    "keypoints": np.array([[6, 5]], dtype=np.float32),
    "keypoint_labels": {"joints": ["tip"]},
}
MOSAIC_DONOR = {
    "image": DONOR["image"],
    "mask": DONOR_MASK * 7,
    "masks": DONOR_MASK[None],
    "bboxes": np.array([[3, 2, 13, 10]], dtype=np.float32),
    "bbox_labels": {"classes": ["donor"]},
    "keypoints": np.array([[6, 5]], dtype=np.float32),
    "keypoint_labels": {"joints": ["tip"]},
}


def _processors() -> dict[str, Any]:
    return {
        "bbox_params": A.BboxParams(coord_format="pascal_voc", label_fields=["classes"]),
        "keypoint_params": A.KeypointParams(coord_format="xy", label_fields=["joints"]),
    }


def _annotations(frame: int) -> dict[str, Any]:
    objects = OBJECTS[frame]
    masks = [_rectangle_mask(*item) for item in objects]
    return {
        "masks": np.stack(masks) if masks else np.zeros((0, 24, 32), dtype=np.uint8),
        "bboxes": np.array(
            [(left, top, left + width, top + height) for top, left, height, width in objects],
            dtype=np.float32,
        ).reshape(-1, 4),
        "classes": [f"object{frame}{index}" for index in range(len(objects))],
        "keypoints": np.array(
            [(left + 1, top + 1) for top, left, _, _ in objects],
            dtype=np.float32,
        ).reshape(-1, 2),
        "joints": [f"joint{frame}{index}" for index in range(len(objects))],
    }


def _instances(frame: int) -> list[dict[str, Any]]:
    data = _annotations(frame)
    return [
        {
            "mask": data["masks"][index],
            "bbox": data["bboxes"][index],
            "bbox_labels": {"classes": data["classes"][index]},
            "keypoints": data["keypoints"][index : index + 1],
            "keypoint_labels": {"joints": data["joints"][index : index + 1]},
        }
        for index in range(len(data["masks"]))
    ]


def _assert_same(actual: Any, expected: Any, path: str) -> None:
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_same(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _assert_same(left, right, f"{path}[{index}]")
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected, err_msg=path, strict=True)
    else:
        assert actual == expected, path


def _mixing_cases() -> list[Any]:
    return [
        pytest.param(
            lambda: A.Mosaic(grid_yx=(2, 2), target_size=(24, 32), cell_shape=(20, 24), p=1),
            {"mosaic_metadata": [MOSAIC_DONOR]},
            id="mosaic",
        ),
        pytest.param(lambda: A.CopyAndPaste(p=1), {"copy_paste_metadata": [BOUND_DONOR]}, id="copy_paste"),
    ]


@pytest.mark.parametrize("seed", [1, 137])
@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_each_annotated_frame_matches_the_single_image_route(
    transform: Any,
    extra: dict[str, Any],
    seed: int,
) -> None:
    def pipeline(**kwargs: Any) -> A.Compose:
        return A.Compose([transform()], seed=seed, **_processors(), **kwargs)

    frames = [{**_annotations(index), "mask": MASK * (index + 1)} for index in range(len(FRAMES))]

    result = pipeline(frame_binding=["images", "frame_annotations"])(
        images=FRAMES.copy(),
        frame_annotations=frames,
        **extra,
    )

    for index, frame in enumerate(FRAMES):
        expected = pipeline()(image=frame.copy(), **_annotations(index), mask=MASK * (index + 1), **extra)
        for key in extra:
            del expected[key]
        np.testing.assert_array_equal(result["images"][index], expected.pop("image"), strict=True)
        _assert_same(result["frame_annotations"][index], expected, f"frame {index}")


@pytest.mark.parametrize("seed", [1, 137])
@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_each_frame_of_instances_matches_the_single_image_route(
    transform: Any,
    extra: dict[str, Any],
    seed: int,
) -> None:
    def pipeline(**kwargs: Any) -> A.Compose:
        return A.Compose(
            [transform()],
            seed=seed,
            instance_binding=["masks", "bboxes", "keypoints"],
            **_processors(),
            **kwargs,
        )

    result = pipeline(frame_binding=["images", "frame_annotations"])(
        images=FRAMES[:2].copy(),
        frame_annotations=[{"instances": _instances(index)} for index in range(2)],
        **extra,
    )

    for index, frame in enumerate(FRAMES[:2]):
        expected = pipeline()(image=frame.copy(), instances=_instances(index), **extra)
        np.testing.assert_array_equal(result["images"][index], expected["image"], strict=True)
        _assert_same(result["frame_annotations"][index]["instances"], expected["instances"], f"frame {index}")


@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_each_frame_mask_matches_the_single_mask_route(transform: Any, extra: dict[str, Any]) -> None:
    masks = np.stack((MASK, MASK * 3, np.zeros_like(MASK)))

    result = A.Compose([transform()], frame_binding=["images", "masks"], seed=137)(
        images=FRAMES.copy(),
        masks=masks.copy(),
        **extra,
    )

    for index, frame in enumerate(FRAMES):
        expected = A.Compose([transform()], seed=137)(image=frame.copy(), mask=masks[index].copy(), **extra)
        np.testing.assert_array_equal(result["images"][index], expected["image"], strict=True)
        np.testing.assert_array_equal(result["masks"][index], expected["mask"], strict=True)


@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_bound_mixing_replays_and_feeds_later_transforms(transform: Any, extra: dict[str, Any]) -> None:
    pipeline = A.ReplayCompose(
        [transform(), A.HorizontalFlip(p=1), A.UniformTemporalSubsample(num_frames=2, p=1)],
        frame_binding=["images", "frame_annotations"],
        instance_binding=["masks", "bboxes", "keypoints"],
        seed=137,
        **_processors(),
    )

    def sample() -> dict[str, Any]:
        return {
            "images": FRAMES.copy(),
            "frame_annotations": [{"instances": _instances(index)} for index in range(len(FRAMES))],
            **extra,
        }

    first = pipeline(**sample())
    replayed = A.ReplayCompose.replay(first["replay"], **sample())

    np.testing.assert_array_equal(replayed["images"], first["images"], strict=True)
    _assert_same(replayed["frame_annotations"], first["frame_annotations"], "frame_annotations")
    assert len(first["frame_annotations"]) == 2
    for frame in first["frame_annotations"]:
        assert frame["instances"]


@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_bound_coordinate_aliases_keep_donor_labels(transform: Any, extra: dict[str, Any]) -> None:
    canonical, alias = ("bboxes", "keypoints"), ("boxes", "points")

    def frame(index: int, *names: str) -> dict[str, Any]:
        data = _annotations(index)
        aliased = {**data, "boxes": data["bboxes"].copy(), "points": data["keypoints"].copy()}
        return {key: aliased[key] for key in (*names, "classes", "joints")}

    # The targets see different primary labels, so their label codes would differ without a shared table.
    frames = [frame(0, *canonical), frame(1, *canonical, *alias), frame(2, *canonical, *alias)]
    aliases = {"boxes": "bboxes", "points": "keypoints"}

    def pipeline(**kwargs: Any) -> Any:
        return A.ReplayCompose([transform()], additional_targets=aliases, seed=137, **_processors(), **kwargs)

    bound = pipeline(frame_binding=["images", "frame_annotations"])
    result = bound(images=FRAMES.copy(), frame_annotations=frames, **extra)
    replayed = A.ReplayCompose.replay(result["replay"], images=FRAMES.copy(), frame_annotations=frames, **extra)

    _assert_same(replayed["frame_annotations"], result["frame_annotations"], "replay")
    for index, annotations in enumerate(frames):
        expected = pipeline()(image=FRAMES[index].copy(), **annotations, **extra)
        _assert_same(
            result["frame_annotations"][index],
            {key: expected[key] for key in annotations},
            f"frame {index}",
        )


@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_bound_coordinate_aliases_given_no_rows_take_donor_labels(transform: Any, extra: dict[str, Any]) -> None:
    empty = _annotations(2)
    annotations = {**empty, "boxes": empty["bboxes"], "points": empty["keypoints"]}
    del annotations["masks"]
    aliases = {"boxes": "bboxes", "points": "keypoints"}

    def pipeline(**kwargs: Any) -> A.Compose:
        return A.Compose([transform()], additional_targets=aliases, seed=137, **_processors(), **kwargs)

    result = pipeline(frame_binding=["images", "frame_annotations"])(
        images=FRAMES[:1].copy(),
        frame_annotations=[annotations],
        **extra,
    )

    expected = pipeline()(image=FRAMES[0].copy(), **annotations, **extra)
    _assert_same(result["frame_annotations"][0], {key: expected[key] for key in annotations}, "frame")


@pytest.mark.parametrize(
    ("canonical_label", "alias_label"), [(1, "primary"), ("primary", 1), (1, 2), (0.1, 0.5), (0.5, 0.1)]
)
@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_bound_coordinate_aliases_of_another_label_type_keep_donor_labels(
    transform: Any,
    extra: dict[str, Any],
    canonical_label: int | str,
    alias_label: int | str,
) -> None:
    def frame(label: int | str, *names: str) -> dict[str, Any]:
        data = _annotations(1)
        aliased = {**data, "boxes": data["bboxes"].copy(), "points": data["keypoints"].copy()}
        return {**{name: aliased[name] for name in names}, "classes": [label], "joints": [label]}

    frames = [frame(canonical_label, "bboxes", "keypoints", "boxes", "points"), frame(alias_label, "boxes", "points")]
    aliases = {"boxes": "bboxes", "points": "keypoints"}

    def pipeline(**kwargs: Any) -> A.Compose:
        return A.Compose([transform()], additional_targets=aliases, seed=137, **_processors(), **kwargs)

    result = pipeline(frame_binding=["images", "frame_annotations"])(
        images=FRAMES[:2].copy(),
        frame_annotations=frames,
        **extra,
    )

    for index, annotations in enumerate(frames):
        expected = pipeline()(image=FRAMES[index].copy(), **annotations, **extra)
        _assert_same(
            result["frame_annotations"][index],
            {key: expected[key] for key in annotations},
            f"frame {index}",
        )


@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_bound_replay_of_empty_targets_decodes_donor_labels_on_aliases(transform: Any, extra: dict[str, Any]) -> None:
    # Two donor labels against one fresh label: an alias left on the fresh labels has no code for the second donor.
    ((key, donors),) = extra.items()
    second = {**donors[0], "keypoint_labels": {"joints": ["second"]}, "bbox_labels": {"classes": "second"}}
    if key == "mosaic_metadata":
        second["bbox_labels"] = {"classes": ["second"]}
    extra = {key: [donors[0], second]}

    def frame(data: dict[str, Any], labels: list[str]) -> dict[str, Any]:
        aliased = {**data, "boxes": data["bboxes"].copy(), "points": data["keypoints"].copy()}
        return {
            **{name: aliased[name] for name in ("bboxes", "keypoints", "boxes", "points")},
            "classes": labels,
            "joints": labels,
        }

    pipeline = A.ReplayCompose(
        [transform()],
        frame_binding=["images", "frame_annotations"],
        additional_targets={"boxes": "bboxes", "points": "keypoints"},
        seed=137,
        **_processors(),
    )
    recorded = pipeline(images=FRAMES[:1].copy(), frame_annotations=[frame(_annotations(2), [])], **extra)

    replayed = A.ReplayCompose.replay(
        recorded["replay"],
        images=FRAMES[:1].copy(),
        frame_annotations=[frame(_annotations(1), ["fresh"])],
        **extra,
    )["frame_annotations"][0]

    donor_labels = set(recorded["frame_annotations"][0]["joints"])
    assert donor_labels
    assert donor_labels <= set(replayed["joints"]) <= donor_labels | {"fresh"}


@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_instances_bound_without_bboxes_keep_pasted_instances_and_their_keypoints(
    transform: Any,
    extra: dict[str, Any],
) -> None:
    def pipeline(**kwargs: Any) -> A.Compose:
        return A.Compose(
            [transform()],
            seed=137,
            instance_binding=["masks", "keypoints"],
            keypoint_params=A.KeypointParams(coord_format="xy"),
            **kwargs,
        )

    def instances(frame: int) -> list[dict[str, Any]]:
        data = _annotations(frame)
        # The first instance has no keypoint, so keypoint rows and mask rows are numbered differently.
        return [
            {"mask": mask, "keypoints": data["keypoints"][index : index + 1] if index else data["keypoints"][:0]}
            for index, mask in enumerate(data["masks"])
        ]

    metadata = {key: [{**donor, "masks": donor["mask"][None] > 0} for donor in value] for key, value in extra.items()}
    result = pipeline(frame_binding=["images", "frame_annotations"])(
        images=FRAMES[:2].copy(),
        frame_annotations=[{"instances": instances(index)} for index in range(2)],
        **extra,
    )

    for index, frame in enumerate(FRAMES[:2]):
        expected = pipeline()(image=frame.copy(), instances=instances(index), **metadata)["instances"]
        _assert_same(result["frame_annotations"][index]["instances"], expected, f"frame {index}")
        for instance in expected:
            for x, y in instance["keypoints"]:
                assert instance["mask"][int(y), int(x)], "keypoint left its instance mask"
    assert any(len(instance["keypoints"]) for instance in expected)
    if "copy_paste_metadata" in extra:
        assert len(expected) == len(instances(1)) + 1


def test_mosaic_ignores_donor_boxes_without_bbox_params() -> None:
    result = A.Compose([_mosaic()], seed=137)(image=FRAMES[0].copy(), mosaic_metadata=[MOSAIC_DONOR])

    assert result["image"].shape == (24, 32, 3)


@pytest.mark.filterwarnings("ignore:CopyAndPaste received a `mask` target")
@pytest.mark.parametrize("binding", ["masks", "frame_annotations"])
@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_bound_semantic_mask_aliases_match_the_single_image_route(
    transform: Any,
    extra: dict[str, Any],
    binding: str,
) -> None:
    alias_target = "masks" if binding == "masks" else "mask"
    if "mosaic_metadata" in extra:
        extra = {"mosaic_metadata": [{**donor, "aux": donor["mask"] * 3} for donor in extra["mosaic_metadata"]]}
    masks = np.stack((MASK, MASK * 2, MASK * 4))
    pipeline = A.Compose(
        [transform()],
        frame_binding=["images", binding],
        additional_targets={"aux": alias_target},
        seed=137,
    )
    bound = (
        {"masks": masks.copy(), "aux": masks * 5}
        if binding == "masks"
        else {"frame_annotations": [{"mask": mask.copy(), "aux": mask * 5} for mask in masks]}
    )

    result = pipeline(images=FRAMES.copy(), **bound, **extra)

    for index, frame in enumerate(FRAMES):
        expected = A.Compose([transform()], additional_targets={"aux": "mask"}, seed=137)(
            image=frame.copy(),
            mask=masks[index].copy(),
            aux=masks[index] * 5,
            **extra,
        )
        for name, output in (("mask", "masks"), ("aux", "aux")):
            actual = result[output][index] if binding == "masks" else result["frame_annotations"][index][name]
            np.testing.assert_array_equal(actual, expected[name], strict=True)


def test_copy_paste_skips_a_donor_that_does_not_fit_a_bound_mask_alias() -> None:
    masks = np.repeat(np.stack((MASK, MASK * 2, MASK * 4))[..., None], 3, axis=-1)
    donor = {**BOUND_DONOR, "semantic_mask": np.repeat(DONOR_MASK[..., None], 3, axis=-1) * 7}
    pipeline = A.Compose(
        [A.CopyAndPaste(p=1)],
        frame_binding=["images", "masks"],
        additional_targets={"aux": "masks"},
        seed=137,
    )

    with pytest.warns(UserWarning, match="`semantic_mask` has 3 channels"):
        result = pipeline(
            images=FRAMES.copy(),
            masks=masks.copy(),
            aux=masks[..., :1].copy(),
            copy_paste_metadata=[donor],
        )

    np.testing.assert_array_equal(result["images"], FRAMES, strict=True)
    np.testing.assert_array_equal(result["masks"], masks, strict=True)
    np.testing.assert_array_equal(result["aux"], masks[..., :1], strict=True)


@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_bound_mixing_treats_none_masks_as_omitted(transform: Any, extra: dict[str, Any]) -> None:
    pipeline = A.Compose([transform()], frame_binding=["images", "masks"], seed=137, strict=False)
    omitted = pipeline(images=FRAMES.copy(), **extra)
    pipeline.set_random_seed(137)

    result = pipeline(images=FRAMES.copy(), masks=None, **extra)

    assert result["masks"] is None
    np.testing.assert_array_equal(result["images"], omitted["images"], strict=True)


@pytest.mark.parametrize("binding", ["masks", "frame_annotations"])
@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_bound_mixing_accepts_tensors(transform: Any, extra: dict[str, Any], binding: str) -> None:
    images = torch.from_numpy(FRAMES.copy()).permute(0, 3, 1, 2)
    masks = torch.from_numpy(np.stack((MASK, MASK * 2, MASK * 4)))
    bound = (
        {"masks": masks}
        if binding == "masks"
        else {"frame_annotations": [{"mask": mask, "masks": mask[None]} for mask in masks]}
    )
    pipeline = A.Compose([transform()], frame_binding=["images", binding], seed=137)

    result = pipeline(images=images, **bound, **extra)
    arrays = A.Compose([transform()], frame_binding=["images", binding], seed=137)(
        images=FRAMES.copy(),
        **(
            {"masks": masks.numpy().copy()}
            if binding == "masks"
            else {"frame_annotations": [{"mask": mask.numpy(), "masks": mask.numpy()[None]} for mask in masks]}
        ),
        **extra,
    )

    np.testing.assert_array_equal(result["images"].permute(0, 2, 3, 1).numpy(), arrays["images"], strict=True)
    if binding == "masks":
        np.testing.assert_array_equal(result["masks"].numpy(), arrays["masks"], strict=True)
    else:
        for actual, expected in zip(result["frame_annotations"], arrays["frame_annotations"], strict=True):
            for name in ("mask", "masks"):
                np.testing.assert_array_equal(actual[name].numpy(), expected[name], strict=True)


@pytest.mark.filterwarnings("ignore:CopyAndPaste received a `mask` target")
@pytest.mark.parametrize(("transform", "extra"), _mixing_cases())
def test_frames_given_only_some_targets_match_the_single_image_route(
    transform: Any,
    extra: dict[str, Any],
) -> None:
    keypoints = np.array([[2, 2]], dtype=np.float32)
    frames = [
        {},
        {"bboxes": np.zeros((0, 4), dtype=np.float32), "classes": []},
        {"masks": np.zeros((0, 24, 32), dtype=np.uint8)},
        {"keypoints": keypoints, "joints": ["only"], "mask": MASK},
    ]
    images = np.concatenate((FRAMES, FRAMES[:1]))

    result = A.Compose([transform()], frame_binding=["images", "frame_annotations"], seed=137, **_processors())(
        images=images.copy(),
        frame_annotations=frames,
        **extra,
    )

    for index, frame in enumerate(frames):
        processors = {
            name: params
            for name, params in _processors().items()
            if ("bboxes" if name == "bbox_params" else "keypoints") in frame
        }
        expected = A.Compose([transform()], seed=137, **processors)(image=images[index].copy(), **frame, **extra)
        np.testing.assert_array_equal(result["images"][index], expected["image"], strict=True)
        _assert_same(result["frame_annotations"][index], {key: expected[key] for key in frame}, f"frame {index}")
