"""`images` frames receive the same augmentation as `image`, with annotations sampled once (#1322)."""

from typing import Any

import numpy as np
import pytest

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


@pytest.mark.parametrize("annotations", ["masks", "frame_annotations"])
@pytest.mark.parametrize(
    "transform", [lambda: A.Mosaic(p=1), lambda: A.CopyAndPaste(p=1)], ids=["mosaic", "copy_paste"]
)
def test_instance_adding_transforms_reject_frame_binding(transform: Any, annotations: str) -> None:
    with pytest.raises(ValueError, match="add instances"):
        A.Compose([A.OneOf([transform()])], frame_binding=["images", annotations])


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
