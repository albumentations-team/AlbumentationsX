"""Free keypoints must follow the pixels erased by 2D Dropout."""

import numpy as np
import pytest

import albumentations as A


def _params(remove: bool) -> A.KeypointParams:
    return A.KeypointParams(coord_format="xy", label_fields=["ids"], remove_invisible=remove)


def _assert_rows(out: dict, points: np.ndarray, ids: np.ndarray, rows: np.ndarray) -> None:
    np.testing.assert_array_equal(out["ids"], ids[rows])
    np.testing.assert_array_equal(out["keypoints"], points[rows])


@pytest.mark.parametrize("guided", [False, True], ids=["mask", "guided"])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("remove", [False, True])
@pytest.mark.parametrize("repeated", [False, True])
def test_dropout_visibility_one_pixel(guided: bool, transpose: bool, remove: bool, repeated: bool) -> None:
    image = np.full((8, 16), 255, dtype=np.uint8)
    mask = np.zeros_like(image)
    mask[1, 4] = 1
    xs = [3.75, 4, 4.75, 5] + ([4.75, 4.75] if repeated else [])
    points = np.array([(x, 1) for x in xs], dtype=np.float32)
    ids = np.array([7, 8, 7, 9, 7, 11] if repeated else [40, 41, 42, 43])
    if transpose:
        image, mask, points = image.T, mask.T, points[:, ::-1]
    leaf = (
        A.GuidedCoarseDropout(
            num_holes_range=(1, 1),
            hole_height_range=(0.5, 0.5),
            hole_width_range=(0.5, 0.5),
            fill=0,
            p=1,
        )
        if guided
        else A.MaskDropout(fill=0, p=1)
    )
    transform = A.Compose([leaf], keypoint_params=_params(remove), seed=137)
    support = {"dropout_region" if guided else "mask": mask.copy()}

    out = transform(image=image, keypoints=points, ids=ids, **support)

    np.testing.assert_array_equal(out["image"] == 0, mask == 1)
    _assert_rows(out, points, ids, np.arange(2 if remove else 0, len(ids)))


def _dropout(kind: str) -> A.BasicTransform:
    if kind == "mask":
        return A.MaskDropout(fill=0, p=1)
    if kind == "coarse":
        return A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(2, 2), hole_width_range=(3, 3), fill=0, p=1)
    return A.GridDropout(holes_number_xy=(2, 2), ratio=0.5, random_offset=False, fill=0, p=1)


@pytest.mark.parametrize("kind", ["mask", "coarse", "grid"])
@pytest.mark.parametrize("repeated", [False, True])
def test_dropout_visibility_resize(kind: str, repeated: bool) -> None:
    image = np.full((8, 32), 255, dtype=np.uint8)
    mask = np.zeros_like(image)
    mask[1, 8:10] = 1
    y, x = np.indices(image.shape)
    points = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    ids = np.arange(len(points))
    if repeated:
        points = np.tile(points, (2, 1))
        ids = np.tile(ids % 13, 2)
    resize = A.Compose([A.Resize(height=8, width=16, p=1)], keypoint_params=_params(False), seed=137)
    resized = resize(image=image, keypoints=points, ids=ids)["keypoints"]

    def apply(remove: bool) -> dict:
        transform = A.Compose(
            [A.Resize(height=8, width=16, p=1), _dropout(kind)], keypoint_params=_params(remove), seed=137
        )
        return transform(image=image.copy(), mask=mask.copy(), keypoints=points.copy(), ids=ids.copy())

    unfiltered = apply(False)
    _assert_rows(unfiltered, resized, ids, np.arange(len(ids)))
    out = apply(True)
    np.testing.assert_array_equal(out["image"], unfiltered["image"])
    np.testing.assert_array_equal(np.unique(out["image"]), [0, 255])
    visible = np.flatnonzero(np.repeat(out["image"], 2, axis=1))
    if repeated:
        visible = np.concatenate((visible, visible + image.size))
    else:
        hidden_kept = np.setdiff1d(out["ids"], visible)
        visible_lost = np.setdiff1d(visible, out["ids"])
        assert not (hidden_kept.size or visible_lost.size), (hidden_kept, visible_lost)
        if kind == "mask":
            np.testing.assert_array_equal(np.isin([40, 41, 42, 43], out["ids"]), [False, False, True, True])
    _assert_rows(out, resized, ids, visible)


def _one_cell(shift: tuple[int, int] = (4, 1), p: float = 1) -> A.GridDropout:
    return A.GridDropout(holes_number_xy=(1, 1), ratio=1 / 16, random_offset=False, shift_xy=shift, fill=0, p=p)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("width", [5, 6])
@pytest.mark.parametrize("first", [False, True])
def test_dropout_visibility_frame_edge(transpose: bool, width: int, first: bool) -> None:
    image = np.full((8, width), 255, dtype=np.uint8)
    x = 0 if first else 4
    shift = (1, x) if transpose else (x, 1)
    points = np.array([[-0.5, 1], [-0.25, 1], [0.5, 1]] if first else [[3, 1], [4, 1], [4.5, 1]], dtype=np.float32)
    ids = np.arange(len(points))
    erased = np.zeros_like(image, dtype=bool)
    erased[1, x] = True
    if transpose:
        image, erased, points = image.T, erased.T, points[:, ::-1]
    transform = A.Compose([_one_cell(shift)], keypoint_params=_params(True), seed=137)

    out = transform(image=image, keypoints=points, ids=ids)

    np.testing.assert_array_equal(out["image"] == 0, erased)
    rows = [0] if width == 5 else [0, 2]
    if first:
        rows = [2]
    _assert_rows(out, points, ids, np.array(rows))


def test_dropout_visibility_singleton() -> None:
    leaf = A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(1, 1), hole_width_range=(1, 1), fill=0, p=1)
    transform = A.Compose([leaf], keypoint_params=_params(True), seed=137)
    points = np.array([[-0.5, -0.5], [0, 0], [0.5, 0.5]], dtype=np.float32)

    out = transform(image=np.full((1, 1), 255, np.uint8), keypoints=points, ids=np.arange(3))

    assert not out["image"].any()
    assert out["keypoints"].shape == (0, 2)
    assert len(out["ids"]) == 0


@pytest.mark.parametrize("kind", ["mask", "grid"])
@pytest.mark.parametrize("remove", [False, True])
@pytest.mark.parametrize("mode", ["apply", "skip", "empty"])
def test_dropout_visibility_policy(kind: str, remove: bool, mode: str) -> None:
    image = np.full((8, 16), 255, dtype=np.uint8)
    mask = np.zeros_like(image)
    if mode != "empty":
        mask[1, 4] = 1
    points = np.array([[3.75, 1], [4, 1], [4.75, 1], [5, 1]], dtype=np.float32)
    ids = np.array([7, 8, 7, 9])
    original = {"image": image, "mask": mask, "keypoints": points, "ids": ids}
    inputs = {k: v.copy() for k, v in original.items()}
    p = 0 if mode == "skip" else 1
    if kind == "mask":
        leaf = A.MaskDropout(fill=0, p=p)
    else:
        leaf = A.XYMasking(mask_x_length_range=(1, 1), p=1) if mode == "empty" else _one_cell(p=p)
    transform = A.ReplayCompose([leaf], keypoint_params=_params(remove), seed=137)

    out = transform(**inputs)
    fresh = {k: v.copy() for k, v in original.items()}
    replay = A.ReplayCompose.replay(out["replay"], **fresh)

    expected_image = image.copy()
    if mode == "apply":
        expected_image[1, 4] = 0
    expected_mask = np.zeros_like(mask) if kind == "mask" and mode == "apply" else mask
    rows = np.arange(2 if remove and mode == "apply" else 0, len(ids))
    for result in (out, replay):
        np.testing.assert_array_equal(result["image"], expected_image)
        _assert_rows(result, points, ids, rows)
        np.testing.assert_array_equal(result["mask"], expected_mask)
    for key, value in original.items():
        np.testing.assert_array_equal(inputs[key], value)
        np.testing.assert_array_equal(fresh[key], value)


@pytest.mark.parametrize("kind", ["mask", "grid"])
def test_dropout_visibility_additional_target_and_direct_call(kind: str) -> None:
    image = np.full((8, 16, 1), 255, dtype=np.uint8)
    mask = np.zeros_like(image)
    mask[1, 4] = 1
    points = np.array([[3.75, 1], [4.75, 1], [5, 1]], dtype=np.float32)

    def leaf() -> A.BasicTransform:
        return A.MaskDropout(fill=0, p=1) if kind == "mask" else _one_cell()

    transform = A.Compose(
        [leaf()],
        additional_targets={"other": "keypoints"},
        keypoint_params=A.KeypointParams(coord_format="xy"),
        seed=137,
    )
    standalone = A.Compose([leaf()], keypoint_params=A.KeypointParams(coord_format="xy"), seed=137)
    out = transform(image=image, mask=mask, keypoints=points, other=points[::-1])
    separate = standalone(image=image, mask=mask, keypoints=points[::-1])
    direct = leaf()(image=image, mask=mask, keypoints=points, invocation_seed=137)

    np.testing.assert_array_equal(out["other"], separate["keypoints"])
    np.testing.assert_array_equal(out["other"], points[[2, 1]])
    np.testing.assert_array_equal(out["keypoints"], points[1:])
    np.testing.assert_array_equal(direct["image"] == 0, mask == 1)
    np.testing.assert_array_equal(direct["keypoints"], points)


class _DelegatingGrid(A.GridDropout):
    def apply_to_keypoints(self, keypoints: np.ndarray, holes: np.ndarray, **params: object) -> np.ndarray:
        return super().apply_to_keypoints(keypoints, holes, **params)


def test_dropout_visibility_nested_delegation() -> None:
    leaf = _DelegatingGrid(holes_number_xy=(1, 1), ratio=1 / 16, random_offset=False, shift_xy=(4, 1), fill=0, p=1)
    transform = A.Compose([A.Compose([leaf])], keypoint_params=_params(True), seed=137)
    points = np.array([[3.75, 1], [4.5, 1], [3, 1]], dtype=np.float32)
    ids = np.array([10, 11, 12])

    out = transform(image=np.full((8, 5), 255, np.uint8), keypoints=points, ids=ids)

    np.testing.assert_array_equal(np.argwhere(out["image"] == 0), [[1, 4]])
    _assert_rows(out, points, ids, np.array([2]))


@pytest.mark.parametrize("with_mask", [False, True])
def test_dropout_visibility_binding(with_mask: bool) -> None:
    image = np.full((8, 6), 255, dtype=np.uint8)
    points = np.array([[4.25, 1], [4.75, 1]], dtype=np.float32)
    ids = np.array([7, 11])
    instance = {
        "bbox": np.array([0, 0, 6, 8], dtype=np.float32),
        "keypoints": points.copy(),
        "keypoint_labels": {"ids": ids.copy()},
    }
    binding = ["bboxes", "keypoints"]
    if with_mask:
        instance["mask"] = np.ones_like(image)
        binding.insert(0, "masks")
    transform = A.Compose(
        [_one_cell()],
        bbox_params=A.BboxParams(coord_format="pascal_voc", min_visibility=0),
        keypoint_params=_params(True),
        instance_binding=binding,
        seed=137,
    )
    bound = transform(image=image, instances=[instance])
    free = A.Compose([_one_cell()], keypoint_params=_params(True), seed=137)(image=image, keypoints=points, ids=ids)

    np.testing.assert_array_equal(bound["image"], free["image"])
    np.testing.assert_array_equal(np.argwhere(bound["image"] == 0), [[1, 4]])
    (survivor,) = bound["instances"]
    np.testing.assert_array_equal(survivor["keypoints"], points)
    np.testing.assert_array_equal(survivor["keypoint_labels"]["ids"], ids)
    _assert_rows(free, points, ids, np.array([1]))


def test_dropout_visibility_xy_masking() -> None:
    image = np.full((8, 16), 255, np.uint8)
    points = np.array([(x + offset, 1) for x in range(16) for offset in (-0.25, 0.25)], dtype=np.float32)
    ids = np.arange(len(points))
    leaf = A.XYMasking(num_masks_x_range=(1, 1), mask_x_length_range=(1, 1), fill=0, p=1)
    out = A.Compose([leaf], keypoint_params=_params(True), seed=137)(image=image, keypoints=points, ids=ids)

    (column,) = np.flatnonzero(np.all(out["image"] == 0, axis=0))
    _assert_rows(out, points, ids, ids[ids // 2 != column])
