"""Grid shuffle keypoints follow the actual source pixels and voxels."""

import json
from itertools import product
from typing import Any, Literal

import numpy as np
import pytest
import torch

import albumentations as A
from albumentations.augmentations.geometric.functional import swap_tiles_on_keypoints
from albumentations.augmentations.transforms3d.functional import swap_tiles_on_keypoints_3d
from albumentations.core.transform_params import SampledParams

pytestmark = pytest.mark.filterwarnings("error:Some keypoints are not in any tile:RuntimeWarning")
_VISIBILITY = pytest.mark.parametrize("remove", [True, False], ids=["filtered", "unfiltered"])
_MISS = "Some keypoints are not in any tile"


@pytest.fixture(params=[2, 3], ids=["2d", "3d"])
def ndim(request: pytest.FixtureRequest) -> int:
    return request.param


def _shuffle(ndim: int, columns: int = 2) -> A.RandomGridShuffle | A.GridShuffle3D:
    if ndim == 3:
        return A.GridShuffle3D(grid_zyx=(1, 1, columns), p=1)
    return A.RandomGridShuffle(grid=(1, columns), p=1)


def _fixed(monkeypatch: pytest.MonkeyPatch, op: A.BasicTransform, tiles: np.ndarray, mapping: list[int]) -> None:
    monkeypatch.setattr(
        op,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"tiles": tiles, "mapping": mapping}),
    )


def _params(ndim: int, remove: bool = True) -> A.KeypointParams:
    return A.KeypointParams("xy" if ndim == 2 else "xyz", label_fields=["ids"], remove_invisible=remove)


def _target(ndim: int) -> str:
    return "image" if ndim == 2 else "volume"


def _rows(ndim: int, xs: list[float], other: int = 1) -> np.ndarray:
    rows = np.full((len(xs), ndim), other, np.float32)
    rows[:, 0] = xs
    return rows


def _tiles(shape: tuple[int, ...], cuts: list[int], axis: int = -1) -> np.ndarray:
    tiles = np.zeros((len(cuts) - 1, 2, len(shape)), dtype=np.int64)
    tiles[:, 1] = shape
    tiles[:, 0, axis] = cuts[:-1]
    tiles[:, 1, axis] = cuts[1:]
    return tiles.reshape(len(tiles), -1)


def _direct(points: np.ndarray, tiles: np.ndarray, mapping: list[int]) -> np.ndarray:
    original, partition, order = points.copy(), tiles.copy(), mapping.copy()
    move = swap_tiles_on_keypoints if tiles.shape[1] == 4 else swap_tiles_on_keypoints_3d
    result = move(points, tiles, mapping)
    np.testing.assert_array_equal(points, original)
    np.testing.assert_array_equal(tiles, partition)
    assert mapping == order
    assert result.shape == points.shape and result.dtype == points.dtype
    assert not np.shares_memory(result, points)
    return result


def _tagged_positions(source: np.ndarray, output: np.ndarray, centers: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Locate each known source tag in the output independently of the tile geometry."""
    tags = source[tuple(centers.T[::-1])]
    addresses = np.array([np.argwhere(output == tag).reshape(source.ndim) for tag in tags])
    return addresses[:, ::-1] + offsets


@_VISIBILITY
def test_grid_shuffle_issue_1273(ndim: int, remove: bool) -> None:
    image = np.zeros((4, 8), np.uint8)
    image[1, 4] = 255
    raster = image if ndim == 2 else np.stack([image, image])
    target = _target(ndim)
    pipeline = A.Compose([_shuffle(ndim)], keypoint_params=_params(ndim, remove), seed=2)
    result = pipeline(**{target: raster}, keypoints=_rows(ndim, [3.75, 4]), ids=[7, 8])

    np.testing.assert_array_equal(result[target], np.roll(raster, -4, axis=-1))
    np.testing.assert_array_equal(result[target][..., 1, 0], 255)
    assert result["ids"] == [7, 8]
    np.testing.assert_array_equal(result["keypoints"], _rows(ndim, [-0.25, 0]))


def _check_exchange(
    monkeypatch: pytest.MonkeyPatch,
    source: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
    centers: np.ndarray,
    offsets: np.ndarray,
    expected: np.ndarray,
    moved: np.ndarray,
    remove: bool,
) -> None:
    ndim = source.ndim
    target = _target(ndim)
    mask = "mask" if ndim == 2 else "mask3d"
    op = _shuffle(ndim)
    _fixed(monkeypatch, op, tiles, mapping)
    pipeline = A.Compose([op], keypoint_params=_params(ndim, remove), seed=137)
    points = (centers + offsets).astype(np.float32)
    labels = list(range(len(points)))
    result = pipeline(**{target: source.copy(), mask: source.copy()}, keypoints=points.copy(), ids=labels.copy())
    np.testing.assert_array_equal(result[target], moved)
    np.testing.assert_array_equal(result[mask], moved)
    np.testing.assert_array_equal(_tagged_positions(source, result[target], centers, offsets), expected)
    np.testing.assert_array_equal(result["keypoints"], expected)
    assert result["ids"] == labels
    np.testing.assert_array_equal(_direct(points, tiles, mapping), expected)


@_VISIBILITY
@pytest.mark.parametrize(
    ("ndim", "axis"), [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)], ids=["2d-x", "2d-y", "3d-x", "3d-y", "3d-z"]
)
def test_axis_exchange(monkeypatch: pytest.MonkeyPatch, ndim: int, axis: int, remove: bool) -> None:
    shape = [8, 5, 3][:ndim]
    shape[0], shape[axis] = shape[axis], shape[0]
    raster = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape[::-1])
    spatial = ndim - 1 - axis
    tiles = _tiles(raster.shape, [0, 4, 8], spatial).astype(np.int16)
    centers = np.ones((10, ndim), int)
    centers[:, axis] = [0, 0, 0, 3, 3, 4, 4, 4, 7, 7]
    offsets = np.zeros_like(centers, dtype=np.float32)
    offsets[:, axis] = [-0.5, -0.25, 0, 0, 0.25, -0.5, -0.25, 0, 0, 0.5]
    expected = np.ones_like(offsets)
    expected[:, axis] = [3.5, 3.75, 4, 7, 7.25, -0.5, -0.25, 0, 3, 3.5]
    _check_exchange(monkeypatch, raster, tiles, [1, 0], centers, offsets, expected, np.roll(raster, 4, spatial), remove)


@_VISIBILITY
def test_three_cycle(monkeypatch: pytest.MonkeyPatch, ndim: int, remove: bool) -> None:
    shape = (2,) * (ndim - 1) + (9,)
    raster = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    tiles = _tiles(shape, [0, 3, 6, 9])
    centers = _rows(ndim, [0, 3, 6]).astype(int)
    offsets = _rows(ndim, [0.25, -0.25, -0.25], other=0)
    expected = _rows(ndim, [3.25, 5.75, -0.25] if ndim == 2 else [6.25, -0.25, 2.75])
    moved = np.roll(raster, 3 if ndim == 2 else -3, axis=-1)
    _check_exchange(monkeypatch, raster, tiles, [1, 2, 0], centers, offsets, expected, moved, remove)


def test_intersecting_seams(monkeypatch: pytest.MonkeyPatch, ndim: int) -> None:
    source = np.arange(4**ndim, dtype=np.uint8).reshape((4,) * ndim)
    starts = np.array(list(product([0, 2], repeat=ndim)))
    tiles = np.hstack((starts, starts + 2))
    centers = np.full((2, ndim), 2)
    centers[1, 0] = 1
    offsets = np.full((2, ndim), -0.25)
    offsets[1, 0] = 0.25
    expected = np.full((2, ndim), -0.25)
    expected[1, 0] = 3.25
    moved = np.roll(source, 2, axis=tuple(range(ndim)))
    _check_exchange(
        monkeypatch, source, tiles, list(reversed(range(len(tiles)))), centers, offsets, expected, moved, True
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_representable_neighbors(ndim: int, dtype: type[np.floating]) -> None:
    seam, last = dtype(0.5), dtype(1.5)
    before, after = np.nextafter(seam, dtype(-1)), np.nextafter(seam, dtype(1))
    inside = np.nextafter(last, dtype(1))
    points = np.zeros((6, ndim), dtype=dtype)
    points[:, 0] = [before, seam, after, inside, last, 0]
    tiles = _tiles((1,) * (ndim - 1) + (2,), [0, 1, 2]).astype(np.int16)
    expected = points.copy()
    expected[:, 0] += [1, -1, -1, -1, -1, 1]
    np.testing.assert_array_equal(_direct(points, tiles, [1, 0]), expected)
    points[:2, 0] = [np.nextafter(-seam, dtype(-1)), np.nextafter(last, dtype(2))]
    expected[:2] = points[:2]
    with pytest.warns(RuntimeWarning, match=_MISS) as warnings:
        result = _direct(points, tiles, [1, 0])
    assert len(warnings) == 1
    np.testing.assert_array_equal(result, expected)


def test_empty_and_uneven_cells(ndim: int) -> None:
    shape = (1,) * (ndim - 1) + (7,)
    tiles = _tiles(shape, [0, 0, 2, 5, 7, 7])
    points = _rows(ndim, [-0.5, 1.5, 4.5, 6.5], other=0)
    expected = _rows(ndim, [4.5, 1.5, -0.5, 1.5], other=0)
    np.testing.assert_array_equal(_direct(points, tiles, [4, 3, 2, 1, 0]), expected)
    np.testing.assert_array_equal(_direct(points, tiles[[3, 1, 0, 4, 2]], [1, 0, 3, 2, 4]), expected)
    np.testing.assert_array_equal(_direct(points, _tiles(shape, [0, 7]), [0]), points)


@pytest.mark.parametrize(("stop", "dtype"), [(32767, np.int16), (32768, np.int32)])
def test_wide_frame_end(ndim: int, stop: int, dtype: type[np.integer]) -> None:
    tiles = _tiles((1,) * (ndim - 1) + (stop,), [0, 1, stop - 1, stop]).astype(dtype)
    points = _rows(ndim, [-0.5, stop - 0.5], other=0)
    expected = _rows(ndim, [stop - 1.5, 0.5], other=0)
    np.testing.assert_array_equal(_direct(points, tiles, [2, 1, 0]), expected)


def test_inexact_int64_cut_and_reverse_offset(ndim: int) -> None:
    cut = 2**53 + 1
    tiles = _tiles((1,) * (ndim - 1) + (2 * cut,), [0, cut, 2 * cut])
    points = np.zeros((4, ndim), dtype=np.float64)
    points[:, 0] = [cut - 1, cut + 1, 0.25, -0.25]
    expected = points.copy()
    # Round only after the translation. The two fractions land on opposite sides of the midpoint.
    expected[:, 0] = [2 * cut - 1, 1, cut + 1, cut - 1]
    np.testing.assert_array_equal(_direct(points, tiles, [1, 0]), expected)


@pytest.mark.parametrize("errors", ["warn", "raise"])
@pytest.mark.parametrize("tile_dtype", [np.int8, np.int16])
def test_unmatched_half_extremes(ndim: int, errors: Literal["warn", "raise"], tile_dtype: type[np.integer]) -> None:
    tiles = _tiles((1,) * (ndim - 1) + (64,), [0, 32, 64]).astype(tile_dtype)
    points = np.zeros((4, ndim + 1), dtype=np.float16)
    points[:, 0] = [31.75, 32, 65504, -65504]
    points[:, -1] = [7, 8, 9, 10]
    expected = points.copy()
    expected[:2, 0] = [-0.25, 0]
    with np.errstate(over=errors, invalid=errors):
        with pytest.warns(RuntimeWarning, match=_MISS) as warnings:
            result = _direct(points, tiles, [1, 0])
        assert len(warnings) == 1
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(_direct(points[:2], tiles, [1, 0]), expected[:2])


@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
@pytest.mark.parametrize("swap", [True, False], ids=["swap", "identity"])
def test_exact_integer_centers(ndim: int, dtype: type[np.integer], swap: bool) -> None:
    cut = 2**53 + 1
    tiles = _tiles((1,) * (ndim - 1) + (2 * cut,), [0, cut, 2 * cut]).astype(dtype)
    points = np.zeros((3, ndim), dtype=dtype)
    points[:, 0] = [0, cut, cut + 1]
    expected = points.copy()
    if swap:
        expected[:, 0] = [cut, 0, 1]
    np.testing.assert_array_equal(_direct(points, tiles, [1, 0] if swap else [0, 1]), expected)


@pytest.mark.parametrize(
    ("dtype", "tile_dtype", "cut", "delta", "expected_x"),
    [
        (np.float16, np.int16, 2049, 2**-14, (2048, 2048, 2050)),
        (np.float16, np.int16, 4102, 2**-14, (4100, 4104, 4104)),
        (np.float32, np.int32, 2**24 + 1, 2**-30, (2**24, 2**24, 2**24 + 2)),
    ],
)
def test_fraction_breaks_tile_offset_tie(
    ndim: int,
    dtype: type[np.floating],
    tile_dtype: type[np.integer],
    cut: int,
    delta: float,
    expected_x: tuple[int, ...],
) -> None:
    tiles = _tiles((1,) * (ndim - 1) + (2 * cut,), [0, cut, 2 * cut]).astype(tile_dtype)
    points = np.zeros((3, ndim), dtype=dtype)
    points[:, 0] = [-delta, 0, delta]
    expected = points.copy()
    # The exact midpoint rounds to even. Either nonzero fraction breaks the tie.
    expected[:, 0] = expected_x
    np.testing.assert_array_equal(_direct(points, tiles, [1, 0]), expected)


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_wide_offset_rounds_once(ndim: int, delta: int) -> None:
    cut = 2**53 + delta
    tiles = _tiles((1,) * (ndim - 1) + (2 * cut,), [0, cut, 2 * cut])
    points = np.zeros((1, ndim), dtype=np.float32)
    points[0, 0] = 2**29
    expected = points.copy()
    # Adjacent float32 centers here are 2**30 apart. The exact midpoint rounds down.
    expected[0, 0] = 2**53 + 2**30 if delta > 0 else 2**53
    np.testing.assert_array_equal(_direct(points, tiles, [1, 0]), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_strided_rows_and_metadata(ndim: int, dtype: type[np.number]) -> None:
    points = np.zeros((4, 16), dtype=dtype)[:, ::2]
    points[:, 0] = [4, 4, 0, 3] if dtype == np.int32 else [3.75, 3.75, -0.25, 3]
    points[:, ndim:] = np.arange(4 * (8 - ndim)).reshape(4, -1)
    points.setflags(write=False)
    tiles = _tiles((1,) * (ndim - 1) + (8,), [0, 4, 8]).astype(np.int16)
    expected = points.copy()
    expected[:, 0] += [-4, -4, 4, 4]
    np.testing.assert_array_equal(_direct(points, tiles, [1, 0]), expected)
    _direct(points[:0], tiles, [1, 0])


def test_unmatched_and_empty_rows(ndim: int) -> None:
    raster = np.arange(8 * 2 ** (ndim - 1), dtype=np.uint8).reshape((2,) * (ndim - 1) + (8,))
    target = _target(ndim)
    tiles = _tiles(raster.shape, [0, 4, 8])
    rows = _rows(ndim, [-0.75, 3.75, 7.75])
    expected = _rows(ndim, [-0.75, -0.25, 7.75])
    with pytest.warns(RuntimeWarning, match=_MISS) as warnings:
        np.testing.assert_array_equal(_direct(rows, tiles, [1, 0]), expected)
    assert len(warnings) == 1

    leaf = _shuffle(ndim)
    internal = np.pad(rows, ((0, 0), (0, 5 - ndim)))
    internal[:, 4] = 1
    for data in (internal[:0], internal):
        leaf.set_random_seed(2)
        if data.size:
            with pytest.warns(RuntimeWarning, match=_MISS) as warnings:
                result = leaf(**{target: raster[..., None]}, keypoints=data.copy())
            assert len(warnings) == 1
        else:
            result = leaf(**{target: raster[..., None]}, keypoints=data.copy())
        np.testing.assert_array_equal(result[target], np.roll(raster, 4, axis=-1)[..., None])
        np.testing.assert_array_equal(result["keypoints"][:, :ndim], expected[: len(data)])
        np.testing.assert_array_equal(result["keypoints"][:, ndim:], data[:, ndim:])

    pipeline = A.Compose([_shuffle(ndim)], keypoint_params=_params(ndim, remove=False), seed=2)
    with pytest.warns(RuntimeWarning, match=_MISS) as warnings:
        result = pipeline(**{target: raster}, keypoints=rows, ids=[1, 7, 1])
    assert len(warnings) == 1
    np.testing.assert_array_equal(result["keypoints"], expected)
    assert result["ids"] == [1, 7, 1]
    empty = pipeline(**{target: raster}, keypoints=rows[:0], ids=[])
    assert empty["keypoints"].shape == (0, ndim)
    assert empty["ids"] == []


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_invalid_xy_does_not_consume_draw(ndim: int, axis: int, strict: bool) -> None:
    def pipeline() -> A.Compose:
        return A.Compose([_shuffle(ndim)], keypoint_params=_params(ndim), strict=strict, seed=2)

    raster = np.arange(32, dtype=np.uint8).reshape((2,) * (ndim - 2) + (-1, 8))
    data = {_target(ndim): raster, "ids": [7, 8]}
    invalid = _rows(ndim, [1, 1])
    invalid[:, axis] = [-0.75, 7.75]
    retry = pipeline()
    with pytest.raises(ValueError, match=r"Expected [xy] for keypoint"):
        retry(**data, keypoints=invalid)
    result = retry(**data, keypoints=_rows(ndim, [3.75, 4]))
    fresh = pipeline()(**data, keypoints=_rows(ndim, [3.75, 4]))
    for key in (*data, "keypoints"):
        np.testing.assert_array_equal(result[key], fresh[key])
    np.testing.assert_array_equal(result["keypoints"], _rows(ndim, [-0.25, 0]))


def test_oversplit_grid(ndim: int) -> None:
    with pytest.raises(ValueError, match=r"greater than|positive|>= 1|at least 1"):
        _shuffle(ndim, 0)
    source = np.array([13, 79], np.uint8).reshape((1,) * (ndim - 1) + (2,))
    pipeline = A.Compose([_shuffle(ndim, 3)], keypoint_params=_params(ndim), seed=137)
    centers = _rows(ndim, [0, 1, 1], other=0).astype(int)
    offsets = _rows(ndim, [-0.5, -0.25, 0.5], other=0)
    result = pipeline(**{_target(ndim): source.copy()}, keypoints=centers + offsets, ids=[7, 7, 9])
    np.testing.assert_array_equal(np.sort(result[_target(ndim)].ravel()), [13, 79])
    np.testing.assert_array_equal(
        result["keypoints"], _tagged_positions(source, result[_target(ndim)], centers, offsets)
    )
    assert result["ids"] == [7, 7, 9]


@_VISIBILITY
def test_seeded_replay(ndim: int, remove: bool) -> None:
    shape = (2,) * (ndim - 1) + (8,)
    raster = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    target, mask = _target(ndim), "mask" if ndim == 2 else "mask3d"
    centers = _rows(ndim, [4, 4, 0]).astype(int)
    offsets = _rows(ndim, [-0.25, 0, 0.25], other=0)

    def inputs() -> dict[str, Any]:
        return {target: raster.copy(), mask: raster.copy(), "keypoints": centers + offsets, "ids": [7, 8, 7]}

    left, right = (A.ReplayCompose([_shuffle(ndim)], keypoint_params=_params(ndim, remove), seed=2) for _ in range(2))
    for _ in range(2):
        data = inputs()
        result, peer = left(**data), right(**inputs())
        stored = json.loads(json.dumps(A.ReplayCompose.to_json_ready(result["replay"])))
        replayed = A.ReplayCompose.replay(stored, **inputs())
        for key in ("tiles", "mapping"):
            np.testing.assert_array_equal(
                result["replay"]["transforms"][0]["params"]["params"][key],
                peer["replay"]["transforms"][0]["params"]["params"][key],
            )
        np.testing.assert_array_equal(result[target], result[mask])
        np.testing.assert_array_equal(result["keypoints"], _tagged_positions(raster, result[target], centers, offsets))
        assert result["ids"] == [7, 8, 7]
        for key, original in inputs().items():
            np.testing.assert_array_equal(data[key], original)
            np.testing.assert_array_equal(result[key], peer[key])
            np.testing.assert_array_equal(result[key], replayed[key])


def test_tensor_and_collection(ndim: int) -> None:
    shape = (2,) * (ndim - 1) + (8,)
    source = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    target = _target(ndim)
    points = _rows(ndim, [3.75, 4])

    def apply(key: str, raster: Any, rows: Any) -> dict[str, Any]:
        pipeline = A.Compose([_shuffle(ndim)], keypoint_params=_params(ndim), seed=2)
        return pipeline(**{key: raster}, keypoints=rows, ids=[7, 8])

    reference = apply(target, source, points)
    tensor = apply(target, torch.tensor(source[None]), torch.tensor(points))
    batch = np.stack([source, source + 100])
    collection = apply(target + "s", batch, points)
    np.testing.assert_array_equal(reference[target], np.roll(source, 4, axis=-1))
    np.testing.assert_array_equal(reference["keypoints"], _rows(ndim, [-0.25, 0]))
    torch.testing.assert_close(tensor[target], torch.tensor(reference[target][None]))
    torch.testing.assert_close(tensor["keypoints"], torch.tensor(reference["keypoints"]))
    np.testing.assert_array_equal(collection[target + "s"], np.roll(batch, 4, axis=-1))
    np.testing.assert_array_equal(collection["keypoints"], reference["keypoints"])
    assert tensor["ids"] == collection["ids"] == [7, 8]


class _DelegatingShuffle(A.RandomGridShuffle):
    def apply_to_keypoints(
        self, keypoints: np.ndarray, tiles: np.ndarray, mapping: list[int], **params: Any
    ) -> np.ndarray:
        return super().apply_to_keypoints(keypoints, tiles, mapping, **params)


class _DelegatingShuffle3D(A.GridShuffle3D):
    def apply_to_keypoints(
        self, keypoints: np.ndarray, tiles: np.ndarray, mapping: list[int], **params: Any
    ) -> np.ndarray:
        return super().apply_to_keypoints(keypoints, tiles, mapping, **params)


@pytest.mark.parametrize("with_primary", [True, False], ids=["primary", "alias-only"])
def test_nested_aliases(monkeypatch: pytest.MonkeyPatch, ndim: int, with_primary: bool) -> None:
    op = _DelegatingShuffle(grid=(1, 2), p=1) if ndim == 2 else _DelegatingShuffle3D(grid_zyx=(1, 1, 2), p=1)
    source = np.arange(32, dtype=np.uint8).reshape((2,) * (ndim - 2) + (-1, 8))
    inputs = {_target(ndim): source}
    fmt = "xy" if ndim == 2 else "xyz"
    _fixed(monkeypatch, op, _tiles(source.shape, [0, 4, 8]), [1, 0])
    nested = A.Compose(
        [A.Compose([op])],
        keypoint_params=A.KeypointParams(fmt),
        additional_targets={"other": "keypoints"},
        seed=137,
    )
    points = _rows(ndim, [3.75, 4])
    data = {"keypoints": points} if with_primary else {}
    result = nested(**inputs, other=points[::-1], **data)
    single = A.Compose([_shuffle(ndim)], keypoint_params=A.KeypointParams(fmt), seed=2)
    expected = single(**inputs, keypoints=points)["keypoints"]
    np.testing.assert_array_equal(expected, _rows(ndim, [-0.25, 0]))
    np.testing.assert_array_equal(result["other"], expected[::-1])
    if with_primary:
        np.testing.assert_array_equal(result["keypoints"], expected)


def test_3d_missing_depth_and_empty_partition() -> None:
    volume = np.arange(64, dtype=np.uint8).reshape(2, 4, 8)
    points = _rows(3, [4, 3.75, 4])
    points[:, 2] = [-0.75, 1, 1.75]
    with pytest.warns(RuntimeWarning, match=_MISS) as warnings:
        output = _direct(points, np.empty((0, 6), np.int16), [])
    assert len(warnings) == 1
    np.testing.assert_array_equal(output, points)
    for remove in (True, False):
        pipeline = A.Compose([_shuffle(3)], keypoint_params=_params(3, remove), seed=2)
        with pytest.warns(RuntimeWarning, match=_MISS) as warnings:
            result = pipeline(volume=volume.copy(), keypoints=points.copy(), ids=[6, 7, 8])
        assert len(warnings) == 1
        np.testing.assert_array_equal(result["volume"], np.roll(volume, 4, axis=-1))
        expected = points.copy()
        expected[1, 0] = -0.25
        np.testing.assert_array_equal(result["keypoints"], expected[1:2] if remove else expected)
        assert result["ids"] == ([7] if remove else [6, 7, 8])


def test_2d_shuffle_preserves_depth() -> None:
    volume = np.arange(64, dtype=np.uint8).reshape(2, 4, 8)
    pipeline = A.Compose([_shuffle(2)], keypoint_params=_params(3), seed=2)
    result = pipeline(volume=volume, keypoints=np.array([[3.75, 1, 0.75], [4, 1, 1]]), ids=[7, 8])
    np.testing.assert_array_equal(result["volume"], np.roll(volume, 4, axis=-1))
    np.testing.assert_array_equal(result["keypoints"], [[-0.25, 1, 0.75], [0, 1, 1]])
    assert result["ids"] == [7, 8]


@pytest.mark.parametrize("bind_mask", [False, True])
def test_2d_instance_binding(bind_mask: bool) -> None:
    source = np.zeros((4, 8), np.uint8)
    source[1:3, 4:6] = 1
    binding = ["bboxes", "keypoints"]
    instance = {
        "bbox": np.array([4, 1, 6, 3], np.float32),
        "bbox_labels": {"classes": "object"},
        "keypoints": _rows(2, [3.75, 4]),
        "keypoint_labels": {"ids": [7, 8]},
    }
    if bind_mask:
        binding.append("masks")
        instance["mask"] = source.copy()
    pipeline = A.Compose(
        [_shuffle(2)],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["classes"]),
        keypoint_params=_params(2),
        instance_binding=binding,
        seed=2,
    )
    result = pipeline(image=source.copy(), instances=[instance])
    (moved,) = result["instances"]
    np.testing.assert_allclose(moved["bbox"], [0, 1, 2, 3])
    assert moved["bbox_labels"]["classes"] == "object"
    np.testing.assert_array_equal(moved["keypoints"], _rows(2, [-0.25, 0]))
    np.testing.assert_array_equal(moved["keypoint_labels"]["ids"], [7, 8])
    if bind_mask:
        np.testing.assert_array_equal(moved["mask"], np.roll(source, 4, axis=-1))
