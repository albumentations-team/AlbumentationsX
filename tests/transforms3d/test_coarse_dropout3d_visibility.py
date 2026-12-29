"""Visibility of XYZ landmarks in realized CoarseDropout3D cuboids."""

import json

import numpy as np
import pytest
import torch

import albumentations as A


def _dropout(
    fractions: tuple[float, float, float] = (0.25, 0.25, 0.25),
    *,
    fill_mask: float | None = None,
    p: float = 1,
) -> A.CoarseDropout3D:
    depth, height, width = fractions
    return A.CoarseDropout3D(
        num_holes_range=(1, 1),
        hole_depth_range=(depth, depth),
        hole_height_range=(height, height),
        hole_width_range=(width, width),
        fill=0,
        fill_mask=fill_mask,
        p=p,
    )


def _params(remove: bool) -> A.KeypointParams:
    return A.KeypointParams(coord_format="xyz", label_fields=["ids"], remove_invisible=remove)


def _lattice() -> dict[str, np.ndarray]:
    z, y, x = np.indices((16, 16, 16))
    return {
        "volume": np.ones((16, 16, 16, 1), dtype=np.uint8),
        "keypoints": np.stack((x, y, z), axis=-1).reshape(-1, 3).astype(np.float32),
        "ids": np.arange(4096),
    }


@pytest.mark.parametrize("remove", [True, False])
def test_dropout3d_visibility_resize_ids(remove: bool) -> None:
    inputs = _lattice()
    resize = A.Compose([A.Resize3D(size=(8, 8, 8))], keypoint_params=_params(remove), seed=137)
    resized = resize(**inputs)
    pipeline = A.Compose([A.Resize3D(size=(8, 8, 8)), _dropout()], keypoint_params=_params(remove), seed=137)
    result = pipeline(**inputs)
    volume = result["volume"]
    assert volume.shape == (8, 8, 8, 1)
    assert volume.dtype == np.uint8
    erased = np.argwhere(volume[..., 0] == 0)
    assert erased.shape == (8, 3)
    np.testing.assert_array_equal(np.ptp(erased, axis=0), [1, 1, 1])
    assert np.count_nonzero(volume == 1) == 504

    z, y, x = np.indices((16, 16, 16))
    visible = volume[z // 2, y // 2, x // 2, 0]
    expected = np.flatnonzero(visible) if remove else inputs["ids"]
    hidden = np.flatnonzero(visible == 0) if remove else np.empty(0, dtype=int)
    assert (len(expected), len(hidden)) == ((4032, 64) if remove else (4096, 0))
    kept = result["ids"]
    assert len(kept) == len(np.unique(kept))
    hidden_kept = np.setdiff1d(kept, expected)
    visible_lost = np.setdiff1d(expected, kept)
    assert not (hidden_kept.size or visible_lost.size), (
        f"expected {len(expected)}, returned {len(kept)}, hidden kept {hidden_kept.size}, visible lost {visible_lost.size}"
    )
    np.testing.assert_array_equal(kept, expected)
    np.testing.assert_array_equal(np.setdiff1d(inputs["ids"], kept), hidden)
    np.testing.assert_array_equal(result["keypoints"], resized["keypoints"][expected])


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
@pytest.mark.parametrize("remove", [True, False])
def test_dropout3d_visibility_axis(axis: int, remove: bool) -> None:
    shape = (3, 5, 7)
    length = shape[2 - axis]
    samples = [(i + delta, i) for i in range(length) for delta in (-0.25, 0, 0.25)]
    samples.extend((i - 0.5, i) for i in range(length))
    samples.append((length - 0.5, length - 1))
    positions, indices = zip(*samples, strict=True)
    points = np.ones((2 * len(samples), 4), dtype=np.float32)
    points[:, axis] = np.repeat(positions, 2)
    points[:, 3] = np.arange(len(points)) + 137
    labels = np.arange(len(points)) % 3
    fractions = [(0.125 if dim == 2 - axis else 1.0) for dim in range(3)]
    pipeline = A.Compose(
        [_dropout((fractions[0], fractions[1], fractions[2]))], keypoint_params=_params(remove), seed=137
    )
    result = pipeline(volume=np.ones((*shape, 1), dtype=np.uint8), keypoints=points.copy(), ids=labels.copy())
    line = np.moveaxis(result["volume"], 2 - axis, 0)[:, 1, 1, 0]
    assert np.count_nonzero(line == 0) == 1
    keep = line[np.repeat(indices, 2)] == 1 if remove else np.ones(len(points), dtype=bool)
    np.testing.assert_array_equal(result["keypoints"], points[keep])
    np.testing.assert_array_equal(result["ids"], labels[keep])


@pytest.mark.parametrize(
    ("shape", "xyz"),
    [
        ((3, 5, 7), []),
        ((3, 5, 7), [[6.5, 1, 1], [1, 4.5, 1], [1, 1, 2.5]]),
        ((1, 1, 1), [[-0.5] * 3, [0] * 3, [0.5] * 3]),
    ],
)
def test_dropout3d_visibility_full_cut(shape: tuple[int, int, int], xyz: list[list[float]]) -> None:
    points = np.array(xyz, dtype=np.float32).reshape(-1, 3)
    pipeline = A.Compose([_dropout((1, 1, 1))], keypoint_params=_params(True), seed=137)
    result = pipeline(volume=np.ones((*shape, 1), dtype=np.uint8), keypoints=points, ids=np.arange(len(points)))
    assert not result["volume"].any()
    assert result["keypoints"].shape == (0, 3)
    assert len(result["ids"]) == 0


def test_dropout3d_visibility_bypasses() -> None:
    volume = np.ones((3, 5, 7, 1), dtype=np.uint8)
    points = np.array([[1.25, 2, 1]], dtype=np.float32)
    skipped = A.Compose([_dropout((1, 1, 1), p=0)], keypoint_params=A.KeypointParams(coord_format="xyz"), seed=137)
    result = skipped(volume=volume, keypoints=points)
    np.testing.assert_array_equal(result["keypoints"], points)
    np.testing.assert_array_equal(result["volume"], volume)
    leaf = _dropout((1, 1, 1))(volume=volume, keypoints=points)
    assert not leaf["volume"].any()
    np.testing.assert_array_equal(leaf["keypoints"], points)
    assert volume.all()


def test_dropout3d_visibility_alias() -> None:
    volume = np.ones((3, 5, 7, 1), dtype=np.uint8)
    points = np.array([[x - 0.25, 2, 1] for x in range(7)], dtype=np.float32)
    other = points[::-1]
    pipeline = A.Compose(
        [_dropout((1, 1, 0.125))],
        keypoint_params=A.KeypointParams(coord_format="xyz"),
        additional_targets={"other": "keypoints"},
        seed=137,
    )
    standalone = A.Compose([_dropout((1, 1, 0.125))], keypoint_params=A.KeypointParams(coord_format="xyz"), seed=137)
    result = pipeline(volume=volume, keypoints=points, other=other)
    reference = standalone(volume=volume, keypoints=other)
    keep = result["volume"][1, 2, :, 0] == 1
    np.testing.assert_array_equal(result["keypoints"], points[keep])
    np.testing.assert_array_equal(result["other"], points[keep][::-1])
    np.testing.assert_array_equal(result["other"], reference["keypoints"])


def test_dropout3d_visibility_nested_subclass() -> None:
    class DelegatingDropout(A.CoarseDropout3D):
        def apply_to_keypoints(self, keypoints: np.ndarray, holes: np.ndarray, **params: object) -> np.ndarray:
            return super().apply_to_keypoints(keypoints, holes, **params)

    op = DelegatingDropout(hole_depth_range=(1, 1), hole_height_range=(1, 1), hole_width_range=(1, 1), p=1)
    pipeline = A.Compose([A.Compose([op])], keypoint_params=A.KeypointParams(coord_format="xyz"), seed=137)
    result = pipeline(volume=np.ones((3, 5, 7, 1), dtype=np.uint8), keypoints=np.array([[6.5, 1, 1]], np.float32))
    assert not result["volume"].any()
    assert result["keypoints"].shape == (0, 3)


def test_dropout3d_visibility_batch_and_tensor() -> None:
    pipeline = A.Compose([_dropout((1, 1, 1))], keypoint_params=A.KeypointParams(coord_format="xyz"), seed=137)
    volumes = np.ones((2, 3, 5, 7, 1), dtype=np.uint8)
    points = np.array([[6.5, 4.5, 2.5]], dtype=np.float32)
    batch = pipeline(volumes=volumes, keypoints=points.copy())
    np.testing.assert_array_equal(batch["volumes"], np.zeros_like(volumes), strict=True)
    assert batch["keypoints"].shape == (0, 3)
    assert volumes.all()

    tensor = torch.ones((1, 3, 5, 7), dtype=torch.uint8)
    landmarks = torch.from_numpy(points.copy())
    result = pipeline(volume=tensor, keypoints=landmarks)
    torch.testing.assert_close(result["volume"], torch.zeros_like(tensor))
    torch.testing.assert_close(result["keypoints"], torch.empty((0, 3), dtype=torch.float32))
    torch.testing.assert_close(tensor, torch.ones_like(tensor))
    torch.testing.assert_close(landmarks, torch.from_numpy(points))


@pytest.mark.parametrize("fill_mask", [None, 0])
def test_dropout3d_visibility_replay(fill_mask: float | None) -> None:
    pipelines = [
        A.ReplayCompose(
            [A.Resize3D(size=(8, 8, 8)), _dropout(fill_mask=fill_mask)], keypoint_params=_params(remove), seed=137
        )
        for remove in (True, False)
    ]
    inputs = _lattice()
    inputs["mask3d"] = np.ones((16, 16, 16), dtype=np.uint8)
    for _ in range(2):
        filtered, full = (pipeline(**inputs) for pipeline in pipelines)
        np.testing.assert_array_equal(filtered["volume"], full["volume"])
        np.testing.assert_array_equal(filtered["mask3d"], full["mask3d"])
        np.testing.assert_array_equal(filtered["mask3d"], 1 if fill_mask is None else full["volume"][..., 0])
        x, y, z = inputs["keypoints"].astype(int).T
        visible = full["volume"][z // 2, y // 2, x // 2, 0] == 1
        holes = []
        for result in (filtered, full):
            record = result["replay"]
            params = record["transforms"][-1]["params"]["params"]
            assert "volume_shape" not in params
            holes.append(params["holes"])
            restored = json.loads(json.dumps(A.ReplayCompose.to_json_ready(record)))
            replayed = A.ReplayCompose.replay(restored, **{name: array.copy() for name, array in inputs.items()})
            for name in inputs:
                np.testing.assert_array_equal(replayed[name], result[name])
        np.testing.assert_array_equal(*holes)
        np.testing.assert_array_equal(full["ids"], inputs["ids"])
        np.testing.assert_array_equal(filtered["ids"], full["ids"][visible])
        np.testing.assert_array_equal(filtered["keypoints"], full["keypoints"][visible])
    for name, original in _lattice().items():
        np.testing.assert_array_equal(inputs[name], original)
    assert inputs["mask3d"].all()


@pytest.mark.parametrize("source_shape", [(1, 1, 1), (3, 5, 7)])
def test_dropout3d_visibility_replay_outer_face(source_shape: tuple[int, int, int]) -> None:
    pipeline = A.ReplayCompose([_dropout((1, 1, 1))], keypoint_params=A.KeypointParams(coord_format="xyz"), seed=137)
    volume = np.ones((*source_shape, 1), dtype=np.uint8)
    points = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    result = pipeline(volume=volume, keypoints=points)
    record = json.loads(json.dumps(A.ReplayCompose.to_json_ready(result["replay"])))
    smaller = np.ones((1, 1, 1, 1), dtype=np.uint8)
    replayed = A.ReplayCompose.replay(record, volume=smaller, keypoints=points.copy())
    assert result["keypoints"].shape == replayed["keypoints"].shape == (0, 3)
    assert not replayed["volume"].any()


def test_dropout3d_visibility_replay_alias_only_on_larger_frame() -> None:
    pipeline = A.ReplayCompose(
        [_dropout((1, 1, 1))],
        keypoint_params=A.KeypointParams(coord_format="xyz"),
        additional_targets={"other": "keypoints"},
        seed=137,
    )
    points = np.array([[0.5, 0, 0], [0, 0, 0]], dtype=np.float32)
    result = pipeline(volume=np.ones((1, 1, 1, 1), dtype=np.uint8), other=points.copy())
    assert not result["volume"].any()
    assert result["other"].shape == (0, 3)

    # The same upper face becomes an interior seam when the second voxel exists.
    record = json.loads(json.dumps(A.ReplayCompose.to_json_ready(result["replay"])))
    replayed = A.ReplayCompose.replay(record, volume=np.ones((1, 1, 2, 1), dtype=np.uint8), other=points.copy())
    np.testing.assert_array_equal(replayed["volume"].ravel(), [0, 1])
    np.testing.assert_array_equal(replayed["other"], points[:1], strict=True)
