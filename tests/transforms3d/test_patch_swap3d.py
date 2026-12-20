import json

import numpy as np
import pytest
import torch

import albumentations as A


@pytest.mark.parametrize("as_tensor", [False, True])
def test_patch_swap_exchanges_all_channels_across_the_batch(as_tensor):
    source = np.arange(2 * 3 * 4 * 5 * 2, dtype=np.uint8).reshape(2, 3, 4, 5, 2)
    if not as_tensor:
        source = source[:, :, :, ::-1]
    original = source.copy()
    expected = source.copy()
    expected[:, :2, :2, 1:4] = source[:, 1:3, 2:4, 2:5]
    expected[:, 1:3, 2:4, 2:5] = source[:, :2, :2, 1:4]
    volumes = torch.from_numpy(source).movedim(-1, 1) if as_tensor else source
    masks = volumes[:, 0] if as_tensor else source[..., 0]
    transform = A.PatchSwap3D(patch_size=(2, 2, 3), starts=((0, 0, 1), (1, 2, 2)), p=1)
    result = A.Compose([transform])(volumes=volumes, masks3d=masks)
    actual = result["volumes"].movedim(1, -1).numpy() if as_tensor else result["volumes"]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(result["masks3d"], masks)
    np.testing.assert_array_equal(source, original)


@pytest.mark.parametrize("shape", [(1, 2, 6), (3, 4, 7, 2)])
def test_patch_swap_moves_exactly_two_disjoint_boxes_and_replays(shape):
    volume = np.linspace(0, 1, np.prod(shape), dtype=np.float32).reshape(shape)
    pipeline = A.Compose([A.PatchSwap3D(patch_size=(1, 2, 3), p=1)], seed=137, save_applied_params=True)
    for _ in range(12):
        result = pipeline(volume=volume)
        swapped = result["volume"]
        assert np.count_nonzero(volume != swapped) == 12 * (shape[-1] if volume.ndim == 4 else 1)
        np.testing.assert_array_equal(np.sort(swapped, axis=None), volume.ravel())
        replay = A.Compose.from_applied_transforms(json.loads(json.dumps(result["applied_transforms"])))
        np.testing.assert_array_equal(replay(volume=volume)["volume"], swapped)
        np.testing.assert_array_equal(replay(volume=swapped)["volume"], volume)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_size": (2, 1, 1)},
        {"patch_size": (1, 2, 3)},
        {"patch_size": (1, 1, 2), "starts": ((0, 0, 0), (0, 0, 3))},
    ],
)
def test_patch_swap_does_not_truncate_patches(kwargs):
    source = np.arange(12, dtype=np.uint8).reshape(1, 3, 4)
    pipeline = A.Compose([A.PatchSwap3D(**kwargs, p=1)], save_applied_params=True)
    result = pipeline(volume=source)
    np.testing.assert_array_equal(result["volume"], source)
    larger = np.arange(4 * 6 * 8, dtype=np.uint8).reshape(4, 6, 8)
    replay = A.Compose.from_applied_transforms(json.loads(json.dumps(result["applied_transforms"])))
    np.testing.assert_array_equal(replay(volume=larger)["volume"], larger)
    restored = A.from_dict(A.to_dict(replay))
    np.testing.assert_array_equal(restored(volume=larger)["volume"], larger)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_size": (1, 0, 3)},
        {"starts": ((0, 0, 0), (-1, 0, 0))},
        {"patch_size": (2, 3, 4), "starts": ((0, 0, 0), (1, 2, 3))},
    ],
)
def test_patch_swap_rejects_invalid_geometry(kwargs):
    with pytest.raises(ValueError):
        A.PatchSwap3D(**kwargs)


@pytest.mark.parametrize("starts", [None, ((0, 0, 0), (1, 0, 0))])
@pytest.mark.parametrize("other_depth", [1, 3])
def test_patch_swap_uses_the_common_extent_of_unaligned_volumes(starts, other_depth):
    volume = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    other = np.arange(other_depth * 4, dtype=np.uint8).reshape(other_depth, 2, 2)
    pipeline = A.Compose(
        [A.PatchSwap3D(patch_size=(1, 2, 2), starts=starts, p=1)],
        additional_targets={"other": "volume"},
        is_check_shapes=False,
        save_applied_params=True,
        seed=137,
    )
    result = pipeline(volume=volume, other=other)
    if other_depth == 1:
        np.testing.assert_array_equal(result["volume"], volume)
        np.testing.assert_array_equal(result["other"], other)
        assert result["applied_transforms"][0][1]["starts"] == "identity"
    else:
        np.testing.assert_array_equal(result["volume"], volume[::-1])
        np.testing.assert_array_equal(result["other"], other[[1, 0, 2]])


@pytest.mark.parametrize("smaller_target", ["volume", "other"])
def test_patch_swap_replay_skips_all_targets_if_one_no_longer_fits(smaller_target):
    source = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    pipeline = A.ReplayCompose(
        [A.PatchSwap3D(patch_size=(1, 2, 2), p=1)],
        additional_targets={"other": "volume"},
        is_check_shapes=False,
    )
    recorded = pipeline(volume=source, other=source.copy())
    np.testing.assert_array_equal(recorded["volume"], source[::-1])
    data = {"volume": source, "other": source.copy()}
    data[smaller_target] = source[:1]
    replayed = A.ReplayCompose.replay(recorded["replay"], **data)
    for name, original in data.items():
        np.testing.assert_array_equal(replayed[name], original)
