import json

import numpy as np
import pytest
import torch

import albumentations as A


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_coarse_shuffle_keeps_independent_channel_histograms_and_batch_alignment(dtype, as_tensor):
    channel = np.arange(2 * 4 * 6, dtype=dtype).reshape(2, 4, 6)
    if dtype != np.uint8:
        channel /= 64
    volume = np.stack([channel, channel], axis=-1)
    source = np.stack([volume, volume])
    original = source.copy()
    volumes = torch.from_numpy(source).movedim(-1, 1) if as_tensor else source
    transform = A.CoarseShuffle3D(
        patch_size=(2, 2, 2), num_patches=2, starts=((0, 0, 1), (0, 2, 3)), shuffle_seed=137, p=1
    )
    result = A.Compose([transform])(volumes=volumes)["volumes"]
    actual = result.movedim(1, -1).numpy() if as_tensor else result
    expected = source.copy()
    rng = np.random.default_rng(137)
    for y, x in [(0, 1), (2, 3)]:
        for c in range(2):
            region = source[0, :, y : y + 2, x : x + 2, c]
            expected[:, :, y : y + 2, x : x + 2, c] = rng.permutation(region.ravel()).reshape(2, 2, 2)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(source, original)
    assert actual.dtype == dtype


def test_coarse_shuffle_caps_count_and_replays_a_single_slice():
    volume = np.arange(24, dtype=np.float32).reshape(1, 4, 6) / 24
    pipeline = A.Compose(
        [A.CoarseShuffle3D(patch_size=(1, 2, 3), num_patches=100, p=1)],
        seed=137,
        save_applied_params=True,
    )
    result = pipeline(volume=volume, mask3d=volume.copy())
    records = json.loads(json.dumps(result["applied_transforms"]))
    assert len(records[0][1]["starts"]) == 4
    assert not np.array_equal(result["volume"], volume)
    for _, y, x in records[0][1]["starts"]:
        region = np.s_[:, y : y + 2, x : x + 3]
        np.testing.assert_array_equal(np.sort(result["volume"][region], axis=None), volume[region].ravel())
    np.testing.assert_array_equal(result["mask3d"], volume)
    replay = A.Compose.from_applied_transforms(records)
    np.testing.assert_array_equal(replay(volume=volume)["volume"], result["volume"])


@pytest.mark.parametrize("starts", [None, ((0, 0, 0),)])
def test_coarse_shuffle_no_fit_keeps_identity_on_larger_replay(starts):
    volume = np.arange(12, dtype=np.uint8).reshape(1, 3, 4)
    pipeline = A.Compose(
        [A.CoarseShuffle3D(patch_size=(2, 2, 2), starts=starts, p=1)],
        save_applied_params=True,
    )
    result = pipeline(volume=volume)
    np.testing.assert_array_equal(result["volume"], volume)
    larger = np.tile(volume, (3, 1, 1))
    replay = A.Compose.from_applied_transforms(result["applied_transforms"])
    np.testing.assert_array_equal(replay(volume=larger)["volume"], larger)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_size": (1, 0, 1)},
        {"num_patches": -1},
        {"shuffle_seed": -1},
        {"starts": ((0, 0, 0), (0, 1, 1)), "num_patches": 2},
        {"patch_size": (2, 2, 2), "starts": ((1, 1, 1), (2, 2, 2)), "num_patches": 2},
        {"starts": ((0, 0, 0), (0, 0, 0)), "num_patches": 2},
        {"starts": ((-1, 0, 0),)},
        {"starts": ((0, 0, 0),), "num_patches": 2},
    ],
)
def test_coarse_shuffle_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        A.CoarseShuffle3D(**kwargs)


def test_coarse_shuffle_reconstructs_a_large_grid_record():
    starts = [(0, y, x) for y in range(128) for x in range(0, 512, 2)]
    replay = A.Compose.from_applied_transforms(
        [
            (
                "CoarseShuffle3D",
                {"patch_size": (1, 1, 2), "starts": starts, "num_patches": len(starts), "shuffle_seed": 137},
            )
        ],
    )
    assert replay.transforms[0].starts == tuple(starts)


def test_coarse_shuffle_accepts_touching_cuboids_on_different_offsets():
    starts = ((0, 1, 1), (0, 3, 2))
    transform = A.CoarseShuffle3D(patch_size=(1, 2, 2), num_patches=2, starts=starts)
    assert transform.starts == starts
