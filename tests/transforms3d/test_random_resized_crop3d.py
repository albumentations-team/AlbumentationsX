"""Focused contracts for RandomResizedCrop3D."""

import json
import math
import random
from itertools import combinations
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import albumentations as A
import albumentations.augmentations.crops._sampling as sampling_module
from albumentations.augmentations.crops._sampling import sample_3d_crop_shape
from albumentations.core.transform_params import SampledParams


@pytest.mark.parametrize("sampling_method", ("standard", "uniform_scale"))
@pytest.mark.parametrize("ratio", (1.0, 4.0 / 3.0, None))
def test_random_resized_crop3d_resizes_all_geometric_targets(
    sampling_method: str,
    ratio: float | None,
) -> None:
    volume = np.random.default_rng(137).random((64, 128, 128, 1), dtype=np.float32)
    mask3d = np.arange(64 * 128 * 128, dtype=np.uint16).reshape(64, 128, 128)
    transform = A.Compose(
        [
            A.RandomResizedCrop3D(
                size=(32, 64, 64),
                ratio=ratio,
                sampling_method=sampling_method,
                p=1.0,
            ),
        ],
        strict=True,
        seed=137,
    )

    result = transform(volume=volume, mask3d=mask3d)

    assert result["volume"].shape == (32, 64, 64, 1)
    assert result["mask3d"].shape == (32, 64, 64)
    assert result["volume"].dtype == np.float32
    assert result["mask3d"].dtype == np.uint16


def test_random_resized_crop3d_resamples_only_values_inside_the_selected_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    volume = np.zeros((4, 4, 4, 1), dtype=np.float32)
    field = np.full((4, 4, 4, 3), 100.0, dtype=np.float32)
    field[1:3, 1:3, 1:3] = 1.0
    transform = A.RandomResizedCrop3D(size=(4, 4, 4), p=1.0)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"crop_coords": (1, 3, 1, 3, 1, 3)}),
    )

    result = A.Compose([transform], strict=True)(volume=volume, vector_field3d=field)

    assert result["vector_field3d"].shape == (4, 4, 4, 3)
    np.testing.assert_allclose(result["vector_field3d"], np.full((4, 4, 4, 3), 2.0, dtype=np.float32))


@pytest.mark.parametrize("sampling_method", ("standard", "uniform_scale"))
def test_random_resized_crop3d_samples_a_feasible_shape_without_retries(sampling_method: str) -> None:
    random = Mock()
    random.random.side_effect = (0.2, 0.3, 0.4, 0.5)

    crop_shape = sample_3d_crop_shape(
        depth=128,
        height=128,
        width=128,
        output_size=(32, 64, 64),
        scale=(0.2, 0.8),
        ratio=4.0 / 3.0,
        sampling_method=sampling_method,
        py_random=random,
    )

    assert crop_shape is not None
    assert random.random.call_count == 4


def test_random_resized_crop3d_ratio_none_uses_output_proportions() -> None:
    crop_shape = sample_3d_crop_shape(
        depth=64,
        height=128,
        width=128,
        output_size=(32, 64, 64),
        scale=(0.125, 0.125),
        ratio=None,
        sampling_method="standard",
        py_random=np.random.default_rng(137),
    )

    assert crop_shape == (32, 64, 64)


@pytest.mark.parametrize("sampling_method", ("standard", "uniform_scale"))
def test_random_resized_crop3d_numeric_ratio_respects_the_pre_rounding_policy(sampling_method: str) -> None:
    random = np.random.default_rng(137)
    for _ in range(100):
        crop_shape = sample_3d_crop_shape(
            depth=128,
            height=128,
            width=128,
            output_size=(32, 64, 64),
            scale=(0.2, 0.8),
            ratio=4.0 / 3.0,
            sampling_method=sampling_method,
            py_random=random,
        )
        assert crop_shape is not None
        assert max(crop_shape) / min(crop_shape) <= 4.0 / 3.0 + 1.0 / min(crop_shape)


@pytest.mark.parametrize(
    ("ratio", "error"),
    [((1.0, 1.0), TypeError), (0.5, ValueError), (float("inf"), ValueError), (float("nan"), ValueError)],
)
def test_random_resized_crop3d_rejects_invalid_ratio(ratio: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="ratio"):
        A.RandomResizedCrop3D(size=(32, 64, 64), ratio=ratio)  # type: ignore[arg-type]


def test_random_resized_crop3d_rejects_unknown_sampling_method() -> None:
    with pytest.raises(ValueError):
        A.RandomResizedCrop3D(size=(32, 64, 64), sampling_method="rejection")  # type: ignore[arg-type]


def test_random_resized_crop3d_center_fallback_is_used_for_an_empty_region() -> None:
    volume = np.zeros((32, 256, 256, 1), dtype=np.float32)
    transform = A.ReplayCompose([A.RandomResizedCrop3D(size=(32, 64, 64), p=1.0)], seed=137)

    result = transform(volume=volume)
    crop_coords = result["replay"]["transforms"][0]["params"]["params"]["crop_coords"]

    assert crop_coords == (0, 32, 106, 149, 106, 149)


def test_random_resized_crop3d_scales_xyz_keypoints_after_cropping() -> None:
    volume = np.zeros((64, 128, 128, 1), dtype=np.float32)
    keypoints = np.array([[48.0, 64.0, 32.0, 17.0]], dtype=np.float32)
    transform = A.ReplayCompose(
        [A.RandomResizedCrop3D(size=(16, 32, 32), scale=(0.125, 0.125), ratio=None, p=1.0)],
        keypoint_params=A.KeypointParams(coord_format="xyz", remove_invisible=False),
        seed=137,
    )

    result = transform(volume=volume, keypoints=keypoints)
    z_min, z_max, y_min, y_max, x_min, x_max = result["replay"]["transforms"][0]["params"]["params"]["crop_coords"]
    expected = keypoints.copy()
    expected[:, 0] = (keypoints[:, 0] - x_min + 0.5) * 32 / (x_max - x_min) - 0.5
    expected[:, 1] = (keypoints[:, 1] - y_min + 0.5) * 32 / (y_max - y_min) - 0.5
    expected[:, 2] = (keypoints[:, 2] - z_min + 0.5) * 16 / (z_max - z_min) - 0.5

    np.testing.assert_allclose(result["keypoints"], expected)


def test_random_resized_crop3d_replay_and_applied_config_contracts() -> None:
    volume = np.random.default_rng(137).random((64, 128, 128, 1), dtype=np.float32)
    mask3d = np.arange(64 * 128 * 128, dtype=np.uint16).reshape(64, 128, 128)
    keypoints = np.array([[64.0, 64.0, 32.0]], dtype=np.float32)
    replay_transform = A.ReplayCompose(
        [A.RandomResizedCrop3D(size=(32, 64, 64), p=1.0)],
        keypoint_params=A.KeypointParams(coord_format="xyz"),
        seed=137,
    )

    replay_result = replay_transform(volume=volume, mask3d=mask3d, keypoints=keypoints)
    replayed = A.ReplayCompose.replay(
        json.loads(json.dumps(replay_result["replay"], allow_nan=False)),
        volume=volume,
        mask3d=mask3d,
        keypoints=keypoints,
    )
    for target in ("volume", "mask3d", "keypoints"):
        np.testing.assert_array_equal(replayed[target], replay_result[target])

    pipeline = A.Compose(
        [A.RandomResizedCrop3D(size=(32, 64, 64), p=1.0)],
        save_applied_params=True,
        seed=137,
        strict=True,
    )
    applied_result = pipeline(volume=volume)
    _, applied_config = json.loads(json.dumps(applied_result["applied_transforms"], allow_nan=False))[0]
    assert applied_config["ratio"] == pytest.approx(4.0 / 3.0)
    assert applied_config["sampling_method"] == "standard"
    assert applied_config["scale"][0] == applied_config["scale"][1]
    assert math.isfinite(applied_config["scale"][0])

    reconstructed = A.Compose.from_applied_transforms(applied_result["applied_transforms"], strict=True)
    assert reconstructed(volume=volume)["volume"].shape == (32, 64, 64, 1)


def test_random_resized_crop3d_preserves_cpu_tensor_layout() -> None:
    volume = torch.arange(2 * 64 * 128 * 128, dtype=torch.float32).reshape(2, 64, 128, 128)
    transform = A.Compose([A.RandomResizedCrop3D(size=(32, 64, 64), p=1.0)], strict=True, seed=137)

    result = transform(volume=volume)["volume"]

    assert isinstance(result, torch.Tensor)
    assert result.shape == (2, 32, 64, 64)
    assert result.dtype == torch.float32


def _reference_ratio_polytope(depth: int, height: int, width: int, ratio: float) -> tuple[tuple, tuple[float, ...]]:
    """The original per-triple determinant check and solve, kept as an independent oracle."""
    log_ratio = math.log(ratio)
    lower_log = math.log(0.5)
    planes = (
        (0.0, -1.0, 0.0, log_ratio),
        (0.0, 1.0, 0.0, log_ratio),
        (0.0, 0.0, -1.0, log_ratio),
        (0.0, 0.0, 1.0, log_ratio),
        (0.0, 1.0, -1.0, log_ratio),
        (0.0, -1.0, 1.0, log_ratio),
        (1.0, -1.0, -1.0, 3.0 * math.log(height + 0.5)),
        (1.0, 2.0, -1.0, 3.0 * math.log(width + 0.5)),
        (-1.0, 1.0, -2.0, -3.0 * lower_log),
        (-1.0, 1.0, 1.0, -3.0 * lower_log),
        (-1.0, -2.0, 1.0, -3.0 * lower_log),
        (1.0, -1.0, 2.0, 3.0 * math.log(depth + 0.5)),
    )
    plane_array = np.asarray(planes, dtype=np.float64)
    breakpoints: set[float] = set()
    for indices in combinations(range(len(planes)), 3):
        matrix = plane_array[list(indices), :3]
        if abs(np.linalg.det(matrix)) <= 1e-12:
            continue
        point = np.linalg.solve(matrix, plane_array[list(indices), 3])
        if np.all(plane_array[:, :3] @ point <= plane_array[:, 3] + 1e-12):
            breakpoints.add(float(point[0]))
    return planes, tuple(sorted(breakpoints))


@pytest.mark.parametrize("ratio", [1.01, 1.2, 4.0 / 3.0, 2.0, 10.0])
def test_ratio_polytope_matches_the_per_triple_reference(ratio: float) -> None:
    for depth in (1, 2, 3, 8, 17, 32, 64, 200):
        for height in (1, 5, 32, 48, 300):
            for width in (1, 7, 64, 80, 257):
                sampling_module._ratio_polytope.cache_clear()
                assert sampling_module._ratio_polytope(depth, height, width, ratio) == _reference_ratio_polytope(
                    depth,
                    height,
                    width,
                    ratio,
                )


def test_ratio_polytope_checks_determinants_once_and_solves_in_one_batch(monkeypatch) -> None:
    sampling_module._ratio_polytope.cache_clear()
    determinants = 0
    solves = 0
    original_det = np.linalg.det
    original_solve = np.linalg.solve

    def counting_det(*args, **kwargs):
        nonlocal determinants
        determinants += 1
        return original_det(*args, **kwargs)

    def counting_solve(*args, **kwargs):
        nonlocal solves
        solves += 1
        return original_solve(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "det", counting_det)
    monkeypatch.setattr(np.linalg, "solve", counting_solve)

    sampling_module._ratio_polytope(48, 64, 80, 1.2)

    assert determinants == 0
    assert solves == 1
    assert len(sampling_module._NONSINGULAR_TRIPLES) == 128


def test_ratio_polytope_mixed_shapes_beyond_the_cache_bound_keep_the_seeded_draws() -> None:
    shapes = [(24 + index, 30 + index % 17, 40 + index % 23) for index in range(300)]

    def draws() -> list[tuple[int, int, int] | None]:
        return [
            sample_3d_crop_shape(*shape, (4, 48, 48), (0.2, 0.8), 1.2, "standard", random.Random(index))
            for index, shape in enumerate(shapes)
        ]

    sampling_module._ratio_polytope.cache_clear()
    cold = draws()
    warm = draws()

    assert cold == warm
    assert sampling_module._ratio_polytope.cache_info().currsize == 128


def _draw_standard(shape: tuple[int, int, int], seed: int) -> tuple[int, int, int] | None:
    return sample_3d_crop_shape(*shape, (4, 48, 48), (0.2, 0.8), 1.2, "standard", random.Random(seed))


@pytest.mark.parametrize("shape", [(32, 32, 32), (64, 64, 64), (48, 64, 80)])
def test_standard_3d_segments_cache_never_changes_seeded_draws(shape: tuple[int, int, int], monkeypatch) -> None:
    sampling_module._cached_standard_3d_segments.cache_clear()
    warm = [_draw_standard(shape, seed) for seed in range(30)]
    warm_again = [_draw_standard(shape, seed) for seed in range(30)]

    monkeypatch.setattr(
        sampling_module,
        "_cached_standard_3d_segments",
        lambda depth, height, width, ratio, lower, upper: sampling_module._standard_3d_segments(
            *sampling_module._ratio_polytope(depth, height, width, ratio),
            math.log(ratio),
            lower,
            upper,
        ),
    )
    uncached = [_draw_standard(shape, seed) for seed in range(30)]

    assert warm == uncached
    assert warm_again == uncached


def test_standard_3d_segments_cache_hits_repeated_shapes_and_stays_bounded() -> None:
    cached = sampling_module._cached_standard_3d_segments
    cached.cache_clear()

    for seed in range(5):
        _draw_standard((32, 32, 32), seed)
    info = cached.cache_info()
    assert (info.misses, info.hits) == (1, 4)

    for size in range(24, 24 + 3 * cached.cache_info().maxsize):
        sample_3d_crop_shape(size, 40, 50, (4, 48, 48), (0.2, 0.8), 1.2, "standard", random.Random(size))
    assert cached.cache_info().currsize <= cached.cache_info().maxsize == 128


def test_standard_3d_segments_cache_is_immutable_and_skipped_by_other_sampling_paths() -> None:
    cached = sampling_module._cached_standard_3d_segments
    cached.cache_clear()

    sample_3d_crop_shape(40, 50, 60, (4, 48, 48), (0.2, 0.8), 1.2, "uniform_scale", random.Random(1))
    sample_3d_crop_shape(40, 50, 60, (4, 48, 48), (0.2, 0.8), None, "standard", random.Random(1))
    sample_3d_crop_shape(8, 64, 64, (4, 48, 48), (0.2, 0.8), 1.2, "standard", random.Random(1))
    assert cached.cache_info().currsize == 0

    _draw_standard((40, 50, 60), 1)
    assert cached.cache_info().currsize == 1
    segments = cached(40, 50, 60, 1.2, *_cached_interval((40, 50, 60)))
    assert isinstance(segments, tuple)
    assert all(isinstance(segment, tuple) for segment in segments)


def _cached_interval(shape: tuple[int, int, int]) -> tuple[float, float]:
    _, critical_points = sampling_module._ratio_polytope(*shape, 1.2)
    volume = shape[0] * shape[1] * shape[2]
    lower = max(math.log(0.2 * volume), critical_points[0])
    upper = min(math.log(0.8 * volume), critical_points[-1])
    return lower, upper
