"""Independent mathematical references for vector-field geometry kernels."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture

import albumentations as A
from albumentations.augmentations.geometric._functional_vector_fields import (
    pull_map_from_matrix_2d,
    pull_map_from_matrix_3d,
    resample_field_2d,
    resample_field_3d,
    transform_vector_components_2d,
    transform_vector_components_3d,
    warp_vector_field_2d,
    warp_vector_field_3d,
    warp_vector_field_from_pull_grid_3d,
    warp_vector_field_from_pull_map_2d,
)
from albumentations.core.transform_params import SampledParams


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
def test_bilinear_resampling_renormalizes_finite_vector_neighbours(dtype: type[np.generic]) -> None:
    field = np.full((2, 2, 2), (10.0, -4.0), dtype=dtype)
    field[1, 1] = np.nan
    map_x = np.array([[0.5, -0.25, -0.75]], dtype=np.float32)
    map_y = np.full_like(map_x, 0.5)

    result, supported = resample_field_2d(field, map_x, map_y)

    np.testing.assert_array_equal(supported, [[True, True, False]])
    assert np.isnan(result[0, 2]).all()
    np.testing.assert_array_equal(result[0, :2], np.array([[10.0, -4.0], [10.0, -4.0]], dtype=np.float32))


def test_bilinear_resampling_marks_empty_support_and_partial_vectors_as_invalid() -> None:
    field = np.full((2, 2, 2), np.nan, dtype=np.float32)
    field[0, 0] = (3.0, np.nan)
    result, supported = resample_field_2d(
        field,
        np.array([[0.0, 4.0]], dtype=np.float32),
        np.array([[0.0, 4.0]], dtype=np.float32),
    )

    assert np.isnan(result).all()
    assert not supported.any()


@pytest.mark.parametrize(
    ("semantics", "source", "expected"),
    (
        ("gradient", (2.0, 8.0), (1.0, 2.0)),
        ("vector_field", (2.0, 8.0), (4.0, 32.0)),
        ("displacement", (2.0, 8.0), (4.0, 32.0)),
    ),
)
def test_anisotropic_scale_uses_target_component_semantics(
    semantics: str,
    source: tuple[float, ...],
    expected: tuple[float, ...],
) -> None:
    field = np.asarray(source, dtype=np.float16).reshape(1, 1, -1)

    result = transform_vector_components_2d(
        field,
        np.diag((2.0, 4.0)).astype(np.float32),
        semantics=semantics,
    )

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[0, 0], expected)


def test_normal_lift_preserves_depth_axis_and_renormalizes() -> None:
    source = np.asarray((-2.0, -8.0, 1.0), dtype=np.float32) / np.sqrt(np.float32(69))

    result = transform_vector_components_2d(
        source.reshape(1, 1, 3),
        np.diag((2.0, 4.0)).astype(np.float32),
        semantics="normal",
    )

    expected = np.asarray((-1.0, -2.0, 1.0), dtype=np.float32) / np.sqrt(np.float32(6))
    np.testing.assert_allclose(result[0, 0], expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    ("semantics", "source", "expected"),
    (
        ("gradient3d", (4.0, 8.0, 3.0), (2.0, 2.0, 6.0)),
        ("vector_field3d", (4.0, 8.0, 3.0), (8.0, 32.0, 1.5)),
        ("displacement3d", (4.0, 8.0, 3.0), (8.0, 32.0, 1.5)),
    ),
)
def test_anisotropic_3d_scale_uses_target_component_semantics(
    semantics: str,
    source: tuple[float, ...],
    expected: tuple[float, ...],
) -> None:
    result = transform_vector_components_3d(
        np.asarray(source, dtype=np.float16).reshape(1, 1, 1, 3),
        np.diag((2.0, 4.0, 0.5)).astype(np.float32),
        semantics=semantics,
    )

    np.testing.assert_array_equal(result[0, 0, 0], expected)


def test_3d_normal_uses_inverse_transpose_and_becomes_unit_length() -> None:
    source = np.asarray((-2.0, -8.0, -0.5), dtype=np.float32)
    source /= np.linalg.norm(source)

    result = transform_vector_components_3d(
        source.reshape(1, 1, 1, 3),
        np.diag((2.0, 4.0, 0.5)).astype(np.float32),
        semantics="normal3d",
    )

    expected = np.asarray((-1.0, -2.0, -1.0), dtype=np.float32)
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(result[0, 0, 0], expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("tensor", (False, True), ids=("numpy", "cpu-tensor"))
@pytest.mark.parametrize(
    ("element", "grid", "basis"),
    (
        ("e", [[0, 1, 2], [3, 4, 5]], ((1, 0), (0, 1))),
        ("r90", [[2, 5], [1, 4], [0, 3]], ((0, 1), (-1, 0))),
        ("r180", [[5, 4, 3], [2, 1, 0]], ((-1, 0), (0, -1))),
        ("r270", [[3, 0], [4, 1], [5, 2]], ((0, -1), (1, 0))),
        ("v", [[3, 4, 5], [0, 1, 2]], ((1, 0), (0, -1))),
        ("h", [[2, 1, 0], [5, 4, 3]], ((-1, 0), (0, 1))),
        ("t", [[0, 3], [1, 4], [2, 5]], ((0, 1), (1, 0))),
        ("hvt", [[5, 2], [4, 1], [3, 0]], ((0, -1), (-1, 0))),
    ),
)
def test_d4_reindexes_vector_field_targets(
    dtype: type[np.generic],
    tensor: bool,
    element: str,
    grid: list[list[int]],
    basis: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    vectors = np.asarray([(1, -2), (np.finfo(dtype).max, 4), (5, -6), (7, 8), (9, -10), (11, 12)], dtype=dtype)
    vectors[3:] = ((np.nan, 8), (np.inf, -10), (11, -np.inf))
    matrix = np.asarray(basis, dtype=dtype)
    component_order = np.abs(matrix).argmax(axis=1)
    expected = vectors[np.asarray(grid)][..., component_order] * matrix[np.arange(2), component_order]
    image = np.zeros((2, 3, 1), dtype=np.uint8)
    field = vectors.reshape(2, 3, 2)
    normal = np.concatenate((field, np.full((2, 3, 1), 3, dtype=dtype)), axis=-1)
    raster = torch.from_numpy(np.moveaxis(image, -1, 0).copy()) if tensor else image
    data = torch.from_numpy(np.moveaxis(field, -1, 0).copy()) if tensor else field
    normal_input = torch.from_numpy(np.moveaxis(normal, -1, 0).copy()) if tensor else normal
    original = data.clone() if isinstance(data, torch.Tensor) else data.copy()

    result = A.Compose([A.D4(group_element=element, p=1)])(
        image=raster,
        gradient=data,
        displacement=data,
        vector_field=data,
        normal=normal_input,
    )

    for target in ("gradient", "displacement", "vector_field"):
        output = result[target]
        assert type(output) is type(data)
        assert output.dtype == data.dtype
        actual = np.moveaxis(output.numpy(), 0, -1) if tensor else output
        np.testing.assert_array_equal(actual, expected)
    normal_output = result["normal"]
    assert normal_output.dtype == normal_input.dtype
    normal_values = np.moveaxis(normal_output.numpy(), 0, -1) if tensor else normal_output
    np.testing.assert_array_equal(normal_values[..., :2], expected)
    np.testing.assert_array_equal(normal_values[..., 2], np.full(expected.shape[:2], 3, dtype=dtype))
    np.testing.assert_array_equal(data, original)


def test_affine_pull_map_uses_half_pixel_resize_coordinates_and_source_domain() -> None:
    matrix = np.asarray(((2.0, 0.0, 0.5), (0.0, 2.0, 0.5)), dtype=np.float32)

    map_x, map_y, valid = pull_map_from_matrix_2d(matrix, (9, 9), (4, 4))

    np.testing.assert_allclose(map_x[0, :4], (-0.25, 0.25, 0.75, 1.25), rtol=0, atol=1e-6)
    assert map_y[0, 0] == np.float32(-0.25)
    assert valid[0, 0]
    assert not valid[0, -1]


def test_affine_3d_pull_map_uses_half_voxel_resize_coordinates() -> None:
    matrix = np.diag((2.0, 2.0, 2.0, 1.0)).astype(np.float32)
    matrix[:3, 3] = 0.5

    grid, source_x, source_y, source_z, valid = pull_map_from_matrix_3d(matrix, (6, 8, 10), (3, 4, 5))

    np.testing.assert_allclose(source_x[2, 2, :4], (-0.25, 0.25, 0.75, 1.25), atol=1e-6)
    np.testing.assert_allclose(source_y[2, :4, 2], (-0.25, 0.25, 0.75, 1.25), atol=1e-6)
    np.testing.assert_allclose(source_z[:4, 2, 2], (-0.25, 0.25, 0.75, 1.25), atol=1e-6)
    assert grid.shape == (6, 8, 10, 3)
    assert valid.all()


def test_trilinear_resampling_renormalizes_finite_vector_neighbours() -> None:
    field = np.full((2, 2, 2, 3), (10.0, -4.0, 3.0), dtype=np.float32)
    field[1, 1, 1] = np.nan
    normalized_midpoint = np.full((1, 1, 1, 3), 0.0, dtype=np.float32)

    result, supported = resample_field_3d(field, normalized_midpoint)

    assert supported.item()
    np.testing.assert_array_equal(result[0, 0, 0], (10.0, -4.0, 3.0))


@pytest.mark.parametrize(
    ("semantics", "source", "expected"),
    (
        ("gradient3d", (2.0, 4.0, 8.0), (1.0, 2.0, 4.0)),
        ("vector_field3d", (2.0, 4.0, 8.0), (4.0, 8.0, 16.0)),
        ("displacement3d", (0.2, -0.1, 0.3), (0.4, -0.2, 0.6)),
    ),
)
def test_affine_3d_warp_uses_each_target_component_rule(
    semantics: str,
    source: tuple[float, float, float],
    expected: tuple[float, float, float],
) -> None:
    field = np.empty((3, 4, 5, 3), dtype=np.float32)
    field[...] = source
    matrix = np.diag((2.0, 2.0, 2.0, 1.0)).astype(np.float32)
    matrix[:3, 3] = 0.5

    result = warp_vector_field_3d(field, matrix, (6, 8, 10), semantics=semantics)

    np.testing.assert_allclose(result[3, 4, 5], expected, atol=1e-6)


@pytest.mark.parametrize(
    ("semantics", "source", "expected_before_slab_boundary", "expected_after_slab_boundary"),
    (
        ("gradient3d", (1.0, 0.0, 0.0), (1.0, 0.0, 0.028), (1.0, 0.0, 0.032)),
        ("vector_field3d", (0.0, 0.0, 1.0), (-0.028, 0.0, 1.0), (-0.032, 0.0, 1.0)),
    ),
)
def test_dense_pull_grid_uses_neighbor_derivatives_across_depth_slabs(
    semantics: str,
    source: tuple[float, float, float],
    expected_before_slab_boundary: tuple[float, float, float],
    expected_after_slab_boundary: tuple[float, float, float],
) -> None:
    depth, height, width = 12, 3, 4
    alpha = np.float32(0.002)
    z, y, x = np.mgrid[:depth, :height, :width].astype(np.float32)
    pull_x = x + alpha * z**2
    sampling_grid = np.stack(
        (
            2 * (pull_x + 0.5) / width - 1,
            2 * (y + 0.5) / height - 1,
            2 * (z + 0.5) / depth - 1,
        ),
        axis=-1,
    )
    field = np.empty((depth, height, width, 3), dtype=np.float32)
    field[...] = source

    result = warp_vector_field_from_pull_grid_3d(field, sampling_grid, semantics=semantics)

    np.testing.assert_allclose(result[7, 1, 1], expected_before_slab_boundary, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result[8, 1, 1], expected_after_slab_boundary, rtol=0, atol=1e-6)


def test_dense_pull_grid_fold_singularity_marks_the_vector_invalid() -> None:
    depth, height, width = 3, 3, 5
    z, y, x = np.mgrid[:depth, :height, :width].astype(np.float32)
    folded_x = (x - 2) ** 2
    sampling_grid = np.stack(
        (
            2 * (folded_x + 0.5) / width - 1,
            2 * (y + 0.5) / height - 1,
            2 * (z + 0.5) / depth - 1,
        ),
        axis=-1,
    )
    field = np.ones((depth, height, width, 3), dtype=np.float32)

    result = warp_vector_field_from_pull_grid_3d(field, sampling_grid, semantics="vector_field3d")

    assert np.isnan(result[1, 1, 2]).all()


def test_elastic_control_model_keeps_computable_endpoints_outside_output_grid() -> None:
    depth, height, width = 4, 5, 5
    z, y, x = np.mgrid[:depth, :height, :width].astype(np.float32)
    sampling_grid = np.stack(
        (
            2 * (x + 0.5) / width - 1,
            2 * (y + 0.5) / height - 1,
            2 * (z + 0.5) / depth - 1,
        ),
        axis=-1,
    )
    coefficients = {plane: np.zeros((4, 4, 2), dtype=np.float32) for plane in ("xy", "xz", "yz")}
    field = np.zeros((depth, height, width, 3), dtype=np.float32)
    field[..., 2] = 4.0

    result = warp_vector_field_from_pull_grid_3d(
        field,
        sampling_grid,
        semantics="displacement3d",
        inverse_model=coefficients,
    )

    np.testing.assert_array_equal(result[1, 2, 2], (0.0, 0.0, 4.0))


@pytest.mark.parametrize("semantics", ("gradient", "vector_field", "displacement"))
def test_affine_warp_transforms_components_separately_from_sampling(semantics: str) -> None:
    field = np.empty((4, 4, 2), dtype=np.float32)
    field[...] = (2.0, 4.0)
    matrix = np.asarray(((2.0, 0.0, 0.5), (0.0, 2.0, 0.5)), dtype=np.float32)

    result = warp_vector_field_2d(field, matrix, (8, 8), semantics=semantics)

    assert result.shape == (8, 8, 2)
    expected_values = (1.0, 2.0) if semantics == "gradient" else (4.0, 8.0)
    np.testing.assert_allclose(result[3, 3], expected_values)
    assert not np.isnan(result[0, 0]).any()


def test_perspective_warp_uses_local_differential_and_both_displacement_endpoints() -> None:
    field = np.zeros((4, 4, 2), dtype=np.float32)
    field[..., 0] = 1.0
    matrix = np.asarray(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.01, 0.0, 1.0)), dtype=np.float32)

    gradient = warp_vector_field_2d(field, matrix, (4, 4), semantics="gradient")
    vector = warp_vector_field_2d(field, matrix, (4, 4), semantics="vector_field")
    displacement = warp_vector_field_2d(field * np.float32(0.2), matrix, (4, 4), semantics="displacement")
    source_x = 1.0 / (1.0 - np.float32(0.01))
    expected_gradient_x = (1.0 + np.float32(0.01) * source_x) ** 2
    expected_vector_x = 1.0 / expected_gradient_x
    expected_displacement_x = (source_x + 0.2) / (1.0 + np.float32(0.01) * (source_x + 0.2)) - 1.0

    assert gradient[0, 1, 0] == pytest.approx(expected_gradient_x, abs=2e-5)
    assert vector[0, 1, 0] == pytest.approx(expected_vector_x, abs=2e-5)
    assert displacement[0, 1, 0] == pytest.approx(expected_displacement_x, abs=2e-5)


@pytest.mark.parametrize("semantics", ("gradient", "vector_field", "displacement"))
def test_identity_pull_map_preserves_field_components(semantics: str) -> None:
    field = np.empty((3, 5, 2), dtype=np.float32)
    field[...] = (0.25, -0.5)
    map_y, map_x = np.mgrid[:3, :5].astype(np.float32)

    result = warp_vector_field_from_pull_map_2d(field, map_x, map_y, semantics=semantics)

    np.testing.assert_allclose(result, field, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "op",
    (
        A.NoOp(p=1),
        A.OpticalDistortion(distort_range=(0, 0), p=1),
        A.GridDistortion(distort_range=(0, 0), p=1),
        A.PiecewiseAffine(scale_range=(0, 0), p=1),
        A.ThinPlateSpline(scale_range=(0, 0), p=1),
        A.WaterRefraction(amplitude_range=(0, 0), p=1),
    ),
    ids=lambda op: type(op).__name__,
)
def test_subpixel_remap_issue(op: A.BasicTransform) -> None:
    pipeline = A.Compose([op], seed=137)
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    outputs = []
    for dx in (0.2, 0.25, -0.25):
        field = np.zeros((8, 8, 2), dtype=np.float32)
        field[:, :4, 0] = dx
        field[:, 4:, 0] = -dx
        result = pipeline(image=image.copy(), displacement=field.copy())
        np.testing.assert_array_equal(result["image"], image)
        outputs.append((result["displacement"], field))
    assert [int(np.isnan(got).all(axis=-1).sum()) for got, _ in outputs] == [0, 0, 0]
    for got, original in outputs:
        assert got.shape == original.shape
        assert got.dtype == original.dtype
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, original, rtol=0, atol=1e-5)


def _solve_xy(field: np.ndarray, x: np.ndarray, y: np.ndarray, *, transpose: bool = False) -> np.ndarray:
    if transpose:
        field = field.transpose(1, 0, 2)[..., ::-1].copy()
        x, y = y.T.copy(), x.T.copy()
    result = warp_vector_field_from_pull_map_2d(field, x, y, semantics="displacement")
    return result.transpose(1, 0, 2)[..., ::-1] if transpose else result


@pytest.mark.parametrize("outward", (0.25, 0.5))
def test_subpixel_remap_inverse_cell_two_by_two(outward: float) -> None:
    # The sole cell must extend in both directions on both axes. P(x, y) = (2x + y, 2y)
    # maps its four samples to distinct integer positions in the source field.
    map_x = np.array([[0, 2], [1, 3]], dtype=np.float32)
    map_y = np.array([[0, 0], [2, 2]], dtype=np.float32)
    expected = np.array([[[-0.5, -0.5], [outward, -0.25]], [[-0.25, outward], [0.25, 0.25]]], dtype=np.float32)
    dx, dy = expected[..., 0], expected[..., 1]
    field = np.full((3, 4, 2), np.nan, dtype=np.float32)
    field[map_y.astype(np.intp), map_x.astype(np.intp)] = np.stack((2 * dx + dy, 2 * dy), axis=-1)
    if outward == 0.5:
        expected[0, 1] = expected[1, 0] = np.nan
    for array in (field, map_x, map_y):
        array.flags.writeable = False

    got = _solve_xy(field, map_x, map_y)
    np.testing.assert_array_equal(got, expected)


def test_subpixel_remap_mixed_newton_steps() -> None:
    # P(x, y) = (x + xy, y + xy). Mix exact hits with nonconsecutive steps
    # in all four directions, including a step into the outer half-pixel.
    y, x = np.indices((5, 6))
    map_x, map_y = x + x * y, y + x * y
    expected = np.zeros((*x.shape, 2), dtype=np.float32)
    expected[::2, ::2] = (0.25, 0)
    expected[1, 1], expected[1, 3] = (0.875, 0.75), (-0.75, 0.625)
    expected[2, 2], expected[2, 4] = (0.5, -0.625), (-0.875, -0.75)
    expected[2, 0] = (-0.375, 0.625)

    # Push the known endpoints through P independently of the inverse solver.
    field = np.full((26, 26, 2), np.nan, dtype=np.float32)
    ex, ey = x + expected[..., 0], y + expected[..., 1]
    field[map_y, map_x] = np.stack((ex + ex * ey - map_x, ey + ex * ey - map_y), axis=-1)
    got = _solve_xy(field, map_x.astype(np.float32), map_y.astype(np.float32))

    np.testing.assert_allclose(got, expected, rtol=0, atol=0.001)
    px, py = x + got[..., 0], y + got[..., 1]
    residual = np.hypot(px + px * py - ex - ex * ey, py + px * py - ey - ex * ey)
    assert residual.max() <= 0.001 + 1e-6


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_cells(transpose: bool) -> None:
    y, x = np.mgrid[:5, :8].astype(np.float32)
    field = np.zeros((5, 8, 2), dtype=np.float32)
    field[0, 0], field[0, -1] = (-0.2, -0.25), (0.25, -0.2)
    field[-1, 0], field[-1, -1] = (-0.25, 0.2), (0.2, 0.25)
    field[1, 0] = (-0.5, 0)
    field[2, 0] = (np.nextafter(np.float32(-0.5), np.float32(-1)), 0)
    field[1, -1] = (np.nextafter(np.float32(7.5), np.float32(7)) - 7, 0)
    field[2, -1] = (0.5, 0)
    field[1:4, 2:5] = np.nan
    field[2, 3] = (1, 1)
    field[0, 5], field[4, 5] = (np.nan, 1), (1, np.inf)
    expected = field.copy()
    expected[2, [0, -1]] = np.nan
    expected[[0, 4], 5] = np.nan
    np.testing.assert_allclose(_solve_xy(field, x, y, transpose=transpose), expected, rtol=0, atol=1e-5)

    # Doubling the map and displacements forces the general solver. Exact interior
    # hits skip membership checks, leaving nonconsecutive cells from the same block.
    scaled = np.full((9, 15, 2), np.nan, dtype=np.float32)
    scaled[::2, ::2] = 2 * field
    np.testing.assert_allclose(_solve_xy(scaled, 2 * x, 2 * y, transpose=transpose), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("local_identity", (False, True))
def test_subpixel_remap_last_center(transpose: bool, local_identity: bool) -> None:
    y, x = np.mgrid[:5, :8].astype(np.float32)
    if local_identity:
        # Force the general inverse while keeping the last cell and its neighbors identical.
        x[0, 0] = 0.125
    half = np.float32(0.5)
    for dx in (np.nextafter(half, np.float32(0)), half, np.nextafter(half, np.float32(np.inf)), np.float32(2**-60)):
        field = np.full((5, 8, 2), (0.25, -0.25), dtype=np.float32)
        field[2, 7, 0] = dx
        result = _solve_xy(field, x, y, transpose=transpose)
        np.testing.assert_array_equal(result[2, 6], field[2, 6])
        if dx < half:
            np.testing.assert_array_equal(result[2, 7], field[2, 7])
        else:
            assert np.isnan(result[2, 7]).all()


def test_subpixel_remap_translation_requires_exact_map_and_support(mocker: MockerFixture) -> None:
    from albumentations.augmentations.geometric import _functional_vector_fields as fields

    jacobian = mocker.spy(fields, "_pull_jacobian_2d")
    y, x = np.mgrid[:5, :8].astype(np.float32)
    x += 1
    y -= 1
    field = np.full((5, 8, 2), (0.25, 0), dtype=np.float32)
    field[1, 1, 0] = -0.25
    field[1, 2, 0] = -1.625
    field[3, 4, 1] = 0.5
    field[2, 5, 0] = np.nan
    expected = np.full_like(field, np.nan)
    expected[1:, :-1] = field[:-1, 1:]
    expected[2, 1] = expected[4, 3] = expected[3, 4] = np.nan
    np.testing.assert_array_equal(_solve_xy(field, x, y), expected)
    jacobian.assert_not_called()

    # A change away from the first row and column changes the slope of the inverse segment.
    x[2, 2] += 0.125
    got = _solve_xy(field, x, y)
    np.testing.assert_allclose(got[2, 2], (0.25 / 0.875, 0), rtol=0, atol=1e-6)
    jacobian.assert_called_once()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("col", (0, 1))
@pytest.mark.parametrize("e", (2**-53, 2**-54, 0.0, -(2**-54)))
def test_subpixel_remap_translation_rounding(e: float, col: int, *, transpose: bool) -> None:
    # Adding e to 1 and 2 rounds back to those same centers. But the
    # first segment sends -0.5 to -0.5 + 1.5*e. At the nominal low
    # edge the target is -0.5 + e for col=0 and -0.5 for col=1.
    y, x = np.mgrid[:3, :3].astype(np.float32)
    x[:, 0] = e
    edge = np.float32(-0.5 - col)
    for dx, valid in (
        (np.nextafter(edge, np.float32(-2)), False),
        (edge, e <= 0),
        (np.nextafter(edge, np.float32(0)), True),
        (np.float32(0.25), True),
        (np.float32(2.75 - col), False),
    ):
        field = np.full((3, 3, 2), (dx, 0.25), np.float32)
        # The distant perturbation forces ordinary inversion without
        # changing either segment at the target row.
        for x_corner in (2.0, 2.125):
            x[0, 2] = x_corner
            got = _solve_xy(field, x, y, transpose=transpose)[1, col]
            if valid:
                np.testing.assert_array_equal(got, (dx, 0.25))
            else:
                assert np.isnan(got).all()


def _coupled_pull_map() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[:7, :9].astype(np.float32)
    return x * (1 + y / 8), y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(
    ("ox", "dx", "dy"),
    ((2, 2, 1.25), (0, 0.25, 0.25), (0, -0.28125, 1.25), (8, 1.53125, 1.25)),
)
def test_subpixel_remap_nonlinear(ox: int, dx: float, dy: float, transpose: bool) -> None:
    x, y = _coupled_pull_map()
    field = np.full((7, 16, 2), (dx, dy), dtype=np.float32)
    result = _solve_xy(field, x, y, transpose=transpose)
    tx, ty = 1.25 * ox + dx, 2 + dy
    expected = (tx / (1 + ty / 8) - ox, dy)
    np.testing.assert_allclose(result[2, ox], expected, rtol=0, atol=1e-5)
    qx, qy = result[2, ox].astype(np.float64) + (ox, 2)
    assert np.hypot(qx * (1 + qy / 8) - tx, qy - ty) <= 0.001
    if ox == 2:
        local = warp_vector_field_from_pull_map_2d(field, x, y, semantics="vector_field")
        np.testing.assert_allclose(local[2, ox], (1.35, 1.25), rtol=0, atol=1e-6)


def _monotone_pull_map(size: int) -> tuple[np.ndarray, np.ndarray]:
    # Unit-width GridDistortion cells with alternating slopes around the desired endpoint.
    knots = [0, 0.25, 1, 1.25, 2] if size == 5 else [0, 0.25, 0.5, 1.25, 1.5, 2.25]
    x, y = np.meshgrid(np.array(knots, dtype=np.float32), np.arange(size, dtype=np.float32))
    return x, y if size == 5 else y / 2


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("size", "ox"), ((5, 0), (6, 1)))
@pytest.mark.parametrize("dx", (0.125, 0.53125, 0.5625, 0.625, 2.375))
def test_subpixel_remap_monotone_cells(size: int, ox: int, dx: float, transpose: bool) -> None:
    x, y = _monotone_pull_map(size)
    field = np.full((size, size, 2), (dx, 0), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, ox]
    if dx == 2.375:
        # The last segment extrapolates to this target exactly at the excluded high edge.
        assert np.isnan(got).all()
        return

    # The slopes from ox are 1/4, 3/4, 1/4. Full Newton steps can skip the middle segment forever.
    expected = dx / 0.25 if dx < 0.25 else 1 + (dx - 0.25) / 0.75
    np.testing.assert_allclose(got, (expected, 0), rtol=0, atol=1e-5)
    endpoint = ox + float(got[0])
    residual = np.interp(endpoint, np.arange(size), x[2]) - (float(x[2, ox]) + dx)
    assert np.hypot(residual, got[1]) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_monotone_cells_edge_probe(transpose: bool) -> None:
    # The step from 2.5 overshoots to -1.5. A full step from the low edge would return to 2.5.
    x, y = _monotone_pull_map(5)
    x[:, 2:] += 0.5
    field = np.full((5, 5, 2), (0.625, 0), dtype=np.float32)
    field[3, 0, 0] = 2.875  # True exit at the excluded high edge.
    got = _solve_xy(field, x, y, transpose=transpose)
    np.testing.assert_allclose(got[2, 0], (1 + (0.625 - 0.25) / 1.25, 0), rtol=0, atol=1e-5)
    assert np.isnan(got[3, 0]).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("dx", (4 / 256, 23 / 256, 657 / 256))
def test_subpixel_remap_monotone_cells_unequal(dx: float, transpose: bool) -> None:
    knots = np.array([0, 8, 248, 285, 533], dtype=np.float32) / 256
    x, y = np.meshgrid(knots, 3 * np.arange(5, dtype=np.float32) / 16)
    field = np.full((5, 5, 2), (dx, 0), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    if dx == 657 / 256:
        # The last segment reaches the target only at the excluded edge x=4.5.
        assert np.isnan(got).all()
        return

    # The second segment is 30 times steeper than the first. The low-edge probe jumps back to 2.875.
    expected = 0.5 if dx == 4 / 256 else 1 + (23 - 8) / 240
    np.testing.assert_allclose(got, (expected, 0), rtol=0, atol=1e-5)
    assert abs(np.interp(got[0], np.arange(5), knots) - dx) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("first", (16 / 128, 19 / 128))
def test_subpixel_remap_monotone_cells_interior(first: float, transpose: bool) -> None:
    # Only the first grid cycles. On the second the next full step lands inside the solution cell.
    knots = np.cumsum([0, first, *([1 / 8] * 6), 9 / 8, 1 / 8], dtype=np.float32)
    x, y = np.meshgrid(knots, np.arange(10, dtype=np.float32))
    field = np.full((10, 10, 2), (79 / 256, 0), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 6]
    expected = 1 + (79 / 256 - 1 / 8) / (9 / 8)
    np.testing.assert_allclose(got, (expected, 0), rtol=0, atol=1e-5)
    assert abs(np.interp(6 + float(got[0]), np.arange(10), knots) - (knots[6] + 79 / 256)) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("mix", "bend"), ((False, 0), (True, 0), (True, 1 / 1024)))
def test_subpixel_remap_monotone_cells_both_axes(transpose: bool, mix: bool, bend: float) -> None:
    # Full steps cycle between 2.5 and 0.5 in X, but through 1.5, 2.5 and 4.5 in Y.
    x, y = np.meshgrid(
        np.array([0, 1, 4, 5, 8, 9], dtype=np.float32) / 4,
        np.array([0, 15, 20, 21, 30, 33], dtype=np.float32) / 32,
    )
    dx, dy = 0.625, 45 / 64
    if mix:
        # Changing the source basis does not change either inverse coordinate.
        x, y = x + y / 4, y + x / 4
        dx, dy = dx + dy / 4, dy + dx / 4
    x[-1, -1] += bend  # The six-point cycle and the solution never touch this cell.
    field = np.full((6, 6, 2), (dx, dy), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    np.testing.assert_allclose(got, (1.5, 3 + 1 / 6), rtol=0, atol=1e-5)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("bend", (0, 1 / 1024, 1 / 32))
def test_subpixel_remap_coupled_step_shear(transpose: bool, bend: float) -> None:
    # X cycles through three cells while the change in shear alters Y at each crossing.
    x, y = np.meshgrid(np.array([0, 15, 20, 21, 30, 33], dtype=np.float32) / 32, np.arange(6, dtype=np.float32) / 2)
    y += np.array([0, 0, 1, 2, 1, 1], dtype=np.float32) / 8
    x[-1, -1] += bend  # A remote sample must not change how the local inverse is found.
    field = np.full((6, 6, 2), (45 / 64, 0), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    # At X=3+1/6 the vertical shear is (2-1/6)/8 and the Y slope is 1/2.
    np.testing.assert_allclose(got, (3 + 1 / 6, -11 / 24), rtol=0, atol=1e-5)
    qx, qy = got.astype(np.float64) + (0, 2)
    assert np.hypot((21 + 9 * (qx - 3)) / 32 - 45 / 64, qy / 2 + (5 - qx) / 8 - 1) <= 0.001


def test_subpixel_remap_coupled_step_retraces_diagonal() -> None:
    knots = np.array([0, 1, 4, 5, 8], dtype=np.float32) / 4
    x, y = np.meshgrid(knots, knots)
    # Bend the far corner to break parallelism while preserving the diagonal cycle at 0.5 and 2.5.
    pull_x, pull_y = x + y / 4, y + x / 4
    pull_x[-1, -1] += 0.125
    field = np.full((5, 5, 2), 0.625 * 1.25, dtype=np.float32)
    got = _solve_xy(field, pull_x, pull_y)[0, 0]
    np.testing.assert_allclose(got, (1.5, 1.5), rtol=0, atol=1e-5)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("bend", (False, True))
def test_subpixel_remap_coupled_step(bend: bool, transpose: bool) -> None:
    # The bent map first increases the residual while crossing x=2. The new cell solves Y exactly.
    x, y = np.meshgrid(np.array([0, 1, 3, 5, 7], dtype=np.float32) / 8, np.arange(5, dtype=np.float32) / 2)
    y += np.array([0, 0, 1, 7, 7] if bend else [0, 0, 1, 2, 3], dtype=np.float32) / 8
    field = np.full((5, 5, 2), (0.25, 0), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    np.testing.assert_allclose(got, (1.5, -0.125), rtol=0, atol=1e-5)
    qx, qy = got.astype(np.float64) + (0, 2)
    assert np.hypot((1 + 2 * (qx - 1)) / 8 - 0.25, qy / 2 + (qx - 1) / 8 - 1) <= 0.001


def _cross_row_map(*, plateau: bool) -> tuple[np.ndarray, np.ndarray]:
    if plateau:
        upper = [0, 1, 4, 4, 5]
        lower = [0, 1, 1, 4, 5]
    else:
        upper = [0, 1, 2, 3, 6]
        lower = [0, 1, 6, 7, 10]
    x = np.array([upper] * 3 + [lower] * 2, dtype=np.float32) / 4
    y = np.broadcast_to(np.arange(5, dtype=np.float32)[:, None], x.shape).copy()
    return x, y / 2 if plateau else y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("dy", (7 / 16, 1 / 2, 9 / 16))
def test_subpixel_remap_cross_row_cycle(dy: float, transpose: bool) -> None:
    # At dy=1/2 the full steps alternate between 2.5 and 0.5. Neither nearest row is the target row.
    x, y = _cross_row_map(plateau=False)
    field = np.full((5, 5, 2), (5 / 8, dy), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    knots = (1 - dy) * x[2] + dy * x[3]
    expected = 1 + (5 / 8 - knots[1]) / (knots[2] - knots[1])
    np.testing.assert_allclose(got, (expected, dy), rtol=0, atol=1e-5)
    assert np.hypot(np.interp(got[0], np.arange(5), knots) - 5 / 8, got[1] - dy) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("dx", (9 / 16, 5 / 8))
def test_subpixel_remap_cross_row_plateau(dx: float, transpose: bool) -> None:
    # The estimate lies on a plateau in row 2, but on the correct rising segment in row 3.
    x, y = _cross_row_map(plateau=True)
    field = np.full((5, 5, 2), (dx, 1 / 2), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    np.testing.assert_allclose(got, (2 + (dx - 1 / 4) / (3 / 4), 1), rtol=0, atol=1e-5)
    assert np.hypot(np.interp(got[0], np.arange(5), x[3]) - dx, got[1] / 2 - 1 / 2) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_cross_row_partial_hit(transpose: bool) -> None:
    # The first trial (4/3, 3) matches X on a plateau, but Y still needs a correction.
    x = np.array([[0, 3, 3, 8, 12]] * 3 + [[0, 4, 4, 8, 12]] * 2, dtype=np.float32) / 8
    y = np.broadcast_to(np.array([0, 1, 2, 5, 8], dtype=np.float32)[:, None] / 4, x.shape).copy()
    field = np.full((5, 5, 2), 1 / 2, dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    # At Y = 2 + 2/3 the plateau ends at X = 11/24. The next rising segment reaches X = 1.
    np.testing.assert_allclose(got, (2 + 1 / 13, 2 / 3), rtol=0, atol=1e-5)
    residual = (11 + 13 * (float(got[0]) - 2)) / 24 - 1 / 2
    assert np.hypot(residual, 3 * float(got[1]) / 4 - 1 / 2) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_cross_row_update(transpose: bool) -> None:
    # From (0.5, 1.25) the full step solves both components. The skipped cell is flat on the new row.
    x = np.array([[0, 5, 7, 9, 11], [0, 1, 4, 5, 6]] + [[0, 1, 1, 4, 6]] * 3, dtype=np.float32) / 4
    y = np.broadcast_to(np.array([0, 4, 5, 6, 7], dtype=np.float32)[:, None] / 8, x.shape).copy()
    field = np.full((5, 5, 2), 5 / 8, dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    np.testing.assert_array_equal(got, (2.5, 2))


@pytest.mark.parametrize("plateau", (False, True))
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("tensor", (False, True))
def test_subpixel_route_cross_row(
    monkeypatch: pytest.MonkeyPatch,
    plateau: bool,
    dtype: type[np.generic],
    tensor: bool,
) -> None:
    # Supply a fixed map to exercise public slice dispatch independently of random map generation.
    transform = A.PiecewiseAffine(p=1)
    x, y = _cross_row_map(plateau=plateau)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"map_x": x, "map_y": y}),
    )
    volume = np.broadcast_to(16 * np.arange(5, dtype=np.uint8)[None, None, :, None], (2, 5, 5, 1)).copy()
    field = np.empty((2, 5, 5, 3), dtype=dtype)
    field[0], field[1] = (5 / 8, 1 / 2, 1), (5 / 8, 1 / 2, -2)
    field[:, 0] = np.nan
    original = field.copy()
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    result = A.Compose([transform], seed=137)(volume=volume, displacement3d=source)
    np.testing.assert_array_equal(result["volume"][:, 2, 1, 0], (4, 4))
    got = result["displacement3d"]
    assert type(got) is type(source)
    assert got.shape == source.shape
    assert got.dtype == source.dtype
    if tensor:
        assert got.device.type == "cpu"
        got = np.moveaxis(got.numpy(), 0, -1)
    np.testing.assert_array_equal(field, original)
    assert np.isnan(got[:, 0, 0]).all()
    dx, dy = (2.5, 1) if plateau else (1.5, 0.5)
    np.testing.assert_allclose(got[:, 2, 0], ((dx, dy, 1), (dx, dy, -2)), rtol=0, atol=1e-5)


@pytest.mark.parametrize("pad", (0, 1))
@pytest.mark.parametrize("offset", (11 / 32, 47 / 64, 3 / 4, 49 / 64))
def test_subpixel_remap_inverse_cell_adjacent(offset: float, pad: int) -> None:
    # Equal targets force x=y. Full steps at 3/4 alternate between 1.5 and 0 in adjacent cells.
    y, x = np.mgrid[-pad:3, -pad:3].astype(np.float32)
    bend = np.array([[0, 0, 0], [0, 0.75, 0.375], [0, 0.375, 0]], dtype=np.float32)
    if pad:
        bend = np.vstack((-bend[1], bend))
        bend = np.column_stack((-bend[:, 1], bend))
    field = np.full((*x.shape, 2), offset, dtype=np.float32)
    got = _solve_xy(field, pad + (x + bend) / 2, pad + (y + bend) / 2)[pad, pad]
    root = (np.sqrt(1 + 6 * offset) - 1) / 1.5
    np.testing.assert_allclose(got, (root, root), rtol=0, atol=0.001)
    dx, dy = got.astype(np.float64)
    residual = (got.astype(np.float64) + 0.75 * dx * dy) / 2 - offset
    assert np.hypot(*residual) <= 0.001


@pytest.mark.parametrize("offset", (20 / 32, 21 / 32))
def test_subpixel_remap_inverse_cell_skipped(offset: float) -> None:
    # Both projected signs agree in each direction, yet f+g strictly increases through the target.
    f = np.array([0, 5, 19, 31, 43], dtype=np.float32) / 32
    g = np.array([0, 3, 13, 9, 5], dtype=np.float32) / 32
    x = f[None, :] + g[:, None]
    got = _solve_xy(np.full((5, 5, 2), offset, dtype=np.float32), x, x.T.copy())[0, 0]
    root = 1 + (32 * offset - 8) / 24
    np.testing.assert_allclose(got, (root, root), rtol=0, atol=1e-5)
    a = np.interp(got, np.arange(5), f)
    b = np.interp(got[::-1], np.arange(5), g)
    assert np.hypot(*(a + b - offset)) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("offset", "expected"), (((-45, 12), (-2.75, 1.5)), ((-15, -8), (-0.5, 0))))
def test_subpixel_remap_inverse_cell_full_step(
    offset: tuple[int, int],
    expected: tuple[float, float],
    transpose: bool,
) -> None:
    # Moving the trial from (0.5, 0.5) to (1.5, 0.5) makes both Y derivatives vanish.
    x = np.array([[0, 20, 28, 34, 64], [8, 12, 28, 34, 64], [0, 20, 28, 34, 64]], dtype=np.float32) / 64
    y = np.array([[16, 16, 16, 0, 16], [48, 16, 16, 16, 88], [80, 40, 40, 32, 112]], dtype=np.float32) / 64
    field = np.full((3, 5, 2), offset, dtype=np.float32) / 64
    got = _solve_xy(field, x, y, transpose=transpose)[0, 4]
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-5)


def _inverse_cell_map() -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[0, 14, 14, 18, 20]] + [[0, 2, 2, 6, 8]] * 2 + [[0, 7, 7, 8, 10]] * 2, dtype=np.float32) / 8
    y = np.broadcast_to(np.array([0, 4, 5, 7, 9], dtype=np.float32)[:, None] / 8, x.shape).copy()
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_joint_step(transpose: bool) -> None:
    # Choosing X and Y independently gives (1.5, 2.5) on a plateau. At y=2.5, x=3 maps to 7/8.
    x, y = _inverse_cell_map()
    field = np.full((5, 5, 2), (7 / 8, 6 / 8), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    np.testing.assert_allclose(got, (3, 2.5), rtol=0, atol=1e-5)


def _plateau_support_map(missing: tuple[int, int] | None) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.meshgrid(np.array([0, 0, 0.25, 0.5, 1.25, 1.25, 1.5], dtype=np.float32), np.arange(5, dtype=np.float32))
    if missing is not None:
        x[missing] = np.nan
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("mirror", (False, True))
@pytest.mark.parametrize("missing", (None, (2, 0), (3, 5), (3, 4), (1, 4), (2, 4), (2, 5)))
@pytest.mark.parametrize(("dx", "expected"), ((9 / 16, 17 / 12), (5 / 8, 1.5)))
def test_subpixel_remap_inverse_cell_support(
    dx: float,
    expected: float,
    missing: tuple[int, int] | None,
    mirror: bool,
    transpose: bool,
) -> None:
    # Row 3 affects the derivative at the flat trial. The edge between columns 3 and 4
    # has a complete cell on at least one side, even when the inverse is not an exact midpoint.
    x, y = _plateau_support_map(missing)
    if mirror:
        x = x[:, ::-1].copy()
    field = np.full((5, 7, 2), (dx, 0), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 4 if mirror else 2]
    if missing in ((2, 4), (2, 5)):
        assert np.isnan(got).all()
    else:
        shift = -expected if mirror else expected
        np.testing.assert_array_equal(got, np.array((shift, 0), dtype=np.float32))
        assert abs(0.5 + 0.75 * (abs(float(got[0])) - 1) - (0.25 + dx)) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_shallow_plateau(transpose: bool) -> None:
    # The ordinary estimate x=2 is at the start of the plateau. Its small residual
    # cannot certify the solution halfway along the preceding segment.
    x, y = np.meshgrid(np.array([0, 1, 3, 3], dtype=np.float32) / 1024, np.arange(3, dtype=np.float32))
    field = np.full((*x.shape, 2), (2 / 1024, 0), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[1, 0]
    np.testing.assert_array_equal(got, (1.5, 0))


def _narrow_fold_map(peak: int, delta: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.zeros((3, peak + 1), dtype=np.float32)
    x[0] = 0.5 + 3 * np.arange(peak + 1, dtype=np.float32) / 8
    x[1, 1:] = peak
    x[2, 0] = delta
    return x, np.indices(x.shape, dtype=np.float32)[0] / 4


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("mirror", (False, True))
@pytest.mark.parametrize(
    ("peak", "delta", "tilt"),
    ((4, 2**-25, 0), (4, 2**-24, 0), (4, 2**-24, 1 / 16), (4, 2**-23, 0), (64, 2**-20, 0)),
)
@pytest.mark.parametrize("dy", (1 / 2, 5 / 8))
def test_subpixel_remap_inverse_cell_narrow_fold(
    peak: int,
    delta: float,
    tilt: float,
    dy: float,
    mirror: bool,
    transpose: bool,
) -> None:
    x, y = _narrow_fold_map(peak, delta)
    # Tilting the preceding row makes both eliminations quadratic without moving the solution.
    y[1, 1] += tilt
    if delta == 2**-25:
        # Keep the below-threshold control's half-delta representable in the sampled offset.
        x[0] /= 2
    field = np.full((*x.shape, 2), (-float(x[0, 0]) + delta / 2, dy), dtype=np.float32)
    if mirror:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    got = _solve_xy(field, x, y, transpose=transpose)[0, -1 if mirror else 0]
    # Row 2 is the unique solution for Y = 1/2. The only sloped segment maps x to
    # delta * (1 - x). Y = 5/8 would require reaching or crossing the open high edge.
    if dy == 5 / 8 or delta * (0.25 - tilt / 2) <= 1e-8:
        assert np.isnan(got).all()
        return
    np.testing.assert_array_equal(got, (-0.5 if mirror else 0.5, 2))
    assert np.hypot(delta * (1 - abs(float(got[0]))) - delta / 2, float(got[1]) / 4 - dy) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_narrow_exact_hit(transpose: bool) -> None:
    # Row 2 has a unique solution at x=3/4. A small artificial rectangle around
    # that point can lose its side signs, even though the ordinary hit is exact.
    x, y = _narrow_fold_map(8, 2**-23)
    y[1, 1] += 1 / 32
    field = np.full((*x.shape, 2), (-0.5 + 2**-25, 0.5), dtype=np.float32)
    np.testing.assert_array_equal(_solve_xy(field, x, y, transpose=transpose)[0, 0], (0.75, 2))


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_narrow_pinch(transpose: bool) -> None:
    # The determinant stays positive. Near the pinch the first interval is only e wide,
    # and the second interval is flat. The target bisects the first interval.
    e = 2**-26
    x = np.array([[0, 1, 1], [0.5] * 3, [9 / 16] * 3, [1, 1.25, 1.25]], dtype=np.float32)
    y = np.broadcast_to(np.array([7 / 8, 15 / 8, 31 / 16, 2], dtype=np.float32)[:, None], x.shape).copy()
    field = np.full((*x.shape, 2), (-0.5, -1 / 8 - e), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[3, 0]
    np.testing.assert_array_equal(got, (0.5, -2))
    qx, qy = got.astype(np.float64) + (0, 3)
    assert np.hypot((1 - qy) * (qx - 0.5), qy - (1 - e)) <= 0.001


def _pinched_corner_map(epsilon: float, slope: float = 1) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.indices((5, 5), dtype=np.float32)
    x = np.minimum((1 + cols + rows) * slope, 4)
    y = np.zeros_like(x)
    y[0, :2] = epsilon, 2 * epsilon
    y[1, :4] = epsilon, 4, 0, 0.5
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize(
    ("epsilon", "scale", "x_scale"),
    (
        (2**-27, 1, 1),
        (2**-26, 1, 1),
        (2**-24, 1, 1),
        (2**-26, 8, 1),
        (2**-32, 64, 1),
        # The half-pixel extension itself can erase the low bits of the corner.
        (2**-35 + 7 * 2**-53, 512, 1),
        # A positive discriminant can still put the exact low corner outside the cell.
        (2**-5, 1, 1),
        (2**-5 + 2**-26, 1, 1),
        (2**-10 + 2**-31, 1, 1),
        (2**-9 + 2**-30, 1, 1),
        (2**-8, 1, 1 + 5 * 2**-22),
        # Rescaling X also exposes cancellation in the coefficients before squaring.
        (2**-26 + 2**-32, 1, 1 + 2**-19),
        # Rounding the unshifted roots can otherwise push v below -1/2.
        (2**-25 + 2**-32, 1, 1 + 5 * 2**-22),
    ),
)
def test_subpixel_remap_inverse_cell_cancellation_corner(
    epsilon: float,
    scale: int,
    x_scale: float,
    reflect: bool,
    transpose: bool,
) -> None:
    # The start at (3, 0) maps to (4 * x_scale, 0). After the singular probe X = 0 fixes
    # the low corner, where Y = scale and the determinant is -epsilon * scale * x_scale.
    x, y = _pinched_corner_map(epsilon)
    x *= x_scale
    # Keep the scaled source inside the sampled centers, away from border normalization.
    field = np.full((4 * scale + 1, 5 + int(x_scale > 1), 2), (-4 * x_scale, scale), dtype=np.float32)
    if reflect:
        x, y = x[::-1, ::-1].copy(), y[::-1, ::-1].copy()
    origin = (4, 1) if reflect else (0, 3)
    got = _solve_xy(field, x, y * scale, transpose=transpose)[origin]
    if reflect or epsilon * scale * x_scale <= 1e-8:
        assert np.isnan(got).all()
        return
    np.testing.assert_array_equal(got, (-3.5, -0.5))
    u, v = got.astype(np.float64) + (3, 0)
    value = epsilon * (1 + u) + (4 - 2 * epsilon) * u * v
    assert np.hypot(x_scale * (1 + u + v), scale * (value - 1)) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(
    ("epsilon", "scale"),
    (
        (2**-27, 1),
        (2**-5, 1),
        (2**-5 + 2**-26, 1),
        (2**-10 + 2**-31, 1),
        (2**-9 + 2**-30, 1),
        (2**-8, 1 - 5 * 2**-22),
        # The partner on the shared side must also survive rounding.
        (2**-11 + 2**-32, 1 - 2**-20),
    ),
)
def test_subpixel_remap_inverse_cell_cancellation_side(epsilon: float, scale: float, transpose: bool) -> None:
    # Near the join X fixes y = 1 - x/2. Y increases to 2 + h in the left
    # cell and decreases in the right cell, whose derivative is singular.
    e = epsilon
    h = e / 2
    rows, cols = np.indices((5, 5), dtype=np.float32)
    x = cols + 2 * rows
    if scale != 1:
        # The capped grid starts on a flat interior trial instead of an edge probe.
        x = scale * np.minimum(x, 4)
    y = np.zeros_like(x)
    y[0], y[1] = (0, e, 0, h, h), (0, 4, 8, 0, 1)
    field = np.full((5, 5, 2), (-2 * scale, 2), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 4]
    np.testing.assert_array_equal(got, (-3, 0.5))
    u, v = got.astype(np.float64) + (4, 0)
    assert np.hypot(scale * (u + 2 * v - 2), u * (e + (4 - e) * v) - (2 + h)) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_cancellation_plateau(transpose: bool) -> None:
    # The first trial lands on a plateau. For the target (8e, 0) the nonnegative
    # factors must satisfy s = 0 and t = e, placing X at the included low edge.
    e = 2**-30
    rows, cols = np.indices((13, 12), dtype=np.float32)
    s = np.where(cols == 0, 3 / 32, np.where(cols < 5, 9 / 32, 0.5)).astype(np.float32)
    t = np.minimum(rows + 0.5, 1.5)
    field = np.full((13, 12, 2), (8 * e, -4), dtype=np.float32)
    got = _solve_xy(field, 8 * (t - s), 16 * s * t, transpose=transpose)[0, 5]
    np.testing.assert_array_equal(got, np.array((-5.5, -0.5 + e), dtype=np.float32))
    u, v = got.astype(np.float64) + (5.5, 0.5)
    assert np.hypot(8 * (v - 3 * u / 16 - e), 3 * u * v) <= 0.001


def _folded_edge_map(*, plateau: bool) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[0, 20, 31], [0, 20, 31], [16, 20, 23]], dtype=np.float32) / 32
    if plateau:
        x[:, -1] = 5 / 8
    return x, np.indices(x.shape, dtype=np.float32)[0] / 4


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("mirror", (False, True))
@pytest.mark.parametrize("plateau", (False, True))
@pytest.mark.parametrize(("dx", "dy"), ((9 / 16, 1 / 2), (21 / 32, 19 / 32), (21 / 32, 5 / 8)))
def test_subpixel_remap_inverse_cell_folded_edge(
    dx: float,
    dy: float,
    plateau: bool,
    mirror: bool,
    transpose: bool,
) -> None:
    x, y = _folded_edge_map(plateau=plateau)
    field = np.full((*x.shape, 2), (dx, dy), dtype=np.float32)
    grid = x[:, ::-1].copy() if mirror else x
    got = _solve_xy(field, grid, y, transpose=transpose)[0, -1 if mirror else 0]
    if dy == 5 / 8:
        assert np.isnan(got).all()
        return
    # Y fixes the row. Beyond the fold at y=2.25 only the first interval still spans the target.
    knots = x[1].astype(np.float64) + (4 * dy - 1) * (x[2] - x[1])
    assert knots[0] != knots[1] and (knots[0] + knots[1]) / 2 == dx
    sign = -1 if mirror else 1
    np.testing.assert_allclose(got, (sign * 0.5, 4 * dy), rtol=0, atol=1e-5)
    qx, qy = got.astype(np.float64)
    px = (1 - sign * qx) * (qy - 1) / 2 + sign * qx * 5 / 8
    assert np.hypot(px - dx, qy / 4 - dy) <= 0.001


def _folded_corner_map() -> tuple[np.ndarray, np.ndarray]:
    a, b = [0, 16, 16, 16, 32], [24, 24, 24, 23, 25]
    x = np.array([b, b, a, b], dtype=np.float32) / 32
    return x, np.indices(x.shape, dtype=np.float32)[0] / 2


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("dx", "dy"), ((3 / 4, 3 / 8), (95 / 128, 5 / 8), (3 / 4, 5 / 8), (97 / 128, 5 / 8)))
def test_subpixel_remap_inverse_cell_folded_corner(dx: float, dy: float, transpose: bool) -> None:
    x, y = _folded_corner_map()
    field = np.full((*x.shape, 2), (dx, dy), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    # The estimate x=2*dx lands on a plateau. At y=3.25 the last two knots are 99/128 and 93/128.
    expected = 3.5 if dy == 3 / 8 else 3 + (99 - 128 * dx) / 6
    np.testing.assert_allclose(got, (expected, 2 * dy), rtol=0, atol=1e-5)
    qx, shift_y = got.astype(np.float64)
    left, right = x[2, 3:] + shift_y * (x[3, 3:] - x[2, 3:])
    assert np.hypot(left + (qx - 3) * (right - left) - dx, shift_y / 2 - dy) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_folded_coupled(transpose: bool) -> None:
    x, y = _folded_corner_map()
    # Both eliminations are quadratic. At x=3.5 the Y offsets cancel and X is 3/4 on both rows.
    y[:, 3:] += np.array([-1, 1], dtype=np.float32) / 64
    field = np.full((*x.shape, 2), (3 / 4, 5 / 8), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    np.testing.assert_allclose(got, (3.5, 1.25), rtol=0, atol=1e-5)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("dx", (9 / 16, 5 / 8))
def test_subpixel_remap_inverse_cell_terminal_plateau(dx: float, transpose: bool) -> None:
    # The entire row at the initial Y is below the target. At y=2+2/3 the rising segment spans 1/4 to 3/4.
    x = np.array([[0, 4, 18, 18, 18]] * 3 + [[0, 4, 9, 9, 9], [0, 2, 4, 4, 4]], dtype=np.float32) / 16
    y = np.broadcast_to(np.array([0, 1, 2, 5, 8], dtype=np.float32)[:, None] / 4, x.shape).copy()
    got = _solve_xy(np.full((5, 5, 2), (dx, 0.5), dtype=np.float32), x, y, transpose=transpose)[2, 0]
    np.testing.assert_allclose(got, (1 + 2 * (dx - 0.25), 2 / 3), rtol=0, atol=1e-5)


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_overlapping_rows(transpose: bool) -> None:
    # Many intervals on the neighboring rows span the target in X. Only row 2 contributes at y=2.
    knots = np.ceil(np.arange(65, dtype=np.float32) / 2) / 4
    x = np.stack((knots * 4, knots * 4, knots, knots / 4, knots / 4))
    y = np.broadcast_to(np.arange(5, dtype=np.float32)[:, None], x.shape).copy()
    field = np.full((5, 65, 2), (7.375, 0), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 0]
    # The estimate x=29.5 is flat. The interval [58, 59] maps to [7.25, 7.5].
    np.testing.assert_array_equal(got, (58.5, 0))


def _side_map(*, late: bool, folded: bool = True) -> tuple[np.ndarray, np.ndarray]:
    # In row 1 let u=(x+0.5)/2 and v=y-1. The left side is (3v-1, 3*(3v-1)).
    # The other sides give Y=3X+4u for late lookup and Y=3X-4u for an immediate check.
    x = np.array([[-0.5, 0.5], [-0.5, 0.5], [1, -1], [1, 3], [1, 3], [1, 3]], dtype=np.float32)
    y = np.array([[-2.5, -1.5], [-2.5, -1.5], [2, -6], [-6, -28], [-3, -25], [0, -22]], dtype=np.float32)
    if late:
        x[3:] = (1, 1), (0.5, 0.5), (1, 1)
        y[:3] = (-0.5, 4.5), (-0.5, 4.5), (4, 0)
        y[3:] = (0, 1)
    elif not folded:
        x[2], y[2] = (2.5, 3.5), (6.5, 7.5)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("late", "folded"), ((True, True), (False, True), (False, False)))
@pytest.mark.parametrize("epsilon", (0.0, -(2**-60), 2**-60))
def test_subpixel_remap_inverse_cell_inherited_side(
    epsilon: float,
    late: bool,
    folded: bool,
    transpose: bool,
) -> None:
    x, y = _side_map(late=late, folded=folded)
    field = np.full((*x.shape, 2), (-1, epsilon), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[5, 0]
    # At X=0 the sign of u decides membership, even when the shift rounds to -0.5.
    if (epsilon if late else -epsilon) < 0:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, np.array((-0.5, -11 / 3), dtype=np.float32))
    if epsilon == 0:
        # Reflection puts the same exact preimage on the excluded side.
        flipped = _solve_xy(field, x[:, ::-1].copy(), y[:, ::-1].copy(), transpose=transpose)
        assert np.isnan(flipped[5, 1]).all()


def _side_product_map(t: float, factor: int, *, folded: bool, late: bool) -> tuple[np.ndarray, np.ndarray]:
    x, y = _side_map(late=late)
    x[:2], y[:2] = (-1, 2 * t), (-2, -3)
    x[2] = (2.5, 1.5) if folded else (3, 3)
    y[2] = (2, factor * t)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("folded", (False, True))
@pytest.mark.parametrize("late", (False, True))
@pytest.mark.parametrize(
    ("t", "factor", "goal"),
    (
        (0.0, 4, 0.0),
        (2**-60, 2, 0.0),
        (2**-60, 4, 0.0),
        (2**-60, 6, 0.0),
        (-(2**-60), 4, 0.0),
        (2**-60, 4, -(2**-121)),  # An even smaller target changes the sign.
        (2**-29, 4, 0.0),  # The ordinary residual can round to zero after one correction.
    ),
)
def test_subpixel_remap_inverse_cell_inherited_side_product(
    t: float,
    factor: int,
    goal: float,
    *,
    late: bool,
    folded: bool,
    reverse: bool,
    transpose: bool,
) -> None:
    x, y = _side_product_map(t, factor, folded=folded, late=late)
    y = -y if reverse else y
    field = np.full((*x.shape, 2), (-1, -goal if reverse else goal), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[5, 0]
    # At x=-0.5 the directed endpoints are (3, 3-factor*t/2) and (-1.5-t, -1.5).
    # At goal zero the only surviving term for factor=4 is -2*t², for either sign of t.
    side = (3 - 0.75 * factor) * t - 0.5 * factor * t**2 - (4.5 + t) * goal
    if side < 0:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, np.array((-0.5, -11 / 3), dtype=np.float32))
    if t == 0:
        reflected = _solve_xy(field, x[:, ::-1].copy(), y[:, ::-1].copy(), transpose=transpose)
        assert np.isnan(reflected[5, 1]).all()


_FOLDED_SCALES = ((1, 1 / 8), (1, 2**-29), (8192, 2**-53))


def _rounded_zero_map(scale: int, delta: float, t: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[1.5, 2.5], [1, 3], [1.5, 2.5], [1, 1], [1, 3], [1, 3]], dtype=np.float32)
    x[:3] *= scale
    y = np.array([[0, 0], [t, 2], [delta, delta], [0, 0], [-0.25, -0.25], [0, 0]], dtype=np.float32)
    return x, y * scale


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize(("scale", "delta"), _FOLDED_SCALES)
@pytest.mark.parametrize("t", (-(2**-60), 0.0, 2**-60))
def test_subpixel_remap_inverse_cell_inherited_side_rounded_zero(
    scale: int,
    delta: float,
    t: float,
    *,
    reverse: bool,
    transpose: bool,
) -> None:
    x, y = _rounded_zero_map(scale, delta, t)
    y = -y if reverse else y
    field = np.full((*x.shape, 2), (-1, scale if reverse else -scale), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[5, 0]
    # Only (-0.5, 1) reaches X=0 in the first three rows. Its Y differs from the
    # target by 1.5*scale*t, even when the interpolated value rounds to the target.
    if t:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, (-0.5, -4))


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("seam", (False, True))
@pytest.mark.parametrize("t", (0.0, 2**-60))
def test_subpixel_remap_inverse_cell_interior_rounded_zero(t: float, seam: bool, transpose: bool) -> None:
    # The interior proposal (1.5, 2) maps to (0, -1+t/2). The first three rows
    # agree. Moving toward row 3 increases Y at X=0, and lower rows have Y>=-1/4.
    x = np.full((7, 4), (-1, -1, 1, 3), dtype=np.float32)
    y = np.zeros_like(x)
    y[:3] = (-2, -2, t, 2)
    x[3], y[3] = (np.nan, np.nan) if seam else (1, 2)
    y[5] = -0.25
    field = np.full((*x.shape, 2), (-1, -1), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[6, 2]
    if t:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, (-0.5, -4))


def _separated_roots_map(scale: float, t: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[1.5, 2.5], [0.5, 1.5], [-0.5, 0.5], [1, 1], [1, 3], [1, 3]], dtype=np.float32)
    y = np.array([[0, 0], [-t, -2], [1, 1], [2, 2], [0.25, 0.25], [0, 0]], dtype=np.float32)
    return x, y * scale


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("scale", (1.0, -1.0, 2.0**52, -(2.0**52)))
@pytest.mark.parametrize("t", (-(2**-60), 0.0, 2**-60))
def test_subpixel_remap_inverse_cell_separated_roots(t: float, scale: float, transpose: bool) -> None:
    # With u=x+0.5 and v=y-1 the target needs u=v and (1-v)*(2u+t*(1.5-u))=0.
    # At positive t the first query rounds to zero residual but only u=v=1 is in bounds.
    x, y = _separated_roots_map(scale, t)
    field = np.full((*x.shape, 2), (-1, scale), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[5, 0]
    if t > 0 or (t < 0 and abs(scale) > 1):
        # At the larger scale either perturbation exceeds 0.001 px at the initial estimate.
        np.testing.assert_array_equal(got, (0.5, -3))
    else:
        assert tuple(got) in ((-0.5, -4), (0.5, -3))
    if t > 0:
        x[2, 1] = y[2, 1] = np.nan
        assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[5, 0]).all()


def _rejected_pair_map(scale: float, delta: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[4.5, 5.5], [3.5, 4.5], [-2.5, -1.5], [1, 1], [1, 3], [1, 3]], dtype=np.float32)
    y = np.array([[0, 0], [0, -6], [4, 6], [6, 6], [0.75, 0.75], [0, -0.75]], dtype=np.float32) * scale
    y[1, 0] = delta if scale > 0 else -delta
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("scale", (2.0**52, -(2.0**52)))
@pytest.mark.parametrize("delta", (-(2**-8), 0.0, 2**-8))
def test_subpixel_remap_inverse_cell_rejected_pair(scale: float, delta: float, transpose: bool) -> None:
    # With u=x+0.5 and v=y-1, X=0 gives v=1/2+u/6. The center-preferred
    # root rounds to u=0 with source error 3*abs(delta)/4. The other has u=1.5.
    x, y = _rejected_pair_map(scale, delta)
    field = np.full((*x.shape, 2), (-1, 3 * scale), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[5, 0]
    if delta:
        np.testing.assert_array_equal(got, (1, -3.25))
    else:
        assert tuple(got) in ((-0.5, -3.5), (1, -3.25))
    x[2, 1] = y[2, 1] = np.nan
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[5, 0]).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("scale", (2.0**52, -(2.0**52)))
@pytest.mark.parametrize("delta", (-(2**-8), 0.0, 2**-8))
def test_subpixel_remap_inverse_cell_rejected_pair_late(scale: float, delta: float, transpose: bool) -> None:
    # The last three rows make Newton alternate between rows 4 and 6. When the
    # first joint search runs on evaluation 11 there is no prior rejection yet.
    x, y = _rejected_pair_map(scale, delta)
    x = np.vstack((x[:4], np.array([[1, 1], [0.5, 0.5], [1, 1]], dtype=np.float32)))
    y = np.vstack((y[:4], np.full((3, 2), (0, 3 * scale), dtype=np.float32)))
    field = np.full((*x.shape, 2), (-1, 3 * scale), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[6, 0]
    if delta:
        np.testing.assert_array_equal(got, (1, -4.25))
    else:
        assert tuple(got) in ((-0.5, -4.5), (1, -4.25))


def _shifted_seam_map(t: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[0, 1], [-t, 1], [1, 1], [0, 0], [np.nan, np.nan]], dtype=np.float32)
    y = np.array([[0, 0], [1, 1], [2, 2], [3, 4], [np.nan, np.nan]], dtype=np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("t", (-(2**-60), 0.0, 2**-60))
@pytest.mark.parametrize("missing", (False, True))
def test_subpixel_remap_inverse_cell_shifted_seam(t: float, missing: bool, transpose: bool) -> None:
    # The first shift (3t, 3) maps to (0, 3+3t). Only x=0 on this segment
    # reaches the target. The complete cell above supplies the regular inverse.
    x, y = _shifted_seam_map(t)
    if not missing:
        x[4], y[4] = -1, (4, 5)
    field = np.full((*x.shape, 2), (0, 3), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    np.testing.assert_allclose(got, (0, 3), rtol=0, atol=1e-6)
    x[3, 0] = y[3, 0] = np.nan
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, 0]).all()


def _late_shift_bin_map(t: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[3, 2], [3, 2], [-1, -2], [1, 1], [1, 1], [0.5, 0.5], [1, 1]], np.float32)
    y = np.array([[6, t], [6, t], [2, 6], [12, 12], [3, 0], [3, 0], [3, 0]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("orientation", (1, -1))
@pytest.mark.parametrize("t", (-(2**-60), 0.0, 2**-60))
def test_subpixel_remap_inverse_cell_rejected_pair_bin(t: float, orientation: int, transpose: bool) -> None:
    # At X=0 the two roots are x=0 and x=(10+t)/(10-t). At the latter
    # x-1 rounds to zero in the trial, outside the correct stored shift bin.
    x, y = _late_shift_bin_map(t)
    field = np.full((*x.shape, 2), (-1, 3 * orientation), dtype=np.float32)
    got = _solve_xy(field, x, orientation * y, transpose=transpose)[6, 1]
    if t:
        np.testing.assert_array_equal(got, (-1, -4.25))
    else:
        assert tuple(got) in ((-1, -4.25), (0, -4.5))


def _adjacent_seam_map(t: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.full((5, 3), np.nan, dtype=np.float32)
    y = np.full_like(x, np.nan)
    x[:4, :2] = ((0, 2), (0, 2), (-2, 0), (0, 2))
    y[:4, :2] = ((0, 0), (1, 1), (0, 0), (t, 6))
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("continuation", ("missing", "flat", "regular"))
@pytest.mark.parametrize("t", (-(2**-60), 0.0, 2**-60))
def test_subpixel_remap_inverse_cell_shifted_seam_adjacent(t: float, continuation: str, transpose: bool) -> None:
    # Row 3 misses (1,3) by t/2. Between rows 2 and 3 the target is the
    # midpoint of column 1. Column 2 is missing on the other side of it.
    x, y = _adjacent_seam_map(t)
    if continuation != "missing":
        x[4] = x[3]
        y[4] = y[3] if continuation == "flat" else (2, 8, np.nan)
    field = np.full((*x.shape, 2), (1, 3), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    if t == 0 or (continuation == "regular" and t < 0):
        assert tuple(got) in ((0.5, 3), (1, 2.5))
    else:
        np.testing.assert_array_equal(got, (1, 2.5))
        x[2, 1] = y[2, 1] = np.nan
        assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, 0]).all()


def _large_residual_map(scale: float, delta: float, *, convex: bool, mixed: bool) -> tuple[np.ndarray, np.ndarray]:
    x, y = _rejected_pair_map(scale, delta)
    if convex:
        x[0], y[0], y[2] = (0, 1), 3 * scale, (2 * scale, 0)
    if mixed:
        x[1, 0] += 2**-12
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("convex", (False, True))
@pytest.mark.parametrize("mixed", (False, True))
@pytest.mark.parametrize("scale", (2.0**52, -(2.0**52)))
@pytest.mark.parametrize("delta", (-(2**-8), -(2**-10), 2**-10, 2**-8))
def test_subpixel_remap_inverse_cell_hidden_residual(
    scale: float,
    delta: float,
    *,
    convex: bool,
    mixed: bool,
    transpose: bool,
) -> None:
    # The first query (-0.5,1.5) gives the modified corner weight 3/4.
    # Subtract the target analytically before combining small contributions.
    x, y = _large_residual_map(scale, delta, convex=convex, mixed=mixed)
    field = np.full((*x.shape, 2), (-1, 3 * scale), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[5, 0]
    alternative = (0, -5) if convex else (1, -3.25)
    error = 0.75 * np.hypot(float(x[1, 0]) - 3.5, float(y[1, 0]))
    if delta >= 0 and error <= 0.001:
        assert tuple(got) in ((-0.5, -3.5), alternative)
    else:
        np.testing.assert_array_equal(got, alternative)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("scale", (2.0**52, 2.0**60, -(2.0**60)))
def test_subpixel_remap_inverse_cell_hidden_residual_exact(scale: float, transpose: bool) -> None:
    # At (0.5,1.5) all four weights are equal. The opposite large terms
    # cancel, leaving (1+1)/4 even if the two horizontal lerps lost both ones.
    x = np.broadcast_to(np.array([0, 1], dtype=np.float32), (5, 2)).copy()
    y = np.array([[scale, 1], [scale, 1], [-scale, 1], [-1, 5], [0, 6]], dtype=np.float32)
    field = np.full((*x.shape, 2), 0.5, dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[4, 0]
    np.testing.assert_array_equal(got, (0.5, -2.5))


def _late_cancellation_map(scale: float, t: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[0, 0], [0.5, 0.5], [-0.5, -0.5], [0.5, 0.5], [1, 1], [0.5, 0.5], [1, 1]], np.float32)
    y = np.array([[0, 3], [scale, t], [-scale, t], [-2 * scale, -2 * scale], [0, 1], [0, 1], [0, 1]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("orientation", (1, -1))
@pytest.mark.parametrize("second", (False, True))
@pytest.mark.parametrize("t", (2**-24, 2**-23))
def test_subpixel_remap_inverse_cell_late_cancellation(
    orientation: int, t: float, *, second: bool, transpose: bool
) -> None:
    # X=0 forces y=1.5 in the folded cell. The large terms cancel and
    # Y=t*x there, so (0.5,1.5) reaches the target exactly on evaluation 12.
    x, y = _late_cancellation_map(2.0**32, t)
    if not second:
        x[0] = 0.5
    field = np.full((*x.shape, 2), (-1, orientation * t / 2), dtype=np.float32)
    got = _solve_xy(field, x, orientation * y, transpose=transpose)[6, 0]
    if second and got[1] == -6:
        np.testing.assert_allclose(got[0], t / 6, atol=0, rtol=1e-6)
    else:
        np.testing.assert_array_equal(got, (0.5, -4.5))


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("early", (False, True))
@pytest.mark.parametrize("second", (False, True))
@pytest.mark.parametrize("orientation", (1, -1))
def test_subpixel_remap_inverse_cell_fractional_cancellation(
    orientation: int, *, second: bool, early: bool, transpose: bool
) -> None:
    # At y=1.5, Y=3a*x. Unlike the midpoint, the represented inverse
    # has a genuinely nonzero residual even after exact cancellation.
    a = 2**-26
    x, y = _late_cancellation_map(2.0**32, 3 * a)
    if not second:
        x[0] = 0.5
    if early:
        x[4] = 0.5
    field = np.full((*x.shape, 2), (-1, orientation * a), dtype=np.float32)
    got = _solve_xy(field, x, orientation * y, transpose=transpose)[6, 0]
    if second and got[1] == -6:
        np.testing.assert_array_equal(got, (np.float32(a / 3), -6))
    else:
        np.testing.assert_array_equal(got, (np.float32(1 / 3), -4.5))


def _incident_fold_map(e: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[1, -2 * e, np.nan], [1, 0, np.nan], [np.nan, np.nan, 1], [np.nan, 0, 1]], np.float32)
    y = np.array([[-1, e, np.nan], [1, -e, np.nan], [np.nan, np.nan, 1.5], [np.nan, 2.5, 2.5]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("flat", (False, True))
@pytest.mark.parametrize("e", (-(2**-60), 0.0, 2**-60))
def test_subpixel_remap_inverse_cell_incident_fold(e: float, *, flat: bool, reflect: bool, transpose: bool) -> None:
    # A = 1-(1+e)*x and t = 2*y-1 give X = A + e*x*t and Y = A*t.
    # The sole repeated root x = 1/(1+e), y = 1/2 rounds onto the seam.
    x, y = _incident_fold_map(e)
    if flat:
        x[:2, 2], y[:2, 2] = x[:2, 1], y[:2, 1]
    if reflect:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    col = 0 if reflect else 2
    field = np.full((*x.shape, 2), (-1, -2.5), np.float32)
    expected = (1 if reflect else -1, -2.5)
    got = _solve_xy(field, x, y, transpose=transpose)[3, col]
    if e < 0:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, expected)
    x[0, 2 - col] = np.nan
    got = _solve_xy(field, x, y, transpose=transpose)[3, col]
    if e:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, expected)


def _diagonal_fold_map(e: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.full((4, 4), np.nan, np.float32)
    y = x.copy()
    # X = A+B and Y = A*B with A = 1-(1+e)*x and B = 1-(1+e)*y.
    x[:2, :2] = [[2, 1 - e], [1 - e, -2 * e]]
    y[:2, :2] = [[1, -e], [-e, e * e]]
    x[3, 3], y[3, 3] = 2, 2
    x[3, 2], y[3, 2] = 1, 2
    x[2, 3], y[2, 3] = 2, 1
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("e", (-(2**-23), 0.0, 2**-23))
def test_subpixel_remap_inverse_cell_diagonal_fold(e: float, *, reflect: bool, transpose: bool) -> None:
    # Only the diagonal complete cell can prove this solution at the vertex.
    x, y = _diagonal_fold_map(e)
    if reflect:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    col = 0 if reflect else 3
    field = np.full((*x.shape, 2), (-2, -2), np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[3, col]
    expected = (2 if reflect else -2, -2)
    if e < 0:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, expected)
    y[0, 3 - col] = np.nan
    got = _solve_xy(field, x, y, transpose=transpose)[3, col]
    if e:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, expected)


def _initial_seam_map(m: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[0, 1, 2, 3, np.nan], [m, 1, 2, 3, np.nan]], np.float32)
    y = np.array([[0, 0.25, 0.5, 0.75, np.nan], [1, 1, 1, 1, np.nan]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("finite", (False, True))
@pytest.mark.parametrize("m", (5 * 2**-54, 0.0, -6 * 2**-54))
@pytest.mark.parametrize("t", (3 - 2**-22, 3.0, 3 + 2**-22))
def test_subpixel_remap_inverse_cell_initial_seam(
    t: float, m: float, *, finite: bool, reflect: bool, transpose: bool
) -> None:
    # J has rows (1, m) and (1/4, 1). The numerator t*(1-m/4)
    # divided by 1-m/4 gives t exactly. Rounding both first can
    # put the initial query one binary64 spacing past column 3.
    x, y = _initial_seam_map(m)
    if finite:
        x[:, 4], y[:, 4] = 4, 1
    if reflect:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    col = 4 if reflect else 0
    field = np.full((*x.shape, 2), (t, t / 4), np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, col]
    if not finite and t > 3:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, (-t if reflect else t, 0))
    x[0, 1 if reflect else 3] = np.nan
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, col]).all()


def _step_seam_map(h: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[0, 1.5, np.nan]] * 2 + [[7 / 16, 0.5, np.nan]] * 2, np.float32)
    y = np.array([[0, 0, np.nan], [1, 1, np.nan], [2 + h, 2 + h, np.nan], [3 + h, 3 + h, np.nan]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("finite", (False, True))
@pytest.mark.parametrize("h", (0.0, 2**-20, -(2**-20), 2**-13))
@pytest.mark.parametrize("delta", (0.0, 2**-22, -(2**-22)))
def test_subpixel_remap_inverse_cell_step_seam(
    h: float, delta: float, *, finite: bool, reflect: bool, transpose: bool
) -> None:
    # X=7/16+x/16 and Y=y+h. Adding the ordinary correction to 1/3
    # can land a single binary64 spacing beyond the supported seam.
    x, y = _step_seam_map(h)
    if finite:
        x[2:, 2], y[2:, 2] = 9 / 16, y[2:, 1]
    if reflect:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    col = 2 if reflect else 0
    field = np.full((*x.shape, 2), (0.5 + delta, 2.5), np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, col]
    if not finite and delta > 0:
        assert np.isnan(got).all()
    else:
        dx = 1 + 16 * delta
        np.testing.assert_array_equal(got, (-dx if reflect else dx, 2.5 - h))
    x[3, 1] = np.nan
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, col]).all()


def _step_sum_map() -> tuple[np.ndarray, np.ndarray]:
    h = 2**-20
    x = np.array([[0, 25 / 64, 0, -25 / 64, np.nan]] * 2 + [[5 / 16, 6 / 16, 7 / 16, 8 / 16, np.nan]] * 2, np.float32)
    y = np.array([[0] * 4 + [np.nan], [1] * 4 + [np.nan], [2 + h] * 4 + [np.nan], [3 + h] * 4 + [np.nan]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("delta", (0.0, 2**-22, -(2**-22)))
def test_subpixel_remap_inverse_cell_step_sum(delta: float, *, reflect: bool, transpose: bool) -> None:
    # Starting at column 2 gives s = -32/25. Even rounding the exact
    # correction (1-s) before adding s puts the sum above 1 at delta=0.
    x, y = _step_sum_map()
    if reflect:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    field = np.full((*x.shape, 2), (0.5 + delta, 2.5), np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 2]
    if delta > 0:
        assert np.isnan(got).all()
    else:
        dx = 1 + 16 * delta
        np.testing.assert_array_equal(got, (-dx if reflect else dx, 2.5 - 2**-20))


def _vertex_segment_map(e: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[0, 1], [np.nan, 1], [-e, 1], [np.nan, np.nan]], np.float32)
    y = np.array([[0, 0], [np.nan, 1], [2, 2], [np.nan, np.nan]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("complete", (False, True))
@pytest.mark.parametrize("e", (-(2**-60), 0.0, 2**-60))
def test_subpixel_remap_inverse_cell_vertex_segment(
    e: float, *, complete: bool, reflect: bool, transpose: bool
) -> None:
    # The true shift -1/(1+e) rounds to -1. Row 2 supports the
    # solution even though both represented coordinates are integers.
    x, y = _vertex_segment_map(e)
    if complete:
        x[3], y[3] = x[2], 3
    if reflect:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    col = 0 if reflect else 1
    field = np.full((*x.shape, 2), (-1, 2), np.float32)
    expected = (1 if reflect else -1, 2)
    np.testing.assert_array_equal(_solve_xy(field, x, y, transpose=transpose)[0, col], expected)
    if not complete:
        field[..., 1] += 2**-12
        assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, col]).all()
        field[..., 1] = 2
    x[2, col] = y[2, col] = np.nan
    got = _solve_xy(field, x, y, transpose=transpose)[0, col]
    if e:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("left", "right"), ((True, False), (False, True), (True, True), (False, False)))
@pytest.mark.parametrize("e", (-(2**-60), 2**-60))
def test_subpixel_remap_inverse_cell_vertex_neighbor(e: float, *, left: bool, right: bool, transpose: bool) -> None:
    # Both adjacent intervals round to the same vertex. Only a finite
    # segment crossing zero supports the requested endpoint.
    x = np.array([[0, 0, 1], [np.nan, np.nan, 1], [1, -e, 1], [np.nan] * 3], np.float32)
    y = np.array([[0, 0, 0], [np.nan, np.nan, 1], [2, 2, 2], [np.nan] * 3], np.float32)
    if not left:
        x[2, 0] = np.nan
    if not right:
        y[2, 2] = np.nan
    field = np.full((*x.shape, 2), (-1, 2), np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 2]
    if e > 0 and (left or right):
        np.testing.assert_array_equal(got, (-1, 2))
    else:
        assert np.isnan(got).all()


def _fractional_fold_map() -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[1, 23], [1, 23], [0, 22], [2, 24]], np.float32) / 32
    y = np.array([[0, 0], [32, 32], [87, 65], [73, 95]], np.float32) / 32
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("delta", (-(2**-20), 0.0, 2**-20))
def test_subpixel_remap_inverse_cell_fractional_fold(delta: float, *, reflect: bool, transpose: bool) -> None:
    # A=22*x-7 and B=2*(y-2)-1 give A+B=0 and A*B=0 at delta=0.
    # Decreasing Y leaves no solution, increasing it splits the root.
    x, y = _fractional_fold_map()
    y[3, 0] += delta
    field = np.full((*x.shape, 2), (15 / 32 if reflect else -15 / 32, 2.5), np.float32)
    got = _solve_xy(field, 1 - x if reflect else x, y, transpose=transpose)[0, 1]
    if delta < 0:
        assert np.isnan(got).all()
    elif delta == 0:
        np.testing.assert_array_equal(got, (np.float32(-15 / 22), 2.5))
    else:
        u, v = got.astype(np.float64) + (1, -2)
        a, b = 22 * u - 7, 2 * v - 1
        assert -0.5 <= u < 1.5 and 0 <= v < 1.5
        assert np.hypot((a + b) / 32, a * b / 32 + delta * (1 - u) * v) <= 1e-3


def _step_residual_map(m: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[3 * b / 4, -0.25, np.nan], [3 * b / 4, np.nan, np.nan], [m, b, np.nan], [-m, b, np.nan]], np.float32)
    y = np.array([[0, -0.25, np.nan], [0.375, np.nan, np.nan], [-m, -m, np.nan], [m, m, np.nan]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("swap", (False, True))
@pytest.mark.parametrize("finite", (False, True))
@pytest.mark.parametrize("b", (2**-38, 2**-40, 2**-41, -(2**-40)))
def test_subpixel_remap_inverse_cell_step_residual(b: float, *, finite: bool, swap: bool, transpose: bool) -> None:
    # X=M*(1-u)*(1-2*v)+b*u and Y=M*(2*v-1). The true initial
    # value (3*b/4,0) makes the horizontal correction exactly zero.
    m = 2.0**14
    x, y = _step_residual_map(m, b)
    if swap:
        x[[2, 3]], y[[2, 3]] = x[[3, 2]], y[[3, 2]]
    if finite:
        x[2:, 2], y[2:, 2] = x[2:, 1], y[2:, 1]
    field = np.full((*x.shape, 2), (-3 / 16, 0.75), np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    np.testing.assert_array_equal(got, (0.75, 2.5 + (-1 if swap else 1) * 0.375 / m))
    x[2, 0] = y[2, 0] = np.nan
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, 0]).all()


def _rational_seam_map() -> tuple[np.ndarray, np.ndarray]:
    a, b = 1 / 32, 23 / 32
    x = np.array([[a, b], [np.nan, b], [a, b], [np.nan, np.nan]], np.float32)
    y = np.array([[0, 0], [np.nan, 1], [2, 2], [np.nan, np.nan]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("scale", (1, -1))
@pytest.mark.parametrize("neighbor", ("missing", "rising", "flat"))
def test_subpixel_remap_inverse_cell_rational_seam(
    neighbor: str, scale: int, *, reflect: bool, transpose: bool
) -> None:
    # The segment (1+22*x)/32 = 1/4 fixes x=7/22. Evaluating from
    # the right sample gives 1/4 + 2**-54 at the first estimate.
    x, y = _rational_seam_map()
    if neighbor != "missing":
        x[3], y[3] = x[2], 3 if neighbor == "rising" else 2
    if reflect:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    if scale < 0:
        x = 1 - x
    col = 0 if reflect else 1
    field = np.full((*x.shape, 2), (-15 * scale / 32, 2), np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, col]
    np.testing.assert_array_equal(got, (np.float32((15 if reflect else -15) / 22), 2))
    if neighbor == "missing":
        field[..., 1] += 2**-12
        assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, col]).all()
        field[..., 1] = 2
    x[2, 1 - col] = y[2, 1 - col] = np.nan
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, col]).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("slope", (3 / 4, 7 / 8))
def test_subpixel_remap_inverse_cell_rational_strip(slope: float, transpose: bool) -> None:
    # The entire final cell maps to the same segment. Both coordinates
    # of the initial inverse now fall between samples.
    x, y = _rational_seam_map()
    x[3], y[3], y[1, 1] = x[2], 2, slope
    field = np.full((*x.shape, 2), (-15 / 32, 2), np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 1]
    np.testing.assert_array_equal(got, np.float32((-15 / 22, 2 / slope)))
    y[2:] -= 2**-12
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[0, 1]).all()


def _cancelling_slope_map(delta: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.tile(np.arange(2, dtype=np.float32), (7, 1))
    m, b = 2**27, 5 * 2**-28
    y = np.array([[0, 0], [1, 1], [6, 6], [m, b], [b + 2 * delta, m], [5, 5], [4, 4]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("swap", (False, True))
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("delta", (0.0, 2**-27, 2**-26))
def test_subpixel_remap_inverse_cell_cancelling_slope(
    delta: float, sign: int, *, swap: bool, reflect: bool, transpose: bool
) -> None:
    # At x=0.5 the difference between knots 3 and 4 is ±delta.
    # Only y=1.5 reaches 3.5 inside the image. The other hit at 6.5 is excluded.
    x, y = _cancelling_slope_map(delta)
    if swap:
        y[[3, 4]] = y[[4, 3]]
    if reflect:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    col = 0 if reflect else 1
    field = np.full((*x.shape, 2), (-0.5, sign * 3.5), np.float32)
    got = _solve_xy(field, x, sign * y, transpose=transpose)[0, col]
    np.testing.assert_array_equal(got, (0.5 - col, 1.5))
    if not delta:
        y[2] = np.nan
        assert np.isnan(_solve_xy(field, x, sign * y, transpose=transpose)[0, col]).all()
        y[2], y[1] = 6, 0
        assert np.isnan(_solve_xy(field, x, sign * y, transpose=transpose)[0, col]).all()


def _turn_map(height: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.full((7, 4), np.nan, dtype=np.float32)
    y = np.full_like(x, np.nan)
    x[1:3, 1:3] = ((9 * 2**-57, 1), (-4, 0))
    y[1:3, 1:3] = ((height, 1.5), (-6, 1))
    x[4:] = np.array([1.5, 1.5, 2], np.float32)[:, None]
    y[4:] = [0, 1, 2, 3]
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("early", (False, True))
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("height", (0.0, 27 * 2**-58, 15 * 2**-57))
def test_subpixel_remap_inverse_cell_turn(height: float, sign: int, *, early: bool, transpose: bool) -> None:
    # The turn at (1,1) and the side D->A at target B both equal
    # 5*(27*2**-58 - height). Only B reaches the maximum X=1.
    x, y = _turn_map(height)
    if not early:
        x[4] = 2
    field = np.full((*x.shape, 2), (-1, sign * 1.5), dtype=np.float32)
    got = _solve_xy(field, x, sign * y, transpose=transpose)[6, 0]
    np.testing.assert_array_equal(got, (2, -5))
    x[1, 2] = y[1, 2] = np.nan
    assert np.isnan(_solve_xy(field, x, sign * y, transpose=transpose)[6, 0]).all()


def _steep_seam_map(scale: float, center: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.tile(np.arange(3, dtype=np.float32), (3, 1))
    y = np.array([[-scale] * 3, [center, 0, 0], [scale] * 3], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("center", (0, 1))
@pytest.mark.parametrize("power", (50, 60, 110))
def test_subpixel_remap_inverse_cell_steep_seam(
    power: int, center: int, sign: int, *, reflect: bool, transpose: bool
) -> None:
    # The first estimate has dy=1/M. At x=0 this is exact for the affine
    # map. With center=1 the same shift misses the target by 1-1/M.
    scale = 2.0**power
    x, y = _steep_seam_map(scale, center)
    if reflect:
        y = y[::-1].copy()
    field = np.full((*x.shape, 2), (-2, sign), dtype=np.float32)
    got = _solve_xy(field, x, sign * y, transpose=transpose)[1, 2]
    dy = (-1 if reflect else 1) * (1 - center) / scale
    np.testing.assert_allclose(got, (-2, dy), atol=2**-40 / scale, rtol=0)
    assert abs(center + (scale - center) * abs(float(got[1])) - 1) <= 1e-3
    if not center:
        y[0 if reflect else 2, 0] = np.nan
        assert np.isnan(_solve_xy(field, x, sign * y, transpose=transpose)[1, 2]).all()


def _midpoint_map(scale: float, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[-1.5, -1.5, -0.5, -0.5]] * 2 + [[0.5, 0.5, 1.5, 1.5]] * 2 + [[0.5] * 4] * 2 + [[1] * 4], np.float32)
    x[:4] *= scale
    y = np.array([[scale, scale, epsilon, epsilon]] * 2 + [[-scale / 2] * 4] * 2 + [[0, 1, 2, 3]] * 3, np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("early", (False, True))
@pytest.mark.parametrize("orientation", (1, -1))
@pytest.mark.parametrize(("power", "epsilon"), ((10, 2**-30), (20, 2**-40), (20, -(2**-40)), (20, 0.0), (20, 2**-48)))
def test_subpixel_remap_inverse_cell_midpoint(
    power: int, epsilon: float, orientation: int, *, early: bool, transpose: bool
) -> None:
    # X=M*(u+2v-3/2). At u=v=1/2, Y=e/4 and the determinant
    # is -3Me/2. Its square comes entirely from the small terms.
    scale = 2.0**power
    x, y = _midpoint_map(scale, epsilon)
    if not early:
        x[4] = 1
    field = np.full((*x.shape, 2), (-1, orientation * epsilon / 4), dtype=np.float32)
    got = _solve_xy(field, x, orientation * y, transpose=transpose)[6, 0]
    if abs(1.5 * scale * epsilon) <= 1e-8:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, (1.5, -4.5))
        x[1, 1] = y[1, 1] = np.nan
        assert np.isnan(_solve_xy(field, x, orientation * y, transpose=transpose)[6, 0]).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("t", (-(2**-149), 0.0, 2**-149, 2**-80))
def test_subpixel_remap_inverse_cell_midpoint_threshold(t: float, sign: int, *, transpose: bool) -> None:
    # X=x, Y=-t+(gate+t)*y. The upper left cell has area 9/4.
    # Squaring its scaled gate needs more than one binary64 term.
    gate = float(np.float32(1e-8))
    x = np.array([[0, 1, 2]] * 2 + [[0.75] * 3] * 3 + [[1] * 3], np.float32)
    y = np.array([[-t] * 3, [gate] * 3, [1] * 3] + [[0, 1, 2]] * 3, np.float32)
    field = np.full((*x.shape, 2), (-0.5, sign * gate / 2), dtype=np.float32)
    got = _solve_xy(field, x, sign * y, transpose=transpose)[5, 0]
    if t > 0:
        np.testing.assert_array_equal(got, (0.5, -4.5))
    else:
        assert np.isnan(got).all()


def _varying_axis_map(scale: float, t: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.repeat(np.array([scale, scale, -2 * scale, 0.5, 1, 0.5, 1], np.float32)[:, None], 2, axis=1)
    y = np.array([[0, 3], [-scale, t], [2 * scale, t], [4 * scale, 4 * scale], [0, 1], [0, 1], [0, 1]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("early", (False, True))
@pytest.mark.parametrize("orientation", (1, -1))
@pytest.mark.parametrize("factor", (3, 5, -5, 16))
def test_subpixel_remap_inverse_cell_varying_axis(
    factor: int, orientation: int, *, early: bool, transpose: bool
) -> None:
    # In rows 1-2, X=M*(1-3v) and Y=-X*(1-u)+t*u. Only u=1/2,
    # v=1/3 works. Rounding the vertical shift changes the determinant.
    scale, t = 1024.0, factor * 2**-40
    x, y = _varying_axis_map(scale, t)
    if early:
        x[4] = 0.5
    field = np.full((*x.shape, 2), (-1, orientation * t / 2), dtype=np.float32)
    got = _solve_xy(field, x, orientation * y, transpose=transpose)[6, 0]
    if abs(3 * scale * t) <= 1e-8:
        assert np.isnan(got).all()
        return
    np.testing.assert_array_equal(got, (0.5, np.float32(-14 / 3)))
    u, dy = got.astype(np.float64)
    px = scale * (1 - 3 * (5 + dy))
    np.testing.assert_equal(np.hypot(px, -px * (1 - u) + t * u - t / 2), np.sqrt(5) / 4096)
    x[1, 1] = y[1, 1] = np.nan
    assert np.isnan(_solve_xy(field, x, orientation * y, transpose=transpose)[6, 0]).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("early", (False, True))
def test_subpixel_remap_inverse_cell_varying_axis_alternative(*, early: bool, transpose: bool) -> None:
    # The root at y=4/3 is stable, but the determinant drops below
    # the gate at the query reconstructed from its rounded shift.
    # The distinct inverse in row zero must still get verified.
    t = -(2**-38)
    x, y = _varying_axis_map(1024, t)
    x[0] = 0
    if early:
        x[4] = 0.5
    field = np.full((*x.shape, 2), (-1, t / 2), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[6, 0]
    np.testing.assert_array_equal(got, (np.float32(t / 6), -6))


def _tile_corner_map(scale: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[scale, 1, 1], [3 * scale, 0, 0], [3 * scale, 0, 0]] + [[0, 4, 8]] * 4, np.float32)
    y = np.broadcast_to(np.array([1, 3, 3, 1, 1, 0.5, 1], np.float32)[:, None], x.shape).copy()
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("early", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("orientation", (1, -1))
@pytest.mark.parametrize("goal", (-0.8125, -0.75, -0.6875))
def test_subpixel_remap_inverse_cell_tile_corner(
    goal: float, orientation: int, *, reflect: bool, early: bool, transpose: bool
) -> None:
    # Only y=-0.5 reaches zero. On that side X=1.5*x because
    # 1.5*S - 0.5*(3*S) vanishes, including in the outer half-pixel.
    x, y = _tile_corner_map(2.0**60)
    if early:
        y[4] = 0.5
    if reflect:
        x = x[:, ::-1].copy()
    field = np.full((*x.shape, 2), (orientation * goal, -1), dtype=np.float32)
    got = _solve_xy(field, orientation * x, y, transpose=transpose)[6, 2 if reflect else 0]
    if goal < -0.75 or (reflect and goal == -0.75):
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, (np.float32((-goal if reflect else goal) / 1.5), -6.5))


def _same_seam_map(t: float) -> tuple[np.ndarray, np.ndarray]:
    x, y = _adjacent_seam_map(t)
    x[2, :2], y[2, :2] = (0, 2), (-4, 2)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("t", (-(2**-60), 0.0, 2**-60))
@pytest.mark.parametrize("complete", (False, True))
def test_subpixel_remap_inverse_cell_same_seam(t: float, *, complete: bool, transpose: bool) -> None:
    # In the cell above row 3 the true y is 3-t/(8+t), which rounds to
    # the same query as the initial estimate. Only that cell proves it for t>0.
    x, y = _same_seam_map(t)
    if complete:
        x[4, :2], y[4, :2] = (0, 2), (4, 10)
    field = np.full((*x.shape, 2), (1, 3), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    if t < 0 and not complete:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, (0.5, 3))
    if t >= 0:
        x[2, 1] = y[2, 1] = np.nan
        without_upper = _solve_xy(field, x, y, transpose=transpose)[0, 0]
        if t > 0:
            assert np.isnan(without_upper).all()
        else:
            # At t=0 the seam itself suffices even with both adjacent cells incomplete.
            np.testing.assert_array_equal(without_upper, (0.5, 3))


def _origin_seam_map(t: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.tile(np.arange(3, dtype=np.float32), (5, 1))
    y = np.array([[-1, 2, 2.5]] * 3 + [[t, 1.5, 3], [-0.5, 3, 4]], np.float32)
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("complete", (False, True))
@pytest.mark.parametrize("t", (-(2**-60), 0.0, 2**-60, 2**-120))
def test_subpixel_remap_inverse_cell_origin_seam(t: float, *, complete: bool, reflect: bool, transpose: bool) -> None:
    # X fixes x=1/2. The three Y knots there are 1/2, 3/4+t/2 and 5/4.
    # The query rounds to row 3, but the displacement from row 3 survives.
    x, y = _origin_seam_map(t)
    if reflect:
        x = 2 - x
    if not complete:
        x[4, 0] = y[4, 0] = np.nan
    field = np.full((*x.shape, 2), (1.5 if reflect else -1.5, -2.25), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[3, 2]
    if t < 0 and not complete:
        assert np.isnan(got).all()
    else:
        dy = -2 * t / (1 + 2 * t) if t > 0 else -t / (1 - t)
        np.testing.assert_array_equal(got, (-1.5, np.float32(dy)))
    if t > 0:
        x[2, 1] = y[2, 1] = np.nan
        assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[3, 2]).all()


def _hidden_probe_map(scale: float, delta: float, *, overshoot: bool) -> tuple[np.ndarray, np.ndarray]:
    x, y = _rejected_pair_map(scale, delta)
    if overshoot:
        x[4:] = (1, 2)
        y[5, 1] = -3 * scale / 8
    return x[:, ::-1].copy(), y[:, ::-1].copy()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("overshoot", (False, True))
@pytest.mark.parametrize("scale", (2.0**52, -(2.0**52)))
@pytest.mark.parametrize("delta", (-(2**-8), -(2**-10), 2**-10, 2**-8))
def test_subpixel_remap_inverse_cell_hidden_probe(
    scale: float, delta: float, *, overshoot: bool, transpose: bool
) -> None:
    # Both starts probe (1.5,1.5), on the excluded edge with source
    # error 3*abs(delta)/4. The regular root at (0,1.75) remains exact.
    x, y = _hidden_probe_map(scale, delta, overshoot=overshoot)
    field = np.full((*x.shape, 2), (-1, 3 * scale), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[5, 1]
    np.testing.assert_array_equal(got, (-1, -3.25))


def _two_root_map(*, late: bool = False) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[-7 / 8, -5 / 8], [1 / 8, 3 / 8], [1, 2], [1, 2], [1, 2]], dtype=np.float32)
    y = np.array([[0, -0.5], [0, 0.5], [1, 1], [1, 1], [0, 0]], dtype=np.float32)
    if late:
        # Newton alternates between rows 2 and 4 until the penultimate evaluation.
        x[2:] = (1, 1), (0.5, 0.5), (1, 1)
        y[2:] = (0, 1)
    return x, y


def _two_root_volume_map() -> tuple[np.ndarray, np.ndarray, float]:
    # Keep the perturbation in the float32 map even for float16 fields.
    x, y = _two_root_map()
    tiny = 2**-60
    y[:2, 0], y[2:4], y[4] = tiny, 2, 1
    # Along X = 0 solve u*(1.5 - 4*tiny - u) = -4*tiny for the small root.
    slope = 1.5 - 4 * tiny
    u = -8 * tiny / (slope + np.sqrt(slope**2 + 16 * tiny))
    return x, y, u


def _two_root_shift(epsilon: float) -> tuple[float, float]:
    # X = 0 fixes v = 7/8 - u/4. The smaller root of u*(1.5-u) = 4*epsilon
    # stays away from the open right edge even for a subpixel perturbation.
    u = 8 * epsilon / (1.5 + np.sqrt(2.25 - 16 * epsilon))
    return u, 7 / 8 - u / 4 - 4


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("late", (False, True))
@pytest.mark.parametrize("epsilon", (0.0, -(2**-60), 2**-60, 2**-54, 1 / 8))
def test_subpixel_remap_inverse_cell_two_roots(epsilon: float, late: bool, transpose: bool) -> None:
    x, y = _two_root_map(late=late)
    field = np.full((*x.shape, 2), (-1, epsilon), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[4, 0]
    if epsilon == 1 / 8:
        # Both preimages are regular and verifiable.
        assert tuple(got) in ((0.5, -3.25), (1.0, -3.375))
    else:
        np.testing.assert_array_equal(got, np.array(_two_root_shift(epsilon), dtype=np.float32))
    u, v = got.astype(np.float64) + (0, 4)
    assert np.hypot(u / 4 + v - 7 / 8, u * (v - 0.5) - epsilon) <= 0.001


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_two_roots_shifted(transpose: bool) -> None:
    x, y = _two_root_map()
    x, y = x[:, [0, 0, 1]].copy(), y[:, [0, 0, 1]].copy()
    x[2:] = (0.5, 1, 1.5)
    # The first root fits locally but adding the origin rounds it to the excluded x=2.5.
    epsilon = 2**-54
    field = np.full((*x.shape, 2), (-1, epsilon), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[4, 1]
    np.testing.assert_array_equal(got, np.array(_two_root_shift(epsilon), dtype=np.float32))


@pytest.mark.parametrize("transpose", (False, True))
def test_subpixel_remap_inverse_cell_two_roots_support(transpose: bool) -> None:
    x, y = _two_root_map()
    # Along X = 0, the maximum Y is 9/64. There is no other cell with a positive Y at X = 0.
    field = np.full((*x.shape, 2), (-1, 0.25), dtype=np.float32)
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[4, 0]).all()
    field[:] = (-1, 2**-60)
    field[0] = np.nan
    assert np.isnan(_solve_xy(field, x, y, transpose=transpose)[4, 0]).all()

    # At (0, 1) these centered derivatives put the initial step exactly at the fold.
    x[2, 0], y[2, 0] = 9 / 8, 1.5
    field[:] = (-1 / 8, 9 / 64)
    np.testing.assert_array_equal(_solve_xy(field, x, y, transpose=transpose)[1, 0], (0.75, -5 / 16))


def _fixed_piecewise(monkeypatch: pytest.MonkeyPatch, x: np.ndarray, y: np.ndarray) -> A.Compose:
    transform = A.PiecewiseAffine(p=1)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"map_x": x, "map_y": y}),
    )
    return A.Compose([transform], seed=137)


def _nonfinite_corner_inputs(case: str, t: float, corner: float) -> tuple[np.ndarray, np.ndarray]:
    size = 6 if case == "rising" else 4
    grid = np.full((size, size, 2), np.nan, dtype=np.float32)
    field = np.full_like(grid, np.nan)
    if case == "vertex":
        # The complete cell maps (x, y) to (x - txy, y - txy). On its diagonal the maximum is 1 - t.
        # The two outgoing segments meet the diagonal only at the shared vertex.
        grid[0, 0], grid[0, 1], grid[1, 0] = (0, 0), (1, 0), (0, 1)
        grid[1, 1], grid[1, 2], grid[2, 1], grid[2, 2] = (1 - t, 1 - t), (2, 1.25), (1.25, 2), (corner, 1.5)
        field[0, 0] = (1, 1)
    else:
        # Both initial shifts are (0.5, 0). With a missing corner, only X = Y reaches the target X.
        # A positive t moves the target off it by less than the residual limit.
        grid[1, 1], grid[1, 2] = (2, 2), (3, 3)
        if case == "rising":
            grid[2, 1], grid[2, 2], grid[1, 0], grid[0, 1] = (2, 5), (corner, 4), (1, 1 - 4 * t), (2, -1)
            field[2, 2] = (0.5, 0.5 + t)
        else:
            grid[2, 1], grid[2, 2], grid[1, 0], grid[0, 1] = (2, 1), (corner, 2), (1 + 6 * t, 1 + 4 * t), (2, 3)
            field[2, 2] = (0.5 - 1.5 * t, 0.5 - t)
    return grid, field


@pytest.mark.parametrize("case", ("falling", "rising", "vertex"))
@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(
    ("t", "corner"), ((2**-11, np.inf), (2**-11, -np.inf), (2**-11, np.nan), (0, np.inf), (2**-11, 0))
)
def test_subpixel_remap_inverse_cell_nonfinite_corner(
    monkeypatch: pytest.MonkeyPatch, case: str, transpose: bool, t: float, corner: float
) -> None:
    grid, field = _nonfinite_corner_inputs(case, t, corner)
    origin, source = (0, 0) if case == "vertex" else (1, 2)
    expected = np.array((1, 1) if case == "vertex" else (0.5, 0), dtype=np.float32)
    if t and not np.isfinite(corner):
        expected[:] = np.nan
    if transpose:
        grid, field = grid.transpose(1, 0, 2)[..., ::-1], field.transpose(1, 0, 2)[..., ::-1]
        expected = expected[::-1]
    direct = _solve_xy(field, grid[..., 0], grid[..., 1])

    # Mix the same query with a disjoint identity patch containing exact and fractional hits.
    padding = ((0, 3), (0, 3), (0, 0))
    grid = np.pad(grid, padding, constant_values=np.nan)
    field = np.pad(field, padding, constant_values=np.nan)
    size = len(grid)
    y, x = np.mgrid[size - 3 : size, size - 3 : size]
    grid[-3:, -3:] = np.stack((x, y), axis=-1)
    field[-3:, -3:] = (0.25, -0.25)
    field[-2, -2] = 0
    compose = _fixed_piecewise(monkeypatch, grid[..., 0], grid[..., 1])
    image = np.zeros((size, size, 1), dtype=np.uint8)
    mixed = compose(image=image, displacement=field)["displacement"]
    lifted = np.full((2, size, size, 3), np.nan, dtype=np.float32)
    lifted[0, source, source] = (*field[source, source], 1)
    lifted[1, source, source] = (0, 0, -2)
    slices = compose(volume=np.stack((image, image)), displacement3d=lifted)["displacement3d"]

    np.testing.assert_array_equal(mixed[-2:, -2:], field[-2:, -2:])
    np.testing.assert_array_equal(slices[1, origin, origin], (0, 0, -2))
    np.testing.assert_array_equal(direct[origin, origin], expected)
    np.testing.assert_array_equal(mixed[origin, origin], expected)
    np.testing.assert_array_equal(slices[0, origin, origin], (*expected, 1 if np.isfinite(expected[0]) else np.nan))


def _checked_displacement(result: np.ndarray | torch.Tensor, source: np.ndarray | torch.Tensor) -> np.ndarray:
    assert type(result) is type(source)
    assert result.shape == source.shape
    assert result.dtype == source.dtype
    if isinstance(result, torch.Tensor):
        assert result.device.type == "cpu"
        return np.moveaxis(result.numpy(), 0, -1)
    return result


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
def test_subpixel_route_translation_fractional(monkeypatch: pytest.MonkeyPatch, dtype: type[np.generic]) -> None:
    y, x = np.mgrid[:5, :8].astype(np.float32)
    compose = _fixed_piecewise(monkeypatch, x + 0.25, y + 0.25)
    field = np.full((5, 16, 2), (0.5, -0.25), dtype=dtype)[:, ::2]
    field[0, 0, 0] = -0.5
    field[1:3, 2:4] = np.nan
    field.flags.writeable = False
    before = field.copy()

    got = compose(image=np.zeros((5, 8, 1), np.uint8), displacement=field)["displacement"]

    expected = np.full_like(field, (0.5, -0.25))
    expected[0, 0, 0] = -0.0625  # The first sample has weight 9/16.
    expected[1, 2] = np.nan  # All four source vectors are missing.
    expected[:, -1] = np.nan  # The endpoint is on the excluded right edge.
    np.testing.assert_array_equal(got, expected, strict=True)
    np.testing.assert_array_equal(field, before)
    assert not np.shares_memory(got, field)


@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("col", (0, 1))
@pytest.mark.parametrize("e", (2**-53, 2**-54, 0.0, -(2**-54)))
def test_subpixel_route_translation_rounding(
    monkeypatch: pytest.MonkeyPatch, e: float, col: int, dtype: type[np.generic], *, tensor: bool
) -> None:
    y, x = np.mgrid[:3, :3].astype(np.float32)
    x[:, 0] = e
    compose = _fixed_piecewise(monkeypatch, x, y)
    image = np.arange(9, dtype=np.uint8).reshape(3, 3, 1)
    offset = (-0.5 - col, 0.25)
    field = np.full((3, 3, 2), offset, dtype=dtype)
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    result = compose(image=image, displacement=source)
    np.testing.assert_array_equal(result["image"], image)
    got = _checked_displacement(result["displacement"], source)
    expected = np.array([offset, offset], dtype=dtype)
    if e > 0:
        expected[0] = np.nan
    np.testing.assert_array_equal(got[1, col : col + 2], expected)

    volume = np.stack((image, image))
    lifted = np.empty((2, 3, 3, 3), dtype=dtype)
    lifted[0], lifted[1] = (*offset, 1), (*offset, -2)
    source = torch.from_numpy(np.moveaxis(lifted, -1, 0)) if tensor else lifted
    result = compose(volume=volume, displacement3d=source)
    slices = _checked_displacement(result["displacement3d"], source)
    np.testing.assert_array_equal(slices[:, 1, col + 1], [(*offset, 1), (*offset, -2)])
    if e > 0:
        assert np.isnan(slices[:, 1, col]).all()
    else:
        np.testing.assert_array_equal(slices[:, 1, col], [(*offset, 1), (*offset, -2)])


_CANCELLATION_CORNERS = {
    "cancellation": (2**-26, 1),
    "cancellation_positive": (2**-5 + 2**-26, 1),
    "cancellation_scaled": (2**-8, 1 + 5 * 2**-22),
}


@pytest.mark.parametrize(
    "case",
    (
        "derivative",
        "shared",
        "edge",
        "plateau",
        "corner",
        "narrow",
        "inherited_side",
        "two_roots",
        *_CANCELLATION_CORNERS,
    ),
)
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("tensor", (False, True))
def test_subpixel_route_inverse_cell_recovery(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    dtype: type[np.generic],
    tensor: bool,
) -> None:
    if case in {"derivative", "shared"}:
        shared = case == "shared"
        x, y = _plateau_support_map((3, 4 if shared else 5))
        dx, shift = (9 / 16, 17 / 12) if shared else (5 / 8, 1.5)
        origin, offset, expected = (2, 2), (dx, 0), (shift, 0)
        source_rows, pixel, ramp = slice(2, 3), origin, 4
    elif case == "inherited_side":
        x, y = _side_map(late=True)
        origin, offset, expected = (5, 0), (-1, 0), (-0.5, -11 / 3)
        source_rows, pixel, ramp = slice(0, 1), origin, 16
    elif case == "two_roots":
        x, y, u = _two_root_volume_map()
        origin, offset, expected = (4, 0), (-1, -1), (u, 7 / 8 - u / 4 - 4)
        source_rows, pixel, ramp = slice(1, 2), origin, 16
    elif case in _CANCELLATION_CORNERS:
        x, y = _pinched_corner_map(*_CANCELLATION_CORNERS[case])
        origin, offset, expected = (0, 3), (-4, 1), (-3.5, -0.5)
        source_rows, pixel, ramp = slice(0, 1), origin, 64
    elif case == "narrow":
        # A larger delta keeps the half-precision displacement distinct from -0.5.
        delta = 2**-24 if dtype is np.float32 else 2**-11
        u, v = _narrow_fold_map(4, delta)
        x, y = v.T.copy(), u.T.copy()
        origin, offset, expected = (0, 0), (0.5, -0.5 + delta / 2), (2, 0.5)
        source_rows, pixel, ramp = slice(0, 2), (0, 1), 4
    elif case == "corner":
        x, y = _folded_corner_map()
        origin, offset, expected = (2, 0), (3 / 4, 5 / 8), (3.5, 1.25)
        source_rows, pixel, ramp = slice(1, 2), (0, 0), 12
    else:
        x, y = _folded_edge_map(plateau=case == "plateau")
        origin, offset, expected = (0, 0), (21 / 32, 19 / 32), (0.5, 19 / 8)
        source_rows, pixel, ramp = slice(0, 1), (0, 1), 10

    compose = _fixed_piecewise(monkeypatch, x, y)
    row = 16 * np.arange(x.shape[1], dtype=np.uint8)
    volume = np.broadcast_to(row[None, None, :, None], (2, *x.shape, 1)).copy()
    field = np.empty((2, *x.shape, 3), dtype=dtype)
    field[0], field[1] = (*offset, 1), (*offset, -2)
    original = field.copy()
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    result = compose(volume=volume, displacement3d=source)
    np.testing.assert_array_equal(result["volume"][:, pixel[0], pixel[1], 0], (ramp, ramp))
    got = _checked_displacement(result["displacement3d"], source)
    np.testing.assert_array_equal(field, original)
    stored = np.array(((*expected, 1), (*expected, -2)), dtype=dtype)
    np.testing.assert_array_equal(got[:, origin[0], origin[1]], stored)

    # Remove the contributing samples on just one plane. Both containers share the field's storage.
    field[0, source_rows, 4 if case in _CANCELLATION_CORNERS else slice(None)] = np.nan
    masked = _checked_displacement(compose(volume=volume, displacement3d=source)["displacement3d"], source)
    assert np.isnan(masked[0, origin[0], origin[1]]).all()
    np.testing.assert_array_equal(masked[1, origin[0], origin[1]], stored[1])


@pytest.mark.parametrize(
    ("case", "late", "epsilon"),
    [
        ("two_roots", False, 2**-60),
        ("two_roots", False, 2**-54),
        ("two_roots", True, 2**-60),
        ("two_roots", True, 2**-54),
        ("inherited_side", True, 0.0),
        ("inherited_side", False, 2**-60),
    ],
)
@pytest.mark.parametrize("tensor", (False, True))
def test_subpixel_route_inverse_cell_recovery_image(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    epsilon: float,
    late: bool,
    tensor: bool,
) -> None:
    if case == "two_roots":
        x, y = _two_root_map(late=late)
        expected = _two_root_shift(epsilon)
    else:
        x, y = _side_map(late=late)
        expected = (-0.5, -11 / 3) if late else (np.nan, np.nan)
    compose = _fixed_piecewise(monkeypatch, x, y)
    image = np.broadcast_to(np.array([0, 16], dtype=np.uint8), x.shape).copy()
    field = np.full((*x.shape, 2), (-1, epsilon), dtype=np.float32)
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    result = compose(image=image, displacement=source)
    assert result["image"][-1, 0] == 16
    got = _checked_displacement(result["displacement"], source)
    np.testing.assert_array_equal(got[-1, 0], np.array(expected, dtype=np.float32))


def _check_side_volume(
    compose: A.Compose,
    dtype: type[np.generic],
    offset_y: float,
    expected_y: float | None,
    *,
    tensor: bool,
    expected_x: float = -0.5,
) -> None:
    field = np.empty((2, 6, 2, 3), dtype=dtype)
    field[0], field[1] = (-1, offset_y, 1), (-1, offset_y, -2)
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    volume = np.broadcast_to(np.array([0, 16], dtype=np.uint8)[None, None, :, None], (2, 6, 2, 1)).copy()
    result = compose(volume=volume, displacement3d=source)
    np.testing.assert_array_equal(result["volume"][:, 5, 0, 0], (16, 16))
    got = _checked_displacement(result["displacement3d"], source)[:, 5, 0]
    if expected_y is None:
        assert np.isnan(got).all()
        return
    expected = np.array([(expected_x, expected_y, 1), (expected_x, expected_y, -2)], dtype=dtype)
    np.testing.assert_array_equal(got, expected)
    field[0, 0, 1] = np.nan
    masked = _checked_displacement(compose(volume=volume, displacement3d=source)["displacement3d"], source)
    assert np.isnan(masked[0, 5, 0]).all()
    np.testing.assert_array_equal(masked[1, 5, 0], expected[1])


@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("folded", (False, True))
def test_subpixel_route_inverse_cell_inherited_side_product(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.generic],
    *,
    tensor: bool,
    folded: bool,
) -> None:
    for factor in (4, 2):
        x, y = _side_product_map(2**-60, factor, folded=folded, late=True)
        compose = _fixed_piecewise(monkeypatch, x, y)
        _check_side_volume(compose, dtype, 0, None if factor == 4 else -11 / 3, tensor=tensor)


@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize(("scale", "delta"), _FOLDED_SCALES)
def test_subpixel_route_inverse_cell_inherited_side_rounded_zero(
    monkeypatch: pytest.MonkeyPatch,
    scale: int,
    delta: float,
    dtype: type[np.generic],
    *,
    tensor: bool,
) -> None:
    for t in (2**-60, -(2**-60), 0.0):
        x, y = _rounded_zero_map(scale, delta, t)
        compose = _fixed_piecewise(monkeypatch, x, y)
        _check_side_volume(compose, dtype, -scale, None if t else -4, tensor=tensor)


@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("scale", (-1.0, 1.0))
def test_subpixel_route_inverse_cell_separated_roots(
    monkeypatch: pytest.MonkeyPatch,
    scale: float,
    dtype: type[np.generic],
    *,
    tensor: bool,
) -> None:
    x, y = _separated_roots_map(scale, 2**-60)
    _check_side_volume(_fixed_piecewise(monkeypatch, x, y), dtype, scale, -3, tensor=tensor, expected_x=0.5)


@pytest.mark.parametrize("tensor", (False, True))
def test_subpixel_route_inverse_cell_rejected_pair(monkeypatch: pytest.MonkeyPatch, *, tensor: bool) -> None:
    scale = 2.0**52
    x, y = _rejected_pair_map(scale, 2**-8)
    _check_side_volume(_fixed_piecewise(monkeypatch, x, y), np.float32, 3 * scale, -3.25, tensor=tensor, expected_x=1)


@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
def test_subpixel_route_inverse_cell_shifted_seam(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.generic],
    *,
    tensor: bool,
) -> None:
    x, y = _shifted_seam_map(2**-60)
    compose = _fixed_piecewise(monkeypatch, x, y)
    volume = np.broadcast_to(np.array([0, 16], dtype=np.uint8), (2, 5, 2))[..., None].copy()
    field = np.empty((2, 5, 2, 3), dtype=dtype)
    field[0], field[1] = (0, 3, 1), (0, 3, -2)
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    result = compose(volume=volume, displacement3d=source)
    np.testing.assert_array_equal(result["volume"][:, 0, 0, 0], (0, 0))
    expected = np.array([(0, 3, 1), (0, 3, -2)], dtype=dtype)
    np.testing.assert_array_equal(_checked_displacement(result["displacement3d"], source)[:, 0, 0], expected)
    field[0, 0, 0] = np.nan
    masked = _checked_displacement(compose(volume=volume, displacement3d=source)["displacement3d"], source)
    assert np.isnan(masked[0, 0, 0]).all()
    np.testing.assert_array_equal(masked[1, 0, 0], expected[1])


def _shifted_pair_case(
    case: str, dtype: type[np.generic]
) -> tuple[np.ndarray, np.ndarray, int, int, tuple[float, float], tuple[float, float]]:
    if case == "incident":
        return (*_incident_fold_map(2**-60), 3, 2, (-1, -2.5), (-1, -2.5))
    if case == "diagonal":
        return (*_diagonal_fold_map(2**-23), 3, 3, (-2, -2), (-2, -2))
    if case in {"step", "sum"}:
        x, y = _step_seam_map(2**-20) if case == "step" else _step_sum_map()
        return x, y, 0, 0 if case == "step" else 2, (0.5, 2.5), (1, dtype(2.5 - 2**-20))
    if case == "vertex":
        return (*_vertex_segment_map(2**-60), 0, 1, (-1, 2), (-1, 2))
    if case == "fractional":
        return (*_fractional_fold_map(), 0, 1, (-15 / 32, 2.5), (dtype(np.float32(-15 / 22)), 2.5))
    return _shifted_pair_search_case(case, dtype)


def _shifted_pair_search_case(
    case: str, dtype: type[np.generic]
) -> tuple[np.ndarray, np.ndarray, int, int, tuple[float, float], tuple[float, float]]:
    scale = 2.0**52
    if case == "initial":
        return (*_initial_seam_map(5 * 2**-54), 0, 0, (3, 0.75), (3, 0))
    if case == "residual":
        return (*_step_residual_map(2.0**14, 2**-40), 0, 0, (-3 / 16, 0.75), (0.75, dtype(2.5 + 3 * 2**-17)))
    if case == "late":
        x, y = _late_shift_bin_map(2**-60)
        row, col, offset, expected = 6, 1, (-1, 3), (-1, -4.25)
    elif case == "adjacent":
        x, y = _adjacent_seam_map(2**-60)
        row, col, offset, expected = 0, 0, (1, 3), (1, 2.5)
    elif case == "same":
        x, y = _same_seam_map(2**-60)
        row, col, offset, expected = 0, 0, (1, 3), (0.5, 3)
    elif case == "cancel":
        x, y = _late_cancellation_map(2.0**32, 2**-24)
        row, col, offset, expected = 6, 0, (-1, 2**-25), (0.5, -4.5)
    elif case == "third":
        x, y = _late_cancellation_map(2.0**32, 3 * 2**-26)
        x[0] = 0.5
        row, col, offset, expected = 6, 0, (-1, 2**-26), (np.float32(1 / 3), -4.5)
    elif case == "rational":
        return (*_rational_seam_map(), 0, 1, (-15 / 32, 2), (dtype(np.float32(-15 / 22)), 2))
    elif case == "slope":
        return (*_cancelling_slope_map(0), 0, 1, (-0.5, 3.5), (-0.5, 1.5))
    elif case == "turn":
        x, y = _turn_map(15 * 2**-57)
        row, col, offset, expected = 6, 0, (-1, 1.5), (2, -5)
    elif case in ("steep", "affine"):
        center = int(case == "steep")
        x, y = _steep_seam_map(2.0**60, center)
        row, col, offset, expected = 1, 2, (-2, 1), (-2, 0 if dtype == np.float16 else (1 - center) * 2**-60)
    elif case == "midpoint":
        x, y = _midpoint_map(2.0**20, 2**-40)
        row, col, offset, expected = 6, 0, (-1, 2**-42), (1.5, -4.5)
        if dtype == np.float16:
            y[6, 0] = 2**-42
            offset = (-1, 0)
    elif case == "origin":
        x, y = _origin_seam_map(2**-60)
        row, col, offset, expected = 3, 2, (-1.5, -2.25), (-1.5, 0 if dtype == np.float16 else -(2**-59))
    elif case == "varying":
        x, y = _varying_axis_map(1024, 5 * 2**-40)
        row, col, offset, expected = 6, 0, (-1, 5 * 2**-41), (0.5, np.float32(-14 / 3))
    elif case == "corner":
        x, y = _tile_corner_map(2.0**60)
        row, col, offset, expected = 6, 0, (-0.75, -1), (-0.5, -6.5)
    elif case == "closed":
        x, y = _large_residual_map(scale, -(2**-10), convex=True, mixed=False)
        row, col, offset, expected = 5, 0, (-1, 3 * scale), (0, -5)
    else:
        x, y = _hidden_probe_map(scale, -(2**-8), overshoot=True)
        row, col, offset, expected = 5, 1, (-1, 3 * scale), (-1, -3.25)
    return x, y, row, col, offset, expected


@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize(
    ("case", "dtype"),
    (
        ("late", np.float16),
        ("late", np.float32),
        ("adjacent", np.float16),
        ("adjacent", np.float32),
        ("same", np.float16),
        ("same", np.float32),
        ("cancel", np.float32),
        ("third", np.float32),
        ("varying", np.float32),
        ("incident", np.float16),
        ("incident", np.float32),
        ("diagonal", np.float16),
        ("diagonal", np.float32),
        ("initial", np.float16),
        ("initial", np.float32),
        ("step", np.float16),
        ("step", np.float32),
        ("sum", np.float16),
        ("sum", np.float32),
        ("vertex", np.float16),
        ("vertex", np.float32),
        ("fractional", np.float16),
        ("fractional", np.float32),
        ("residual", np.float16),
        ("residual", np.float32),
        ("rational", np.float16),
        ("rational", np.float32),
        ("slope", np.float16),
        ("slope", np.float32),
        ("turn", np.float16),
        ("turn", np.float32),
        ("steep", np.float16),
        ("steep", np.float32),
        ("affine", np.float16),
        ("affine", np.float32),
        ("midpoint", np.float16),
        ("midpoint", np.float32),
        ("origin", np.float16),
        ("origin", np.float32),
        ("corner", np.float16),
        ("corner", np.float32),
        ("closed", np.float32),
        ("probe", np.float32),
    ),
)
def test_subpixel_route_inverse_cell_shifted_pair(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    dtype: type[np.generic],
    *,
    tensor: bool,
) -> None:
    x, y, row, col, offset, expected = _shifted_pair_case(case, dtype)
    compose = _fixed_piecewise(monkeypatch, x, y)
    image = np.arange(x.size, dtype=np.uint8).reshape((*x.shape, 1))
    field = np.full((*x.shape, 2), offset, dtype=dtype)
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    result = compose(image=image, displacement=source)
    np.testing.assert_array_equal(_checked_displacement(result["displacement"], source)[row, col], expected)
    source_y, source_x = int(y[row, col]), int(x[row, col])
    assert result["image"][row, col, 0] == cv2.remap(image, x, y, cv2.INTER_LINEAR)[row, col]
    volume = np.stack((image, image))
    lifted = np.empty((2, *x.shape, 3), dtype=dtype)
    lifted[0], lifted[1] = (*offset, 1), (*offset, -2)
    source = torch.from_numpy(np.moveaxis(lifted, -1, 0)) if tensor else lifted
    result = compose(volume=volume, displacement3d=source)
    got = _checked_displacement(result["displacement3d"], source)[:, row, col]
    np.testing.assert_array_equal(got, [(*expected, 1), (*expected, -2)])
    # Mask every contributor to the fractional sample on just the first plane.
    lifted[0, source_y : int(np.ceil(y[row, col])) + 1, source_x : int(np.ceil(x[row, col])) + 1] = np.nan
    masked = _checked_displacement(compose(volume=volume, displacement3d=source)["displacement3d"], source)
    assert np.isnan(masked[0, row, col]).all()
    np.testing.assert_array_equal(masked[1, row, col], (*expected, -2))


@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("convex", (False, True))
def test_subpixel_route_inverse_cell_hidden_residual(
    monkeypatch: pytest.MonkeyPatch, *, convex: bool, tensor: bool
) -> None:
    scale = 2.0**52
    x, y = _large_residual_map(scale, 2**-8, convex=convex, mixed=not convex)
    dx, dy = (0.0, -5.0) if convex else (1.0, -3.25)
    _check_side_volume(_fixed_piecewise(monkeypatch, x, y), np.float32, 3 * scale, dy, tensor=tensor, expected_x=dx)


def test_subpixel_route_inverse_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = _inverse_cell_map()
    compose = _fixed_piecewise(monkeypatch, x, y)
    volume = np.broadcast_to(32 * np.arange(5, dtype=np.uint8)[None, None, :, None], (2, 5, 5, 1)).copy()
    field = np.full((2, 5, 5, 3), np.nan, dtype=np.float32)
    field[0, 0], field[1, 0] = (7 / 8, 6 / 8, 1), (7 / 8, 6 / 8, -2)
    result = compose(volume=volume, displacement3d=field)
    np.testing.assert_array_equal(result["volume"][:, 0, 1, 0], (56, 56))
    got = result["displacement3d"]
    assert np.isnan(got[:, -1, 0]).all()
    np.testing.assert_allclose(got[:, 0, 0], ((3, 2.5, 1), (3, 2.5, -2)), rtol=0, atol=1e-5)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("row", ("flat", "missing", "rising", "unsupported"))
@pytest.mark.parametrize("dx", (-0.5, 0.5, 0.75))
def test_subpixel_remap_inverse_cell_grid_plateau_fraction(dx: float, row: str, transpose: bool) -> None:
    knots = np.array([0, 1.5, 1.5, 3], dtype=np.float32)
    x, y = np.meshgrid(knots, knots)
    if row == "missing":
        x[2] = y[2] = np.nan
    elif row == "rising":
        y[2] = 2
    elif row == "unsupported":
        x[1, 1] = y[1, 1] = np.nan
        x[2] = y[2] = np.nan
    field = np.full((4, 4, 2), (dx, 1.5), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    if row == "unsupported":
        assert np.isnan(got).all()
    else:
        # At y=1 the full supported segment is (1.5x, 1.5), including x=-1/3.
        np.testing.assert_array_equal(got, np.array((dx / 1.5, 1), dtype=np.float32))


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("t", (-(2**-60), 0.0, 2**-60))
def test_subpixel_remap_inverse_cell_repeated_fraction(t: float, transpose: bool) -> None:
    # At t=0 the first cell gives x+y=2/3, xy=1/9 and a repeated root at (1/3, 1/3).
    # Raising X at (0, 0) makes the goal impossible. Lowering it splits the root.
    # All three ordinary queries round to the same mapped value.
    x = 0.75 * np.indices((3, 3), dtype=np.float32).sum(axis=0)
    x[0, 0] = t
    y = np.array([[0.375] * 3, [0.375, 1.5, 2.625], [0.375, 1.125, 1.125]], dtype=np.float32)
    field = np.full((3, 3, 2), -1, dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[1, 1]
    if t > 0:
        assert np.isnan(got).all()
    else:
        np.testing.assert_array_equal(got, np.full(2, -2 / 3, dtype=np.float32))


def test_subpixel_route_inverse_cell_grid_plateau_raster() -> None:
    grid = A.GridDistortion(num_steps=2, normalized=False, distort_range=(-0.25, -0.25), p=1)
    image = np.broadcast_to(16 * np.arange(4, dtype=np.uint8), (4, 4)).copy()
    field = np.full((4, 4, 2), (0.5, 1.5), dtype=np.float32)
    result = A.Compose([grid], seed=137)(image=image, displacement=field)
    # Both axes use identical steps. The ramp records their quarter-pixel knots
    # exactly, whether consecutive grid intervals share their boundary sample or not.
    knots = result["image"][0].astype(np.float64) / 16
    endpoint = result["displacement"][0, 0]
    np.testing.assert_allclose(np.interp(endpoint, np.arange(4), knots), (0.5, 1.5), rtol=0, atol=1e-6)


@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("dx", (-0.5, 0.5, 0.75))
def test_subpixel_route_inverse_cell_grid_plateau_fraction(
    monkeypatch: pytest.MonkeyPatch,
    dx: float,
    dtype: type[np.generic],
    *,
    tensor: bool,
) -> None:
    # Keep the shared plateau in this test even if the grid generator changes.
    grid = A.GridDistortion(num_steps=2, normalized=False, distort_range=(-0.25, -0.25), p=1)
    knots = np.array([0, 1.5, 1.5, 3], dtype=np.float32)
    x, y = np.meshgrid(knots, knots)
    monkeypatch.setattr(
        grid,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"map_x": x, "map_y": y}),
    )
    compose = A.Compose([grid], seed=137)
    image = np.broadcast_to(16 * np.arange(4, dtype=np.uint8), (4, 4)).copy()
    field = np.full((4, 4, 2), (dx, 1.5), dtype=dtype)
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    result = compose(image=image, displacement=source)
    assert result["image"][0, 1] == 24
    got = _checked_displacement(result["displacement"], source)
    np.testing.assert_array_equal(got[0, 0], np.array((dx / 1.5, 1), dtype=dtype))

    volume = np.stack((image, image))[..., None]
    planes = np.empty((2, 4, 4, 3), dtype=dtype)
    planes[0], planes[1] = (dx, 1.5, 1), (dx, 1.5, -2)
    slices = torch.from_numpy(np.moveaxis(planes, -1, 0)) if tensor else planes
    result = compose(volume=volume, displacement3d=slices)
    np.testing.assert_array_equal(result["volume"][:, 0, 1, 0], (24, 24))
    expected = np.array([(dx / 1.5, 1, 1), (dx / 1.5, 1, -2)], dtype=dtype)
    np.testing.assert_array_equal(_checked_displacement(result["displacement3d"], slices)[:, 0, 0], expected)
    planes[0, 0, 0] = np.nan
    masked = _checked_displacement(compose(volume=volume, displacement3d=slices)["displacement3d"], slices)
    assert np.isnan(masked[0, 0, 0]).all()
    np.testing.assert_array_equal(masked[1, 0, 0], expected[1])


_PLATEAU_GRIDS = (
    (0, 16, 16, 31, 31, 241, 241, 257, 257, 279, 279, 305),
    (0, 16, 16, 31, 31, 56, 56, 312, 312, 344, 344, 408),
)


@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("offset", (-5 / 16, -6 / 16, -7 / 16))
def test_subpixel_remap_grid_plateau_corner(offset: float, reflect: bool) -> None:
    knots = np.array([0, 1, 1, 5, 5, 6], dtype=np.float32) / 4
    if reflect:
        knots = knots[::-1]
    x, y = np.meshgrid(knots, knots)
    field = np.full((6, 6, 2), offset, dtype=np.float32)
    origin = 3 if reflect else 2
    got = _solve_xy(field, x, y)[origin, origin]
    # Both initial slopes are 1/2. Both estimates land on plateaus.
    # The outer segments have slope 1/4 and extend half a pixel past their centers.
    root = 1 + 4 * offset
    endpoint = 5 - root if reflect else root
    if -0.5 <= endpoint < 5.5:
        np.testing.assert_array_equal(got, (endpoint - origin, endpoint - origin))
    else:
        assert np.isnan(got).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("knots", "left"), zip(_PLATEAU_GRIDS, (4, 6), strict=True))
def test_subpixel_remap_grid_plateau(knots: tuple[int, ...], left: int, transpose: bool) -> None:
    # At 136/256 the full steps visit 8.5, 2.5 and 10. Bisecting the reversal hits the flat cell at 5.5.
    x, y = np.meshgrid(np.array(knots, dtype=np.float32) / 256, np.arange(6, dtype=np.float32))
    field = np.zeros((6, 12, 2), dtype=np.float32)
    field[:, :, 0] = np.array([8, 136, 138, 140, 143, knots[-1] + (knots[-1] - knots[-2]) / 2])[:, None] / 256
    got = _solve_xy(field, x, y, transpose=transpose)[:, 0]
    np.testing.assert_array_equal(got[0], (0.5, 0))
    assert np.isnan(got[-1]).all()  # The last segment reaches this target at the excluded edge 11.5.
    targets = field[1:-1, 0, 0].astype(np.float64)
    expected = left + (256 * targets - knots[left]) / (knots[left + 1] - knots[left])
    np.testing.assert_allclose(got[1:-1, 0], expected, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(got[1:-1, 1], 0)
    residual = np.interp(got[1:-1, 0], np.arange(12), x[0]) - targets
    assert np.max(np.abs(residual)) <= 0.001


@pytest.mark.parametrize(
    ("knots", "dx", "expected"),
    (
        ((0, 32, 32, 192, 192, 220, 220, 476), 9 / 16, 2.7),
        (_PLATEAU_GRIDS[0], 17 / 32, 4.5),
        (_PLATEAU_GRIDS[1], 17 / 32, 6.3125),
    ),
)
def test_subpixel_route_grid_plateau(
    monkeypatch: pytest.MonkeyPatch,
    knots: tuple[int, ...],
    dx: float,
    expected: float,
) -> None:
    height, width = len(knots) // 2, len(knots)
    grid = A.GridDistortion(num_steps=height, normalized=False, distort_range=(-1, 1), p=1)
    # Fix the realized pull map so changes in grid generation cannot remove the flat segments.
    x, y = np.meshgrid(np.array(knots, dtype=np.float32) / 256, np.arange(height, dtype=np.float32))
    monkeypatch.setattr(
        grid,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"map_x": x, "map_y": y}),
    )
    volume = np.broadcast_to(16 * np.arange(width, dtype=np.uint8)[None, None, :, None], (2, height, width, 1)).copy()
    field = np.empty((2, height, width, 3), dtype=np.float32)
    field[0], field[1] = (dx, 0, 1), (knots[1] / 512, 0, -2)
    field[:, 0] = np.nan
    result = A.Compose([grid], seed=137)(volume=volume, displacement3d=field)
    np.testing.assert_array_equal(result["volume"][:, 2, 1, 0], knots[1] // 16)
    got = result["displacement3d"]
    assert np.isnan(got[:, 0, 0]).all()
    np.testing.assert_allclose(got[:, 2, 0], ((expected, 0, 1), (0.5, 0, -2)), rtol=0, atol=1e-5)


def test_subpixel_route_monotone_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    grid = A.GridDistortion(num_steps=6, normalized=False, distort_range=(-0.75, 0), p=1)
    x, y = _monotone_pull_map(6)
    monkeypatch.setattr(
        grid,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"map_x": x, "map_y": y}),
    )
    volume = np.broadcast_to(4 * np.arange(6, dtype=np.uint8)[None, None, :, None], (2, 6, 6, 1)).copy()
    field = np.empty((2, 6, 6, 3), dtype=np.float32)
    field[0], field[1] = (0.625, 0, 1), (0.53125, 0, -2)
    field[:, 0] = np.nan
    result = A.Compose([grid], seed=137)(volume=volume, displacement3d=field)
    np.testing.assert_array_equal(result["volume"][:, 2, 1, 0], (1, 1))
    got = result["displacement3d"]
    assert np.isnan(got[:, 0, 1]).all()
    np.testing.assert_allclose(got[:, 2, 1], ((1.5, 0, 1), (1.375, 0, -2)), rtol=0, atol=1e-5)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("dx", "expected"), ((0.375, 0.5), (0.9375, 1.25)))
def test_subpixel_estimate_orthogonal_shift(dx: float, expected: float, transpose: bool) -> None:
    x, y = _monotone_pull_map(6)
    # Only the second X estimate overshoots. A probe must keep the Y shift even when 2 + dy rounds to 2.
    field = np.full((6, 6, 2), (dx, 2**-60), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 4]
    np.testing.assert_array_equal(got, (expected, 2**-59))


def test_subpixel_remap_mixed_model() -> None:
    x, y = _coupled_pull_map()
    # Linear cubic-spline moments give x*y/8 on this grid, with no taps left at x=40.
    j, i = np.mgrid[:4, :4]
    model = np.zeros((4, 4, 2), dtype=np.float32)
    model[..., 0] = 6 * (i - 1) * (j - 1)
    field = np.full((7, 16, 2), np.nan, dtype=np.float32)
    field[0, 0] = (40, 0)
    isolated = warp_vector_field_from_pull_map_2d(field, x, y, semantics="displacement", inverse_model=model)
    np.testing.assert_array_equal(isolated[0, 0], (40, 0))
    field[2, 0] = (0.25, 0.25)
    field[4, 0] = (0.25, np.nan)
    # The initial estimate (0.2, 2.25) misses by 0.00625, so a different row needs an update.
    mixed = warp_vector_field_from_pull_map_2d(field, x, y, semantics="displacement", inverse_model=model)
    without = _solve_xy(field, x, y)
    np.testing.assert_array_equal(mixed[0, 0], isolated[0, 0])
    assert np.isnan(without[0, 0]).all()
    for result in (mixed, without):
        np.testing.assert_allclose(result[2, 0], (8 / 41, 0.25), rtol=0, atol=1e-5)
        assert np.isnan(result[4, 0]).all()


def test_subpixel_route_fisheye() -> None:
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    field = np.zeros((8, 8, 2), dtype=np.float32)

    def fixed() -> A.ReplayCompose:
        return A.ReplayCompose(
            [A.OpticalDistortion(mode="fisheye", distort_range=(0.125, 0.125), p=1)],
            seed=137,
            save_applied_params=True,
        )

    first = fixed()(image=image.copy(), displacement=field.copy())
    node = first["replay"]["transforms"][0]
    assert node["applied"]
    params = SampledParams.from_dict(node["params"]).params_for("image")
    row = np.column_stack((params["map_x"][4], params["map_y"][4])).astype(np.float64)
    field[...] = 0.8 * row[5] + 0.2 * row[6] - row[4]
    assert field[0, 0, 0] > 1.2
    result = fixed()(image=image.copy(), displacement=field.copy())
    actual_node = result["replay"]["transforms"][0]
    assert actual_node["applied"]
    actual = SampledParams.from_dict(actual_node["params"]).params_for("image")
    for key in ("map_x", "map_y"):
        np.testing.assert_array_equal(actual[key], params[key])
    dx, dy = result["displacement"][4, 4]
    np.testing.assert_allclose((dx, dy), (1.2, 0), rtol=0, atol=0.001)
    residual = row[5] + (float(dx) - 1) * (row[6] - row[5]) - row[4] - field[4, 4]
    assert np.linalg.norm(residual) <= 0.001
    record = json.loads(json.dumps(A.ReplayCompose.to_json_ready(result["replay"])))
    replayed = A.ReplayCompose.replay(record, image=image.copy(), displacement=field.copy())
    for key in ("image", "displacement"):
        np.testing.assert_array_equal(replayed[key], result[key])
    peer = fixed()(image=image.copy())
    np.testing.assert_array_equal(result["image"], peer["image"])
    assert result["applied_transforms"] == peer["applied_transforms"]

    def random_lens() -> A.Compose:
        return A.Compose(
            [A.OpticalDistortion(mode="fisheye", distort_range=(0.05, 0.15), p=1)],
            seed=137,
            save_applied_params=True,
        )

    with_field, image_only = random_lens(), random_lens()
    for _ in range(2):
        result = with_field(image=image.copy(), displacement=field.copy())
        peer = image_only(image=image.copy())
        np.testing.assert_array_equal(result["image"], peer["image"])
        assert result["applied_transforms"] == peer["applied_transforms"]


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("volume", (False, True))
def test_subpixel_route_fields(dtype: type[np.generic], tensor: bool, volume: bool) -> None:
    target = "displacement3d" if volume else "displacement"
    shape = (2, 5, 8) if volume else (5, 8)
    image = np.zeros((*shape, 1), dtype=np.uint8)
    data = {"volume" if volume else "image": image}
    fields = {}
    for name, sign in ((target, 1), ("other", -1)):
        field = np.zeros((*shape, 6), dtype=dtype)[..., : (6 if volume else 4) : 2]
        field[..., :2] = (sign * 0.2, -sign * 0.25)
        if volume:
            field[0, ..., 2], field[1, ..., 2] = 1, -2
        field[..., 1, 3, 0] = np.nan
        if tensor:
            fields[name] = torch.from_numpy(np.moveaxis(field, -1, 0))
        else:
            field.flags.writeable = False
            fields[name] = field

    snapshots = {name: np.asarray(value).copy() for name, value in fields.items()}
    lens = A.OpticalDistortion(distort_range=(0, 0), p=1)
    pipeline = A.Compose([lens], seed=137, additional_targets={"other": target})
    result = pipeline(**data, **fields)
    for name, original in fields.items():
        got = result[name]
        assert type(got) is type(original)
        assert got.dtype == original.dtype
        assert got.shape == original.shape
        expected = snapshots[name].copy()
        if tensor:
            expected = np.moveaxis(expected, 0, -1)
        expected[..., 1, 3, :] = np.nan
        values = np.moveaxis(np.asarray(got), 0, -1) if tensor else got
        np.testing.assert_allclose(values, expected, rtol=0, atol=0 if dtype is np.float16 else 1e-5)
        if not volume and not tensor and name == target:
            direct = A.OpticalDistortion(distort_range=(0, 0), p=1)(image=image.copy(), displacement=original)
            np.testing.assert_array_equal(direct[target], got)
        got[(0,) * got.ndim] = 7
    for name, original in fields.items():
        np.testing.assert_array_equal(np.asarray(original), snapshots[name])


@pytest.mark.parametrize("depth", (1, 2, 8))
@pytest.mark.parametrize("dtype", (np.float16, np.float32))
def test_subpixel_route_shared_pull_geometry(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, depth: int, dtype: type[np.generic]
) -> None:
    from albumentations.augmentations.geometric import _functional_vector_fields as fields

    x, y = _coupled_pull_map()
    x *= 0.5
    volume = np.zeros((depth, 7, 9, 1), dtype=np.uint8)
    source = np.empty((depth, 7, 18, 3), dtype=dtype)[:, :, ::2]
    for z, plane in enumerate(source):
        plane[...] = (1.953125 / 2 if z % 2 else 1.8828125 / 2, 1.25, z - 4)
        plane[z % 7, 0, 2] = np.nan
    if depth == 8:
        source[0] = np.nan  # The first plane with support must still initialize the geometry.
    source.flags.writeable = False
    before = source.copy()
    expected = np.stack([warp_vector_field_from_pull_map_2d(p, x, y, semantics="displacement3d") for p in source])
    jacobian = mocker.spy(fields, "_pull_jacobian_2d")
    tree = mocker.spy(fields, "_pull_tile_bounds_2d")
    compose = _fixed_piecewise(monkeypatch, x, y)
    result = compose(volume=volume, displacement3d=source)["displacement3d"]
    np.testing.assert_array_equal(result, expected, strict=True)
    # At (8, 2) the exact X endpoints are 8.45 and 8.5. Z comes from this plane only.
    for z in range(depth):
        if z % 2 or (depth == 8 and z == 0):
            assert np.isnan(result[z, 2, 8]).all()
        else:
            np.testing.assert_allclose(result[z, 2, 8], (0.45, 1.25, z - 4), atol=2e-4, rtol=0)
        assert np.isnan(result[z, z % 7, 0]).all()
    result.fill(0)
    np.testing.assert_array_equal(source, before)
    jacobian.assert_called_once()
    tree.assert_called_once()


def test_subpixel_remap_slice_geometry_lifetime(mocker: MockerFixture) -> None:
    from albumentations.augmentations.geometric import _functional_vector_fields as fields

    y, x = np.mgrid[:5, :7].astype(np.float32)
    source = np.full((2, 5, 7, 3), np.nan, dtype=np.float32)
    translation = mocker.spy(fields, "_is_pull_translation_axis_2d")
    jacobian = mocker.spy(fields, "_pull_jacobian_2d")
    assert np.isnan(warp_vector_field_from_pull_map_2d(source, x, y, semantics="displacement3d")).all()
    translation.assert_not_called()
    source[0] = (0.25, 0, 1)
    source[1] = (0.25, 0, -2)
    np.testing.assert_array_equal(warp_vector_field_from_pull_map_2d(source, x, y, semantics="displacement3d"), source)
    assert translation.call_count == 2
    jacobian.assert_not_called()

    # The same map buffers can describe a different transform on the next call.
    x *= 0.5
    got = warp_vector_field_from_pull_map_2d(source, x, y, semantics="displacement3d")
    np.testing.assert_array_equal(got[:, 2, 2], ((0.5, 0, 1), (0.5, 0, -2)))
    assert np.isnan(got[:, :, -1]).all()
    jacobian.assert_called_once()


def test_subpixel_remap_slice_model_exits(mocker: MockerFixture) -> None:
    from albumentations.augmentations.geometric import _functional_vector_fields as fields

    y, x = np.mgrid[:5, :7].astype(np.float32)
    model = np.zeros((4, 4, 2), dtype=np.float32)
    field = np.full((3, 5, 7, 3), np.nan, dtype=np.float32)
    field[0, 2, 2] = (20, 0, 1)
    field[1, 2, 2] = (0, 0, np.nan)
    field[2, 2, 2] = (-20, 0, -2)
    expected = field.copy()
    expected[1, 2, 2] = np.nan
    jacobian = mocker.spy(fields, "_pull_jacobian_2d")
    tree = mocker.spy(fields, "_pull_tile_bounds_2d")
    got = warp_vector_field_from_pull_map_2d(field, x, y, semantics="displacement3d", inverse_model=model)
    np.testing.assert_array_equal(got, expected)
    jacobian.assert_called_once()
    tree.assert_not_called()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(("dx", "count"), ((1.8828125, 53), (1.953125, 51)))
def test_subpixel_estimate_tile_exits(mocker: MockerFixture, dx: float, count: int, *, transpose: bool) -> None:
    from albumentations.augmentations.geometric import _functional_vector_fields as fields

    evaluations = mocker.spy(fields, "_evaluate_pull_cells_2d")
    x, y = _coupled_pull_map()
    field = np.full((7, 16, 2), (dx, 1.25), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)
    ty = y.astype(np.float64) + 1.25
    tx = x.astype(np.float64) + dx
    inside = (ty < 6.5) & (tx / (1 + ty / 8) < 8.5)
    assert inside.sum() == count
    assert np.isnan(got[~inside]).all()
    qx = np.arange(9) + got[..., 0]
    qy = y.astype(np.float64) + got[..., 1]
    assert np.all(np.hypot(qx * (1 + qy / 8) - tx, qy - ty)[inside] <= 0.001)
    # Only the nine targets at Y=7.25 would need further probes. The tree already excludes them.
    assert evaluations.call_count <= 2


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("reflect", (False, True))
@pytest.mark.parametrize("missing", (False, True))
def test_subpixel_estimate_tile_limit(mocker: MockerFixture, *, missing: bool, reflect: bool, transpose: bool) -> None:
    from albumentations.augmentations.geometric import _functional_vector_fields as fields

    bounds = mocker.spy(fields, "_pull_tile_bounds_2d")
    y, x = np.mgrid[:5, :7].astype(np.float32)
    field = np.full((*x.shape, 2), np.nan, dtype=np.float32)
    # A separate stalled probe requests the tree while the first point still needs verification.
    field[4, 6] = (1, 0)
    if missing:
        # The supported first row reaches X=-0.5. Its missing neighbor hides it in the tile bounds.
        x[1, 0], x[2:, 0], x[:, 3] = np.nan, 1, 2.5
        field[0, 2] = (-2.5, 0)
        row, col, shift = 0, 2, -2.5
    else:
        # X=0 is the exact minimum at an interior knot. The initial estimate lands at x=5/3.
        x[:, :4] = (1, 0, 1, 2)
        x[[0, -1], 1] = 0.5  # Keep the minimum away from the outward-rounded perimeter.
        field[2, 2] = (-2, 0)
        row, col, shift = 2, 3, -2
    if reflect:
        x = 6 - x
        field = field[:, ::-1].copy()
        field[..., 0] *= -1
    got = _solve_xy(field, x, y, transpose=transpose)
    bounds.assert_called_once()
    np.testing.assert_array_equal(got[row, col], (shift, 0))
    assert np.isnan(got[4, 6]).all()


@pytest.mark.parametrize(("size", "reflect"), ((16, False), (32, False), (16, True)))
def test_subpixel_estimate_overlapping_tiles(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, size: int, *, reflect: bool
) -> None:
    from albumentations.augmentations.geometric import _functional_vector_fields as fields

    row, col = np.mgrid[:size, :size]
    wave = np.array([0, 1, 2, 1], dtype=np.float32)
    x = wave[col % 4]
    y = x + 0.1 * wave[row % 4]
    if reflect:
        y = 3 - y
    source = np.full((*x.shape, 2), (0, -0.5 if reflect else 0.5), dtype=np.float32)
    tree = mocker.spy(fields, "_pull_tile_bounds_2d")
    trials = mocker.spy(fields, "_pull_cell_trial_2d")
    compose = _fixed_piecewise(monkeypatch, x, y)
    result = compose(image=np.zeros(x.shape, dtype=np.uint8), displacement=source)["displacement"]
    # Even with half-pixel extrapolation, Y-X (or 3-Y-X) cannot reach 0.5.
    assert np.isnan(result).all()
    assert tree.called
    # Count pairs, not batches. Neither doubling the axes nor reflecting the
    # strip should require trying every cell for every target.
    assert sum(call.args[2].size for call in trials.call_args_list) <= x.size


@pytest.mark.parametrize("slope", (1.0, 0.5))
def test_subpixel_estimate_overlapping_tiles_late_inverse(mocker: MockerFixture, slope: float) -> None:
    from albumentations.augmentations.geometric import _functional_vector_fields as fields

    row, col = np.mgrid[:32, :32]
    wave = np.array([0, 1, 2, 1], dtype=np.float32)
    x = wave[col % 4]
    y = 1 + slope * (x - 1) + 0.125 * wave[row % 4]
    # Only the top right cell reaches (1, 1.625), at (31, -0.5).
    # At slope 0.5 even the diagonal bounds leave hundreds of candidates.
    y[0, -1], y[1, -1] = 1.5, 1.25
    source = np.full((*x.shape, 2), (0, 0.5), dtype=np.float32)
    trials = mocker.spy(fields, "_pull_cell_trial_2d")
    result = _solve_xy(source, x, y)
    edge = (x == 1) & (y == 1.125)
    np.testing.assert_array_equal(result[edge], np.stack((31 - col[edge], -row[edge] - 0.5), axis=-1))
    seam = (row == 0) & (x == 1) & (y == 1)
    np.testing.assert_array_equal(result[seam], np.stack((31 - col[seam], -row[seam]), axis=-1))
    assert np.isnan(result[(x != 1) | (y > 1.125)]).all()
    assert trials.called
    if slope == 1:
        assert sum(call.args[2].size for call in trials.call_args_list) <= 4 * x.size


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("dx", (1.8828125, 1.953125, 2.12890625))
def test_subpixel_estimate_exit(dx: float, transpose: bool) -> None:
    x, y = _coupled_pull_map()
    field = np.full((7, 16, 2), (dx, 1.25), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 8]
    # All initial estimates leave the grid, but the true X coordinates are 8.45, 8.5 and 8.625.
    assert 8 + (dx - 1.25) / 1.25 > 8.5
    if (10 + dx) / (1 + 3.25 / 8) < 8.5:
        np.testing.assert_allclose(got, (0.45, 1.25), rtol=0, atol=1e-5)
        qx, qy = got.astype(np.float64) + (8, 2)
        assert np.hypot(qx * (1 + qy / 8) - (10 + dx), qy - 3.25) <= 0.001
    else:
        assert np.isnan(got).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("mirror", (False, True))
@pytest.mark.parametrize("dx", (0.616455078125, 0.61669921875, 0.616943359375))
def test_subpixel_estimate_small_residual(dx: float, mirror: bool, transpose: bool) -> None:
    x, y = _coupled_pull_map()
    dy = -0.0078125
    tx, ty = 10 + dx, 2 + dy
    estimate = 8 + (dx - dy) / 1.25
    assert estimate < 8.5
    assert 0 < abs(estimate * (1 + ty / 8) - tx) < 0.001
    root = tx / (1 + ty / 8)
    ox = 0 if mirror else 8
    if mirror:
        x = x[:, ::-1].copy()
        root = 8 - root
    field = np.full((7, 16, 2), (dx, dy), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, ox]
    if -0.5 <= root < 8.5:
        np.testing.assert_allclose(got, (root - ox, dy), rtol=0, atol=0.001)
        qx, qy = got.astype(np.float64) + (ox, 2)
        assert -0.5 <= qx < 8.5
        px = (8 - qx if mirror else qx) * (1 + qy / 8)
        assert np.hypot(px - tx, qy - ty) <= 0.001
    else:
        assert np.isnan(got).all()


@pytest.mark.parametrize("reflected", (False, True))
@pytest.mark.parametrize("root", (-31 / 64, -0.5, -33 / 64))
def test_subpixel_estimate_corner(root: float, reflected: bool) -> None:
    y, x = np.mgrid[:3, :3].astype(np.float32)
    if reflected:
        x, y = 2 - x, 2 - y
    offset = root - root**2 / 8
    assert offset < -0.5
    field = np.full((4, 4, 2), offset, dtype=np.float32)
    origin = 2 if reflected else 0
    got = _solve_xy(field, 1 + x - x * y / 8, 1 + y - x * y / 8)[origin, origin]
    expected = -root if reflected else root
    if -0.5 <= origin + expected < 2.5:
        np.testing.assert_allclose(got, (expected, expected), rtol=0, atol=0.0001)
        q = got.astype(np.float64) + origin
        assert ((q >= -0.5) & (q < 2.5)).all()
        endpoint = 2 - q if reflected else q
        assert np.linalg.norm(endpoint - endpoint.prod() / 8 - offset) <= 0.001
    else:
        assert np.isnan(got).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize(
    ("height", "scale", "dx", "dy"),
    ((4, 0.3, 1 / 16, 11 / 16), (4, 0.25, 3 / 16, 0.75), (5, 0, 9 / 16, 1 / 16)),
)
def test_subpixel_remap_inverse_compression(
    height: int,
    scale: float,
    dx: float,
    dy: float,
    transpose: bool,
) -> None:
    # The last half-cell folds for the compressed row. The interior pinch has zero width at y=3.
    y, x = np.mgrid[:height, :8].astype(np.float32)
    x[3] *= scale
    field = np.full((9, 9, 2), (dx, dy), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 1]
    # Y determines the row mixture independently. Invert its strictly increasing X knots.
    knots = (1 - dy) * x[2].astype(np.float64) + dy * x[3].astype(np.float64)
    expected = np.interp(1 + dx, knots, np.arange(8)) - 1
    np.testing.assert_allclose(got, (expected, dy), rtol=0, atol=1e-5)


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("offset", (-1 / 4096, 0, 1 / 4096))
def test_subpixel_remap_inverse_open_edge(offset: float, transpose: bool) -> None:
    y, x = np.mgrid[:4, :8].astype(np.float32)
    x[3] *= 0.25
    # At y=2.5 the X scale is 5/8. The excluded edge x=7.5 maps to 4.6875.
    field = np.full((9, 9, 2), (3.6875 + offset, 0.5), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[2, 1]
    if offset < 0:
        np.testing.assert_allclose(got, (6.5 + offset / 0.625, 0.5), rtol=0, atol=1e-5)
    else:
        assert np.isnan(got).all()


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("epsilon", (0, 2**-20, 2**-14))
@pytest.mark.parametrize("dx", (2.5, 4.75, 5.0))
def test_subpixel_remap_inverse_shear(dx: float, epsilon: float, transpose: bool) -> None:
    y, x = np.mgrid[:5, :5].astype(np.float32)
    # The initial estimate hits a strip with nonzero columns and determinant epsilon/1024.
    # X - 1024*Y = x - g(x) = 5/8 has its only root at x=1.5, outside that strip.
    shear = np.array([0, 0.75, 1, 2 - epsilon, 2.75 - epsilon], dtype=np.float32)
    field = np.full((9, 9, 2), (dx, (dx - 0.625) / 1024), dtype=np.float32)
    got = _solve_xy(field, x + y, (shear + y) / 1024, transpose=transpose)[1, 0]
    if dx < 5:
        np.testing.assert_allclose(got, (1.5, dx - 1.5), rtol=0, atol=1e-5)
    else:
        assert np.isnan(got).all()


def _turning_pull_map() -> tuple[np.ndarray, np.ndarray]:
    # Rows are consecutive rays around (2, 2). The initial step and the corner probe
    # both point outward, although the last sector contains valid inverse points.
    radius = 1 + np.arange(5, dtype=np.float32) / 4
    x = 2 + radius * np.array([1, 1, 0, -1, 0], dtype=np.float32)[:, None]
    y = 2 + radius * np.array([0, 0.25, 1, 0, -1], dtype=np.float32)[:, None]
    return x, y


@pytest.mark.parametrize("transpose", (False, True))
@pytest.mark.parametrize("endpoint", (-0.625, -0.5, 1, 4.25, 4.5))
def test_subpixel_remap_inverse_corner(endpoint: float, transpose: bool) -> None:
    x, y = _turning_pull_map()
    field = np.full((5, 5, 2), (-1, -(1 + endpoint / 4)), dtype=np.float32)
    got = _solve_xy(field, x, y, transpose=transpose)[0, 0]
    if -0.5 <= endpoint < 4.5:
        np.testing.assert_allclose(got, (endpoint, 4), rtol=0, atol=1e-5)
    else:
        assert np.isnan(got).all()


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
@pytest.mark.parametrize("tensor", (False, True))
def test_subpixel_route_inverse_corner(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.generic],
    tensor: bool,
) -> None:
    transform = A.PiecewiseAffine(p=1)
    x, y = _turning_pull_map()
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"map_x": x, "map_y": y}),
    )
    image = np.arange(25, dtype=np.uint8).reshape(5, 5, 1)
    field = np.full((5, 5, 2), np.nan, dtype=dtype)
    # P(0, 0) = (3, 2). P(1.5, 3.5) is halfway between the last two rays at radius 1.375.
    field[2, 3] = (-1.6875, -0.6875)
    original = field.copy()
    source = torch.from_numpy(np.moveaxis(field, -1, 0)) if tensor else field
    result = A.Compose([transform], seed=137)(image=image, displacement=source)
    assert result["image"][0, 0, 0] == 13
    got = result["displacement"]
    assert type(got) is type(source)
    assert got.shape == source.shape
    assert got.dtype == source.dtype
    if tensor:
        assert got.device.type == "cpu"
        got = np.moveaxis(got.numpy(), 0, -1)
    np.testing.assert_array_equal(field, original)
    np.testing.assert_array_equal(got[0, 0], (1.5, 3.5))
    assert np.isnan(got[-1, -1]).all()


def test_subpixel_estimate_invalid() -> None:
    y, x = np.mgrid[:8, :8].astype(np.float32)
    field = np.zeros((8, 8, 2), dtype=np.float32)
    assert np.isnan(_solve_xy(field, np.ones_like(x), y)).all()
    # An exact hit on the plateau needs no derivative. A further step would be singular.
    field[2:4, 3, 0] = (1, 1.02)
    plateau = _solve_xy(field, np.minimum(x, 4), y)
    np.testing.assert_array_equal(plateau[2, 3], (1, 0))
    assert np.isnan(plateau[3, 3]).all()

    # A known value at x=4 is usable even though the derivative toward the missing column is unknown.
    x[:, 5] = np.nan
    field[2:5, 2, 0] = (2, 2.2, 3)
    field[1, 1, 0] = np.finfo(np.float32).max
    got = _solve_xy(field, x, y)
    np.testing.assert_array_equal(got[2, 2], (2, 0))
    assert np.isnan(got[3:5, 2]).all()
    assert np.isnan(got[:, 5]).all()
    assert np.isnan(got[1, 1]).all()
    np.testing.assert_array_equal(got[1, 2], (0, 0))


@pytest.mark.parametrize("with_model", (False, True))
def test_subpixel_estimate_model(*, with_model: bool) -> None:
    y, x = np.mgrid[:8, :8].astype(np.float32)
    model = np.zeros((4, 4, 2), dtype=np.float32) if with_model else None
    field = np.zeros((8, 8, 2), dtype=np.float32)
    field[2, 2:5, 0] = (0.2, 20, np.nan)
    got = warp_vector_field_from_pull_map_2d(field, x, y, semantics="displacement", inverse_model=model)
    np.testing.assert_allclose(got[2, 2], (0.2, 0), rtol=0, atol=1e-5)
    if with_model:
        np.testing.assert_array_equal(got[2, 3], (20, 0))
    else:
        assert np.isnan(got[2, 3]).all()
    assert np.isnan(got[2, 4]).all()


def test_nonlinear_pull_map_transforms_local_vectors_and_finite_displacements() -> None:
    output_y, output_x = np.mgrid[:3, :17].astype(np.float32)
    map_x = np.sqrt(output_x)
    map_y = output_y.copy()
    vector_field = np.zeros((3, 5, 2), dtype=np.float32)
    vector_field[..., 0] = 1.0
    displacement = np.zeros_like(vector_field)
    displacement[..., 0] = 1.0

    vector_result = warp_vector_field_from_pull_map_2d(vector_field, map_x, map_y, semantics="vector_field")
    displacement_result = warp_vector_field_from_pull_map_2d(
        displacement,
        map_x,
        map_y,
        semantics="displacement",
    )

    assert vector_result[1, 4, 0] == pytest.approx(4.0, abs=0.05)
    assert displacement_result[1, 4, 0] == pytest.approx(5.0, abs=2e-3)


@pytest.mark.parametrize("shift", (15, 16))
@pytest.mark.parametrize("dtype", (torch.float16, torch.float32))
def test_subpixel_route_elastic_storage(monkeypatch: pytest.MonkeyPatch, shift: int, dtype: torch.dtype) -> None:
    # At the origin the cubic lattice contributes exactly shift. At the distant endpoint
    # it contributes zero, so the returned X is 65519 or 65520 before storage.
    control = np.zeros((4, 4, 2), dtype=np.float32)
    control[:, :3, 0] = shift
    transform = A.ElasticTransform(displacement_range=(0.25, 0.25), control_grid_shape=(4, 4), p=1)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(
            params={"control_coefficients": control.tolist(), "displacement_magnitude": 0.25},
        ),
    )
    field = torch.empty((3, 2, 65, 65), dtype=dtype)
    field[0], field[1], field[2] = 65504, 0.25, -2
    volume = np.zeros((2, 65, 65, 1), dtype=np.uint8)
    got = A.Compose([transform], seed=137)(volume=volume, displacement3d=field)["displacement3d"]
    assert got.dtype == dtype
    assert got.shape == field.shape
    if dtype == torch.float16 and shift == 16:
        assert torch.isnan(got[:, :, 0, 0]).all()
    else:
        expected = 65504 if dtype == torch.float16 else 65504 + shift
        np.testing.assert_array_equal(got[:, 0, 0, 0].numpy(), (expected, 0.25, -2))


def test_elastic_control_model_keeps_computable_2d_endpoints_outside_output_grid() -> None:
    image = np.zeros((9, 11, 1), dtype=np.float32)
    displacement = np.zeros((9, 11, 2), dtype=np.float32)
    displacement[..., 0] = 20.0

    result = A.Compose(
        [A.ElasticTransform(displacement_range=(0.02, 0.02), control_grid_shape=(4, 4), p=1.0)],
    )(image=image, displacement=displacement)

    assert np.isfinite(result["displacement"][4, 5]).all()
    assert result["displacement"][4, 5, 0] > 19.0


def test_grid_shuffle_2d_maps_displacement_endpoints_across_tiles() -> None:
    height, width = 4, 8
    image = np.broadcast_to(np.arange(width, dtype=np.float32)[None, :, None], (height, width, 1)).copy()
    displacement = np.zeros((height, width, 2), dtype=np.float32)
    displacement[..., 0] = 1.0
    vector_field = np.zeros_like(displacement)
    vector_field[..., 0] = 1.0

    result = A.Compose([A.RandomGridShuffle(grid=(1, 2), p=1.0)], seed=2)(
        image=image,
        displacement=displacement,
        vector_field=vector_field,
    )

    np.testing.assert_array_equal(result["image"][0, :, 0], (4, 5, 6, 7, 0, 1, 2, 3))
    np.testing.assert_array_equal(result["displacement"][1, :3, 0], (1, 1, 1))
    assert np.isnan(result["displacement"][1, 3]).all()
    np.testing.assert_array_equal(result["displacement"][1, 4], (1.0, 0.0))
    np.testing.assert_array_equal(result["displacement"][1, 7], (-7.0, 0.0))
    assert np.isnan(result["vector_field"][1, 3]).all()
    assert np.isnan(result["vector_field"][1, 4]).all()
    np.testing.assert_array_equal(result["vector_field"][1, 5], (1.0, 0.0))


def test_grid_shuffle3d_maps_displacement_endpoints_across_tiles() -> None:
    depth, height, width = 2, 2, 8
    volume = np.broadcast_to(np.arange(width, dtype=np.float32)[None, None, :, None], (depth, height, width, 1)).copy()
    displacement = np.zeros((depth, height, width, 3), dtype=np.float32)
    displacement[..., 0] = 1.0

    result = A.Compose([A.GridShuffle3D(grid_zyx=(1, 1, 2), p=1.0)], seed=2)(
        volume=volume,
        displacement3d=displacement,
    )

    np.testing.assert_array_equal(result["volume"][0, 0, :, 0], (4, 5, 6, 7, 0, 1, 2, 3))
    np.testing.assert_array_equal(result["displacement3d"][0, 0, :3, 0], (1, 1, 1))
    assert np.isnan(result["displacement3d"][0, 0, 3]).all()
    np.testing.assert_array_equal(result["displacement3d"][0, 0, 4], (1.0, 0.0, 0.0))
    np.testing.assert_array_equal(result["displacement3d"][0, 0, 7], (-7.0, 0.0, 0.0))


@pytest.mark.parametrize("semantics", ("gradient", "normal"))
def test_invalid_covectors_and_singular_linear_maps_return_nan(semantics: str) -> None:
    component_count = 3 if semantics == "normal" else 2
    field = np.ones((1, 1, component_count), dtype=np.float32)
    field[0, 0, 0] = np.nan

    invalid_input = transform_vector_components_2d(
        field,
        np.eye(2, dtype=np.float32),
        semantics=semantics,
    )
    singular_map = transform_vector_components_2d(
        np.ones_like(field),
        np.zeros((2, 2), dtype=np.float32),
        semantics=semantics,
    )

    assert np.isnan(invalid_input).all()
    assert np.isnan(singular_map).all()


@pytest.mark.parametrize("semantics", ("vector_field", "displacement"))
def test_degenerate_linear_pushforward_keeps_known_zero_vectors(semantics: str) -> None:
    field = np.ones((1, 1, 2), dtype=np.float32)

    result = transform_vector_components_2d(
        field,
        np.zeros((2, 2), dtype=np.float32),
        semantics=semantics,
    )

    np.testing.assert_array_equal(result, np.zeros_like(field))


@pytest.mark.parametrize(
    ("target", "source", "expected"),
    (
        ("gradient", (2.0, 4.0), (1.0, 2.0)),
        ("vector_field", (2.0, 4.0), (4.0, 8.0)),
        ("displacement", (0.25, 0.5), (0.5, 1.0)),
    ),
)
def test_resize_transform_routes_vector_fields_through_the_public_compose_path(
    target: str,
    source: tuple[float, float],
    expected: tuple[float, float],
) -> None:
    field = np.empty((4, 5, 2), dtype=np.float32)
    field[...] = source
    image = np.zeros((4, 5, 1), dtype=np.float32)

    result = A.Compose([A.Resize(height=8, width=10)])(image=image, **{target: field})

    assert result[target].shape == (8, 10, 2)
    np.testing.assert_allclose(result[target][3, 4], expected, atol=1e-6)
    assert np.isfinite(result[target]).all()


def test_resize_normal_uses_the_lifted_2d_deformation() -> None:
    normal = np.empty((4, 5, 3), dtype=np.float32)
    normal[...] = np.asarray((1.0, 0.0, 1.0), dtype=np.float32) / np.sqrt(np.float32(2))
    image = np.zeros((4, 5, 1), dtype=np.float32)

    result = A.Compose([A.Resize(height=8, width=10)])(image=image, normal=normal)

    expected = np.asarray((0.5, 0.0, 1.0), dtype=np.float32) / np.sqrt(np.float32(1.25))
    np.testing.assert_allclose(result["normal"][3, 4], expected, rtol=1e-6, atol=1e-7)


def test_resize_preserves_float16_field_dtype_and_invalidates_overflowed_vectors() -> None:
    image = np.zeros((4, 5, 1), dtype=np.float32)
    field = np.empty((4, 5, 2), dtype=np.float16)
    field[...] = (60000.0, 0.0)

    result = A.Compose([A.Resize(height=8, width=10)])(image=image, vector_field=field)

    assert result["vector_field"].dtype == np.float16
    assert np.isnan(result["vector_field"][3, 4]).all()


def test_horizontal_flip_reorients_components_through_the_public_compose_path() -> None:
    field = np.empty((2, 3, 2), dtype=np.float32)
    field[...] = (2.0, 4.0)
    image = np.zeros((2, 3, 1), dtype=np.float32)

    result = A.Compose([A.HorizontalFlip(p=1.0)])(image=image, vector_field=field)

    np.testing.assert_array_equal(result["vector_field"], np.broadcast_to((-2.0, 4.0), (2, 3, 2)))


@pytest.mark.parametrize("dtype", (np.float16, np.float32))
def test_pad_marks_added_vector_field_cells_as_nan(dtype: type[np.generic]) -> None:
    field = np.arange(12, dtype=dtype).reshape(2, 3, 2)
    field[1, 1, 0] = np.inf
    image = np.zeros((2, 3, 1), dtype=np.float32)
    expected = np.full((4, 5, 2), np.nan, dtype=dtype)
    expected[1:-1, 1:-1] = field

    result = A.Compose([A.Pad(padding=1, border_mode=cv2.BORDER_REFLECT)])(image=image, gradient=field)

    assert result["gradient"].dtype == field.dtype
    np.testing.assert_array_equal(result["gradient"], expected)


@pytest.mark.parametrize("tensor", (False, True), ids=("numpy", "cpu-tensor"))
def test_exact_3d_crop_and_pad_preserve_field_components(tensor: bool) -> None:
    field = np.zeros((2, 4, 6, 3), dtype=np.float16)
    field[..., 0] = np.nextafter(np.float16(0), np.float16(1))
    field[0, 1, 2, 2] = np.nan
    volume = np.zeros((2, 4, 6, 1), dtype=np.uint8)
    pipeline = A.Compose([A.CenterCrop3D(size=(2, 2, 2)), A.Pad3D(padding=1)])
    expected = np.pad(field[:, 1:3, 2:4], ((1, 1), (1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    if tensor:
        volume_input = torch.from_numpy(np.moveaxis(volume, -1, 0).copy())
        field_input = torch.from_numpy(np.moveaxis(field, -1, 0).copy())
    else:
        volume_input, field_input = volume, field

    output = pipeline(volume=volume_input, displacement3d=field_input)["displacement3d"]

    assert output.dtype == field_input.dtype
    actual = np.moveaxis(output.numpy(), 0, -1) if tensor else output
    np.testing.assert_array_equal(actual, expected)


def test_pad_if_needed3d_replays_sparse_float16_field() -> None:
    field = np.arange(1, 73, dtype=np.float16).reshape(2, 3, 4, 3)
    field[0, 1, 2] = np.nan
    data = {"volume": np.zeros((2, 3, 4, 1), dtype=np.uint8), "gradient3d": field}
    expected = np.pad(field, ((1, 1), (1, 2), (1, 1), (0, 0)), constant_values=np.nan)
    pipeline = A.Compose(
        [A.PadIfNeeded3D(min_zyx=(3, 5, 5), pad_divisor_zyx=(2, 2, 2))],
        save_applied_params=True,
    )

    result = pipeline(**data)
    record = json.loads(json.dumps(result["applied_transforms"], allow_nan=False))
    replayed = A.Compose.from_applied_transforms(record)(**data)

    for output in (result, replayed):
        assert output["gradient3d"].dtype == np.float16
        np.testing.assert_array_equal(output["gradient3d"], expected)


def test_center_crop_keeps_displacement_values_and_output_endpoint_semantics() -> None:
    field = np.empty((4, 4, 2), dtype=np.float32)
    field[...] = (1.0, -0.5)
    image = np.zeros((4, 4, 1), dtype=np.float32)

    result = A.Compose([A.Crop(x_min=1, y_min=1, x_max=3, y_max=3)])(image=image, displacement=field)

    assert result["displacement"].shape == (2, 2, 2)
    np.testing.assert_array_equal(result["displacement"], field[1:3, 1:3])


@pytest.mark.parametrize(
    ("target", "source", "expected"),
    (
        ("gradient3d", (2.0, 4.0, 8.0), (1.0, 2.0, 4.0)),
        ("vector_field3d", (2.0, 4.0, 8.0), (4.0, 8.0, 16.0)),
        ("displacement3d", (0.25, 0.5, -0.125), (0.5, 1.0, -0.25)),
    ),
)
def test_resize3d_routes_vector_fields_through_the_public_compose_path(
    target: str,
    source: tuple[float, float, float],
    expected: tuple[float, float, float],
) -> None:
    field = np.empty((2, 3, 4, 3), dtype=np.float32)
    field[...] = source
    volume = np.zeros((2, 3, 4, 1), dtype=np.float32)

    result = A.Compose([A.Resize3D(size=(4, 6, 8))])(volume=volume, **{target: field})

    assert result[target].shape == (4, 6, 8, 3)
    assert np.isfinite(result[target]).all()
    np.testing.assert_allclose(result[target][2, 3, 4], expected, atol=1e-6)


def test_flip3d_reorients_components_in_xyz_order() -> None:
    field = np.empty((2, 3, 4, 3), dtype=np.float32)
    field[...] = (1.0, 2.0, 3.0)
    volume = np.zeros((2, 3, 4, 1), dtype=np.float32)

    result = A.Compose([A.Flip3D(flip_axes=(0, 2))])(volume=volume, vector_field3d=field)

    np.testing.assert_array_equal(result["vector_field3d"], np.broadcast_to((-1.0, 2.0, -3.0), field.shape))


def test_cubic_symmetry_reorients_field_with_singleton_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    volume = np.zeros((1, 2, 3, 1), dtype=np.uint8)
    field = np.arange(1, 19, dtype=np.float16).reshape(1, 2, 3, 3)
    field[0, 0, 1, 1] = np.inf
    expected = -field.transpose(1, 2, 0, 3)[::-1, ::-1, ::-1, :][..., (2, 0, 1)]
    monkeypatch.setattr(
        A.CubicSymmetry,
        "sample_parameters",
        lambda *args, **kwargs: SampledParams(params={"index": 37, "volume_shape": volume.shape[:3]}),
    )

    result = A.Compose([A.CubicSymmetry(p=1)])(volume=volume, gradient3d=field, normal3d=field)

    for target in ("gradient3d", "normal3d"):
        assert result[target].dtype == np.float16
        np.testing.assert_array_equal(result[target], expected)


def test_random_rotate90_3d_reorients_components_in_the_selected_axis_pair() -> None:
    field = np.empty((2, 3, 5, 3), dtype=np.float32)
    field[...] = (1.0, 2.0, 3.0)
    volume = np.zeros((2, 3, 5, 1), dtype=np.float32)
    transform = A.RandomRotate90_3D(axis_pair=(0, 2), group_element="r90", p=1.0)

    result = A.Compose([transform])(volume=volume, vector_field3d=field)

    assert result["vector_field3d"].shape == (5, 3, 2, 3)
    np.testing.assert_array_equal(
        result["vector_field3d"],
        np.broadcast_to((3.0, 2.0, -1.0), result["vector_field3d"].shape),
    )


def test_elastic_transform3d_reuses_its_pull_grid_for_gradient_and_volume(mocker: MockerFixture) -> None:
    from albumentations.augmentations.transforms3d import functional as f3d

    volume = np.zeros((5, 7, 9, 1), dtype=np.float32)
    gradient = np.ones((5, 7, 9, 3), dtype=np.float32)
    transform = A.ElasticTransform3D(
        displacement_range=(0.02, 0.02),
        control_grid_shape=(4, 4),
        p=1.0,
    )
    grid_creation = mocker.spy(f3d, "create_elastic_grid_3d")

    result = A.Compose([transform], seed=137)(volume=volume, gradient3d=gradient)

    assert grid_creation.call_count == 1
    assert result["volume"].shape == volume.shape
    assert result["gradient3d"].shape == gradient.shape
    assert np.isfinite(result["gradient3d"][2, 3, 4]).all()


@pytest.mark.parametrize(
    ("target", "components", "expected"),
    (
        ("gradient3d", (2.0, 4.0, 6.0), (1.0, 2.0, 6.0)),
        ("displacement3d", (1.0, 2.0, 3.0), (2.0, 4.0, 3.0)),
        ("vector_field3d", (1.0, 2.0, 3.0), (2.0, 4.0, 3.0)),
        ("normal3d", (1.0, 0.0, 1.0), (1 / np.sqrt(5), 0.0, 2 / np.sqrt(5))),
    ),
)
def test_2d_resize_lifts_its_component_map_for_3d_fields(
    target: str,
    components: tuple[float, float, float],
    expected: tuple[float, float, float],
) -> None:
    volume = np.zeros((2, 3, 4, 1), dtype=np.float32)
    field = np.broadcast_to(np.asarray(components, dtype=np.float32), (2, 3, 4, 3)).copy()

    result = A.Compose([A.Resize(height=6, width=8, p=1.0)], strict=True)(volume=volume, **{target: field})

    assert result[target].shape == (2, 6, 8, 3)
    np.testing.assert_allclose(result[target][0, 2, 2], expected, atol=2e-6)


@pytest.mark.parametrize("transform_name", ("RandomSizedCrop", "RandomResizedCrop"))
@pytest.mark.parametrize(("target", "components"), (("vector_field", 2), ("vector_field3d", 3)))
def test_crop_resize_uses_only_values_inside_the_selected_crop(
    monkeypatch: pytest.MonkeyPatch,
    transform_name: str,
    target: str,
    components: int,
) -> None:
    transform = (
        A.RandomSizedCrop(min_max_height=(2, 2), size=(4, 4), p=1.0)
        if transform_name == "RandomSizedCrop"
        else A.RandomResizedCrop(size=(4, 4), p=1.0)
    )
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"crop_coords": (1, 1, 3, 3)}),
    )
    if target == "vector_field":
        spatial_input = {"image": np.zeros((4, 4, 1), dtype=np.float32)}
        field = np.ones((4, 4, components), dtype=np.float32)
        field[1:3, 1:3] = 0
        expected_shape = (4, 4, components)
    else:
        spatial_input = {"volume": np.zeros((2, 4, 4, 1), dtype=np.float32)}
        field = np.ones((2, 4, 4, components), dtype=np.float32)
        field[:, 1:3, 1:3] = 0
        expected_shape = (2, 4, 4, components)

    result = A.Compose([transform], strict=True)(**spatial_input, **{target: field})

    assert result[target].shape == expected_shape
    np.testing.assert_array_equal(result[target], np.zeros(expected_shape, dtype=np.float32))


@pytest.mark.parametrize(("target", "components"), (("vector_field", 2), ("vector_field3d", 3)))
def test_crop_and_pad_resizes_only_values_inside_the_retained_crop(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    components: int,
) -> None:
    transform = A.CropAndPad(px=-1, keep_size=True, p=1.0)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(
            params={
                "crop_params": (1, 1, 3, 3),
                "pad_params": None,
                "result_shape": (2, 2),
                "shape": (4, 4),
            },
        ),
    )
    if target == "vector_field":
        spatial_input = {"image": np.zeros((4, 4, 1), dtype=np.float32)}
        field = np.ones((4, 4, components), dtype=np.float32)
        field[1:3, 1:3] = 0
        expected_shape = (4, 4, components)
    else:
        spatial_input = {"volume": np.zeros((2, 4, 4, 1), dtype=np.float32)}
        field = np.ones((2, 4, 4, components), dtype=np.float32)
        field[:, 1:3, 1:3] = 0
        expected_shape = (2, 4, 4, components)

    result = A.Compose([transform], strict=True)(**spatial_input, **{target: field})

    assert result[target].shape == expected_shape
    np.testing.assert_array_equal(result[target], np.zeros(expected_shape, dtype=np.float32))


def test_crop_and_pad_marks_padding_invalid_relative_to_the_cropped_field(monkeypatch: pytest.MonkeyPatch) -> None:
    transform = A.CropAndPad(px=-1, keep_size=True, p=1.0)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(
            params={
                "crop_params": (1, 1, 3, 3),
                "pad_params": (1, 1, 1, 1),
                "result_shape": (4, 4),
                "shape": (4, 4),
            },
        ),
    )
    image = np.zeros((4, 4, 1), dtype=np.float32)
    field = np.ones((4, 4, 2), dtype=np.float32)
    field[1:3, 1:3] = 0

    result = A.Compose([transform], strict=True)(image=image, vector_field=field)

    expected = np.full((4, 4, 2), np.nan, dtype=np.float32)
    expected[1:3, 1:3] = 0
    np.testing.assert_array_equal(result["vector_field"], expected)


@pytest.mark.parametrize(("target", "components"), (("vector_field", 2), ("vector_field3d", 3)))
def test_random_sized_bbox_safe_crop_resizes_vector_fields(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    components: int,
) -> None:
    transform = A.RandomSizedBBoxSafeCrop(height=4, width=4, p=1.0)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"crop_coords": (1, 1, 3, 3)}),
    )
    if target == "vector_field":
        spatial_input = {"image": np.zeros((4, 4, 1), dtype=np.float32)}
        field = np.full((4, 4, components), 50.0, dtype=np.float32)
        field[1:3, 1:3] = (1.0, 2.0)
        expected = (2.0, 4.0)
        expected_shape = (4, 4, components)
    else:
        spatial_input = {"volume": np.zeros((2, 4, 4, 1), dtype=np.float32)}
        field = np.full((2, 4, 4, components), 50.0, dtype=np.float32)
        field[:, 1:3, 1:3] = (1.0, 2.0, 3.0)
        expected = (2.0, 4.0, 3.0)
        expected_shape = (2, 4, 4, components)

    result = A.Compose([transform], strict=True)(**spatial_input, **{target: field})

    assert result[target].shape == expected_shape
    np.testing.assert_allclose(result[target], np.broadcast_to(expected, expected_shape))


def test_random_grid_shuffle_preserves_reindexed_z_displacement(monkeypatch: pytest.MonkeyPatch) -> None:
    height, width = 2, 8
    volume = np.broadcast_to(np.arange(width, dtype=np.float32)[None, None, :, None], (1, height, width, 1)).copy()
    field = np.zeros((1, height, width, 3), dtype=np.float32)
    field[..., 2] = np.arange(width, dtype=np.float32)[None, None, :]
    tiles = np.asarray(((0, 0, height, 4), (0, 4, height, 8)), dtype=np.int32)
    transform = A.RandomGridShuffle(grid=(1, 2), p=1.0)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"tiles": tiles, "mapping": [1, 0]}),
    )

    result = A.Compose([transform], strict=True)(volume=volume, displacement3d=field)

    expected_z = (4, 5, 6, 7, 0, 1, 2, 3)
    np.testing.assert_array_equal(result["volume"][0, 0, :, 0], expected_z)
    np.testing.assert_array_equal(result["displacement3d"][0, 0, :, 2], expected_z)


def test_random_grid_shuffle_reindexes_fields_with_non_involutive_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    height, width = 2, 9
    volume = np.zeros((height, width, 1), dtype=np.float32)
    field = np.zeros((height, width, 2), dtype=np.float32)
    tile_values = (10.0, 20.0, 30.0)
    for tile_index, value in enumerate(tile_values):
        tile = slice(tile_index * 3, (tile_index + 1) * 3)
        volume[:, tile, 0] = value
        field[:, tile, 0] = value
    tiles = np.asarray(((0, 0, height, 3), (0, 3, height, 6), (0, 6, height, 9)), dtype=np.int32)
    transform = A.RandomGridShuffle(grid=(1, 3), p=1.0)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"tiles": tiles, "mapping": [1, 2, 0]}),
    )

    result = A.Compose([transform], strict=True)(image=volume, vector_field=field)

    for x in (1, 4, 7):
        np.testing.assert_array_equal(result["vector_field"][:, x, 0], result["image"][:, x, 0])


def test_grid_shuffle3d_reindexes_fields_with_non_involutive_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    depth, height, width = 2, 2, 9
    volume = np.zeros((depth, height, width, 1), dtype=np.float32)
    field = np.zeros((depth, height, width, 3), dtype=np.float32)
    tile_values = (10.0, 20.0, 30.0)
    for tile_index, value in enumerate(tile_values):
        tile = slice(tile_index * 3, (tile_index + 1) * 3)
        volume[:, :, tile, 0] = value
        field[:, :, tile, 0] = value
    tiles = np.asarray(
        (
            (0, 0, 0, depth, height, 3),
            (0, 0, 3, depth, height, 6),
            (0, 0, 6, depth, height, width),
        ),
        dtype=np.int32,
    )
    transform = A.GridShuffle3D(grid_zyx=(1, 1, 3), p=1.0)
    monkeypatch.setattr(
        transform,
        "sample_parameters",
        lambda *_args, **_kwargs: SampledParams(params={"tiles": tiles, "mapping": [1, 2, 0]}),
    )

    result = A.Compose([transform], strict=True)(volume=volume, vector_field3d=field)

    for x in (1, 4, 7):
        np.testing.assert_array_equal(result["vector_field3d"][:, :, x, 0], result["volume"][:, :, x, 0])
