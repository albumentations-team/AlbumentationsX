"""Numerical operations shared by geometric vector-field targets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from albucore import remap, remap3d
from numpy.typing import NDArray

from albumentations.core.type_definitions import CV2_BORDER_CONSTANT, CV2_INTER_LINEAR


def _finite_vectors(field: NDArray[np.generic]) -> NDArray[np.bool_]:
    valid = np.isfinite(field[..., 0])
    for component in range(1, field.shape[-1]):
        valid &= np.isfinite(field[..., component])
    return valid


def _pack_field_and_support(field: NDArray[np.float16] | NDArray[np.float32]) -> NDArray[np.float32]:
    valid = _finite_vectors(field)
    packed = np.empty((*field.shape[:-1], field.shape[-1] + 1), dtype=np.float32)
    vectors = packed[..., :-1]
    vectors[...] = field
    vectors[~valid] = 0
    packed[..., -1] = valid
    return packed


def _normalize_sampled_field(
    vectors: NDArray[np.float32],
    support: NDArray[np.float32],
    in_domain: NDArray[np.bool_],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    supported = in_domain & (support > 0)
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(vectors, support[..., None], out=vectors, where=supported[..., None])
    supported &= _finite_vectors(vectors)
    vectors[~supported] = np.nan
    return vectors, supported


def resample_field_2d(
    field: NDArray[np.float16] | NDArray[np.float32],
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Bilinearly resample a channel-last field, excluding invalid vectors and border samples."""
    output_shape = map_x.shape
    if field.size == 0 or map_x.size == 0:
        return np.full((*output_shape, field.shape[-1]), np.nan, dtype=np.float32), np.zeros(output_shape, dtype=bool)

    finite_map = np.isfinite(map_x) & np.isfinite(map_y)
    source_height, source_width = field.shape[:2]
    in_domain = (
        finite_map & (map_x >= -0.5) & (map_x < source_width - 0.5) & (map_y >= -0.5) & (map_y < source_height - 0.5)
    )
    if not finite_map.all():
        map_x = np.where(finite_map, map_x, np.float32(-1))
        map_y = np.where(finite_map, map_y, np.float32(-1))
    valid = _finite_vectors(field)
    numerator_input = field.astype(np.float32, order="C", copy=True)
    numerator_input[~valid] = 0
    numerator = remap(
        numerator_input,
        map_x,
        map_y,
        interpolation=CV2_INTER_LINEAR,
        border_mode=CV2_BORDER_CONSTANT,
        border_value=0,
    )
    support = remap(
        valid[..., None].astype(np.float32),
        map_x,
        map_y,
        interpolation=CV2_INTER_LINEAR,
        border_mode=CV2_BORDER_CONSTANT,
        border_value=0,
    )[..., 0]
    return _normalize_sampled_field(numerator, support, in_domain)


def pull_map_from_matrix_2d(
    matrix: NDArray[np.float32],
    output_shape: tuple[int, int],
    source_shape: tuple[int, int],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Build a pixel-center pull map and source-domain mask from a forward affine or perspective matrix."""
    forward_matrix = np.asarray(matrix, dtype=np.float32)
    if forward_matrix.shape == (2, 3):
        homogeneous_matrix = np.vstack((forward_matrix, np.asarray((0.0, 0.0, 1.0), dtype=np.float32)))
    elif forward_matrix.shape == (3, 3):
        homogeneous_matrix = forward_matrix
    else:
        output_height, output_width = output_shape
        invalid_map = np.full((output_height, output_width), np.nan, dtype=np.float32)
        invalid_domain = np.zeros((output_height, output_width), dtype=bool)
        return invalid_map, invalid_map.copy(), invalid_domain

    try:
        inverse = np.linalg.inv(homogeneous_matrix).astype(np.float32, copy=False)
    except np.linalg.LinAlgError:
        output_height, output_width = output_shape
        invalid_map = np.full((output_height, output_width), np.nan, dtype=np.float32)
        return invalid_map, invalid_map.copy(), np.zeros((output_height, output_width), dtype=bool)

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        output_height, output_width = output_shape
        output_y = np.arange(output_height, dtype=np.float32)[:, None]
        output_x = np.arange(output_width, dtype=np.float32)[None, :]
        denominator = inverse[2, 0] * output_x + inverse[2, 1] * output_y + inverse[2, 2]
        map_x = (inverse[0, 0] * output_x + inverse[0, 1] * output_y + inverse[0, 2]) / denominator
        map_y = (inverse[1, 0] * output_x + inverse[1, 1] * output_y + inverse[1, 2]) / denominator

    source_height, source_width = source_shape
    domain = np.isfinite(map_x) & np.isfinite(map_y) & (denominator != 0)
    domain &= (map_x >= -0.5) & (map_x < source_width - 0.5) & (map_y >= -0.5) & (map_y < source_height - 0.5)
    return np.asarray(map_x, dtype=np.float32), np.asarray(map_y, dtype=np.float32), domain


def _coordinates_to_grid_3d(
    x_coordinates: NDArray[np.float32],
    y_coordinates: NDArray[np.float32],
    z_coordinates: NDArray[np.float32],
    source_shape: tuple[int, int, int],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Convert voxel-center coordinates to an align-corners-false grid and its source-cell domain."""
    source_depth, source_height, source_width = source_shape
    finite = np.isfinite(x_coordinates) & np.isfinite(y_coordinates) & np.isfinite(z_coordinates)
    in_domain = finite & (x_coordinates >= -0.5) & (x_coordinates < source_width - 0.5)
    in_domain &= (y_coordinates >= -0.5) & (y_coordinates < source_height - 0.5)
    in_domain &= (z_coordinates >= -0.5) & (z_coordinates < source_depth - 0.5)
    grid = np.stack(
        (
            2 * (x_coordinates + 0.5) / source_width - 1,
            2 * (y_coordinates + 0.5) / source_height - 1,
            2 * (z_coordinates + 0.5) / source_depth - 1,
        ),
        axis=-1,
    ).astype(np.float32, copy=False)
    grid[~finite] = np.float32(2)
    return grid, in_domain


def pull_map_from_matrix_3d(
    matrix: NDArray[np.float32],
    output_shape: tuple[int, int, int],
    source_shape: tuple[int, int, int],
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.bool_],
]:
    """Build a pixel-center pull grid for a forward 3D affine matrix."""
    forward_matrix = np.asarray(matrix, dtype=np.float32)
    if forward_matrix.shape == (3, 4):
        forward_matrix = np.vstack((forward_matrix, np.asarray((0, 0, 0, 1), dtype=np.float32)))
    if forward_matrix.shape != (4, 4):
        output_depth, output_height, output_width = output_shape
        invalid = np.full((output_depth, output_height, output_width), np.nan, dtype=np.float32)
        return invalid, invalid.copy(), invalid.copy(), invalid.copy(), np.zeros(invalid.shape, dtype=bool)
    try:
        inverse = np.linalg.inv(forward_matrix).astype(np.float32, copy=False)
    except np.linalg.LinAlgError:
        output_depth, output_height, output_width = output_shape
        invalid = np.full((output_depth, output_height, output_width), np.nan, dtype=np.float32)
        return invalid, invalid.copy(), invalid.copy(), invalid.copy(), np.zeros(invalid.shape, dtype=bool)

    output_depth, output_height, output_width = output_shape
    z_coordinates = np.arange(output_depth, dtype=np.float32)[:, None, None]
    y_coordinates = np.arange(output_height, dtype=np.float32)[None, :, None]
    x_coordinates = np.arange(output_width, dtype=np.float32)[None, None, :]
    denominator = (
        inverse[3, 0] * x_coordinates + inverse[3, 1] * y_coordinates + inverse[3, 2] * z_coordinates + inverse[3, 3]
    )
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        source_x = (
            inverse[0, 0] * x_coordinates
            + inverse[0, 1] * y_coordinates
            + inverse[0, 2] * z_coordinates
            + inverse[0, 3]
        ) / denominator
        source_y = (
            inverse[1, 0] * x_coordinates
            + inverse[1, 1] * y_coordinates
            + inverse[1, 2] * z_coordinates
            + inverse[1, 3]
        ) / denominator
        source_z = (
            inverse[2, 0] * x_coordinates
            + inverse[2, 1] * y_coordinates
            + inverse[2, 2] * z_coordinates
            + inverse[2, 3]
        ) / denominator
    grid, domain = _coordinates_to_grid_3d(source_x, source_y, source_z, source_shape)
    domain &= denominator != 0
    return (
        grid,
        source_x.astype(np.float32, copy=False),
        source_y.astype(np.float32, copy=False),
        source_z.astype(np.float32, copy=False),
        domain,
    )


def resample_field_3d(
    field: NDArray[np.float16] | NDArray[np.float32],
    sampling_grid: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Trilinearly resample a channel-last field with shared finite-vector support."""
    if field.size == 0 or sampling_grid.size == 0:
        output_shape = sampling_grid.shape[:3]
        return np.full((*output_shape, field.shape[-1]), np.nan, dtype=np.float32), np.zeros(output_shape, dtype=bool)
    return _resample_packed_field_3d(_pack_field_and_support(field), np.asarray(sampling_grid, dtype=np.float32))


def _resample_packed_field_3d(
    packed_field: NDArray[np.float32],
    normalized_grid: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    source_depth, source_height, source_width = packed_field.shape[:3]
    source_x = (normalized_grid[..., 0] + 1) * (source_width / 2) - 0.5
    source_y = (normalized_grid[..., 1] + 1) * (source_height / 2) - 0.5
    source_z = (normalized_grid[..., 2] + 1) * (source_depth / 2) - 0.5
    finite_map = _finite_vectors(normalized_grid)
    in_domain = finite_map & (source_x >= -0.5) & (source_x < source_width - 0.5)
    in_domain &= (source_y >= -0.5) & (source_y < source_height - 0.5)
    in_domain &= (source_z >= -0.5) & (source_z < source_depth - 0.5)
    sampled = remap3d(packed_field, normalized_grid, interpolation=CV2_INTER_LINEAR)
    return _normalize_sampled_field(sampled[..., :-1], sampled[..., -1], in_domain)


def warp_vector_field_3d(
    field: NDArray[np.float16] | NDArray[np.float32],
    matrix: NDArray[np.float32],
    output_shape: tuple[int, int, int],
    *,
    semantics: str,
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Resample a 3D field and apply an affine differential or endpoint mapping."""
    forward_matrix = np.asarray(matrix, dtype=np.float32)
    offset = _integer_translation(forward_matrix, spatial_rank=3)
    if offset is not None:
        return translate_vector_field(field, output_shape, offset)
    if forward_matrix.shape == (3, 4):
        forward_matrix = np.vstack((forward_matrix, np.asarray((0, 0, 0, 1), dtype=np.float32)))
    if forward_matrix.shape != (4, 4):
        return cast(
            "NDArray[np.float16] | NDArray[np.float32]",
            np.full((*output_shape, field.shape[-1]), np.nan, dtype=field.dtype),
        )
    grid, source_x, source_y, source_z, source_domain = pull_map_from_matrix_3d(
        forward_matrix,
        output_shape,
        field.shape[:3],
    )
    sampled, supported = resample_field_3d(field, grid)
    supported &= source_domain

    if semantics == "displacement3d":
        output_depth, output_height, output_width = output_shape
        output_z = np.arange(output_depth, dtype=np.float32)[:, None, None]
        output_y = np.arange(output_height, dtype=np.float32)[None, :, None]
        output_x = np.arange(output_width, dtype=np.float32)[None, None, :]
        endpoint_x = source_x + sampled[..., 0]
        endpoint_y = source_y + sampled[..., 1]
        endpoint_z = source_z + sampled[..., 2]
        homogeneous = (
            forward_matrix[3, 0] * endpoint_x
            + forward_matrix[3, 1] * endpoint_y
            + forward_matrix[3, 2] * endpoint_z
            + forward_matrix[3, 3]
        )
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            mapped_x = (
                forward_matrix[0, 0] * endpoint_x
                + forward_matrix[0, 1] * endpoint_y
                + forward_matrix[0, 2] * endpoint_z
                + forward_matrix[0, 3]
            ) / homogeneous
            mapped_y = (
                forward_matrix[1, 0] * endpoint_x
                + forward_matrix[1, 1] * endpoint_y
                + forward_matrix[1, 2] * endpoint_z
                + forward_matrix[1, 3]
            ) / homogeneous
            mapped_z = (
                forward_matrix[2, 0] * endpoint_x
                + forward_matrix[2, 1] * endpoint_y
                + forward_matrix[2, 2] * endpoint_z
                + forward_matrix[2, 3]
            ) / homogeneous
        result = np.stack((mapped_x - output_x, mapped_y - output_y, mapped_z - output_z), axis=-1)
        supported &= _finite_vectors(result) & (homogeneous != 0)
        result[~supported] = np.nan
        return restore_vector_field_dtype(result, field.dtype)

    result = transform_vector_components_3d(
        sampled,
        forward_matrix[:3, :3],
        semantics=semantics,
    )
    result[~supported] = np.nan
    return restore_vector_field_dtype(result, field.dtype)


def crop_and_resize_vector_field_3d(
    field: NDArray[np.float16] | NDArray[np.float32],
    crop_coords: tuple[int, int, int, int, int, int],
    output_shape: tuple[int, int, int],
    *,
    semantics: str,
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Crop a 3D field before resizing so discarded voxels cannot enter interpolation support."""
    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
    cropped = field[z_min:z_max, y_min:y_max, x_min:x_max]
    crop_depth, crop_height, crop_width = cropped.shape[:3]
    output_depth, output_height, output_width = output_shape
    scale_x = output_width / crop_width
    scale_y = output_height / crop_height
    scale_z = output_depth / crop_depth
    matrix = np.asarray(
        (
            (scale_x, 0, 0, (scale_x - 1) / 2),
            (0, scale_y, 0, (scale_y - 1) / 2),
            (0, 0, scale_z, (scale_z - 1) / 2),
        ),
        dtype=np.float32,
    )
    return warp_vector_field_3d(cropped, matrix, output_shape, semantics=semantics)


def _evaluate_control_grid_float32(
    points: NDArray[np.float32],
    coefficients: NDArray[np.float32],
    image_shape: tuple[int, int],
) -> NDArray[np.float32]:
    """Evaluate one cubic control lattice with the float32 basis used by raster map generation."""
    rows, columns = coefficients.shape[:2]
    height, width = image_shape

    def axis_parameters(coordinates: NDArray[np.float32], image_length: int, count: int) -> tuple[Any, Any]:
        spans = count - 3
        normalized = np.zeros_like(coordinates, dtype=np.float32)
        if image_length > 1:
            np.multiply(coordinates, np.float32(spans / (image_length - 1)), out=normalized)
        finite = np.isfinite(coordinates) & np.isfinite(normalized)
        normalized = np.nan_to_num(
            normalized,
            copy=False,
            nan=0.0,
            posinf=float(count + 4),
            neginf=-4.0,
        )
        np.clip(normalized, np.float32(-4), np.float32(count + 4), out=normalized)
        base = np.floor(normalized).astype(np.intp)
        t = normalized - base.astype(np.float32)
        t_squared = t * t
        t_cubed = t_squared * t
        one_minus_t = np.float32(1) - t
        weights = np.stack(
            (
                one_minus_t * one_minus_t * one_minus_t / np.float32(6),
                (np.float32(3) * t_cubed - np.float32(6) * t_squared + np.float32(4)) / np.float32(6),
                (-np.float32(3) * t_cubed + np.float32(3) * t_squared + np.float32(3) * t + np.float32(1))
                / np.float32(6),
                t_cubed / np.float32(6),
            ),
            axis=-1,
        )
        indices = base[:, None] + np.arange(4, dtype=np.intp)[None, :]
        valid = (indices >= 0) & (indices < count) & finite[:, None]
        return np.clip(indices, 0, count - 1), weights * valid

    row_indices, row_weights = axis_parameters(points[:, 1], height, rows)
    column_indices, column_weights = axis_parameters(points[:, 0], width, columns)
    control = np.asarray(coefficients, dtype=np.float32)
    output = np.zeros((len(points), control.shape[-1]), dtype=np.float32)
    for row_tap in range(4):
        for column_tap in range(4):
            weight = row_weights[:, row_tap] * column_weights[:, column_tap]
            output += control[row_indices[:, row_tap], column_indices[:, column_tap]] * weight[:, None]
    return output


def _elastic_pull_displacement_points_3d(
    points: NDArray[np.float32],
    coefficients: Mapping[str, Any],
    volume_shape: tuple[int, int, int],
) -> NDArray[np.float32]:
    depth, height, width = volume_shape
    points = np.asarray(points, dtype=np.float32)
    displacement = np.zeros((len(points), 3), dtype=np.float32)
    displacement[:, :2] += _evaluate_control_grid_float32(
        points[:, :2],
        np.asarray(coefficients["xy"], dtype=np.float32),
        (height, width),
    )
    displacement[:, (0, 2)] += _evaluate_control_grid_float32(
        points[:, (0, 2)],
        np.asarray(coefficients["xz"], dtype=np.float32),
        (depth, width),
    )
    displacement[:, 1:3] += _evaluate_control_grid_float32(
        points[:, 1:3],
        np.asarray(coefficients["yz"], dtype=np.float32),
        (depth, height),
    )
    return displacement / np.float32(3)


def _inverse_elastic_pull_points_3d(
    source_points: NDArray[np.float32],
    coefficients: Mapping[str, Any],
    volume_shape: tuple[int, int, int],
    *,
    max_iterations: int,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    transformed_points = np.asarray(source_points, dtype=np.float32).copy()
    finite_points = np.isfinite(transformed_points).all(axis=-1)
    converged = np.zeros(len(transformed_points), dtype=bool)
    for _ in range(max_iterations):
        pull_displacement = _elastic_pull_displacement_points_3d(
            transformed_points,
            coefficients,
            volume_shape,
        )
        updated = source_points - pull_displacement
        residual = np.max(np.abs(updated - transformed_points), axis=-1)
        converged |= finite_points & np.isfinite(residual) & (residual <= np.float32(1e-3))
        active = finite_points & ~converged & np.isfinite(updated).all(axis=-1)
        transformed_points[active] = updated[active]
        if not np.any(active):
            break

    final_pull = _elastic_pull_displacement_points_3d(transformed_points, coefficients, volume_shape)
    residual = np.max(np.abs(transformed_points + final_pull - source_points), axis=-1)
    converged &= np.isfinite(residual) & (residual <= np.float32(1e-3))
    return transformed_points, converged


_PullJacobian3D = tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]


def _coordinate_derivative_3d(
    values: NDArray[np.float32],
    axis: int,
    identity_axis: int,
) -> NDArray[np.float32]:
    if values.shape[axis] == 1:
        return np.full(values.shape, 1 if axis == identity_axis else 0, dtype=np.float32)
    return np.gradient(values, axis=axis).astype(np.float32, copy=False)


def _pull_coordinates_and_jacobian_3d(
    sampling_grid: NDArray[np.float32],
    block_start: int,
    block_end: int,
    source_shape: tuple[int, int, int],
) -> tuple[NDArray[np.float32], _PullJacobian3D, NDArray[np.float32]]:
    output_depth = sampling_grid.shape[0]
    source_depth, source_height, source_width = source_shape
    halo_start = max(0, block_start - 1)
    halo_end = min(output_depth, block_end + 1)
    halo_grid = sampling_grid[halo_start:halo_end]
    halo_x = np.asarray((halo_grid[..., 0] + 1) * (source_width / 2) - 0.5, dtype=np.float32)
    halo_y = np.asarray((halo_grid[..., 1] + 1) * (source_height / 2) - 0.5, dtype=np.float32)
    halo_z = np.asarray((halo_grid[..., 2] + 1) * (source_depth / 2) - 0.5, dtype=np.float32)
    halo_slice = slice(block_start - halo_start, block_end - halo_start)
    source_x, source_y, source_z = halo_x[halo_slice], halo_y[halo_slice], halo_z[halo_slice]
    jacobian: _PullJacobian3D = (
        _coordinate_derivative_3d(source_x, 2, 2),
        _coordinate_derivative_3d(source_x, 1, 2),
        _coordinate_derivative_3d(halo_x, 0, 2)[halo_slice],
        _coordinate_derivative_3d(source_y, 2, 1),
        _coordinate_derivative_3d(source_y, 1, 1),
        _coordinate_derivative_3d(halo_y, 0, 1)[halo_slice],
        _coordinate_derivative_3d(source_z, 2, 0),
        _coordinate_derivative_3d(source_z, 1, 0),
        _coordinate_derivative_3d(halo_z, 0, 0)[halo_slice],
    )
    a, b, c, d, e, f, g, h, i = jacobian
    determinant = np.asarray(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g), dtype=np.float32)
    source_coordinates = np.asarray(np.stack((source_x, source_y, source_z), axis=-1), dtype=np.float32)
    return source_coordinates, jacobian, determinant


def _transform_pull_field_block_3d(
    sampled: NDArray[np.float32],
    jacobian: _PullJacobian3D,
    determinant: NDArray[np.float32],
    supported: NDArray[np.bool_],
    semantics: str,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    a, b, c, d, e, f, g, h, i = jacobian
    valid = np.asarray(supported & np.isfinite(determinant) & (determinant > np.float32(1e-8)), dtype=np.bool_)
    gx, gy, gz = (sampled[..., index] for index in range(3))
    if semantics in {"gradient3d", "normal3d"}:
        result = np.stack((a * gx + d * gy + g * gz, b * gx + e * gy + h * gz, c * gx + f * gy + i * gz), axis=-1)
    else:
        cofactors = (
            e * i - f * h,
            c * h - b * i,
            b * f - c * e,
            f * g - d * i,
            a * i - c * g,
            c * d - a * f,
            d * h - e * g,
            b * g - a * h,
            a * e - b * d,
        )
        c00, c01, c02, c10, c11, c12, c20, c21, c22 = cofactors
        result = np.stack(
            (c00 * gx + c01 * gy + c02 * gz, c10 * gx + c11 * gy + c12 * gz, c20 * gx + c21 * gy + c22 * gz),
            axis=-1,
        )
        np.divide(result, determinant[..., None], out=result, where=valid[..., None])
    if semantics == "normal3d":
        lengths = np.linalg.norm(result, axis=-1)
        normal_valid = np.isfinite(lengths) & (lengths > 0)
        np.divide(result, lengths[..., None], out=result, where=normal_valid[..., None])
        valid &= normal_valid
    if semantics != "displacement3d":
        result[~valid] = np.nan
    return np.asarray(result, dtype=np.float32), valid


def _invert_displacement_block_3d(
    result: NDArray[np.float32],
    valid: NDArray[np.bool_],
    source_coordinates: NDArray[np.float32],
    sampled: NDArray[np.float32],
    packed_pull_grid: NDArray[np.float32],
    block_start: int,
    inverse_iterations: int,
    inverse_model: Mapping[str, Any] | None,
    source_shape: tuple[int, int, int],
) -> None:
    output_depth, output_height, output_width = packed_pull_grid.shape[:3]
    output_z, output_y, output_x = np.mgrid[
        block_start : block_start + result.shape[0],
        :output_height,
        :output_width,
    ].astype(np.float32)
    target_x = source_coordinates[..., 0] + sampled[..., 0]
    target_y = source_coordinates[..., 1] + sampled[..., 1]
    target_z = source_coordinates[..., 2] + sampled[..., 2]
    query_x = output_x + result[..., 0]
    query_y = output_y + result[..., 1]
    query_z = output_z + result[..., 2]
    converged = np.zeros(valid.shape, dtype=bool)
    model_resolved = np.zeros(valid.shape, dtype=bool)

    for _ in range(inverse_iterations):
        endpoint_grid, endpoint_domain = _coordinates_to_grid_3d(
            query_x,
            query_y,
            query_z,
            (output_depth, output_height, output_width),
        )
        sampled_map, pull_supported = _resample_packed_field_3d(packed_pull_grid, endpoint_grid)
        endpoint_x = (sampled_map[..., 0] + 1) * (source_shape[-1] / 2) - 0.5
        endpoint_y = (sampled_map[..., 1] + 1) * (source_shape[1] / 2) - 0.5
        endpoint_z = (sampled_map[..., 2] + 1) * (source_shape[0] / 2) - 0.5
        residual_x, residual_y, residual_z = target_x - endpoint_x, target_y - endpoint_y, target_z - endpoint_z
        residual = np.sqrt(residual_x * residual_x + residual_y * residual_y + residual_z * residual_z)
        converged |= np.isfinite(residual) & (residual <= np.float32(1e-3))
        active = valid & endpoint_domain & pull_supported & ~converged
        query_x = np.where(active, residual_x + query_x, query_x)
        query_y = np.where(active, residual_y + query_y, query_y)
        query_z = np.where(active, residual_z + query_z, query_z)
        if not active.any():
            break

    if inverse_model is not None:
        fallback = valid & ~converged & np.isfinite(target_x) & np.isfinite(target_y) & np.isfinite(target_z)
        if fallback.any():
            endpoints = np.stack((target_x[fallback], target_y[fallback], target_z[fallback]), axis=-1)
            mapped, mapped_valid = _inverse_elastic_pull_points_3d(
                endpoints,
                inverse_model,
                source_shape,
                max_iterations=inverse_iterations,
            )
            query_x[fallback], query_y[fallback], query_z[fallback] = mapped.T
            converged[fallback] = mapped_valid
            model_resolved[fallback] = mapped_valid

    inside_output = (
        (query_x >= -0.5)
        & (query_x < output_width - 0.5)
        & (query_y >= -0.5)
        & (query_y < output_height - 0.5)
        & (query_z >= -0.5)
        & (query_z < output_depth - 0.5)
    )
    valid &= converged & (inside_output | model_resolved)
    result[..., 0] = query_x - output_x
    result[..., 1] = query_y - output_y
    result[..., 2] = query_z - output_z
    result[~valid] = np.nan


def warp_vector_field_from_pull_grid_3d(
    field: NDArray[np.float16] | NDArray[np.float32],
    sampling_grid: NDArray[np.float32],
    *,
    semantics: str,
    inverse_iterations: int = 32,
    inverse_model: Mapping[str, Any] | None = None,
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Transform a 3D field through a dense normalized pull map in bounded depth slabs."""
    normalized_grid = np.asarray(sampling_grid, dtype=np.float32)
    source_shape = field.shape[:3]
    output_shape = normalized_grid.shape[:3]
    if field.size == 0 or normalized_grid.size == 0:
        return cast("NDArray[np.float16] | NDArray[np.float32]", np.full((*output_shape, 3), np.nan, dtype=field.dtype))
    result = np.empty((*output_shape, 3), dtype=np.float32)
    packed_field = _pack_field_and_support(field)
    packed_pull_grid = _pack_field_and_support(normalized_grid) if semantics == "displacement3d" else None
    output_depth = output_shape[0]

    for block_start in range(0, output_depth, 8):
        block_end = min(output_depth, block_start + 8)
        source_coordinates, jacobian, determinant = _pull_coordinates_and_jacobian_3d(
            normalized_grid,
            block_start,
            block_end,
            source_shape,
        )
        sampled, supported = _resample_packed_field_3d(packed_field, normalized_grid[block_start:block_end])
        block_result, valid = _transform_pull_field_block_3d(sampled, jacobian, determinant, supported, semantics)
        if packed_pull_grid is not None:
            _invert_displacement_block_3d(
                block_result,
                valid,
                source_coordinates,
                sampled,
                packed_pull_grid,
                block_start,
                inverse_iterations,
                inverse_model,
                source_shape,
            )
        result[block_start:block_end] = block_result
    return restore_vector_field_dtype(result, field.dtype)


def _project_points_2d(
    matrix: NDArray[np.float32],
    x_coordinates: NDArray[np.float32],
    y_coordinates: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Project pixel-coordinate arrays through an affine or perspective forward matrix."""
    forward_matrix = np.asarray(matrix, dtype=np.float32)
    if forward_matrix.shape == (2, 3):
        output_x = forward_matrix[0, 0] * x_coordinates + forward_matrix[0, 1] * y_coordinates + forward_matrix[0, 2]
        output_y = forward_matrix[1, 0] * x_coordinates + forward_matrix[1, 1] * y_coordinates + forward_matrix[1, 2]
        finite = np.isfinite(output_x) & np.isfinite(output_y)
    else:
        denominator = forward_matrix[2, 0] * x_coordinates + forward_matrix[2, 1] * y_coordinates + forward_matrix[2, 2]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            output_x = (
                forward_matrix[0, 0] * x_coordinates + forward_matrix[0, 1] * y_coordinates + forward_matrix[0, 2]
            ) / denominator
            output_y = (
                forward_matrix[1, 0] * x_coordinates + forward_matrix[1, 1] * y_coordinates + forward_matrix[1, 2]
            ) / denominator
        finite = np.isfinite(output_x) & np.isfinite(output_y) & (denominator != 0)
    return (
        np.asarray(output_x, dtype=np.float32),
        np.asarray(output_y, dtype=np.float32),
        finite,
    )


def translate_vector_field(
    field: NDArray[np.float16] | NDArray[np.float32],
    output_shape: tuple[int, ...],
    offset: tuple[int, ...],
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Copy overlapping samples at whole-pixel or whole-voxel offsets and fill padding with NaN."""
    spatial_rank = len(output_shape)
    source_shape = field.shape[-spatial_rank - 1 : -1]
    if source_shape == output_shape and not any(offset):
        return field

    leading_shape = field.shape[: -spatial_rank - 1]
    bounds = tuple(
        (max(0, -shift), min(source_size, output_size - shift))
        for source_size, output_size, shift in zip(source_shape, output_shape, offset, strict=True)
    )
    if any(start >= stop for start, stop in bounds):
        return cast(
            "NDArray[np.float16] | NDArray[np.float32]",
            np.full((*leading_shape, *output_shape, field.shape[-1]), np.nan, dtype=field.dtype),
        )

    leading_slices = (slice(None),) * len(leading_shape)
    region_slices = (*leading_slices, *(slice(start, stop) for start, stop in bounds), slice(None))
    region = field[region_slices]
    padding = tuple(
        (start + shift, output_size - stop - shift)
        for (start, stop), shift, output_size in zip(bounds, offset, output_shape, strict=True)
    )
    if not any(before or after for before, after in padding):
        return region
    padded = np.pad(region, ((0, 0),) * len(leading_shape) + padding + ((0, 0),), constant_values=np.nan)
    return cast("NDArray[np.float16] | NDArray[np.float32]", padded)


def _integer_translation(matrix: NDArray[np.float32], *, spatial_rank: int) -> tuple[int, ...] | None:
    if matrix.shape == (spatial_rank + 1, spatial_rank + 1):
        if not np.array_equal(matrix[-1], (0,) * spatial_rank + (1,)):
            return None
        matrix = matrix[:-1]
    if matrix.shape != (spatial_rank, spatial_rank + 1) or not np.array_equal(
        matrix[:, :-1],
        np.eye(spatial_rank, dtype=np.float32),
    ):
        return None
    # The matrix uses XYZ order, while slices follow the array's spatial axes.
    offset = tuple(float(value) for value in matrix[::-1, -1])
    return tuple(int(value) for value in offset) if all(value.is_integer() for value in offset) else None


def warp_vector_field_2d(
    field: NDArray[np.float16] | NDArray[np.float32],
    matrix: NDArray[np.float32],
    output_shape: tuple[int, int],
    *,
    semantics: str,
    crop_coords: tuple[int, int, int, int] | None = None,
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Translate exactly or resample and transform the components in the input dtype."""
    offset = _integer_translation(matrix, spatial_rank=2)
    if offset is not None:
        translated = translate_vector_field(field, output_shape, offset)
        return translated if crop_coords is None else crop_vector_field_2d(translated, crop_coords)
    if field.ndim == 4:
        transformed = np.stack([_warp_vector_field_2d(plane, matrix, output_shape, semantics) for plane in field])
    else:
        transformed = _warp_vector_field_2d(field, matrix, output_shape, semantics)
    cropped = transformed if crop_coords is None else crop_vector_field_2d(transformed, crop_coords)
    return restore_vector_field_dtype(cropped, field.dtype)


def _warp_vector_field_2d(
    field: NDArray[np.float16] | NDArray[np.float32],
    matrix: NDArray[np.float32],
    output_shape: tuple[int, int],
    semantics: str,
) -> NDArray[np.float32]:
    source_shape = field.shape[:2]
    map_x, map_y, source_domain = pull_map_from_matrix_2d(matrix, output_shape, source_shape)
    sampled, _ = resample_field_2d(field, map_x, map_y)

    if semantics in {"displacement", "displacement3d"}:
        output_y = np.arange(output_shape[0], dtype=np.float32)[:, None]
        output_x = np.arange(output_shape[1], dtype=np.float32)[None, :]
        endpoint_x, endpoint_y, endpoint_finite = _project_points_2d(
            matrix,
            map_x + sampled[..., 0],
            map_y + sampled[..., 1],
        )
        np.subtract(endpoint_x, output_x, out=sampled[..., 0])
        np.subtract(endpoint_y, output_y, out=sampled[..., 1])
        sampled[~(source_domain & endpoint_finite)] = np.nan
        return sampled

    if matrix.shape == (2, 3):
        if semantics in {"gradient3d", "vector_field3d", "normal3d"}:
            forward_jacobian = np.eye(3, dtype=np.float32)
            forward_jacobian[:2, :2] = matrix[:2, :2]
            transformed = transform_vector_components_3d(sampled, forward_jacobian, semantics=semantics)
        else:
            transformed = transform_vector_components_2d(sampled, matrix[:2, :2], semantics=semantics)
        transformed[~source_domain] = np.nan
        return transformed

    m = np.asarray(matrix, dtype=np.float32)
    denominator = m[2, 0] * map_x + m[2, 1] * map_y + m[2, 2]
    projected_x = m[0, 0] * map_x + m[0, 1] * map_y + m[0, 2]
    projected_y = m[1, 0] * map_x + m[1, 1] * map_y + m[1, 2]
    denominator_squared = denominator * denominator
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        jacobian_xx = (m[0, 0] * denominator - projected_x * m[2, 0]) / denominator_squared
        jacobian_xy = (m[0, 1] * denominator - projected_x * m[2, 1]) / denominator_squared
        jacobian_yx = (m[1, 0] * denominator - projected_y * m[2, 0]) / denominator_squared
        jacobian_yy = (m[1, 1] * denominator - projected_y * m[2, 1]) / denominator_squared
    jacobian_determinant = jacobian_xx * jacobian_yy - jacobian_xy * jacobian_yx
    local_valid = source_domain & np.isfinite(jacobian_determinant) & (jacobian_determinant != 0)
    if semantics in {"gradient", "gradient3d", "normal", "normal3d"}:
        transformed_x = (jacobian_yy * sampled[..., 0] - jacobian_yx * sampled[..., 1]) / jacobian_determinant
        transformed_y = (-jacobian_xy * sampled[..., 0] + jacobian_xx * sampled[..., 1]) / jacobian_determinant
    else:
        transformed_x = jacobian_xx * sampled[..., 0] + jacobian_xy * sampled[..., 1]
        transformed_y = jacobian_yx * sampled[..., 0] + jacobian_yy * sampled[..., 1]
    sampled[..., 0] = transformed_x
    sampled[..., 1] = transformed_y
    if semantics in {"normal", "normal3d"}:
        lengths = np.linalg.norm(sampled, axis=-1)
        normal_valid = np.isfinite(lengths) & (lengths > 0)
        np.divide(sampled, lengths[..., None], out=sampled, where=normal_valid[..., None])
        local_valid &= normal_valid
    sampled[~local_valid] = np.nan
    return sampled


def crop_vector_field_2d(
    field: NDArray[np.float16] | NDArray[np.float32],
    crop_coords: tuple[int, int, int, int],
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Return the 2D crop view for a single field or a depth stack of fields."""
    x_min, y_min, x_max, y_max = crop_coords
    if field.ndim == 4:
        return field[:, y_min:y_max, x_min:x_max]
    return field[y_min:y_max, x_min:x_max]


def crop_and_resize_vector_field_2d(
    field: NDArray[np.float16] | NDArray[np.float32],
    crop_coords: tuple[int, int, int, int],
    output_shape: tuple[int, int],
    *,
    semantics: str,
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Crop a 2D field before resizing so discarded pixels cannot enter interpolation support."""
    x_min, y_min, x_max, y_max = crop_coords
    cropped = crop_vector_field_2d(field, crop_coords)
    output_height, output_width = output_shape
    scale_x = output_width / (x_max - x_min)
    scale_y = output_height / (y_max - y_min)
    matrix = np.asarray(
        (
            (scale_x, 0, (scale_x - 1) / 2),
            (0, scale_y, (scale_y - 1) / 2),
        ),
        dtype=np.float32,
    )
    return warp_vector_field_2d(cropped, matrix, output_shape, semantics=semantics)


def _pull_jacobian_2d(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Differentiate a pixel-coordinate pull map along output X and Y."""
    if min(map_x.shape) < 2:
        invalid = np.full(map_x.shape, np.nan, dtype=np.float32)
        return invalid, invalid.copy(), invalid.copy(), invalid.copy()
    map_x_dy, map_x_dx = np.gradient(map_x.astype(np.float32, copy=False))
    map_y_dy, map_y_dx = np.gradient(map_y.astype(np.float32, copy=False))
    return (
        np.asarray(map_x_dx, dtype=np.float32),
        np.asarray(map_x_dy, dtype=np.float32),
        np.asarray(map_y_dx, dtype=np.float32),
        np.asarray(map_y_dy, dtype=np.float32),
    )


def _inverse_elastic_pull_points_2d(
    source_points: NDArray[np.float32],
    coefficients: NDArray[np.float32],
    image_shape: tuple[int, int],
    *,
    max_iterations: int = 32,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    transformed = np.asarray(source_points, dtype=np.float32).copy()
    finite = np.isfinite(transformed).all(axis=-1)
    converged = np.zeros(len(transformed), dtype=bool)
    for _ in range(max_iterations):
        pull_displacement = _evaluate_control_grid_float32(transformed, coefficients, image_shape)
        updated = source_points - pull_displacement
        residual = np.max(np.abs(updated - transformed), axis=-1)
        converged |= finite & np.isfinite(residual) & (residual <= np.float32(1e-3))
        active = finite & ~converged & np.isfinite(updated).all(axis=-1)
        transformed[active] = updated[active]
        if not active.any():
            break

    final_displacement = _evaluate_control_grid_float32(transformed, coefficients, image_shape)
    residual = np.max(np.abs(transformed + final_displacement - source_points), axis=-1)
    converged &= np.isfinite(residual) & (residual <= np.float32(1e-3))
    return transformed, converged


_Coordinate = NDArray[np.float64]
_Point2D = tuple[_Coordinate, _Coordinate]
_HighLow = tuple[_Coordinate, _Coordinate]
_PullJacobian2D = tuple[_Coordinate, _Coordinate, _Coordinate, _Coordinate]
_PullSlopes2D = tuple[_Coordinate, _Coordinate, _Coordinate]
_PullStepData2D = tuple[_PullSlopes2D, _PullSlopes2D, _Coordinate, NDArray[np.bool_], NDArray[np.bool_]]
_PullCells2D = tuple[NDArray[np.intp], NDArray[np.intp], _Coordinate, _Coordinate]


def _interpolate_coordinate(
    start: _Coordinate, end: _Coordinate, fraction: _Coordinate
) -> tuple[_Coordinate, _Coordinate]:
    """Return the value and the same difference used to interpolate it."""
    # Ignore a missing corner only where its weight is exactly zero, including on NaN seams.
    delta = end - start
    value = start + fraction * delta
    np.copyto(value, start, where=fraction == 0)
    np.copyto(value, end, where=fraction == 1)
    return value, delta


def _pull_cell_index_2d(point: _Coordinate, shift: _Coordinate, size: int) -> NDArray[np.intp]:
    """Choose the cell before rounding the displacement onto an integer seam."""
    index = np.floor(point)
    below = (point == index) & (shift < np.rint(shift))
    return np.clip(index.astype(np.intp) - below, 0, size - 2)


def _pull_local_axis_2d(
    point: _Coordinate,
    shift: _Coordinate,
    index: NDArray[np.intp],
) -> tuple[_Coordinate, NDArray[np.bool_]]:
    """Measure from the integral start when it is a sample of this cell."""
    offset = np.rint(point - shift) - index
    # Subtract the sample index before adding the shift. If the start is
    # the second sample, reverse the samples to avoid forming 1 + tiny.
    reverse = offset == 1
    return np.where(reverse, -shift, offset + shift), reverse


def _pull_corners_2d(grid: NDArray[np.float32], left: NDArray[np.intp], top: NDArray[np.intp]) -> _Coordinate:
    """Gather owned corners in winding order, independent of the interpolation origin."""
    corners = np.empty((4, left.size), dtype=np.float64)
    corners[0] = grid[top, left]
    corners[1] = grid[top, left + 1]
    corners[2] = grid[top + 1, left + 1]
    corners[3] = grid[top + 1, left]
    return corners


def _evaluate_pull_cells_2d(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    x: _Coordinate,
    y: _Coordinate,
    shift: _Point2D,
) -> tuple[_Point2D, _PullStepData2D, _Coordinate, _PullCells2D]:
    """Evaluate the pull map and retain the interpolation differences for any later Newton step.

    Field sampling quantizes positions and renormalizes border weights. Inverting coordinates
    needs the actual fraction and the nearest cell's slope through the outer half-pixels.
    """
    height, width = map_x.shape
    left = _pull_cell_index_2d(x, shift[0], width)
    top = _pull_cell_index_2d(y, shift[1], height)
    u, flip_x = _pull_local_axis_2d(x, shift[0], left)
    v, flip_y = _pull_local_axis_2d(y, shift[1], top)
    cx, cy = _pull_corners_2d(map_x, left, top), _pull_corners_2d(map_y, left, top)

    def evaluate(corners: _Coordinate) -> tuple[_Coordinate, _PullSlopes2D, _Coordinate]:
        tl, tr, br, bl = corners
        if flip_x.any():
            tl, tr = np.where(flip_x, tr, tl), np.where(flip_x, tl, tr)
            bl, br = np.where(flip_x, br, bl), np.where(flip_x, bl, br)
        if flip_y.any():
            tl, bl = np.where(flip_y, bl, tl), np.where(flip_y, tl, bl)
            tr, br = np.where(flip_y, br, tr), np.where(flip_y, tr, br)
        upper, top_dx = _interpolate_coordinate(tl, tr, u)
        lower, bottom_dx = _interpolate_coordinate(bl, br, u)
        value, dy = _interpolate_coordinate(upper, lower, v)
        # Bound interpolation roundoff from the inputs, before cancellation.
        scale = np.fmax(np.fmax(np.abs(tl), np.abs(tr)), np.fmax(np.abs(bl), np.abs(br)))
        return value, (top_dx, bottom_dx, dy), scale

    # Membership compacts and extends the corners in place. Keep independent differences in query order.
    px, slopes_x, scale_x = evaluate(cx)
    py, slopes_y, scale_y = evaluate(cy)
    return (px, py), (slopes_x, slopes_y, v, flip_x, flip_y), scale_x + scale_y, (left, top, cx, cy)


def _pull_step_jacobian_2d(data: _PullStepData2D, step: NDArray[np.bool_]) -> _PullJacobian2D:
    """Finish derivatives only for unresolved rows, after membership has reused the corner buffers."""
    slopes_x, slopes_y, v, flip_x, flip_y = data
    selected = slice(None) if step.all() else np.flatnonzero(step)
    position, reverse_x, reverse_y = v[selected], flip_x[selected], flip_y[selected]

    def derivatives(slopes: _PullSlopes2D) -> _Point2D:
        top_dx, bottom_dx, dy = slopes
        dx, _ = _interpolate_coordinate(top_dx[selected], bottom_dx[selected], position)
        vertical = dy[selected]
        return np.where(reverse_x, -dx, dx), np.where(reverse_y, -vertical, vertical)

    return *derivatives(slopes_x), *derivatives(slopes_y)


def _inside_pull_map_2d(
    origin: _Point2D,
    shift: _Point2D | tuple[NDArray[np.float32], NDArray[np.float32]],
    shape: tuple[int, int],
) -> NDArray[np.bool_]:
    # Check both representations before storage. Adding the origin can round up onto an open edge.
    x, y = origin
    dx, dy = shift
    height, width = shape
    return (
        (dx >= -0.5 - x)
        & (dx < width - 0.5 - x)
        & (dy >= -0.5 - y)
        & (dy < height - 0.5 - y)
        & (x + dx >= -0.5)
        & (x + dx < width - 0.5)
        & (y + dy >= -0.5)
        & (y + dy < height - 0.5)
    )


def _pull_step_terms_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    point: _Point2D,
    shift: _Point2D,
    target: _Point2D,
    absorbed: _Point2D | None,
) -> list[_Coordinate]:
    """Form the Jacobian determinant and both Cramer numerators before rounding."""
    height, width = maps[0].shape
    left = _pull_cell_index_2d(point[0], shift[0], width)
    top = _pull_cell_index_2d(point[1], shift[1], height)
    u, flip_x = _pull_local_axis_2d(point[0], shift[0], left)
    v, flip_y = _pull_local_axis_2d(point[1], shift[1], top)
    rows, cols = _pull_corner_indices_2d(left, top, flip_x, flip_y)
    # Differentiate the bilinear polynomial in both directions. Keep the
    # four original samples separate until the mixed terms have cancelled.
    # Subtracting rounded interpolants can turn a zero slope into a stable step.
    sx, sy = np.where(flip_x, -1.0, 1.0), np.where(flip_y, -1.0, 1.0)
    weights = np.stack((sx * v, sy * u))
    zero = np.zeros_like(u)

    # A large error in one component can mask cancellation in the other.
    # Keep target - P expanded through both products in each numerator.
    ex, ey = _pull_residual_expansion_2d(maps, rows, cols, u, v, target)
    if absorbed is not None:
        # When p + d rounded back to p, keep a component already matching
        # the original shift while the orthogonal component needs a step.
        for parts, lost in zip((ex, ey), absorbed, strict=True):
            keep = (lost != 0) & (np.sum(parts, axis=0) == lost)
            for part in parts:
                part[keep] = 0

    def columns(grid: NDArray[np.float32], error: list[_Coordinate]) -> list[_Coordinate]:
        values = grid[rows, cols].astype(np.float64)
        # Both ordinary partials are finite. Only zero-weight corners may be missing.
        values[~np.isfinite(values)] = 0
        a, b, c, d = values
        terms = [np.stack((sx * b, sy * c, zero)), np.stack((-sx * a, -sy * a, zero))]
        terms.extend(np.stack((zero, zero, -part)) for part in error)
        for corner in (a, -b, -c, d):
            terms.extend(np.vstack((part, zero)) for part in _two_product(weights, corner))
        return _pull_expansion(terms)

    x, y = columns(maps[0], ex), columns(maps[1], ey)
    return _pull_crosses_2d(x, y, [0, 2, 0], [1, 1, 2])


def _divide_pull_proposal_2d(
    numerators: list[_Coordinate],
    determinants: list[_Coordinate],
    denominator: _HighLow,
    stable: NDArray[np.bool_],
) -> _Coordinate:
    """Divide both components, retaining low terms that can change the supplying cell."""
    numerator = _sum_pull_products_2d(numerators)
    det = denominator[0]
    value = np.divide(numerator[0], det, out=np.zeros_like(numerator[0]), where=stable)
    residual, _ = _subtract_parts(numerator, _multiply_parts((value, np.zeros_like(value)), denominator))
    correction = np.divide(residual, det, out=np.zeros_like(value), where=stable)
    proposal, tail = _two_sum(value, correction)

    # A correction can round onto the midpoint between a seam and its
    # neighbor. Resolve close ties against the original products. The
    # guard only selects arithmetic, it never moves a point to the seam.
    near = proposal + tail * (1 + 2**-32) != proposal
    if near.any():
        axis, index = np.nonzero(near)
        q = proposal[near]
        adjacent = np.nextafter(q, np.copysign(np.inf, tail[near]))
        half = (adjacent - q) * 0.5
        terms = [part[axis, index] for part in numerators]
        for part in determinants:
            terms.extend(_two_product(-q, part[index]))
            terms.extend(_two_product(-half, part[index]))
        difference, _ = _sum_pull_products_2d(terms)
        # On an exact tie binary64 addition chooses the even neighbor.
        direction = np.sign(difference) * np.sign(det[index]) * np.sign(half)
        proposal[near] = np.where(direction == 0, q + half, np.where(direction > 0, adjacent, q))
    return proposal


def _pull_initial_shift_2d(jacobian: _PullJacobian2D, displacement: _Point2D) -> tuple[_Point2D, NDArray[np.bool_]]:
    """Solve the start system from promoted float32 entries, before any cell is available."""
    xx, xy, yx, yy = jacobian
    rx, ry = displacement
    # Each product is exact in binary64. Keep the subtraction errors:
    # dividing two independently rounded differences can cross a seam.
    det, tail = _two_sum(xx * yy, -xy * yx)
    nx, ex = _two_sum(yy * rx, -xy * ry)
    ny, ey = _two_sum(xx * ry, -yx * rx)
    stable = np.isfinite(det) & (np.abs(det) > np.float32(1e-8))
    dx = np.divide(nx, det, out=np.zeros_like(rx), where=stable)
    dy = np.divide(ny, det, out=np.zeros_like(ry), where=stable)
    refine = stable & ((tail != 0) | (ex != 0) | (ey != 0))
    if refine.any():
        denominator = det[refine], tail[refine]
        numerators = [np.stack((ex[refine], ey[refine])), np.stack((nx[refine], ny[refine]))]
        dx[refine], dy[refine] = _divide_pull_proposal_2d(numerators, list(denominator), denominator, stable[refine])
    return (dx, dy), stable & np.isfinite(dx) & np.isfinite(dy)


def _pull_step_proposal_2d(
    terms: list[_Coordinate],
    shift: _Point2D,
) -> tuple[_Point2D, NDArray[np.bool_]]:
    """Round the proposed shift only after adding the correction to the current shift."""
    determinants = [part[0] for part in terms]
    det, tail = _sum_pull_products_2d(determinants)
    limit = np.float32(1e-8)
    stable = (np.abs(det) > limit) | ((np.abs(det) == limit) & (np.sign(det) * tail > 0))
    # Even rounding the exact correction first can move the shifted
    # endpoint across a seam. Divide (shift * det + numerator) by det.
    offsets = np.stack(shift)
    products = [part[1:] for part in terms]
    for part in terms:
        products.extend(_two_product(offsets, part[0]))
    proposal = _divide_pull_proposal_2d(products, determinants, (det, tail), stable)
    return (proposal[0], proposal[1]), stable


def _solve_pull_step_2d(
    jacobian: _PullJacobian2D,
    residual: _Point2D,
    *,
    cell: tuple[tuple[NDArray[np.float32], NDArray[np.float32]], _Point2D, _Point2D, _Coordinate, _Point2D]
    | None = None,
    absorbed: _Point2D | None = None,
) -> tuple[_Point2D, NDArray[np.bool_]]:
    """Return the initial shift or the complete next Newton proposal in displacement space."""
    if cell is None:
        return _pull_initial_shift_2d(jacobian, residual)

    xx, xy, yx, yy = jacobian
    rx, ry = residual
    determinant = xx * yy - xy * yx
    nx, ny = yy * rx - xy * ry, xx * ry - yx * rx
    limit = np.float32(1e-8)
    stable = np.isfinite(determinant) & (np.abs(determinant) > limit)
    dx = np.divide(nx, determinant, out=np.zeros_like(rx), where=stable)
    dy = np.divide(ny, determinant, out=np.zeros_like(ry), where=stable)
    maps, point, shift, scale, target = cell
    # Recompute when cancellation can cost half the binary64 bits,
    # before it affects a float32 shift. This selects arithmetic only.
    # A missing derivative and the separate start gate stay unchanged.
    bound = np.sqrt(np.finfo(np.float64).eps) * scale
    # Derivative errors multiply the residual. Interpolation errors
    # multiply the opposite Jacobian column in each Cramer numerator.
    # Unlike sample magnitudes, these factors are small on smooth maps.
    small = bound * (np.abs(rx) + np.abs(ry))
    # A well-resolved correction can still put the next query on the
    # wrong side of a sample or outer edge. Bound the accumulated error
    # in determinant units. Use the distance only to choose precision.
    step = np.maximum(np.abs(dx), np.abs(dy))
    dx += shift[0]
    dy += shift[1]
    distance = np.minimum(np.abs(dx - 0.5 * np.rint(2 * dx)), np.abs(dy - 0.5 * np.rint(2 * dy)))
    uncertainty = (
        128
        * np.finfo(np.float64).eps
        * (scale * (np.abs(rx) + np.abs(ry) + scale * (1 + step)) + np.abs(determinant) * (max(maps[0].shape) + step))
    )
    refine = np.isfinite(determinant) & (
        (distance * np.abs(determinant) <= uncertainty)
        | (np.abs(np.abs(determinant) - limit) <= bound * scale)
        | (np.abs(nx) <= small + bound * (np.abs(xy) + np.abs(yy)))
        | (np.abs(ny) <= small + bound * (np.abs(xx) + np.abs(yx)))
    )
    if refine.any():
        previous = shift[0][refine], shift[1][refine]
        terms = _pull_step_terms_2d(
            maps,
            (point[0][refine], point[1][refine]),
            previous,
            (target[0][refine], target[1][refine]),
            None if absorbed is None else (absorbed[0][refine], absorbed[1][refine]),
        )
        (dx[refine], dy[refine]), stable[refine] = _pull_step_proposal_2d(terms, previous)
    return (dx, dy), stable & np.isfinite(dx) & np.isfinite(dy)


def _pull_quad_geometry_2d(
    corners: _Point2D,
    target: _Point2D,
) -> tuple[NDArray[np.bool_], _Coordinate, _Coordinate]:
    """Return strict convexity, signed turns and target side products in winding order."""
    cx, cy = corners
    turns, sides = np.empty_like(cx), np.empty_like(cx)
    # Walk four edges in winding order, vectorizing each product over all cells.
    prev_x, prev_y = cx[0] - cx[-1], cy[0] - cy[-1]
    for i in range(4):
        j = (i + 1) % 4
        ex, ey = cx[j] - cx[i], cy[j] - cy[i]
        turns[i - 1] = prev_x * ey - prev_y * ex
        sides[i] = ex * (target[1] - cy[i]) - ey * (target[0] - cx[i])
        prev_x, prev_y = ex, ey
    convex = np.asarray((turns > 0).all(axis=0) | (turns < 0).all(axis=0), dtype=np.bool_)
    return convex, turns, sides


def _pull_cell_turns_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    left: NDArray[np.intp],
    top: NDArray[np.intp],
) -> _Coordinate:
    """Take the signed area of each successive triangle before rounding the edges."""
    height, width = maps[0].shape
    rows = np.stack((top, top, top + 1, top + 1))
    cols = np.stack((left, left + 1, left, left + 1))
    x0, x1 = -0.5 * (left == 0), 1 + 0.5 * (left == width - 2)
    y0, y1 = -0.5 * (top == 0), 1 + 0.5 * (top == height - 2)
    zero = np.zeros_like(x0)
    x, y = _pull_residual_expansion_2d(
        maps, rows, cols, np.stack((x0, x1, x1, x0)), np.stack((y0, y0, y1, y1)), (zero, zero)
    )
    # cross(B-A, C-B) = cross(A,B) + cross(B,C) + cross(C,A).
    crosses = _pull_crosses_2d(x, y, [0, 1, 2, 3, 2, 3, 0, 1], [1, 2, 3, 0, 0, 1, 2, 3])
    return _sum_pull_products_2d([c[idx] for c in crosses for idx in ([0, 1, 2, 3], [1, 2, 3, 0], [4, 5, 6, 7])])[0]


def _inside_pull_quad_2d(
    turns: _Coordinate,
    sides: _Coordinate,
    right_edge: NDArray[np.bool_],
    bottom_edge: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Normalize the winding, leaving only the high image edges open."""
    sides *= np.sign(turns[0])
    inside = (sides >= 0).all(axis=0)
    inside &= ~(right_edge & (sides[1] == 0)) & ~(bottom_edge & (sides[2] == 0))
    return inside


def _pull_corner_indices_2d(
    left: NDArray[np.intp],
    top: NDArray[np.intp],
    flip_x: NDArray[np.bool_],
    flip_y: NDArray[np.bool_],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    rows = np.stack((top + flip_y, top + flip_y, top + ~flip_y, top + ~flip_y))
    cols = np.stack((left + flip_x, left + ~flip_x, left + flip_x, left + ~flip_x))
    return rows, cols


def _inside_local_pull_quad_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    left: NDArray[np.intp],
    top: NDArray[np.intp],
    point: _Point2D,
    target: _Point2D,
    shift: _Point2D,
) -> NDArray[np.bool_]:
    """Test the smallest rectangle containing the query and a regular inverse."""
    height, width = maps[0].shape
    u, flip_x = _pull_local_axis_2d(point[0], shift[0], left)
    v, flip_y = _pull_local_axis_2d(point[1], shift[1], top)
    rows, cols = _pull_corner_indices_2d(left, top, flip_x, flip_y)
    x0, x1 = -0.5 * (left == 0), 1 + 0.5 * (left == width - 2)
    y0, y1 = -0.5 * (top == 0), 1 + 0.5 * (top == height - 2)
    closed = np.stack((x1 == 1, y1 == 1))
    area = (x1 - x0) * (y1 - y0)
    x0, x1 = np.where(flip_x, 1 - x0, x0), np.where(flip_x, 1 - x1, x1)
    y0, y1 = np.where(flip_y, 1 - y0, y0), np.where(flip_y, 1 - y1, y1)
    # Four corners in winding order, then the vertical and horizontal
    # segments through the query. Keep the original samples through
    # cancellation, even when the inverse and query round to one point.
    rx, ry = _pull_residual_expansion_2d(
        maps,
        rows,
        cols,
        np.stack((x0, x1, x1, x0, u, u, x1, x0)),
        np.stack((y0, y0, y1, y1, y0, y1, v, v)),
        target,
    )
    return _pull_zero_attainable_2d(rx, ry, closed, regular_area=area)


def _pull_zero_axis(
    index: NDArray[np.intp],
    size: int,
    point: _Coordinate,
    shift: _Coordinate,
) -> tuple[_Coordinate, NDArray[np.bool_], NDArray[np.bool_]]:
    """Bound a candidate by the midpoints between adjacent stored shifts, clipped to its cell."""
    low, high = -0.5 * (index == 0), 1 + 0.5 * (index == size - 2)
    # Use the displacement's precision, not the spacing of a large absolute
    # coordinate. Recover the integral start without changing the actual shift.
    offset = np.rint(point - shift) - index
    stored = shift.astype(np.float32)
    with np.errstate(under="ignore"):
        prev = np.nextafter(stored, np.float32(-np.inf)).astype(np.float64)
        following = np.nextafter(stored, np.float32(np.inf)).astype(np.float64)
    # Near the second sample, measure from that sample and reverse the
    # polynomial. Adding a tiny shift to one would collapse both bounds
    # onto the seam. Keep the vertices in their original physical order.
    reverse = offset == 1
    direction = np.where(reverse, -1.0, 1.0)
    base = offset - reverse
    local_low = np.clip(base + (prev + stored) * 0.5, low - reverse, high - reverse)
    local_high = np.clip(base + (following + stored) * 0.5, low - reverse, high - reverse)
    axis = np.stack((low - reverse, high - reverse, local_low, local_high, base + shift))
    closed = (high == 1) | (local_high < high - reverse)
    return direction * axis, closed, reverse


def _pull_residual_expansion_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    rows: NDArray[np.intp],
    cols: NDArray[np.intp],
    u: _Coordinate,
    v: _Coordinate,
    target: _Point2D,
) -> tuple[list[_Coordinate], list[_Coordinate]]:
    """Keep all products of the original corners until the target and large terms cancel."""
    uv = _two_product(u, v)

    def residual(grid: NDArray[np.float32], goal: _Coordinate) -> list[_Coordinate]:
        values = grid[rows, cols].astype(np.float64)
        values[~np.isfinite(values)] = 0
        a, b, c, d = values
        terms = [np.broadcast_to(a, u.shape), np.broadcast_to(-goal, u.shape)]
        for weight, value in ((u, b), (u, -a), (v, c), (v, -a)):
            terms.extend(_two_product(weight, value))
        for weight in uv:
            for value in (a, -b, -c, d):
                terms.extend(_two_product(weight, value))
        return _pull_expansion(terms)

    return residual(maps[0], target[0]), residual(maps[1], target[1])


def _verify_pull_zero_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    left: NDArray[np.intp],
    top: NDArray[np.intp],
    point: _Point2D,
    shift: _Point2D,
    target: _Point2D,
    *,
    repeated_only: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], _Coordinate]:
    """Distinguish a root at this shift from a different root of the same folded cell."""
    height, width = maps[0].shape
    xs, closed_x, flip_x = _pull_zero_axis(left, width, point[0], shift[0])
    ys, closed_y, flip_y = _pull_zero_axis(top, height, point[1], shift[1])
    rows, cols = _pull_corner_indices_2d(left, top, flip_x, flip_y)
    # An absolute query can round onto this cell's edge while the
    # displacement already enters its neighbor. An extrapolated zero
    # there does not prove membership in the supplying cell.
    outside = np.zeros_like(left, dtype=np.bool_)
    for axis, outer in ((xs, left == width - 2), (ys, top == height - 2)):
        low, high, query = axis[0], axis[1], axis[4]
        outside |= (query < np.minimum(low, high)) | (query > np.maximum(low, high))
        outside |= outer & (query == high)
    # The ordinary value is finite. At an incomplete seam, restrict the
    # proof to the supported segment or vertex, ignoring zero-weight samples.
    incomplete = ~(np.isfinite(maps[0][rows, cols]) & np.isfinite(maps[1][rows, cols])).all(axis=0)
    if incomplete.any():
        for axis in (xs, ys):
            fixed = incomplete & (axis[4] == np.floor(axis[4]))
            axis[:4, fixed] = axis[4, fixed]

    # Full cell, local rectangle (both in winding order), then the actual
    # query. Retain all products of a + u(b-a) + v(c-a) + uv(a-b-c+d).
    u = xs[[0, 1, 1, 0, 2, 3, 3, 2, 4]]
    v = ys[[0, 0, 1, 1, 2, 2, 3, 3, 4]]
    x, y = _pull_residual_expansion_2d(maps, rows, cols, u, v, target)
    error = np.hypot(np.sum(x, axis=0)[8], np.sum(y, axis=0)[8])
    error[outside] = np.inf
    accepted = error == 0
    other = np.zeros_like(accepted)
    check = ~accepted & (error <= np.float32(1e-3))
    if check.any():
        accepted[check] = _pull_zero_attainable_2d(
            [part[4:8, check] for part in x],
            [part[4:8, check] for part in y],
            np.stack((closed_x[check], closed_y[check])),
            repeated_only=None if repeated_only is None else repeated_only[check],
        )
    # A supported seam may contain the solution outside the current shift
    # interval. Its complete neighbor can propose it without a seam derivative.
    retry = ~accepted
    if retry.any():
        other[retry] = _pull_zero_attainable_2d(
            [part[:4, retry] for part in x],
            [part[:4, retry] for part in y],
            np.stack((left[retry] != width - 2, top[retry] != height - 2)),
        )
    return accepted, other, error


def _pull_crosses_2d(
    x: list[_Coordinate],
    y: list[_Coordinate],
    start: list[int],
    end: list[int],
) -> list[_Coordinate]:
    """Cross pairs of residual vectors before rounding their components."""
    products: list[_Coordinate] = []
    for px in x:
        for py in y:
            products.extend(_two_product(px[start], py[end]))
            products.extend(_two_product(-px[end], py[start]))
    return _pull_expansion(products)


def _pull_rectangle_winding_2d(
    x: list[_Coordinate],
    y: list[_Coordinate],
    area: _Coordinate,
    curvature: _Coordinate,
) -> _Coordinate:
    """Return the permitted root orientation, or zero if a fold separates the query and root."""
    # For the two elimination quadratics f and g on the unit square,
    # 2*det(u,v) = f'(u) + g'(v). At the inverse both derivatives equal
    # its determinant. The determinant is affine, so only the four corners
    # of the rectangle joining the query and root need the same strict sign.
    # Each pair of indices gives the vertical and horizontal segment
    # endpoints. Differentiate cross(start, end) by moving one endpoint
    # at a time from its low to its high corner.
    start, end = [4, 6], [5, 7]
    start_low, start_high = [0, 1], [1, 2]
    end_low, end_high = [3, 0], [2, 3]
    values = _pull_crosses_2d(
        x,
        y,
        start + start_high + start_low + start + start,
        end + end + end + end_high + end_low,
    )
    derivatives = _pull_expansion(
        [sign * part[i : i + 2] for part in values for i, sign in ((2, 1), (4, -1), (6, 1), (8, -1))]
    )
    total, tail = _sum_pull_products_2d([term for part in derivatives for term in part])
    magnitude = np.abs(total)
    limit = 2 * np.float32(1e-8) * area
    winding = np.sign(total)
    stable = (magnitude > limit) | ((magnitude == limit) & (winding * tail > 0))

    # At a mixed corner, twice the determinant is one query derivative
    # plus the signed square root of the shared discriminant. If the signs
    # oppose, the root must dominate strictly. For f with leading term a,
    # discriminant - f'(u)**2 = -4*a*f(u). No rounded root is needed.
    slope = np.sum(derivatives, axis=0)
    residual = np.sum(values, axis=0)[:2]
    regular = (winding * slope >= 0) | (np.sign(curvature) * np.sign(residual) < 0)
    return np.where(stable & regular.all(axis=0), winding, 0.0)


def _pull_eliminations_2d(
    x: list[_Coordinate],
    y: list[_Coordinate],
) -> tuple[list[_Coordinate], list[_Coordinate], list[_Coordinate]]:
    """Eliminate each coordinate and keep every product through the shared discriminant."""
    start, end = [0, 1, 1, 2, 0, 1], [3, 2, 0, 3, 2, 3]
    crosses = _pull_crosses_2d(x, y, start, end)
    mixed = _pull_expansion([np.stack((c[4], -c[4])) for c in crosses] + [np.stack((c[5], c[5])) for c in crosses])
    # The two quadratics share the discriminant, the squared Jacobian at a root.
    terms: list[_Coordinate] = []
    for a in mixed:
        for b in mixed:
            terms.extend(_two_product(a[0], b[0]))
    for a in crosses:
        for b in crosses:
            terms.extend(_two_product(-4 * a[0], b[1]))
    return crosses, mixed, _pull_expansion(terms)


def _pull_paired_crossing_2d(
    first: _Coordinate,
    middle: _Coordinate,
    last: _Coordinate,
    closed: NDArray[np.bool_],
    sign: int | _Coordinate,
) -> NDArray[np.bool_]:
    """Pair the two roots by orientation, excluding open high ends."""
    # In r=t/(1-t), the polynomial is first + middle*r + last*r².
    # With real roots, a minus before a plus gives an increasing crossing,
    # including a repeated root. Both derivatives have the same sign.
    a, b, c = sign * first, sign * middle, sign * last
    interior = ((a < 0) & ((b > 0) | (c > 0))) | ((b < 0) & (c > 0))
    return (interior | ((a == 0) & (b >= 0)) | (closed & (c == 0) & (b <= 0))).all(axis=0)


def _pull_zero_attainable_2d(
    x: list[_Coordinate],
    y: list[_Coordinate],
    closed: NDArray[np.bool_],
    *,
    regular_area: _Coordinate | None = None,
    repeated_only: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Prove a zero in the specified rectangle without requiring an exactly representable inverse."""
    crosses, mixed, squared = _pull_eliminations_2d(x, y)
    discriminant = np.sum(squared, axis=0)
    sides = np.sum(crosses, axis=0)
    first, last = sides[[0, 2]], sides[[1, 3]]
    middle = np.sum(mixed, axis=0)
    increasing = _pull_paired_crossing_2d(first, middle, last, closed, 1)
    decreasing = _pull_paired_crossing_2d(first, middle, last, closed, -1)

    if regular_area is not None:
        # Leading coefficients in the original normalized coordinates.
        terms = [c[indices] for c in crosses for indices in ([0, 2], [1, 3])]
        curvature = _sum_pull_products_2d([*terms, *(-part for part in mixed)])[0]
        winding = _pull_rectangle_winding_2d(x, y, regular_area, curvature)
        return (discriminant > 0) & (((winding > 0) & increasing) | ((winding < 0) & decreasing))

    inside = (discriminant >= 0) & (increasing | decreasing)
    # A repeated inverse has no regular rectangle. Prove it in the
    # storage interval without also admitting a regular root across a fold.
    if repeated_only is not None:
        inside &= ~repeated_only | (discriminant == 0)
    # If every cross vanishes, the entire patch lies on a line through the
    # target. A scalar bilinear function takes its extrema at the corners.
    collinear = (sides == 0).all(axis=0)
    if collinear.any():
        rx, ry = np.sum(x, axis=0), np.sum(y, axis=0)
        zero = (rx == 0) & (ry == 0)
        zero[[1, 2]] &= closed[0]
        zero[[2, 3]] &= closed[1]
        segment = zero.any(axis=0)
        for values in (rx, ry):
            segment |= (values < 0).any(axis=0) & (values > 0).any(axis=0)
        inside[collinear] = segment[collinear]
    return inside


def _pull_incident_segments_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    point: _Point2D,
    shift: _Point2D,
    target: _Point2D,
) -> NDArray[np.bool_]:
    """Verify a represented root on a sample line, including any segment incident to a vertex."""
    accepted = np.zeros_like(point[0], dtype=bool)
    for axis, size in enumerate(maps[0].shape[::-1]):
        # Consider both adjoining intervals, including the extension through
        # the outer half pixel. Require both samples on the varying axis.
        on_line = shift[1 - axis] == np.rint(shift[1 - axis])
        if not on_line.any():
            continue
        along, delta = point[axis][on_line], shift[axis][on_line]
        idx = _pull_cell_index_2d(along, delta, size)
        vertex = np.flatnonzero((delta == np.rint(delta)) & (along > 0) & (along < size - 1))
        indices = np.flatnonzero(on_line)
        indices = np.concatenate((indices, indices[vertex]))
        idx = np.concatenate((idx, idx[vertex] - 1))
        fixed = point[1 - axis][indices].astype(np.intp)
        coords, closed, reverse = _pull_zero_axis(idx, size, point[axis][indices], shift[axis][indices])
        rows = np.broadcast_to(fixed, (4, fixed.size))
        lo, hi = idx + reverse, idx + ~reverse
        cols = np.stack((lo, hi, lo, hi))
        grids = maps if axis == 0 else (maps[0].T, maps[1].T)
        supported = (np.isfinite(grids[0][rows, cols]) & np.isfinite(grids[1][rows, cols])).all(axis=0)
        if supported.any():
            u = coords[[2, 3, 3, 2]][:, supported]
            x, y = _pull_residual_expansion_2d(
                grids,
                rows[:, supported],
                cols[:, supported],
                u,
                np.zeros_like(u),
                (target[0][indices[supported]], target[1][indices[supported]]),
            )
            solved = _pull_zero_attainable_2d(
                x,
                y,
                np.stack((closed[supported], np.ones(u.shape[1], dtype=bool))),
            )
            accepted[indices[supported][solved]] = True
    return accepted


def _pull_incident_roots_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    left: NDArray[np.intp],
    top: NDArray[np.intp],
    point: _Point2D,
    shift: _Point2D,
    target: _Point2D,
) -> NDArray[np.bool_]:
    """Check the same represented shift on the other side of a sample line or vertex."""
    accepted = _pull_incident_segments_2d(maps, point, shift, target)
    height, width = maps[0].shape
    x, y = point
    # The selected cell can be on either side, including after a joint trial.
    # At a vertex both faces and the diagonal can contain the repeated root.
    across_x = (shift[0] == np.rint(shift[0])) & (x > 0) & (x < width - 1)
    across_y = (shift[1] == np.rint(shift[1])) & (y > 0) & (y < height - 1)
    side, idx = np.nonzero(np.stack((across_x, across_y, across_x & across_y)) & ~accepted)
    if idx.size:
        col = np.where(side == 1, left[idx], 2 * x[idx].astype(np.intp) - left[idx] - 1)
        row = np.where(side == 0, top[idx], 2 * y[idx].astype(np.intp) - top[idx] - 1)
        # Regular roots in a neighbor must still be proposed and
        # independently verified. A repeated root cannot supply a step.
        solved, _, _ = _verify_pull_zero_2d(
            maps,
            col,
            row,
            (x[idx], y[idx]),
            (shift[0][idx], shift[1][idx]),
            (target[0][idx], target[1][idx]),
            repeated_only=np.ones(idx.size, dtype=bool),
        )
        accepted[idx[solved]] = True
    return accepted


def _extend_pull_corners_2d(
    cells: _PullCells2D,
    shape: tuple[int, int],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Extend only the outer cells in place and identify the two open edges."""
    height, width = shape
    left, top, cx, cy = cells
    right_edge, bottom_edge = left == width - 2, top == height - 2
    edge = np.flatnonzero((left == 0) | right_edge | (top == 0) | bottom_edge)
    if edge.size:
        west, east = left[edge] == 0, right_edge[edge]
        north, south = top[edge] == 0, bottom_edge[edge]
        for corners in (cx, cy):
            outer = corners[:, edge]
            tl, tr, br, bl = outer
            # On a length-two axis both ends extend from the same original difference.
            upper, lower = (tr - tl) * 0.5, (br - bl) * 0.5
            tl -= upper * west
            tr += upper * east
            bl -= lower * west
            br += lower * east
            left_half, right_half = (bl - tl) * 0.5, (br - tr) * 0.5
            tl -= left_half * north
            tr -= right_half * north
            bl += left_half * south
            br += right_half * south
            corners[:, edge] = outer
    return right_edge, bottom_edge


def _pull_checked_cells_2d(cells: _PullCells2D, check: NDArray[np.bool_]) -> _PullCells2D:
    """Reuse entire blocks when possible and keep filtered corner rows contiguous."""
    if check.all():
        return cells
    left, top, cx, cy = cells
    indices = np.flatnonzero(check)
    # The block owns these arrays. Compact each one before allocating the
    # side products so both full and filtered corners do not stay live.
    n = indices.size
    for values in cells:
        values[..., :n] = values.take(indices, axis=-1)
    return left[:n], top[:n], cx[:, :n], cy[:, :n]


def _pull_trial_cells_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    point: _Point2D,
    shift: _Point2D,
    trial_cells: tuple[NDArray[np.intp], NDArray[np.intp]],
) -> _PullCells2D:
    """At a shared edge the supplying cell can be complete even if evaluation used a missing neighbor."""
    height, width = maps[0].shape
    x, y = point
    col, row = trial_cells
    left = _pull_cell_index_2d(x, shift[0], width)
    top = _pull_cell_index_2d(y, shift[1], height)
    left = np.where((col >= 0) & (x == col + 1) & (shift[0] == np.rint(shift[0])), col, left)
    top = np.where((row >= 0) & (y == row + 1) & (shift[1] == np.rint(shift[1])), row, top)
    return left, top, _pull_corners_2d(maps[0], left, top), _pull_corners_2d(maps[1], left, top)


def _pull_cell_contains_target_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    cells: _PullCells2D,
    point: _Point2D,
    target: _Point2D,
    exact: NDArray[np.bool_],
    shift: _Point2D,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """A small source residual alone cannot distinguish an inside point from a true exit.

    Each side of a bilinear cell maps to a straight segment. Test the target against those
    segments in winding order, excluding only the high image edges for either orientation.
    """
    map_x, map_y = maps
    height, width = map_x.shape
    x, y = point
    left, top, cx, cy = cells
    right_edge, bottom_edge = _extend_pull_corners_2d(cells, map_x.shape)
    convex, turns, sides = _pull_quad_geometry_2d((cx, cy), target)
    scale_x = np.max(np.abs(cx), axis=0)
    scale_y = np.max(np.abs(cy), axis=0)
    # Residual expansions omit nonfinite samples on supported seams. Their
    # refined turns cannot certify a rectangle that needs the missing corner.
    complete = np.isfinite(scale_x) & np.isfinite(scale_y)
    convex &= complete
    # Roundoff selects products to recompute without widening the domain.
    eps = 64 * np.finfo(np.float64).eps
    uncertain = complete & (np.min(np.abs(turns), axis=0) <= eps * scale_x * scale_y)
    if uncertain.any():
        precise = _pull_cell_turns_2d(maps, left[uncertain], top[uncertain])
        turns[:, uncertain] = precise
        convex[uncertain] = (precise > 0).all(axis=0) | (precise < 0).all(axis=0)
    scale_x += np.abs(target[0])
    scale_y += np.abs(target[1])
    close = convex & (np.min(np.abs(sides), axis=0) <= eps * scale_x * scale_y)
    if close.any():
        goal = target[0][close], target[1][close]
        sides[:, close] = _pull_cell_sides_2d(map_x, map_y, left[close], top[close], goal)[0]
    accepted = convex & _inside_pull_quad_2d(turns, sides, right_edge, bottom_edge)
    # A non-dyadic inverse on a segment or a repeated root between
    # samples can round to either side of zero. Prove that the stored
    # shift represents that solution before requiring a regular rectangle.
    other = np.zeros_like(accepted)
    verify = ~convex
    if verify.any():
        accepted[verify], other[verify], _ = _verify_pull_zero_2d(
            maps,
            left[verify],
            top[verify],
            (x[verify], y[verify]),
            (shift[0][verify], shift[1][verify]),
            (target[0][verify], target[1][verify]),
            repeated_only=~exact[verify],
        )
    local = complete & ~convex & ~exact & ~accepted
    if local.any():
        accepted[local] = _inside_local_pull_quad_2d(
            maps,
            left[local],
            top[local],
            (x[local], y[local]),
            (target[0][local], target[1][local]),
            (shift[0][local], shift[1][local]),
        )
    on_line = ~accepted & ((shift[0] == np.rint(shift[0])) | (shift[1] == np.rint(shift[1])))
    if on_line.any():
        accepted[on_line] = _pull_incident_roots_2d(
            maps,
            left[on_line],
            top[on_line],
            (x[on_line], y[on_line]),
            (shift[0][on_line], shift[1][on_line]),
            (target[0][on_line], target[1][on_line]),
        )
    # A floor-selected cell may miss a solution off the shared edge of its
    # neighbor. A finite query can still request a regular joint trial there.
    seam = ((x == np.floor(x)) & (x > 0) & (x < width - 1)) | ((y == np.floor(y)) & (y > 0) & (y < height - 1))
    return accepted, ~accepted & (other | (exact & seam))


def _pull_convergence_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    point: _Point2D,
    shift: _Point2D,
    target: _Point2D,
    inside: NDArray[np.bool_],
    residual: _Point2D,
    scale: _Coordinate,
    cells: _PullCells2D,
    trial_cells: NDArray[np.intp] | None,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], _Coordinate]:
    """Refine the residual in place for both membership and the next Newton step, including probes."""
    height, width = maps[0].shape
    x, y = point
    limit = np.float32(1e-3)
    rx, ry = residual
    error = np.hypot(rx, ry)
    rounded_zero = error == 0
    # Zero and the convergence limit are separate decision boundaries. A
    # cancelled component matters even well below the limit if it changes
    # the membership proof or prevents a boundary probe from moving.
    bound = 64 * np.finfo(np.float64).eps * (scale + np.abs(target[0]) + np.abs(target[1]))
    uncertain = np.isfinite(error) & ((np.abs(error - limit) <= bound) | ((error <= bound) & (~rounded_zero | ~inside)))
    suspect_hit = rounded_zero | (uncertain & (error <= limit))
    if uncertain.any():
        qx, qy = x[uncertain], y[uncertain]
        dx, dy = shift[0][uncertain], shift[1][uncertain]
        i = _pull_cell_index_2d(qx, dx, width)
        j = _pull_cell_index_2d(qy, dy, height)
        u, flip_x = _pull_local_axis_2d(qx, dx, i)
        v, flip_y = _pull_local_axis_2d(qy, dy, j)
        rows, cols = _pull_corner_indices_2d(i, j, flip_x, flip_y)
        ex, ey = _pull_residual_expansion_2d(maps, rows, cols, u, v, (target[0][uncertain], target[1][uncertain]))
        rx[uncertain] = -np.sum(ex, axis=0)
        ry[uncertain] = -np.sum(ey, axis=0)
        error[uncertain] = np.hypot(rx[uncertain], ry[uncertain])

    done = inside & (error <= limit)
    other = np.zeros_like(done)
    # A rounded zero on a fold still needs its location proof even when
    # the refined residual is small but nonzero.
    check_zero = rounded_zero | (error == 0)
    # An exact interior integer hit is the sample itself. An interpolated
    # zero can hide an exit or a different branch of a folded cell.
    check = done & (
        ~check_zero
        | (shift[0] != np.rint(shift[0]))
        | (shift[1] != np.rint(shift[1]))
        | (x < 1)
        | (x >= width - 2)
        | (y < 1)
        | (y >= height - 2)
    )
    if check.any():
        checked_point = x[check], y[check]
        checked_shift = shift[0][check], shift[1][check]
        if trial_cells is None:
            checked_cells = _pull_checked_cells_2d(cells, check)
        else:
            supplied = trial_cells[0, check], trial_cells[1, check]
            checked_cells = _pull_trial_cells_2d(maps, checked_point, checked_shift, supplied)
        done[check], other[check] = _pull_cell_contains_target_2d(
            maps,
            checked_cells,
            checked_point,
            (target[0][check], target[1][check]),
            check_zero[check],
            checked_shift,
        )
    # A rejected rounded hit has no reliable ordinary direction. An
    # independently located trial can still be verified at the next step.
    other |= ~done & suspect_hit & (inside | (error > 0))
    return done, other, error


_PullBounds = tuple[_Coordinate, _Coordinate, _Coordinate, _Coordinate]


def _pull_tile_bounds_2d(
    map_x: NDArray[np.float32], map_y: NDArray[np.float32], *, diagonal: bool = False
) -> list[_PullBounds]:
    """Bound 2x2 cell tiles along X and Y or X+Y and X-Y, then group neighboring tiles."""

    def reduce_tiles(values: _Coordinate, op: np.ufunc) -> _Coordinate:
        rows = op.reduceat(values, np.arange(0, values.shape[0], 2), axis=0)
        return op.reduceat(rows, np.arange(0, values.shape[1], 2), axis=1)

    def extend(grid: NDArray[np.float32], direction: float) -> _Coordinate:
        # A bilinear component takes its extrema at corners. Extend only
        # the perimeter, rounding outwards at each operation. At a corner
        # the second extension can cancel the first almost completely.
        outer, inner = [0, -1], [1, -2]
        # Both products of the original float32 samples are exact in float64.
        side = 1.5 * grid[:, outer].astype(np.float64) - 0.5 * grid[:, inner].astype(np.float64)
        edge = grid.astype(np.float64)
        with np.errstate(under="ignore"):
            # The second row enters with a negative weight, so use
            # the opposite horizontal bound for its two ends.
            edge[:, outer] = np.nextafter(side, direction)
            opposite = edge[inner]
            opposite[:, outer] = np.nextafter(side[inner], -direction)
            delta = np.nextafter(edge[outer] - opposite, direction)
            edge[outer] = np.nextafter(edge[outer] + delta * 0.5, direction)
        return edge

    def reduce_cells(edge: _Coordinate, op: np.ufunc) -> _Coordinate:
        rows = op(edge[:-1], edge[1:])
        return reduce_tiles(op(rows[:, :-1], rows[:, 1:]), op)

    def bounds(op: np.ufunc, direction: float) -> _Point2D:
        if diagonal:
            # Both projections are bilinear too. Extend before combining so
            # cancellation at a corner cannot shrink either interval. For
            # X-Y the bound on Y must point in the opposite direction.
            x = extend(map_x, direction)
            return (
                reduce_cells(x + extend(map_y, direction), op),
                reduce_cells(x - extend(map_y, -direction), op),
            )
        return reduce_cells(extend(map_x, direction), op), reduce_cells(extend(map_y, direction), op)

    # A missing vertex must not hide a neighboring complete cell.
    x0, y0 = bounds(np.fmin, -np.inf)
    x1, y1 = bounds(np.fmax, np.inf)
    level = x0, x1, y0, y1
    levels = [level]
    while max(level[0].shape) > 2:
        x0, x1, y0, y1 = level
        level = (
            reduce_tiles(x0, np.fmin),
            reduce_tiles(x1, np.fmax),
            reduce_tiles(y0, np.fmin),
            reduce_tiles(y1, np.fmax),
        )
        levels.append(level)
    return levels


def _pull_cell_candidates_2d(
    tree: _PullCellTree2D,
    target: _Point2D,
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    selected: NDArray[np.bool_],
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]]:
    """Visit every overlapping tile until the target has a trial, in bounded batches."""
    levels = tree.levels
    shape = maps[0].shape
    rows = np.arange(target[0].size)
    pending = [(len(levels), rows, np.zeros_like(rows), np.zeros_like(rows))]
    while pending:
        depth, rows, top, left = pending.pop()
        active = ~selected[rows]
        if not active.any():
            continue
        rows = rows[active]
        height, width = levels[depth - 1][0].shape if depth else (shape[0] - 1, shape[1] - 1)
        top = 2 * top[active, None] + (0, 0, 1, 1)
        left = 2 * left[active, None] + (0, 1, 0, 1)
        parent, child = np.nonzero((top < height) & (left < width))
        rows, top, left = rows[parent], top[parent, child], left[parent, child]
        if not depth:
            yield rows, top, left
            continue
        x0, x1, y0, y1 = levels[depth - 1]
        x, y = target[0][rows], target[1][rows]
        keep = np.flatnonzero((x0[top, left] <= x) & (x <= x1[top, left]) & (y0[top, left] <= y) & (y <= y1[top, left]))
        if not keep.size:
            continue
        # A target at a tile corner can touch four neighbors. Above that
        # average, cache tighter bounds. Rows stay grouped by target.
        if not tree.diagonals and keep.size > 4:
            targets = 1 + np.count_nonzero(np.diff(rows[keep]))
            if keep.size > 4 * targets:
                tree.diagonals = _pull_tile_bounds_2d(*maps, diagonal=True)
        if tree.diagonals:
            lo_sum, hi_sum, lo_diff, hi_diff = tree.diagonals[depth - 1]
            tile = top[keep], left[keep]
            total = x[keep] + y[keep]
            diff = x[keep] - y[keep]
            keep = keep[
                (lo_sum[tile] <= total) & (total <= hi_sum[tile]) & (lo_diff[tile] <= diff) & (diff <= hi_diff[tile])
            ]
        # Never truncate the search. Many bounds can overlap even for a unique inverse.
        for start in range(0, keep.size, 4096):
            idx = keep[start : start + 4096]
            pending.append((depth - 1, rows[idx], top[idx], left[idx]))


def _two_sum(x: _Coordinate, y: _Coordinate) -> _HighLow:
    """Return a binary64 sum and its exact rounding error (Knuth's TwoSum)."""
    total = x + y
    increment = total - x
    return total, (x - (total - increment)) + (y - increment)


def _subtract_parts(x: _HighLow, y: _HighLow) -> _HighLow:
    high, error = _two_sum(x[0], -y[0])
    return _two_sum(high, error + (x[1] - y[1]))


def _two_product(x: _Coordinate, y: _Coordinate) -> _HighLow:
    def split(value: _Coordinate) -> _HighLow:
        # Dekker splitting for the 53-bit significand of binary64.
        scaled = (2**27 + 1) * value
        high = scaled - (scaled - value)
        return high, value - high

    product = x * y
    xh, xl = split(x)
    yh, yl = split(y)
    error = ((xh * yh - product + xh * yl) + xl * yh) + xl * yl
    return product, error


def _multiply_parts(x: _HighLow, y: _HighLow) -> _HighLow:
    product, error = _two_product(x[0], y[0])
    return _two_sum(product, error + (x[0] * y[1] + x[1] * y[0]))


def _pull_expansion(terms: list[_Coordinate]) -> list[_Coordinate]:
    """Accumulate a short floating-point expansion without rounding away cancellation.

    A two-part running total can lose the whole answer when larger terms cancel.
    Grow the expansion from least to most significant, keeping each addition's
    rounding error. The loops are over a fixed number of terms, never pixels.
    """
    parts: list[_Coordinate] = []
    for term in terms:
        total = term
        remainder = []
        for part in parts:
            total, error = _two_sum(total, part)
            if error.any():
                remainder.append(error)
        parts = [*remainder, total]
    return parts


def _sum_pull_products_2d(terms: list[_Coordinate]) -> _HighLow:
    """Round the expansion only after combining all terms of a determinant."""
    parts = _pull_expansion(terms)

    # Leading parts can be zero in individual rows of a mixed batch.
    # Start at the large end and collect only rounding errors in the tail.
    high = parts[-1]
    low = np.zeros_like(high)
    for part in reversed(parts[:-1]):
        high, error = _two_sum(high, part)
        low += error
    return _two_sum(high, low)


def _pull_cell_sides_2d(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    left: NDArray[np.intp],
    top: NDArray[np.intp],
    target: _Point2D,
) -> _HighLow:
    """Cross directed sides using the original float32 samples and the float64 target."""
    height, width = map_x.shape
    rows = np.stack((top, top, top + 1, top + 1))
    cols = np.stack((left, left + 1, left + 1, left))
    # Extend perpendicular to each side without adding the two terms yet.
    # Extending along it only multiplies the cross product by its positive span.
    outer = np.stack((top == 0, left == width - 2, top == height - 2, left == 0))
    distance = 0.5 * outer
    span = 1 + np.roll(distance, 1, axis=0) + np.roll(distance, -1, axis=0)

    def endpoints(grid: NDArray[np.float32]) -> tuple[_Point2D, _Point2D]:
        values = grid[rows, cols].astype(np.float64)
        start = (1 + distance) * values, -distance * np.roll(values, 1, axis=0)
        end = (1 + distance) * np.roll(values, -1, axis=0), -distance * np.roll(values, -2, axis=0)
        return start, end

    ax, bx = endpoints(map_x)
    ay, by = endpoints(map_y)
    # cross(A-T, B-T) = cross(A, B) + cross(B-A, T). Products of two
    # float32 samples scaled by 1, 1.5 or 0.5 are exact in float64.
    terms = [x * y for x in ax for y in by]
    terms.extend(-x * y for x in ay for y in bx)
    for start, end, goal in ((ax, bx, target[1]), (by, ay, target[0])):
        for value in end:
            terms.extend(_two_product(value, goal))
        for value in start:
            terms.extend(_two_product(-value, goal))
    return _multiply_parts(_sum_pull_products_2d(terms), (span, np.zeros_like(span)))


def _pull_cell_quadratics_2d(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    left: NDArray[np.intp],
    top: NDArray[np.intp],
    target: _Point2D,
) -> tuple[list[_Coordinate], list[_Coordinate], _HighLow, NDArray[np.bool_]]:
    """Use the same full-cell polynomials for trial construction and verification."""
    height, width = map_x.shape
    rows = np.stack((top, top, top + 1, top + 1))
    cols = np.stack((left, left + 1, left, left + 1))
    x0, x1 = -0.5 * (left == 0), 1 + 0.5 * (left == width - 2)
    y0, y1 = -0.5 * (top == 0), 1 + 0.5 * (top == height - 2)
    x, y = _pull_residual_expansion_2d(
        (map_x, map_y), rows, cols, np.stack((x0, x1, x1, x0)), np.stack((y0, y0, y1, y1)), target
    )
    crosses, mixed, squared = _pull_eliminations_2d(x, y)
    # Subtract the exact squared limit before reducing to two parts.
    # At area 9/4 the rounded limit alone can erase a strict inequality.
    limit = np.float32(1e-8) * (x1 - x0) * (y1 - y0)
    margin, _ = _sum_pull_products_2d([*squared, *_two_product(-limit, limit)])
    # A supported edge may ignore a missing zero-weight corner during
    # verification. Only a complete cell can supply a new joint trial.
    complete = (np.isfinite(map_x[rows, cols]) & np.isfinite(map_y[rows, cols])).all(axis=0)
    return crosses, mixed, _sum_pull_products_2d(squared), complete & (margin > 0)


_PullQuadratic = tuple[_HighLow, _HighLow, _HighLow]


def _pull_shift_quadratics_2d(
    crosses: list[_Coordinate],
    mixed: list[_Coordinate],
    low: _Coordinate,
    high: _Coordinate,
) -> _PullQuadratic:
    """Express both polynomials in displacements before rounding any coefficient."""
    # For shift s the homogeneous weights are high-s and s-low. Expanding
    # about the origin preserves a small root even at an extended sample
    # where neither weight is zero. Keep the cross terms through cancellation.
    quadratic: list[_Coordinate] = []
    linear: list[_Coordinate] = []
    constant: list[_Coordinate] = []
    for parts, a, b in (
        ([part[[0, 2]] for part in crosses], high, high),
        ([-part for part in mixed], high, low),
        ([part[[1, 3]] for part in crosses], low, low),
    ):
        quadratic.extend(parts)
        product = _two_product(a, b)
        for value in parts:
            linear.extend(_two_product(-(a + b), value))
            for weight in product:
                constant.extend(_two_product(weight, value))
    return _sum_pull_products_2d(quadratic), _sum_pull_products_2d(linear), _sum_pull_products_2d(constant)


def _pull_cell_root_2d(
    coefficients: _PullQuadratic,
    signed_slope: _HighLow,
) -> _Coordinate:
    """Solve a*s² + b*s + c = 0 for the shift with the requested derivative sign."""
    a, b, c = coefficients
    # Use the larger of signed_slope ± b, including when a vanishes.
    conjugate = b[0] * signed_slope[0] >= 0
    sign = np.where(conjugate, -1.0, 1.0)
    q = _subtract_parts(signed_slope, (sign * b[0], sign * b[1]))
    numerator = np.where(conjugate, -2 * c[0], q[0]), np.where(conjugate, -2 * c[1], q[1])
    denominator = np.where(conjugate, q[0], 2 * a[0]), np.where(conjugate, q[1], 2 * a[1])
    root = numerator[0] / denominator[0]
    error, _ = _subtract_parts(numerator, _multiply_parts((root, np.zeros_like(root)), denominator))
    return root + error / denominator[0]


def _pull_root_slope_2d(discriminant: _HighLow, center: _Coordinate, span: _Coordinate) -> _HighLow:
    """Scale the normalized determinant to the derivative in each shift coordinate."""
    high = discriminant[0]
    magnitude = np.sqrt(high, out=np.full_like(high, np.nan), where=high > 0)
    det = np.copysign(magnitude, center)
    remainder, _ = _subtract_parts(discriminant, _two_product(det, det))
    correction = remainder / (2 * det)
    return _multiply_parts((det, correction), (span, np.zeros_like(span)))


def _pull_cell_trial_2d(
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    left: NDArray[np.intp],
    top: NDArray[np.intp],
    target: _Point2D,
    origin: _Point2D,
    rejected: _Point2D | None = None,
    previous: NDArray[np.intp] | None = None,
) -> tuple[_Coordinate, _Coordinate, NDArray[np.int8]]:
    """Choose a representable shift from the two paired roots of a complete cell."""
    height, width = map_x.shape
    indices = np.stack((left, top))
    low = -0.5 * (indices == 0)
    high = 1 + 0.5 * (indices == np.array([[width - 2], [height - 2]]))
    span = high - low
    crosses, mixed, discriminant, stable = _pull_cell_quadratics_2d(map_x, map_y, left, top, target)
    sides = np.sum(crosses, axis=0)
    first, last = sides[[0, 2]], sides[[1, 3]]
    middle = np.sum(mixed, axis=0)
    offset = indices - np.stack(origin)
    coefficients = _pull_shift_quadratics_2d(crosses, mixed, low + offset, high + offset)

    # Prefer the orientation at the center of the four original samples.
    position = (0.5 - low) / span
    center = np.sum(last - first + (2 * position - 1) * (first + last - middle), axis=0)
    slope = _pull_root_slope_2d(discriminant, center, span)

    def trial(sign: int) -> tuple[_Coordinate, _Coordinate, NDArray[np.bool_]]:
        inside = _pull_paired_crossing_2d(first, middle, last, high == 1, sign * np.sign(slope[0]))
        dx, dy = _pull_cell_root_2d(coefficients, (sign * slope[0], sign * slope[1]))
        keep = stable & inside & _inside_pull_map_2d(origin, (dx, dy), map_x.shape)
        return dx, dy, keep

    dx, dy, keep = trial(1)
    other_x, other_y, other = trial(-1)
    # A target can have two roots in a cell and more in adjacent cells.
    # Compare their represented shifts before spending the next evaluation.
    pairs, indices = np.nonzero(np.stack((keep, other)))
    scores = np.zeros((2, keep.size), dtype=np.int8)
    if indices.size:
        sx = np.stack((dx, other_x))[pairs, indices]
        sy = np.stack((dy, other_y))[pairs, indices]
        starts = origin[0][indices], origin[1][indices]
        x, y = starts[0] + sx, starts[1] + sy
        tx, ty = target[0][indices], target[1][indices]
        col, row = left[indices], top[indices]
        proven, _, error = _verify_pull_zero_2d((map_x, map_y), col, row, (x, y), (sx, sy), (tx, ty))
        # An inverse in the stored shift interval can still straddle a
        # fold with the query. Give it priority only if the supplying
        # cell also passes the ordinary nonzero membership test.
        check = proven & (error > 0)
        if check.any():
            point = x[check], y[check]
            shift = sx[check], sy[check]
            cells = _pull_trial_cells_2d((map_x, map_y), point, shift, (col[check], row[check]))
            proven[check], _ = _pull_cell_contains_target_2d(
                (map_x, map_y), cells, point, (tx[check], ty[check]), np.zeros_like(proven[check]), shift
            )
        stored = _inside_pull_map_2d(starts, (sx.astype(np.float32), sy.astype(np.float32)), map_x.shape)
        # A provisional trial can still pass the ordinary evaluation. Prefer
        # a proven location, then storage inside the domain and an exact hit.
        rank = 1 + proven + (proven & stored) + ((error == 0) & stored)
        if rejected is not None:
            # A complete neighbor can justify the same point on a failed
            # seam. The cell that just supplied a rejected trial cannot.
            repeated = (sx == rejected[0][indices]) & (sy == rejected[1][indices])
            if previous is not None:
                same_cell = (previous[0, indices] == left[indices]) & (previous[1, indices] == top[indices])
                rank[repeated & same_cell] = 0
            rank[repeated & ~proven] = 0
        scores[pairs, indices] = rank
    use = scores[1] > scores[0]
    dx[use], dy[use] = other_x[use], other_y[use]
    return dx, dy, np.maximum(scores[0], scores[1])


@dataclass(slots=True)
class _PullCellTree2D:
    """Share the lazy trial index and its conservative extent across blocks using the same map."""

    levels: list[_PullBounds] = field(default_factory=list)
    diagonals: list[_PullBounds] = field(default_factory=list)
    extent: tuple[float, float, float, float] | None = None

    def build(self, map_x: NDArray[np.float32], map_y: NDArray[np.float32]) -> None:
        self.levels = _pull_tile_bounds_2d(map_x, map_y)
        # Extending the perimeter past a missing neighbor can hide a supported
        # seam. Only complete maps guarantee that the tiles bound every hit.
        if np.isfinite(map_x).all() and np.isfinite(map_y).all():
            x0, x1, y0, y1 = self.levels[-1]
            self.extent = x0.min(), x1.max(), y0.min(), y1.max()


def _select_pull_trial_2d(
    maps: tuple[NDArray[np.float32], NDArray[np.float32]],
    target: _Point2D,
    origin: _Point2D,
    trial: _Point2D,
    tree: _PullCellTree2D,
    search: NDArray[np.bool_],
    rejected: _Point2D | None = None,
    previous: NDArray[np.intp] | None = None,
) -> tuple[NDArray[np.intp], NDArray[np.intp] | None]:
    """Propose a coupled trial and remember its cell for the next ordinary evaluation."""
    indices = np.flatnonzero(search)
    if not indices.size:
        return indices, None
    if not tree.levels:
        tree.build(*maps)
    subset = target[0][indices], target[1][indices]
    selected = np.zeros_like(indices, dtype=bool)
    best = np.zeros_like(indices, dtype=np.int8)
    cells = np.full((2, search.size), -1, dtype=np.intp)
    for rows, top, left in _pull_cell_candidates_2d(tree, subset, maps, selected):
        points = indices[rows]
        starts = origin[0][points], origin[1][points]
        skip = None if rejected is None else (rejected[0][points], rejected[1][points])
        prior = None if previous is None else previous[:, points]
        dx, dy, score = _pull_cell_trial_2d(*maps, left, top, (subset[0][rows], subset[1][rows]), starts, skip, prior)
        # The same point can occur more than once in one tile batch.
        np.maximum.at(best, rows, score)
        keep = (score > 0) & (score == best[rows])
        chosen = points[keep]
        trial[0][chosen], trial[1][chosen] = dx[keep], dy[keep]
        cells[0, chosen], cells[1, chosen] = left[keep], top[keep]
        selected[rows[keep]] = score[keep] >= 3
    return indices[best > 0], cells if best.any() else None


def _project_pull_probe_2d(origin: _Point2D, shift: _Point2D, point: _Point2D, shape: tuple[int, int]) -> None:
    """Project in place, preserving a tiny orthogonal offset even if its absolute position rounded."""
    for start, offset, coord, length in zip(origin, shift, point, shape[::-1], strict=True):
        outside = (coord < -0.5) | (coord >= length - 0.5)
        np.clip(coord, -0.5, length - 0.5, out=coord)
        offset[outside] = coord[outside] - start[outside]


def _stalled_pull_probes_2d(
    origin: _Point2D,
    probe: _Point2D,
    shift: _Point2D,
    shape: tuple[int, int],
) -> NDArray[np.bool_]:
    """An outside proposal must change the projected point to justify another probe."""
    projected = shift[0].copy(), shift[1].copy()
    _project_pull_probe_2d(origin, projected, (origin[0] + shift[0], origin[1] + shift[1]), shape)
    return (projected[0] == probe[0]) & (projected[1] == probe[1]) & ~_inside_pull_map_2d(origin, shift, shape)


def _pull_evaluation_points_2d(
    origin: _Point2D,
    shift: _Point2D,
    active: NDArray[np.intp],
    shape: tuple[int, int],
    *,
    allow_edge_probe: bool,
) -> tuple[NDArray[np.intp], _Point2D, _Point2D, NDArray[np.bool_]]:
    """Project outside probes for ordinary maps and leave model exits for the elastic inverse."""
    dx, dy = shift[0][active], shift[1][active]
    inside = _inside_pull_map_2d(origin, (dx, dy), shape)
    x, y = origin[0] + dx, origin[1] + dy
    # Probe the physical edges, including the open high edge, only to propose a Newton step.
    # At a corner a probe at the nearest pixel center could repeat the rejected initial estimate.
    if not inside.all():
        if allow_edge_probe:
            _project_pull_probe_2d(origin, (dx, dy), (x, y), shape)
        else:
            return active[inside], (x[inside], y[inside]), (dx[inside], dy[inside]), inside[inside]
    return active, (x, y), (dx, dy), inside


def _newton_inverse_pull_map_2d(
    target: _Point2D,
    origin: _Point2D,
    shift: _Point2D,
    valid: NDArray[np.bool_],
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    *,
    allow_edge_probe: bool,
    tree: _PullCellTree2D,
    absorbed: _Point2D | None = None,
) -> tuple[_Point2D, NDArray[np.bool_], NDArray[np.bool_]]:
    """Keep map-search activity separate from eligibility for the elastic inverse."""
    height, width = map_x.shape
    converged, active = np.zeros_like(valid), np.flatnonzero(valid)
    checked_extent = False
    trial_cells: NDArray[np.intp] | None = None
    for remaining in reversed(range(12)):
        if not active.size:
            break
        ox, oy = origin[0][active], origin[1][active]
        active, (x, y), (dx, dy), inside = _pull_evaluation_points_2d(
            (ox, oy), shift, active, map_x.shape, allow_edge_probe=allow_edge_probe
        )
        (px, py), step_data, scale, cells = _evaluate_pull_cells_2d(map_x, map_y, x, y, (dx, dy))
        tx, ty = target[0][active], target[1][active]
        rx, ry = tx - px, ty - py
        del px, py
        done, other, error = _pull_convergence_2d(
            (map_x, map_y),
            (x, y),
            (dx, dy),
            (tx, ty),
            inside,
            (rx, ry),
            scale,
            cells,
            trial_cells,
        )
        converged[active[done]] = True
        # Even an exact probe at the included low edge needs ordinary verification next time.
        retry = ~inside & (error == 0) & (x < width - 0.5) & (y < height - 0.5)
        # An exact hit on an excluded edge cannot advance the probe.
        # Reject it, but allow an independently verified interior solution.
        other |= ~inside & (error == 0) & ~retry
        step = np.isfinite(error) & (error > 0) & ~done
        if not (step | retry | other).any():
            break
        jacobian = _pull_step_jacobian_2d(step_data, step)
        del cells, step_data
        proposal, stable = _solve_pull_step_2d(
            jacobian,
            (rx[step], ry[step]),
            cell=((map_x, map_y), (x[step], y[step]), (dx[step], dy[step]), scale[step], (tx[step], ty[step])),
            absorbed=None if absorbed is None else (absorbed[0][active[step]], absorbed[1][active[step]]),
        )
        del jacobian
        valid[active[step]] = stable
        # Two different shifts can round to the same absolute coordinate.
        # Compare proposals and projected probes in displacement space.
        failed = other if trial_cells is None else other | (trial_cells[0] >= 0)
        rejected = (np.where(failed, dx, np.nan), np.where(failed, dy, np.nan)) if failed.any() else None
        probe = None if inside.all() else (dx.copy(), dy.copy())
        dx[step], dy[step] = proposal
        moving = step & valid[active]
        if probe is not None:
            moving &= inside | ~_stalled_pull_probes_2d((ox, oy), probe, (dx, dy), map_x.shape)
        if allow_edge_probe and remaining:
            # A finite value can have an unavailable derivative at a seam. Search a separate
            # complete cell without using that derivative or retrying a missing map value.
            # After a failed location or precision check, avoid proposing
            # the same point again. Confirm each proposal on the next evaluation.
            search = other | (step & (~moving | (remaining == 1)))
            found, trial_cells = _select_pull_trial_2d(
                (map_x, map_y),
                (tx, ty),
                (ox, oy),
                (dx, dy),
                tree,
                search,
                rejected,
                trial_cells,
            )
            valid[active[found]] = True
            moving[found] = True
        keep = moving | retry
        # Targets stay fixed. Check each block once, including points still
        # moving by Newton steps when another point requested the tree.
        if allow_edge_probe and tree.extent is not None and not checked_extent:
            x0, x1, y0, y1 = tree.extent
            keep &= (x0 <= tx) & (tx <= x1) & (y0 <= ty) & (ty <= y1)
            checked_extent = True
        if trial_cells is not None:
            trial_cells = trial_cells[:, keep]
        active = active[keep]
        shift[0][active], shift[1][active] = dx[keep], dy[keep]
    return shift, valid, converged


def _resolve_elastic_pull_endpoints_2d(
    target: _Point2D,
    origin: _Point2D,
    shift: _Point2D,
    valid: NDArray[np.bool_],
    converged: NDArray[np.bool_],
    map_shape: tuple[int, int],
    inverse_model: NDArray[np.float32] | None,
) -> tuple[_Point2D, NDArray[np.bool_]]:
    resolved = valid & converged & _inside_pull_map_2d(origin, shift, map_shape)
    if inverse_model is not None:
        fallback = np.flatnonzero(valid & ~resolved)
        if fallback.size:
            endpoints = np.column_stack((target[0][fallback], target[1][fallback])).astype(np.float32)
            finite = np.isfinite(endpoints).all(axis=-1)
            fallback = fallback[finite]
            mapped, success = _inverse_elastic_pull_points_2d(endpoints[finite], inverse_model, map_shape)
            shift[0][fallback] = mapped[:, 0] - origin[0][fallback]
            shift[1][fallback] = mapped[:, 1] - origin[1][fallback]
            resolved[fallback] = success
    return shift, resolved


def _is_pull_translation_axis_2d(grid: NDArray[np.float32], centers: _Coordinate) -> bool:
    # A rounded sum can hide a small change in slope at the first
    # segment. Only an exact translation preserves both outer bounds.
    translated, error = _two_sum(centers, grid[:1, :1].astype(np.float64))
    return not error.any() and bool((grid == translated).all())


@dataclass(slots=True)
class _PullDifferential2D:
    xx: NDArray[np.float32]
    xy: NDArray[np.float32]
    yx: NDArray[np.float32]
    yy: NDArray[np.float32]
    stable: NDArray[np.bool_]
    tree: _PullCellTree2D = field(default_factory=_PullCellTree2D)


@dataclass(slots=True)
class _DisplacementGeometry2D:
    """Map-only state for one warp, initialized by the first plane with source support."""

    start: _Point2D | _PullDifferential2D | None = None


def _prepare_displacement_map_2d(
    map_x: NDArray[np.float32], map_y: NDArray[np.float32], *, allow_translation: bool
) -> _Point2D | _PullDifferential2D:
    if allow_translation:
        height, width = map_x.shape
        x = np.arange(width, dtype=np.float64)[None, :]
        y = np.arange(height, dtype=np.float64)[:, None]
        if _is_pull_translation_axis_2d(map_x, x) and _is_pull_translation_axis_2d(map_y, y):
            return x, y

    xx, xy, yx, yy = _pull_jacobian_2d(map_x, map_y)
    determinant = xx * yy - xy * yx
    stable = np.isfinite(determinant) & (np.abs(determinant) > np.float32(1e-8))
    return _PullDifferential2D(xx, xy, yx, yy, stable)


def _push_displacements_through_pull_map_2d(
    sampled: NDArray[np.float32],
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    supported: NDArray[np.bool_],
    inverse_model: NDArray[np.float32] | None = None,
    *,
    geometry: _DisplacementGeometry2D | None = None,
) -> NDArray[np.float32]:
    """Solve P(o + shift) = P(o) + d. Keep the shift itself so tiny offsets survive large origins."""
    if min(map_x.shape) < 2 or not supported.any():
        sampled.fill(np.nan)
        return sampled

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        initial = geometry.start if geometry is not None else None
        if initial is None:
            initial = _prepare_displacement_map_2d(map_x, map_y, allow_translation=inverse_model is None)
            if geometry is not None:
                geometry.start = initial
        # An exact translation has unit determinant and P(o + d) - P(o) = d in every extended cell.
        # Keep the source support and both endpoint bounds. A model can still resolve real exits.
        if isinstance(initial, tuple):
            displacement = (sampled[..., 0].astype(np.float64), sampled[..., 1].astype(np.float64))
            supported &= _inside_pull_map_2d(initial, displacement, map_x.shape)
            sampled[~supported] = np.nan
            return sampled

        supported &= initial.stable

        # Bound the per-point arrays and share the lazily built tile bounds across blocks.
        row_indices, col_indices = np.nonzero(supported)
        block_size = 16384
        for start in range(0, row_indices.size, block_size):
            rows = row_indices[start : start + block_size]
            cols = col_indices[start : start + block_size]
            origin = (cols.astype(np.float64), rows.astype(np.float64))
            dx, dy = sampled[rows, cols, 0].astype(np.float64), sampled[rows, cols, 1].astype(np.float64)
            px, py = map_x[rows, cols], map_y[rows, cols]
            target = (px + dx, py + dy)
            jacobian = (
                initial.xx[rows, cols].astype(np.float64),
                initial.xy[rows, cols].astype(np.float64),
                initial.yx[rows, cols].astype(np.float64),
                initial.yy[rows, cols].astype(np.float64),
            )
            shift, valid = _solve_pull_step_2d(jacobian, (dx, dy))
            del jacobian
            valid &= np.isfinite(target[0]) & np.isfinite(target[1])
            shift, valid, converged = _newton_inverse_pull_map_2d(
                target,
                origin,
                shift,
                valid,
                map_x,
                map_y,
                allow_edge_probe=inverse_model is None,
                tree=initial.tree,
                absorbed=(np.where(target[0] == px, dx, 0.0), np.where(target[1] == py, dy, 0.0)),
            )
            shift, resolved = _resolve_elastic_pull_endpoints_2d(
                target,
                origin,
                shift,
                valid,
                converged,
                map_x.shape,
                inverse_model,
            )
            sampled[rows, cols, 0] = shift[0]
            sampled[rows, cols, 1] = shift[1]
            supported[rows, cols] = resolved
    sampled[~supported] = np.nan
    return sampled


def warp_vector_field_from_pull_map_2d(
    field: NDArray[np.float16] | NDArray[np.float32],
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    *,
    semantics: str,
    inverse_model: NDArray[np.float32] | None = None,
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Resample fields through a pixel-coordinate pull map and apply its local differential."""
    map_x = np.asarray(map_x, dtype=np.float32)
    map_y = np.asarray(map_y, dtype=np.float32)
    if field.ndim == 4:
        geometry = _DisplacementGeometry2D() if semantics in {"displacement", "displacement3d"} else None
        planes = [
            _warp_vector_field_plane_2d(plane, map_x, map_y, semantics, inverse_model, geometry) for plane in field
        ]
        del geometry  # Release map-sized arrays before stacking the results.
        return cast("NDArray[np.float16] | NDArray[np.float32]", np.stack(planes, axis=0))
    return _warp_vector_field_plane_2d(field, map_x, map_y, semantics, inverse_model, None)


def _warp_vector_field_plane_2d(
    field: NDArray[np.float16] | NDArray[np.float32],
    map_x: NDArray[np.float32],
    map_y: NDArray[np.float32],
    semantics: str,
    inverse_model: NDArray[np.float32] | None,
    geometry: _DisplacementGeometry2D | None,
) -> NDArray[np.float16] | NDArray[np.float32]:
    sampled, supported = resample_field_2d(field, map_x, map_y)
    if semantics in {"displacement", "displacement3d"}:
        result = _push_displacements_through_pull_map_2d(
            sampled, map_x, map_y, supported, inverse_model, geometry=geometry
        )
        return restore_vector_field_dtype(result, field.dtype)

    map_dx_dx, map_dx_dy, map_dy_dx, map_dy_dy = _pull_jacobian_2d(map_x, map_y)
    determinant = map_dx_dx * map_dy_dy - map_dx_dy * map_dy_dx
    supported &= np.isfinite(determinant) & (np.abs(determinant) > np.float32(1e-8))

    source_x, source_y = sampled[..., 0], sampled[..., 1]
    if semantics in {"gradient", "gradient3d", "normal", "normal3d"}:
        transformed_x = map_dx_dx * source_x + map_dy_dx * source_y
        transformed_y = map_dx_dy * source_x + map_dy_dy * source_y
    else:
        transformed_x = (map_dy_dy * source_x - map_dx_dy * source_y) / determinant
        transformed_y = (-map_dy_dx * source_x + map_dx_dx * source_y) / determinant
    sampled[..., 0] = transformed_x
    sampled[..., 1] = transformed_y

    if semantics in {"normal", "normal3d"}:
        lengths = np.linalg.norm(sampled, axis=-1)
        normal_valid = np.isfinite(lengths) & (lengths > 0)
        np.divide(sampled, lengths[..., None], out=sampled, where=normal_valid[..., None])
        supported &= normal_valid
    sampled[~supported] = np.nan
    return restore_vector_field_dtype(sampled, field.dtype)


def restore_vector_field_dtype(
    field: NDArray[np.generic],
    dtype: np.dtype[np.float16] | np.dtype[np.float32],
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Round a computed field back to its input dtype, marking overflowed vectors invalid."""
    with np.errstate(over="ignore", invalid="ignore"):
        restored = field.astype(dtype, copy=False)
    invalid = ~_finite_vectors(restored)
    if invalid.any():
        restored[invalid] = np.nan
    return cast("NDArray[np.float16] | NDArray[np.float32]", restored)


def transform_vector_components_2d(
    field: NDArray[np.float16] | NDArray[np.float32],
    matrix: NDArray[np.float32],
    *,
    semantics: str,
) -> NDArray[np.float32]:
    """Apply a spatial linear map to 2D gradients, vectors, displacements, or lifted normals."""
    component_count = field.shape[-1]
    expected_components = 3 if semantics == "normal" else 2
    if component_count != expected_components or matrix.shape != (2, 2):
        return np.full(field.shape, np.nan, dtype=np.float32)
    if field.size == 0:
        return field.astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        return np.full(field.shape, np.nan, dtype=np.float32)

    matrix_float = np.asarray(matrix, dtype=np.float32)
    component_matrix = _component_matrix_2d(matrix_float, semantics)
    if component_matrix is None:
        return np.full(field.shape, np.nan, dtype=np.float32)

    valid_vectors = _finite_vectors(field)
    source_float = field.astype(np.float32, copy=False)
    safe_field = np.where(valid_vectors[..., None], source_float, np.float32(0))
    result = np.einsum("ij,...j->...i", component_matrix, safe_field, optimize=True)
    if semantics == "normal":
        lengths = np.linalg.norm(result, axis=-1)
        normal_valid = np.isfinite(lengths) & (lengths > 0)
        np.divide(result, lengths[..., None], out=result, where=normal_valid[..., None])
        valid_vectors &= normal_valid
    else:
        valid_vectors &= _finite_vectors(result)
    result[~valid_vectors] = np.nan
    return result


def _component_matrix_2d(matrix: NDArray[np.float32], semantics: str) -> NDArray[np.float32] | None:
    if semantics == "gradient":
        determinant = np.linalg.det(matrix)
        return np.linalg.inv(matrix).T if np.isfinite(determinant) and determinant != 0 else None
    if semantics in {"vector_field", "displacement"}:
        return matrix
    if semantics == "normal":
        lifted_matrix = np.eye(3, dtype=np.float32)
        lifted_matrix[:2, :2] = matrix
        determinant = np.linalg.det(lifted_matrix)
        return np.linalg.inv(lifted_matrix).T if np.isfinite(determinant) and determinant != 0 else None
    return None


def transform_vector_components_3d(
    field: NDArray[np.float16] | NDArray[np.float32],
    matrix: NDArray[np.float32],
    *,
    semantics: str,
) -> NDArray[np.float32]:
    """Apply a 3D linear map to gradients, local vectors, displacements, or normals."""
    if field.shape[-1] != 3 or matrix.shape != (3, 3):
        return np.full(field.shape, np.nan, dtype=np.float32)
    if field.size == 0:
        return field.astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        return np.full(field.shape, np.nan, dtype=np.float32)

    matrix_float = np.asarray(matrix, dtype=np.float32)
    if semantics in {"gradient3d", "normal3d"}:
        determinant = np.linalg.det(matrix_float)
        if not np.isfinite(determinant) or determinant == 0:
            return np.full(field.shape, np.nan, dtype=np.float32)
        component_matrix = np.linalg.inv(matrix_float).T
    elif semantics in {"vector_field3d", "displacement3d"}:
        component_matrix = matrix_float
    else:
        return np.full(field.shape, np.nan, dtype=np.float32)

    valid_vectors = _finite_vectors(field)
    source_float = field.astype(np.float32, copy=False)
    safe_field = np.where(valid_vectors[..., None], source_float, np.float32(0))
    result = np.einsum("ij,...j->...i", component_matrix, safe_field, optimize=True)
    if semantics == "normal3d":
        lengths = np.linalg.norm(result, axis=-1)
        normal_valid = np.isfinite(lengths) & (lengths > 0)
        np.divide(result, lengths[..., None], out=result, where=normal_valid[..., None])
        valid_vectors &= normal_valid
    else:
        valid_vectors &= _finite_vectors(result)
    result[~valid_vectors] = np.nan
    return result


_D4_COMPONENT_ORDER = {
    "r90": (2, -1, 3),
    "r180": (-1, -2, 3),
    "r270": (-2, 1, 3),
    "v": (1, -2, 3),
    "h": (-1, 2, 3),
    "t": (2, 1, 3),
    "hvt": (-2, -1, 3),
}


def reorient_vector_field(
    field: NDArray[np.float16] | NDArray[np.float32],
    component_order: tuple[int, ...],
    *,
    spatial_rank: int,
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Apply one signed XYZ permutation to the spatial axes and components."""
    spatial_start = field.ndim - spatial_rank - 1
    spatial_order = component_order[:spatial_rank][::-1]
    spatial_axes = tuple(field.ndim - 1 - abs(component) for component in spatial_order)
    reindexed = field.transpose((*range(spatial_start), *spatial_axes, field.ndim - 1))
    flip_axes = tuple(axis for axis, component in enumerate(spatial_order, start=spatial_start) if component < 0)
    if flip_axes:
        reindexed = np.flip(reindexed, axis=flip_axes)

    result = np.empty_like(reindexed)
    for output_index, component in enumerate(component_order):
        source = reindexed[..., abs(component) - 1]
        if component < 0:
            np.negative(source, out=result[..., output_index])
        else:
            result[..., output_index] = source
    return result


def transform_vector_field_symmetry(
    field: NDArray[np.float16] | NDArray[np.float32],
    group_element: str,
) -> NDArray[np.float16] | NDArray[np.float32]:
    """Reindex field samples and rotate or reflect the component basis."""
    if group_element == "e":
        return field
    return reorient_vector_field(field, _D4_COMPONENT_ORDER[group_element][: field.shape[-1]], spatial_rank=2)
