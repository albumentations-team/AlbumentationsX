"""Distortion map, piecewise affine, optical, and TPS functional helpers."""

from __future__ import annotations

from functools import lru_cache
from math import hypot, sqrt
from typing import Literal, cast

from albucore import pairwise_distances_squared

from albumentations.core.bbox_utils import denormalize_bboxes, normalize_bboxes, obb_to_polygons, polygons_to_obb

from ._functional_shared import (
    cv2,
    np,
)

_TPS_GRID_BASIS_MAX_BYTES = 8 * 1024 * 1024
_TPS_AFFINE_COLUMNS = 3
# Pixel blocks that are whole multiples of 64 keep the blocked GEMM rounding equal to the unblocked product.
_TPS_BLOCK_PIXEL_MULTIPLE = 64
_TPS_BLOCK_MIN_PIXELS = 4096


def generate_inverse_distortion_map(
    map_x: np.ndarray,
    map_y: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate inverse mapping for strong distortions. From forward map_x, map_y;
    returns inverse map for sampling. For PiecewiseAffine and similar.
    """
    h, w = shape

    src_y, src_x = np.mgrid[:h, :w]
    src_x_flat = src_x.ravel().astype(np.float32)
    src_y_flat = src_y.ravel().astype(np.float32)

    valid = (map_x >= 0) & (map_x < w) & (map_y >= 0) & (map_y < h)

    dst_x_floor = np.floor(map_x).astype(np.int32)
    dst_y_floor = np.floor(map_y).astype(np.int32)

    inv_map_x = np.zeros((h, w), dtype=np.float32)
    inv_map_y = np.zeros((h, w), dtype=np.float32)
    best_dist = np.full((h, w), np.inf, dtype=np.float32)

    map_x_flat = map_x.ravel()
    map_y_flat = map_y.ravel()

    for dy in range(2):
        for dx in range(2):
            ny = dst_y_floor + dy
            nx = dst_x_floor + dx

            mask = valid & (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            flat_mask = np.flatnonzero(mask.ravel())

            ny_m = ny.ravel()[flat_mask]
            nx_m = nx.ravel()[flat_mask]
            dist = np.abs(nx_m.astype(np.float32) - map_x_flat[flat_mask]) + np.abs(
                ny_m.astype(np.float32) - map_y_flat[flat_mask],
            )

            improve = dist < best_dist[ny_m, nx_m]

            ny_upd = ny_m[improve]
            nx_upd = nx_m[improve]
            flat_upd = flat_mask[improve]
            dist_upd = dist[improve]

            # Sort descending by dist so the minimum-dist source is written last and wins
            # when multiple source pixels compete for the same destination cell.
            order = np.argsort(dist_upd)[::-1]
            ny_upd = ny_upd[order]
            nx_upd = nx_upd[order]
            flat_upd = flat_upd[order]
            dist_upd = dist_upd[order]

            inv_map_x[ny_upd, nx_upd] = src_x_flat[flat_upd]
            inv_map_y[ny_upd, nx_upd] = src_y_flat[flat_upd]
            best_dist[ny_upd, nx_upd] = dist_upd

    return inv_map_x, inv_map_y


def upscale_distortion_maps(
    map_x: np.ndarray,
    map_y: np.ndarray,
    target_shape: tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray, np.ndarray]:
    """Upscale coarse distortion coordinate maps to full image size and rescale coordinates,
    enabling faster map generation while preserving full-resolution remapping.

    Distortion transforms can generate coordinate maps at reduced resolution, then upscale
    them before remapping full-resolution targets to trade geometric precision for speed.

    Args:
        map_x (np.ndarray): X-coordinate map generated at the lower resolution.
        map_y (np.ndarray): Y-coordinate map generated at the lower resolution.
        target_shape (tuple[int, int]): Target image shape as `(height, width)`.
        interpolation (int): OpenCV interpolation flag used for resizing the maps.

    Returns:
        tuple[np.ndarray, np.ndarray]: Upscaled `map_x` and `map_y` with coordinates
            adjusted for the target shape.

    """
    height, width = target_shape
    map_height, map_width = map_x.shape[:2]

    if (map_height, map_width) == (height, width):
        return map_x, map_y

    dx = map_x - np.arange(map_width, dtype=np.float32)
    dy = map_y - np.arange(map_height, dtype=np.float32)[:, None]

    scale_y = 1 if height == 1 or map_height == 1 else (map_height - 1) / (height - 1)
    scale_x = 1 if width == 1 or map_width == 1 else (map_width - 1) / (width - 1)
    dx = cv2.resize(dx, (width, height), interpolation=interpolation) / scale_x
    dy = cv2.resize(dy, (width, height), interpolation=interpolation) / scale_y

    dx += np.arange(width, dtype=np.float32)
    dy += np.arange(height, dtype=np.float32)[:, None]
    return dx, dy


def sample_elastic_control_coefficients(
    control_grid_shape: tuple[int, int],
    coefficient_radius: float | np.float32,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Sample float32 2D cubic control coefficients uniformly within a displacement-radius disk."""
    random_values = random_generator.random((*control_grid_shape, 2), dtype=np.float32)
    vector_radius = np.float32(coefficient_radius) * np.sqrt(random_values[..., 0])
    angle = np.float32(2 * np.pi) * random_values[..., 1]
    control_coefficients = np.empty((*control_grid_shape, 2), dtype=np.float32)
    control_coefficients[..., 0] = vector_radius * np.cos(angle)
    control_coefficients[..., 1] = vector_radius * np.sin(angle)
    return control_coefficients


def expand_control_grid(
    control_coefficients: np.ndarray,
    output_shape: tuple[int, int],
) -> np.ndarray:
    """Expand cubic B-spline vector coefficients into a dense component-first displacement field for one image shape
    without a smoothing pass.

    Args:
        control_coefficients (np.ndarray): Coefficients with shape `(rows, columns, 2)`.
        output_shape (tuple[int, int]): Dense output shape as `(height, width)`.

    Returns:
        np.ndarray: Component-first float32 displacement field with shape `(2, height, width)`.

    """
    control = np.asarray(control_coefficients, dtype=np.float32)
    if control.ndim != 3 or control.shape[-1] != 2 or min(control.shape[:2]) < 4:
        raise ValueError("control_coefficients must have shape (rows >= 4, columns >= 4, 2)")

    height, width = output_shape
    row_basis = _spline_axis_basis(height, control.shape[0])
    column_basis = _spline_axis_basis(width, control.shape[1])
    return np.einsum(
        "hr,rcd,wc->dhw",
        row_basis,
        control,
        column_basis,
        optimize=True,
    )


# Dense axis bases are deterministic in (length, coefficient count) and read-only, so identical axes share one array.
# Only small bases are retained: with 64 entries of at most 256 KiB the cache holds at most 16 MiB per process.
_SPLINE_BASIS_CACHE_MAX_BYTES = 256 * 1024


def _build_spline_axis_basis(output_length: int, coefficient_count: int) -> np.ndarray:
    indices, weights = _spline_axis_parameters(output_length, coefficient_count)
    basis = np.zeros((output_length, coefficient_count), dtype=np.float32)
    basis[np.arange(output_length)[:, None], indices] = weights
    return basis


@lru_cache(maxsize=64)
def _cached_spline_axis_basis(output_length: int, coefficient_count: int) -> np.ndarray:
    basis = _build_spline_axis_basis(output_length, coefficient_count)
    basis.flags.writeable = False
    return basis


def _spline_axis_basis(output_length: int, coefficient_count: int) -> np.ndarray:
    if output_length * coefficient_count * np.dtype(np.float32).itemsize > _SPLINE_BASIS_CACHE_MAX_BYTES:
        return _build_spline_axis_basis(output_length, coefficient_count)
    return _cached_spline_axis_basis(output_length, coefficient_count)


def _spline_axis_parameters(
    output_length: int,
    coefficient_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    spans = coefficient_count - 3
    if output_length <= 1:
        coordinates = np.zeros(output_length, dtype=np.float32)
    else:
        coordinates = np.arange(output_length, dtype=np.float32)
        np.multiply(coordinates, np.float32(spans / (output_length - 1)), out=coordinates)
    base = np.floor(coordinates).astype(np.intp)
    base = np.clip(base, 0, spans - 1)
    t = coordinates - base.astype(np.float32)
    weights = _cubic_spline_weights(t)
    indices = base[:, None] + np.arange(4, dtype=np.intp)[None, :]
    return indices, weights


def _spline_parameters_for_coordinates(
    coordinates: np.ndarray,
    image_length: int,
    coefficient_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    spans = coefficient_count - 3
    if image_length <= 1:
        normalized = np.zeros_like(coordinates, dtype=np.float64)
    else:
        normalized = coordinates * (spans / (image_length - 1))
    finite = np.isfinite(coordinates) & np.isfinite(normalized)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=coefficient_count, neginf=-4.0)
    normalized = np.clip(normalized, -4.0, coefficient_count + 4.0)
    base = np.floor(normalized).astype(np.intp)
    t = normalized - base
    weights = _cubic_spline_weights(t)
    indices = base[..., None] + np.arange(4, dtype=np.intp)
    valid = ((indices >= 0) & (indices < coefficient_count)) & finite[..., None]
    return np.clip(indices, 0, coefficient_count - 1), weights * valid


def _cubic_spline_weights(t: np.ndarray) -> np.ndarray:
    one_minus_t = 1.0 - t
    t_squared = t * t
    t_cubed = t_squared * t
    return np.stack(
        (
            one_minus_t * one_minus_t * one_minus_t / 6.0,
            (3.0 * t_cubed - 6.0 * t_squared + 4.0) / 6.0,
            (-3.0 * t_cubed + 3.0 * t_squared + 3.0 * t + 1.0) / 6.0,
            t_cubed / 6.0,
        ),
        axis=-1,
    )


def evaluate_control_grid(
    points: np.ndarray,
    control_coefficients: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Evaluate a continuous two-component cubic B-spline field at XY points for exact annotation geometry without
    raster interpolation artifacts.

    Args:
        points (np.ndarray): XY coordinates with shape `(N, 2)` in pixel-index units.
        control_coefficients (np.ndarray): Cubic coefficient grid with shape `(rows, columns, 2)`.
        image_shape (tuple[int, int]): Dense field shape as `(height, width)`.

    Returns:
        np.ndarray: Float64 displacement vectors with shape `(N, 2)`.

    """
    points64 = np.asarray(points, dtype=np.float64)
    height, width = image_shape
    control = np.asarray(control_coefficients, dtype=np.float64)
    row_indices, row_weights = _spline_parameters_for_coordinates(
        points64[:, 1],
        height,
        control.shape[0],
    )
    column_indices, column_weights = _spline_parameters_for_coordinates(
        points64[:, 0],
        width,
        control.shape[1],
    )
    taps = row_indices[:, :, None] * control.shape[1] + column_indices[:, None, :]
    terms = control.reshape(-1, 2).take(taps.reshape(len(points64), 16), axis=0)
    terms *= row_weights.repeat(4, axis=1)[:, :, None]
    terms *= np.tile(column_weights, 4)[:, :, None]
    # cumsum adds the taps strictly in order; a pairwise sum would round differently.
    return np.cumsum(terms, axis=1, out=terms)[:, -1].copy()


def create_elastic_maps(
    control_coefficients: np.ndarray,
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Create float32 target-to-source coordinate maps from cubic B-spline coefficients for synchronized raster and
    annotation remapping.
    """
    height, width = image_shape
    displacement = expand_control_grid(control_coefficients, image_shape)
    map_x = displacement[0]
    map_y = displacement[1]
    map_x += np.arange(width, dtype=np.float32)
    map_y += np.arange(height, dtype=np.float32)[:, None]
    return map_x, map_y


def remap_elastic_keypoints(
    keypoints: np.ndarray,
    control_coefficients: np.ndarray,
    image_shape: tuple[int, int],
    tolerance: float = 1e-3,
) -> np.ndarray:
    """Invert an injective cubic B-spline pull map with a certificate-bounded contraction iteration and a strict forward
    residual check.
    """
    if keypoints.size == 0:
        return keypoints.copy()
    points = np.asarray(keypoints[:, :2], dtype=np.float64)
    transformed_xy = points.copy()
    finite_points = np.isfinite(points).all(axis=1)
    active_points = finite_points.copy()
    for _ in range(96):
        with np.errstate(invalid="ignore", over="ignore"):
            updated = points - evaluate_control_grid(transformed_xy, control_coefficients, image_shape)
        finite_updated = np.isfinite(updated).all(axis=1)
        active_points &= finite_updated
        if (
            active_points.any()
            and np.max(
                np.abs(updated[active_points] - transformed_xy[active_points]),
                initial=0.0,
            )
            <= tolerance * 0.1
        ):
            transformed_xy = updated
            break
        transformed_xy = updated
        transformed_xy[~active_points] = np.nan
        if not active_points.any():
            break

    residual = np.full(len(points), np.inf, dtype=np.float64)
    if active_points.any():
        finite_transformed = transformed_xy[active_points]
        finite_points_values = points[active_points]
        with np.errstate(invalid="ignore", over="ignore"):
            residual[active_points] = np.max(
                np.abs(
                    finite_transformed
                    + evaluate_control_grid(finite_transformed, control_coefficients, image_shape)
                    - finite_points_values,
                ),
                axis=1,
            )
    height, width = image_shape
    valid = np.isfinite(residual) & (residual <= tolerance)
    valid &= (
        (transformed_xy[:, 0] >= -tolerance)
        & (transformed_xy[:, 0] <= width + tolerance)
        & (transformed_xy[:, 1] >= -tolerance)
        & (transformed_xy[:, 1] <= height + tolerance)
    )
    result = keypoints.copy()
    result[:, :2] = np.where(valid[:, None], transformed_xy, -1.0).astype(result.dtype, copy=False)
    return result


def generate_distorted_grid_polygons(
    dimensions: np.ndarray,
    magnitude: int,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate distorted grid polygons from dimensions and magnitude. Internal
    vertices randomized; boundary fixed. For PiecewiseAffine mesh generation.

    This function creates a grid of polygons and applies random distortions to the internal vertices,
    while keeping the boundary vertices fixed. The distortion is applied consistently across shared
    vertices to avoid gaps or overlaps in the resulting grid.

    Args:
        dimensions (np.ndarray): A 3D array of shape (grid_height, grid_width, 4) where each element
                                 is [x_min, y_min, x_max, y_max] representing the dimensions of a grid cell.
        magnitude (int): Maximum pixel-wise displacement for distortion. The actual displacement
                         will be randomly chosen in the range [-magnitude, magnitude].
        random_generator (np.random.Generator): A random number generator.

    Returns:
        np.ndarray: A 2D array of shape (total_cells, 8) where each row represents a distorted polygon
                    as [x1, y1, x2, y1, x2, y2, x1, y2]. The total_cells is equal to grid_height * grid_width.

    Note:
        - Only internal grid points are distorted; boundary points remain fixed.
        - The function ensures consistent distortion across shared vertices of adjacent cells.
        - The distortion is applied to the following points of each internal cell:
            * Bottom-right of the cell above and to the left
            * Bottom-left of the cell above
            * Top-right of the cell to the left
            * Top-left of the current cell
        - Each square represents a cell, and the X marks indicate the coordinates where displacement occurs.
            +--+--+--+--+
            |  |  |  |  |
            +--X--X--X--+
            |  |  |  |  |
            +--X--X--X--+
            |  |  |  |  |
            +--X--X--X--+
            |  |  |  |  |
            +--+--+--+--+
        - For each X, the coordinates of the left, right, top, and bottom edges
          in the four adjacent cells are displaced.

    Examples:
        >>> import numpy as np
        >>> dimensions = np.array([[[0, 0, 50, 50], [50, 0, 100, 50]],
        ...                        [[0, 50, 50, 100], [50, 50, 100, 100]]])
        >>> random_generator = np.random.default_rng(137)
        >>> distorted = generate_distorted_grid_polygons(dimensions, magnitude=10, random_generator=random_generator)
        >>> distorted.shape
        (4, 8)

    """
    grid_height, grid_width = dimensions.shape[:2]
    total_cells = grid_height * grid_width

    polygons = np.zeros((total_cells, 8), dtype=np.float32)
    polygons[:, 0:2] = dimensions.reshape(-1, 4)[:, [0, 1]]  # x1, y1
    polygons[:, 2:4] = dimensions.reshape(-1, 4)[:, [2, 1]]  # x2, y1
    polygons[:, 4:6] = dimensions.reshape(-1, 4)[:, [2, 3]]  # x2, y2
    polygons[:, 6:8] = dimensions.reshape(-1, 4)[:, [0, 3]]  # x1, y2

    # Generate displacements for internal grid points only
    internal_points_height, internal_points_width = grid_height - 1, grid_width - 1
    displacements = random_generator.integers(
        -magnitude,
        magnitude + 1,
        size=(internal_points_height, internal_points_width, 2),
    ).astype(np.float32)

    # Apply displacements to internal polygon vertices
    for i in range(1, grid_height):
        for j in range(1, grid_width):
            dx, dy = displacements[i - 1, j - 1]

            # Bottom-right of cell (i-1, j-1)
            polygons[(i - 1) * grid_width + (j - 1), 4:6] += [dx, dy]

            # Bottom-left of cell (i-1, j)
            polygons[(i - 1) * grid_width + j, 6:8] += [dx, dy]

            # Top-right of cell (i, j-1)
            polygons[i * grid_width + (j - 1), 2:4] += [dx, dy]

            # Top-left of cell (i, j)
            polygons[i * grid_width + j, 0:2] += [dx, dy]

    return polygons


def create_piecewise_affine_maps(
    image_shape: tuple[int, int],
    grid: tuple[int, int],
    scale: float,
    absolute_scale: bool,
    random_generator: np.random.Generator,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Create map_x and map_y for PiecewiseAffine by blending the jitter of grid control points with
    inverse-distance weights and adding it to the identity map. The result is passed to OpenCV remap.

    Args:
        image_shape (tuple[int, int]): The shape of the image as (height, width).
        grid (tuple[int, int]): The grid size as (rows, columns).
        scale (float): The scale of the transformation.
        absolute_scale (bool): Whether to use absolute scale.
        random_generator (np.random.Generator): The random generator to use for generating the points.

    Returns:
        tuple[np.ndarray | None, np.ndarray | None]: The transformation maps.

    """
    height, width = image_shape[:2]
    nb_rows, nb_cols = grid

    # Input validation
    if height <= 0 or width <= 0 or nb_rows <= 0 or nb_cols <= 0:
        raise ValueError("Dimensions must be positive")
    if scale <= 0:
        return None, None

    y = np.linspace(0, height - 1, nb_rows, dtype=np.float32)
    x = np.linspace(0, width - 1, nb_cols, dtype=np.float32)
    xx_src, yy_src = np.meshgrid(x, y)

    # Generate jitter for control points
    jitter_scale = scale / 3 if absolute_scale else scale * min(width, height) / 3

    jitter = random_generator.normal(0, jitter_scale, (nb_rows, nb_cols, 2)).astype(
        np.float32,
    )

    # Interpolate displacements, not destinations: zero jitter must give the identity map.
    control_x = xx_src.ravel()
    control_y = yy_src.ravel()
    control_dx = np.clip(control_x + jitter[:, :, 1].ravel(), 0, width - 1) - control_x
    control_dy = np.clip(control_y + jitter[:, :, 0].ravel(), 0, height - 1) - control_y

    columns = np.arange(width, dtype=np.float32)
    rows = np.arange(height, dtype=np.float32)[:, None]

    # IDW: O(H*W*K) memory would be large; we keep O(H*W) by accumulating per control point.
    map_x = np.zeros((height, width), dtype=np.float32)
    map_y = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)

    for x_point, y_point, x_shift, y_shift in zip(control_x, control_y, control_dx, control_dy, strict=True):
        dx = columns - x_point
        dy = rows - y_point
        w = np.float32(1.0) / (dx * dx + dy * dy + np.float32(1e-8))
        weight_sum += w
        map_x += w * x_shift
        map_y += w * y_shift

    map_x /= weight_sum
    map_y /= weight_sum
    map_x += columns
    map_y += rows

    np.clip(map_x, 0, width - 1, out=map_x)
    np.clip(map_y, 0, height - 1, out=map_y)

    return map_x, map_y


def _compute_tps_kernel(distances: np.ndarray) -> np.ndarray:
    log_distances = cv2.log(distances + np.float32(1e-6))
    return np.multiply(distances, log_distances, out=log_distances)


def compute_tps_weights(
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Thin Plate Spline weights from src_points and dst_points. Returns
    (nonlinear_weights, affine_weights) for TPS warp. For ThinPlateSpline.

    Args:
        src_points (np.ndarray): Source control points with shape (num_points, 2)
        dst_points (np.ndarray): Destination control points with shape (num_points, 2)

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple of (nonlinear_weights, affine_weights)
        - nonlinear_weights: TPS kernel weights for nonlinear deformation (num_points, 2)
        - affine_weights: Weights for affine transformation (3, 2)
            [constant term, x scale/shear, y scale/shear]

    Note:
        The TPS interpolation is decomposed into:
        1. Nonlinear part (controlled by kernel weights)
        2. Affine part (global scaling, rotation, translation)

    """
    num_points = src_points.shape[0]

    distances = pairwise_distances_squared(src_points, src_points)
    kernel_matrix = _compute_tps_kernel(distances)

    # Build system matrix efficiently
    affine_terms = np.empty((num_points, 3), dtype=np.float32)
    affine_terms[:, 0] = 1
    affine_terms[:, 1:] = src_points

    # Construct system matrix
    system_matrix = np.zeros((num_points + 3, num_points + 3), dtype=np.float32)
    system_matrix[:num_points, :num_points] = kernel_matrix
    system_matrix[:num_points, num_points:] = affine_terms
    system_matrix[num_points:, :num_points] = affine_terms.T

    # Prepare target coordinates
    target = np.zeros((num_points + 3, 2), dtype=np.float32)
    target[:num_points] = dst_points

    weights = cv2.solve(system_matrix, target, flags=cv2.DECOMP_LU)[1]

    return weights[:num_points], weights[num_points:]


def _tps_basis(target_points: np.ndarray, control_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = pairwise_distances_squared(target_points, control_points)
    kernel_matrix = _compute_tps_kernel(distances)

    affine_terms = np.empty((len(target_points), _TPS_AFFINE_COLUMNS), dtype=np.float32)
    affine_terms[:, 0] = 1
    affine_terms[:, 1:] = target_points
    return kernel_matrix, affine_terms


def _apply_tps_basis(
    basis: tuple[np.ndarray, np.ndarray],
    nonlinear_weights: np.ndarray,
    affine_weights: np.ndarray,
) -> np.ndarray:
    kernel_matrix, affine_terms = basis
    nonlinear_weights = np.ascontiguousarray(nonlinear_weights, dtype=np.float32)
    affine_weights = np.ascontiguousarray(affine_weights, dtype=np.float32)
    empty_matrix = np.empty((0,), dtype=np.float32)
    nonlinear_part = cast("np.ndarray", cv2.gemm(kernel_matrix, nonlinear_weights, 1.0, empty_matrix, 0.0))
    affine_part = cast("np.ndarray", cv2.gemm(affine_terms, affine_weights, 1.0, empty_matrix, 0.0))

    return nonlinear_part + affine_part


def tps_transform(
    target_points: np.ndarray,
    control_points: np.ndarray,
    nonlinear_weights: np.ndarray,
    affine_weights: np.ndarray,
) -> np.ndarray:
    """Apply TPS transformation to target_points given control_points and
    nonlinear_weights, affine_weights. All float32. For ThinPlateSpline remap.
    """
    basis = _tps_basis(
        np.ascontiguousarray(target_points, dtype=np.float32),
        np.ascontiguousarray(control_points, dtype=np.float32),
    )
    return _apply_tps_basis(basis, nonlinear_weights, affine_weights)


def _tps_grid_points(shape: tuple[int, int], first_pixel: int = 0, last_pixel: int | None = None) -> np.ndarray:
    """Return float32 normalized (x, y) points for row-major pixels `first_pixel:last_pixel`, shape `(count, 2)`."""
    height, width = shape
    pixels = np.arange(first_pixel, height * width if last_pixel is None else last_pixel, dtype=np.intp)
    rows, columns = np.divmod(pixels, width)
    points = np.empty((len(pixels), 2), dtype=np.float32)
    points[:, 0] = columns
    points[:, 0] /= np.float32(width)
    points[:, 1] = rows
    points[:, 1] /= np.float32(height)
    return points


def _tps_grid_basis(shape: tuple[int, int], control_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _tps_basis(_tps_grid_points(shape), control_points)


@lru_cache(maxsize=2)
def _cached_tps_grid_basis(shape: tuple[int, int], num_control_points: int) -> tuple[np.ndarray, np.ndarray]:
    # Admission in _tps_transform_grid caps each entry at 8 MiB of array data.
    basis = _tps_grid_basis(shape, generate_control_points(num_control_points))
    for matrix in basis:
        matrix.setflags(write=False)
    return basis


def _tps_transform_grid(
    shape: tuple[int, int],
    num_control_points: int,
    control_points: np.ndarray,
    nonlinear_weights: np.ndarray,
    affine_weights: np.ndarray,
) -> np.ndarray:
    height, width = shape
    basis_bytes = height * width * (len(control_points) + _TPS_AFFINE_COLUMNS) * np.dtype(np.float32).itemsize
    if basis_bytes <= _TPS_GRID_BASIS_MAX_BYTES:
        return _apply_tps_basis(_cached_tps_grid_basis(shape, num_control_points), nonlinear_weights, affine_weights)

    # Above the cache cap the full basis would dominate peak memory, so evaluate pixel blocks into the final grid.
    pixel_bytes = (len(control_points) + _TPS_AFFINE_COLUMNS) * np.dtype(np.float32).itemsize
    block_pixels = max(_TPS_BLOCK_MIN_PIXELS, _TPS_GRID_BASIS_MAX_BYTES // pixel_bytes)
    block_pixels -= block_pixels % _TPS_BLOCK_PIXEL_MULTIPLE
    pixel_count = height * width
    transformed = np.empty((pixel_count, 2), dtype=np.float32)
    for first_pixel in range(0, pixel_count, block_pixels):
        last_pixel = min(first_pixel + block_pixels, pixel_count)
        block_basis = _tps_basis(_tps_grid_points(shape, first_pixel, last_pixel), control_points)
        transformed[first_pixel:last_pixel] = _apply_tps_basis(block_basis, nonlinear_weights, affine_weights)
    return transformed


def get_camera_matrix_distortion_maps(
    image_shape: tuple[int, int],
    k: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (map_x, map_y) from camera matrix model. image_shape, k.
    For OpticalDistortion. cv2.initUndistortRectifyMap style.

    Args:
        image_shape (tuple[int, int]): Image shape (height, width)
        k (float): Distortion coefficient

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple of (map_x, map_y) distortion maps

    """
    height, width = image_shape[:2]

    center_x, center_y = width / 2, height / 2

    camera_matrix = np.array(
        [[width, 0, center_x], [0, height, center_y], [0, 0, 1]],
        dtype=np.float32,
    )
    distortion = np.array([k, k, 0, 0, 0], dtype=np.float32)
    empty_matrix = np.empty((0,), dtype=np.float32)
    map_x, map_y = cv2.initUndistortRectifyMap(
        camera_matrix,
        distortion,
        None,
        empty_matrix,
        (width, height),
        cv2.CV_32FC1,
    )
    return cast("np.ndarray", map_x), cast("np.ndarray", map_y)


def get_fisheye_distortion_maps(
    image_shape: tuple[int, int],
    k: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (map_x, map_y) distortion maps from fisheye model. image_shape, k.
    Radial distortion r*(1+k*r_norm^2). For OpticalDistortion fisheye.

    Args:
        image_shape (tuple[int, int]): Image shape (height, width)
        k (float): Distortion coefficient

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple of (map_x, map_y) distortion maps

    """
    height, width = image_shape[:2]

    center_x, center_y = width / 2, height / 2
    x = np.arange(width, dtype=np.float32)[np.newaxis, :] - center_x
    y = np.arange(height, dtype=np.float32)[:, np.newaxis] - center_y

    max_radius_squared = max(center_x, width - center_x) ** 2 + max(center_y, height - center_y) ** 2
    distortion_scale = x * x + y * y
    distortion_scale *= np.float32(k / max_radius_squared)
    distortion_scale += 1

    map_x = x * distortion_scale + center_x
    map_y = y * distortion_scale + center_y

    return map_x, map_y


def fisheye_inverse_is_monotone(image_shape: tuple[int, int], distortion: float) -> bool:
    """Check that the radial map is increasing through the farthest frame corner."""
    height, width = image_shape
    return -3 * distortion * ((width + 1) ** 2 + (height + 1) ** 2) < width**2 + height**2


def _invert_fisheye_coordinates(
    points: np.ndarray,
    image_shape: tuple[int, int],
    distortion: float,
    *,
    edge_coordinates: bool = False,
) -> np.ndarray:
    height, width = image_shape
    origin_shift = 0.5 if edge_coordinates else 0.0
    center = np.array((width / 2 + origin_shift, height / 2 + origin_shift), dtype=np.float64)
    offsets = points - center
    diagonal = hypot(width, height)
    radius = np.hypot(offsets[..., 0], offsets[..., 1]) / (diagonal / 2)
    # Solve t + distortion * t**3 = radius on the branch that contains the image center.
    root = sqrt(3 * abs(distortion))
    if distortion > 0:
        output_radius = 2 / root * np.sinh(np.arcsinh(1.5 * root * radius) / 3)
    else:
        frame_radius = hypot(width + 1, height + 1) / diagonal
        boundary = frame_radius * (1 + distortion * frame_radius**2)
        bounded_radius = np.minimum(radius, boundary)
        argument = np.minimum(1.5 * root * bounded_radius, 1)
        output_radius = 2 / root * np.sin(np.arcsin(argument) / 3)
        # This continuation lies beyond the output corners. It lets us clip crossing box edges.
        output_radius += np.maximum(radius - boundary, 0) / (1 + 3 * distortion)

    scale = np.divide(output_radius, radius, out=np.ones_like(radius), where=radius > 0)
    return center + offsets * scale[..., None]


def remap_fisheye_keypoints(
    keypoints: np.ndarray,
    image_shape: tuple[int, int],
    distortion: float,
) -> np.ndarray:
    """Invert the full-resolution radial map at keypoint coordinates."""
    if not len(keypoints) or distortion == 0:
        return keypoints

    coords = _invert_fisheye_coordinates(keypoints[:, :2], image_shape, distortion)
    result = keypoints.copy()
    result[:, :2] = coords
    return result


def _clip_polygon_to_frame(polygon: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    for axis, limit, lower in ((0, 0, True), (0, width, False), (1, 0, True), (1, height, False)):
        coords = polygon[:, axis]
        inside = coords >= limit if lower else coords <= limit
        if inside.all():
            continue
        if not inside.any():
            return polygon[:0]

        crossing = inside != np.roll(inside, 1)
        crossings = np.flatnonzero(crossing)
        previous = polygon[crossings - 1]
        delta = polygon[crossings] - previous
        intersections = previous + delta * ((limit - previous[:, axis]) / delta[:, axis])[:, None]
        intersections[:, axis] = limit
        # Insert crossings before the current vertex and keep all inside vertices in order.
        counts = np.cumsum(inside.astype(np.intp) + crossing)
        clipped = np.empty((counts[-1], 2), dtype=polygon.dtype)
        clipped[counts[inside] - 1] = polygon[inside]
        clipped[counts[crossings] - 1 - inside[crossings]] = intersections
        polygon = clipped
    return polygon


def _sample_polygon_edges(polygon: np.ndarray) -> np.ndarray:
    steps = np.arange(16, dtype=np.float64) / 16
    edges = np.roll(polygon, -1, axis=0) - polygon
    return (polygon[:, None, :] + edges[:, None, :] * steps[:, None]).reshape(-1, 2)


def _fisheye_box_outline(
    corners: np.ndarray,
    image_shape: tuple[int, int],
    distortion: float,
) -> np.ndarray:
    source = _clip_polygon_to_frame(corners, image_shape)
    if len(source) < 3:
        return source
    return _invert_fisheye_coordinates(_sample_polygon_edges(source), image_shape, distortion, edge_coordinates=True)


def _visible_fisheye_outline(
    outline: np.ndarray,
    image_shape: tuple[int, int],
    min_visibility: float,
) -> np.ndarray:
    visible = _clip_polygon_to_frame(outline, image_shape)
    if len(visible) < 3:
        return visible[:0]
    visible_area = cv2.contourArea(visible.astype(np.float32))
    if visible_area <= 0:
        return visible[:0]
    if min_visibility > 0 and visible is not outline:
        full_area = cv2.contourArea(outline.astype(np.float32))
        if visible_area < min_visibility * full_area:
            return visible[:0]
    return visible


def _fit_fisheye_boxes(
    outlines: list[np.ndarray],
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    if bbox_type == "hbb":
        return np.array([(*outline.min(axis=0), *outline.max(axis=0)) for outline in outlines])

    # Repeated vertices let the shared fitter handle contours with different numbers of points.
    length = max(map(len, outlines))
    polygons = np.empty((len(outlines), length, 2), dtype=np.float32)
    for index, outline in enumerate(outlines):
        vertices = len(outline)
        polygons[index, :vertices] = outline
        polygons[index, vertices:] = outline[-1]
    return polygons_to_obb(polygons)


def remap_fisheye_bboxes(
    bboxes: np.ndarray,
    image_shape: tuple[int, int],
    distortion: float,
    bbox_type: Literal["hbb", "obb"],
    min_visibility: float = 0.0,
) -> np.ndarray:
    """Fit boxes to their visible, transformed outlines without rasterizing them."""
    if not len(bboxes) or distortion == 0:
        return bboxes

    pixels = denormalize_bboxes(bboxes, image_shape)
    corners = pixels[:, np.array([[0, 1], [2, 1], [2, 3], [0, 3]])] if bbox_type == "hbb" else obb_to_polygons(pixels)
    visible_indices = []
    outlines = []
    for index, polygon in enumerate(corners):
        outline = _fisheye_box_outline(polygon, image_shape, distortion)
        visible = _visible_fisheye_outline(outline, image_shape, min_visibility)
        if len(visible):
            visible_indices.append(index)
            outlines.append(visible)

    if not outlines:
        return bboxes[:0]
    fitted = _fit_fisheye_boxes(outlines, bbox_type)
    coordinates = normalize_bboxes(fitted, image_shape)
    return np.column_stack((coordinates, bboxes[visible_indices, fitted.shape[1] :]))


def generate_control_points(num_control_points: int) -> np.ndarray:
    """Generate control points for TPS in unit square. num_control_points per side;
    special case 2 -> 4 corners + center. Returns (N, 2). For ThinPlateSpline.

    Args:
        num_control_points (int): Number of control points per side

    Returns:
        np.ndarray: Control points with shape (N, 2)

    """
    if num_control_points == 2:
        # Generate 4 corners + center point similar to Kornia
        return np.array(
            [
                [0, 0],  # top-left
                [0, 1],  # bottom-left
                [1, 0],  # top-right
                [1, 1],  # bottom-right
                [0.5, 0.5],  # center
            ],
            dtype=np.float32,
        )

        # Generate regular grid
    x = np.linspace(0, 1, num_control_points, dtype=np.float32)
    y = np.linspace(0, 1, num_control_points, dtype=np.float32)
    return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)


__all__ = [
    "compute_tps_weights",
    "create_elastic_maps",
    "create_piecewise_affine_maps",
    "evaluate_control_grid",
    "expand_control_grid",
    "generate_control_points",
    "generate_distorted_grid_polygons",
    "generate_inverse_distortion_map",
    "get_camera_matrix_distortion_maps",
    "get_fisheye_distortion_maps",
    "remap_elastic_keypoints",
    "sample_elastic_control_coefficients",
    "tps_transform",
    "upscale_distortion_maps",
]
