"""Keypoint geometric functional helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

from albucore import sqrt as albucore_sqrt

from ._functional_distortion import (
    generate_inverse_distortion_map,
)
from ._functional_grid import GridElasticGeometry, prepare_grid_elastic_geometry
from ._functional_images import (
    C4_GROUP_ELEMENT_TO_K,
    PAIR,
    ROT90_180_FACTOR,
    ROT90_270_FACTOR,
    apply_affine_to_points,
    calculate_affine_transform_padding,
    get_pad_grid_dimensions,
    is_identity_matrix,
    rotation2d_matrix_to_euler_angles,
)
from ._functional_shared import (
    NUM_MULTI_CHANNEL_DIMENSIONS,
    TILED_BORDER_MODES,
    angle_2pi_range,
    border_tile_period,
    cv2,
    handle_empty_array,
    mark_border_copy_ids,
    np,
    remap,
    warn,
)

CV2_DISTANCE_MAP_MAX_KEYPOINTS = 32
# Reserve one bit of headroom for adding signed border offsets to integer pixel positions.
_KEYPOINT_INT64_LIMIT = 2**62


@handle_empty_array("keypoints")
@angle_2pi_range
def keypoints_rot90(
    keypoints: np.ndarray,
    group_element: Literal["e", "r90", "r180", "r270"],
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Rotate keypoints by 90° CCW a specified number of times. group_element: e,
    r90, r180, r270. Updates x, y, angle; image_shape for pixel coords.

    Args:
        keypoints (np.ndarray): An array of keypoints with shape (N, 4+) in the format (x, y, angle, scale, ...).
        group_element (Literal['e', 'r90', 'r180', 'r270']): C4 group element to apply.
        image_shape (tuple[int, int]): The shape of the image (height, width).

    Returns:
        np.ndarray: The rotated keypoints with the same shape as the input.

    """
    rot90_count = C4_GROUP_ELEMENT_TO_K[group_element]
    if rot90_count == 0:
        return keypoints

    height, width = image_shape[:2]
    rotated_keypoints = keypoints.astype(np.float32, order="C")

    x, y, angle = keypoints[:, 0], keypoints[:, 1], keypoints[:, 3]

    if rot90_count == 1:
        rotated_keypoints[:, 0] = y
        rotated_keypoints[:, 1] = width - 1 - x
        rotated_keypoints[:, 3] = angle + np.pi / 2
    elif rot90_count == ROT90_180_FACTOR:
        rotated_keypoints[:, 0] = width - 1 - x
        rotated_keypoints[:, 1] = height - 1 - y
        rotated_keypoints[:, 3] = angle - np.pi
    elif rot90_count == ROT90_270_FACTOR:
        rotated_keypoints[:, 0] = height - 1 - y
        rotated_keypoints[:, 1] = x
        rotated_keypoints[:, 3] = angle - np.pi / 2

    return rotated_keypoints


@handle_empty_array("keypoints")
def keypoints_d4(
    keypoints: np.ndarray,
    group_member: Literal["e", "r90", "r180", "r270", "v", "hvt", "h", "t"],
    image_shape: tuple[int, int],
    **params: Any,
) -> np.ndarray:
    """Apply D4 symmetry (rotations and reflections) to keypoints. group_member: e,
    r90, r180, r270, v, hvt, h, t. image_shape for pixel coords.

    This function adjusts a keypoint's coordinates according to the specified `D_4` group transformation,
    which includes rotations and reflections suitable for image processing tasks. These transformations account
    for the dimensions of the image to ensure the keypoint remains within its boundaries.

    Args:
        keypoints (np.ndarray): An array of keypoints with shape (N, 4+) in the format (x, y, angle, scale, ...).
        group_member (Literal['e', 'r90', 'r180', 'r270', 'v', 'hvt', 'h', 't']): A string identifier for
            the `D_4` group transformation to apply.
            Valid values are 'e', 'r90', 'r180', 'r270', 'v', 'hv', 'h', 't'.
        image_shape (tuple[int, int]): The shape of the image.
        params (Any): Not used.

    Returns:
        np.ndarray: The transformed keypoint.

    Raises:
        ValueError: If an invalid group member is specified, indicating that the specified transformation
            does not exist.

    """
    rows, cols = image_shape[:2]
    transformations = {
        "e": lambda x: x,  # Identity transformation
        "r90": lambda x: keypoints_rot90(x, "r90", image_shape),  # Rotate 90 degrees
        "r180": lambda x: keypoints_rot90(x, "r180", image_shape),  # Rotate 180 degrees
        "r270": lambda x: keypoints_rot90(x, "r270", image_shape),  # Rotate 270 degrees
        "v": lambda x: keypoints_vflip(x, rows),  # Vertical flip
        "hvt": lambda x: keypoints_transpose(
            keypoints_rot90(x, "r180", image_shape),
        ),  # Reflect over anti diagonal
        "h": lambda x: keypoints_hflip(x, cols),  # Horizontal flip
        "t": keypoints_transpose,  # Transpose (reflect over main diagonal)
    }
    # Execute the appropriate transformation
    if group_member in transformations:
        return transformations[group_member](keypoints)

    raise ValueError(f"Invalid group member: {group_member}")


@handle_empty_array("keypoints")
def keypoints_scale(
    keypoints: np.ndarray,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    """Scale keypoints in pixel-center coordinates after resize or crop.
    Angle and other extra columns are unchanged.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (num_keypoints, 2+)
        scale_x (float): Scale factor for x coordinates
        scale_y (float): Scale factor for y coordinates

    Returns:
        np.ndarray: Scaled keypoints

    """
    scaled_keypoints = keypoints.astype(np.result_type(keypoints, scale_x, scale_y, 0.5), order="C")
    scaled_keypoints[:, 0] = (keypoints[:, 0] + 0.5) * scale_x - 0.5
    scaled_keypoints[:, 1] = (keypoints[:, 1] + 0.5) * scale_y - 0.5
    # Scale the keypoint scale by the maximum of scale_x and scale_y
    scaled_keypoints[:, 4] = keypoints[:, 4] * max(scale_x, scale_y)
    return scaled_keypoints


@handle_empty_array("keypoints")
@angle_2pi_range
def keypoints_affine(
    keypoints: np.ndarray,
    matrix: np.ndarray,
    image_shape: tuple[int, int],
    scale: dict[str, float],
    border_mode: int,
    copy_id_stride: int = 0,
    visible_window: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Apply affine transformation to keypoints. matrix, image_shape, scale dict,
    border_mode. Updates coordinates, angles, and scales; handles reflection.

    This function transforms keypoints using the given affine transformation matrix.
    It handles reflection padding if necessary, updates coordinates, angles, and scales.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (N, 5+) where N is the number of keypoints.
                                Each keypoint is represented as [x, y, z, angle, scale, ...].
        matrix (np.ndarray): The 3x3 affine transformation matrix.
        image_shape (tuple[int, int]): Shape of the image (height, width).
        scale (dict[str, float]): Dictionary containing scale factors for x and y directions.
                                  Expected keys are 'x' and 'y'.
        border_mode (int): Border mode for handling keypoints near image edges.
                            Use cv2.BORDER_REFLECT_101, cv2.BORDER_REFLECT, etc.
        copy_id_stride (int): Number of bound instances. If non-zero, every border copy is kept and gets its own
            instance ID, so it follows its box. Default is 0.
        visible_window (tuple[int, int, int, int] | None): Part of the output that border copies must fall into,
            as (x_min, y_min, x_max, y_max). Default is `image_shape`.

    Returns:
        np.ndarray: Transformed keypoints array with the same shape as input.

    Notes:
        - Modes in TILED_BORDER_MODES add copies of the keypoints: mirrored for reflect modes, unflipped for wrap.
        - Coordinates (x, y) are transformed using the affine matrix.
        - Angles are adjusted based on the rotation component of the affine transformation.
        - Scales are multiplied by the maximum of x and y scale factors.
        - The @angle_2pi_range decorator ensures angles remain in the [0, 2π] range.

    Examples:
        >>> import cv2
        >>> import numpy as np
        >>> keypoints = np.array([[100, 100, 0, 0, 1]])
        >>> matrix = np.array([[1.5, 0, 10], [0, 1.2, 20], [0, 0, 1]])
        >>> scale = {'x': 1.5, 'y': 1.2}
        >>> transformed_keypoints = keypoints_affine(keypoints, matrix, (480, 640), scale, cv2.BORDER_CONSTANT)
        >>> transformed_keypoints.tolist()
        [[160.0, 140.0, 0.0, 0.0, 1.5]]

    """
    keypoints = keypoints.astype(np.float32, order="C")

    if is_identity_matrix(matrix):
        return keypoints

    grid = None
    if border_mode in TILED_BORDER_MODES:
        left, right, top, bottom = calculate_affine_transform_padding(matrix, image_shape)
        grid = get_pad_grid_dimensions(top, bottom, left, right, border_tile_period(image_shape, border_mode))
    return _apply_keypoint_affine(
        keypoints, matrix, image_shape, scale, border_mode, copy_id_stride, visible_window, grid
    )


def _safe_rotate_keypoint_grid(
    matrix: np.ndarray,
    image_shape: tuple[int, int],
    border_mode: int,
    *,
    bound: bool,
) -> dict[str, tuple[int, int]]:
    """Cover every tile that can contribute a visible point or a surviving bound box."""
    height, width = image_shape[:2]
    period_y, period_x = border_tile_period(image_shape, border_mode)
    # Both SafeRotate matrices fix their frame center and share the same linear part.
    linear = matrix[:2, :2]
    half_size = np.array([width / 2, height / 2])
    if bound:
        # Box padding covers both the output and the transformed input. Compose keeps only surviving tile IDs.
        window = np.maximum(half_size, np.abs(linear) @ half_size)
    else:
        # Search one float32 step farther for copies that round onto the closed pixel boundary.
        window = np.nextafter(half_size.astype(np.float32), np.float32(np.inf))
    radius_x, radius_y = np.abs(np.linalg.inv(linear)) @ window
    # The pixel window is closed. A tile touches it when its center is at most one more half-frame away.
    # Count in keypoint precision so rounding an exact multiple down cannot discard the last tile.
    cols = int(np.float32((radius_x + width / 2) / period_x))
    rows = int(np.float32((radius_y + height / 2) / period_y))
    return {"grid_shape": (2 * rows + 1, 2 * cols + 1), "original_position": (rows, cols)}


def recover_safe_rotate_input(data: np.ndarray, spatial_columns: int) -> np.ndarray | None:
    """Retry only spatial narrowing, before the processor has packed unlabelled keypoints."""
    with np.errstate(over="ignore"):
        coordinates = data[:, :spatial_columns].astype(np.float32)
    finite = np.isfinite(coordinates).all(axis=1)
    if finite.all():
        return None
    warn("SafeRotate dropped keypoints with non-finite coordinates.", UserWarning, stacklevel=3)
    return data[finite]


@handle_empty_array("keypoints")
@angle_2pi_range
def keypoints_safe_rotate(
    keypoints: np.ndarray,
    matrix: np.ndarray,
    image_shape: tuple[int, int],
    scale: dict[str, float],
    border_mode: int,
    copy_id_stride: int,
    visible_window: tuple[int, int, int, int],
    *,
    keep_originals: bool = False,
) -> np.ndarray:
    """Select SafeRotate border copies, then transform their coordinates at pixel centers."""
    source = keypoints
    if keypoints.dtype == np.float32:
        keypoints = keypoints.astype(np.float32, order="C")
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            keypoints = keypoints.astype(np.float32, order="C")
    if not copy_id_stride and not keep_originals:
        # An earlier transform or float32 narrowing may already have overflowed.
        # Drop non-finite rows before the identity fast path so 0-degree calls recover too.
        keypoints = _finite_safe_rotate_keypoints(keypoints)
        if not len(keypoints):
            return keypoints
    if is_identity_matrix(matrix):
        if not copy_id_stride or matrix[0, 1] == 0:
            return keypoints
        # Near zero the box translation can exceed the identity tolerance while the pixel translation does not.
        # Use the half-pixel shift only for this tolerance check, never to round the padding to whole tiles.
        edges = matrix.copy()
        edges[:2, 2] -= (matrix[:2, :2].sum(axis=1) - 1) * 0.5
        if is_identity_matrix(edges):
            return keypoints
    if border_mode not in TILED_BORDER_MODES:
        return _apply_keypoint_affine(keypoints, matrix, image_shape, scale, border_mode, 0, None, None, source)
    grid = _safe_rotate_keypoint_grid(matrix, image_shape, border_mode, bound=bool(copy_id_stride))
    if not copy_id_stride:
        return _safe_rotate_free_keypoints(
            keypoints,
            matrix,
            image_shape,
            scale,
            border_mode,
            visible_window,
            grid["original_position"],
            keep_originals,
        )
    return _apply_keypoint_affine(
        keypoints, matrix, image_shape, scale, border_mode, copy_id_stride, visible_window, grid
    )


def _safe_rotate_axis(
    values: np.ndarray, size: int, period: int, radius: int, *, reflect: bool
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return source positions, signed tile indices and whether the indices were recentered."""
    # One extra tile covers a point just outside a previous crop, in natural tile order.
    low, high = values.min(), values.max()
    excess = max(-0.5 - low, high - (size - 0.5))
    if excess > 0:
        radius += 1
    offsets = np.arange(-radius, radius + 1)[:, None]
    if excess <= period:
        local = np.where(offsets % 2 != 0, size - 1 - values, values) if reflect else values
        positions = local + offsets * period
        # The same column of tile indices applies to every point until we recenter.
        return positions, offsets, False

    # Write a distant input as q * period + a position in [-0.5, period - 0.5].
    # The original radius now suffices, regardless of the distance from the frame.
    whole = np.floor(values + 0.5)
    if low <= -_KEYPOINT_INT64_LIMIT or high >= _KEYPOINT_INT64_LIMIT:
        # A finite position can require a tile index larger than int64.
        quotient, remainder = np.array([divmod(int(value), period) for value in whole], dtype=object).T
    else:
        quotient, remainder = np.divmod(whole.astype(np.int64), period)
    local = remainder.astype(np.float64) + (values - whole)
    indices = offsets - quotient
    if reflect:
        # An ordinary tile shifts by -q, a mirror by +q. Both have the same parity.
        mirrored = indices % 2 != 0
        indices = np.where(mirrored, offsets + quotient, indices)
        local = np.where(mirrored, size - 1 - local, local)
    positions = local + offsets * period
    # When the grid no longer contains tile zero, use the spare outer slot for the original.
    missing = np.abs(quotient) > radius
    positions[-1, missing] = values[missing]
    indices[-1, missing] = 0
    return positions, indices, True


def _finite_safe_rotate_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Exclude unrepresentable originals without losing visible copies or unrelated points."""
    finite = np.isfinite(keypoints[:, :3])
    if finite.all():
        return keypoints
    warn("SafeRotate dropped keypoints with non-finite coordinates.", UserWarning, stacklevel=3)
    return keypoints[finite.all(axis=1)]


def _restore_bound_originals(
    result: np.ndarray, source: np.ndarray, point_index: np.ndarray | None = None
) -> np.ndarray:
    """Keep a mask's original rows and labels even when their new positions do not fit float32."""
    finite = np.isfinite(result[:, :3])
    if not finite.all():
        invalid = ~finite.all(axis=1)
        warn("SafeRotate kept the original positions of unrepresentable bound keypoints.", UserWarning, stacklevel=3)
        result[invalid] = source[invalid if point_index is None else point_index[invalid]]
    return result


def _safe_rotate_free_keypoints(
    keypoints: np.ndarray,
    matrix: np.ndarray,
    image_shape: tuple[int, int],
    scale: dict[str, float],
    border_mode: int,
    visible_window: tuple[int, int, int, int],
    radius: tuple[int, int],
    keep_originals: bool,
) -> np.ndarray:
    """Project free copies in tile order, keeping the original rows even when they land outside the frame."""
    height, width = image_shape[:2]
    period_y, period_x = border_tile_period(image_shape, border_mode)
    reflect = border_mode != cv2.BORDER_WRAP
    # Keep the reflection, tile offset and matrix product in float64 until the final pixel coordinates.
    x, y = keypoints[:, :2].astype(np.float64).T
    invalid = None
    if keep_originals and not (finite := np.isfinite(keypoints[:, :3])).all():
        # Invalid intermediates cannot be recentered. Reserve their original rows but never tile them.
        invalid = ~finite.all(axis=1)
        x[invalid] = y[invalid] = 0
    xs, cols, shifted_x = _safe_rotate_axis(x, width, period_x, radius[1], reflect=reflect)
    ys, rows, shifted_y = _safe_rotate_axis(y, height, period_y, radius[0], reflect=reflect)
    # Anisotropic scaling can overflow a distant original even when the input and its copies are finite.
    with np.errstate(over="ignore", invalid="ignore"):
        u = (matrix[0, 0] * xs + matrix[0, 1] * ys[:, None] + matrix[0, 2]).astype(np.float32)
        v = (matrix[1, 0] * xs + matrix[1, 1] * ys[:, None] + matrix[1, 2]).astype(np.float32)
    left, top, right, bottom = visible_window
    keep = (u >= left - 0.5) & (u <= right - 0.5) & (v >= top - 0.5) & (v <= bottom - 0.5)
    if invalid is not None:
        keep[:, :, invalid] = False
        u[:, :, invalid] = keypoints[invalid, 0]
        v[:, :, invalid] = keypoints[invalid, 1]
    if shifted_x or shifted_y:
        keep |= (rows[:, None] == 0) & (cols == 0)
    else:
        keep[len(ys) // 2, len(xs) // 2] = True
    row_slot, col_slot, point_index = np.nonzero(keep)
    result = keypoints[point_index]
    result[:, 0] = u[row_slot, col_slot, point_index]
    result[:, 1] = v[row_slot, col_slot, point_index]
    tile_row = rows[row_slot, point_index if shifted_y else 0]
    tile_col = cols[col_slot, point_index if shifted_x else 0]
    if reflect:
        horizontal = tile_col % 2 != 0
        vertical = tile_row % 2 != 0
        result[horizontal, 3] = np.pi - result[horizontal, 3]
        result[vertical, 3] *= -1

    result[:, 3] = result[:, 3] + rotation2d_matrix_to_euler_angles(matrix[:2, :2], y_up=False)
    result[:, 4] *= max(scale["x"], scale["y"])
    if keep_originals:
        _restore_bound_originals(result, keypoints, point_index)
    if shifted_x or shifted_y:
        ordered = result[np.lexsort((point_index, tile_col, tile_row))]
        return ordered if keep_originals else _finite_safe_rotate_keypoints(ordered)
    return result


def _apply_keypoint_affine(
    keypoints: np.ndarray,
    matrix: np.ndarray,
    image_shape: tuple[int, int],
    scale: dict[str, float],
    border_mode: int,
    copy_id_stride: int,
    visible_window: tuple[int, int, int, int] | None,
    grid_dimensions: dict[str, tuple[int, int]] | None,
    bound_source: np.ndarray | None = None,
) -> np.ndarray:
    if grid_dimensions is not None:
        keypoints = generate_reflected_keypoints(
            keypoints,
            grid_dimensions,
            image_shape,
            center_in_origin=True,
            border_mode=border_mode,
            copy_id_stride=copy_id_stride,
        )

    xy = keypoints[:, :2]

    # Transform x, y coordinates (same code path as bboxes_affine OBB)
    xy_transformed = apply_affine_to_points(xy, matrix)

    # Calculate angle adjustment (always extract 2x2 rotation; 2x3 affine has rotation in [:2,:2])
    angle_adjustment = rotation2d_matrix_to_euler_angles(matrix[:2, :2], y_up=False)

    # Update angles (now at index 3)
    keypoints[:, 3] = keypoints[:, 3] + angle_adjustment

    # Update scales (now at index 4)
    max_scale = max(scale["x"], scale["y"])
    keypoints[:, 4] *= max_scale

    # Update x, y coordinates and preserve z
    if bound_source is not None:
        # Recover only the projection cast. Angle and scale still follow the caller's NumPy policy.
        with np.errstate(over="ignore"):
            keypoints[:, :2] = xy_transformed
        return _restore_bound_originals(keypoints, bound_source)
    keypoints[:, :2] = xy_transformed

    if grid_dimensions is not None and not copy_id_stride:
        rows, cols = image_shape[:2]
        window = (0, 0, cols, rows) if visible_window is None else visible_window
        return _drop_hidden_border_copies(keypoints, grid_dimensions, window)
    return keypoints


def to_distance_maps(
    keypoints: np.ndarray,
    image_shape: tuple[int, int],
    inverted: bool = False,
) -> np.ndarray:
    """Generate (H,W,N) array of Euclidean distance maps to N keypoints.
    Helper for image-only augmentations that need keypoint info.

    Args:
        keypoints (np.ndarray): A numpy array of shape (N, 2+) where N is the number of keypoints.
                   Each row represents a keypoint's (x, y) coordinates.
        image_shape (tuple[int, int]): Shape of the image (height, width)
        inverted (bool): If `True`, inverted distance maps are returned where each
            distance value d is replaced by `d/(d+1)`, i.e. the distance
            maps have values in the range `(0.0, 1.0]` with `1.0` denoting
            exactly the position of the respective keypoint.

    Returns:
        np.ndarray: A float32 array of shape (H, W, N) containing `N` distance maps for `N`
            keypoints. Each location `(y, x, n)` in the array denotes the
            euclidean distance at `(y, x)` to the `n`-th keypoint.
            If `inverted` is `True`, the distance `d` is replaced
            by `d/(d+1)`. The height and width of the array match the
            height and width in `image_shape`.

    """
    height, width = image_shape[:2]
    if len(keypoints) == 0:
        return np.zeros((height, width, 0), dtype=np.float32)

    keypoints_array = np.asarray(keypoints, dtype=np.float32)
    if len(keypoints_array) > CV2_DISTANCE_MAP_MAX_KEYPOINTS:
        x_distances = np.arange(width, dtype=np.float32)[np.newaxis, :, np.newaxis] - keypoints_array[:, 0]
        y_distances = np.arange(height, dtype=np.float32)[:, np.newaxis, np.newaxis] - keypoints_array[:, 1]
        np.square(x_distances, out=x_distances)
        np.square(y_distances, out=y_distances)
        distances = np.add(x_distances, y_distances, dtype=np.float32)
        distances = albucore_sqrt(distances, out=distances)

        if inverted:
            np.add(distances, 1, out=distances)
            np.reciprocal(distances, out=distances)
        return distances

    yy, xx = np.mgrid[:height, :width]
    xx = xx.astype(np.float32)
    yy = yy.astype(np.float32)

    # Compute distances for all keypoints with OpenCV's fused sqrt(dx^2 + dy^2).
    distances = np.empty((height, width, len(keypoints_array)), dtype=np.float32)
    dx = np.empty((height, width), dtype=np.float32)
    dy = np.empty_like(dx)
    magnitude = np.empty_like(dx)
    subtract = cast("Any", cv2.subtract)
    for keypoint_idx, (x, y, *_) in enumerate(keypoints_array):
        subtract(xx, float(x), dst=dx)
        subtract(yy, float(y), dst=dy)
        cv2.magnitude(dx, dy, magnitude)
        distances[..., keypoint_idx] = magnitude

    if inverted:
        np.add(distances, 1, out=distances)
        np.reciprocal(distances, out=distances)
    return distances


def validate_if_not_found_coords(
    if_not_found_coords: Sequence[int] | dict[str, Any] | None,
) -> tuple[bool, float, float]:
    """Validate and process if_not_found_coords parameter for keypoint transforms.
    Returns (fill_value, replace_mask). Raises on invalid input.
    """
    if if_not_found_coords is None:
        return True, -1, -1
    if isinstance(if_not_found_coords, (tuple, list)):
        if len(if_not_found_coords) != PAIR:
            msg = "Expected tuple/list 'if_not_found_coords' to contain exactly two entries."
            raise ValueError(msg)
        return False, if_not_found_coords[0], if_not_found_coords[1]
    if isinstance(if_not_found_coords, dict):
        return False, if_not_found_coords["x"], if_not_found_coords["y"]

    msg = "Expected if_not_found_coords to be None, tuple, list, or dict."
    raise ValueError(msg)


def from_distance_maps(
    distance_maps: np.ndarray,
    inverted: bool,
    if_not_found_coords: Sequence[int] | dict[str, Any] | None = None,
    threshold: float | None = None,
) -> np.ndarray:
    """Convert distance maps (H, W, N) back to keypoint coordinates. Finds peaks;
    inverted=False: min distance = keypoint. Inverse of to_distance_maps.

    This function is the inverse of `to_distance_maps`. It takes distance maps generated for a set of keypoints
    and reconstructs the original keypoint coordinates. The function supports both regular and inverted distance maps,
    and can handle cases where keypoints are not found or fall outside a specified threshold.

    Args:
        distance_maps (np.ndarray): A 3D numpy array of shape (height, width, nb_keypoints) containing
            distance maps for each keypoint. Each channel represents the distance map for one keypoint.
        inverted (bool): If True, treats the distance maps as inverted (where higher values indicate
            closer proximity to keypoints). If False, treats them as regular distance maps (where lower
            values indicate closer proximity).
        if_not_found_coords (Sequence[int] | dict[str, Any] | None, optional): Coordinates to use for
            keypoints that are not found or fall outside the threshold. Can be:
            - None: Drop keypoints that are not found.
            - Sequence of two integers: Use these as (x, y) coordinates for not found keypoints.
            - Dict with 'x' and 'y' keys: Use these values for not found keypoints.
            Defaults to None.
        threshold (float | None, optional): A threshold value to determine valid keypoints. For inverted
            maps, values >= threshold are considered valid. For regular maps, values <= threshold are
            considered valid. If None, all keypoints are considered valid. Defaults to None.

    Returns:
        np.ndarray: A 2D numpy array of shape (nb_keypoints, 2) containing the (x, y) coordinates
        of the reconstructed keypoints. If `drop_if_not_found` is True (derived from if_not_found_coords),
        the output may have fewer rows than input keypoints.

    Raises:
        ValueError: If the input `distance_maps` is not a 3D array.

    Notes:
        - The function uses vectorized operations for improved performance, especially with large numbers of keypoints.
        - When `threshold` is None, all keypoints are considered valid, and `if_not_found_coords` is not used.
        - The function assumes that the input distance maps are properly normalized and scaled according to the
          original image dimensions.

    Examples:
        >>> distance_maps = np.random.rand(100, 100, 3)  # 3 keypoints
        >>> inverted = True
        >>> if_not_found_coords = [0, 0]
        >>> threshold = 0.5
        >>> keypoints = from_distance_maps(distance_maps, inverted, if_not_found_coords, threshold)
        >>> print(keypoints.shape)
        (3, 2)

    """
    if distance_maps.ndim != NUM_MULTI_CHANNEL_DIMENSIONS:
        msg = f"Expected three-dimensional input, got {distance_maps.ndim} dimensions and shape {distance_maps.shape}."
        raise ValueError(msg)
    height, width, nb_keypoints = distance_maps.shape

    drop_if_not_found, if_not_found_x, if_not_found_y = validate_if_not_found_coords(
        if_not_found_coords,
    )

    # Find the indices of max/min values for all keypoints at once
    if inverted:
        hitidx_flat = np.argmax(
            distance_maps.reshape(height * width, nb_keypoints),
            axis=0,
        )
    else:
        hitidx_flat = np.argmin(
            distance_maps.reshape(height * width, nb_keypoints),
            axis=0,
        )

    hitidx_y, hitidx_x = np.unravel_index(hitidx_flat, (height, width))

    keypoints = np.column_stack((hitidx_x, hitidx_y)).astype(float)

    if threshold is not None:
        if inverted:
            valid_mask = distance_maps[hitidx_y, hitidx_x, np.arange(nb_keypoints)] >= threshold
        else:
            valid_mask = distance_maps[hitidx_y, hitidx_x, np.arange(nb_keypoints)] <= threshold

        if not drop_if_not_found:
            # Replace invalid keypoints with if_not_found_coords
            keypoints[~valid_mask] = [if_not_found_x, if_not_found_y]
        else:
            # Keep only valid keypoints
            return keypoints[valid_mask]

    return keypoints


@handle_empty_array("keypoints")
@angle_2pi_range
def keypoints_vflip(keypoints: np.ndarray, rows: int) -> np.ndarray:
    """Flip keypoints vertically. image_shape for pixel coords; y -> height-1-y.
    Negates the angle and preserves scale.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (num_keypoints, 2+)
        rows (int): Number of rows in the image

    Returns:
        np.ndarray: Vertically flipped keypoints

    """
    flipped_keypoints = keypoints.astype(np.float32, order="C")

    # Flip y-coordinates
    flipped_keypoints[:, 1] = (rows - 1) - keypoints[:, 1]

    # Negate angles
    flipped_keypoints[:, 3] = -keypoints[:, 3]

    return flipped_keypoints


@handle_empty_array("keypoints")
@angle_2pi_range
def keypoints_hflip(keypoints: np.ndarray, cols: int) -> np.ndarray:
    """Flip keypoints horizontally. image_shape for pixel coords; x -> width-1-x.
    Reflects the angle about the vertical axis and preserves scale.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (num_keypoints, 2+)
        cols (int): Number of columns in the image

    Returns:
        np.ndarray: Horizontally flipped keypoints

    """
    flipped_keypoints = keypoints.astype(np.float32, order="C")

    # Flip x-coordinates
    flipped_keypoints[:, 0] = (cols - 1) - keypoints[:, 0]

    # Adjust angles
    flipped_keypoints[:, 3] = np.pi - keypoints[:, 3]

    return flipped_keypoints


@handle_empty_array("keypoints")
@angle_2pi_range
def keypoints_transpose(keypoints: np.ndarray) -> np.ndarray:
    """Transpose keypoints along the main diagonal. Swap x, y; image_shape for
    pixel coords. Angle updated. For Transpose transform.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (num_keypoints, 2+)

    Returns:
        np.ndarray: Transposed keypoints

    """
    transposed_keypoints = keypoints.copy()

    # Swap x and y coordinates
    transposed_keypoints[:, [0, 1]] = keypoints[:, [1, 0]]

    # Transposing maps right (0) to down (270°) under the counterclockwise angle convention.
    transposed_keypoints[:, 3] = 3 * np.pi / 2 - keypoints[:, 3]

    return transposed_keypoints


def _refine_remapped_keypoints(
    estimates: np.ndarray,
    sources: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    iterations: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve map(p) = source by Newton steps on the bilinearly interpolated maps, starting at the estimates.

    A point keeps the position with the smallest residual, so a fold or a source that no output pixel
    samples never ends up further from its source than the estimate. Also returns that residual per point.
    """
    height, width = map_x.shape[:2]
    if height < 2 or width < 2:
        return estimates, np.zeros(len(estimates))
    maps = (map_x.ravel(), map_y.ravel())
    corners = np.array((0, 1, width, width + 1))[:, None]
    # Keypoints are valid up to half a pixel outside the pixel centers; edge cells extrapolate there.
    limit = np.array((width - 0.5, height - 0.5), dtype=np.float64)
    points = np.minimum(np.maximum(estimates, -0.5), limit)
    best = estimates.copy()
    best_error = np.full(len(points), np.inf)
    targets = (sources[:, 0].astype(np.float64), sources[:, 1].astype(np.float64))
    active = np.arange(len(points))

    for step in range(iterations + 1):
        current = points[active]
        cell = np.minimum(current.astype(np.intp), (width - 2, height - 2))
        fx, fy = (current - cell).T
        index = cell[:, 1] * width + cell[:, 0] + corners
        residual, gradient = [], []
        for coordinate_map, target in zip(maps, targets, strict=True):
            top_left, top_right, bottom_left, bottom_right = coordinate_map.take(index)
            dx_top, dy_left = top_right - top_left, bottom_left - top_left
            twist = bottom_right - bottom_left - dx_top
            residual.append(top_left + fx * dx_top + fy * dy_left + fx * fy * twist - target[active])
            gradient.append((dx_top + fy * twist, dy_left + fx * twist))

        error = np.maximum(np.abs(residual[0]), np.abs(residual[1]))
        better = error < best_error[active]
        best[active[better]], best_error[active[better]] = current[better], error[better]
        unsolved = error >= 1e-3
        if step == iterations or not unsolved.any():
            break

        (a, b), (c, d) = gradient
        determinant = a * d - b * c
        inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=np.abs(determinant) > 1e-6)
        delta = np.array((d * residual[0] - b * residual[1], a * residual[1] - c * residual[0])) * inverse
        active = active[unsolved]
        points[active] = np.minimum(np.maximum(current[unsolved] - delta.T[unsolved], -0.5), limit)

    return best, best_error


@handle_empty_array("keypoints")
def remap_keypoints_via_mask(
    keypoints: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Remap keypoints using mask and cv2.remap. image_shape, mask (displacement);
    samples new (x,y) from map. For distortion transforms with keypoints.
    """
    height, width = image_shape[:2]

    # Create mask where each keypoint has unique index
    kp_mask = np.zeros((height, width), dtype=np.int16)
    for idx, (kp_x, kp_y) in enumerate(keypoints[:, :2].tolist(), start=1):
        if -0.5 <= kp_x <= width - 0.5 and -0.5 <= kp_y <= height - 0.5:
            x = min(max(round(kp_x), 0), width - 1)
            y = min(max(round(kp_y), 0), height - 1)
            # Note: cv2.circle takes (x,y) coordinates
            cv2.circle(kp_mask, (x, y), 1, idx, -1)

    # Remap the mask
    transformed_kp_mask = remap(
        kp_mask[..., np.newaxis],
        map_x.astype(np.float32, copy=False),
        map_y.astype(np.float32, copy=False),
        interpolation=cv2.INTER_NEAREST,
    )[..., 0]

    num_labels = len(keypoints) + 1
    source_count, source_x, source_y = _label_centroid_sums(kp_mask, num_labels)
    target_count, target_x, target_y = _label_centroid_sums(transformed_kp_mask, num_labels)

    labels = np.flatnonzero(target_count[1:]) + 1
    if not labels.size:
        return np.zeros((0, keypoints.shape[1]))

    visible = keypoints[labels - 1]
    new_keypoints = visible.astype(np.float64, order="C")
    # Displacement of the visible disk centroid (clipping and overlap affect both sides alike),
    # applied to the keypoint so identity maps keep subpixel positions.
    for axis, (target_sum, source_sum) in enumerate(((target_x, source_x), (target_y, source_y))):
        new_keypoints[:, axis] = (
            target_sum[labels] / target_count[labels] + visible[:, axis] - source_sum[labels] / source_count[labels]
        )
    new_keypoints[:, :2], _ = _refine_remapped_keypoints(new_keypoints[:, :2], visible[:, :2], map_x, map_y)
    return new_keypoints


def _label_centroid_sums(label_mask: np.ndarray, num_labels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-label pixel count and coordinate sums of a label mask (label 0 is background)."""
    flat = label_mask.ravel()
    # A boolean scan plus divmod is cheaper than the 2D nonzero of a sparse integer mask.
    indices = np.flatnonzero(flat != 0)
    labels = flat[indices]
    rows, cols = np.divmod(indices, label_mask.shape[1])
    count = np.bincount(labels, minlength=num_labels)
    sum_x = np.bincount(labels, weights=cols, minlength=num_labels)
    sum_y = np.bincount(labels, weights=rows, minlength=num_labels)
    return count, sum_x, sum_y


@handle_empty_array("keypoints")
def remap_keypoints(
    keypoints: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Transform keypoints using coordinate mapping (map_x, map_y). Interpolates
    new (x, y) from maps; image_shape for bounds. For remap-based distortions.

    This function applies the inverse of the mapping defined by map_x and map_y
    to keypoint coordinates. The inverse mapping is necessary because the mapping
    functions define how pixels move from the source to the destination image,
    while keypoints need to be transformed from the destination back to the source.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (N, 2+), where
            the first two columns are x and y coordinates.
        map_x (np.ndarray): Map of x-coordinates with shape equal to image_shape.
        map_y (np.ndarray): Map of y-coordinates with shape equal to image_shape.
        image_shape (tuple[int, int]): Shape (height, width) of the original image.

    Returns:
        np.ndarray: Transformed keypoints with the same shape as the input keypoints.
            Returns an empty array if input keypoints is empty.

    """
    height, width = image_shape[:2]

    sources = keypoints[:, :2]
    x_idx = np.clip(np.rint(sources[:, 0]), 0, width - 1).astype(np.intp)
    y_idx = np.clip(np.rint(sources[:, 1]), 0, height - 1).astype(np.intp)
    inv_map_x, inv_map_y = generate_inverse_distortion_map(map_x, map_y, image_shape[:2])
    nearest = np.column_stack([inv_map_x[y_idx, x_idx], inv_map_y[y_idx, x_idx]])
    points, error = _refine_remapped_keypoints(nearest, sources, map_x, map_y)
    points = np.clip(points, 0, (width - 1, height - 1))

    # A source beyond what a border pixel samples has left the image: continue outward so that it is filtered.
    on_border = ((nearest == 0) | (nearest == (width - 1, height - 1))).any(axis=1)
    candidates = np.flatnonzero(on_border & (error > 1e-3))
    outside = _extrapolate_beyond_border(nearest[candidates], sources[candidates], map_x, map_y)
    # A step shorter than a pixel is jitter of the sampling, not a departure.
    left = (np.abs(outside - nearest[candidates]).max(axis=1) >= 1 - 1e-3) & (
        (outside < -0.5) | (outside > (width - 0.5, height - 0.5))
    ).any(axis=1)
    points[candidates[left]] = outside[left]

    return np.column_stack([points, keypoints[:, 2:]])


def _extrapolate_beyond_border(
    border_points: np.ndarray,
    sources: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    span: int = 8,
) -> np.ndarray:
    """Solve map(p) = source by one linear step from border points, without limiting p to the image.

    The slope is taken over `span` pixels inward, so it follows flips and scaling but not per-pixel jitter.
    Points where the maps are flat stay on the border.
    """
    height, width = map_x.shape[:2]
    col, row = border_points.astype(np.intp).T
    step_x = np.where(col < width / 2, 1, -1) * min(span, width - 1)
    step_y = np.where(row < height / 2, 1, -1) * min(span, height - 1)
    value = np.array((map_x[row, col], map_y[row, col]), dtype=np.float64)
    a, c = (np.array((map_x[row, col + step_x], map_y[row, col + step_x])) - value) / np.maximum(np.abs(step_x), 1)
    b, d = (np.array((map_x[row + step_y, col], map_y[row + step_y, col])) - value) / np.maximum(np.abs(step_y), 1)
    a, c = a * np.sign(step_x), c * np.sign(step_x)
    b, d = b * np.sign(step_y), d * np.sign(step_y)

    residual_x, residual_y = sources.T - value
    determinant = a * d - b * c
    inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=np.abs(determinant) > 1e-6)
    delta = np.column_stack([d * residual_x - b * residual_y, a * residual_y - c * residual_x])
    return border_points + delta * inverse[:, None]


@handle_empty_array("keypoints")
def distort_image_keypoints(
    keypoints: np.ndarray,
    generated_mesh: np.ndarray | GridElasticGeometry,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Map keypoints through the transform of their source cell or of its triangle.

    Source rectangles are half-open on the right and bottom. Output coordinates
    are clipped to the image. Angle and extra columns are preserved.

    Args:
        keypoints (np.ndarray): The keypoints to distort.
        generated_mesh (np.ndarray | GridElasticGeometry): The sampled mesh or its prepared geometry.
        image_shape (tuple[int, int]): The shape of the image as (height, width).

    Returns:
        np.ndarray: The distorted keypoints.

    """
    geometry = prepare_grid_elastic_geometry(generated_mesh)
    distorted_keypoints = keypoints.copy()
    height, width = image_shape[:2]

    x, y = keypoints[:, 0], keypoints[:, 1]
    for (x1, y1, x2, y2), (a, b, c), matrix in geometry.keypoint_pieces:
        mask = (x >= x1) & (x < x2) & (y >= y1) & (y < y2) & (a * x + b * y > c)
        cell_keypoints = keypoints[mask]

        if len(cell_keypoints) > 0:
            points_float32 = cell_keypoints[:, :2].astype(np.float32).reshape(-1, 1, 2)
            transformed_points = cv2.perspectiveTransform(
                points_float32,
                matrix,
            ).reshape(-1, 2)

            # Update distorted keypoints
            distorted_keypoints[mask, :2] = transformed_points

    # Clip keypoints to image boundaries
    distorted_keypoints[:, 0] = np.clip(
        distorted_keypoints[:, 0],
        0,
        width - 1,
        out=distorted_keypoints[:, 0],
    )
    distorted_keypoints[:, 1] = np.clip(
        distorted_keypoints[:, 1],
        0,
        height - 1,
        out=distorted_keypoints[:, 1],
    )

    return distorted_keypoints


def _reflect101_pad_extent(pad: int, length: int) -> int:
    """Include the last tile whose closed half-pixel interval can touch this padded side."""
    # The raster grid uses period one on both empty and singleton axes.
    if pad == 0 or length <= 1:
        return pad
    # Adjacent mirrors share their last center. The two closed half-pixel ends add one more pixel.
    return 1 + (pad + 1) // (length - 1)


def _pad_reflect101_free(
    keypoints: np.ndarray,
    image_shape: tuple[int, int],
    pads: tuple[int, int, int, int],
    grid: dict[str, tuple[int, int]] | None,
    window: tuple[int, int, int, int] | None,
    copied: np.ndarray | None,
    crop_origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Select free keypoints in signed tile order without building rejected copies of their payload."""
    height, width = image_shape
    top, bottom, left, right = pads
    xmin, ymin, xmax, ymax = window or (0, 0, left + width + right, top + height + bottom)
    crop_x, crop_y = crop_origin
    dtype = np.result_type(keypoints, np.float32)

    def project(
        values: np.ndarray, length: int, before: int, after: int, start: int
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if not (before or after or start):
            return values[None, :].astype(dtype, copy=False), np.zeros(1, dtype=bool), 0

        origin = _reflect101_pad_extent(before, length)
        tiles = np.arange(-origin, _reflect101_pad_extent(after, length) + 1)
        odd = (tiles & 1).astype(bool)
        # Reflect q - start on odd tiles. Fold the integer crop origin into the offset
        # so that only the final coordinate rounds, even if the origin is inexact in the input dtype.
        offsets = before - start + tiles * max(length - 1, 1) + odd * (length - 1 + 2 * start)
        coords = offsets[:, None] + np.where(odd[:, None], -1.0, 1.0) * values
        return coords.astype(dtype, copy=False), odd, origin

    def in_window(values: np.ndarray, lower: int, upper: int) -> np.ndarray:
        # NumPy can round a Python float bound to the array dtype. Keep the half pixels exact
        # when comparing both the stored projections and the original (possibly float16) rows.
        return (values >= np.float64(lower - 0.5)) & (values <= np.float64(upper - 0.5))

    x, horizontal, col = project(keypoints[:, 0], width, left, right, crop_x)
    y, vertical, row = project(keypoints[:, 1], height, top, bottom, crop_y)
    visible_x = in_window(x, xmin, xmax)
    visible_y = in_window(y, ymin, ymax)

    # A preceding crop supplies eligibility for every tile. In direct padding only the
    # extra tiles require a source-frame check, preserving old off-frame behavior.
    if grid is not None and (len(y), len(x)) != grid["grid_shape"]:
        rows, cols = grid["grid_shape"]
        old_row, old_col = grid["original_position"]
        start_y, start_x = row - old_row, col - old_col
        sx, sy = keypoints[:, 0], keypoints[:, 1]
        inside = in_window(sx, 0, width) & in_window(sy, 0, height)
        visible_y[:start_y] &= inside
        visible_y[start_y + rows :] &= inside
        visible_x[:start_x] &= inside
        visible_x[start_x + cols :] &= inside

    keep = visible_y[:, None, :] & visible_x[None, :, :]
    if copied is not None:
        keep &= copied
    keep[row, col] = True  # The processor alone decides which originals to remove.
    iy, ix, point = np.nonzero(keep)
    result = np.take(keypoints, point, axis=0).astype(dtype, copy=False)
    angles = result[:, 3]
    if left or right or crop_x:
        result[:, 0] = x[ix, point]
    if left or right:
        np.subtract(np.pi, angles, out=angles, where=horizontal[ix])
    if top or bottom or crop_y:
        result[:, 1] = y[iy, point]
    if top or bottom:
        np.negative(angles, out=angles, where=vertical[iy])
    return result


@handle_empty_array("keypoints")
def pad_keypoints(
    keypoints: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    border_mode: int,
    image_shape: tuple[int, int],
    copy_id_stride: int = 0,
    visible_window: tuple[int, int, int, int] | None = None,
    copied: np.ndarray | None = None,
) -> np.ndarray:
    """Pad keypoints by given pad_top, pad_bottom, pad_left, pad_right. border_mode
    and image_shape; reflection or shift. For Pad with keypoints.

    This function pads keypoints by a given amount.
    It handles both reflection and padding.

    Args:
        keypoints (np.ndarray): The keypoints to pad.
        pad_top (int): The amount to pad the top of the keypoints.
        pad_bottom (int): The amount to pad the bottom of the keypoints.
        pad_left (int): The amount to pad the left of the keypoints.
        pad_right (int): The amount to pad the right of the keypoints.
        border_mode (int): The border mode to use.
        image_shape (tuple[int, int]): The shape of the image as (height, width).
        copy_id_stride (int): Number of bound instances. If non-zero, every border copy is kept and gets its own
            instance ID, so it follows its box. Default is 0.
        visible_window (tuple[int, int, int, int] | None): Part of the padded image that border copies must fall into,
            as (x_min, y_min, x_max, y_max). Default is the whole padded image.
        copied (np.ndarray | None): Boolean mask over the input rows; only the rows marked True get border copies.
            Default is every row.

    Returns:
        np.ndarray: The padded keypoints.

    """
    if border_mode not in TILED_BORDER_MODES:
        shift_vector = np.array([pad_left, pad_top, 0])
        return shift_keypoints(keypoints, shift_vector)

    period = border_tile_period(image_shape, border_mode)
    grid_dimensions = get_pad_grid_dimensions(
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        period,
    )

    # Bound copies must follow the raster grid so their IDs still match the corresponding boxes.
    if border_mode == cv2.BORDER_REFLECT_101 and not copy_id_stride:
        pads = (pad_top, pad_bottom, pad_left, pad_right)
        if not any(pads):
            return keypoints.copy()
        height, width = image_shape[:2]
        return _pad_reflect101_free(keypoints, (height, width), pads, grid_dimensions, visible_window, copied)

    keypoints = generate_reflected_keypoints(
        keypoints,
        grid_dimensions,
        image_shape,
        border_mode=border_mode,
        copy_id_stride=copy_id_stride,
    )

    rows, cols = image_shape[:2]

    original_row, original_col = grid_dimensions["original_position"]

    # Subtract the offset based on the number of added grid cells
    keypoints[:, 0] -= original_col * period[1] - pad_left  # x
    keypoints[:, 1] -= original_row * period[0] - pad_top  # y

    if copy_id_stride:  # every copy of a bound keypoint is kept, and follows its box
        window = None
    elif visible_window is None:
        window = (0, 0, pad_left + cols + pad_right, pad_top + rows + pad_bottom)
    else:
        window = visible_window
    return _drop_hidden_border_copies(keypoints, grid_dimensions, window, copied)


def validate_keypoints(
    keypoints: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Drop keypoints outside image bounds. image_shape (H,W). Keeps points with x in
    [-0.5, W - 0.5], y in [-0.5, H - 0.5]. Use after transforms that may move points out of frame.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (N, M) where N is the number of keypoints
                                and M >= 2. The first two columns represent x and y coordinates.
        image_shape (tuple[int, int]): Shape of the image as (height, width).

    Returns:
        np.ndarray: Array of valid keypoints that fall within the image boundaries.

    Note:
        This function only checks the x and y coordinates (first two columns) of the keypoints.
        Any additional columns (e.g., angle, scale) are preserved for valid keypoints.

    """
    rows, cols = image_shape[:2]

    x, y = keypoints[:, 0], keypoints[:, 1]

    valid_indices = (x >= -0.5) & (x <= cols - 0.5) & (y >= -0.5) & (y <= rows - 0.5)

    return keypoints[valid_indices]


def shift_keypoints(keypoints: np.ndarray, shift_vector: np.ndarray) -> np.ndarray:
    """Translate keypoints by shift_vector (dx, dy, dz). Use when mapping keypoints after crop or
    shift. Angle, scale, and other extra columns unchanged.

    This function shifts the keypoints by a given shift vector.
    It only shifts the x, y and z coordinates of the keypoints.

    Args:
        keypoints (np.ndarray): The keypoints to shift.
        shift_vector (np.ndarray): The shift vector to apply to the keypoints.

    Returns:
        np.ndarray: The shifted keypoints.

    """
    shifted_keypoints = keypoints.copy()
    shifted_keypoints[:, :3] += shift_vector[:3]  # Only shift x, y and z
    return shifted_keypoints


def generate_reflected_keypoints(
    keypoints: np.ndarray,
    grid_dims: dict[str, tuple[int, int]],
    image_shape: tuple[int, int],
    center_in_origin: bool = False,
    border_mode: int = cv2.BORDER_REFLECT,
    copy_id_stride: int = 0,
) -> np.ndarray:
    """Generate reflected keypoints for the entire reflection grid. grid_dims,
    image_shape, center_in_origin. For Mosaic/reflection padding with keypoints.

    This function creates a grid of keypoints by reflecting and shifting the original keypoints.
    It handles both centered and non-centered grids based on the `center_in_origin` parameter.

    Args:
        keypoints (np.ndarray): Original keypoints array of shape (N, 4+), where N is the number of keypoints,
                                and each keypoint is represented by at least 4 values (x, y, angle, scale, ...).
        grid_dims (dict[str, tuple[int, int]]): A dictionary containing grid dimensions and original position.
            It should have the following keys:
            - "grid_shape": tuple[int, int] representing (grid_rows, grid_cols)
            - "original_position": tuple[int, int] representing (original_row, original_col)
        image_shape (tuple[int, int]): Shape of the original image as (height, width).
        center_in_origin (bool, optional): If True, center the grid at the origin. Default is False.
        border_mode (int): One of the OpenCV tiled border modes. cv2.BORDER_WRAP tiles unflipped copies, the reflect
            modes mirrored ones, and cv2.BORDER_REFLECT_101 places them one pixel closer than the image size. Default is
            cv2.BORDER_REFLECT.
        copy_id_stride (int, optional): Number of bound instances. If non-zero, the last column holds instance IDs and
            every copy gets its own. Default is 0.

    Returns:
        np.ndarray: Array of reflected and shifted keypoints for the entire grid. The shape is
                    (N * grid_rows * grid_cols, 4+), where N is the number of original keypoints.

    Note:
        - The function handles keypoint flipping and shifting to create a grid of reflected keypoints.
        - It preserves the angle and scale information of the keypoints during transformations.
        - The resulting grid can be either centered at the origin or positioned based on the original grid.

    """
    grid_rows, grid_cols = grid_dims["grid_shape"]
    original_row, original_col = grid_dims["original_position"]
    period_y, period_x = border_tile_period(image_shape, border_mode)
    wrap = border_mode == cv2.BORDER_WRAP
    # Keypoints are pixel centers, so the mirrored pixel of column x is W - 1 - x, not the box edge rule W - x.
    last_center = (image_shape[0] - 1, image_shape[1] - 1)

    # Prepare flipped versions of keypoints
    keypoints_hflipped = flip_keypoints(
        keypoints,
        flip_horizontal=True,
        image_shape=last_center,
    )
    keypoints_vflipped = flip_keypoints(
        keypoints,
        flip_vertical=True,
        image_shape=last_center,
    )
    keypoints_hvflipped = flip_keypoints(
        keypoints,
        flip_horizontal=True,
        flip_vertical=True,
        image_shape=last_center,
    )

    # Shift all versions to the original position
    shift_vector = np.array(
        [original_col * period_x, original_row * period_y, 0, 0, 0],
    )  # Only shift x and y
    keypoints = shift_keypoints(keypoints, shift_vector)
    keypoints_hflipped = shift_keypoints(keypoints_hflipped, shift_vector)
    keypoints_vflipped = shift_keypoints(keypoints_vflipped, shift_vector)
    keypoints_hvflipped = shift_keypoints(keypoints_hvflipped, shift_vector)

    new_keypoints = []

    for grid_row in range(grid_rows):
        for grid_col in range(grid_cols):
            # Determine which version of keypoints to use based on grid position
            if wrap or ((grid_row - original_row) % 2 == 0 and (grid_col - original_col) % 2 == 0):
                current_keypoints = keypoints
            elif (grid_row - original_row) % 2 == 0:
                current_keypoints = keypoints_hflipped
            elif (grid_col - original_col) % 2 == 0:
                current_keypoints = keypoints_vflipped
            else:
                current_keypoints = keypoints_hvflipped

            # Shift to the current grid cell
            cell_shift = np.array(
                [
                    (grid_col - original_col) * period_x,
                    (grid_row - original_row) * period_y,
                    0,
                    0,
                    0,
                ],
            )
            shifted_keypoints = shift_keypoints(current_keypoints, cell_shift)
            mark_border_copy_ids(shifted_keypoints, grid_row - original_row, grid_col - original_col, copy_id_stride)

            new_keypoints.append(shifted_keypoints)

    result = np.vstack(new_keypoints)

    return shift_keypoints(result, -shift_vector) if center_in_origin else result


def _drop_hidden_border_copies(
    keypoints: np.ndarray,
    grid_dims: dict[str, tuple[int, int]],
    visible_window: tuple[int, int, int, int] | None,
    copied: np.ndarray | None = None,
) -> np.ndarray:
    """Remove border copies that fall outside `visible_window` (x_min, y_min, x_max, y_max; None keeps all), and the
    copies of rows that `copied` excludes. Keypoints of the source image are all kept, in input order, so that
    `KeypointParams.remove_invisible` alone decides about them.
    """
    grid_rows, grid_cols = grid_dims["grid_shape"]
    original_row, original_col = grid_dims["original_position"]
    count = len(keypoints) // (grid_rows * grid_cols)
    keep = np.ones(len(keypoints), dtype=bool)
    if visible_window is not None:
        x_min, y_min, x_max, y_max = visible_window
        x, y = keypoints[:, 0], keypoints[:, 1]
        keep = (x >= x_min - 0.5) & (x <= x_max - 0.5) & (y >= y_min - 0.5) & (y <= y_max - 0.5)
    if copied is not None:
        keep &= np.tile(copied, grid_rows * grid_cols)
    start = (original_row * grid_cols + original_col) * count
    keep[start : start + count] = True
    return keypoints[keep]


@handle_empty_array("keypoints")
def flip_keypoints(
    keypoints: np.ndarray,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    image_shape: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Mirror keypoints for reflected border copies: x -> cols - x, y -> rows - y.
    Angles are mirrored like in HorizontalFlip and VerticalFlip.

    Args:
        keypoints (np.ndarray): The keypoints to flip.
        flip_horizontal (bool): Whether to flip horizontally.
        flip_vertical (bool): Whether to flip vertically.
        image_shape (tuple[int, int]): The mirror extent as (rows, cols).

    Returns:
        np.ndarray: The flipped keypoints. Angles are not wrapped to [0, 2π); `Compose` wraps them on output.

    """
    rows, cols = image_shape[:2]
    flipped_keypoints = keypoints.astype(np.result_type(keypoints, np.float32))
    if flip_horizontal:
        flipped_keypoints[:, 0] = cols - flipped_keypoints[:, 0]
        flipped_keypoints[:, 3] = np.pi - flipped_keypoints[:, 3]
    if flip_vertical:
        flipped_keypoints[:, 1] = rows - flipped_keypoints[:, 1]
        flipped_keypoints[:, 3] = -flipped_keypoints[:, 3]
    return flipped_keypoints


def _keypoint_tile_bounds(tiles: np.ndarray, point_dtype: np.dtype) -> np.ndarray:
    """Convert raster slices to half-open intervals in pixel-center coordinates."""
    if not tiles.size or point_dtype.kind in "iu":
        return tiles

    # Shift the cuts, not the points. Adding 0.5 can round a seam's predecessor onto the seam.
    bounds = np.subtract(tiles, 0.5, order="C", dtype=np.result_type(tiles.dtype, point_dtype, np.float32))
    axes = tiles.shape[1] // 2
    limits = tiles[:, axes:].max(axis=0)
    # Close only the last face on each axis. Move starts there too, so empty slices stay empty.
    edges = bounds.reshape(-1, axes)
    np.nextafter(edges, np.inf, out=edges, where=tiles.reshape(-1, axes) == limits)
    return bounds


def _translate_tile_keypoints(
    keypoints: np.ndarray,
    tiles: np.ndarray,
    destinations: list[int] | np.ndarray,
    tile_indices: np.ndarray,
    missing: np.ndarray,
) -> np.ndarray:
    """Apply each source tile's signed displacement, preserving the other columns and unmatched rows."""
    result = keypoints.copy()
    rows: slice | np.ndarray = slice(None)
    if missing.any():
        warn(
            "Some keypoints are not in any tile. They will be returned unchanged. This is unexpected and should be "
            "investigated.",
            RuntimeWarning,
            stacklevel=3,
        )
        if missing.all():
            return result
        rows = ~missing
        tile_indices = tile_indices[rows]

    axes = tiles.shape[1] // 2
    # Use float64 for fractional shifts, including float16 ties. Keep integer centers in their own dtype.
    dtype = np.float64 if keypoints.dtype.kind == "f" else keypoints.dtype
    origins = tiles[:, axes - 1 :: -1].astype(dtype, copy=False)
    offsets = origins[destinations] - origins
    # Gather one column at a time to avoid two dense N-by-axes arrays.
    for axis, displacement in enumerate(offsets.T):
        result[rows, axis] = keypoints[rows, axis] + displacement[tile_indices]
    return result


def swap_tiles_on_keypoints(
    keypoints: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
) -> np.ndarray:
    """Move keypoints with the pixels shuffled by RandomGridShuffle.

    A slice [a, b) owns centers from a - 0.5 up to but excluding b - 0.5. The last nonempty
    slice also owns the outer face. For example, moving columns [4, 8) four pixels left
    takes x = 3.75 to -0.25.

    Args:
        keypoints (np.ndarray): Rows beginning with (x, y). Extra columns are preserved.
        tiles (np.ndarray): Image partition with rows (start_y, start_x, end_y, end_x).
        mapping (list[int]): Destination tile index for each source tile.

    Returns:
        np.ndarray: Translated rows in their original order, shape and dtype.

    Warns:
        RuntimeWarning: Points outside the partition keep their original coordinates.

    """
    if not keypoints.size:
        return keypoints
    if not tiles.size:
        tile_indices = np.full(len(keypoints), -1, dtype=np.intp)
        return _translate_tile_keypoints(keypoints, tiles, mapping, tile_indices, tile_indices < 0)

    kp_x = keypoints[:, 0, None]
    kp_y = keypoints[:, 1, None]
    bounds = _keypoint_tile_bounds(tiles, keypoints.dtype)
    start_y, start_x, end_y, end_x = np.ascontiguousarray(bounds.T)
    in_tile = (kp_y >= start_y) & (kp_y < end_y) & (kp_x >= start_x) & (kp_x < end_x)
    tile_indices = in_tile.argmax(axis=1)
    # An all-false row and a match in the first tile both yield zero. Inspect just that column.
    missing = (tile_indices == 0) & ~in_tile[:, 0]
    return _translate_tile_keypoints(keypoints, tiles, mapping, tile_indices, missing)


__all__ = [
    "distort_image_keypoints",
    "flip_keypoints",
    "from_distance_maps",
    "generate_reflected_keypoints",
    "keypoints_affine",
    "keypoints_d4",
    "keypoints_hflip",
    "keypoints_rot90",
    "keypoints_scale",
    "keypoints_transpose",
    "keypoints_vflip",
    "pad_keypoints",
    "remap_keypoints",
    "remap_keypoints_via_mask",
    "shift_keypoints",
    "swap_tiles_on_keypoints",
    "to_distance_maps",
    "validate_if_not_found_coords",
    "validate_keypoints",
]
