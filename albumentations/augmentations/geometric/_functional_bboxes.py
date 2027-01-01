"""Bounding box geometric functional helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, cast

from numpy.typing import NDArray

from ._functional_grid import (
    GridElasticGeometry,
    compose_perspective_output_scale,
    prepare_grid_elastic_geometry,
    swap_tiles_on_image,
)
from ._functional_images import (
    C4_GROUP_ELEMENT_TO_K,
    ROT90_180_FACTOR,
    ROT90_270_FACTOR,
    apply_affine_to_points,
    calculate_affine_transform_padding,
    distort_image,
    get_pad_grid_dimensions,
    is_identity_matrix,
    morphology,
)
from ._functional_shared import (
    BBOX_OBB_MIN_COLUMNS,
    NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS,
    TILED_BORDER_MODES,
    border_tile_period,
    cv2,
    denormalize_bboxes,
    handle_empty_array,
    mark_border_copy_ids,
    normalize_bboxes,
    np,
    obb_to_polygons,
    polygons_to_obb,
    remap,
)


def _split_polygons_and_extras(bboxes: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    polygons = obb_to_polygons(bboxes)
    extras = bboxes[:, 5:] if bboxes.shape[1] > BBOX_OBB_MIN_COLUMNS else None
    return polygons, extras


def _split_obb_params(
    bboxes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    width = bboxes[:, 2] - bboxes[:, 0]
    height = bboxes[:, 3] - bboxes[:, 1]
    center_x = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
    center_y = (bboxes[:, 1] + bboxes[:, 3]) * 0.5
    angle = bboxes[:, 4]
    extras = bboxes[:, 5:] if bboxes.shape[1] > BBOX_OBB_MIN_COLUMNS else None
    return center_x, center_y, width, height, angle, extras


def _canonicalize_obb_angles(angles: np.ndarray) -> np.ndarray:
    """Normalize OBB width-edge angles to [-90, 90) so symmetry transforms yield a single stable
    representation for each undirected edge in downstream geometry code.
    """
    if angles.min() >= -90.0 and angles.max() < 90.0:
        return angles
    return np.mod(angles + 90.0, 180.0) - 90.0


def _merge_obb_params(
    center_x: np.ndarray,
    center_y: np.ndarray,
    width: np.ndarray,
    height: np.ndarray,
    angle: np.ndarray,
    extras: np.ndarray | None,
) -> np.ndarray:
    x_min = center_x - width * 0.5
    x_max = center_x + width * 0.5
    y_min = center_y - height * 0.5
    y_max = center_y + height * 0.5
    obb = np.stack([x_min, y_min, x_max, y_max, angle], axis=1)
    if extras is not None:
        obb = np.concatenate([obb, extras], axis=1)
    return obb


@handle_empty_array("bboxes")
def resize_bboxes(
    bboxes: np.ndarray,
    image_shape: tuple[int, int],
    output_shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Resize bounding boxes according to image scaling. Params: image_shape,
    output_shape, bbox_type (hbb/obb). Normalized coords; OBB supports non-uniform scale.

    Args:
        bboxes (np.ndarray): Array of bboxes in normalized coords [x_min, y_min, x_max, y_max, (angle), ...]
        image_shape (tuple[int, int]): Original image shape (height, width)
        output_shape (tuple[int, int]): Target image shape (height, width)
        bbox_type (Literal['hbb', 'obb']): Type of bboxes - "hbb" or "obb"

    Returns:
        np.ndarray: Resized bboxes in normalized coordinates.

    """
    if bbox_type == "hbb":
        # HBB is scale-invariant in normalized coords
        return bboxes

    # OBB: check if uniform scaling
    height, width = image_shape[:2]
    output_height, output_width = output_shape[:2]
    scale_x = output_width / width
    scale_y = output_height / height

    if abs(scale_x - scale_y) < 1e-7:
        # Uniform scaling: OBB angle is preserved, coordinates are scale-invariant
        return bboxes

    # Non-uniform scaling: denormalize OBB, convert to polygons, scale, convert back
    bboxes_px = denormalize_bboxes(bboxes, image_shape)
    extras = bboxes_px[:, 5:] if bboxes_px.shape[1] > BBOX_OBB_MIN_COLUMNS else None

    polygons_px = obb_to_polygons(bboxes_px)

    # Scale the polygons
    polygons_px[..., 0] *= scale_x
    polygons_px[..., 1] *= scale_y

    transformed_bboxes_px = polygons_to_obb(polygons_px, extra_fields=extras)

    # Normalize back to [0, 1]
    return normalize_bboxes(transformed_bboxes_px, output_shape)


@handle_empty_array("bboxes")
def bboxes_rot90(
    bboxes: np.ndarray,
    group_element: Literal["e", "r90", "r180", "r270"],
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Rotate bounding boxes by 90° CCW (see np.rot90). group_element: e, r90, r180,
    r270. Supports hbb and obb; OBB center/size/angle updated correctly.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (num_boxes, 4+)
        group_element (Literal['e', 'r90', 'r180', 'r270']): C4 group element to apply.
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB uses center/size/angle update.

    Returns:
        np.ndarray: Rotated bounding boxes

    """
    rot90_count = C4_GROUP_ELEMENT_TO_K[group_element]
    if rot90_count == 0:
        return bboxes

    if bbox_type == "obb":
        center_x, center_y, width, height, angle, extras = _split_obb_params(bboxes)
        if rot90_count == 1:
            new_center_x, new_center_y = center_y, 1 - center_x
        elif rot90_count == ROT90_180_FACTOR:
            new_center_x, new_center_y = 1 - center_x, 1 - center_y
        else:  # rot90_count == ROT90_270_FACTOR
            new_center_x, new_center_y = 1 - center_y, center_x

        if rot90_count % 2 == 1:
            width, height = height, width

        angle = _canonicalize_obb_angles(angle)
        return _merge_obb_params(new_center_x, new_center_y, width, height, angle, extras)

    rotated_bboxes = bboxes.copy()
    x_min, y_min, x_max, y_max = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]

    if rot90_count == 1:
        rotated_bboxes[:, 0] = y_min
        rotated_bboxes[:, 1] = 1 - x_max
        rotated_bboxes[:, 2] = y_max
        rotated_bboxes[:, 3] = 1 - x_min
    elif rot90_count == ROT90_180_FACTOR:
        rotated_bboxes[:, 0] = 1 - x_max
        rotated_bboxes[:, 1] = 1 - y_max
        rotated_bboxes[:, 2] = 1 - x_min
        rotated_bboxes[:, 3] = 1 - y_min
    elif rot90_count == ROT90_270_FACTOR:
        rotated_bboxes[:, 0] = 1 - y_max
        rotated_bboxes[:, 1] = x_min
        rotated_bboxes[:, 2] = 1 - y_min
        rotated_bboxes[:, 3] = x_max

    return rotated_bboxes


@handle_empty_array("bboxes")
def bboxes_d4(
    bboxes: np.ndarray,
    group_member: Literal["e", "r90", "r180", "r270", "v", "hvt", "h", "t"],
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Apply D4 symmetry (rotations and reflections) to bounding boxes. group_member:
    e, r90, r180, r270, v, hvt, h, t. Supports hbb and obb.

    The function transforms a bounding box according to the specified group member from the `D_4` group.
    These transformations include rotations and reflections, specified to work on an image's bounding box given
    its dimensions.

    Args:
        bboxes (np.ndarray): A numpy array of bounding boxes with shape (num_bboxes, 4+).
        Each row represents a bounding box (x_min, y_min, x_max, y_max, ...).
        group_member (Literal['e', 'r90', 'r180', 'r270', 'v', 'hvt', 'h', 't']): A string identifier for the
            `D_4` group transformation to apply.
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB uses center/size/angle update.

    Returns:
        np.ndarray: The transformed bounding box.

    Raises:
        ValueError: If an invalid group member is specified.

    """
    transformations = {
        "e": lambda x: x,  # Identity transformation
        "r90": lambda x: bboxes_rot90(x, "r90", bbox_type=bbox_type),  # Rotate 90 degrees
        "r180": lambda x: bboxes_rot90(x, "r180", bbox_type=bbox_type),  # Rotate 180 degrees
        "r270": lambda x: bboxes_rot90(x, "r270", bbox_type=bbox_type),  # Rotate 270 degrees
        "v": lambda x: bboxes_vflip(x, bbox_type=bbox_type),  # Vertical flip
        "hvt": lambda x: bboxes_transpose(
            bboxes_rot90(x, "r180", bbox_type=bbox_type),
            bbox_type=bbox_type,
        ),  # Reflect over anti-diagonal
        "h": lambda x: bboxes_hflip(x, bbox_type=bbox_type),  # Horizontal flip
        "t": lambda x: bboxes_transpose(x, bbox_type=bbox_type),  # Transpose (reflect over main diagonal)
    }

    # Execute the appropriate transformation
    if group_member in transformations:
        return transformations[group_member](bboxes)

    raise ValueError(f"Invalid group member: {group_member}")


@handle_empty_array("bboxes")
def perspective_bboxes(
    bboxes: np.ndarray,
    image_shape: tuple[int, int],
    matrix: np.ndarray,
    max_width: int,
    max_height: int,
    keep_size: bool,
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Project box corners in pixels and fit normalized boxes in the output frame.

    Args:
        bboxes (np.ndarray): Normalized boxes, with an angle column for OBBs.
        image_shape (tuple[int, int]): The shape of the image (height, width).
        matrix (np.ndarray): The perspective transformation matrix.
        max_width (int): The maximum width of the output image.
        max_height (int): The maximum height of the output image.
        keep_size (bool): If True, maintains the original image size after transformation.
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB path uses polygons.

    Returns:
        np.ndarray: Transformed boxes with refitted OBB angles and unchanged metadata.

    """
    output_shape = (max_height, max_width)
    if keep_size:
        matrix = compose_perspective_output_scale(matrix, output_shape, image_shape[:2])
        output_shape = image_shape[:2]

    if bbox_type == "obb":
        polygons = obb_to_polygons(denormalize_bboxes(bboxes, image_shape))
        extras = bboxes[:, 5:] if bboxes.shape[1] > BBOX_OBB_MIN_COLUMNS else None
        transformed = cast(
            "NDArray[np.float32]",
            cv2.perspectiveTransform(polygons.reshape(-1, 1, 2).astype(np.float32), matrix),
        )
        fitted = polygons_to_obb(transformed.reshape(polygons.shape), extra_fields=extras)
        fitted[:, :4] = normalize_bboxes(fitted[:, :4], output_shape)
        return fitted

    denormalized_coords = denormalize_bboxes(bboxes[:, :4], image_shape)

    x_min, y_min, x_max, y_max = denormalized_coords.T
    points = np.array(
        [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
    ).transpose(2, 0, 1)
    points_reshaped = points.reshape(-1, 1, 2)

    transformed_points = cast(
        "NDArray[np.float32]",
        cv2.perspectiveTransform(points_reshaped.astype(np.float32), matrix),
    )
    transformed_points = transformed_points.reshape(-1, 4, 2)

    new_coords = np.column_stack(
        [
            transformed_points[:, :, 0].min(axis=1),
            transformed_points[:, :, 1].min(axis=1),
            transformed_points[:, :, 0].max(axis=1),
            transformed_points[:, :, 1].max(axis=1),
        ],
    )

    transformed_bboxes = bboxes.copy()
    transformed_bboxes[:, :4] = normalize_bboxes(new_coords, output_shape)

    return transformed_bboxes


@handle_empty_array("bboxes")
def bboxes_affine_largest_box(
    bboxes: np.ndarray,
    matrix: np.ndarray,
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Apply affine to bboxes and return largest enclosing axis-aligned boxes.
    matrix, image_shape, border_mode. For hbb type. Returns (N, 4+).

    This function transforms each corner of every bounding box using the given affine transformation
    matrix, then computes the new bounding boxes that fully enclose the transformed corners.

    Args:
        bboxes (np.ndarray): An array of bounding boxes with shape (N, 4+) where N is the number of
                             bounding boxes. Each row should contain [x_min, y_min, x_max, y_max]
                             followed by any additional attributes (e.g., class labels).
        matrix (np.ndarray): The 3x3 affine transformation matrix to apply.
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB path uses polygon transform.

    Returns:
        np.ndarray: An array of transformed bounding boxes with the same shape as the input.
                    Each row contains [new_x_min, new_y_min, new_x_max, new_y_max] followed by
                    any additional attributes from the input bounding boxes.

    Note:
        - This function assumes that the input bounding boxes are in the format [x_min, y_min, x_max, y_max].
        - The resulting bounding boxes are the smallest axis-aligned boxes that completely
          enclose the transformed original boxes. They may be larger than the minimal possible
          bounding box if the original box becomes rotated.
        - Any additional attributes beyond the first 4 coordinates are preserved unchanged.
        - This method is called "largest box" because it returns the largest axis-aligned box
          that encloses all corners of the transformed bounding box.

    Examples:
        >>> import numpy as np
        >>> bboxes = np.array([[10, 10, 20, 20, 1], [30, 30, 40, 40, 2]])  # Two boxes with class labels
        >>> matrix = np.array([[2, 0, 5], [0, 2, 5], [0, 0, 1]])  # Scale by 2 and translate by (5, 5)
        >>> transformed_bboxes = bboxes_affine_largest_box(bboxes, matrix, "hbb")
        >>> print(transformed_bboxes)
        [[25. 25. 45. 45.  1.]
         [65. 65. 85. 85.  2.]]

    """
    if bbox_type == "obb":
        polygons, extras = _split_polygons_and_extras(bboxes)
        transformed = apply_affine_to_points(polygons.reshape(-1, 2), matrix).reshape(polygons.shape)
        return polygons_to_obb(transformed, extra_fields=extras)

    x_min, y_min, x_max, y_max = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]

    corners = (
        np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]).transpose(2, 0, 1).reshape(-1, 2)
    )

    # Transform all corners at once
    transformed_corners = apply_affine_to_points(corners, matrix).reshape(-1, 4, 2)

    new_x_min = np.min(transformed_corners[:, :, 0], axis=1)
    new_x_max = np.max(transformed_corners[:, :, 0], axis=1)
    new_y_min = np.min(transformed_corners[:, :, 1], axis=1)
    new_y_max = np.max(transformed_corners[:, :, 1], axis=1)

    return np.column_stack([new_x_min, new_y_min, new_x_max, new_y_max, bboxes[:, 4:]])


@handle_empty_array("bboxes")
def bboxes_affine_ellipse(
    bboxes: np.ndarray,
    matrix: np.ndarray,
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Apply affine to bboxes via ellipse approximation (center, axes, angle).
    matrix, image_shape, border_mode. For obb type. Returns (N, 5+).

    This function transforms bounding boxes by approximating each box with an ellipse,
    transforming points along the ellipse's circumference, and then computing the
    new bounding box that encloses the transformed ellipse.

    Args:
        bboxes (np.ndarray): An array of bounding boxes with shape (N, 4+) where N is the number of
                             bounding boxes. Each row should contain [x_min, y_min, x_max, y_max]
                             followed by any additional attributes (e.g., class labels).
        matrix (np.ndarray): The 3x3 affine transformation matrix to apply.
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB path uses polygon transform.

    Returns:
        np.ndarray: An array of transformed bounding boxes with the same shape as the input.
                    Each row contains [new_x_min, new_y_min, new_x_max, new_y_max] followed by
                    any additional attributes from the input bounding boxes.

    Note:
        - This function assumes that the input bounding boxes are in the format [x_min, y_min, x_max, y_max].
        - The ellipse approximation method can provide a tighter bounding box compared to the
          largest box method, especially for rotations.
        - 360 points are used to approximate each ellipse, which provides a good balance between
          accuracy and computational efficiency.
        - Any additional attributes beyond the first 4 coordinates are preserved unchanged.
        - This method may be more suitable for objects that are roughly elliptical in shape.

    """
    if bbox_type == "obb":
        polygons, extras = _split_polygons_and_extras(bboxes)
        transformed = apply_affine_to_points(polygons.reshape(-1, 2), matrix).reshape(polygons.shape)
        return polygons_to_obb(transformed, extra_fields=extras)
    x_min, y_min, x_max, y_max = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
    bbox_width = (x_max - x_min) / 2
    bbox_height = (y_max - y_min) / 2
    center_x = x_min + bbox_width
    center_y = y_min + bbox_height

    angles = np.arange(0, 360, dtype=np.float32)
    cos_angles = np.cos(np.radians(angles))
    sin_angles = np.sin(np.radians(angles))

    # Generate points for all ellipses at once
    x = bbox_width[:, np.newaxis] * sin_angles + center_x[:, np.newaxis]
    y = bbox_height[:, np.newaxis] * cos_angles + center_y[:, np.newaxis]
    points = np.stack([x, y], axis=-1).reshape(-1, 2)

    # Transform all points at once using the helper function
    transformed_points = apply_affine_to_points(points, matrix)

    transformed_points = transformed_points.reshape(len(bboxes), -1, 2)

    new_x_min = np.min(transformed_points[:, :, 0], axis=1)
    new_x_max = np.max(transformed_points[:, :, 0], axis=1)
    new_y_min = np.min(transformed_points[:, :, 1], axis=1)
    new_y_max = np.max(transformed_points[:, :, 1], axis=1)

    return np.column_stack([new_x_min, new_y_min, new_x_max, new_y_max, bboxes[:, 4:]])


@handle_empty_array("bboxes")
def bboxes_affine(
    bboxes: np.ndarray,
    matrix: np.ndarray,
    rotate_method: Literal["largest_box", "ellipse"],
    image_shape: tuple[int, int],
    border_mode: int,
    output_shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
    copy_id_stride: int = 0,
) -> np.ndarray:
    """Apply affine transformation to bounding boxes. matrix, image_shape,
    border_mode. Dispatches to largest-box (hbb) or ellipse (obb).

    For tiled border modes (mirrored cv2.BORDER_REFLECT_101 and cv2.BORDER_REFLECT, unflipped
    cv2.BORDER_WRAP), this function:
    1. Calculates necessary padding to avoid information loss
    2. Applies padding to the bounding boxes
    3. Adjusts the transformation matrix to account for padding
    4. Applies the affine transformation
    5. Validates the transformed bounding boxes

    For other border modes, it directly applies the affine transformation without padding.

    Args:
        bboxes (np.ndarray): Input bounding boxes
        matrix (np.ndarray): Affine transformation matrix
        rotate_method (Literal['largest_box', 'ellipse']): Method for rotating bounding boxes
            ('largest_box' or 'ellipse').
            Only applies to HBB (axis-aligned) bounding boxes. Ignored for OBB.
        image_shape (tuple[int, int]): Shape of the input image
        border_mode (int): OpenCV border mode
        output_shape (tuple[int, int]): Shape of the output image
        bbox_type (Literal['hbb', 'obb']): Bounding box type. OBB uses polygon transformation
            regardless of rotate_method.
        copy_id_stride (int): Number of bound instances, used to give border copies their own IDs. Default is 0.

    Returns:
        np.ndarray: Transformed and normalized bounding boxes

    """
    # Normalized boxes stay valid only on a canvas of the same size.
    if output_shape[:2] == image_shape[:2] and is_identity_matrix(matrix):
        return bboxes

    bboxes = denormalize_bboxes(bboxes, image_shape)

    if border_mode in TILED_BORDER_MODES:
        pad_left, pad_right, pad_top, pad_bottom = calculate_affine_transform_padding(
            matrix,
            image_shape,
        )
        grid_dimensions = get_pad_grid_dimensions(
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            border_tile_period(image_shape, border_mode),
        )
        bboxes = generate_reflected_bboxes(
            bboxes,
            grid_dimensions,
            image_shape,
            center_in_origin=True,
            border_mode=border_mode,
            bbox_type=bbox_type,
            copy_id_stride=copy_id_stride,
        )

    if bbox_type == "obb":
        # polygons → transform → polygons_to_obb (corner-based; pixel coords for accuracy)
        polygons, extras = _split_polygons_and_extras(bboxes)
        polygons = polygons.copy()
        transformed_polygons = apply_affine_to_points(polygons.reshape(-1, 2), matrix).reshape(polygons.shape)
        transformed_bboxes_px = polygons_to_obb(transformed_polygons, extra_fields=extras)
        if border_mode in TILED_BORDER_MODES:
            transformed_bboxes_px = _visible_border_obbs(transformed_bboxes_px, output_shape)
            transformed_bboxes_px[:, :4] = normalize_bboxes(transformed_bboxes_px[:, :4], output_shape)
            return transformed_bboxes_px
        transformed_bboxes_px[:, :4] = normalize_bboxes(transformed_bboxes_px[:, :4], output_shape)
        return validate_bboxes(transformed_bboxes_px, (1, 1))

    if rotate_method == "largest_box":
        transformed_bboxes = bboxes_affine_largest_box(bboxes, matrix, bbox_type=bbox_type)
    elif rotate_method == "ellipse":
        transformed_bboxes = bboxes_affine_ellipse(bboxes, matrix, bbox_type=bbox_type)
    else:
        raise ValueError(f"Method {rotate_method} is not a valid rotation method.")

    # Validate and normalize bboxes
    validated_bboxes = validate_bboxes(transformed_bboxes, output_shape)

    return normalize_bboxes(validated_bboxes, output_shape)


@handle_empty_array("bboxes")
def bboxes_vflip(bboxes: np.ndarray, bbox_type: Literal["hbb", "obb"]) -> np.ndarray:
    """Flip bounding boxes vertically. Normalized coords; y_min, y_max swapped.
    Supports hbb and obb (angle adjusted). For VerticalFlip.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (num_boxes, 4+)
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB uses center/size/angle update.

    Returns:
        np.ndarray: Vertically flipped bounding boxes

    """
    if bbox_type == "obb":
        center_x, center_y, width, height, angle, extras = _split_obb_params(bboxes)
        center_y = 1 - center_y
        angle = _canonicalize_obb_angles(-angle)
        return _merge_obb_params(center_x, center_y, width, height, angle, extras)
    flipped_bboxes = bboxes.copy()
    flipped_bboxes[:, 1] = 1 - bboxes[:, 3]  # new y_min = 1 - y_max
    flipped_bboxes[:, 3] = 1 - bboxes[:, 1]  # new y_max = 1 - y_min

    return flipped_bboxes


@handle_empty_array("bboxes")
def bboxes_hflip(bboxes: np.ndarray, bbox_type: Literal["hbb", "obb"]) -> np.ndarray:
    """Flip bounding boxes horizontally. Normalized coords; x_min, x_max swapped.
    Supports hbb and obb (angle adjusted). For HorizontalFlip.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (num_boxes, 4+)
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB uses center/size/angle update.

    Returns:
        np.ndarray: Horizontally flipped bounding boxes

    """
    if bbox_type == "obb":
        center_x, center_y, width, height, angle, extras = _split_obb_params(bboxes)
        center_x = 1 - center_x
        angle = _canonicalize_obb_angles(-angle)
        return _merge_obb_params(center_x, center_y, width, height, angle, extras)
    flipped_bboxes = bboxes.copy()
    flipped_bboxes[:, 0] = 1 - bboxes[:, 2]  # new x_min = 1 - x_max
    flipped_bboxes[:, 2] = 1 - bboxes[:, 0]  # new x_max = 1 - x_min

    return flipped_bboxes


@handle_empty_array("bboxes")
def bboxes_transpose(bboxes: np.ndarray, bbox_type: Literal["hbb", "obb"]) -> np.ndarray:
    """Transpose bounding boxes along the main diagonal. Swap x and y coords;
    for obb angle updated. Normalized coords. For Transpose transform.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (num_boxes, 4+)
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB uses center/size/angle update.

    Returns:
        np.ndarray: Transposed bounding boxes

    """
    if bbox_type == "obb":
        center_x, center_y, width, height, angle, extras = _split_obb_params(bboxes)
        center_x, center_y = center_y, center_x
        width, height = height, width
        angle = _canonicalize_obb_angles(-angle)
        return _merge_obb_params(center_x, center_y, width, height, angle, extras)
    transposed_bboxes = bboxes.copy()
    transposed_bboxes[:, [0, 1, 2, 3]] = bboxes[:, [1, 0, 3, 2]]

    return transposed_bboxes


def _is_identity_remap(map_x: np.ndarray, map_y: np.ndarray, image_shape: tuple[int, int]) -> bool:
    height, width = image_shape[:2]
    if map_x.shape != (height, width) or map_y.shape != (height, width) or not map_x.size:
        return False
    if any(map_x[y, x] != x or map_y[y, x] != y for y, x in ((0, 0), (height // 2, width // 2))):
        return False
    return bool(
        np.all(map_x == np.arange(width, dtype=np.float32))
        and np.all(map_y == np.arange(height, dtype=np.float32)[:, None]),
    )


@handle_empty_array("bboxes")
def remap_bboxes(
    bboxes: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    image_shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
    *,
    normalized: bool = False,
) -> np.ndarray:
    """Remap box masks with nearest-neighbor sampling, then fit boxes to their support.

    OBB masks use the rotated corners in pixels. Exact identity maps preserve
    OBB coordinates without rasterizing the box.

    Args:
        bboxes (np.ndarray): Bounding boxes array
        map_x (np.ndarray): X displacement map
        map_y (np.ndarray): Y displacement map
        image_shape (tuple[int, int]): Image shape (height, width)
        bbox_type (Literal['hbb', 'obb']): Type of bounding box - "hbb" for axis-aligned or "obb" for oriented
        normalized (bool): Accept and return normalized boxes. Otherwise use pixel coordinates.

    Returns:
        np.ndarray: Remapped bounding boxes.

    """
    if bbox_type == "obb" and _is_identity_remap(map_x, map_y, image_shape):
        return bboxes.copy()

    pixel_boxes = denormalize_bboxes(bboxes, image_shape) if normalized else bboxes
    result = _fit_remapped_boxes(pixel_boxes, map_x, map_y, image_shape, bbox_type)
    return normalize_bboxes(result, image_shape) if normalized else result


def _fit_remapped_boxes(
    bboxes: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    image_shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Remap pixel boxes one at a time, reading only the part of the maps that can sample each box."""
    height, width = image_shape[:2]
    map_height, map_width = map_x.shape[:2]
    map_x = map_x.astype(np.float32, copy=False)
    map_y = map_y.astype(np.float32, copy=False)
    # A fixed-point map names the source pixel of each output pixel; image and mask remaps round ties the same way.
    sources = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2, nninterpolation=True)[0]

    # No output pixel farther than this from a source pixel samples it. A non-finite map gives the whole extent.
    offset_x = np.abs(map_x - np.arange(map_width, dtype=np.float32))
    offset_y = np.abs(map_y - np.arange(map_height, dtype=np.float32)[:, None])
    reach_x = int(np.fmin(offset_x.max(), max(width, map_width))) + 1
    reach_y = int(np.fmin(offset_y.max(), max(height, map_height))) + 1

    if bbox_type == "obb":
        num_coords = 5
        polygons = np.rint(obb_to_polygons(bboxes)).astype(np.int32)
        corners = np.array([cv2.boundingRect(polygon) for polygon in polygons])
        corners[:, 2:] += corners[:, :2] - 1
        rects = np.clip(corners, (0, 0, -1, -1), (width, height, width - 1, height - 1)).tolist()
        plane = np.zeros((height, width, 1), dtype=np.uint8)

        def warp_box(index: int, region: np.ndarray) -> np.ndarray:
            x_min, y_min, x_max, y_max = rects[index]
            cv2.fillConvexPoly(plane, polygons[index], 1)
            # Fixed-point maps carry both axes, so there is no second map.
            warped = remap(plane, region, cast("np.ndarray", None), interpolation=cv2.INTER_NEAREST)
            plane[y_min : y_max + 1, x_min : x_max + 1] = 0
            return warped

    else:
        num_coords = 4
        # Clip half-open edges before converting to inclusive inRange indices. Empty intervals stay empty.
        corners = np.clip(np.rint(bboxes[:, :4]), 0, (width, height, width, height)).astype(int)
        corners[:, 2:] -= 1
        rects = corners.tolist()

        def warp_box(index: int, region: np.ndarray) -> np.ndarray:
            # The box mask is its rectangle, so a pixel is set when its source lies inside.
            x_min, y_min, x_max, y_max = rects[index]
            return cv2.inRange(region, (x_min, y_min), (x_max, y_max))

    fitted = []
    for index, (x_min, y_min, x_max, y_max) in enumerate(rects):
        box = None
        left, top = max(x_min - reach_x, 0), max(y_min - reach_y, 0)
        region = sources[top : y_max + reach_y + 1, left : x_max + reach_x + 1]
        if x_min <= x_max and y_min <= y_max and region.size:
            box = _fit_support(warp_box(index, region), (left, top), bbox_type)
        fitted.append(bboxes[index, :num_coords].tolist() if box is None else box)

    result = np.array(fitted)
    return np.column_stack([result, bboxes[:, num_coords:]]) if bboxes.shape[1] > num_coords else result


def _fit_support(
    support: np.ndarray,
    offset: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
) -> list[float] | None:
    """Fit a box to the nonzero pixels of `support`, whose top-left corner is at `offset`. None when empty."""
    x, y, box_width, box_height = cv2.boundingRect(support)
    if not box_width:
        return None
    if bbox_type == "hbb":
        left, top = offset
        # boundingRect counts occupied pixels, so adding the full extent restores the exclusive edge.
        return [left + x, top + y, left + x + box_width, top + y + box_height]
    points = (cv2.findNonZero(support).reshape(-1, 2) + np.array(offset, dtype=np.int32)).astype(np.float32)
    # boxPoints + polygons_to_obb keeps the angle convention independent of the OpenCV version.
    corners = cv2.boxPoints(cv2.minAreaRect(points)).astype(np.float64)
    return polygons_to_obb(corners.reshape(1, 4, 2))[0].tolist()


@handle_empty_array("bboxes")
def pad_bboxes(
    bboxes: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    border_mode: int,
    image_shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"] = "hbb",
    copy_id_stride: int = 0,
) -> np.ndarray:
    """Pad bounding boxes by a given amount (in normalized or pixel units). Params:
    pad_x, pad_y or pad_amount. Keeps boxes in [0,1] or image bounds.

    This function pads bounding boxes by a given amount.
    It handles both reflection and padding.

    Args:
        bboxes (np.ndarray): The bounding boxes to pad.
        pad_top (int): The amount to pad the top of the bounding boxes.
        pad_bottom (int): The amount to pad the bottom of the bounding boxes.
        pad_left (int): The amount to pad the left of the bounding boxes.
        pad_right (int): The amount to pad the right of the bounding boxes.
        border_mode (int): The border mode to use.
        image_shape (tuple[int, int]): The shape of the image as (height, width).
        bbox_type (Literal["hbb", "obb"]): Oriented boxes need it to mirror their angles. Default is "hbb".
        copy_id_stride (int): Number of bound instances, used to give border copies their own IDs. Default is 0.

    Returns:
        np.ndarray: The padded bounding boxes.

    """
    if border_mode not in TILED_BORDER_MODES:
        shift_vector = np.array([pad_left, pad_top, pad_left, pad_top])
        return shift_bboxes(bboxes, shift_vector)

    period = border_tile_period(image_shape, border_mode)
    grid_dimensions = get_pad_grid_dimensions(
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        period,
    )

    bboxes = generate_reflected_bboxes(
        bboxes,
        grid_dimensions,
        image_shape,
        border_mode=border_mode,
        bbox_type=bbox_type,
        copy_id_stride=copy_id_stride,
    )

    original_row, original_col = grid_dimensions["original_position"]

    image_height, image_width = image_shape[:2]

    # Subtract the offset based on the number of added grid cells
    left_shift = original_col * period[1] - pad_left
    top_shift = original_row * period[0] - pad_top

    shift_vector = np.array([-left_shift, -top_shift, -left_shift, -top_shift])

    bboxes = shift_bboxes(bboxes, shift_vector)

    new_height = pad_top + pad_bottom + image_height
    new_width = pad_left + pad_right + image_width

    if bbox_type == "obb":
        return _visible_border_obbs(bboxes, (new_height, new_width))
    return validate_bboxes(bboxes, (new_height, new_width))


def _visible_border_obbs(bboxes: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Keep pixel-space OBBs of a tiled border whose rotated corners reach into the image. Their unrotated
    rectangles, which `validate_bboxes` looks at, may lie outside it.
    """
    if not len(bboxes):
        return bboxes
    corners = obb_to_polygons(bboxes)
    visible = (corners.max(axis=1) > 0).all(axis=1) & (corners.min(axis=1) < image_shape[1::-1]).all(axis=1)
    return bboxes[visible]


def validate_bboxes(bboxes: np.ndarray, image_shape: Sequence[int]) -> np.ndarray:
    """Validate bounding boxes and remove invalid ones. Checks format, bounds;
    can remove empty or out-of-image boxes. Returns valid bboxes and mask.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (n, 4) where each row is [x_min, y_min, x_max, y_max].
        image_shape (Sequence[int]): Shape of the image as (height, width).

    Returns:
        np.ndarray: Array of valid bounding boxes, potentially with fewer boxes than the input.

    Examples:
        >>> bboxes = np.array([[10, 20, 30, 40], [-10, -10, 5, 5], [100, 100, 120, 120]])
        >>> valid_bboxes = validate_bboxes(bboxes, (100, 100))
        >>> print(valid_bboxes)
        [[10 20 30 40]]

    """
    rows, cols = image_shape[:2]

    x_min, y_min, x_max, y_max = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]

    valid_indices = (x_max > 0) & (y_max > 0) & (x_min < cols) & (y_min < rows)

    return bboxes[valid_indices]


def shift_bboxes(bboxes: np.ndarray, shift_vector: np.ndarray) -> np.ndarray:
    """Shift bounding boxes by a given (dx, dy) vector. Normalized or pixel;
    bbox_type hbb/obb. For crop/shift transforms. Keeps in bounds.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (n, m) where n is the number of bboxes
                             and m >= 4. The first 4 columns are [x_min, y_min, x_max, y_max].
        shift_vector (np.ndarray): Vector to shift the bounding boxes by, with shape (4,) for
                                   [shift_x, shift_y, shift_x, shift_y].

    Returns:
        np.ndarray: Shifted bounding boxes with the same shape as input.

    """
    shifted_bboxes = bboxes.copy()

    # Add the shift vector to the first 4 columns
    shifted_bboxes[:, :4] += shift_vector

    return shifted_bboxes


def generate_reflected_bboxes(
    bboxes: np.ndarray,
    grid_dims: dict[str, tuple[int, int]],
    image_shape: tuple[int, int],
    center_in_origin: bool = False,
    border_mode: int = cv2.BORDER_REFLECT,
    bbox_type: Literal["hbb", "obb"] = "hbb",
    copy_id_stride: int = 0,
) -> np.ndarray:
    """Generate reflected bounding boxes for the entire reflection grid. From
    base bboxes and grid layout; for Mosaic and reflection-based crops.

    Args:
        bboxes (np.ndarray): Original bounding boxes.
        grid_dims (dict[str, tuple[int, int]]): Grid dimensions and original position.
        image_shape (tuple[int, int]): Shape of the original image as (height, width).
        center_in_origin (bool): If True, center the grid at the origin. Default is False.
        border_mode (int): One of the OpenCV tiled border modes. cv2.BORDER_WRAP tiles unflipped copies, the reflect
            modes mirrored ones, and cv2.BORDER_REFLECT_101 places them one pixel closer than the image size. Default is
            cv2.BORDER_REFLECT.
        bbox_type (Literal["hbb", "obb"]): Oriented boxes mirrored once also get a negated angle. Default is "hbb".
        copy_id_stride (int): Number of bound instances. If non-zero, the last column holds instance IDs and every
            copy gets its own. Default is 0.

    Returns:
        np.ndarray: Array of reflected and shifted bounding boxes for the entire grid.

    """
    period_y, period_x = border_tile_period(image_shape, border_mode)
    wrap = border_mode == cv2.BORDER_WRAP
    grid_rows, grid_cols = grid_dims["grid_shape"]
    original_row, original_col = grid_dims["original_position"]

    # Prepare flipped versions of bboxes
    bboxes_hflipped = flip_bboxes(bboxes, flip_horizontal=True, image_shape=image_shape)
    bboxes_vflipped = flip_bboxes(bboxes, flip_vertical=True, image_shape=image_shape)
    bboxes_hvflipped = flip_bboxes(
        bboxes,
        flip_horizontal=True,
        flip_vertical=True,
        image_shape=image_shape,
    )

    if bbox_type == "obb" and len(bboxes):
        for mirrored in (bboxes_hflipped, bboxes_vflipped):
            mirrored[:, 4] = _canonicalize_obb_angles(-mirrored[:, 4])

    # Shift all versions to the original position
    shift_vector = np.array(
        [
            original_col * period_x,
            original_row * period_y,
            original_col * period_x,
            original_row * period_y,
        ],
    )
    bboxes = shift_bboxes(bboxes, shift_vector)
    bboxes_hflipped = shift_bboxes(bboxes_hflipped, shift_vector)
    bboxes_vflipped = shift_bboxes(bboxes_vflipped, shift_vector)
    bboxes_hvflipped = shift_bboxes(bboxes_hvflipped, shift_vector)

    new_bboxes = []

    for grid_row in range(grid_rows):
        for grid_col in range(grid_cols):
            # Determine which version of bboxes to use based on grid position
            if wrap or ((grid_row - original_row) % 2 == 0 and (grid_col - original_col) % 2 == 0):
                current_bboxes = bboxes
            elif (grid_row - original_row) % 2 == 0:
                current_bboxes = bboxes_hflipped
            elif (grid_col - original_col) % 2 == 0:
                current_bboxes = bboxes_vflipped
            else:
                current_bboxes = bboxes_hvflipped

            # Shift to the current grid cell
            cell_shift = np.array(
                [
                    (grid_col - original_col) * period_x,
                    (grid_row - original_row) * period_y,
                    (grid_col - original_col) * period_x,
                    (grid_row - original_row) * period_y,
                ],
            )
            shifted_bboxes = shift_bboxes(current_bboxes, cell_shift)
            mark_border_copy_ids(shifted_bboxes, grid_row - original_row, grid_col - original_col, copy_id_stride)

            new_bboxes.append(shifted_bboxes)

    result = np.vstack(new_bboxes)

    return shift_bboxes(result, -shift_vector) if center_in_origin else result


@handle_empty_array("bboxes")
def flip_bboxes(
    bboxes: np.ndarray,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    image_shape: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Flip bounding boxes horizontally and/or vertically. direction: 'horizontal',
    'vertical', or 'both'. Normalized coords; hbb and obb. For flips.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (n, m) where each row is
            [x_min, y_min, x_max, y_max, ...].
        flip_horizontal (bool): Whether to flip horizontally.
        flip_vertical (bool): Whether to flip vertically.
        image_shape (tuple[int, int]): Shape of the image as (height, width).

    Returns:
        np.ndarray: Flipped bounding boxes.

    """
    rows, cols = image_shape[:2]
    flipped_bboxes = bboxes.copy()
    if flip_horizontal:
        flipped_bboxes[:, [0, 2]] = cols - flipped_bboxes[:, [2, 0]]
    if flip_vertical:
        flipped_bboxes[:, [1, 3]] = rows - flipped_bboxes[:, [3, 1]]
    return flipped_bboxes


def _bounds_of_transformed_boxes(
    bboxes: np.ndarray,
    image_shape: tuple[int, int],
    reach: tuple[int, int],
    transform: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Replace each box with the pixel bounds of its transformed binary mask, or -1 when nothing is left.

    `transform` gets the part of the mask within `reach` (x, y) pixels of the box. All boxes share one mask plane.
    """
    height, width = image_shape[:2]
    reach_x, reach_y = reach
    result = bboxes.copy()
    plane = np.zeros((height, width), dtype=np.uint8)
    rects = np.clip(bboxes[:, :4].astype(int), 0, (width, height, width, height)).tolist()
    for index, (x_min, y_min, x_max, y_max) in enumerate(rects):
        bounds = (-1, -1, -1, -1)
        if x_min < x_max and y_min < y_max:
            left, top = max(x_min - reach_x, 0), max(y_min - reach_y, 0)
            plane[y_min:y_max, x_min:x_max] = 1
            region = plane[top : min(y_max + reach_y, height), left : min(x_max + reach_x, width)]
            x, y, box_width, box_height = cv2.boundingRect(transform(region))
            plane[y_min:y_max, x_min:x_max] = 0
            if box_width:
                bounds = (left + x, top + y, left + x + box_width, top + y + box_height)
        result[index, :4] = bounds
    return result


# Below this count a mask warp per box costs less than one warp of the two coordinate planes.
_MAX_BOXES_WARPED_ALONE = 3


@handle_empty_array("bboxes")
def bbox_distort_image(
    bboxes: np.ndarray,
    generated_mesh: np.ndarray | GridElasticGeometry,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Fit horizontal boxes around their binary masks warped through an elastic grid.

    Up to three boxes warp their own masks. More boxes share one warp of the pixel coordinates, and each selects
    the output pixels sampled from inside it, so the cost of the cells does not grow with the number of boxes.

    Args:
        bboxes (np.ndarray): The bounding boxes to distort.
        generated_mesh (np.ndarray | GridElasticGeometry): The sampled mesh or its prepared geometry.
        image_shape (tuple[int, int]): The shape of the image as (height, width).

    Returns:
        np.ndarray: The distorted bounding boxes, -1 in all four coordinates when nothing is left.

    """
    geometry = prepare_grid_elastic_geometry(generated_mesh)
    height, width = image_shape[:2]
    if len(bboxes) <= _MAX_BOXES_WARPED_ALONE:
        return _bounds_of_transformed_boxes(
            bboxes,
            image_shape,
            (width, height),
            lambda mask: distort_image(mask, geometry, cv2.INTER_NEAREST),
        )

    # One-based pixel coordinates: 0 stays for output pixels that no cell covers.
    coordinates = np.empty((height, width, 2), dtype=np.float32)
    coordinates[..., 0] = np.arange(1, width + 1, dtype=np.float32)
    coordinates[..., 1] = np.arange(1, height + 1, dtype=np.float32)[:, None]
    sources = distort_image(coordinates, geometry, cv2.INTER_NEAREST)
    # No output pixel farther than this from a box samples it.
    offsets = cv2.absdiff(sources, coordinates)
    offsets[sources == 0] = 0
    reach_x, reach_y = (int(cv2.minMaxLoc(offsets[..., axis])[1]) for axis in (0, 1))

    result = bboxes.copy()
    rects = np.clip(bboxes[:, :4].astype(int), 0, (width, height, width, height)).tolist()
    for index, (x_min, y_min, x_max, y_max) in enumerate(rects):
        x = y = box_width = box_height = 0
        if x_min < x_max and y_min < y_max:
            left, top = max(x_min - reach_x, 0), max(y_min - reach_y, 0)
            region = sources[top : y_max + reach_y, left : x_max + reach_x]
            x, y, box_width, box_height = cv2.boundingRect(cv2.inRange(region, (x_min + 1, y_min + 1), (x_max, y_max)))
            x, y = x + left, y + top
        result[index, :4] = (x, y, x + box_width, y + box_height) if box_width else -1
    return result


def is_valid_component(
    component_area: float,
    original_area: float,
    min_area: float | None,
    min_visibility: float | None,
) -> bool:
    """Return True if component meets min_area and min_visibility. component_area,
    original_area; None thresholds pass. For GridShuffle bbox filtering.
    """
    visibility = component_area / original_area
    return (min_area is None or component_area >= min_area) and (min_visibility is None or visibility >= min_visibility)


@handle_empty_array("bboxes")
def bboxes_grid_shuffle(
    bboxes: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
    image_shape: tuple[int, int],
    min_area: float,
    min_visibility: float,
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Shuffle bboxes according to grid tile mapping. bbox->mask->swap_tiles->components->bboxes.
    min_area, min_visibility, bbox_type. For GridShuffle with bboxes.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (num_boxes, 4+)
        tiles (np.ndarray): Array of grid tiles
        mapping (list[int]): Mapping of tile indices
        image_shape (tuple[int, int]): Shape of the image (height, width)
        min_area (float): Minimum area of a bounding box to keep
        min_visibility (float): Minimum visibility ratio of a bounding box to keep
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB is not supported here.

    Returns:
        np.ndarray: Shuffled bounding boxes

    """
    height, width = image_shape[:2]
    plane = np.zeros((height, width), dtype=np.uint8)
    rects = np.clip(bboxes[:, :4].astype(int), 0, (width, height, width, height)).tolist()
    components_bounds = []
    sources = []  # index of the input box of each kept component

    for index, (x_min, y_min, x_max, y_max) in enumerate(rects):
        if x_min >= x_max or y_min >= y_max:
            continue
        original_area = float((x_max - x_min) * (y_max - y_min))
        plane[y_min:y_max, x_min:x_max] = 1
        shuffled = swap_tiles_on_image(plane, tiles, mapping)
        x, y, region_width, region_height = cv2.boundingRect(shuffled)
        if region_width:
            # An even origin keeps the 2x2 block scan of connectedComponents, hence the component order.
            left, top = x & ~1, y & ~1
            region = shuffled[top : y + region_height, left : x + region_width]
            num_components, components = cv2.connectedComponents(region)
            for label in range(1, num_components):  # Skip background (0)
                component = (components == label).view(np.uint8)
                if is_valid_component(float(cv2.countNonZero(component)), original_area, min_area, min_visibility):
                    cx, cy, component_width, component_height = cv2.boundingRect(component)
                    cx, cy = cx + left, cy + top
                    components_bounds.append((cx, cy, cx + component_width, cy + component_height))
                    sources.append(index)
        plane[y_min:y_max, x_min:x_max] = 0

    if not components_bounds:
        return np.zeros((0, bboxes.shape[1]), dtype=bboxes.dtype)

    shuffled_bboxes = np.array(components_bounds, dtype=np.int32)
    if bboxes.shape[1] > NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS:
        return np.column_stack([shuffled_bboxes, bboxes[sources, NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS:]])
    return shuffled_bboxes


@handle_empty_array("bboxes")
def bboxes_morphology(
    bboxes: np.ndarray,
    kernel: np.ndarray,
    operation: Literal["dilation", "erosion"],
    image_shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Apply dilation or erosion to bboxes via mask. bbox->mask->morphology->bbox.
    kernel, operation, image_shape, bbox_type (hbb/obb). For BboxMorphology.

    This function applies morphology to bounding boxes by first converting the bounding
    boxes to a mask and then applying the morphology to the mask.

    Args:
        bboxes (np.ndarray): Bounding boxes as a numpy array.
        kernel (np.ndarray): Kernel as a numpy array.
        operation (Literal['dilation', 'erosion']): The operation to apply.
        image_shape (tuple[int, int]): The shape of the image.
        bbox_type (Literal['hbb', 'obb']): Bounding box type; OBB is not supported here.

    Returns:
        np.ndarray: The morphology applied to the bounding boxes.

    """
    kernel_height, kernel_width = kernel.shape[:2]
    return _bounds_of_transformed_boxes(
        bboxes,
        image_shape,
        (kernel_width, kernel_height),
        lambda mask: morphology(mask, kernel, operation),
    )


__all__ = [
    "_merge_obb_params",
    "_split_obb_params",
    "_split_polygons_and_extras",
    "bbox_distort_image",
    "bboxes_affine",
    "bboxes_affine_ellipse",
    "bboxes_affine_largest_box",
    "bboxes_d4",
    "bboxes_grid_shuffle",
    "bboxes_hflip",
    "bboxes_morphology",
    "bboxes_rot90",
    "bboxes_transpose",
    "bboxes_vflip",
    "flip_bboxes",
    "generate_reflected_bboxes",
    "is_valid_component",
    "pad_bboxes",
    "perspective_bboxes",
    "remap_bboxes",
    "resize_bboxes",
    "shift_bboxes",
    "validate_bboxes",
]
