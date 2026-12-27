"""Image, resize, affine, perspective, pad, flip, rotate, and morphology helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from operator import attrgetter, index
from typing import Any, Literal, cast

import albucore
import torch
from albucore import flip_volume, rot90_volume, transpose_volume
from numpy.typing import NDArray

from albumentations.augmentations.utils import fit_fill, round_fill
from albumentations.core.type_definitions import MONO_CHANNEL_DIMENSIONS
from albumentations.core.utils import call_with_channel_axis

from ._functional_grid import GridElasticGeometry, compose_perspective_output_scale, prepare_grid_elastic_geometry
from ._functional_shared import (
    NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS,
    NUM_MULTI_CHANNEL_DIMENSIONS,
    albucore_copy_make_border,
    albucore_resize,
    angle_2pi_range,
    cv2,
    handle_empty_array,
    hflip,
    math,
    np,
    vflip,
    warp_perspective,
)

PAIR = 2

ROT90_180_FACTOR = 2

ROT90_270_FACTOR = 3

C4_GROUP_ELEMENT_TO_K: dict[str, int] = {"e": 0, "r90": 1, "r180": 2, "r270": 3}

_PadArray = Callable[..., np.ndarray]


def resize(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    target_shape: tuple[int, int],
    interpolation: int,
) -> np.ndarray:
    """Resize an image to the specified target shape using OpenCV.

    If the image is already the target size, it is returned unchanged.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image.
        target_shape (tuple[int, int]): Target (height, width) dimensions.
        interpolation (int): Interpolation method.

    Returns:
        np.ndarray: Resized image with shape target_shape + original channel dimensions.

    """
    if target_shape == img.shape[:2]:
        return img

    height, width = target_shape
    if img.ndim == 2:
        return albucore_resize(img[:, :, np.newaxis], (width, height), interpolation=interpolation)[:, :, 0]

    return albucore_resize(img, (width, height), interpolation=interpolation)


def scale(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], scale: float, interpolation: int
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Scale an image by a factor while preserving aspect ratio. scale > 1
    enlarges, scale < 1 shrinks. interpolation: cv2 flag. Calls resize internally.

    This function scales both height and width dimensions of the image by the same factor.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image to scale.
        scale (float): Scale factor. Values > 1 will enlarge the image, values < 1 will shrink it.
        interpolation (int): Interpolation method to use (cv2 interpolation flag).

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Scaled image.

    """
    return scale_xy(img, scale, scale, interpolation)


def scale_xy(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    scale_x: float,
    scale_y: float,
    interpolation: int,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Scale an image by independent X and Y factors. scale_x > 1 widens,
    scale_y > 1 heightens. Useful for anisotropic / non-uniform scaling.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image to scale.
        scale_x (float): Scale factor for the width (x-axis).
        scale_y (float): Scale factor for the height (y-axis).
        interpolation (int): Interpolation method to use (cv2 interpolation flag).

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Scaled image.

    """
    height, width = img.shape[:2]
    new_size = max(1, int(height * scale_y)), max(1, int(width * scale_x))
    return resize(img, new_size, interpolation)


def perspective(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    matrix: np.ndarray,
    max_width: int,
    max_height: int,
    border_val: float | tuple[float, ...] | np.ndarray | None,
    border_mode: int,
    keep_size: bool,
    interpolation: int,
) -> np.ndarray:
    """Apply perspective transformation to an image. matrix (3x3), interpolation,
    border_mode. Same shape or keep_size. For Perspective transform.

    This function warps an image according to a perspective transformation matrix.
    It can either maintain the original dimensions or use the specified max dimensions.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image to transform.
        matrix (np.ndarray): 3x3 perspective transformation matrix.
        max_width (int): Maximum width of the output image if keep_size is False.
        max_height (int): Maximum height of the output image if keep_size is False.
        border_val (float | tuple[float, ...] | np.ndarray | None): Border value(s) for transformed borders.
        border_mode (int): OpenCV border mode (e.g., cv2.BORDER_CONSTANT, cv2.BORDER_REFLECT).
        keep_size (bool): If True, maintain the original image dimensions.
        interpolation (int): Interpolation method for resampling (cv2 interpolation flag).

    Returns:
        np.ndarray: Perspective-transformed image.

    """
    return perspective_images(
        np.expand_dims(img, axis=0),
        matrix,
        max_width,
        max_height,
        border_val,
        border_mode,
        keep_size,
        interpolation,
    )[0]


def perspective_images(
    images: np.ndarray,
    matrix: np.ndarray,
    max_width: int,
    max_height: int,
    border_val: float | tuple[float, ...] | np.ndarray | None,
    border_mode: int,
    keep_size: bool,
    interpolation: int,
) -> np.ndarray:
    """Apply perspective transformation to a batch of images (N, H, W, C). matrix,
    keep_size, border_val, interpolation. Single warp when grayscale and small.

    Args:
        images (np.ndarray): Batch of images of shape (N, H, W, C).
        matrix (np.ndarray): 3x3 perspective transformation matrix.
        max_width (int): Maximum width of the output image if keep_size is False.
        max_height (int): Maximum height of the output image if keep_size is False.
        border_val (float | tuple[float, ...] | np.ndarray | None): Border value(s) for transformed borders.
        border_mode (int): OpenCV border mode (e.g., cv2.BORDER_CONSTANT).
        keep_size (bool): If True, maintain the original image dimensions.
        interpolation (int): Interpolation method for resampling (cv2 interpolation flag).

    Returns:
        np.ndarray: Batch of perspective-transformed images with the same shape as input
        when keep_size is True, or (N, max_height, max_width, C) when False.

    """
    height, width = images.shape[1:3]
    n = images.shape[0]
    num_channels = images.shape[-1] if images.ndim == 4 else 1
    border_val = fit_fill(border_val, num_channels)

    if keep_size:
        adjusted_matrix = compose_perspective_output_scale(matrix, (max_height, max_width), (height, width))
        dsize = (width, height)
    else:
        adjusted_matrix = matrix
        dsize = (max_width, max_height)

    if num_channels == 1:
        # Small images: stack N frames → (H,W,N), one warp call (albucore C++ chunks avoid N crossings).
        # Large images: per-frame warp (transpose copy cost > per-call savings).
        _stack_px = 256 * 256
        flat = images if images.ndim == 3 else images[..., 0]  # (N,H,W)
        if height * width <= _stack_px:
            stacked = np.ascontiguousarray(flat.transpose(1, 2, 0))  # (H,W,N)
            border_scalar = border_val[0] if isinstance(border_val, (tuple, np.ndarray)) else border_val
            warped = warp_perspective(
                stacked,
                adjusted_matrix,
                dsize,
                flags=interpolation,
                border_mode=border_mode,
                border_value=border_scalar,
            )
            out = np.moveaxis(warped, -1, 0)  # view (N,H',W')
        else:
            # albucore takes (H, W, C) images, so each frame keeps an explicit channel axis.
            framed = np.empty((n, dsize[1], dsize[0], 1), dtype=images.dtype)
            for i in range(n):
                warp_perspective(
                    flat[i][:, :, np.newaxis],
                    adjusted_matrix,
                    dsize,
                    flags=interpolation,
                    border_mode=border_mode,
                    border_value=border_val,
                    dst=framed[i],
                )
            return framed if images.ndim == 4 else framed[..., 0]
        return out[..., np.newaxis] if images.ndim == 4 else out

    result = np.empty((n, dsize[1], dsize[0], num_channels), dtype=images.dtype)
    for i in range(n):
        warp_perspective(
            images[i],
            adjusted_matrix,
            dsize,
            flags=interpolation,
            border_mode=border_mode,
            border_value=border_val,
            dst=result[i],
        )
    return result


def rotation2d_matrix_to_euler_angles(matrix: np.ndarray, y_up: bool) -> float:
    """Extract rotation angle from 2D rotation matrix. y_up: True if Y axis points
    up. Returns angle in radians. For perspective_keypoints angle update.

    Args:
        matrix (np.ndarray): 2x2 or 3x3 rotation matrix.
        y_up (bool): True if Y axis points up.

    Returns:
        float: Rotation angle in radians.

    """
    if y_up:
        return np.arctan2(matrix[1, 0], matrix[0, 0])
    return np.arctan2(-matrix[1, 0], matrix[0, 0])


@handle_empty_array("keypoints")
@angle_2pi_range
def perspective_keypoints(
    keypoints: np.ndarray,
    image_shape: tuple[int, int],
    matrix: np.ndarray,
    max_width: int,
    max_height: int,
    keep_size: bool,
    *,
    output_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Apply perspective transformation to keypoints. matrix, image_shape,
    max_width, max_height, keep_size. Updates x, y, angle, scale.

    Args:
        keypoints (np.ndarray): Array of shape (N, 5+) in format [x, y, z, angle, scale, ...]
        image_shape (tuple[int, int]): Original image shape (height, width)
        matrix (np.ndarray): 3x3 perspective transformation matrix
        max_width (int): Maximum width after transformation
        max_height (int): Maximum height after transformation
        keep_size (bool): Whether to keep original size
        output_matrix (np.ndarray | None): Prepared homography for the output frame, when available.

    Returns:
        np.ndarray: Transformed keypoints array with same shape as input

    """
    keypoints = keypoints.astype(np.float32, order="C")

    height, width = image_shape[:2]

    x, y, z, angle, scale = (
        keypoints[:, 0],
        keypoints[:, 1],
        keypoints[:, 2],
        keypoints[:, 3],
        keypoints[:, 4],
    )

    keypoint_vector = np.column_stack((x, y)).astype(np.float32).reshape(-1, 1, 2)

    projection = matrix if output_matrix is None else output_matrix
    transformed_points = cast("NDArray[np.float32]", cv2.perspectiveTransform(keypoint_vector, projection)).squeeze()

    # Unsqueeze if we have a single keypoint
    if transformed_points.ndim == 1:
        transformed_points = transformed_points[np.newaxis, :]

    x, y = transformed_points[:, 0], transformed_points[:, 1]

    # Update angles
    angle += rotation2d_matrix_to_euler_angles(matrix[:2, :2], y_up=False)

    scale_x = np.sign(matrix[0, 0]) * np.sqrt(matrix[0, 0] ** 2 + matrix[0, 1] ** 2)
    scale_y = np.sign(matrix[1, 1]) * np.sqrt(matrix[1, 0] ** 2 + matrix[1, 1] ** 2)
    scale *= max(scale_x, scale_y)

    if keep_size:
        scale_x = width / max_width
        scale_y = height / max_height
        if output_matrix is None:
            x *= scale_x
            y *= scale_y
        scale *= max(scale_x, scale_y)

    transformed_keypoints = np.column_stack([x, y, z, angle, scale])

    # If there are additional columns, preserve them
    if keypoints.shape[1] > NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS:
        return np.column_stack(
            [
                transformed_keypoints,
                keypoints[:, NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS:],
            ],
        )

    return transformed_keypoints


_IDENTITY_3X3 = np.eye(3)
_IDENTITY_TOLERANCE = 1e-8 + 1e-5 * _IDENTITY_3X3  # np.allclose defaults


def is_identity_matrix(matrix: np.ndarray) -> bool:
    """Check if the given matrix is an identity matrix (3x3). For skipping no-op
    affine. Returns True if np.allclose(matrix, eye(3)).

    Args:
        matrix (np.ndarray): A 3x3 affine transformation matrix.

    Returns:
        bool: True if the matrix is an identity matrix, False otherwise.

    """
    return bool((np.abs(matrix - _IDENTITY_3X3) <= _IDENTITY_TOLERANCE).all())


@handle_empty_array("points")
def apply_affine_to_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply affine transformation to a set of (x, y) points. matrix (2x3 or 3x3);
    points shape (N, 2). Returns transformed points.

    This function handles potential division by zero by replacing zero values
    in the homogeneous coordinate with a small epsilon value.

    Args:
        points (np.ndarray): Array of points with shape (N, 2).
        matrix (np.ndarray): 2x3 affine or 3x3 transformation matrix.

    Returns:
        np.ndarray: Transformed points with shape (N, 2).

    """
    homogeneous_points = np.column_stack([points, np.ones(points.shape[0])])
    if len(matrix) == 2 or (matrix[2, 0] == 0 and matrix[2, 1] == 0 and matrix[2, 2] == 1):
        # Affine: the homogeneous coordinate is 1, so there is nothing to divide by.
        return np.dot(homogeneous_points, matrix[:2].T)
    transformed_points = np.dot(homogeneous_points, matrix.T)

    # Handle potential division by zero
    epsilon = np.finfo(transformed_points.dtype).eps
    homogeneous_coordinates = transformed_points[:, 2]
    transformed_points[:, 2] = np.where(
        np.abs(homogeneous_coordinates) < epsilon,
        np.copysign(epsilon, homogeneous_coordinates),
        homogeneous_coordinates,
    )

    return transformed_points[:, :2] / transformed_points[:, 2:]


def calculate_affine_transform_padding(
    matrix: np.ndarray,
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Calculate padding for affine transformation to avoid empty/cropped regions.
    Returns (pad_top, pad_bottom, pad_left, pad_right) from inverse affine corners.
    """
    height, width = image_shape[:2]

    # A singular matrix (zero scale) collapses the image and has no inverse, so there is nothing to pad.
    if is_identity_matrix(matrix) or np.linalg.det(matrix) == 0:
        return (0, 0, 0, 0)

    # Original corners
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]])

    # Transform corners
    transformed_corners = apply_affine_to_points(corners, matrix)

    transformed_corners = transformed_corners.reshape(-1, 2)

    # Find box that includes both original and transformed corners
    all_corners = np.vstack((corners, transformed_corners))
    min_x, min_y = all_corners.min(axis=0)
    max_x, max_y = all_corners.max(axis=0)

    inverse_matrix = np.linalg.inv(matrix)

    bbox_corners = np.array(
        [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]],
    )
    inverse_corners = apply_affine_to_points(bbox_corners, inverse_matrix).reshape(
        -1,
        2,
    )

    min_x, min_y = inverse_corners.min(axis=0)
    max_x, max_y = inverse_corners.max(axis=0)

    pad_left = max(0, math.ceil(0 - min_x))
    pad_right = max(0, math.ceil(max_x - width))
    pad_top = max(0, math.ceil(0 - min_y))
    pad_bottom = max(0, math.ceil(max_y - height))

    return pad_left, pad_right, pad_top, pad_bottom


D4_GROUP_ELEMENTS = ["e", "r90", "r180", "r270", "v", "hvt", "h", "t"]


def d4(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    group_member: Literal["e", "r90", "r180", "r270", "v", "hvt", "h", "t"],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply D4 symmetry (rotations and reflections) to an image. group_member:
    e, r90, r180, r270, v, hvt, h, t. Square input; same shape output.

    This function manipulates an image using transformations such as rotations and flips,
    corresponding to the `D_4` dihedral group symmetry operations.
    Each transformation is identified by a unique group member code.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The input image array to transform.
        group_member (Literal['e', 'r90', 'r180', 'r270', 'v', 'hvt', 'h', 't']): A string identifier indicating
            the specific transformation to apply. Valid codes include:
            - 'e': Identity (no transformation).
            - 'r90': Rotate 90 degrees counterclockwise.
            - 'r180': Rotate 180 degrees.
            - 'r270': Rotate 270 degrees counterclockwise.
            - 'v': Vertical flip.
            - 'hvt': Transpose over second diagonal
            - 'h': Horizontal flip.
            - 't': Transpose (reflect over the main diagonal).

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The transformed image array.

    """
    # Execute the appropriate transformation
    return D4_TRANSFORMATIONS[group_member](img)


def transpose(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Transpose the first two dimensions (H, W) of an array. (H, W, ...) -> (W, H, ...).
    Retains the order of any additional dimensions. For image transpose.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input array.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Transposed array.

    """
    num_channels = img.shape[-1]
    if img.ndim == NUM_MULTI_CHANNEL_DIMENSIONS and num_channels in {1, 3, 4}:
        result = cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            cv2.transpose(img if num_channels != 1 else img[..., 0]),
        )
        return result[..., None] if num_channels == 1 else result

    # Generate the new axes order
    new_axes = list(range(img.ndim))
    new_axes[0], new_axes[1] = 1, 0  # Swap the first two dimensions

    # Transpose the array using the new axes order
    return img.transpose(new_axes)


D4_TRANSFORMATIONS: dict[
    str,
    Callable[
        [NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]],
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    ],
] = {
    "e": lambda x: x,  # Identity transformation
    "r90": lambda x: rot90(x, "r90"),  # Rotate 90 degrees
    "r180": lambda x: rot90(x, "r180"),  # Rotate 180 degrees
    "r270": lambda x: rot90(x, "r270"),  # Rotate 270 degrees
    "v": vflip,  # Vertical flip
    "hvt": lambda x: transpose(rot90(x, "r180")),  # Reflect over anti-diagonal
    "h": hflip,  # Horizontal flip
    "t": transpose,  # Transpose (reflect over main diagonal)
}


def transpose_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Transpose a batch of images (N, H, W, C). Swaps H and W per image.
    Same as transpose on each image along axes 0, 1. Returns same shape.

    Args:
        images (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Batch of images to transpose with shape:
            - (N, H, W) for grayscale images
            - (N, H, W, C) for multi-channel images
            where N is the batch size, H is height, W is width, C is channels

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Transposed batch of images with shape:
            - (N, W, H) for grayscale images
            - (N, W, H, C) for multi-channel images

    """
    # Generate the new axes order
    new_axes = list(range(images.ndim))
    # Swap dimensions 1 and 2 (Height and Width), preserving batch dimension and channels
    new_axes[1], new_axes[2] = 2, 1

    # Transpose the array using the new axes order
    return images.transpose(new_axes)


def rot90(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    group_element: Literal["e", "r90", "r180", "r270"],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Rotate image 90° counterclockwise. group_element: e, r90, r180, r270. Same as np.rot90.
    Use for D4-style augmentation. Same dtype and shape.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The input image to rotate.
        group_element (Literal['e', 'r90', 'r180', 'r270']): C4 group element to apply.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The rotated image.

    """
    rot90_count = C4_GROUP_ELEMENT_TO_K[group_element]
    if rot90_count == 0:
        return img

    num_channels = img.shape[-1]
    if img.ndim == NUM_MULTI_CHANNEL_DIMENSIONS and num_channels in {1, 3, 4}:
        if rot90_count == 1:
            rotate_code = cv2.ROTATE_90_COUNTERCLOCKWISE
        elif rot90_count == 2:
            rotate_code = cv2.ROTATE_180
        else:
            rotate_code = cv2.ROTATE_90_CLOCKWISE

        cv2_input = img if num_channels != 1 else img[..., 0]
        result = cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", cv2.rotate(cv2_input, rotate_code)
        )
        return result[..., None] if num_channels == 1 else result

    return cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", cast("Any", np.rot90(img, rot90_count))
    )


def rot90_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    group_element: Literal["e", "r90", "r180", "r270"],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Rotate a batch of images 90° CCW. k per image or single k. Same as rot90
    on each image. Shape (N, H, W, C) preserved. Returns same dtype.

    Args:
        images (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Batch of images to rotate with shape:
            - (N, H, W) for grayscale images
            - (N, H, W, C) for multi-channel images
            where N is the batch size, H is height, W is width, C is channels
        group_element (Literal['e', 'r90', 'r180', 'r270']): C4 group element to apply.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Rotated batch of images with shape:
            - (N, W, H) for grayscale images when group_element is r90 or r270
            - (N, H, W) for grayscale images when group_element is e or r180
            - (N, W, H, C) for multi-channel images when group_element is r90 or r270
            - (N, H, W, C) for multi-channel images when group_element is e or r180

    """
    rot90_count = C4_GROUP_ELEMENT_TO_K[group_element]
    return cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        cast("Any", np.rot90(images, k=rot90_count, axes=(1, 2))),
    )


def pad(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    min_height: int,
    min_width: int,
    border_mode: int,
    value: tuple[float, ...] | float | None,
) -> np.ndarray:
    """Pad an image to ensure minimum height and width. Params: min_height,
    min_width, border_mode, fill. Pads on right/bottom if needed.

    This function adds padding to an image if its dimensions are smaller than
    the specified minimum dimensions. Padding is added evenly on all sides.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image to pad.
        min_height (int): Minimum height of the output image.
        min_width (int): Minimum width of the output image.
        border_mode (int): OpenCV border mode for padding.
        value (tuple[float, ...] | float | None): Value(s) to fill the border pixels.

    Returns:
        np.ndarray: Padded image with dimensions at least (min_height, min_width).

    """
    height, width = img.shape[:2]

    if height < min_height:
        h_pad_top = int((min_height - height) / 2.0)
        h_pad_bottom = min_height - height - h_pad_top
    else:
        h_pad_top = 0
        h_pad_bottom = 0

    if width < min_width:
        w_pad_left = int((min_width - width) / 2.0)
        w_pad_right = min_width - width - w_pad_left
    else:
        w_pad_left = 0
        w_pad_right = 0

    img = pad_with_params(
        img,
        h_pad_top,
        h_pad_bottom,
        w_pad_left,
        w_pad_right,
        border_mode,
        value,
    )

    if img.shape[:2] != (max(min_height, height), max(min_width, width)):
        raise RuntimeError(
            f"Invalid result shape. Got: {img.shape[:2]}. Expected: {(max(min_height, height), max(min_width, width))}",
        )

    return img


def pad_with_params(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    h_pad_top: int,
    h_pad_bottom: int,
    w_pad_left: int,
    w_pad_right: int,
    border_mode: int,
    value: tuple[float, ...] | float | None,
) -> np.ndarray:
    """Pad an image with explicit padding per side. Params: pad_top, pad_bottom,
    pad_left, pad_right, border_mode, fill. For Pad/PadIfNeeded.

    This function adds specified amounts of padding to each side of the image.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image to pad.
        h_pad_top (int): Number of pixels to add at the top.
        h_pad_bottom (int): Number of pixels to add at the bottom.
        w_pad_left (int): Number of pixels to add on the left.
        w_pad_right (int): Number of pixels to add on the right.
        border_mode (int): OpenCV border mode for padding.
        value (tuple[float, ...] | float | None): Value(s) to fill the border pixels.

    Returns:
        np.ndarray: Padded image. With no padding, a contiguous input is returned as is.

    """
    if not (h_pad_top or h_pad_bottom or w_pad_left or w_pad_right):
        return np.ascontiguousarray(img)

    # For 0-channel images, return empty array of correct padded size
    if img.size == 0:
        height, width = img.shape[:2]
        return np.zeros(
            (height + h_pad_top + h_pad_bottom, width + w_pad_left + w_pad_right, 0),
            dtype=img.dtype,
        )

    if border_mode == cv2.BORDER_CONSTANT:
        value = fit_fill(value, img.shape[-1] if img.ndim >= 3 else 1)

    return call_with_channel_axis(
        albucore_copy_make_border,
        img,
        top=h_pad_top,
        bottom=h_pad_bottom,
        left=w_pad_left,
        right=w_pad_right,
        border_type=border_mode,
        value=value if value is not None else 0,
    )


def pad_images_with_params(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    h_pad_top: int,
    h_pad_bottom: int,
    w_pad_left: int,
    w_pad_right: int,
    border_mode: int,
    value: tuple[float, ...] | float | None,
) -> np.ndarray:
    """Pad a batch of images (N, H, W, C) with explicit padding per side. Same
    params as pad_with_params; applies to each image.

    This function adds specified amounts of padding to each side of the image for each
    image in the batch.

    Args:
        images (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input batch of images to pad.
        h_pad_top (int): Number of pixels to add at the top.
        h_pad_bottom (int): Number of pixels to add at the bottom.
        w_pad_left (int): Number of pixels to add on the left.
        w_pad_right (int): Number of pixels to add on the right.
        border_mode (int): OpenCV border mode for padding.
        value (tuple[float, ...] | float | None): Value(s) to fill the border pixels.

    Returns:
        np.ndarray: Padded batch of images.

    """
    no_channel_dim = images.ndim == 3
    if no_channel_dim:
        images = images[..., np.newaxis]

    cv2np_border_modes = {
        cv2.BORDER_CONSTANT: "constant",
        cv2.BORDER_REPLICATE: "edge",
        cv2.BORDER_REFLECT: "symmetric",
        cv2.BORDER_WRAP: "wrap",
        cv2.BORDER_REFLECT_101: "reflect",
        cv2.BORDER_REFLECT101: "reflect",
        cv2.BORDER_DEFAULT: "reflect",  # same as cv2.BORDER_REFLECT_101
    }
    mode = cv2np_border_modes[border_mode]

    pad_width = ((0, 0), (h_pad_top, h_pad_bottom), (w_pad_left, w_pad_right), (0, 0))
    if mode == "constant" and isinstance(value, (tuple, list)):
        count, height, width, channels = images.shape
        padded = np.empty(
            (count, height + h_pad_top + h_pad_bottom, width + w_pad_left + w_pad_right, channels),
            dtype=images.dtype,
        )
        padded[...] = round_fill(np.asarray(fit_fill(value, channels)), images.dtype)
        padded[:, h_pad_top : h_pad_top + height, w_pad_left : w_pad_left + width] = images
        return padded[..., 0] if no_channel_dim else padded
    if mode == "constant":
        constant_values = np.array(((0, 0), (value, value), (value, value), (0, 0)), dtype=object)
        kwargs = {"constant_values": constant_values}
    else:
        kwargs = {}

    pad_array = cast("_PadArray", np.pad)
    images = cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        pad_array(images, pad_width=pad_width, mode=mode, **kwargs),
    )
    if no_channel_dim:
        images = images[..., 0]

    return images


def get_pad_grid_dimensions(
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    image_shape: tuple[int, int],
) -> dict[str, tuple[int, int]]:
    """Calculate grid dimensions and original image position for reflection padding.
    Returns (grid_rows, grid_cols, row_offset, col_offset). For reflection crops.

    Args:
        pad_top (int): Number of pixels to pad above the image.
        pad_bottom (int): Number of pixels to pad below the image.
        pad_left (int): Number of pixels to pad to the left of the image.
        pad_right (int): Number of pixels to pad to the right of the image.
        image_shape (tuple[int, int]): Shape of the original image as (height, width).

    Returns:
        dict[str, tuple[int, int]]: A dictionary containing:
            - 'grid_shape': A tuple (grid_rows, grid_cols) where:
                - grid_rows (int): Number of times the image needs to be repeated vertically.
                - grid_cols (int): Number of times the image needs to be repeated horizontally.
            - 'original_position': A tuple (original_row, original_col) where:
                - original_row (int): Row index of the original image in the grid.
                - original_col (int): Column index of the original image in the grid.

    """
    rows, cols = image_shape[:2]

    grid_rows = 1 + math.ceil(pad_top / rows) + math.ceil(pad_bottom / rows)
    grid_cols = 1 + math.ceil(pad_left / cols) + math.ceil(pad_right / cols)
    original_row = math.ceil(pad_top / rows)
    original_col = math.ceil(pad_left / cols)

    return {
        "grid_shape": (grid_rows, grid_cols),
        "original_position": (original_row, original_col),
    }


def distort_image(
    image: np.ndarray,
    generated_mesh: np.ndarray | GridElasticGeometry,
    interpolation: int,
) -> np.ndarray:
    """Warp an image into the destination cells of an elastic grid.

    Cells are drawn in mesh order. Later cells overwrite earlier cells where
    their destination contours overlap.

    Args:
        image (np.ndarray): The input image to be distorted. Can be a 2D grayscale image or a
                            3D color image.
        generated_mesh (np.ndarray | GridElasticGeometry): Prepared geometry or an array with one row per cell.
            A row stores `[x1, y1, x2, y2]` for the source rectangle followed by the four destination `(x, y)` pairs.
        interpolation (int): Interpolation method to be used in the perspective transformation.
                             Should be one of the OpenCV interpolation flags (e.g., cv2.INTER_LINEAR).

    Returns:
        np.ndarray: The distorted image with the same shape and dtype as the input image.

    Examples:
        >>> image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        >>> mesh = np.array([[0, 0, 50, 50, 5, 5, 45, 5, 45, 45, 5, 45]])
        >>> distorted = distort_image(image, mesh, cv2.INTER_LINEAR)
        >>> distorted.shape
        (100, 100, 3)

    """
    geometry = prepare_grid_elastic_geometry(generated_mesh)
    channel_less = image.ndim == MONO_CHANNEL_DIMENSIONS
    source = image[..., None] if channel_less else image
    distorted_image = np.zeros(source.shape, dtype=source.dtype)
    height, width = source.shape[:2]

    for matrix, contour in zip(geometry.matrices, geometry.destination_contours, strict=True):
        # Warp and copy only the bounding box of the destination cell: nothing outside it is ever written.
        box_x, box_y, box_w, box_h = cv2.boundingRect(contour)
        x_min, y_min = max(0, box_x), max(0, box_y)
        x_max, y_max = min(width, box_x + box_w + 1), min(height, box_y + box_h + 1)
        if x_max <= x_min or y_max <= y_min:
            continue

        shift = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
        warped = warp_perspective(
            source,
            shift @ matrix,
            dsize=(x_max - x_min, y_max - y_min),
            flags=interpolation,
            border_mode=cv2.BORDER_CONSTANT,
            border_value=0,
        )

        mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.uint8)
        cv2.fillConvexPoly(mask, contour - np.array([x_min, y_min], dtype=contour.dtype), 255)

        if warped.ndim == MONO_CHANNEL_DIMENSIONS:
            warped = warped[..., None]
        if warped.dtype.kind == "f":
            # Near the horizon of a degenerate cell the bounding box can include pixels OpenCV maps to non-finite
            # values. They are rarely inside the cell contour; keep them out of the output.
            np.nan_to_num(warped, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.copyto(distorted_image[y_min:y_max, x_min:x_max], warped, where=mask[..., None] > 0)

    return distorted_image[..., 0] if channel_less else distorted_image


def create_affine_transformation_matrix(
    translate: Mapping[str, float],
    shear: dict[str, float],
    scale: dict[str, float],
    rotate: float,
    shift: tuple[float, float],
) -> np.ndarray:
    """Build 3x3 affine matrix from translation, shear, scale, rotation, shift.
    Order: shift topleft, scale, rotate, shear, translate, shift center.

    Args:
        translate (Mapping[str, float]): Translation in x and y directions.
        shear (dict[str, float]): Shear in x and y directions (in degrees).
        scale (dict[str, float]): Scale factors for x and y directions.
        rotate (float): Rotation angle in degrees.
        shift (tuple[float, float]): Shift to apply before and after transformations.

    Returns:
        np.ndarray: The resulting 3x3 affine transformation matrix.

    """
    rotate_rad = np.deg2rad(rotate % 360)

    shear_x_rad = np.deg2rad(shear["x"])
    shear_y_rad = np.deg2rad(shear["y"])

    m_shift_topleft = np.array([[1, 0, -shift[0]], [0, 1, -shift[1]], [0, 0, 1]])

    m_scale = np.array([[scale["x"], 0, 0], [0, scale["y"], 0], [0, 0, 1]])

    m_rotate = np.array(
        [
            [np.cos(rotate_rad), np.sin(rotate_rad), 0],
            [-np.sin(rotate_rad), np.cos(rotate_rad), 0],
            [0, 0, 1],
        ],
    )

    m_shear = np.array(
        [[1, np.tan(shear_x_rad), 0], [np.tan(shear_y_rad), 1, 0], [0, 0, 1]],
    )

    m_translate = np.array([[1, 0, translate["x"]], [0, 1, translate["y"]], [0, 0, 1]])

    m_shift_center = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]])

    # Combine all transformations
    # The order is important: transformations are applied from right to left
    m = m_shift_center @ m_translate @ m_shear @ m_rotate @ m_scale @ m_shift_topleft

    m[2] = [0, 0, 1]

    return m


def compute_transformed_image_bounds(
    matrix: np.ndarray,
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the bounds of an image after applying an affine transformation. matrix
    3x3, image_shape (H, W). Returns min_coords, max_coords of transformed corners.

    Args:
        matrix (np.ndarray): The 3x3 affine transformation matrix.
        image_shape (tuple[int, int]): The shape of the image as (height, width).

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing:
            - min_coords: An array with the minimum x and y coordinates.
            - max_coords: An array with the maximum x and y coordinates.

    """
    height, width = image_shape[:2]

    corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]])

    # Transform the corners
    transformed_corners = corners @ matrix.T
    transformed_corners = transformed_corners[:, :2] / transformed_corners[:, 2:]

    min_coords = np.floor(transformed_corners.min(axis=0)).astype(int)
    max_coords = np.ceil(transformed_corners.max(axis=0)).astype(int)

    return min_coords, max_coords


def compute_affine_warp_output_shape(
    matrix: np.ndarray,
    input_shape: tuple[int, ...],
) -> tuple[np.ndarray, tuple[int, int]]:
    """Compute the output shape of an affine warp. matrix 3x3, input_shape (H, W[, C]).
    Returns (adjusted_matrix, output_shape). For Affine keep_size=False.

    This function computes the output shape of an affine warp based on the input matrix and input shape.
    It calculates the transformed image bounds and then determines the output shape based on the input shape.

    Args:
        matrix (np.ndarray): The 3x3 affine transformation matrix.
        input_shape (tuple[int, ...]): The shape of the input image as (height, width, ...).

    Returns:
        tuple[np.ndarray, tuple[int, int]]: A tuple containing:
            - matrix: The 3x3 affine transformation matrix.
            - output_shape: The output shape of the affine warp.

    """
    height, width = input_shape[:2]

    if height == 0 or width == 0:
        return matrix, cast("tuple[int, int]", input_shape[:2])

    min_coords, max_coords = compute_transformed_image_bounds(matrix, (height, width))
    minc, minr = min_coords
    maxc, maxr = max_coords

    out_height = maxr - minr + 1
    out_width = maxc - minc + 1

    output_shape_tuple: tuple[int, ...] = (
        (index(out_height), index(out_width), input_shape[-1])
        if len(input_shape) == NUM_MULTI_CHANNEL_DIMENSIONS
        else (index(out_height), index(out_width))
    )

    # fit output image in new shape
    translation = np.array([[1, 0, -minc], [0, 1, -minr], [0, 0, 1]])
    matrix = translation @ matrix

    return matrix, cast("tuple[int, int]", output_shape_tuple)


def center(image_shape: tuple[int, int]) -> tuple[float, float]:
    """Calculate the center coordinates of the image. (width/2 - 0.5, height/2 - 0.5).
    For rotation and affine center. image_shape (H, W). Returns (cx, cy).

    Args:
        image_shape (tuple[int, int]): The shape of the image.

    Returns:
        tuple[float, float]: center_x, center_y

    """
    height, width = image_shape[:2]
    return width / 2 - 0.5, height / 2 - 0.5


def center_bbox(image_shape: tuple[int, int]) -> tuple[float, float]:
    """Calculate the center coordinates of the image for bounding boxes. (width/2,
    height/2). For bbox center in OBB or crop. image_shape (H, W). Returns (cx, cy).

    Args:
        image_shape (tuple[int, int]): The shape of the image.

    Returns:
        tuple[float, float]: center_x, center_y

    """
    height, width = image_shape[:2]
    return width / 2, height / 2


def hflip_images(volume: np.ndarray) -> np.ndarray:
    """Perform horizontal flip on a single volume (D, H, W) or (D, H, W, C). Flips
    along width axis. For Transforms3D HorizontalFlip.

    Flips the volume along the width axis. Handles inputs with
    shapes (D, H, W) or (D, H, W, C).

    Args:
        volume (np.ndarray): Input volume.

    Returns:
        np.ndarray: Horizontally flipped volume.

    """
    return volume[:, :, ::-1]


# Tensor spatial primitives are aliases rather than wrappers so transform dispatch does not add a Python frame.
flip_tensor = torch.flip


def vflip_images(volume: np.ndarray) -> np.ndarray:
    """Perform vertical flip on a single volume (D, H, W) or (D, H, W, C). Flips
    along height axis. For Transforms3D VerticalFlip.

    Flips the volume along the height axis (axis=1). Handles inputs with
    shapes (D, H, W) or (D, H, W, C).

    Args:
        volume (np.ndarray): Input volume.

    Returns:
        np.ndarray: Vertically flipped volume.

    """
    return np.flip(volume, axis=1)


transpose_tensor = attrgetter("mT")


def erode(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], kernel: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """One iteration of morphological erosion. Shrinks bright regions. Use for mask/bbox
    morphology. Same shape and channel count.

    This function applies erosion to an image using the cv2.erode function.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image as a numpy array.
        kernel (np.ndarray): Kernel as a numpy array.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The eroded image.

    """
    return call_with_channel_axis(albucore.erode, img, kernel)


def dilate(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], kernel: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """One iteration of morphological dilation. Expands bright regions. Use for mask/bbox
    morphology. Same shape and channel count.

    This function applies dilation to an image using the cv2.dilate function.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image as a numpy array.
        kernel (np.ndarray): Kernel as a numpy array.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The dilated image.

    """
    return call_with_channel_axis(albucore.dilate, img, kernel)


def morphology(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    kernel: np.ndarray,
    operation: Literal["dilation", "erosion"],
) -> np.ndarray:
    """Apply dilation or erosion to an image. operation: 'dilation' or 'erosion';
    kernel is structuring element. For BboxMorphology / mask cleanup.

    This function applies morphology to an image using the cv2.morphologyEx function.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image as a numpy array.
        kernel (np.ndarray): Kernel as a numpy array.
        operation (Literal['dilation', 'erosion']): The operation to apply.

    Returns:
        np.ndarray: The morphology applied to the image.

    """
    if operation == "dilation":
        return dilate(img, kernel)
    if operation == "erosion":
        return erode(img, kernel)

    raise ValueError(f"Unsupported operation: {operation}")


D4_TRANSFORMATIONS_IMAGES = {
    "e": lambda x: x,  # Identity transformation
    "r90": lambda x: rot90_images(x, "r90"),  # Rotate 90 degrees
    "r180": lambda x: rot90_images(x, "r180"),  # Rotate 180 degrees
    "r270": lambda x: rot90_images(x, "r270"),  # Rotate 270 degrees
    "v": vflip_images,  # Vertical flip (already batch-aware)
    "hvt": lambda x: transpose_images(rot90_images(x, "r180")),  # Reflect over anti-diagonal
    "h": hflip_images,  # Horizontal flip (already batch-aware)
    "t": transpose_images,  # Transpose (reflect over main diagonal)
}


def d4_images(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    group_member: Literal["e", "r90", "r180", "r270", "v", "hvt", "h", "t"],
) -> np.ndarray:
    """Apply one of eight D4 square symmetries to a batch of images (N, H, W[, C]).
    group_member: e, r90, r180, r270, v, hvt, h, t. Rotations and flips.

    This function manipulates a batch of images using transformations such as rotations and flips,
    corresponding to the `D_4` dihedral group symmetry operations.
    Each transformation is identified by a unique group member code.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The input batch of images to transform with
            shape:
            - (N, H, W) for grayscale images
            - (N, H, W, C) for multi-channel images
            where N is the batch size, H is height, W is width, C is channels
        group_member (Literal['e', 'r90', 'r180', 'r270', 'v', 'hvt', 'h', 't']): A string identifier indicating
            the specific transformation to apply. Valid codes include:
            - 'e': Identity (no transformation).
            - 'r90': Rotate 90 degrees counterclockwise.
            - 'r180': Rotate 180 degrees.
            - 'r270': Rotate 270 degrees counterclockwise.
            - 'v': Vertical flip.
            - 'hvt': Transpose over second diagonal
            - 'h': Horizontal flip.
            - 't': Transpose (reflect over the main diagonal).

    Returns:
        np.ndarray: The transformed batch of images.

    """
    # Execute the appropriate transformation
    return D4_TRANSFORMATIONS_IMAGES[group_member](img)


def d4_volume(
    volume: np.ndarray | torch.Tensor,
    group_element: Literal["e", "r90", "r180", "r270", "v", "hvt", "h", "t"],
    axes: tuple[int, int],
) -> np.ndarray | torch.Tensor:
    """Apply a D4 symmetry in a volume's spatial plane, including batched volumes.

    Args:
        volume (np.ndarray | torch.Tensor): Volume or volume collection in its native layout.
        group_element (Literal['e', 'r90', 'r180', 'r270', 'v', 'hvt', 'h', 't']): D4 symmetry to apply.
        axes (tuple[int, int]): Ordered height and width axes in the supplied layout.

    Returns:
        np.ndarray | torch.Tensor: Transformed data with the same container and dtype.

    """
    match group_element:
        case "e":
            return volume
        case "r90" | "r180" | "r270":
            return rot90_volume(volume, C4_GROUP_ELEMENT_TO_K[group_element], axes)
        case "v":
            return flip_volume(volume, axes[0])
        case "hvt":
            return transpose_volume(flip_volume(volume, axes), *axes)
        case "h":
            return flip_volume(volume, axes[1])
        case "t":
            return transpose_volume(volume, *axes)


__all__ = [
    "C4_GROUP_ELEMENT_TO_K",
    "D4_GROUP_ELEMENTS",
    "D4_TRANSFORMATIONS",
    "D4_TRANSFORMATIONS_IMAGES",
    "PAIR",
    "ROT90_180_FACTOR",
    "ROT90_270_FACTOR",
    "apply_affine_to_points",
    "calculate_affine_transform_padding",
    "center",
    "center_bbox",
    "compute_affine_warp_output_shape",
    "compute_transformed_image_bounds",
    "create_affine_transformation_matrix",
    "d4",
    "d4_images",
    "d4_volume",
    "dilate",
    "distort_image",
    "erode",
    "flip_tensor",
    "get_pad_grid_dimensions",
    "hflip_images",
    "is_identity_matrix",
    "morphology",
    "pad",
    "pad_images_with_params",
    "pad_with_params",
    "perspective",
    "perspective_images",
    "perspective_keypoints",
    "resize",
    "rot90",
    "rot90_images",
    "rotation2d_matrix_to_euler_angles",
    "scale",
    "scale_xy",
    "transpose",
    "transpose_images",
    "transpose_tensor",
    "vflip_images",
]
