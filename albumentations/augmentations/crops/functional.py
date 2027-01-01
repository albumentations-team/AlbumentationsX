"""Functional implementations of image cropping operations.
This module provides utility functions for performing various cropping operations on images,
bounding boxes, and keypoints. It includes functions to calculate crop coordinates, crop images,
and handle the corresponding transformations for bounding boxes and keypoints to maintain
consistency between different data types during cropping operations.
"""

from collections.abc import Sequence
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.augmentations.geometric._functional_keypoints import _pad_reflect101_free
from albumentations.augmentations.utils import handle_empty_array
from albumentations.core.bbox_utils import (
    denormalize_bboxes,
    normalize_bboxes,
    obb_to_polygons,
)
from albumentations.core.type_definitions import TILED_BORDER_MODES
from albumentations.core.utils import get_volume_shape

__all__ = [
    "crop",
    "crop_and_pad",
    "crop_and_pad_bboxes",
    "crop_and_pad_keypoints",
    "crop_bboxes_by_coords",
    "crop_keypoints_by_coords",
    "get_center_crop_coords",
    "get_crop_coords",
    "pad_along_axes",
    "volume_crop_yx",
]


def get_crop_coords(
    image_shape: tuple[int, int],
    crop_shape: tuple[int, int],
    h_start: float,
    w_start: float,
) -> tuple[int, int, int, int]:
    """Return (x_min, y_min, x_max, y_max) in pixels for crop_shape. h_start, w_start in
    [0, 1) choose the window; maps to [0, image_size - crop_size].

    This function gets the crop coordinates.

    Args:
        image_shape (tuple[int, int]): Original image shape.
        crop_shape (tuple[int, int]): Crop shape.
        h_start (float): Start height.
        w_start (float): Start width.

    Returns:
        tuple[int, int, int, int]: Crop coordinates.

    """
    # h_start is [0, 1) and should map to [0, (height - crop_height)]  (note inclusive)
    # This is conceptually equivalent to mapping onto `range(0, (height - crop_height + 1))`
    # See: https://github.com/albumentations-team/albumentations/pull/1080
    # We want range for coordinated to be [0, image_size], right side is included

    height, width = image_shape[:2]

    # Clip crop dimensions to image dimensions
    crop_height = min(crop_shape[0], height)
    crop_width = min(crop_shape[1], width)

    y_min = int((height - crop_height + 1) * h_start)
    y_max = y_min + crop_height
    x_min = int((width - crop_width + 1) * w_start)
    x_max = x_min + crop_width
    return x_min, y_min, x_max, y_max


def crop_bboxes_by_coords(
    bboxes: np.ndarray,
    crop_coords: tuple[int, int, int, int],
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Shift and renormalize bboxes to the crop region from crop_coords. Supports HBB and
    OBB; clipping/filtering happens in Compose via clamping_mode.

    This function adjusts bounding boxes to fit within a cropped image.
    Supports both HBB (axis-aligned) and OBB (oriented) bounding boxes.
    Simply shifts the bounding rectangle coordinates - clipping/filtering
    happens later in Compose via clamping_mode.

    Args:
        bboxes (np.ndarray): Array of normalized bounding boxes (Albumentations format) with shape (N, 4+)
                             where each row is [x_min, y_min, x_max, y_max, ...] for HBB or
                             [x_min, y_min, x_max, y_max, angle, ...] for OBB.
        crop_coords (tuple[int, int, int, int]): Crop coordinates (x_min, y_min, x_max, y_max)
                                                 in absolute pixel values.
        image_shape (tuple[int, int]): Original image shape (height, width).

    Returns:
        np.ndarray: Array of cropped bounding boxes in normalized coordinates (Albumentations format).

    """
    if not bboxes.size:
        return bboxes

    crop_x_min, crop_y_min, crop_x_max, crop_y_max = crop_coords
    crop_height = crop_y_max - crop_y_min
    crop_width = crop_x_max - crop_x_min

    # Shift coordinates for both HBB and OBB (just shift the bounding rectangle)
    result = bboxes.copy()

    # Basic slices avoid gathering temporary columns on small batches.
    # For larger batches, contiguous column copies speed up the arithmetic.
    x_cols, y_cols = (
        (slice(0, 4, 2), slice(1, 4, 2))
        if result.ndim == 2 and result.shape[1] >= 4 and len(result) <= 8
        else ([0, 2], [1, 3])
    )
    result[:, x_cols] = (result[:, x_cols] * image_shape[1] - crop_x_min) / crop_width
    result[:, y_cols] = (result[:, y_cols] * image_shape[0] - crop_y_min) / crop_height

    # For OBB, angle (column 4) and any extra fields (5+) are preserved unchanged

    return result


def crop_and_resize_bboxes(
    bboxes: np.ndarray,
    crop_coords: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    output_shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Map boxes into the crop before scaling them to the output size."""
    cropped = crop_bboxes_by_coords(bboxes, crop_coords, image_shape)
    if bbox_type == "hbb":
        return cropped
    x_min, y_min, x_max, y_max = crop_coords
    return fgeometric.resize_bboxes(cropped, (y_max - y_min, x_max - x_min), output_shape, bbox_type)


@handle_empty_array("keypoints")
def crop_keypoints_by_coords(
    keypoints: np.ndarray,
    crop_coords: tuple[int, int, int, int],
) -> np.ndarray:
    """Shift keypoint (x,y) by crop origin; crop_coords are bottom-left and top-right in
    pixels. Keypoints outside crop are not filtered here.

    Args:
        keypoints (np.ndarray): An array of keypoints with shape (N, 4+) where each row is (x, y, angle, scale, ...).
        crop_coords (tuple[int, int, int, int]): Crop box coords (x1, y1, x2, y2).

    Returns:
        np.ndarray: An array of cropped keypoints with the same shape as the input.

    """
    x1, y1 = crop_coords[:2]

    cropped_keypoints = keypoints.copy()
    cropped_keypoints[:, 0] -= x1  # Adjust x coordinates
    cropped_keypoints[:, 1] -= y1  # Adjust y coordinates

    return cropped_keypoints


def get_center_crop_coords(image_shape: tuple[int, int], crop_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return (x_min, y_min, x_max, y_max) in pixels for center crop. Crop is centered in
    image_shape; crop_shape may be smaller than or equal to image dimensions.

    This function gets the center crop coordinates.

    Args:
        image_shape (tuple[int, int]): Original image shape.
        crop_shape (tuple[int, int]): Crop shape.

    Returns:
        tuple[int, int, int, int]: Center crop coordinates.

    """
    height, width = image_shape[:2]
    crop_height, crop_width = crop_shape[:2]

    y_min = (height - crop_height) // 2
    y_max = y_min + crop_height
    x_min = (width - crop_width) // 2
    x_max = x_min + crop_width
    return x_min, y_min, x_max, y_max


def crop(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], x_min: int, y_min: int, x_max: int, y_max: int
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Extract pixel region [x_min:x_max, y_min:y_max]. Bounds: x_min < x_max, y_min < y_max.
    Use for crop transforms or ROI. Same channel count.

    This function crops an image.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image.
        x_min (int): Minimum x coordinate.
        y_min (int): Minimum y coordinate.
        x_max (int): Maximum x coordinate.
        y_max (int): Maximum y coordinate.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Cropped image.

    """
    height, width = img.shape[:2]
    if x_max <= x_min or y_max <= y_min:
        raise ValueError(
            "We should have x_min < x_max and y_min < y_max. But we got"
            f" (x_min = {x_min}, y_min = {y_min}, x_max = {x_max}, y_max = {y_max})",
        )

    if x_min < 0 or x_max > width or y_min < 0 or y_max > height:
        raise ValueError(
            "Values for crop should be non negative and equal or smaller than image sizes"
            f"(x_min = {x_min}, y_min = {y_min}, x_max = {x_max}, y_max = {y_max}, "
            f"height = {height}, width = {width})",
        )

    return img[y_min:y_max, x_min:x_max]


def crop_and_pad(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    crop_params: tuple[int, int, int, int] | None,
    pad_params: tuple[int, int, int, int] | None,
    pad_value: tuple[float, ...] | float | None,
    image_shape: tuple[int, int],
    interpolation: int,
    pad_mode: int,
    keep_size: bool,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Crop and/or pad from crop_params and pad_params. keep_size, interpolation,
    pad_mode, pad_value (scalar or per-channel). Returns resized when keep_size.

    This function crops and pads an image.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image.
        crop_params (tuple[int, int, int, int] | None): Crop parameters.
        pad_params (tuple[int, int, int, int] | None): Pad parameters.
        pad_value (tuple[float, ...] | float | None): Pad value.
        image_shape (tuple[int, int]): Original image shape.
        interpolation (int): Interpolation method.
        pad_mode (int): Pad mode.
        keep_size (bool): Whether to keep the original size.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Cropped and padded image.

    """
    if crop_params is not None and any(i != 0 for i in crop_params):
        img = crop(img, *crop_params)
    if pad_params is not None and any(i != 0 for i in pad_params):
        img = fgeometric.pad_with_params(
            img,
            pad_params[0],
            pad_params[1],
            pad_params[2],
            pad_params[3],
            border_mode=pad_mode,
            value=pad_value,
        )

    if keep_size:
        rows, cols = image_shape[:2]
        return fgeometric.resize(img, (rows, cols), interpolation)

    return img


def _shift_by_pad(rows: np.ndarray, pad_params: tuple[int, int, int, int], x_columns: tuple[int, ...]) -> np.ndarray:
    """Shift rows by the pad offsets; `x_columns` are the columns that hold x, each followed by its y column."""
    top, _, left, _ = pad_params
    shifted = rows.copy()
    for column in x_columns:
        shifted[:, column] += left
        shifted[:, column + 1] += top
    return shifted


def _reaches_image(bboxes: np.ndarray, image_shape: tuple[int, int], bbox_type: Literal["hbb", "obb"]) -> np.ndarray:
    """Return which pixel-space boxes overlap an image of this shape; a rotated box counts by its polygon."""
    height, width = image_shape[:2]
    if bbox_type == "hbb":
        return np.asarray((bboxes[:, 2] > 0) & (bboxes[:, 3] > 0) & (bboxes[:, 0] < width) & (bboxes[:, 1] < height))

    corners = obb_to_polygons(bboxes)
    low, high = corners.min(axis=1), corners.max(axis=1)
    reaches = (high[:, 0] > 0) & (high[:, 1] > 0) & (low[:, 0] < width) & (low[:, 1] < height)
    image_corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], dtype=np.float64)
    for edge in (corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0]):  # separating axes of the rectangle
        box_projection = np.einsum("nkc,nc->nk", corners, edge)
        image_projection = image_corners @ edge.T
        separated = (box_projection.max(axis=1) < image_projection.min(axis=0)) | (
            image_projection.max(axis=0) < box_projection.min(axis=1)
        )
        reaches &= ~separated
    return np.asarray(reaches)


def _restore_source_order(rows: np.ndarray) -> np.ndarray:
    """Sort the source rows (non-negative instance ID in the last column) by ID, so bound masks stay aligned."""
    ids = rows[:, -1]
    source = np.flatnonzero(ids >= 0)
    ordered = rows.copy()
    ordered[source] = rows[source[np.argsort(ids[source], kind="stable")]]
    return ordered


def _inside_image(
    keypoints: np.ndarray, image_shape: tuple[int, int], border_mode: int, origin: tuple[int, int] = (0, 0)
) -> np.ndarray:
    """Return which keypoints lie in the closed pixel-center range of the retained image."""
    rows, cols = image_shape[:2]
    x, y = keypoints[:, 0], keypoints[:, 1]
    if border_mode == cv2.BORDER_REFLECT_101:
        # Compare in the original frame. Shifting either the points or the half-pixel
        # limits in a narrow dtype can move a removed point onto a closed edge.
        left, top = origin
        return np.asarray(
            (x >= np.float64(left - 0.5))
            & (x <= np.float64(left + cols - 0.5))
            & (y >= np.float64(top - 0.5))
            & (y <= np.float64(top + rows - 0.5))
        )
    return np.asarray((x >= -0.5) & (x <= cols - 0.5) & (y >= -0.5) & (y <= rows - 0.5))


def crop_and_pad_bboxes(
    bboxes: np.ndarray,
    crop_params: tuple[int, int, int, int] | None,
    pad_params: tuple[int, int, int, int] | None,
    image_shape: tuple[int, int],
    result_shape: tuple[int, int],
    border_mode: int = cv2.BORDER_CONSTANT,
    bbox_type: Literal["hbb", "obb"] = "hbb",
    copy_id_stride: int = 0,
) -> np.ndarray:
    """Shift bboxes by crop then pad offset; renormalize to result_shape. Supports HBB and
    OBB; clipping/filtering in Compose via clamping_mode.

    This function crops and pads bounding boxes. Supports both HBB and OBB.
    Shifts coordinates, and adds a copy of every box that reaches the cropped image and that a reflect or wrap border
    copies into the padding; boxes that the crop removed keep only their source row.
    Clipping/filtering happens in Compose via clamping_mode.

    Args:
        bboxes (np.ndarray): Array of bounding boxes (HBB or OBB) with any number of columns.
                            First 4 columns are [x_min, y_min, x_max, y_max], rest are preserved.
        crop_params (tuple[int, int, int, int] | None): Crop parameters.
        pad_params (tuple[int, int, int, int] | None): Pad parameters.
        image_shape (tuple[int, int]): Original image shape.
        result_shape (tuple[int, int]): Result image shape.
        border_mode (int): OpenCV border mode of the padding. Default: cv2.BORDER_CONSTANT.
        bbox_type (Literal["hbb", "obb"]): Oriented boxes need it to mirror their angles. Default: "hbb".
        copy_id_stride (int): Number of bound instances, used to give border copies their own IDs. Default: 0.

    Returns:
        np.ndarray: Array of cropped and padded bounding boxes.

    """
    if len(bboxes) == 0:
        return bboxes

    # Denormalize bboxes to pixel coordinates (only first 4 columns)
    denormalized_bboxes = denormalize_bboxes(bboxes, image_shape)

    cropped_shape = image_shape
    if crop_params is not None:
        crop_x, crop_y, crop_x_max, crop_y_max = crop_params
        # Subtract crop values from x and y coordinates
        denormalized_bboxes[:, [0, 2]] -= crop_x
        denormalized_bboxes[:, [1, 3]] -= crop_y
        cropped_shape = (crop_y_max - crop_y, crop_x_max - crop_x)

    if pad_params is not None:

        def pad(rows: np.ndarray) -> np.ndarray:
            return fgeometric.pad_bboxes(
                rows,
                *pad_params,
                border_mode,
                image_shape=cropped_shape,
                bbox_type=bbox_type,
                copy_id_stride=copy_id_stride,
            )

        if crop_params is not None and border_mode in TILED_BORDER_MODES:
            # A box that does not reach the cropped image has no pixels to copy; only its source row moves.
            copied = _reaches_image(denormalized_bboxes, cropped_shape, bbox_type)
            denormalized_bboxes = np.concatenate(
                (pad(denormalized_bboxes[copied]), _shift_by_pad(denormalized_bboxes[~copied], pad_params, (0, 2))),
            )
            if copy_id_stride:
                denormalized_bboxes = _restore_source_order(denormalized_bboxes)
        else:
            denormalized_bboxes = pad(denormalized_bboxes)

    # Normalize bboxes to the result shape (only first 4 columns)
    return normalize_bboxes(denormalized_bboxes, result_shape)


@handle_empty_array("keypoints")
def crop_and_pad_keypoints(
    keypoints: np.ndarray,
    crop_params: tuple[int, int, int, int] | None = None,
    pad_params: tuple[int, int, int, int] | None = None,
    image_shape: tuple[int, int] = (0, 0),
    result_shape: tuple[int, int] = (0, 0),
    keep_size: bool = False,
    border_mode: int = cv2.BORDER_CONSTANT,
    copy_id_stride: int = 0,
) -> np.ndarray:
    """Shift keypoint (x,y) by crop then pad; optional keep_size scaling. crop_params,
    pad_params, image_shape, result_shape define the geometry. A reflect or wrap border adds a copy of every
    keypoint, taking the cropped image as the one that is padded.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (N, 4+) where each row is (x, y, angle, scale, ...).
        crop_params (tuple[int, int, int, int] | None): Crop parameters [crop_x1, crop_y1, ...].
        pad_params (tuple[int, int, int, int] | None): Pad parameters [top, bottom, left, right].
        image_shape (tuple[int, int]): Original image shape (rows, cols).
        result_shape (tuple[int, int]): Result image shape (rows, cols).
        keep_size (bool): Whether to keep the original size.
        border_mode (int): OpenCV border mode of the padding. Default: cv2.BORDER_CONSTANT.
        copy_id_stride (int): Number of bound instances, used to give border copies their own IDs. Default: 0.

    Returns:
        np.ndarray: Array of transformed keypoints; border copies add rows.

    """
    cropped_shape = image_shape
    origin = (0, 0)
    if crop_params is not None:
        crop_x1, crop_y1, crop_x2, crop_y2 = crop_params
        origin = (crop_x1, crop_y1)
        cropped_shape = (crop_y2 - crop_y1, crop_x2 - crop_x1)

    if (
        origin != (0, 0)
        and pad_params is not None
        and any(pad_params)
        and border_mode == cv2.BORDER_REFLECT_101
        and not copy_id_stride
    ):
        transformed_keypoints = _pad_reflect101_free(
            keypoints,
            cropped_shape,
            pad_params,
            grid=None,
            window=None,
            copied=_inside_image(keypoints, cropped_shape, border_mode, origin),
            crop_origin=origin,
        )
    else:
        transformed_keypoints = keypoints.copy()
        if crop_params is not None:
            transformed_keypoints[:, 0] -= origin[0]
            transformed_keypoints[:, 1] -= origin[1]
        if pad_params is not None:
            # Bound points follow their box's copies, even when the point itself was cropped out.
            copied = (
                _inside_image(transformed_keypoints, cropped_shape, border_mode)
                if crop_params is not None and border_mode in TILED_BORDER_MODES and not copy_id_stride
                else None
            )
            transformed_keypoints = fgeometric.pad_keypoints(
                transformed_keypoints,
                *pad_params,
                border_mode,
                image_shape=cropped_shape,
                copy_id_stride=copy_id_stride,
                copied=copied,
            )

    rows, cols = image_shape[:2]
    result_rows, result_cols = result_shape[:2]

    if keep_size and (result_cols != cols or result_rows != rows):
        scale_x = cols / result_cols
        scale_y = rows / result_rows
        return fgeometric.keypoints_scale(transformed_keypoints, scale_x, scale_y)

    return transformed_keypoints


def volume_crop_yx(
    volume: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Crop volume (D, H, W[, C]) along Y and X only; depth unchanged. Validates bounds;
    returns volume[:, y_min:y_max, x_min:x_max].

    Args:
        volume (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input volume with shape (D, H, W) or (D,
            H, W, C).
        x_min (int): Minimum width coordinate.
        y_min (int): Minimum height coordinate.
        x_max (int): Maximum width coordinate.
        y_max (int): Maximum height coordinate.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Cropped volume (D, H_new, W_new, [C]).

    Raises:
        ValueError: If crop coordinates are invalid.

    """
    volume_shape = get_volume_shape(volume)
    _, height, width = volume_shape
    if x_max <= x_min or y_max <= y_min:
        raise ValueError(
            "Crop coordinates must satisfy min < max. Got: "
            f"(x_min={x_min}, y_min={y_min}, x_max={x_max}, y_max={y_max})",
        )

    if x_min < 0 or y_min < 0 or x_max > width or y_max > height:
        raise ValueError(
            "Crop coordinates must be within image dimensions (H, W). Got: "
            f"(x_min={x_min}, y_min={y_min}, x_max={x_max}, y_max={y_max}) "
            f"for volume shape {volume_shape}",
        )

    # Crop along H (axis 1) and W (axis 2)
    return volume[:, y_min:y_max, x_min:x_max]


def pad_along_axes(
    arr: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    h_axis: int,
    w_axis: int,
    border_mode: int,
    pad_value: float | Sequence[float] = 0,
) -> np.ndarray:
    """Pad array along height (H) and width (W) axes via np.pad. Params: pad_top/bottom/
    left/right, h_axis, w_axis, border_mode, pad_value (scalar or sequence).

    Args:
        arr (np.ndarray): Input array.
        pad_top (int): Padding added to the top (start of H axis).
        pad_bottom (int): Padding added to the bottom (end of H axis).
        pad_left (int): Padding added to the left (start of W axis).
        pad_right (int): Padding added to the right (end of W axis).
        h_axis (int): Index of the height axis (Y).
        w_axis (int): Index of the width axis (X).
        border_mode (int): OpenCV border mode.
        pad_value (float | Sequence[float]): Value for constant padding.

    Returns:
        np.ndarray: Padded array.

    Raises:
        ValueError: If border_mode is unsupported or axis indices are out of bounds.

    """
    ndim = arr.ndim
    if not (0 <= h_axis < ndim and 0 <= w_axis < ndim):
        raise ValueError(f"Axis indices {h_axis}, {w_axis} are out of bounds for array with {ndim} dimensions.")
    if h_axis == w_axis:
        raise ValueError(f"Height axis {h_axis} and width axis {w_axis} cannot be the same.")

    mode_map = {
        cv2.BORDER_CONSTANT: "constant",
        cv2.BORDER_REPLICATE: "edge",
        cv2.BORDER_REFLECT: "symmetric",
        cv2.BORDER_REFLECT_101: "reflect",
        cv2.BORDER_WRAP: "wrap",
    }
    if border_mode not in mode_map:
        raise ValueError(f"Unsupported border_mode: {border_mode}")
    np_mode = mode_map[border_mode]

    pad_width = [(0, 0)] * ndim  # Initialize padding for all dimensions
    pad_width[h_axis] = (pad_top, pad_bottom)
    pad_width[w_axis] = (pad_left, pad_right)

    kwargs: dict[str, Any] = {"mode": np_mode}
    # Add constant_values only if mode is constant
    if np_mode == "constant":
        kwargs["constant_values"] = pad_value

    return np.pad(arr, pad_width, **kwargs)
