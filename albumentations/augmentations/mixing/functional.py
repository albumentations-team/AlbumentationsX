"""Functional implementations for image mixing operations.

This module provides utility functions for blending and combining images,
such as copy-and-paste operations with masking.
"""

import random
from collections.abc import Sequence
from typing import Any, Literal, NotRequired, TypedDict, cast
from warnings import warn

import cv2
import numpy as np
from albucore import convert_dtype
from numpy.typing import NDArray

import albumentations.augmentations.geometric.functional as fgeometric
from albumentations.augmentations.crops.transforms import Crop
from albumentations.augmentations.dropout.functional import CV2_MAX_CHANNELS
from albumentations.augmentations.geometric.resize import LetterBox, SmallestMaxSize
from albumentations.augmentations.utils import cycle_to_channels
from albumentations.core.bbox_utils import BboxProcessor, denormalize_bboxes, normalize_bboxes
from albumentations.core.composition import (
    _BBOX_INSTANCE_ID,
    _KP_INSTANCE_ID,
    Compose,
)
from albumentations.core.keypoints_utils import KeypointsProcessor
from albumentations.core.type_definitions import (
    NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS,
    NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS,
    FullInterpolationType,
)


# Type definition for a processed mosaic item
class ProcessedMosaicItem(TypedDict):
    """Preprocessed Mosaic cell with image and mask aliases, instance masks, bboxes, and keypoints.

    The optional `additional_images` and `additional_masks` mappings hold each active alias's own array.
    """

    image: np.ndarray
    additional_images: NotRequired[dict[str, np.ndarray]]
    additional_masks: NotRequired[dict[str, np.ndarray]]
    mask: NotRequired[np.ndarray | None]
    masks: NotRequired[np.ndarray | None]  # (N, H, W) instance masks aligned with item image
    bboxes: NotRequired[np.ndarray | None]
    keypoints: NotRequired[np.ndarray | None]


def donors_fitting_channels(donors: list[Any], image_channels: set[int], transform_name: str) -> list[Any]:
    """Drop donors whose image cannot be pasted onto every image target, with a warning for each."""
    fitting = []
    for donor in donors:
        image = donor.get("image") if isinstance(donor, dict) else None
        channels = None if image is None else 1 if image.ndim == 2 else image.shape[-1]
        # A donor without an image is judged by the caller; a grayscale donor broadcasts over one channel count.
        if channels is None or image_channels <= {channels} or (channels == 1 and len(image_channels) == 1):
            fitting.append(donor)
        else:
            warn(
                f"{transform_name} skipped a donor whose image has {channels} channels, "
                f"image targets have {sorted(image_channels)}.",
                UserWarning,
                stacklevel=4,
            )
    return fitting


def copy_and_paste_blend(
    base_image: np.ndarray,
    overlay_image: np.ndarray,
    overlay_mask: np.ndarray,
    offset: tuple[int, int],
    *,
    inplace: bool = False,
) -> np.ndarray:
    """Copy overlay pixels onto the base image where mask > 0, at the given (y, x) offset.
    Overlay and mask must have the same height and width; a grayscale overlay may omit the channel axis.

    This function copies pixels from the overlay image to the base image only where
    the mask has non-zero values. The overlay is placed at the specified offset
    from the top-left corner of the base image.

    Args:
        base_image (np.ndarray): The destination image.
        overlay_image (np.ndarray): The source image containing pixels to copy.
        overlay_mask (np.ndarray): Binary mask indicating which pixels to copy from the overlay.
            Pixels are copied where mask > 0.
        offset (tuple[int, int]): The (y, x) offset specifying where to place the
            top-left corner of the overlay relative to the base image.
        inplace (bool): Write into base_image, which must then be C-contiguous. Default: False.

    Returns:
        np.ndarray: The blended image with the overlay applied to the base image.

    """
    y_offset, x_offset = offset
    blended_image = base_image if inplace else base_image.copy()
    paste = overlay_mask > 0
    if paste.ndim == 3 and paste.shape[-1] == 1:
        paste = paste[..., 0]
    if overlay_image.ndim < base_image.ndim:  # a grayscale overlay may be (H, W)
        overlay_image = overlay_image[..., np.newaxis]
    height, width = paste.shape[:2]
    region = blended_image[y_offset : y_offset + height, x_offset : x_offset + width]

    # OpenCV needs the whole overlay inside the base image with the same dtype and channels.
    if (
        overlay_image.shape == region.shape
        and paste.shape == region.shape[:2]
        and overlay_image.dtype == region.dtype
        and region.dtype in (np.uint8, np.float16, np.float32)
        and (region.ndim == 2 or region.shape[-1] <= CV2_MAX_CHANNELS)
    ):
        cv2.copyTo(overlay_image, paste.view(np.uint8), region)
    else:
        rows, columns = np.nonzero(paste)[:2]
        blended_image[rows + y_offset, columns + x_offset] = overlay_image[rows, columns]
    return blended_image


def combine_copy_paste_bboxes(
    bboxes: np.ndarray,
    paste_alpha: np.ndarray | None,
    paste_surviving_indices: np.ndarray | None,
    paste_surviving_ids_ordered: list[int] | None,
    paste_bboxes: np.ndarray | None,
    bbox_label_fields: Sequence[str],
    occluded_ids: np.ndarray,
    occluded_bboxes: np.ndarray,
    primary_instance_count: int | None,
) -> np.ndarray:
    """Refit partly occluded primary boxes, filter them by surviving instances, append usable donor boxes, and re-stamp
    bound instance IDs densely.
    """
    if paste_alpha is None:
        return bboxes
    if occluded_ids.size:
        bboxes = _refit_occluded_bboxes(
            bboxes, occluded_ids, occluded_bboxes, primary_instance_count, bbox_label_fields
        )
    surviving = _select_copy_paste_bboxes(
        bboxes, paste_surviving_indices, paste_surviving_ids_ordered, bbox_label_fields
    )
    combined = _append_copy_paste_annotations(surviving, paste_bboxes)
    if _BBOX_INSTANCE_ID in bbox_label_fields and combined.size > 0:
        id_col = combined.shape[1] - len(bbox_label_fields) + bbox_label_fields.index(_BBOX_INSTANCE_ID)
        combined[:, id_col] = np.arange(combined.shape[0], dtype=combined.dtype)
    return combined


def _refit_occluded_bboxes(
    bboxes: np.ndarray,
    occluded_ids: np.ndarray,
    occluded_bboxes: np.ndarray,
    primary_instance_count: int | None,
    bbox_label_fields: Sequence[str],
) -> np.ndarray:
    """Replace the coordinates of the rows whose instance ID is in the sorted `occluded_ids`. Without instance binding
    the ID is the row position, which names an instance only when there is one box per mask.
    """
    if _BBOX_INSTANCE_ID in bbox_label_fields and bboxes.size:
        id_col = bboxes.shape[1] - len(bbox_label_fields) + bbox_label_fields.index(_BBOX_INSTANCE_ID)
        ids = bboxes[:, id_col].astype(np.int64, copy=False)
    elif len(bboxes) == primary_instance_count:
        ids = np.arange(len(bboxes))
    else:
        return bboxes
    rows = np.isin(ids, occluded_ids)
    refitted = bboxes.copy()
    refitted[rows, :4] = occluded_bboxes[np.searchsorted(occluded_ids, ids[rows])]
    return refitted


def _select_copy_paste_bboxes(
    bboxes: np.ndarray,
    paste_surviving_indices: np.ndarray | None,
    paste_surviving_ids_ordered: list[int] | None,
    bbox_label_fields: Sequence[str],
) -> np.ndarray:
    if paste_surviving_indices is None or bboxes.size == 0:
        return bboxes
    if _BBOX_INSTANCE_ID not in bbox_label_fields:
        return bboxes[paste_surviving_indices[paste_surviving_indices < len(bboxes)]]
    id_col = bboxes.shape[1] - len(bbox_label_fields) + bbox_label_fields.index(_BBOX_INSTANCE_ID)
    surviving_ids = [] if paste_surviving_ids_ordered is None else paste_surviving_ids_ordered
    return bboxes[np.isin(bboxes[:, id_col].astype(np.int64, copy=False), np.asarray(surviving_ids, dtype=np.int64))]


def _append_copy_paste_annotations(existing: np.ndarray, pasted: np.ndarray | None) -> np.ndarray:
    if pasted is None or pasted.size == 0:
        return existing
    return pasted if existing.size == 0 else np.concatenate([existing, pasted], axis=0)


def combine_copy_paste_keypoints(
    keypoints: np.ndarray,
    paste_alpha: np.ndarray | None,
    paste_keypoints: np.ndarray | None,
    paste_surviving_indices: np.ndarray | None,
    paste_surviving_ids_ordered: list[int] | None,
    paste_primary_instance_count: int | None,
    paste_instance_ids: list[int] | None,
    keypoint_label_fields: Sequence[str],
) -> np.ndarray:
    """Filter primary keypoints by selected surviving instances, append usable donor keypoints, and rebase bound IDs densely for alignment."""
    if paste_alpha is None:
        return keypoints
    surviving = _select_copy_paste_keypoints(
        keypoints,
        paste_surviving_indices,
        paste_surviving_ids_ordered,
        paste_primary_instance_count,
        keypoint_label_fields,
    )
    combined = _append_copy_paste_annotations(surviving, paste_keypoints)
    if _KP_INSTANCE_ID in keypoint_label_fields and combined.size > 0:
        _restamp_copy_paste_keypoint_ids(
            combined, keypoint_label_fields, paste_surviving_ids_ordered, paste_instance_ids
        )
    return combined


def _select_copy_paste_keypoints(
    keypoints: np.ndarray,
    paste_surviving_indices: np.ndarray | None,
    paste_surviving_ids_ordered: list[int] | None,
    paste_primary_instance_count: int | None,
    keypoint_label_fields: Sequence[str],
) -> np.ndarray:
    if paste_surviving_indices is None or keypoints.size == 0:
        return keypoints
    if _KP_INSTANCE_ID in keypoint_label_fields:
        id_col = keypoints.shape[1] - len(keypoint_label_fields) + keypoint_label_fields.index(_KP_INSTANCE_ID)
        surviving_ids = [] if paste_surviving_ids_ordered is None else paste_surviving_ids_ordered
        return keypoints[
            np.isin(keypoints[:, id_col].astype(np.int64, copy=False), np.asarray(surviving_ids, dtype=np.int64))
        ]
    if paste_primary_instance_count is None or keypoints.shape[0] != paste_primary_instance_count:
        return keypoints
    survivor_idx = np.asarray(paste_surviving_indices)
    if survivor_idx.size == 0:
        return keypoints[:0]
    return keypoints[survivor_idx] if survivor_idx.min() >= 0 and survivor_idx.max() < keypoints.shape[0] else keypoints


def _restamp_copy_paste_keypoint_ids(
    keypoints: np.ndarray,
    keypoint_label_fields: Sequence[str],
    paste_surviving_ids_ordered: list[int] | None,
    paste_instance_ids: list[int] | None,
) -> None:
    id_col = keypoints.shape[1] - len(keypoint_label_fields) + keypoint_label_fields.index(_KP_INSTANCE_ID)
    old_ids = (paste_surviving_ids_ordered or []) + (paste_instance_ids or [])
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(old_ids)}
    keypoints[:, id_col] = np.asarray(
        [old_to_new.get(int(old_id), int(old_id)) for old_id in keypoints[:, id_col]], dtype=keypoints.dtype
    )


def assemble_mosaic_keypoints(
    keypoints: np.ndarray,
    processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
    mosaic_survival: dict[str, Any] | None,
    keypoint_processor: BboxProcessor | KeypointsProcessor | None,
    target_size: tuple[int, int],
) -> np.ndarray:
    """Gather shifted Mosaic keypoints, retain bbox-surviving bound instances or in-canvas unbound points, and preserve row layout."""
    shifted = [
        cell_keypoints
        for cell_data in processed_cells.values()
        if (cell_keypoints := cell_data.get("keypoints")) is not None and np.asarray(cell_keypoints).size > 0
    ]
    if not shifted:
        return np.empty((0, keypoints.shape[1]), dtype=keypoints.dtype)
    combined = np.concatenate(shifted, axis=0)
    label_fields = (
        keypoint_processor.params.label_fields
        if isinstance(keypoint_processor, KeypointsProcessor) and keypoint_processor.params.label_fields
        else []
    )
    if _KP_INSTANCE_ID in label_fields:
        if mosaic_survival is None or mosaic_survival.get("surviving_instance_ids") is None:
            return combined
        id_col = combined.shape[1] - len(label_fields) + label_fields.index(_KP_INSTANCE_ID)
        surviving_ids = mosaic_survival["surviving_instance_ids"]
        keep = np.fromiter(
            (int(instance_id) in surviving_ids for instance_id in combined[:, id_col]), bool, len(combined)
        )
        return combined[keep]
    target_h, target_w = target_size
    keep = (combined[:, 0] >= 0) & (combined[:, 0] < target_w) & (combined[:, 1] >= 0) & (combined[:, 1] < target_h)
    return combined[keep]


def _soft_blend_clip_high(base_image: np.ndarray, donor_image: np.ndarray) -> float:
    """Choose the upper clip for soft alpha blends: 255 for uint8 inputs, and for floats either 1.0 or 255.0 based on
    observed max channel values.
    """
    if base_image.dtype == np.uint8:
        return 255.0
    max_val = max(float(np.max(base_image)), float(np.max(donor_image)))
    return 255.0 if max_val > 1.0 + 1e-3 else 1.0


def blend_images_using_alpha(
    base_image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    donor_image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    alpha: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Blend donor pixels onto base image using a float alpha mask, doing a hard copy where alpha == 1 and linear blend elsewhere.

    Args:
        base_image (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Target image (H, W, C).
        donor_image (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Source image, same shape as base_image.
        alpha (np.ndarray): Float mask (H, W) in [0, 1]. 1 = full donor, 0 = full base.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Blended image, same shape and dtype as base_image.

    """
    img_dtype = base_image.dtype

    if cv2.countNonZero(alpha) == cv2.countNonZero((alpha == 1).view(np.uint8)):
        return copy_and_paste_blend(base_image, donor_image, alpha, (0, 0))

    alpha_3d = alpha[..., np.newaxis].astype(np.float32)
    blended: NDArray[np.float32]
    if img_dtype == np.float32:
        blended = np.subtract(donor_image, base_image, dtype=np.float32)
        np.multiply(blended, alpha_3d, out=blended)
        np.add(blended, base_image, out=blended)
    else:
        blended = np.multiply(convert_dtype(donor_image, np.float32, max_value=1), alpha_3d)
        np.add(
            blended,
            convert_dtype(base_image, np.float32, max_value=1) * (1.0 - alpha_3d),
            out=blended,
        )
    clip_high = _soft_blend_clip_high(base_image, donor_image)
    result = np.clip(blended, 0, clip_high)
    if img_dtype == np.uint8:
        return result.astype(np.uint8)
    return convert_dtype(result, img_dtype)


def create_copy_paste_alpha(
    instance_masks: np.ndarray,
    blend_mode: str,
    blend_sigma: float,
) -> np.ndarray:
    """Create a float alpha mask from the union of selected instance masks, with optional Gaussian blur for soft edges at boundaries.

    Args:
        instance_masks (np.ndarray): (K, H, W) binary masks of instances to paste.
        blend_mode (str): "hard" for binary alpha, "gaussian" for soft edges.
        blend_sigma (float): Sigma for gaussian blur (only used when blend_mode="gaussian").

    Returns:
        np.ndarray: Float alpha mask (H, W) in [0, 1].

    """
    alpha = np.any(instance_masks > 0, axis=0).astype(np.float32)

    if blend_mode == "gaussian" and blend_sigma > 0:
        kernel_size = int(np.ceil(blend_sigma * 6)) | 1
        alpha = cast("NDArray[np.float32]", cv2.GaussianBlur(alpha, (kernel_size, kernel_size), blend_sigma))
        np.clip(alpha, 0, 1, out=alpha)
        # Drop numerical halo so low-opacity tails outside the true mask do not count as paste/occlusion.
        alpha[alpha < 1e-3] = 0.0

    return alpha


def compute_instance_visibility(
    existing_masks: np.ndarray,
    paste_mask: np.ndarray,
) -> np.ndarray:
    """For each existing instance mask, compute the fraction of original foreground pixels that remain outside the
    pasted binary union for CopyAndPaste survivor logic.

    Args:
        existing_masks (np.ndarray): (N, H, W) binary masks of existing instances.
        paste_mask (np.ndarray): (H, W) binary mask of the pasted instance union (opaque region).

    Returns:
        np.ndarray: (N,) array of visibility ratios in [0, 1]. 1.0 = fully visible, 0.0 = fully occluded.

    """
    # uint8 masks need no binarization: countNonZero and `& 255` accept any nonzero foreground value.
    binary_masks = np.ascontiguousarray(
        existing_masks if existing_masks.dtype == np.uint8 else existing_masks > 0, dtype=np.uint8
    )
    opaque_region = np.ascontiguousarray(paste_mask > 0, dtype=np.uint8) * np.uint8(255)
    overlap = np.empty_like(opaque_region)
    visibility = np.empty(existing_masks.shape[0], dtype=np.float64)

    for mask_idx, instance_mask in enumerate(binary_masks):
        original_area = cv2.countNonZero(instance_mask)
        if original_area == 0:
            visibility[mask_idx] = 1.0
            continue

        cv2.bitwise_and(instance_mask, opaque_region, dst=overlap)
        occluded_area = cv2.countNonZero(overlap)
        visibility[mask_idx] = (original_area - occluded_area) / original_area

    return visibility


def compute_visible_bboxes(
    existing_masks: np.ndarray,
    paste_mask: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Box the pixels of selected instance masks that the pasted objects do not cover, for CopyAndPaste.

    Args:
        existing_masks (np.ndarray): (N, H, W) binary masks of existing instances.
        paste_mask (np.ndarray): (H, W) binary mask of the pasted instance union (opaque region).
        indices (np.ndarray): (K,) rows of `existing_masks` that keep at least one pixel.

    Returns:
        np.ndarray: (K, 4) float32 `x_min, y_min, x_max, y_max` normalized to the image size.

    """
    height, width = paste_mask.shape
    outside = np.ascontiguousarray(paste_mask == 0, dtype=np.uint8) * np.uint8(255)
    visible = np.empty_like(outside)
    bboxes = np.empty((len(indices), 4), dtype=np.float32)

    for row, index in enumerate(indices):
        instance_mask = existing_masks[index]
        if instance_mask.dtype != np.uint8:
            instance_mask = instance_mask > 0
        cv2.bitwise_and(np.ascontiguousarray(instance_mask, dtype=np.uint8), outside, dst=visible)
        # Objects span few rows, so boxing that band is faster than cv2.boundingRect on the whole mask.
        rows = np.flatnonzero(visible.max(axis=1))
        y_min, y_max = rows[0], rows[-1] + 1
        x_min, _, box_width, _ = cv2.boundingRect(visible[y_min:y_max])
        bboxes[row] = x_min, y_min, x_min + box_width, y_max

    bboxes /= (width, height, width, height)
    return bboxes


def compute_hidden_by_later_donors(
    footprints: np.ndarray,
    windows: list[tuple[slice, slice]],
    min_visibility: float,
) -> tuple[list[int], dict[int, tuple[np.ndarray, bool]]]:
    """Compare each pasted footprint with the union of those pasted after it, for CopyAndPaste.

    Args:
        footprints (np.ndarray): (K, H, W) uint8 donor footprints of 0 and 1, in paste order.
        windows (list[tuple[slice, slice]]): Row and column slices that hold each footprint. Only they are scanned.
        min_visibility (float): Smallest visible fraction of its footprint that keeps a donor.

    Returns:
        tuple[list[int], dict[int, tuple[np.ndarray, bool]]]: Indices of the kept donors in paste order, and for
            each kept donor that lost pixels the hidden pixels inside its window and whether any pixel stays visible.

    """
    covered = np.zeros_like(footprints[0])
    covered[windows[-1]] = footprints[-1][windows[-1]]
    kept = [len(footprints) - 1]
    hidden_by_index: dict[int, tuple[np.ndarray, bool]] = {}
    for index in range(len(footprints) - 2, -1, -1):
        footprint = footprints[index][windows[index]]
        below = covered[windows[index]]
        hidden = cv2.bitwise_and(footprint, below)
        hidden_area = cv2.countNonZero(hidden)
        cv2.bitwise_or(below, footprint, dst=below)
        if hidden_area:
            area = cv2.countNonZero(footprint)
            if (area - hidden_area) / area < min_visibility:
                continue
            hidden_by_index[index] = hidden, hidden_area < area
        kept.append(index)
    return kept[::-1], hidden_by_index


def calculate_mosaic_center_point(
    grid_yx: tuple[int, int],
    cell_shape: tuple[int, int],
    target_size: tuple[int, int],
    center_range: tuple[float, float],
    py_random: random.Random,
) -> tuple[int, int]:
    """Compute mosaic crop center by sampling in the valid zone so target_size crop overlaps
    all grid cells. center_range and py_random control proportional sampling.

    Ensures the center point allows a crop of target_size to overlap
    all grid cells, applying randomness based on center_range proportionally
    within the valid region where the center can lie.

    Args:
        grid_yx (tuple[int, int]): The (rows, cols) of the mosaic grid.
        cell_shape (tuple[int, int]): Shape of each cell in the mosaic grid.
        target_size (tuple[int, int]): The final output (height, width).
        center_range (tuple[float, float]): Range [0.0-1.0] for sampling center proportionally
                                            within the valid zone.
        py_random (random.Random): Random state instance.

    Returns:
        tuple[int, int]: The calculated (x, y) center point relative to the
                         top-left of the conceptual large grid.

    """
    rows, cols = grid_yx
    cell_h, cell_w = cell_shape
    target_h, target_w = target_size

    large_grid_h = rows * cell_h
    large_grid_w = cols * cell_w

    # The center must be far enough from edges so the crop window fits
    min_cx = target_w // 2
    max_cx = large_grid_w - (target_w + 1) // 2
    min_cy = target_h // 2
    max_cy = large_grid_h - (target_h + 1) // 2

    valid_w = max_cx - min_cx + 1
    valid_h = max_cy - min_cy + 1

    # Sample relative position within the valid range using center_range
    rel_x = py_random.uniform(*center_range)
    rel_y = py_random.uniform(*center_range)

    # Add the minimum bound to shift the range start
    center_x = min_cx + int(valid_w * rel_x)
    center_y = min_cy + int(valid_h * rel_y)

    # (This clip is mostly a safety measure, shouldn't be needed with correct int conversion)
    center_x = max(min_cx, min(center_x, max_cx))
    center_y = max(min_cy, min(center_y, max_cy))

    return center_x, center_y


def calculate_cell_placements(
    grid_yx: tuple[int, int],
    cell_shape: tuple[int, int],
    target_size: tuple[int, int],
    center_xy: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    """Compute cell placements by clipping grid lines to the crop window. Returns list of
    (x_min, y_min, x_max, y_max) per cell on the output canvas.

    Args:
        grid_yx (tuple[int, int]): The (rows, cols) of the mosaic grid.
        cell_shape (tuple[int, int]): Shape of each cell in the mosaic grid.
        target_size (tuple[int, int]): The final output (height, width).
        center_xy (tuple[int, int]): The calculated (x, y) center of the final crop window,
                                        relative to the top-left of the conceptual large grid.

    Returns:
        list[tuple[int, int, int, int]]:
            A list containing placement coordinates `(x_min, y_min, x_max, y_max)`
            for each resulting cell part on the final output canvas.

    """
    rows, cols = grid_yx
    cell_h, cell_w = cell_shape
    target_h, target_w = target_size
    center_x, center_y = center_xy

    y_coords_large = np.arange(rows + 1) * cell_h
    x_coords_large = np.arange(cols + 1) * cell_w

    crop_x_min = center_x - target_w // 2
    crop_y_min = center_y - target_h // 2
    crop_x_max = crop_x_min + target_w
    crop_y_max = crop_y_min + target_h

    def _clip_coords(coords: np.ndarray, min_val: int, max_val: int) -> np.ndarray:
        clipped_coords = np.clip(coords, min_val, max_val)
        # Subtract min_val to convert absolute clipped coordinates
        # into coordinates relative to the crop window's origin (min_val becomes 0).
        return np.unique(clipped_coords) - min_val

    y_coords_clipped = _clip_coords(y_coords_large, crop_y_min, crop_y_max)
    x_coords_clipped = _clip_coords(x_coords_large, crop_x_min, crop_x_max)

    num_x_intervals = len(x_coords_clipped) - 1
    num_y_intervals = len(y_coords_clipped) - 1
    result = []

    for y_idx in range(num_y_intervals):
        y_min = y_coords_clipped[y_idx]
        y_max = y_coords_clipped[y_idx + 1]
        for x_idx in range(num_x_intervals):
            x_min = x_coords_clipped[x_idx]
            x_max = x_coords_clipped[x_idx + 1]
            result.append((int(x_min), int(y_min), int(x_max), int(y_max)))

    return result


def _check_data_compatibility(
    primary_data: np.ndarray | None,
    item_data: np.ndarray | None,
    data_key: Literal["image", "mask"],
) -> tuple[bool, str | None]:  # Returns (is_compatible, error_message)
    """Check if item_data dimensions and channels match primary_data. Returns (ok, error_msg);
    used to validate mosaic/mixup additional items.
    """
    if item_data is None:
        is_required = data_key == "image"
        return not is_required, "Item is missing required key 'image'" if is_required else None

    if primary_data is None:  # No primary data to compare against
        return True, None

    # Both primary and item data exist, compare them
    primary_ndim = primary_data.ndim
    item_ndim = item_data.ndim

    # Special handling for masks: allow 2D masks from metadata to be compatible with 3D primary masks with 1 channel
    # Primary is always 3D after Compose preprocessing, but metadata items might have 2D masks
    if data_key == "mask" and item_ndim == 2 and primary_data.shape[-1] == 1:
        return True, None

    if primary_ndim != item_ndim:
        return False, (
            f"Item '{data_key}' has {item_ndim} dimensions, but primary has {primary_ndim}. "
            f"Primary shape: {primary_data.shape}, Item shape: {item_data.shape}"
        )

    primary_channels = primary_data.shape[-1]
    item_channels = item_data.shape[-1]
    if primary_channels != item_channels:
        return False, (
            f"Item '{data_key}' has {item_channels} channels, but primary has {primary_channels}. "
            f"Primary shape: {primary_data.shape}, Item shape: {item_data.shape}"
        )

    # Dimensions match (either both 2D or both 3D with same channels)
    return True, None


def filter_valid_metadata(
    metadata_input: Sequence[dict[str, Any]] | None,
    metadata_key_name: str,
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Filter metadata dicts to those compatible with primary data (image/mask dimensions and
    channels). Uses _check_data_compatibility; warns and skips invalid items.
    """
    if not isinstance(metadata_input, Sequence):
        warn(
            f"Metadata under key '{metadata_key_name}' is not a Sequence (e.g., list or tuple). "
            f"Returning empty list for additional items.",
            UserWarning,
            stacklevel=3,
        )
        return []

    valid_items = []
    primary_image = data.get("image")
    primary_mask = data.get("mask")

    for i, item in enumerate(metadata_input):
        if not isinstance(item, dict):
            warn(
                f"Item at index {i} in '{metadata_key_name}' is not a dict and will be skipped.",
                UserWarning,
                stacklevel=4,
            )
            continue

        item_is_valid = True  # Assume valid initially
        for target_key, primary_target_data in [
            ("image", primary_image),
            ("mask", primary_mask),
        ]:
            item_target_data = item.get(target_key)

            is_compatible, error_msg = _check_data_compatibility(
                primary_target_data,
                item_target_data,
                cast("Literal['image', 'mask']", target_key),
            )

            if not is_compatible:
                msg = (
                    f"Item at index {i} in '{metadata_key_name}' skipped due "
                    f"to incompatibility in '{target_key}': {error_msg}"
                )
                warn(msg, UserWarning, stacklevel=4)
                item_is_valid = False
                break  # Stop checking other targets for this item

        if item_is_valid:
            valid_items.append(item)

    return valid_items


def assign_items_to_grid_cells(
    num_items: int,
    cell_placements: list[tuple[int, int, int, int]],
    py_random: random.Random,
) -> dict[tuple[int, int, int, int], int]:
    """Assign primary (index 0) to largest-area placement; remaining items randomly to others.
    Returns mapping from (x1,y1,x2,y2) to item index.

    Assigns the primary item (index 0) to the placement with the largest area,
    and assigns the remaining items (indices 1 to num_items-1) randomly to the
    remaining placements.

    Args:
        num_items (int): The total number of items to assign (primary + additional + replicas).
        cell_placements (list[tuple[int, int, int, int]]): List of placement
                                coords (x1, y1, x2, y2) for cells to be filled.
        py_random (random.Random): Random state instance.

    Returns:
        dict[tuple[int, int, int, int], int]: Dict mapping placement coords (x1, y1, x2, y2)
                                            to assigned item index.

    """
    if not cell_placements:
        return {}

    # Find the placement tuple with the largest area for primary assignment
    primary_placement = max(
        cell_placements,
        key=lambda coords: (coords[2] - coords[0]) * (coords[3] - coords[1]),
    )

    placement_to_item_index: dict[tuple[int, int, int, int], int] = {
        primary_placement: 0,
    }

    # Use list comprehension for potentially better performance
    remaining_placements = [coords for coords in cell_placements if coords != primary_placement]

    # Indices for additional/replicated items start from 1
    remaining_item_indices = list(range(1, num_items))
    py_random.shuffle(remaining_item_indices)

    num_to_assign = min(len(remaining_placements), len(remaining_item_indices))
    for i in range(num_to_assign):
        placement_to_item_index[remaining_placements[i]] = remaining_item_indices[i]

    return placement_to_item_index


def _ensure_mosaic_bbox_binding_fields(item: dict[str, Any], required_labels: Sequence[str]) -> None:
    if not required_labels:
        return
    arr = item["bboxes"]
    n_rows = len(arr) if isinstance(arr, np.ndarray) else len(np.asarray(arr))
    if _BBOX_INSTANCE_ID in required_labels and _BBOX_INSTANCE_ID not in item:
        item[_BBOX_INSTANCE_ID] = list(range(n_rows))
    for field in required_labels:
        if field.startswith("_ibl_bbox_") and field not in item:
            user_key = field.removeprefix("_ibl_bbox_")
            if user_key in item:
                item[field] = item[user_key]


def _ensure_mosaic_keypoint_binding_fields(item: dict[str, Any], required_labels: Sequence[str]) -> None:
    if not required_labels:
        return
    kps = np.asarray(item["keypoints"])
    n_kp = kps.shape[0]
    if _KP_INSTANCE_ID in required_labels and _KP_INSTANCE_ID not in item:
        item[_KP_INSTANCE_ID] = [0] * n_kp
    for field in required_labels:
        if field.startswith("_ibl_kp_") and field not in item:
            user_key = field.removeprefix("_ibl_kp_")
            if user_key in item:
                item[field] = item[user_key]


def mosaic_label_defect(
    item: dict[str, Any],
    processor: BboxProcessor | KeypointsProcessor | None,
    data_key: str,
) -> str | None:
    """Say why the labels of one donor's `data_key` annotations are unusable, or return None."""
    if processor is None or item.get(data_key) is None:
        return None
    required_labels = processor.params.label_fields or []
    item = dict(item)
    if data_key == "bboxes":
        _ensure_mosaic_bbox_binding_fields(item, required_labels)
    else:
        _ensure_mosaic_keypoint_binding_fields(item, required_labels)
    rows = (len(item[data_key]),)
    unusable = [field for field in required_labels if field not in item or np.shape(item[field])[:1] != rows]
    return f"has '{data_key}' without one value per row for label fields {unusable}" if unusable else None


def _preprocess_item_annotations(
    item: dict[str, Any],
    processor: BboxProcessor | KeypointsProcessor | None,
    data_key: Literal["bboxes", "keypoints"],
) -> np.ndarray | None:
    """Preprocess bboxes or keypoints for one item with given processor. Returns processed
    array or original if no processor.
    """
    original_data = item.get(data_key)

    if not (processor and data_key in item and item.get(data_key) is not None):
        return original_data

    required_labels = processor.params.label_fields or []
    item = dict(item)  # the binding fields below must not stay in the caller's metadata
    if data_key == "bboxes":
        _ensure_mosaic_bbox_binding_fields(item, required_labels)
    else:
        _ensure_mosaic_keypoint_binding_fields(item, required_labels)

    temp_data: dict[str, Any] = {"image": item["image"], data_key: item[data_key]}
    for field in required_labels:
        if field in item:
            temp_data[field] = item[field]

    # With `frame_binding` the processor reads labels from the frames; a donor brings its own.
    frame_labels, processor.label_data = processor.label_data, None
    try:
        processor.preprocess(temp_data)
    finally:
        processor.label_data = frame_labels
    return temp_data.get(data_key)


def preprocess_copy_paste_annotations(
    item: dict[str, Any],
    processor: BboxProcessor | KeypointsProcessor | None,
    data_key: Literal["bboxes", "keypoints"],
) -> np.ndarray | None:
    """Preprocess bboxes or keypoints for a single donor item. Delegates to internal
    annotation preprocessing with proper processor label encoding.
    """
    return _preprocess_item_annotations(item, processor, data_key)


def unpack_label_wrappers(item: dict[str, Any], preferred: str = "keypoint_labels") -> dict[str, Any]:
    """Unpack `bbox_labels` and `keypoint_labels` wrapper dicts into top-level label fields so processors can find them directly.

    Both Mosaic and CopyAndPaste store per-item label values under `bbox_labels` and
    `keypoint_labels` (dicts mapping label-field-name → value). This helper flattens
    them so that `_preprocess_item_annotations` can find the fields at the top level. A field present in both
    dicts takes its value from the `preferred` one.

    Raises:
        TypeError: If `bbox_labels` or `keypoint_labels` is present but is not a dict
            (e.g. a bare list of labels). Both wrapper keys are reserved by the
            Mosaic/CopyAndPaste metadata format and must map label-field name to its
            list of values, e.g. `{"class_id": [3, 7]}` — not `[3, 7]` directly.

    """
    if "bbox_labels" not in item and "keypoint_labels" not in item:
        return item
    unpacked = {k: v for k, v in item.items() if k not in ("bbox_labels", "keypoint_labels")}
    for wrapper_key in sorted(("bbox_labels", "keypoint_labels"), key=preferred.__eq__):
        if wrapper_key not in item:
            continue
        labels = item[wrapper_key]
        if labels is None:
            continue
        if not isinstance(labels, dict):
            raise TypeError(
                f"Mosaic/CopyAndPaste metadata: `{wrapper_key}` must be a dict mapping "
                f"label-field name to its values (e.g. `{{'class_id': [3, 7]}}`), got "
                f"{type(labels).__name__}. The keys `bbox_labels` and `keypoint_labels` "
                "are reserved wrapper keys in per-item metadata; if you intended to pass "
                f"a bare list of labels, wrap it in a dict keyed by the label_field name "
                f"declared in BboxParams/KeypointParams.label_fields, e.g. "
                f"`{wrapper_key}={{'<your_label_field>': <values>}}`.",
            )
        unpacked.update(labels)
    return unpacked


def preprocess_selected_mosaic_items(
    selected_raw_items: list[dict[str, Any]],
    bbox_processor: BboxProcessor | None,  # Allow None
    keypoint_processor: KeypointsProcessor | None,  # Allow None
) -> list[ProcessedMosaicItem]:
    """Preprocess bboxes and keypoints per item via processors; update encoders. Returns list
    of ProcessedMosaicItem (image, mask, preprocessed bboxes/keypoints).

    Iterates through items, preprocesses annotations individually using processors
    (updating label encoders), and returns a list of dicts with original image/mask
    and the corresponding preprocessed bboxes/keypoints.
    """
    if not selected_raw_items:
        return []

    result_data_items: list[ProcessedMosaicItem] = []

    for item in selected_raw_items:
        flat_item = unpack_label_wrappers(item)
        bbox_item = unpack_label_wrappers(item, preferred="bbox_labels")
        processed_bboxes = _preprocess_item_annotations(bbox_item, bbox_processor, "bboxes")
        processed_keypoints = _preprocess_item_annotations(flat_item, keypoint_processor, "keypoints")

        # Construct the final processed item dict
        processed_item_dict: ProcessedMosaicItem = {
            "image": item["image"],
            "mask": item.get("mask"),
            "bboxes": processed_bboxes,  # Already np.ndarray or None
            "keypoints": processed_keypoints,  # Already np.ndarray or None
        }
        inst_masks = flat_item.get("masks")
        if inst_masks is not None:
            processed_item_dict["masks"] = np.copy(np.asarray(inst_masks))
        result_data_items.append(processed_item_dict)

    return result_data_items


def get_opposite_crop_coords(
    cell_size: tuple[int, int],
    crop_size: tuple[int, int],
    cell_position: Literal["top_left", "top_right", "center", "bottom_left", "bottom_right"],
) -> tuple[int, int, int, int]:
    """Compute (x_min, y_min, x_max, y_max) for crop of crop_size in cell_size, opposite
    cell_position (e.g. top_left → bottom-right). Raises if crop larger than cell.

    Given a cell of `cell_size`, this function determines the top-left (x_min, y_min)
    and bottom-right (x_max, y_max) coordinates for a crop of `crop_size`, such
    that the crop is located in the corner or center opposite to `cell_position`.

    For example, if `cell_position` is "top_left", the crop coordinates will
    correspond to the bottom-right region of the cell.

    Args:
        cell_size (tuple[int, int]): The (height, width) of the cell from which to crop.
        crop_size (tuple[int, int]): The (height, width) of the desired crop.
        cell_position (Literal['top_left', 'top_right', 'center', 'bottom_left', 'bottom_right']): The reference
            position within the cell. The crop will be taken from the opposite position.

    Returns:
        tuple[int, int, int, int]: (x_min, y_min, x_max, y_max) representing the crop coordinates.

    Raises:
        ValueError: If crop_size is larger than cell_size in either dimension.

    """
    cell_h, cell_w = cell_size
    crop_h, crop_w = crop_size

    if crop_h > cell_h or crop_w > cell_w:
        raise ValueError(f"Crop size {crop_size} cannot be larger than cell size {cell_size}")

    # Determine top-left corner (x_min, y_min) based on the OPPOSITE position
    if cell_position == "top_left":  # Crop from bottom_right
        x_min = cell_w - crop_w
        y_min = cell_h - crop_h
    elif cell_position == "top_right":  # Crop from bottom_left
        x_min = 0
        y_min = cell_h - crop_h
    elif cell_position == "bottom_left":  # Crop from top_right
        x_min = cell_w - crop_w
        y_min = 0
    elif cell_position == "bottom_right":  # Crop from top_left
        x_min = 0
        y_min = 0
    elif cell_position == "center":  # Crop from center
        x_min = (cell_w - crop_w) // 2
        y_min = (cell_h - crop_h) // 2
    else:
        # Should be unreachable due to Literal type hint, but good practice
        raise ValueError(f"Invalid cell_position: {cell_position}")

    x_max = x_min + crop_w
    y_max = y_min + crop_h

    return x_min, y_min, x_max, y_max


def _mosaic_cell_geometry_compose(
    image_shape: tuple[int, int],
    cell_shape: tuple[int, int],
    target_shape: tuple[int, int],
    fill: float | tuple[float, ...],
    fill_mask: float | tuple[float, ...],
    fit_mode: Literal["cover", "contain"],
    interpolation: FullInterpolationType,
    mask_interpolation: FullInterpolationType,
    cell_position: Literal["top_left", "top_right", "center", "bottom_left", "bottom_right"],
    *,
    bbox_type: Literal["hbb", "obb"] | None,
    with_keypoint_params: bool,
    additional_targets: dict[str, str] | None = None,
) -> Compose:
    """Build a Compose pipeline for one Mosaic cell, sharing resize, fit to the cell, and crop across image and mask
    aliases.

    Registered aliases receive the same geometry as the canonical image. Image aliases use `interpolation` and `fill`;
    semantic mask aliases use `mask_interpolation` and `fill_mask`. The resized image is center cropped ("cover") or
    center padded ("contain") to `cell_shape`, so that the placement crop is taken in cell coordinates.

    Args:
        image_shape (tuple[int, int]): Height and width of the item image before resizing.
        cell_shape (tuple[int, int]): Intermediate cell height and width.
        target_shape (tuple[int, int]): Final placement height and width to crop from the cell.
        fill (float | tuple[float, ...]): Padding value for images and image aliases.
        fill_mask (float | tuple[float, ...]): Padding value for masks and semantic mask aliases.
        fit_mode (Literal['cover', 'contain']): Whether to cover or fit inside the cell before cropping.
        interpolation (FullInterpolationType): Interpolation for images and image aliases.
        mask_interpolation (FullInterpolationType): Interpolation for masks and semantic mask aliases.
        cell_position (Literal['top_left', 'top_right', 'center', 'bottom_left', 'bottom_right']): Cell position used to
            choose the opposite crop corner.
        bbox_type (Literal['hbb', 'obb'] | None): Type of the processed boxes, or None without bbox processing.
        with_keypoint_params (bool): Whether to configure keypoint processing.
        additional_targets (dict[str, str] | None): Alias names mapped to the `image` or `mask` target type, if any.

    Returns:
        Compose: Cell pipeline with shared geometry for images, semantic masks, and registered aliases.

    """
    # An internal per-cell pipeline is not a user pipeline, so it reports no telemetry.
    compose_kwargs: dict[str, Any] = {"p": 1.0, "additional_targets": additional_targets, "telemetry": False}
    # Boxes are filtered once, against the final crop: clipping them to the whole cell first can change OBBs.
    # Keypoints keep the per-transform check, which drops the points the crop cuts off.
    if bbox_type is not None:
        compose_kwargs["bbox_params"] = {
            "coord_format": "albumentations",
            "bbox_type": bbox_type,
            "check_each_transform": False,
        }
    if with_keypoint_params:
        compose_kwargs["keypoint_params"] = {"coord_format": "xy"}

    x_min, y_min, x_max, y_max = get_opposite_crop_coords(cell_shape, target_shape, cell_position)
    cell_height, cell_width = cell_shape
    steps: list[SmallestMaxSize | LetterBox | Crop]
    if fit_mode == "cover":
        steps = [
            SmallestMaxSize(
                max_size_hw=cell_shape,
                interpolation=interpolation,
                mask_interpolation=mask_interpolation,
                p=1.0,
            )
        ]
        # The center crop to the cell is folded into the placement crop, using the output size of SmallestMaxSize.
        height, width = image_shape
        scale = max(cell_height / height, cell_width / width)
        left = (round(width * scale) - cell_width) // 2
        top = (round(height * scale) - cell_height) // 2
        x_min, y_min, x_max, y_max = x_min + left, y_min + top, x_max + left, y_max + top
    else:
        steps = [
            LetterBox(
                size=cell_shape,
                interpolation=interpolation,
                mask_interpolation=mask_interpolation,
                fill=fill,
                fill_mask=fill_mask,
                p=1.0,
            )
        ]

    steps.append(Crop(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, p=1.0))
    return Compose(steps, **compose_kwargs)


def process_cell_geometry(
    cell_shape: tuple[int, int],
    item: ProcessedMosaicItem,
    target_shape: tuple[int, int],
    fill: float | tuple[float, ...],
    fill_mask: float | tuple[float, ...],
    fit_mode: Literal["cover", "contain"],
    interpolation: FullInterpolationType,
    mask_interpolation: FullInterpolationType,
    cell_position: Literal["top_left", "top_right", "center", "bottom_left", "bottom_right"],
    bbox_type: Literal["hbb", "obb"] = "hbb",
) -> ProcessedMosaicItem:
    """Resize and crop a Mosaic item to its placement, sharing geometry across image and semantic mask aliases.

    Optional `additional_images` and `additional_masks` map alias names to arrays in the same Compose pipeline.

    Args:
        cell_shape (tuple[int, int]): Intermediate cell height and width.
        item (ProcessedMosaicItem): Preprocessed cell with optional image and semantic mask alias mappings.
        target_shape (tuple[int, int]): Final placement height and width.
        fill (float | tuple[float, ...]): Padding value for images and image aliases.
        fill_mask (float | tuple[float, ...]): Padding value for masks.
        fit_mode (Literal['cover', 'contain']): Whether to cover or fit inside the cell before cropping.
        interpolation (FullInterpolationType): Interpolation for images and image aliases.
        mask_interpolation (FullInterpolationType): Interpolation for masks.
        cell_position (Literal['top_left', 'top_right', 'center', 'bottom_left', 'bottom_right']): Cell position used to
            choose the opposite crop corner.
        bbox_type (Literal['hbb', 'obb']): Type of the item's bboxes. Default: "hbb".

    Returns:
        ProcessedMosaicItem: Processed image, masks, bboxes, and keypoints, plus a mapping of geometrically processed
        alias arrays under `additional_images` and `additional_masks` when present.

    """
    additional_images = item.get("additional_images", {})
    additional_masks = item.get("additional_masks", {})
    geom_pipeline = _mosaic_cell_geometry_compose(
        item["image"].shape[:2],
        cell_shape,
        target_shape,
        fill,
        fill_mask,
        fit_mode,
        interpolation,
        mask_interpolation,
        cell_position,
        bbox_type=bbox_type if item.get("bboxes") is not None else None,
        with_keypoint_params=item.get("keypoints") is not None,
        additional_targets={**dict.fromkeys(additional_images, "image"), **dict.fromkeys(additional_masks, "mask")},
    )

    # Prepare input data for the pipeline
    geom_input: dict[str, Any] = {"image": item["image"], **additional_images, **additional_masks}
    for name in ("mask", "bboxes", "keypoints"):
        value = item.get(name)
        if value is not None:
            geom_input[name] = value

    instance_masks = item.get("masks")
    if isinstance(instance_masks, np.ndarray) and len(instance_masks) > 0:
        geom_input["masks"] = instance_masks

    # Apply the pipeline (`force_apply` explicit so **geom_input cannot bind to it under mypy)
    processed_item = geom_pipeline(force_apply=False, **geom_input)

    result: ProcessedMosaicItem = {
        "image": processed_item["image"],
        "mask": processed_item.get("mask"),
        "bboxes": processed_item.get("bboxes"),
        "keypoints": processed_item.get("keypoints"),
    }
    if additional_images:
        result["additional_images"] = {name: processed_item[name] for name in additional_images}
    if additional_masks:
        result["additional_masks"] = {name: processed_item[name] for name in additional_masks}

    if "masks" in geom_input:
        result["masks"] = processed_item["masks"]

    return result


def assemble_mosaic_from_processed_cells(
    processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
    target_shape: tuple[int, ...],  # Use full canvas shape (H, W) or (H, W, C)
    dtype: np.dtype,
    data_key: Literal["image", "mask"],
    fill: float | tuple[float, ...] | None,  # Value for image fill or mask fill
    additional_image: str | None = None,
    additional_mask: str | None = None,
) -> np.ndarray:
    """Build mosaic: fill canvas with fill, paste each cell segment at its placement.
    data_key 'image' or 'mask'; handles multi-channel masks. Returns canvas array.

    Initializes the canvas with the fill value and overwrites with processed segments.
    Handles potentially multi-channel masks.
    Addresses potential broadcasting errors if mask segments have unexpected dimensions.
    Assumes input data is valid and correctly sized.

    Args:
        processed_cells (dict[tuple[int, int, int, int], dict[str, Any]]): Dictionary mapping
            placement coords to processed cell data.
        target_shape (tuple[int, ...]): The target shape of the output canvas (e.g., (H, W) or (H, W, C)).
        dtype (np.dtype): NumPy dtype for the canvas.
        data_key (Literal['image', 'mask']): Specifies whether to assemble 'image' or 'mask'.
        fill (float | tuple[float, ...] | None): Value used to initialize the canvas (image fill or mask fill).
              Should be a float/int or a tuple matching the number of channels.
              If None, defaults to 0.
        additional_image (str | None): Registered image alias to assemble from each cell's additional images.
            None selects the canonical data_key. Default: None.
        additional_mask (str | None): Registered semantic mask alias to assemble from each cell's additional masks.
            None selects the canonical data_key. Default: None.

    Returns:
        np.ndarray: The assembled mosaic canvas.

    """
    # Use 0 as default fill if None is provided
    actual_fill = fill if fill is not None else 0

    fill_value = np.array(actual_fill, dtype=dtype)
    # If fill_value shape is incompatible with target_shape, np.full will raise ValueError. A zero-channel
    # canvas has nothing to fill, whatever the per-channel fill length.
    canvas = np.full(target_shape, fill_value=fill_value if 0 not in target_shape else 0, dtype=dtype)

    # Iterate and paste segments onto the pre-filled canvas
    for placement_coords, cell_data in processed_cells.items():
        if additional_image is not None:
            # A donor has no frames of its own: its image goes into every frame.
            segment = cell_data.get("additional_images", {}).get(additional_image, cell_data["image"])
        elif additional_mask is not None:
            segment = cell_data["additional_masks"][additional_mask]
        else:
            segment = cell_data.get(data_key)

        # If segment exists, paste it over the filled background
        if segment is not None:
            tgt_x1, tgt_y1, tgt_x2, tgt_y2 = placement_coords

            # Normalize equivalent single-channel HW/HWC1 representations to the canvas rank.
            if (data_key == "mask" or additional_image is not None) and len(target_shape) == 3 and segment.ndim == 2:
                segment = np.expand_dims(segment, axis=-1)
            elif (
                (data_key == "mask" or additional_image is not None)
                and len(target_shape) == 2
                and segment.ndim == 3
                and segment.shape[-1] == 1
            ):
                segment = np.squeeze(segment, axis=-1)

            canvas[tgt_y1:tgt_y2, tgt_x1:tgt_x2] = segment

    return canvas


def assemble_mosaic_instance_masks_stack(
    processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
    canvas_hw: tuple[int, int],
    dtype: np.dtype,
    fill: float | tuple[float, ...] | None,
    channels: int = 1,
    keep: np.ndarray | None = None,
) -> np.ndarray:
    """Build one full-canvas mask per instance from per-cell stacks; output preserves the
    canonical 4-D `(N, H, W, C)` mask-stack shape brand.

    Iteration order over `processed_cells` matches `Mosaic.apply_to_bboxes` /
    `apply_to_masks` (dict insertion order). Output is always `(N, H, W, C)` to preserve the
    canonical 4-D mask-stack shape Compose sets up via `_add_grayscale_channels`. `channels` shapes
    the output when no cell has instances. A boolean `keep` with one flag per instance, in that order,
    allocates and fills only the kept canvases; a length that does not match the instance count is ignored.
    """
    canvas_h, canvas_w = canvas_hw
    actual_fill = fill if fill is not None else 0
    fill_value = np.array(actual_fill, dtype=dtype)

    placed_stacks: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for placement_coords, cell_data in processed_cells.items():
        stack = cell_data.get("masks")
        if stack is None or not isinstance(stack, np.ndarray) or len(stack) == 0:
            continue
        if stack.ndim == 3:
            stack = stack[..., np.newaxis]
        if stack.ndim != 4:
            continue
        channels = stack.shape[-1]
        placed_stacks.append((placement_coords, stack))
    fill_value = cycle_to_channels(fill_value.ravel(), channels, "Mosaic fill_mask")

    total = sum(len(stack) for _, stack in placed_stacks)
    if keep is not None and (keep.shape != (total,) or keep.all()):
        keep = None
    count = total if keep is None else int(np.count_nonzero(keep))
    canvas = np.zeros((count, canvas_h, canvas_w, channels), dtype=dtype)
    if canvas.size and fill_value.any():
        canvas[...] = fill_value
    start = 0
    source_start = 0
    for (tgt_x1, tgt_y1, tgt_x2, tgt_y2), placed in placed_stacks:
        stack = placed
        if keep is not None:
            stack = placed[keep[source_start : source_start + len(placed)]]
            source_start += len(placed)
        canvas[start : start + len(stack), tgt_y1:tgt_y2, tgt_x1:tgt_x2] = stack
        start += len(stack)
    return canvas


def _mosaic_cell_local_instance_ids(
    bb: np.ndarray | None,
    kp: np.ndarray | None,
    need_bbox_remap: bool,
    need_kp_remap: bool,
    n_bf: int,
    n_kf: int,
    bbox_id_idx: int,
    kp_id_idx: int,
) -> set[int]:
    local_ids: set[int] = set()
    if need_bbox_remap and bb is not None and np.asarray(bb).size > 0 and n_bf > 0:
        bb_np = np.asarray(bb)
        n_geo_bb = bb_np.shape[1] - n_bf
        id_col_bb = n_geo_bb + bbox_id_idx
        for row in range(bb_np.shape[0]):
            local_ids.add(int(bb_np[row, id_col_bb]))
    if need_kp_remap and kp is not None and np.asarray(kp).size > 0 and n_kf > 0:
        kp_np = np.asarray(kp)
        n_geo_kp = kp_np.shape[1] - n_kf
        id_col_kp = n_geo_kp + kp_id_idx
        for row in range(kp_np.shape[0]):
            local_ids.add(int(kp_np[row, id_col_kp]))
    return local_ids


def _remap_mosaic_bboxes_column(
    bb_arr: np.ndarray,
    need_bbox_remap: bool,
    n_bf: int,
    bbox_id_idx: int,
    local_to_global: dict[int, int],
) -> None:
    if not (need_bbox_remap and n_bf > 0):
        return
    n_geo_bb = bb_arr.shape[1] - n_bf
    id_col_bb = n_geo_bb + bbox_id_idx
    for row in range(bb_arr.shape[0]):
        lid = int(bb_arr[row, id_col_bb])
        bb_arr[row, id_col_bb] = float(local_to_global[lid])


def _remap_mosaic_keypoints_column(
    kp_arr: np.ndarray,
    need_kp_remap: bool,
    n_kf: int,
    kp_id_idx: int,
    local_to_global: dict[int, int],
) -> None:
    if not (need_kp_remap and n_kf > 0):
        return
    n_geo_kp = kp_arr.shape[1] - n_kf
    id_col_kp = n_geo_kp + kp_id_idx
    for row in range(kp_arr.shape[0]):
        lid = int(kp_arr[row, id_col_kp])
        if lid in local_to_global:
            kp_arr[row, id_col_kp] = float(local_to_global[lid])


def _remap_one_mosaic_cell_instance_ids(
    cell: ProcessedMosaicItem,
    need_bbox_remap: bool,
    need_kp_remap: bool,
    n_bf: int,
    n_kf: int,
    bbox_id_idx: int,
    kp_id_idx: int,
    global_next: int,
) -> tuple[ProcessedMosaicItem, int]:
    cell_out: dict[str, Any] = {"image": cell["image"]}
    if "mask" in cell:
        cell_out["mask"] = cell["mask"]
    if "masks" in cell:
        cell_out["masks"] = cell["masks"]
    if "additional_images" in cell:
        cell_out["additional_images"] = cell["additional_images"]
    if "additional_masks" in cell:
        cell_out["additional_masks"] = cell["additional_masks"]

    bb = cell.get("bboxes")
    kp = cell.get("keypoints")
    local_ids = _mosaic_cell_local_instance_ids(
        bb,
        kp,
        need_bbox_remap,
        need_kp_remap,
        n_bf,
        n_kf,
        bbox_id_idx,
        kp_id_idx,
    )
    # Without bbox IDs the mask rows are the instances, also those that have no keypoint.
    if not need_bbox_remap and (masks := cell.get("masks")) is not None:
        local_ids.update(range(len(masks)))
    local_to_global = {lid: global_next + idx for idx, lid in enumerate(sorted(local_ids))}
    next_global = global_next + len(local_to_global)

    if bb is not None and np.asarray(bb).size > 0:
        bb_arr = np.asarray(bb, dtype=np.float32, copy=True)
        _remap_mosaic_bboxes_column(bb_arr, need_bbox_remap, n_bf, bbox_id_idx, local_to_global)
        cell_out["bboxes"] = bb_arr
    else:
        cell_out["bboxes"] = cell.get(
            "bboxes",
            np.empty((0, NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS), dtype=np.float32),
        )

    if kp is not None and np.asarray(kp).size > 0:
        kp_arr = np.asarray(kp, dtype=np.float32, copy=True)
        _remap_mosaic_keypoints_column(kp_arr, need_kp_remap, n_kf, kp_id_idx, local_to_global)
        cell_out["keypoints"] = kp_arr
    else:
        cell_out["keypoints"] = cell.get(
            "keypoints",
            np.empty((0, NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS), dtype=np.float32),
        )

    return cast("ProcessedMosaicItem", cell_out), next_global


def remap_mosaic_instance_label_ids(
    processed_cells: dict[tuple[int, int, int, int], ProcessedMosaicItem],
    bbox_processor: BboxProcessor | None,
    keypoint_processor: KeypointsProcessor | None,
) -> dict[tuple[int, int, int, int], ProcessedMosaicItem]:
    """Assign globally unique instance id column values per mosaic cell so repack does not
    merge distinct instances that reused local ids (0..n-1) in different cells.
    """
    bbox_fields = bbox_processor.params.label_fields if bbox_processor else None
    kp_fields = keypoint_processor.params.label_fields if keypoint_processor else None

    need_bbox_remap = bool(bbox_fields and _BBOX_INSTANCE_ID in bbox_fields)
    need_kp_remap = bool(kp_fields and _KP_INSTANCE_ID in kp_fields)
    if not need_bbox_remap and not need_kp_remap:
        return processed_cells

    n_bf = len(bbox_fields) if bbox_fields else 0
    bbox_id_idx = bbox_fields.index(_BBOX_INSTANCE_ID) if bbox_fields and need_bbox_remap else -1

    n_kf = len(kp_fields) if kp_fields else 0
    kp_id_idx = kp_fields.index(_KP_INSTANCE_ID) if kp_fields and need_kp_remap else -1

    global_next = 0
    new_cells: dict[tuple[int, int, int, int], ProcessedMosaicItem] = {}

    for placement, cell in processed_cells.items():
        cell_out, global_next = _remap_one_mosaic_cell_instance_ids(
            cell,
            need_bbox_remap,
            need_kp_remap,
            n_bf,
            n_kf,
            bbox_id_idx,
            kp_id_idx,
            global_next,
        )
        new_cells[placement] = cell_out

    return new_cells


def process_all_mosaic_geometries(
    canvas_shape: tuple[int, int],
    cell_shape: tuple[int, int],
    placement_to_item_index: dict[tuple[int, int, int, int], int],
    final_items_for_grid: list[ProcessedMosaicItem],
    fill: float | tuple[float, ...],
    fill_mask: float | tuple[float, ...],
    fit_mode: Literal["cover", "contain"],
    interpolation: FullInterpolationType,
    mask_interpolation: FullInterpolationType,
    bbox_type: Literal["hbb", "obb"] = "hbb",
) -> dict[tuple[int, int, int, int], ProcessedMosaicItem]:
    """Crop/pad every assigned cell via process_cell_geometry. Returns placement ->
    ProcessedMosaicItem (bbox/keypoint coords not yet shifted).

    Iterates through assigned placements, applies geometric transforms via process_cell_geometry,
    and returns a dictionary mapping final placement coordinates to the processed item data.
    The bbox/keypoint coordinates in the returned dict are *not* shifted yet.

    Args:
        canvas_shape (tuple[int, int]): The shape of the canvas.
        cell_shape (tuple[int, int]): Shape of each cell in the mosaic grid.
        placement_to_item_index (dict[tuple[int, int, int, int], int]): Mapping from placement
            coordinates (x1, y1, x2, y2) to assigned item index.
        final_items_for_grid (list[ProcessedMosaicItem]): List of all preprocessed items available.
        fill (float | tuple[float, ...]): Fill value for image padding.
        fill_mask (float | tuple[float, ...]): Fill value for mask padding.
        fit_mode (Literal['cover', 'contain']): Fit mode for the mosaic.
        interpolation (FullInterpolationType): Interpolation for image.
        mask_interpolation (FullInterpolationType): Interpolation for mask.
        bbox_type (Literal['hbb', 'obb']): Type of the items' bboxes. Default: "hbb".

    Returns:
        dict[tuple[int, int, int, int], ProcessedMosaicItem]: Dictionary mapping final placement
        coordinates (x1, y1, x2, y2) to the geometrically processed item data (image, mask, un-shifted bboxes/kps).

    """
    processed_cells_geom: dict[tuple[int, int, int, int], ProcessedMosaicItem] = {}

    # Iterate directly over placements and their assigned item indices
    for placement_coords, item_idx in placement_to_item_index.items():
        item = final_items_for_grid[item_idx]
        tgt_x1, tgt_y1, tgt_x2, tgt_y2 = placement_coords
        target_h = tgt_y2 - tgt_y1
        target_w = tgt_x2 - tgt_x1

        cell_position = get_cell_relative_position(placement_coords, canvas_shape)

        processed_cells_geom[placement_coords] = process_cell_geometry(
            cell_shape=cell_shape,
            item=item,
            target_shape=(target_h, target_w),
            fill=fill,
            fill_mask=fill_mask,
            fit_mode=fit_mode,
            interpolation=interpolation,
            mask_interpolation=mask_interpolation,
            cell_position=cell_position,
            bbox_type=bbox_type,
        )

    return processed_cells_geom


def get_cell_relative_position(
    placement_coords: tuple[int, int, int, int],
    target_shape: tuple[int, int],
) -> Literal["top_left", "top_right", "center", "bottom_left", "bottom_right"]:
    """Return cell quadrant relative to canvas center: top_left, top_right, bottom_left,
    bottom_right, or center. For mosaic crop positioning.

    Compares the cell center to the canvas center and returns its quadrant
    or "center" if it lies on or very close to a central axis.

    Args:
        placement_coords (tuple[int, int, int, int]): The (x_min, y_min, x_max, y_max) coordinates
            of the cell.
        target_shape (tuple[int, int]): The (height, width) of the overall target canvas.

    Returns:
        Literal['top_left', 'top_right', 'center', 'bottom_left', 'bottom_right']:
            The position of the cell relative to the center of the target canvas.

    """
    target_h, target_w = target_shape
    x1, y1, x2, y2 = placement_coords

    canvas_center_x = target_w / 2.0
    canvas_center_y = target_h / 2.0

    cell_center_x = (x1 + x2) / 2.0
    cell_center_y = (y1 + y2) / 2.0

    # Determine vertical position
    if cell_center_y < canvas_center_y:
        v_pos = "top"
    elif cell_center_y > canvas_center_y:
        v_pos = "bottom"
    else:  # Exactly on the horizontal center line
        v_pos = "center"

    # Determine horizontal position
    if cell_center_x < canvas_center_x:
        h_pos = "left"
    elif cell_center_x > canvas_center_x:
        h_pos = "right"
    else:  # Exactly on the vertical center line
        h_pos = "center"

    # Map positions to the final string
    position_map: dict[tuple[str, str], str] = {
        ("top", "left"): "top_left",
        ("top", "right"): "top_right",
        ("bottom", "left"): "bottom_left",
        ("bottom", "right"): "bottom_right",
    }

    # Default to "center" if the combination is not in the map
    # (which happens if either v_pos or h_pos is "center")
    return cast(
        "Literal['top_left', 'top_right', 'center', 'bottom_left', 'bottom_right']",
        position_map.get((v_pos, h_pos), "center"),
    )


def shift_all_coordinates(
    processed_cells_geom: dict[tuple[int, int, int, int], ProcessedMosaicItem],
    canvas_shape: tuple[int, int],
) -> dict[tuple[int, int, int, int], ProcessedMosaicItem]:  # Return type matches input, but values are updated
    """Shift bbox and keypoint coordinates in each cell to final canvas positions. Same keys as
    input; values are ProcessedMosaicItem with shifted bboxes/keypoints.

    Iterates through the processed cells (keyed by placement coords), applies coordinate
    shifting to bboxes/keypoints, and returns a new dictionary with the same keys
    but updated ProcessedMosaicItem values containing the *shifted* coordinates.

    Args:
        processed_cells_geom (dict[tuple[int, int, int, int], ProcessedMosaicItem]):
             Output from process_all_mosaic_geometries (keyed by placement coords).
        canvas_shape (tuple[int, int]): The shape of the canvas.

    Returns:
        dict[tuple[int, int, int, int], ProcessedMosaicItem]: Final dictionary mapping
        placement coords (x1, y1, x2, y2) to processed cell data with shifted coordinates.

    """
    final_processed_cells: dict[tuple[int, int, int, int], ProcessedMosaicItem] = {}
    canvas_h, canvas_w = canvas_shape

    for placement_coords, cell_data_geom in processed_cells_geom.items():
        tgt_x1, tgt_y1 = placement_coords[:2]

        cell_width = placement_coords[2] - placement_coords[0]
        cell_height = placement_coords[3] - placement_coords[1]

        bboxes_geom = cell_data_geom.get("bboxes")
        keypoints_geom = cell_data_geom.get("keypoints")

        final_cell_data: ProcessedMosaicItem = {
            "image": cell_data_geom["image"],
            "mask": cell_data_geom.get("mask"),
        }
        if "masks" in cell_data_geom:
            final_cell_data["masks"] = cell_data_geom["masks"]
        if "additional_images" in cell_data_geom:
            final_cell_data["additional_images"] = cell_data_geom["additional_images"]
        if "additional_masks" in cell_data_geom:
            final_cell_data["additional_masks"] = cell_data_geom["additional_masks"]

        # Perform shifting if data exists
        if bboxes_geom is not None and bboxes_geom.size > 0:
            bboxes_geom_arr = np.asarray(bboxes_geom)
            bbox_denoramlized = denormalize_bboxes(bboxes_geom_arr, (cell_height, cell_width))
            bbox_shift_vector = np.array([tgt_x1, tgt_y1, tgt_x1, tgt_y1], dtype=np.float32)

            shifted_bboxes_denormalized = fgeometric.shift_bboxes(bbox_denoramlized, bbox_shift_vector)
            shifted_bboxes = normalize_bboxes(shifted_bboxes_denormalized, (canvas_h, canvas_w))
            final_cell_data["bboxes"] = shifted_bboxes
        else:
            final_cell_data["bboxes"] = np.empty((0, NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS))

        if keypoints_geom is not None and keypoints_geom.size > 0:
            keypoints_geom_arr = np.asarray(keypoints_geom)

            kp_shift_vector = np.array([tgt_x1, tgt_y1, 0], dtype=keypoints_geom_arr.dtype)

            shifted_keypoints = fgeometric.shift_keypoints(keypoints_geom_arr, kp_shift_vector)

            final_cell_data["keypoints"] = shifted_keypoints
        else:
            final_cell_data["keypoints"] = np.empty((0, NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS))

        final_processed_cells[placement_coords] = final_cell_data

    return final_processed_cells
