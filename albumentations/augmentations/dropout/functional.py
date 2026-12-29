"""Functional implementations of dropout operations for image augmentation.

This module provides low-level functions for various dropout techniques used in image
augmentation, including channel dropout, grid dropout, mask dropout, and coarse dropout.
These functions create and apply dropout patterns to images, masks, bounding boxes, and
keypoints, with support for different filling methods and hole generation strategies.
"""

import math
import warnings
from collections.abc import Sequence
from typing import Literal, cast

import cv2
import numpy as np
from albucore import (
    MAX_VALUES_BY_DTYPE,
    get_num_channels,
    get_opencv_max_channels,
    reduce_sum,
    warp_affine,
)
from albucore.stats import mean
from numpy.typing import NDArray

from albumentations.augmentations.geometric.functional import split_uniform_grid
from albumentations.augmentations.pixel._functional_shared import (
    restore_uint8_working_image,
    to_uint8_working_image,
)
from albumentations.augmentations.pixel.functional import grayscale_to_multichannel, to_gray_average
from albumentations.augmentations.utils import cycle_to_channels, handle_empty_array
from albumentations.core.type_definitions import ImageUInt8

# OpenCV 5 matrices hold at most this many channels.
CV2_MAX_CHANNELS = get_opencv_max_channels()

# Resolving individual slices costs less than array setup for a small grid.
_MAX_INDIVIDUAL_DROPOUT_SLICES = 8
# Avoid array setup on short lists, but bound the cost when every point misses.
_MAX_SPARSE_POINTS = 10
_MAX_SPARSE_HOLES = 16
_MAX_SPARSE_MASK_POINTS = 16
# Correcting extreme integer bounds in bulk pays off only for longer point lists.
_MIN_WIDE_HOLE_POINTS = 32
# The half-pixel shift is exact for integer edges in (-2**52, 2**52].
_MAX_FLOAT64_EDGE = 2**52
# The half-pixel edges of larger frames need more than the float32 significand.
_MAX_FLOAT32_FRAME = 2**23
# Copying strided xy columns pays off only when reused across enough comparisons.
_MIN_FLOAT32_COMPARISONS = 4096
# Limit the broadcast workspace while keeping small grids in a single block.
_HOLE_BLOCK_SIZE = 64
_TARGET_HOLE_COMPARISONS = 64 * 1024

FillValueLiteral = Literal["random", "random_uniform", "inpaint_telea", "inpaint_ns", "grayscale"]

__all__ = [
    "calculate_grid_dimensions",
    "channel_dropout",
    "cutout",
    "fill_holes_with_grayscale",
    "fill_mask_with_grayscale",
    "fill_masked_holes",
    "fill_masked_pixels",
    "fill_volume_holes_with_grayscale",
    "filter_bboxes_by_holes",
    "filter_keypoints_in_holes",
    "generate_grid_holes",
    "generate_grid_mask_holes",
    "generate_random_fill",
    "mask_to_rects",
    "select_labels",
]


def channel_dropout(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    selected_channels: tuple[int, ...],
    fill: tuple[float, ...] | float | Literal["mean"] = 0,
    *,
    batched: bool = False,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Replace selected channels in a channel-last array without modifying the input.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Image, image batch, or volume with an
            explicit final channel axis.
        selected_channels (tuple[int, ...]): Channel indices selected by the caller.
        fill (tuple[float, ...] | float | Literal["mean"]): Shared value, one value per selected
            channel, or the spatial mean of each selected channel. For uint8, the mean is
            rounded to the nearest integer. Scalar positive and negative zero are equivalent.
            Default: 0.
        batched (bool): Whether the first axis indexes separate samples for mean filling.
            Default: False.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: A copy with selected channels filled, or the
            input when no channels are selected.

    """
    if not selected_channels:
        return img
    img = img.copy()
    if (
        isinstance(fill, (int, float))
        and (fill == 0 or len(selected_channels) > 2)
        and img.size
        and img.shape[-1] <= CV2_MAX_CHANNELS
    ):
        # OpenCV fills channels in cache-sized blocks.
        view = img.reshape(-1, img.shape[-2], img.shape[-1])
        source_channel = -1
        if fill != 0:
            source_channel = selected_channels[0]
            source_channel = source_channel if source_channel >= 0 else img.shape[-1] + source_channel
            img[..., source_channel] = fill
            selected_channels = selected_channels[1:]
        from_to = [
            index
            for channel in selected_channels
            for index in (source_channel, channel if channel >= 0 else img.shape[-1] + channel)
        ]
        cv2.mixChannels([view], [view], from_to)
    elif isinstance(fill, str):
        if not img.size:
            return img
        samples = img if batched else img[None]
        for sample in samples:
            channel_means = mean(sample, axis="per_channel")[list(selected_channels)]
            if img.dtype == np.uint8:
                np.rint(channel_means, out=channel_means)
            sample[..., selected_channels] = channel_means
    else:
        img[..., selected_channels] = fill
    return img


def generate_random_fill(
    dtype: np.dtype,
    shape: tuple[int, ...],
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate random fill array for dropout holes. dtype and shape; int or float range. Used by
    fill_holes_with_random and similar.

    This function creates a numpy array filled with random values. The range and type of these values
    depend on the input dtype. For integer dtypes, it generates random integers. For floating-point
    dtypes, it generates random floats.

    Args:
        dtype (np.dtype): The data type of the array to be generated.
        shape (tuple[int, ...]): The shape of the array to be generated.
        random_generator (np.random.Generator): The random generator to use for generating values.

    Returns:
        np.ndarray: A numpy array of the specified shape and dtype, filled with random values.

    Raises:
        ValueError: If the input dtype is neither integer nor floating-point.

    Examples:
        >>> import numpy as np
        >>> random_generator = np.random.default_rng(137)
        >>> result = generate_random_fill(np.dtype('uint8'), (2, 2), random_generator)
        >>> result.shape, result.dtype
        ((2, 2), dtype('uint8'))

    """
    max_value = MAX_VALUES_BY_DTYPE[dtype]
    if np.issubdtype(dtype, np.integer):
        return random_generator.integers(0, int(max_value) + 1, size=shape, dtype=dtype)
    if np.issubdtype(dtype, np.floating):
        return random_generator.uniform(0, max_value, size=shape).astype(dtype)
    raise ValueError(f"Unsupported dtype: {dtype}")


def inpaint(image: np.ndarray, mask: np.ndarray, radius: int, method: int) -> np.ndarray:
    """Run `cv2.inpaint` so that the result depends only on its inputs, also for images one pixel high or wide.

    OpenCV takes gradients from a second row and column, which such images lack, and reads outside the array
    (https://github.com/opencv/opencv/issues/31514). The thin axis is doubled for the call.
    """
    if image.ndim == 3 and image.shape[-1] not in (1, 3):  # OpenCV takes only these channel counts
        planes = [inpaint(image[..., channel], mask, radius, method) for channel in range(image.shape[-1])]
        return np.stack(planes, axis=-1)
    height, width = image.shape[:2]
    if height > 1 and width > 1:
        return cv2.inpaint(image, mask, radius, method)
    padding = ((0, int(height == 1)), (0, int(width == 1)))
    padded = np.pad(image, padding + ((0, 0),) * (image.ndim - 2), mode="edge")
    return cv2.inpaint(padded, np.pad(mask, padding, mode="edge"), radius, method)[:height, :width].copy()


def restore_inpainted(
    result: ImageUInt8,
    original: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    mask: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Return the uint8 inpainting `result` in the dtype of `original`, keeping unmasked pixels exact."""
    if original.dtype == np.uint8:
        return result
    output = original.reshape(result.shape).copy()  # an (H, 1) input gains a channel axis on the way
    inside = mask != 0
    output[inside] = restore_uint8_working_image(result, original.dtype)[inside]
    return output


def apply_inpainting(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    holes: np.ndarray,
    method: Literal["inpaint_telea", "inpaint_ns"],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply OpenCV inpainting to fill holes. holes: [x1,y1,x2,y2]; method inpaint_telea or inpaint_ns.
    uint8; grayscale or 3-channel.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image (grayscale or BGR)
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates
        method (Literal['inpaint_telea', 'inpaint_ns']): Inpainting method to use

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Inpainted image

    Raises:
        NotImplementedError: If image has more than 3 channels

    """
    working, _ = to_uint8_working_image(img)
    num_channels = get_num_channels(working)
    mask = np.zeros(working.shape[:2], dtype=np.uint8)
    for x_min, y_min, x_max, y_max in holes:
        mask[y_min:y_max, x_min:x_max] = 255

    inpaint_method = cv2.INPAINT_TELEA if method == "inpaint_telea" else cv2.INPAINT_NS

    # Handle grayscale images by converting to 3 channels and back
    if num_channels == 1:
        # Remove channel dimension for OpenCV
        img_3ch = cv2.cvtColor(working.squeeze(), cv2.COLOR_GRAY2BGR)
        result = inpaint(img_3ch, mask, 3, inpaint_method)
        # Always add channel dimension back since all images now have channel dimension
        result = cast("ImageUInt8", cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)[..., None])
        return restore_inpainted(result, img, mask)

    result = cast("ImageUInt8", inpaint(working, mask, 3, inpaint_method))
    return restore_inpainted(result, img, mask)


def apply_inpainting_to_mask(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    dropout_mask: np.ndarray,
    method: Literal["inpaint_telea", "inpaint_ns"],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Inpaint image pixels wherever the corresponding dropout mask value is nonzero."""
    working, _ = to_uint8_working_image(img)
    mask = dropout_mask if dropout_mask.dtype in (np.bool_, np.uint8) else dropout_mask != 0
    inpaint_method = cv2.INPAINT_TELEA if method == "inpaint_telea" else cv2.INPAINT_NS
    if get_num_channels(working) == 1:
        gray = working[..., 0] if working.ndim == 3 else working
        result = inpaint(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), mask, 3, inpaint_method)
        result = cast("ImageUInt8", cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)[..., None])
        return restore_inpainted(result, img, mask)
    result = cast("ImageUInt8", inpaint(working, mask, 3, inpaint_method))
    return restore_inpainted(result, img, mask)


def fill_masked_pixels(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    dropout_mask: np.ndarray,
    fill: tuple[float, ...] | float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Fill an arbitrary boolean two-dimensional dropout mask across an image or image batch."""
    result = img.copy()
    fill_array = np.asarray(fill, dtype=img.dtype)
    num_channels = get_num_channels(img)
    if fill_array.size not in {1, num_channels}:
        fill_array = cycle_to_channels(fill_array.ravel(), num_channels, "Dropout fill")
    # OpenCV copies one HWC image of its own dtypes much faster than NumPy boolean assignment.
    if (
        img.ndim == 3
        and img.size
        and num_channels <= CV2_MAX_CHANNELS
        and img.dtype in (np.uint8, np.float16, np.float32)
    ):
        mask = dropout_mask.view(np.uint8)
        # An empty mask must not pay for the value buffer.
        if cv2.hasNonZero(mask):
            values = np.empty(img.shape, img.dtype)
            values[...] = fill_array
            cv2.copyTo(values, mask, result)
    elif img.ndim == 2:
        result[dropout_mask] = fill_array
    else:
        result[..., dropout_mask, :] = fill_array
    return result


# Below this many selected labels, one equality pass per label beats gathering through a lookup table.
_LABEL_LOOKUP_MIN_SELECTED = 12


def select_labels(label_image: NDArray[np.int32], selected: Sequence[int], num_labels: int) -> NDArray[np.bool_]:
    """Return a boolean mask of the pixels whose label is one of `selected` (labels are 1..num_labels)."""
    if len(selected) < _LABEL_LOOKUP_MIN_SELECTED:
        mask = np.zeros(label_image.shape, dtype=bool)
        for label_index in selected:
            mask |= label_image == label_index
        return mask
    lookup = np.zeros(num_labels + 1, dtype=bool)
    lookup[list(selected)] = True
    return lookup[label_image]


def fill_masked_holes(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    holes: np.ndarray,
    dropout_mask: np.ndarray,
    fill: float | tuple[float, ...] | FillValueLiteral,
    random_generator: np.random.Generator,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Fill the eligible portions of sampled holes without changing pixels outside the mask."""
    if not isinstance(fill, str):
        return fill_masked_pixels(img, dropout_mask, fill)
    if fill in {"inpaint_telea", "inpaint_ns"}:
        return apply_inpainting_to_mask(img, dropout_mask, fill)
    if fill == "grayscale":
        return fill_mask_with_grayscale(img, dropout_mask)

    result = img.copy()
    if fill == "random":
        masked_shape = (int(np.count_nonzero(dropout_mask)), *result.shape[dropout_mask.ndim :])
        result[dropout_mask] = generate_random_fill(result.dtype, masked_shape, random_generator)
        return result
    if fill != "random_uniform":
        raise ValueError(f"Unsupported string fill: {fill}")
    for left, top, right, bottom in holes:
        hole_mask = dropout_mask[top:bottom, left:right]
        if hole_mask.any():
            random_fill = generate_random_fill(result.dtype, (1, result.shape[-1]), random_generator)
            result[top:bottom, left:right][hole_mask] = random_fill
    return result


def fill_holes_with_value(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], holes: np.ndarray, fill: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Fill rectangular holes with constant value. holes: [x1,y1,x2,y2]; fill broadcast. Mutates img.
    Used by cutout for numeric fill.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates
        fill (np.ndarray): Value to fill the holes with

    """
    for x_min, y_min, x_max, y_max in np.asarray(holes).tolist():
        img[y_min:y_max, x_min:x_max] = fill
    return img


def fill_holes_with_grayscale(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], holes: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Convert selected rectangular holes to grayscale while preserving the input array shape,
    dtype, and channel layout expected by dropout transforms.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image.
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with grayscale-converted holes.

    """
    num_channels = get_num_channels(img)

    if holes.size == 0:
        return img

    if num_channels == 1:
        return img

    for x_min, y_min, x_max, y_max in holes:
        patch = img[y_min:y_max, x_min:x_max]
        img[y_min:y_max, x_min:x_max] = grayscale_to_multichannel(to_gray_average(patch), num_channels)

    return img


def fill_mask_with_grayscale(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], dropout_mask: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Convert masked image regions to grayscale while preserving shape, dtype, channel count,
    and unmasked pixels for object-shaped dropout regions.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image.
        dropout_mask (np.ndarray): Boolean mask where True pixels are converted to grayscale.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with grayscale-converted masked pixels.

    """
    img = img.copy()
    dropout_mask = dropout_mask.astype(bool, copy=False)
    num_channels = get_num_channels(img)

    if num_channels == 1:
        return img

    selected = img[dropout_mask]
    gray = to_gray_average(selected[:, np.newaxis, :])
    img[dropout_mask] = np.broadcast_to(gray.reshape(-1, 1), selected.shape)
    return img


def fill_volume_holes_with_grayscale(
    volume: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], holes: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Convert shared rectangular holes to grayscale across a single volume while preserving
    volume shape, dtype, and channel layout.

    Args:
        volume (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Volume with shape (D, H, W, C) or (D, H,
            W).
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Volume with grayscale-converted holes.

    """
    if volume.ndim == 3 or holes.size == 0:
        return volume

    num_channels = volume.shape[-1]
    if num_channels == 1:
        return volume

    for x_min, y_min, x_max, y_max in holes:
        patch_batch = volume[:, y_min:y_max, x_min:x_max]
        volume[:, y_min:y_max, x_min:x_max] = grayscale_to_multichannel(
            to_gray_average(patch_batch),
            num_channels,
        )
    return volume


def fill_volume_holes_with_value(
    volume: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], holes: np.ndarray, fill: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Fill rectangular holes in a volume (D,H,W,C) with constant value. holes: [x1,y1,x2,y2]; fill
    broadcast. Used by cutout_on_volume for numeric fill.

    Args:
        volume (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input volume
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates
        fill (np.ndarray): Value to fill the holes with

    """
    for x_min, y_min, x_max, y_max in np.asarray(holes).tolist():
        volume[:, y_min:y_max, x_min:x_max] = fill
    return volume


def fill_holes_with_random(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    holes: np.ndarray,
    random_generator: np.random.Generator,
    uniform: bool,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Fill rectangular holes with random values. holes: [x1,y1,x2,y2]; uniform: one per hole or per pixel.
    Used by cutout fill='random'.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates
        random_generator (np.random.Generator): Random number generator
        uniform (bool): If True, use same random value for entire hole

    """
    for x_min, y_min, x_max, y_max in holes:
        shape = (1, img.shape[-1]) if uniform else (y_max - y_min, x_max - x_min, img.shape[-1])

        random_fill = generate_random_fill(img.dtype, shape, random_generator)
        img[y_min:y_max, x_min:x_max] = random_fill
    return img


def fill_volume_holes_with_random(
    volume: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    holes: np.ndarray,
    random_generator: np.random.Generator,
    uniform: bool,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Fill rectangular holes in volume (D,H,W,C) with random values. holes: [x1,y1,x2,y2]; uniform:
    one per hole or per pixel. Used by cutout_on_volume fill='random'.

    Args:
        volume (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input volume of shape (D, H, W, C) or
            (D, H, W)
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates
        random_generator (np.random.Generator): Random number generator
        uniform (bool): If True, use same random value for entire hole in each image.

    """
    for x_min, y_min, x_max, y_max in holes:
        shape = (volume.shape[0], 1, 1) if uniform else (volume.shape[0], y_max - y_min, x_max - x_min)
        if volume.ndim != 3:
            shape = (volume.shape[0], 1, 1, volume.shape[-1]) if uniform else (*shape, volume.shape[-1])

        random_fill = generate_random_fill(volume.dtype, shape, random_generator)
        volume[:, y_min:y_max, x_min:x_max] = random_fill
    return volume


def cutout(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    holes: np.ndarray,
    fill: float | tuple[float, ...] | FillValueLiteral,
    random_generator: np.random.Generator,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply cutout: cut rectangular holes and fill. holes: [x1,y1,x2,y2]; fill: constant, 'random',
    'random_uniform', inpaint_telea/inpaint_ns, or grayscale.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The image to augment
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates
        fill (float | tuple[float, ...] | FillValueLiteral):
            Value to fill holes with. Can be:
            - number (int/float): Will be broadcast to all channels
            - sequence (tuple/list/ndarray): Must match number of channels
            - "random": Different random values for each pixel
            - "random_uniform": Same random value for entire hole
            - "inpaint_telea"/"inpaint_ns": OpenCV inpainting methods
            - "grayscale": Convert holes to grayscale while preserving image shape and dtype
        random_generator (np.random.Generator): Random number generator for random fills

    """
    # Inpainting works on its own uint8 working image and never writes into `img`.
    if isinstance(fill, str) and fill in {"inpaint_telea", "inpaint_ns"}:
        return apply_inpainting(img, holes, fill)

    img = img.copy()

    if isinstance(fill, str):
        if fill == "random":
            return fill_holes_with_random(img, holes, random_generator, uniform=False)
        if fill == "random_uniform":
            return fill_holes_with_random(img, holes, random_generator, uniform=True)
        if fill == "grayscale":
            return fill_holes_with_grayscale(img, holes)
        raise ValueError(f"Unsupported string fill: {fill}")

    if isinstance(fill, (int, float)):
        fill_array = np.array(fill, dtype=img.dtype)
        return fill_holes_with_value(img, holes, fill_array)

    # Handle sequence fill values
    fill_array = np.array(fill, dtype=img.dtype)

    fill_array = cycle_to_channels(fill_array.ravel(), img.shape[-1], "Dropout fill")

    return fill_holes_with_value(img, holes, fill_array)


def cutout_on_volume(
    volume: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    holes: np.ndarray,
    fill: float | tuple[float, ...] | FillValueLiteral,
    random_generator: np.random.Generator,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply cutout to volume (D,H,W,C): cut holes and fill. fill: constant, 'random', 'random_uniform',
    inpaint, or grayscale. holes: [x1,y1,x2,y2].

    Args:
        volume (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The volume to augment
        holes (np.ndarray): Array of [x1, y1, x2, y2] coordinates
        fill (float | tuple[float, ...] | FillValueLiteral):
            Value to fill holes with. Can be:
            - number (int/float): Will be broadcast to all channels
            - sequence (tuple/list/ndarray): Must match number of channels
            - "random": Different random values for each pixel
            - "random_uniform": Same random value for entire hole, different values across images
            - "inpaint_telea"/"inpaint_ns": OpenCV inpainting methods
            - "grayscale": Convert holes to grayscale while preserving image shape and dtype
        random_generator (np.random.Generator): Random number generator for random fills

    """
    # Inpainting returns new slices, so it needs no copy of the input volume.
    if isinstance(fill, str) and fill in {"inpaint_telea", "inpaint_ns"}:
        inpainted = np.empty_like(volume, order="C")
        for index, img in enumerate(volume):
            inpainted[index] = apply_inpainting(img, holes, fill).reshape(img.shape)
        return inpainted

    volume = volume.copy()

    if isinstance(fill, str):
        if fill == "random":
            return fill_volume_holes_with_random(volume, holes, random_generator, uniform=False)
        if fill == "random_uniform":
            return fill_volume_holes_with_random(volume, holes, random_generator, uniform=True)
        if fill == "grayscale":
            return fill_volume_holes_with_grayscale(volume, holes)
        raise ValueError(f"Unsupported string fill: {fill}")

    if isinstance(fill, (int, float)):
        fill_array = np.array(fill, dtype=volume.dtype)
        return fill_volume_holes_with_value(volume, holes, fill_array)

    # Handle sequence fill values
    fill_array = np.array(fill, dtype=volume.dtype)

    if volume.ndim == 4:
        fill_array = cycle_to_channels(fill_array.ravel(), volume.shape[-1], "Dropout fill")

    return fill_volume_holes_with_value(volume, holes, fill_array)


def _dropout_pixel_index(value: float, size: int | None) -> int:
    """Select the nearest pixel for one coordinate, including a known outer edge.

    Args:
        value (float): Coordinate along one axis.
        size (int | None): Length of this axis, if known.

    Returns:
        int: Pixel index, possibly outside the frame.

    """
    # Compare the fraction before rounding. For large sizes, size - 0.5 can round up to size.
    lower = int(value // 1)
    fraction = value - lower
    if fraction < 0.5 or (fraction == 0.5 and lower + 1 == size):
        return lower
    return lower + 1


def _wide_frame_pixels(keypoints: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Resolve pixel indices when float64 cannot represent every half-pixel edge."""
    xy = keypoints[:, :2].T
    if xy.dtype.kind in "iu":
        # Unsigned centers above the signed index range wrap to negative (outside).
        return xy.astype(np.intp, copy=False)
    # Keep the fractional part in a private buffer. Never cast NaNs or overflow an index.
    fraction = np.array(xy, dtype=np.promote_types(xy.dtype, np.float64), order="C")
    fraction[~((fraction >= -0.5) & (fraction < 2.0**63))] = -1
    lower = np.floor(fraction)
    fraction -= lower
    pixels = lower.astype(np.intp)
    last = np.array([shape[1] - 1, shape[0] - 1])[:, None]
    pixels += (fraction > 0.5) | ((fraction == 0.5) & (pixels != last))
    return pixels


@handle_empty_array("keypoints")
def filter_keypoints_in_holes(keypoints: np.ndarray, holes: np.ndarray) -> np.ndarray:
    """Keep keypoints whose pixels fall outside all rectangular holes.

    Each pixel i owns [i - 0.5, i + 0.5) on each axis. Without an image shape
    every tie goes to the higher index, even at the last hole's edge.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (num_keypoints, 2+).
                                The first two columns are x and y coordinates.
        holes (np.ndarray): Integer rectangles [x1, y1, x2, y2] with exclusive upper bounds, shape (num_holes, 4).

    Returns:
        np.ndarray: Array of keypoints that are not inside any hole.

    """
    return _filter_keypoints_in_holes(keypoints, holes)


def _dropout_slices(holes: np.ndarray, shape: tuple[int, ...]) -> list[list[int]]:
    """Resolve short lists of slices, including negative indices from cropped boxes."""
    height, width = shape[:2]
    bounds: list[list[int]] = holes.tolist()
    for box in bounds:
        if not (0 <= box[0] <= width and 0 <= box[2] <= width):
            box[0], box[2], _ = slice(box[0], box[2]).indices(width)
        if not (0 <= box[1] <= height and 0 <= box[3] <= height):
            box[1], box[3], _ = slice(box[1], box[3]).indices(height)
    return bounds


def _filter_sparse_keypoints(keypoints: np.ndarray, holes: np.ndarray, shape: tuple[int, ...] | None) -> np.ndarray:
    """Test short lists against literal or frame-relative pixel intervals."""
    bounds = holes.tolist() if shape is None else _dropout_slices(holes, shape)
    height, width = shape[:2] if shape is not None else (None, None)
    keep = []
    for px, py in keypoints[:, :2].tolist():
        if not (math.isfinite(px) and math.isfinite(py)):
            keep.append(True)
            continue
        col = _dropout_pixel_index(px, width)
        row = _dropout_pixel_index(py, height)
        for left, top, right, bottom in bounds:
            if left <= col < right and top <= row < bottom:
                keep.append(False)
                break
        else:
            keep.append(True)
    if all(keep):
        return keypoints.copy()
    return keypoints[keep] if any(keep) else keypoints[:0].copy()


def _filter_single_hole(keypoints: np.ndarray, holes: np.ndarray, shape: tuple[int, ...] | None) -> np.ndarray:
    """Compare centers to the four edges of a nonempty slice, closing only the frame boundary."""
    left, top, right, bottom = holes[0].tolist()
    if shape is not None:
        left, right, _ = slice(left, right).indices(shape[1])
        top, bottom, _ = slice(top, bottom).indices(shape[0])
    if left >= right or top >= bottom:
        return keypoints.copy()

    if len(keypoints) == 1 and keypoints.dtype.itemsize <= 8:
        px, py = keypoints[0, :2].tolist()
        if not (math.isfinite(px) and math.isfinite(py)):
            return keypoints.copy()
        col = _dropout_pixel_index(px, shape[1] if shape is not None else None)
        row = _dropout_pixel_index(py, shape[0] if shape is not None else None)
        return keypoints[:0].copy() if left <= col < right and top <= row < bottom else keypoints.copy()

    x, y = keypoints[:, :2].T
    # Explicit float64 scalars keep half pixels exact even with float16 coordinates.
    if shape is None and holes.dtype.itemsize >= 8:
        if keypoints.dtype.itemsize > 8 and (
            min(left, top) <= -_MAX_FLOAT64_EDGE or max(right, bottom) > _MAX_FLOAT64_EDGE
        ):
            return _filter_sparse_keypoints(keypoints, holes, None)
        x1, y1 = np.float64(_literal_edge(left)), np.float64(_literal_edge(top))
        x2, y2 = np.float64(_literal_edge(right)), np.float64(_literal_edge(bottom))
    else:
        x1, y1 = np.float64(left - 0.5), np.float64(top - 0.5)
        x2, y2 = np.float64(right - 0.5), np.float64(bottom - 0.5)
    inside = (x >= x1) & (y >= y1)
    inside &= x <= x2 if shape is not None and right == shape[1] else x < x2
    inside &= y <= y2 if shape is not None and bottom == shape[0] else y < y2
    np.logical_not(inside, out=inside)
    return keypoints[inside]


def _dropout_hole_edges(holes: np.ndarray, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """Map slice bounds to half-open intervals in the comparison precision."""
    height, width = shape[:2]
    # Move both ends at the closed frame boundary, keeping empty slices empty.
    if dtype == np.float64:
        x_end = math.nextafter(width - 0.5, math.inf)
        y_end = math.nextafter(height - 0.5, math.inf)
    else:
        x_end = np.nextafter(dtype.type(width - 0.5), dtype.type(np.inf))
        y_end = np.nextafter(dtype.type(height - 0.5), dtype.type(np.inf))

    if len(holes) <= _MAX_INDIVIDUAL_DROPOUT_SLICES:
        edges = []
        for left, top, right, bottom in _dropout_slices(holes, shape):
            edges.append(
                (
                    x_end if left == width else left - 0.5,
                    y_end if top == height else top - 0.5,
                    x_end if right == width else right - 0.5,
                    y_end if bottom == height else bottom - 0.5,
                )
            )
        return np.asarray(edges, dtype=dtype)

    # Match slice.indices in bulk. Cropped boxes may have negative starts or stops.
    limits = np.array([width, height, width, height])
    if holes.min() < 0:
        holes = np.where(holes < 0, np.maximum(holes + limits, 0), holes)
    return np.where(holes >= limits, [x_end, y_end, x_end, y_end], np.subtract(holes, 0.5, dtype=dtype))


def _covered_by_holes(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Reduce a block of rectangles to a single coverage flag per point."""
    # Transposing pays off when rectangles substantially outnumber points.
    if len(x) * 2 < len(edges):
        x1, y1, x2, y2 = edges.T
        x, y = x[:, None], y[:, None]
        axis = 1
    else:
        x1, y1, x2, y2 = edges.T[:, :, None]
        axis = 0
    inside = x >= x1
    inside &= x < x2
    inside &= y >= y1
    inside &= y < y2
    return inside.any(axis=axis)


def _filter_hole_union(keypoints: np.ndarray, edges: np.ndarray, xy: np.ndarray | None = None) -> np.ndarray:
    """Bound the comparison workspace for large grids without rasterizing holes."""
    if xy is None:
        xy = keypoints[:, :2].T
    if edges.dtype == np.float32:
        xy = np.ascontiguousarray(xy)
    x, y = xy
    if len(edges) * len(keypoints) <= _TARGET_HOLE_COMPARISONS:
        return keypoints[~_covered_by_holes(x, y, edges)]
    # Process at least 64 holes at once to amortize the reduction on dense inputs.
    block_size = max(_HOLE_BLOCK_SIZE, _TARGET_HOLE_COMPARISONS // len(keypoints))
    covered = _covered_by_holes(x, y, edges[:block_size])
    for start in range(block_size, len(edges), block_size):
        covered |= _covered_by_holes(x, y, edges[start : start + block_size])
    np.logical_not(covered, out=covered)
    return keypoints[covered]


def _literal_edge(edge: int) -> float:
    """Return the first float64 at or above the exact edge minus half a pixel."""
    if -_MAX_FLOAT64_EDGE < edge <= _MAX_FLOAT64_EDGE:
        return edge - 0.5
    # At this scale the representable coordinates are all integral.
    rounded = float(edge)
    return math.nextafter(rounded, math.inf) if rounded < edge else rounded


def _filter_literal_holes(keypoints: np.ndarray, holes: np.ndarray) -> np.ndarray:
    """Keep shape-free comparisons exact even beyond float64's consecutive integers."""
    if keypoints.dtype.kind in "iu":
        # Integer centers already are pixel indices.
        return _filter_hole_union(keypoints, holes)
    if len(holes) == 1:
        return _filter_single_hole(keypoints, holes, None)
    if holes.dtype.itemsize < 8 or (holes.min() > -_MAX_FLOAT64_EDGE and holes.max() <= _MAX_FLOAT64_EDGE):
        return _filter_hole_union(keypoints, holes - 0.5)
    if len(keypoints) < _MIN_WIDE_HOLE_POINTS or keypoints.dtype.itemsize > 8:
        return _filter_sparse_keypoints(keypoints, holes, None)

    # Resolve only inexact bounds in Python, once per edge instead of once per point.
    edges = holes - 0.5
    extreme = (holes <= -_MAX_FLOAT64_EDGE) | (holes > _MAX_FLOAT64_EDGE)
    edges[extreme] = [_literal_edge(edge) for edge in holes[extreme].tolist()]
    return _filter_hole_union(keypoints, edges)


def _filter_keypoints_in_holes(
    keypoints: np.ndarray,
    holes: np.ndarray,
    *,
    shape: tuple[int, ...] | None = None,
    **params: object,
) -> np.ndarray:
    """Filter by the union of holes, accounting for the frame boundary when available.

    Args:
        keypoints (np.ndarray): Rows starting with xy coordinates.
        holes (np.ndarray): Integer rectangles with exclusive upper bounds.
        shape (tuple[int, ...] | None): Image shape starting with height and width.
        **params (object): Unused transform parameters.

    Returns:
        np.ndarray: Original rows whose pixels are outside the holes.

    """
    count = len(keypoints)
    if count == 0 or len(holes) == 0:
        return keypoints if count == 0 else keypoints.copy()
    if count == 1 and len(holes) == 1 and keypoints.dtype.itemsize <= 8:
        return _filter_single_hole(keypoints, holes, shape)
    if count <= _MAX_SPARSE_POINTS and len(holes) <= _MAX_SPARSE_HOLES and keypoints.dtype.itemsize <= 8:
        return _filter_sparse_keypoints(keypoints, holes, shape)

    if shape is None:
        return _filter_literal_holes(keypoints, holes)
    return _filter_frame_holes(keypoints, holes, shape)


def _filter_frame_holes(keypoints: np.ndarray, holes: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Compare pixel indices to integer slices if the frame exceeds float64 precision."""
    if shape[0] > _MAX_FLOAT64_EDGE or shape[1] > _MAX_FLOAT64_EDGE:
        bounds = np.asarray(_dropout_slices(holes, shape), dtype=np.intp)
        return _filter_hole_union(keypoints, bounds, _wide_frame_pixels(keypoints, shape))
    if len(holes) == 1:
        return _filter_single_hole(keypoints, holes, shape)

    dtype = np.dtype(np.float64) if keypoints.dtype.itemsize <= 8 else np.dtype(keypoints.dtype.type)
    if (
        len(keypoints) * len(holes) >= _MIN_FLOAT32_COMPARISONS
        and keypoints.dtype == np.float32
        and max(shape[:2]) <= _MAX_FLOAT32_FRAME
    ):
        dtype = keypoints.dtype
    return _filter_hole_union(keypoints, _dropout_hole_edges(holes, shape, dtype))


@handle_empty_array("bboxes")
def resize_boxes_to_visible_area(
    boxes: np.ndarray,
    hole_mask: np.ndarray,
) -> np.ndarray:
    """Resize boxes to largest visible rectangular region inside hole_mask. boxes (N,4);
    hole_mask: binary. Returns resized boxes for dropout bbox handling.
    """
    new_boxes: list[np.ndarray] = []
    for box, (x1, y1, x2, y2) in zip(boxes, boxes[:, :4].astype(int).tolist(), strict=True):
        x, y, width, height = cv2.boundingRect((hole_mask[y1:y2, x1:x2] == 0).view(np.uint8))
        if not width:
            continue

        # Update only the coordinate part of the box
        new_box = box.copy()
        new_box[:4] = x1 + x, y1 + y, x1 + x + width, y1 + y + height
        new_boxes.append(new_box)

    return np.array(new_boxes) if new_boxes else np.zeros((0, boxes.shape[1]), dtype=boxes.dtype)


def filter_bboxes_by_holes(
    bboxes: np.ndarray,
    holes: np.ndarray,
    image_shape: tuple[int, int],
    min_area: float,
    min_visibility: float,
) -> np.ndarray:
    """Filter bboxes overlapping holes by area and visibility. min_area, min_visibility; resizes to
    visible region. Returns filtered bboxes.

    This function filters bounding boxes by holes.

    Args:
        bboxes (np.ndarray): Array of bounding boxes.
        holes (np.ndarray): Array of holes.
        image_shape (tuple[int, int]): Shape of the image.
        min_area (float): Minimum area of a bounding box.
        min_visibility (float): Minimum visibility of a bounding box.

    Returns:
        np.ndarray: Filtered bounding boxes.

    """
    if len(bboxes) == 0 or len(holes) == 0:
        return bboxes

    hole_mask = np.zeros(image_shape, dtype=np.uint8)
    for hole in holes:
        x_min, y_min, x_max, y_max = hole.astype(int)
        hole_mask[y_min:y_max, x_min:x_max] = 1

    # Filter boxes by area and visibility
    bboxes_int = bboxes[:, :4].astype(int)  # later columns hold labels, which may be NaN-coded
    box_areas = (bboxes_int[:, 2] - bboxes_int[:, 0]) * (bboxes_int[:, 3] - bboxes_int[:, 1])
    intersection_areas = np.array([cv2.countNonZero(hole_mask[y:y2, x:x2]) for x, y, x2, y2 in bboxes_int.tolist()])
    remaining_areas = box_areas - intersection_areas
    # Safe division: avoid division by zero when box_areas=0
    visibility_ratios = np.divide(
        remaining_areas,
        box_areas,
        out=np.zeros_like(remaining_areas, dtype=np.float64),
        where=box_areas != 0,
    )
    mask = (remaining_areas >= min_area) & (visibility_ratios >= min_visibility) & (remaining_areas > 0)

    valid_boxes = bboxes[mask]
    if len(valid_boxes) == 0:
        return np.empty((0, bboxes.shape[1]))

    # Try to resize valid boxes
    return resize_boxes_to_visible_area(valid_boxes, hole_mask)


def calculate_grid_dimensions(
    image_shape: tuple[int, int],
    unit_size_range: tuple[int, int] | None,
    holes_number_xy: tuple[int, int] | None,
    random_generator: np.random.Generator,
) -> tuple[int, int]:
    """Calculate grid unit dimensions (height, width) for GridDropout. unit_size_range or
    holes_number_xy; random_generator. Returns (unit_h, unit_w).

    This function determines the size of grid units based on the input parameters.
    It supports three modes of operation:
    1. Using a range of unit sizes
    2. Using a specified number of holes in x and y directions
    3. Falling back to a default calculation

    Args:
        image_shape (tuple[int, int]): The shape of the image as (height, width).
        unit_size_range (tuple[int, int] | None, optional): A range of possible unit sizes.
            If provided, a random size within this range will be chosen for both height and width.
        holes_number_xy (tuple[int, int] | None, optional): The number of holes in the x and y directions.
            If provided, the grid dimensions will be calculated to fit this number of holes.
        random_generator (np.random.Generator): The random generator to use for generating random values.

    Returns:
        tuple[int, int]: The calculated grid unit dimensions as (unit_height, unit_width).

    Notes:
        - A `unit_size_range` beyond the shortest image edge is clamped to it with a `UserWarning`.
        - If both unit_size_range and holes_number_xy are None, the function falls back to a default calculation,
          where the grid unit size is set to max(2, image_dimension // 10) for both height and width.
        - The function prioritizes unit_size_range over holes_number_xy if both are provided.
        - When using holes_number_xy, the actual number of holes may be slightly different due to integer division.

    Examples:
        >>> import numpy as np
        >>> image_shape = (100, 200)
        >>> random_generator = np.random.default_rng(137)
        >>> # One random unit size from [10, 20] for both sides
        >>> unit_height, unit_width = calculate_grid_dimensions(image_shape, (10, 20), None, random_generator)
        >>> unit_height == unit_width
        True

        >>> # (200 // 5, 100 // 10) from 5 holes along x and 10 along y
        >>> calculate_grid_dimensions(image_shape, None, (5, 10), random_generator)
        (10, 40)

        >>> # Default calculation: max(2, dimension // 10)
        >>> calculate_grid_dimensions(image_shape, None, None, random_generator)
        (10, 20)

    """
    height, width = image_shape[:2]

    if unit_size_range is not None:
        low, high = unit_size_range
        shortest_edge = min(image_shape[:2])
        if high > shortest_edge:
            warnings.warn(
                "unit_size_range exceeds the shortest image edge; it is clamped to the edge.",
                UserWarning,
                stacklevel=2,
            )
            low, high = min(low, shortest_edge), shortest_edge
        unit_size = int(random_generator.integers(low, high + 1))
        return unit_size, unit_size

    if holes_number_xy:
        holes_number_x, holes_number_y = holes_number_xy
        unit_width = width // holes_number_x
        unit_height = height // holes_number_y
        return unit_height, unit_width

    # Default fallback
    unit_width = max(2, width // 10)
    unit_height = max(2, height // 10)
    return unit_height, unit_width


def generate_grid_holes(
    image_shape: tuple[int, int],
    grid: tuple[int, int],
    ratio: float,
    random_offset: bool,
    shift_xy: tuple[int, int],
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate rectangular holes for GridDropout from uniform grid. grid (rows,cols), ratio,
    random_offset, shift_xy. Returns (n_holes, 4) [x1,y1,x2,y2].

    This function creates a grid of holes for use in the GridDropout augmentation technique.
    It allows for customization of the grid size, hole size ratio, and positioning of holes.

    Args:
        image_shape (tuple[int, int]): The shape of the image as (height, width).
        grid (tuple[int, int]): The grid size as (rows, columns). This determines the number of cells
            in the grid, where each cell may contain a hole.
        ratio (float): The ratio of the hole size to the grid cell size. Should be between 0 and 1.
            A ratio of 1 means the hole will fill the entire grid cell.
        random_offset (bool): If True, applies random offsets to each hole within its grid cell.
            If False, uses the global shift specified by shift_xy.
        shift_xy (tuple[int, int]): The global shift to apply to all holes as (shift_x, shift_y).
            Only used when random_offset is False.
        random_generator (np.random.Generator): The random generator for generating random offsets
            and shuffling.

    Returns:
        np.ndarray: An array of hole coordinates, where each hole is represented as
            [x1, y1, x2, y2]. The shape of the array is (n_holes, 4), where n_holes
            is determined by the grid size.

    Notes:
        - The function first creates a uniform grid based on the image shape and specified grid size.
        - Hole sizes are calculated based on the provided ratio and grid cell sizes.
        - If random_offset is True, each hole is randomly positioned within its grid cell.
        - If random_offset is False, all holes are shifted by the global shift_xy value.
        - The function ensures that all holes remain within the image boundaries.

    Examples:
        >>> import numpy as np
        >>> image_shape = (100, 100)
        >>> grid = (5, 5)
        >>> ratio = 0.5
        >>> random_offset = True
        >>> shift_xy = (0, 0)
        >>> random_generator = np.random.default_rng(137)
        >>> holes = generate_grid_holes(image_shape, grid, ratio, random_offset, shift_xy, random_generator)
        >>> holes.shape  # one [x1, y1, x2, y2] row per grid cell
        (25, 4)

    """
    height, width = image_shape[:2]

    # Generate the uniform grid
    cells = split_uniform_grid(image_shape, grid, random_generator)

    cell_heights = cells[:, 2] - cells[:, 0]
    cell_widths = cells[:, 3] - cells[:, 1]
    hole_heights = np.clip(cell_heights * ratio, 1, cell_heights - 1).astype(int)
    hole_widths = np.clip(cell_widths * ratio, 1, cell_widths - 1).astype(int)

    max_offset_y = cell_heights - hole_heights
    max_offset_x = cell_widths - hole_widths

    if random_offset:
        # Generate random offsets for each hole
        offset_y = random_generator.integers(0, max_offset_y + 1)
        offset_x = random_generator.integers(0, max_offset_x + 1)
    else:
        # Use global shift
        offset_y = np.full_like(max_offset_y, shift_xy[1])
        offset_x = np.full_like(max_offset_x, shift_xy[0])

    x_min = np.clip(cells[:, 1] + offset_x, 0, width - hole_widths)
    y_min = np.clip(cells[:, 0] + offset_y, 0, height - hole_heights)
    x_max = np.minimum(x_min + hole_widths, width)
    y_max = np.minimum(y_min + hole_heights, height)

    return np.column_stack((x_min, y_min, x_max, y_max))


@handle_empty_array("bboxes")
def mask_dropout_bboxes(
    bboxes: np.ndarray,
    dropout_mask: np.ndarray,
    image_shape: tuple[int, int],
    min_area: float,
    min_visibility: float,
) -> np.ndarray:
    """Filter bboxes by visible area under dropout_mask. min_area, min_visibility; removes boxes
    fully inside dropped region. For MaskDropout.

    Args:
        bboxes (np.ndarray): Array of bounding boxes with shape (num_boxes, 4+)
        dropout_mask (np.ndarray): Binary mask indicating dropped areas
        image_shape (tuple[int, int]): Shape of the image (height, width)
        min_area (float): Minimum area of a bounding box to keep
        min_visibility (float): Minimum visibility ratio of a bounding box to keep

    Returns:
        np.ndarray: Filtered and resized bounding boxes

    """
    height, width = image_shape

    # Use floor for inclusive min corners and ceil for exclusive max corners so
    # fractional coordinates don't silently lose a pixel row/column.  Clip to
    # valid image bounds to handle bboxes that extend outside the image (e.g.
    # when clip_after_transform=False in BboxParams).
    x_min = np.clip(np.floor(bboxes[:, 0]).astype(np.int32), 0, width)
    y_min = np.clip(np.floor(bboxes[:, 1]).astype(np.int32), 0, height)
    x_max = np.clip(np.ceil(bboxes[:, 2]).astype(np.int32), 0, width)
    y_max = np.clip(np.ceil(bboxes[:, 3]).astype(np.int32), 0, height)

    box_areas = (x_max - x_min) * (y_max - y_min)

    # For typical detection workloads, summing the covered subregions directly is cheaper
    # than building a full-image integral map. Switch only when boxes collectively cover
    # the image many times over.
    total_bbox_area = box_areas.sum(dtype=np.int64)
    if total_bbox_area > dropout_mask.size * 8:
        integral_mask = np.pad(dropout_mask.astype(np.int64), ((1, 0), (1, 0)))
        integral_mask = integral_mask.cumsum(axis=0).cumsum(axis=1)
        dropped_areas = (
            integral_mask[y_max, x_max]
            - integral_mask[y_min, x_max]
            - integral_mask[y_max, x_min]
            + integral_mask[y_min, x_min]
        )
    else:
        dropped_areas = np.array(
            [reduce_sum(dropout_mask[y1:y2, x1:x2]) for x1, y1, x2, y2 in zip(x_min, y_min, x_max, y_max, strict=True)],
            dtype=np.int64,
        )

    visible_areas = box_areas - dropped_areas

    visibility_ratio = np.divide(
        visible_areas,
        box_areas,
        out=np.zeros_like(visible_areas, dtype=np.float64),
        where=box_areas != 0,
    )

    keep_mask = (visible_areas >= min_area) & (visibility_ratio >= min_visibility)

    return bboxes[keep_mask]


def _visible_mask_pixel(dropout_mask: np.ndarray, px: float, py: float, width: int, height: int) -> bool:
    """Check the selected integer pixel before indexing, including on virtual masks."""
    if not (math.isfinite(px) and math.isfinite(py)):
        return False
    col = _dropout_pixel_index(px, width)
    row = _dropout_pixel_index(py, height)
    return 0 <= col < width and 0 <= row < height and not dropout_mask[row, col]


@handle_empty_array("keypoints")
def mask_dropout_keypoints(
    keypoints: np.ndarray,
    dropout_mask: np.ndarray,
) -> np.ndarray:
    """Keep rows on visible pixels inside the mask frame.

    A tie between pixel centers belongs to the higher index. The outer half-pixel
    boundaries belong to the first and last pixels.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (num_keypoints, 2+)
        dropout_mask (np.ndarray): Binary mask indicating dropped areas

    Returns:
        np.ndarray: Filtered keypoints

    """
    height, width = dropout_mask.shape
    if not (width and height):
        return keypoints[:0].copy()
    if len(keypoints) == 1:
        px, py = keypoints[0, :2].tolist()
        return keypoints.copy() if _visible_mask_pixel(dropout_mask, px, py, width, height) else keypoints[:0].copy()

    if len(keypoints) <= _MAX_SPARSE_MASK_POINTS and keypoints.dtype.itemsize <= 8:
        keep = [_visible_mask_pixel(dropout_mask, px, py, width, height) for px, py in keypoints[:, :2].tolist()]
        if all(keep):
            return keypoints.copy()
        return keypoints[keep] if any(keep) else keypoints[:0].copy()

    if width > _MAX_FLOAT64_EDGE or height > _MAX_FLOAT64_EDGE:
        cols, rows = _wide_frame_pixels(keypoints, dropout_mask.shape)
        visible = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        if visible.all():
            visible = dropout_mask[rows, cols] == 0
        else:
            visible[visible] = dropout_mask[rows[visible], cols[visible]] == 0
        return keypoints[visible]

    return _filter_mask_keypoints(keypoints, dropout_mask)


def _filter_mask_keypoints(keypoints: np.ndarray, dropout_mask: np.ndarray) -> np.ndarray:
    """Gather in-frame mask values using a private, contiguous coordinate buffer."""
    height, width = dropout_mask.shape
    # Widen before adding the half pixel. A float32 addition rounds the
    # predecessor of 0.5 up to 1. Keep the original rows untouched.
    coords = np.array(keypoints[:, :2].T, dtype=np.promote_types(keypoints.dtype, np.float64), order="C")
    x, y = coords
    visible = (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)
    all_visible = visible.all()
    if not all_visible:
        coords = coords[:, visible]
    if keypoints.dtype == np.float32:
        # All coordinates are now nonnegative after the shift, so casting floors them.
        coords += 0.5
    else:
        lower = np.floor(coords)
        coords = lower + (coords >= lower + 0.5)
    # Clamp only the closed outer edges. Use a single flat index when the
    # mask needs no copy and every offset fits in a signed 32-bit integer.
    flat = dropout_mask.flags.c_contiguous and dropout_mask.size < 2**31
    cols, rows = coords.astype(np.int32 if flat else np.intp)
    np.minimum(cols, width - 1, out=cols)
    np.minimum(rows, height - 1, out=rows)
    if flat:
        rows *= width
        rows += cols
        hidden = dropout_mask.ravel()[rows]
    else:
        hidden = dropout_mask[rows, cols]
    keep_mask = np.logical_not(hidden, out=hidden) if hidden.dtype == np.bool_ else hidden == 0
    if all_visible:
        return keypoints[keep_mask]
    visible[visible] = keep_mask
    return keypoints[visible]


def label(mask: np.ndarray, return_num: bool = False, connectivity: int = 2) -> np.ndarray | tuple[np.ndarray, int]:
    """Label connected regions of an integer array. OpenCV connectedComponents; connectivity 1 or 2.
    return_num: also return label count. For mask-based hole sampling.

    This function uses OpenCV's connectedComponents under the hood but mimics
    the behavior of scikit-image's label function.

    Args:
        mask (np.ndarray): The array to label. Must be of integer type.
        return_num (bool): If True, return the number of labels (default: False).
        connectivity (int): Maximum number of orthogonal hops to consider a pixel/voxel
                            as a neighbor. Accepted values are 1 or 2. Default is 2.

    Returns:
        np.ndarray | tuple[np.ndarray, int]: Labeled array, where all connected regions are
        assigned the same integer value. If return_num is True, it also returns the number of labels.

    """
    cv2_connectivity = 4 if connectivity == 1 else 8
    if mask.dtype == np.bool_:
        # True is the only possible foreground class, so skip the class discovery and the comparison copy.
        num_labels, labels = cv2.connectedComponents(mask, connectivity=cv2_connectivity)
        labeled = labels.reshape(mask.shape)
        return (labeled, num_labels - 1) if return_num else labeled

    values = np.unique(mask[mask != 0])
    if not values.size:
        labeled = np.zeros_like(mask, dtype=np.int32)
        return (labeled, 0) if return_num else labeled

    num_labels, labels = cv2.connectedComponents(mask == values[0], connectivity=cv2_connectivity)
    labeled = labels.reshape(mask.shape)
    num_labels -= 1
    for value in values[1:]:
        foreground = mask == value
        component_count, components = cv2.connectedComponents(foreground, connectivity=cv2_connectivity)
        np.add(components.reshape(mask.shape), num_labels, out=labeled, where=foreground)
        num_labels += component_count - 1

    return (labeled, num_labels) if return_num else labeled


def get_holes_from_boxes(
    target_boxes: np.ndarray,
    num_holes_per_box: int,
    hole_height_range: tuple[float, float],
    hole_width_range: tuple[float, float],
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate rectangular holes inside bounding boxes. num_holes_per_box, height/width ranges
    (relative). Returns (n, 4) [x1,y1,x2,y2]. For CoarseDropout.
    """
    num_boxes = len(target_boxes)

    box_widths = target_boxes[:, 2] - target_boxes[:, 0]
    box_heights = target_boxes[:, 3] - target_boxes[:, 1]

    # Sample hole dimensions (N, num_holes)
    hole_heights = (
        random_generator.uniform(
            hole_height_range[0],
            hole_height_range[1],
            size=(num_boxes, num_holes_per_box),
        )
        * box_heights[:, None]
    ).astype(np.int32)

    hole_widths = (
        random_generator.uniform(
            hole_width_range[0],
            hole_width_range[1],
            size=(num_boxes, num_holes_per_box),
        )
        * box_widths[:, None]
    ).astype(np.int32)

    # Sample positions (N, num_holes)
    x_offsets = random_generator.uniform(0, 1, size=(num_boxes, num_holes_per_box)) * (
        box_widths[:, None] - hole_widths
    )
    y_offsets = random_generator.uniform(0, 1, size=(num_boxes, num_holes_per_box)) * (
        box_heights[:, None] - hole_heights
    )

    x_min = target_boxes[:, 0, None] + x_offsets
    y_min = target_boxes[:, 1, None] + y_offsets
    x_max = x_min + hole_widths
    y_max = y_min + hole_heights

    return np.stack([x_min, y_min, x_max, y_max], axis=-1).astype(np.int32).reshape(-1, 4)


def sample_points_from_components(
    mask: np.ndarray,
    num_points: int,
    random_generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample random points from connected components in a labeled mask. num_points per component.
    Returns (centers, obj_sizes) for mask-based dropout hole sampling.

    Args:
        mask (np.ndarray): Binary mask
        num_points (int): Number of points to sample
        random_generator (np.random.Generator): Random number generator

    Returns:
        tuple[np.ndarray, np.ndarray] | None: Tuple of (x_coordinates, y_coordinates) or None if no valid components

    """
    binary_mask = mask if mask.dtype == np.bool_ else mask.astype(np.uint8, copy=False)
    num_labels, labels = cv2.connectedComponents(binary_mask)
    if num_labels <= 1:
        return None

    flat_labels = labels.ravel()
    points = np.flatnonzero(flat_labels)
    component_labels = flat_labels[points]
    order = np.argsort(component_labels, kind="stable")
    points = points[order]
    sorted_labels = component_labels[order]
    starts = np.flatnonzero(np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
    counts = np.diff(starts, append=sorted_labels.size)

    sampled_points = np.empty(len(starts) * num_points, dtype=np.intp)
    obj_sizes = np.empty(sampled_points.size, dtype=np.float32)

    offset = 0
    for start, count in zip(starts, counts, strict=True):
        sampled_indices = start + random_generator.integers(0, count, size=num_points)
        next_offset = offset + num_points
        sampled_points[offset:next_offset] = points[sampled_indices]
        obj_sizes[offset:next_offset] = np.sqrt(count)
        offset = next_offset

    centers = np.empty((sampled_points.size, 2), dtype=np.int32)
    np.divmod(sampled_points, labels.shape[1], out=(centers[:, 1], centers[:, 0]))
    return centers, obj_sizes


def get_holes_from_mask(
    mask: np.ndarray,
    num_holes_per_obj: int,
    mask_indices: list[int],
    hole_height_range: tuple[float, float],
    hole_width_range: tuple[float, float],
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate rectangular holes from a segmentation mask. mask_indices select objects;
    num_holes_per_obj, hole height/width ranges (relative). Returns (n, 4).

    Args:
        mask (np.ndarray): Segmentation mask.
        num_holes_per_obj (int): Holes to sample per object.
        mask_indices (list[int]): Object indices to use.
        hole_height_range (tuple[float, float]): Relative height range.
        hole_width_range (tuple[float, float]): Relative width range.
        random_generator (np.random.Generator): RNG.

    Returns:
        np.ndarray: Holes (n, 4) [x1,y1,x2,y2].

    """
    binary_mask = np.isin(mask[..., 0], np.array(mask_indices)) if mask.shape[-1] else None
    if binary_mask is None or not np.any(binary_mask):  # If no target objects found
        return np.array([], dtype=np.int32).reshape((0, 4))

    result = sample_points_from_components(binary_mask, num_holes_per_obj, random_generator)
    if result is None:
        return np.array([], dtype=np.int32).reshape((0, 4))

    centers, obj_sizes = result
    num_centers = len(centers)
    height, width = mask.shape[:2]

    # Sample hole dimensions (N,) using per-component object sizes
    hole_heights = (
        random_generator.uniform(
            hole_height_range[0],
            hole_height_range[1],
            size=num_centers,
        )
        * obj_sizes
    )
    hole_widths = (
        random_generator.uniform(
            hole_width_range[0],
            hole_width_range[1],
            size=num_centers,
        )
        * obj_sizes
    )

    half_heights = hole_heights // 2
    half_widths = hole_widths // 2

    holes = np.column_stack(
        [
            centers[:, 0] - half_widths,  # x_min
            centers[:, 1] - half_heights,  # y_min
            centers[:, 0] + half_widths,  # x_max
            centers[:, 1] + half_heights,  # y_max
        ],
    ).astype(np.int32)

    # Clip holes to image boundaries
    holes[:, 0] = np.clip(holes[:, 0], 0, width - 1)  # x_min
    holes[:, 1] = np.clip(holes[:, 1], 0, height - 1)  # y_min
    holes[:, 2] = np.clip(holes[:, 2], 0, width)  # x_max
    holes[:, 3] = np.clip(holes[:, 3], 0, height)  # y_max

    # Filter out holes that became too small after clipping
    valid_holes = (holes[:, 2] - holes[:, 0] > 0) & (holes[:, 3] - holes[:, 1] > 0)
    return holes[valid_holes]


def mask_to_rects(mask: np.ndarray) -> np.ndarray:
    """Decompose binary mask zero-regions into axis-aligned rectangles. Returns list of [x1,y1,x2,y2].
    For hole extraction in mask-based dropout.

    Finds all horizontal zero-runs across every row at once, sorts them by
    (x_start, x_end, row), then groups consecutive rows with identical spans
    into a single rectangle — all without a Python loop.

    Args:
        mask (np.ndarray): 2D uint8 mask where 0 indicates a dropped region.

    Returns:
        np.ndarray: Array of shape (N, 4) with [x1, y1, x2, y2] rectangles, or empty (0, 4) array.

    """
    height, width = mask.shape
    padded = np.zeros((height, width + 2), dtype=bool)
    padded[:, 1:-1] = mask == 0

    # Every zero-run has one rising and one falling edge, so row-major edges alternate between start and end.
    row_indices, x_edges = np.divmod(np.flatnonzero(padded[:, 1:] != padded[:, :-1]), width + 1)
    row_indices, x_starts, x_ends = row_indices[::2], x_edges[::2], x_edges[1::2]

    if len(row_indices) == 0:
        return np.empty((0, 4), dtype=np.int32)

    # Two stable sorts keep rows ascending within a span; the narrow key dtype selects NumPy's radix sort.
    key_dtype = np.min_scalar_type(width)
    order = np.argsort(x_ends.astype(key_dtype), kind="stable")
    order = order[np.argsort(x_starts[order].astype(key_dtype), kind="stable")]
    row_indices = row_indices[order]
    x_starts = x_starts[order]
    x_ends = x_ends[order]

    # A new rectangle begins when the span changes OR there is a row gap.
    span_changed = (x_starts[1:] != x_starts[:-1]) | (x_ends[1:] != x_ends[:-1])
    row_gap = row_indices[1:] != row_indices[:-1] + 1
    first = np.flatnonzero(np.concatenate(([True], span_changed | row_gap)))
    last = np.append(first[1:], len(row_indices)) - 1

    rects = np.stack([x_starts[first], row_indices[first], x_ends[first], row_indices[last] + 1], axis=1)
    return rects.astype(np.int32)


def generate_grid_mask_holes(
    image_shape: tuple[int, int],
    num_grid: int,
    line_width_ratio: float,
    rotation: float,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate grid-line shaped holes for GridMask. num_grid, line_width_ratio, rotation.
    Returns (n_holes, 4) [x1,y1,x2,y2]. Horizontal and vertical grid lines.

    Args:
        image_shape (tuple[int, int]): (height, width) of the image.
        num_grid (int): Number of grid divisions along the shorter side.
        line_width_ratio (float): Width of masked lines as fraction of grid cell size.
        rotation (float): Rotation angle in radians.
        random_generator (np.random.Generator): NumPy random generator.

    Returns:
        np.ndarray: Array of holes as (N, 4) with [x1, y1, x2, y2] format.

    """
    height, width = image_shape
    shorter = min(height, width)
    cell_size = max(2, shorter // num_grid)
    line_width = max(1, int(cell_size * line_width_ratio))

    if abs(rotation) < 1e-6:
        holes = []
        offset_x = int(random_generator.integers(0, cell_size))
        offset_y = int(random_generator.integers(0, cell_size))

        col_x = offset_x
        while col_x < width:
            col_x_end = min(col_x + line_width, width)
            holes.append([col_x, 0, col_x_end, height])
            col_x += cell_size

        row_y = offset_y
        while row_y < height:
            row_y_end = min(row_y + line_width, height)
            holes.append([0, row_y, width, row_y_end])
            row_y += cell_size

        return np.array(holes, dtype=np.int32) if holes else np.empty((0, 4), dtype=np.int32)

    diag = int(np.sqrt(height**2 + width**2)) + cell_size * 2
    grid_mask = np.ones((diag, diag), dtype=np.uint8)

    offset = int(random_generator.integers(0, cell_size))
    pos = offset
    while pos < diag:
        grid_mask[pos : pos + line_width, :] = 0
        grid_mask[:, pos : pos + line_width] = 0
        pos += cell_size

    center = (diag // 2, diag // 2)
    rot_mat = cv2.getRotationMatrix2D(center, math.degrees(rotation), 1.0)
    grid_3d = grid_mask[..., np.newaxis]
    rotated_3d = warp_affine(grid_3d, rot_mat, (diag, diag), border_value=1)
    rotated = rotated_3d[..., 0]

    start_y = (diag - height) // 2
    start_x = (diag - width) // 2
    return mask_to_rects(rotated[start_y : start_y + height, start_x : start_x + width])
