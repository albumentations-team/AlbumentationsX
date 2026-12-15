"""Weather and outdoor artifact functional helpers."""

from __future__ import annotations

from typing import Any, cast

from albucore import exp as albucore_exp
from albucore import sqrt as albucore_sqrt
from numpy.typing import NDArray

from ._functional_color import (
    equalize,
)
from ._functional_shared import (
    MAX_VALUES_BY_DTYPE,
    NUM_RGB_CHANNELS,
    ImageUInt8,
    add,
    add_weighted,
    clip,
    convert_dtype,
    cv2,
    maybe_process_in_chunks,
    np,
    reduce_sum,
    restore_uint8_working_image,
    to_uint8_working_image,
)
from ._functional_sharpness import (
    convolve,
)

_maybe_process_in_chunks = cast("Any", maybe_process_in_chunks)
_SUN_FLARE_CHUNK_ELEMENTS = 2 * 1024 * 1024
# Keep sustained-batch chunks on Albucore's large-array route while bounding temporary conversion memory.
_FROM_FLOAT_BATCH_MIN_CHUNK_ELEMENTS = 512 * 1024


def add_snow_bleach(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    snow_point: float,
    brightness_coeff: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add a simple snow effect by bleaching out pixels. Brightness increase and
    optional mask; used as a building block for more complex snow augmentations.

    This function simulates a basic snow effect by increasing the brightness of pixels
    that are below a lightness threshold set by snow_point. It operates in the HLS color space
    to modify the lightness channel.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image. Can be either RGB uint8 or
            float32.
        snow_point (float): A float in the range [0, 1], scaled and adjusted to determine
            the threshold for pixel modification. With brightness_coeff > 1, higher values result in more snow.
        brightness_coeff (float): Coefficient applied to increase the brightness of pixels
            below the snow_point threshold. Larger values lead to more pronounced snow effects.
            Should be greater than 1.0 for a visible effect.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with simulated snow effect. The output has
            the same dtype as the input.

    Note:
        - This function converts the image to the HLS color space to modify the lightness channel.
        - The snow effect is created by selectively increasing the brightness of pixels.
        - This method tends to create a 'bleached' look, which may not be as realistic as more
          advanced snow simulation techniques.
        - The function automatically handles both uint8 and float32 input images.

    The snow effect is created through the following steps:
    1. Convert the image from RGB to HLS color space.
    2. Adjust the snow_point threshold.
    3. Increase the lightness of pixels below the threshold.
    4. Convert the image back to RGB.

    Mathematical Formulation:
        Let L be the lightness channel in HLS space and M = 255 for uint8 or 1.0 for float images.
        For each pixel (i, j):
        If L[i, j] < snow_point * M / 2 + M / 3:
            L[i, j] = L[i, j] * brightness_coeff

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, [100, 100, 3], dtype=np.uint8)
        >>> from albumentations.augmentations.pixel.functional import add_snow_bleach
        >>> snowy_image = add_snow_bleach(image, snow_point=0.5, brightness_coeff=1.5)

    References:
        - HLS Color Space: https://en.wikipedia.org/wiki/HSL_and_HSV
        - Original implementation: https://github.com/UjjwalSaxena/Automold--Road-Augmentation-Library

    """
    input_dtype = img.dtype
    if input_dtype.type is np.float16:
        img = convert_dtype(img, np.float32)
    max_value = MAX_VALUES_BY_DTYPE[np.dtype(img.dtype)]

    snow_point = (snow_point * max_value / 2) + (max_value / 3)

    image_hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    if img.dtype == np.uint8:
        # Lightness takes 256 values, so the threshold, scaling and clipping run once per value, not per pixel.
        levels = np.arange(256, dtype=np.float32)
        levels[levels < snow_point] *= brightness_coeff
        lightness_lut = clip(levels, np.uint8)
        # H and S pass through unchanged; one interleaved lookup touches only the lightness plane's values.
        identity = np.arange(256, dtype=np.uint8)
        image_hls = cv2.LUT(image_hls, np.stack([identity, lightness_lut, identity], axis=-1)[:, None, :])
    else:
        lightness_channel = image_hls[:, :, 1]
        np.multiply(lightness_channel, brightness_coeff, out=lightness_channel, where=lightness_channel < snow_point)
        np.clip(lightness_channel, 0, max_value, out=lightness_channel)

    result = cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", cv2.cvtColor(image_hls, cv2.COLOR_HLS2RGB)
    )
    if input_dtype.type is np.float16:
        return convert_dtype(result, cast("np.dtype[np.float16]", input_dtype))
    return result


def generate_snow_textures(
    img_shape: tuple[int, int],
    random_generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate snow texture and sparkle mask for add_snow_texture. Returns texture
    and mask arrays; uses random generator for reproducibility.

    Args:
        img_shape (tuple[int, int]): Image shape.
        random_generator (np.random.Generator): Random generator to use.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple of (snow_texture, sparkle_mask) arrays.

    """
    # Generate base snow texture
    snow_texture = random_generator.normal(size=img_shape[:2], loc=0.5, scale=0.3).astype(np.float32)
    snow_texture = cast("NDArray[np.float32]", cv2.GaussianBlur(snow_texture, (0, 0), sigmaX=1, sigmaY=1))

    # Generate sparkle mask
    sparkle_mask = random_generator.random(img_shape[:2]) > 0.99

    return snow_texture, sparkle_mask


def add_snow_texture(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    snow_point: float,
    brightness_coeff: float,
    snow_texture: np.ndarray,
    sparkle_mask: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add snow effect: texture overlay, sparkle, depth gradient, blue tint. snow_point,
    brightness_coeff; takes precomputed snow_texture and sparkle_mask.

    This function simulates snowfall by applying multiple visual effects to the image,
    including brightness adjustment, snow texture overlay, depth simulation, and color tinting.
    The result is a more natural-looking snow effect compared to simple pixel bleaching methods.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image in RGB format.
        snow_point (float): Coefficient that controls the amount and intensity of snow.
            Should be in the range [0, 1], where 0 means no snow and 1 means maximum snow effect.
        brightness_coeff (float): Coefficient for brightness adjustment to simulate the
            reflective nature of snow. Should be in the range [0, 1], where higher values
            result in a brighter image.
        snow_texture (np.ndarray): Snow texture.
        sparkle_mask (np.ndarray): Sparkle mask.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with added snow effect. The output has the
            same dtype as the input.

    Note:
        - The function first converts the image to HSV color space for better control over
          brightness and color adjustments.
        - A snow texture is generated using Gaussian noise and then filtered for a more
          natural appearance.
        - A depth effect is simulated, with more snow at the top of the image and less at the bottom.
        - A slight blue tint is added to simulate the cool color of snow.
        - Random sparkle effects are added to simulate light reflecting off snow crystals.

    The snow effect is created through the following steps:
    1. Brightness adjustment in HSV space
    2. Generation of a snow texture using Gaussian noise
    3. Application of a depth effect to the snow texture
    4. Blending of the snow texture with the original image
    5. Addition of a cool blue tint
    6. Addition of sparkle effects

    Examples:
        >>> import numpy as np
        >>> from albumentations.augmentations.pixel import functional as fpixel
        >>> image = np.random.randint(0, 256, [100, 100, 3], dtype=np.uint8)
        >>> random_generator = np.random.default_rng(137)
        >>> snow_texture, sparkle_mask = fpixel.generate_snow_textures(image.shape[:2], random_generator)
        >>> snowy_image = fpixel.add_snow_texture(image, 0.5, 0.2, snow_texture, sparkle_mask)

    Note:
        This function works with both uint8 and float32 image types, automatically
        handling the conversion between them.

    References:
        - Perlin Noise: https://en.wikipedia.org/wiki/Perlin_noise
        - HSV Color Space: https://en.wikipedia.org/wiki/HSL_and_HSV

    """
    input_dtype = img.dtype
    if input_dtype.type is np.float16:
        img = convert_dtype(img, np.float32)
    max_value = MAX_VALUES_BY_DTYPE[np.dtype(img.dtype)]

    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)

    # Increase brightness
    np.multiply(img_hsv[:, :, 2], 1 + brightness_coeff * snow_point, out=img_hsv[:, :, 2])
    np.clip(img_hsv[:, :, 2], 0, max_value, out=img_hsv[:, :, 2])

    # Generate snow texture
    snow_texture = cast("NDArray[np.float32]", cv2.GaussianBlur(snow_texture, (0, 0), sigmaX=1, sigmaY=1))

    # Create depth effect for snow simulation
    # More snow accumulates at the top of the image, gradually decreasing towards the bottom
    # This simulates natural snow distribution on surfaces
    # The effect is achieved using a linear gradient from 1 (full snow) to 0.2 (less snow)
    rows = img.shape[0]
    depth_effect = np.linspace(1, 0.2, rows, dtype=np.float32)[:, np.newaxis]
    snow_texture *= depth_effect

    snow_layer = (snow_texture * (max_value * snow_point)).astype(np.float32, copy=False)

    # Only apply the snow intensity to the V (brightness) channel to preserve hue
    img_with_snow = img_hsv
    img_with_snow[:, :, 2] += snow_layer

    # Blend with a slight blue tint to simulate cool snow color: 0.85 * x + (0.15 * snow_point) * tint per channel
    hue_max = 180 if img.dtype == np.uint8 else 360
    blue_tint = np.array((0.6 * hue_max, 0.75 * max_value, 1.0 * max_value), dtype=np.float32)
    blue_tint *= np.float32(0.15 * snow_point)
    img_with_snow *= np.float32(0.85)
    img_with_snow += blue_tint

    # Clip H, S, and V channels before converting back to RGB using dynamic max bounds
    img_with_snow[:, :, 0] = np.clip(img_with_snow[:, :, 0], 0, hue_max)
    img_with_snow[:, :, 1] = np.clip(img_with_snow[:, :, 1], 0, max_value)
    img_with_snow[:, :, 2] = np.clip(img_with_snow[:, :, 2], 0, max_value)

    # Convert back to RGB - cast to original dtype before cvtColor
    # to avoid OpenCV misinterpreting float ranges for uint8 inputs
    rgb_snow = cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        cv2.cvtColor(img_with_snow.astype(img.dtype), cv2.COLOR_HSV2RGB),
    )
    del img_with_snow

    # Add some sparkle effects for snow glitter
    rgb_snow[sparkle_mask] = [max_value, max_value, max_value]

    if input_dtype.type is np.float16:
        return convert_dtype(rgb_snow, cast("np.dtype[np.float16]", input_dtype))
    return rgb_snow


def add_rain(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    slant: float,
    drop_length: int,
    drop_width: int,
    drop_color: tuple[int, int, int],
    blur_value: int,
    brightness_coefficient: float,
    rain_drops: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add rain streaks. slant, drop_length, drop_width, drop_color, blur_value,
    brightness_coefficient, rain_drops. Polylines; optional blur. Floating inputs are quantized to uint8 and restored.

    This function adds rain to an image by drawing rain drops on the image.
    The rain drops are drawn using the OpenCV function cv2.polylines.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The image to add rain to.
        slant (float): The slant of the rain drops.
        drop_length (int): The length of the rain drops.
        drop_width (int): The width of the rain drops.
        drop_color (tuple[int, int, int]): The color of the rain drops.
        blur_value (int): The blur value of the rain drops.
        brightness_coefficient (float): The brightness coefficient of the rain drops.
        rain_drops (np.ndarray): The rain drops to draw on the image.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The image with rain added.

    """
    img, input_dtype = to_uint8_working_image(img)
    rain_layer = render_rain_layer(img.shape, slant, drop_length, drop_width, drop_color, blur_value, rain_drops)
    img = img.copy()
    if rain_layer is not None:
        _blend_rain_layer(img, rain_layer, brightness_coefficient)
    return restore_uint8_working_image(img, input_dtype)


def add_rain_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    slant: float,
    drop_length: int,
    drop_width: int,
    drop_color: tuple[int, int, int],
    blur_value: int,
    brightness_coefficient: float,
    rain_drops: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add the same rain to every image of a same-shape (N, H, W, C) batch.

    The rain layer depends only on the image shape and the drops, so it is rasterized and blurred once. Each frame is
    then saturated-added and brightness-scaled on its own, exactly as `add_rain` does for a single image.
    """
    working, input_dtype = to_uint8_working_image(images)
    working = working.copy() if working is images else working
    rain_layer = render_rain_layer(
        working.shape[1:], slant, drop_length, drop_width, drop_color, blur_value, rain_drops
    )
    if rain_layer is not None:
        for frame in working:
            _blend_rain_layer(frame, rain_layer, brightness_coefficient)
    return restore_uint8_working_image(working, input_dtype)


def render_rain_layer(
    image_shape: tuple[int, ...],
    slant: float,
    drop_length: int,
    drop_width: int,
    drop_color: tuple[int, int, int],
    blur_value: int,
    rain_drops: np.ndarray,
) -> np.ndarray | None:
    """Rasterize and blur the uint8 rain layer for an (H, W, C) shape, or return None when there are no drops."""
    if not rain_drops.size:
        return None
    rain_layer = np.zeros(image_shape, dtype=np.uint8)
    end_points = rain_drops + np.array([[slant, drop_length]])
    lines = np.stack((rain_drops, end_points), axis=1).astype(np.int32)
    cv2.polylines(rain_layer, list(lines), False, drop_color, drop_width, lineType=cv2.LINE_4)
    if blur_value > 1:
        cv2.blur(rain_layer, (blur_value, blur_value), dst=rain_layer)
    return rain_layer


def _blend_rain_layer(img: np.ndarray, rain_layer: np.ndarray, brightness_coefficient: float) -> None:
    """Saturated-add the rain layer into `img` in place, then scale brightness, as a uint8 working image."""
    cv2.add(img, rain_layer, dst=img)
    if brightness_coefficient != 1.0:
        multiply = cast("Any", cv2.multiply)
        multiply(img, brightness_coefficient, dst=img, dtype=cv2.CV_8U)


def get_fog_particle_radiuses(
    img_shape: tuple[int, int],
    num_particles: int,
    fog_intensity: float,
    random_generator: np.random.Generator,
) -> list[int]:
    """Generate per-particle radius list for add_fog. num_particles, fog_intensity, image size;
    random_generator samples. Returns list[int].

    Args:
        img_shape (tuple[int, int]): Image shape.
        num_particles (int): Number of fog particles.
        fog_intensity (float): Intensity of the fog effect, between 0 and 1.
        random_generator (np.random.Generator): Random generator to use.

    Returns:
        list[int]: List of radiuses for each fog particle.

    """
    height, width = img_shape[:2]
    max_fog_radius = max(2, int(min(height, width) * 0.1 * fog_intensity))
    min_radius = max(1, max_fog_radius // 2)

    return [int(random_generator.integers(min_radius, max_fog_radius)) for _ in range(num_particles)]


def add_fog(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    fog_intensity: float,
    alpha_coef: float,
    fog_particle_positions: list[tuple[int, int]],
    fog_particle_radiuses: list[int],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add fog with circular particles and alpha blending. fog_intensity, alpha_coef, positions,
    radiuses (lists from get_fog_particle_radiuses). Floating inputs are quantized to uint8 and restored.

    This function adds fog to an image by drawing fog particles on the image.
    The fog particles are drawn using the OpenCV function cv2.circle.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The image to add fog to.
        fog_intensity (float): The intensity of the fog effect, between 0 and 1.
        alpha_coef (float): The coefficient for the alpha blending.
        fog_particle_positions (list[tuple[int, int]]): The positions of the fog particles.
        fog_particle_radiuses (list[int]): The radiuses of the fog particles.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The image with fog added.

    """
    img, input_dtype = to_uint8_working_image(img)
    result = img.copy()
    height, width = result.shape[:2]
    alpha = alpha_coef * fog_intensity

    for (x, y), radius in zip(fog_particle_positions, fog_particle_radiuses, strict=True):
        # Outside the circle the overlay equals the result, and blending a pixel with itself returns it unchanged,
        # so only the circle's bounding box needs blending.
        y_min, y_max = max(0, y - radius), min(height, y + radius + 1)
        x_min, x_max = max(0, x - radius), min(width, x + radius + 1)
        if y_min >= y_max or x_min >= x_max:
            continue
        region = result[y_min:y_max, x_min:x_max]
        overlay = region.copy()
        cv2.circle(
            overlay,
            center=(x - x_min, y - y_min),
            radius=radius,
            color=(255, 255, 255),
            thickness=-1,
        )
        cv2.addWeighted(overlay, alpha, region, 1 - alpha, 0, dst=region)

    # Final subtle blur
    blur_size = max(3, min(img.shape[:2]) // 30)
    if blur_size % 2 == 0:
        blur_size += 1

    blur_view = result[..., 0] if result.ndim == 3 and result.shape[-1] == 1 else result
    cv2.GaussianBlur(blur_view, (blur_size, blur_size), 0, dst=blur_view)

    return restore_uint8_working_image(clip(result, out=result), input_dtype)


def fog_coverage_counts(
    image_shape: tuple[int, int],
    fog_particle_positions: list[tuple[int, int]],
    fog_particle_radiuses: list[int],
) -> np.ndarray:
    """Count how many fog circles cover each pixel of an (H, W) image.

    Circles are rasterized with `cv2.circle` into their image-clipped bounding boxes, the same pixels `add_fog` blends.
    The count map is uint16 unless there are more than 65535 particles.
    """
    height, width = image_shape
    count_type = cv2.CV_16U if len(fog_particle_positions) <= np.iinfo(np.uint16).max else cv2.CV_32S
    counts = np.zeros((height, width), dtype=np.uint16 if count_type == cv2.CV_16U else np.int32)
    for (x, y), radius in zip(fog_particle_positions, fog_particle_radiuses, strict=True):
        y_min, y_max = max(0, y - radius), min(height, y + radius + 1)
        x_min, x_max = max(0, x - radius), min(width, x + radius + 1)
        if y_min >= y_max or x_min >= x_max:
            continue
        disk = np.zeros((y_max - y_min, x_max - x_min), dtype=np.uint8)
        cv2.circle(disk, (x - x_min, y - y_min), radius, 1, -1)
        region = counts[y_min:y_max, x_min:x_max]
        cv2.add(region, disk, dst=region, dtype=count_type)
    return counts


def fog_blend_tables(alpha: float, max_count: int) -> np.ndarray:
    """Return a (K + 1, 256) uint8 table whose row k is one fog blend repeated k times, with K <= max_count.

    Row 0 is the identity. One blend is computed by `cv2.addWeighted` itself, so each row reproduces k sequential
    blends of a white overlay exactly, including the rounding of every intermediate step. Repeated blending converges
    to a fixed point, after which the rows stop changing and K is cut short; a larger count reuses the last row.
    """
    levels = np.arange(256, dtype=np.uint8).reshape(1, 256)
    white = np.full_like(levels, 255)
    rows = [levels[0]]
    for _ in range(max_count):
        blended = cv2.addWeighted(white, alpha, rows[-1].reshape(1, 256), 1 - alpha, 0)[0]
        if np.array_equal(blended, rows[-1]):
            break
        rows.append(blended)
    return np.stack(rows)


def add_fog_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    fog_intensity: float,
    alpha_coef: float,
    fog_particle_positions: list[tuple[int, int]],
    fog_particle_radiuses: list[int],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add the same fog to every image of a same-shape (N, H, W, C) batch with one or three channels.

    Particle centers, radii and opacity are shared, so the circles are rasterized once into a coverage-count map.
    Each pixel is then blended `count` times through a precomputed table, which gives the same bytes as `add_fog`.
    """
    working, input_dtype = to_uint8_working_image(images)
    height, width = working.shape[1:3]
    alpha = alpha_coef * fog_intensity
    counts = fog_coverage_counts((height, width), fog_particle_positions, fog_particle_radiuses)
    tables = fog_blend_tables(alpha, int(counts.max()))
    index_type = np.uint16 if tables.size <= np.iinfo(np.uint16).max + 1 else np.int32
    row_offsets = np.minimum(counts, len(tables) - 1).astype(index_type)
    row_offsets *= 256
    flat_tables = tables.reshape(-1)

    blur_size = max(3, min(height, width) // 30)
    if blur_size % 2 == 0:
        blur_size += 1

    result = np.empty_like(working)
    for source, destination in zip(working, result, strict=True):
        for channel in range(source.shape[-1]):
            destination[..., channel] = flat_tables[row_offsets + source[..., channel]]
        blur_view = destination[..., 0] if destination.shape[-1] == 1 else destination
        cv2.GaussianBlur(blur_view, (blur_size, blur_size), 0, dst=blur_view)
    return restore_uint8_working_image(result, input_dtype)


def _grow_bounds(bounds: list[int], x: int, y: int, radius: int, width: int, height: int) -> None:
    """Extend [x_min, y_min, x_max, y_max] by the image-clipped box of a circle, with a one-pixel margin."""
    bounds[0] = min(bounds[0], max(0, x - radius - 1))
    bounds[1] = min(bounds[1], max(0, y - radius - 1))
    bounds[2] = max(bounds[2], min(width, x + radius + 2))
    bounds[3] = max(bounds[3], min(height, y + radius + 2))


def _blend_roi_inplace(overlay: np.ndarray, output: np.ndarray, alpha: float, bounds: list[int]) -> None:
    x_min, y_min, x_max, y_max = bounds
    if x_max <= x_min or y_max <= y_min:
        return
    output[y_min:y_max, x_min:x_max] = add_weighted(
        np.ascontiguousarray(overlay[y_min:y_max, x_min:x_max]),
        alpha,
        np.ascontiguousarray(output[y_min:y_max, x_min:x_max]),
        1 - alpha,
    )


@_maybe_process_in_chunks
def add_sun_flare_overlay(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    flare_center: tuple[float, float],
    src_radius: int,
    src_color: tuple[int, ...],
    circles: list[Any],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add a sun flare effect using a simple overlay. Params: src_radius, num_flare_circles;
    used as helper for physics-based sun flare.

    This function creates a basic sun flare effect by overlaying multiple semi-transparent
    circles of varying sizes and intensities on the input image. The effect simulates
    a simple lens flare caused by bright light sources.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The input image.
        flare_center (tuple[float, float]): (x, y) coordinates of the flare center
            in pixel coordinates.
        src_radius (int): The radius of the main sun circle in pixels.
        src_color (tuple[int, ...]): The color of the sun, represented as a tuple of RGB values.
        circles (list[Any]): A list of tuples, each representing a circle that contributes
            to the flare effect. Each tuple contains:
            - alpha (float): The transparency of the circle (0.0 to 1.0).
            - center (tuple[int, int]): (x, y) coordinates of the circle center.
            - radius (int): The radius of the circle.
            - color (tuple[int, int, int]): RGB color of the circle.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The output image with the sun flare effect added.

    Note:
        - This function uses a simple alpha blending technique to overlay flare elements.
        - The main sun is created as a gradient circle, fading from the center outwards.
        - Additional flare circles are added along an imaginary line from the sun's position.
        - This method is computationally efficient but may produce less realistic results
          compared to more advanced techniques.

    The flare effect is created through the following steps:
    1. Create an overlay image and output image as copies of the input.
    2. Add smaller flare circles to the overlay.
    3. Blend the overlay with the output image using alpha compositing.
    4. Add the main sun circle with a radial gradient.

    Examples:
        >>> import numpy as np
        >>> from albumentations.augmentations.pixel import functional as fpixel
        >>> image = np.random.randint(0, 256, [100, 100, 3], dtype=np.uint8)
        >>> flare_center = (50, 50)
        >>> src_radius = 20
        >>> src_color = (255, 255, 200)
        >>> circles = [
        ...     (0.1, (60, 60), 5, (255, 200, 200)),
        ...     (0.2, (70, 70), 3, (200, 255, 200))
        ... ]
        >>> flared_image = fpixel.add_sun_flare_overlay(
        ...     image, flare_center, src_radius, src_color, circles
        ... )

    References:
        - Alpha compositing: https://en.wikipedia.org/wiki/Alpha_compositing
        - Lens flare: https://en.wikipedia.org/wiki/Lens_flare

    """
    img, input_dtype = to_uint8_working_image(img)
    overlay = img.copy()
    output = img.copy()

    weighted_brightness = 0.0
    total_radius_length = 0.0

    height, width = img.shape[:2]
    # Where overlay equals output the blend returns the pixel unchanged, so blend only the bounding box
    # of the circles drawn so far.
    bounds = [width, height, 0, 0]
    for alpha, (x, y), rad3, circle_color in circles:
        weighted_brightness += alpha * rad3
        total_radius_length += rad3
        cv2.circle(overlay, (x, y), rad3, circle_color, -1)
        _grow_bounds(bounds, x, y, rad3, width, height)
        _blend_roi_inplace(overlay, output, alpha, bounds)

    point = [int(x) for x in flare_center]

    overlay = output.copy()
    num_times = src_radius // 10

    # max_alpha is calculated using weighted_brightness and total_radii_length times 5
    # meaning the higher the alpha with larger area, the brighter the bright spot will be
    # for list of alphas in range [0.05, 0.2], the max_alpha should below 1
    max_alpha = weighted_brightness / total_radius_length * 5
    alpha = np.linspace(0.0, min(max_alpha, 1.0), num=num_times)

    rad = np.linspace(1, src_radius, num=num_times)

    bounds = [width, height, 0, 0]
    for i in range(num_times):
        cv2.circle(overlay, point, int(rad[i]), src_color, -1)
        alp = alpha[num_times - i - 1] * alpha[num_times - i - 1] * alpha[num_times - i - 1]
        _grow_bounds(bounds, point[0], point[1], int(rad[i]), width, height)
        _blend_roi_inplace(overlay, output, alp, bounds)

    return restore_uint8_working_image(output, input_dtype)


def render_sun_flare_physics_layer(
    height: int,
    width: int,
    flare_center: tuple[int, int],
    src_radius: int,
    src_color: tuple[int, ...],
    circles: list[Any],
) -> NDArray[np.float32]:
    """Render the (H, W, 3) float32 flare layer of `add_sun_flare_physics_based`.

    The layer depends only on the image shape and the flare parameters, not on pixel values, so one layer serves
    every image of a same-shape batch.
    """
    flare_layer = np.zeros((height, width, NUM_RGB_CHANNELS), dtype=np.float32)

    cv2.circle(flare_layer, flare_center, src_radius, src_color, -1)

    # Add lens diffraction spikes
    for angle in [0, 45, 90, 135]:
        end_point = (
            int(flare_center[0] + np.cos(np.radians(angle)) * max(width, height)),
            int(flare_center[1] + np.sin(np.radians(angle)) * max(width, height)),
        )
        cv2.line(flare_layer, flare_center, end_point, src_color, 2)

    # Add flare circles
    for _, center, size, color in circles:
        cv2.circle(flare_layer, center, int(size**0.33), color, -1)

    flare_layer = cast("NDArray[np.float32]", cv2.GaussianBlur(flare_layer, (0, 0), sigmaX=15, sigmaY=15))

    y = np.arange(height, dtype=np.float32)[:, np.newaxis] - flare_center[1]
    x = np.arange(width, dtype=np.float32)[np.newaxis, :] - flare_center[0]
    mask = cast("NDArray[np.float32]", x * x + y * y)
    mask = albucore_sqrt(mask, out=mask)
    mask *= np.float32(1 / (max(width, height) * 0.7))
    np.clip(mask, 0, 1, out=mask)
    np.subtract(1, mask, out=mask)

    flare_layer *= mask[..., np.newaxis]

    # Add chromatic aberration
    channels = list(cv2.split(flare_layer))
    channels[0] = cv2.GaussianBlur(
        channels[0],
        (0, 0),
        sigmaX=3,
        sigmaY=3,
    )  # Blue channel
    channels[2] = cv2.GaussianBlur(
        channels[2],
        (0, 0),
        sigmaX=5,
        sigmaY=5,
    )  # Red channel
    return cast("NDArray[np.float32]", cv2.merge(channels))


def add_sun_flare_physics_based(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    flare_center: tuple[int, int],
    src_radius: int,
    src_color: tuple[int, ...],
    circles: list[Any],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Physics-based sun flare: circle, spikes, ghosts, chromatic aberration, screen blend.
    flare_center, src_radius, src_color, circles.

    This function creates a complex sun flare effect by simulating various optical phenomena
    that occur in real camera lenses when capturing bright light sources. The result is a
    more realistic and physically plausible lens flare effect.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image.
        flare_center (tuple[int, int]): (x, y) coordinates of the sun's center in pixels.
        src_radius (int): Radius of the main sun circle in pixels.
        src_color (tuple[int, ...]): Color of the sun in RGB format.
        circles (list[Any]): List of tuples, each representing a flare circle with parameters:
            (alpha, center, size, color)
            - alpha (float): Transparency of the circle (0.0 to 1.0).
            - center (tuple[int, int]): (x, y) coordinates of the circle center.
            - size (float): Size factor for the circle radius.
            - color (tuple[int, int, int]): RGB color of the circle.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with added sun flare effect.

    Note:
        This function implements several techniques to create a more realistic flare:
        1. Separate flare layer: Allows for complex manipulations of the flare effect.
        2. Lens diffraction spikes: Simulates light diffraction in camera aperture.
        3. Radial gradient mask: Creates natural fading of the flare from the center.
        4. Gaussian blur: Softens the flare for a more natural glow effect.
        5. Chromatic aberration: Simulates color fringing often seen in real lens flares.
        6. Screen blending: Provides a more realistic blending of the flare with the image.

    The flare effect is created through the following steps:
    1. Create a separate flare layer.
    2. Add the main sun circle and diffraction spikes to the flare layer.
    3. Add additional flare circles based on the input parameters.
    4. Apply Gaussian blur to soften the flare.
    5. Create and apply a radial gradient mask for natural fading.
    6. Simulate chromatic aberration by applying different blurs to color channels.
    7. Blend the flare with the original image using screen blending mode.

    Examples:
        >>> import numpy as np
        >>> from albumentations.augmentations.pixel import functional as fpixel
        >>> image = np.random.randint(0, 256, [1000, 1000, 3], dtype=np.uint8)
        >>> flare_center = (500, 500)
        >>> src_radius = 50
        >>> src_color = (255, 255, 200)
        >>> circles = [
        ...     (0.1, (550, 550), 10, (255, 200, 200)),
        ...     (0.2, (600, 600), 5, (200, 255, 200))
        ... ]
        >>> flared_image = fpixel.add_sun_flare_physics_based(
        ...     image, flare_center, src_radius, src_color, circles
        ... )

    References:
        - Lens flare: https://en.wikipedia.org/wiki/Lens_flare
        - Diffraction: https://en.wikipedia.org/wiki/Diffraction
        - Chromatic aberration: https://en.wikipedia.org/wiki/Chromatic_aberration
        - Screen blending: https://en.wikipedia.org/wiki/Blend_modes#Screen

    """
    img, input_dtype = to_uint8_working_image(img)
    output = img.copy()
    height, width = img.shape[:2]
    flare_layer = render_sun_flare_physics_layer(height, width, flare_center, src_radius, src_color, circles)

    # Blend the flare with the original image using screen blending
    result = 255 - ((255 - output) * (255 - flare_layer) / 255)
    return restore_uint8_working_image(clip(result, np.dtype(np.uint8)), input_dtype)


def add_sun_flare_physics_based_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    flare_center: tuple[int, int],
    src_radius: int,
    src_color: tuple[int, ...],
    circles: list[Any],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply `add_sun_flare_physics_based` to every image of a same-shape (N, H, W, 3) batch.

    The flare layer and its screen-blend complement are rendered once and broadcast over frame chunks.
    """
    working, input_dtype = to_uint8_working_image(images)
    height, width = working.shape[1:3]
    flare_layer = render_sun_flare_physics_layer(height, width, flare_center, src_radius, src_color, circles)
    complement = 255 - flare_layer
    frames_per_chunk = max(1, _SUN_FLARE_CHUNK_ELEMENTS // working[0].size)
    result = np.empty_like(working)
    for start in range(0, len(working), frames_per_chunk):
        stop = start + frames_per_chunk
        blended = 255 - ((255 - working[start:stop]) * complement / 255)
        result[start:stop] = clip(blended, np.dtype(np.uint8))
    return restore_uint8_working_image(result, input_dtype)


def add_shadow(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    vertices_list: list[np.ndarray],
    intensities: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Darken polygonal regions to simulate shadows. vertices_list and intensities per polygon.
    Use for outdoor or synthetic shadow augmentation. Floating inputs are quantized to uint8 and restored.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image. Multichannel images are
            supported.
        vertices_list (list[np.ndarray]): List of vertices for shadow polygons.
        intensities (np.ndarray): Array of shadow intensities. Range is [0, 1].

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with shadows added.

    References:
        Automold--Road-Augmentation-Library: https://github.com/UjjwalSaxena/Automold--Road-Augmentation-Library

    """
    img, input_dtype = to_uint8_working_image(img)
    max_value = MAX_VALUES_BY_DTYPE[np.uint8]

    img_shadowed = img.copy()
    image_height, image_width = img.shape[:2]
    poly_mask = np.zeros((image_height, image_width, 1), dtype=np.uint8)
    shadowed_indices = np.empty((image_height, image_width), dtype=bool)

    for vertices, shadow_intensity in zip(vertices_list, intensities, strict=True):
        poly_mask.fill(0)
        cv2.fillPoly(poly_mask, [vertices], (max_value,))

        # Only the polygon's bounding box can be shadowed; darken it in place under the mask.
        x, y, width, height = cv2.boundingRect(vertices)
        x_min, x_max = max(x, 0), min(x + width, image_width)
        y_min, y_max = max(y, 0), min(y + height, image_height)
        if x_min >= x_max or y_min >= y_max:
            continue
        region = img_shadowed[y_min:y_max, x_min:x_max]
        mask_region = shadowed_indices[y_min:y_max, x_min:x_max]
        np.equal(poly_mask[y_min:y_max, x_min:x_max, 0], max_value, out=mask_region)
        np.multiply(
            region,
            1 - shadow_intensity,
            out=region,
            where=mask_region.reshape((*mask_region.shape, *(1,) * (img.ndim - 2))),
            casting="unsafe",
        )

    return restore_uint8_working_image(img_shadowed, input_dtype)


def add_shadow_batch(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    vertices_list: list[np.ndarray],
    intensities: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply shared shadow polygons across an image batch after rasterizing each mask once, retaining sequential
    overlap behavior and uint8 rounding.

    Args:
        images (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image batch in `(N, H, W, C)` or
            raw grayscale `(N, H, W)` format.
        vertices_list (list[np.ndarray]): List of vertices for shadow polygons.
        intensities (np.ndarray): Array of shadow intensities. Range is [0, 1].

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image batch with shadows added, preserving the
            input shape and supported dtype (`uint8` or
            `float32`).

    """
    if len(images) == 0:
        return images

    input_dtype = images.dtype
    image_elements = images[0].size
    conversion_chunk_elements = max(_FROM_FLOAT_BATCH_MIN_CHUNK_ELEMENTS, image_elements)
    if image_elements < _FROM_FLOAT_BATCH_MIN_CHUNK_ELEMENTS and images.size < 2 * _FROM_FLOAT_BATCH_MIN_CHUNK_ELEMENTS:
        # Avoid switching a small batch to Albucore's large-array backend when every inherited per-item call stays
        # below that threshold.
        conversion_chunk_elements = image_elements
    if input_dtype == np.uint8:
        result = images.copy()
    elif images.flags.c_contiguous and images.size >= 2 * conversion_chunk_elements:
        flat_images = images.reshape(-1)
        flat_result = np.empty(flat_images.shape, dtype=np.uint8)
        for start in range(0, flat_images.size, conversion_chunk_elements):
            stop = start + conversion_chunk_elements
            flat_result[start:stop] = convert_dtype(
                flat_images[start:stop],
                dtype=np.dtype(np.uint8),
            )
        result = flat_result.reshape(images.shape)
    else:
        result = convert_dtype(images, dtype=np.dtype(np.uint8))
    max_value = MAX_VALUES_BY_DTYPE[np.uint8]
    image_height, image_width = images.shape[1:3]
    poly_mask = np.zeros((image_height, image_width, 1), dtype=np.uint8)
    shadowed_indices = np.empty((image_height, image_width), dtype=bool)

    for vertices, shadow_intensity in zip(vertices_list, intensities, strict=True):
        poly_mask.fill(0)
        cv2.fillPoly(poly_mask, [vertices], (max_value,))
        x, y, width, height = cv2.boundingRect(vertices)
        x_min, x_max = max(x, 0), min(x + width, image_width)
        y_min, y_max = max(y, 0), min(y + height, image_height)
        if x_min >= x_max or y_min >= y_max:
            continue
        result_region = result[:, y_min:y_max, x_min:x_max, ...]
        mask_region = shadowed_indices[y_min:y_max, x_min:x_max]
        np.equal(poly_mask[y_min:y_max, x_min:x_max, 0], max_value, out=mask_region)
        batch_mask = mask_region.reshape((1, *mask_region.shape) + (1,) * (images.ndim - 3))
        np.multiply(
            result_region,
            1 - shadow_intensity,
            out=result_region,
            where=batch_mask,
            casting="unsafe",
        )

    if input_dtype == np.uint8:
        return cast("ImageUInt8", result)
    floating_result = convert_dtype(result, np.float32)
    if input_dtype.type is np.float16:
        return convert_dtype(floating_result, cast("np.dtype[np.float16]", input_dtype))
    return floating_result.astype(cast("np.dtype[np.float32]", input_dtype), copy=False)


def add_gravel(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], gravels: list[Any]
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add gravel: write HLS saturation in rectangular regions. gravels: list of
    (min_y, max_y, min_x, max_x, sat). RGB only. Floating inputs are quantized to uint8 and restored.

    This function adds gravel to an image by drawing gravel particles on the image.
    The gravel particles are drawn using the OpenCV function cv2.circle.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The image to add gravel to.
        gravels (list[Any]): The gravel particles to draw on the image.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The image with gravel added.

    """
    img, input_dtype = to_uint8_working_image(img)
    image_hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)

    for gravel in gravels:
        min_y, max_y, min_x, max_x, sat = gravel
        image_hls[min_y:max_y, min_x:max_x, 1] = sat

    result = cast("ImageUInt8", cv2.cvtColor(image_hls, cv2.COLOR_HLS2RGB))
    return restore_uint8_working_image(result, input_dtype)


def _spatter_restore_dtype(
    img: np.ndarray, dtype: np.dtype
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    clip(img, out=img)
    return convert_dtype(img, dtype=dtype)


def spatter_rain(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], rain: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add rain layer using precomputed pattern from get_rain_params. Simulates wet surfaces.
    Used by Spatter. Float32 working arithmetic with output restored to the input dtype.

    This function applies spatter rain to an image by adding the rain to the image.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image as a numpy array.
        rain (np.ndarray): Rain image as a numpy array.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The spatter rain applied to the image.

    """
    input_dtype = img.dtype
    img = convert_dtype(img, np.float32)
    return _spatter_restore_dtype(add(img, rain), input_dtype)


def spatter_mud(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], non_mud: np.ndarray, mud: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Spatter mud: blend non_mud and mud layers. non_mud, mud from get_mud_params. Simulates dirt on
    lens/surface. Float32 working arithmetic with output restored to the input dtype.

    This function applies spatter mud to an image by adding the mud to the image.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image as a numpy array.
        non_mud (np.ndarray): Non-mud image as a numpy array.
        mud (np.ndarray): Mud image as a numpy array.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The spatter mud applied to the image.

    """
    input_dtype = img.dtype
    img = convert_dtype(img, np.float32)
    return _spatter_restore_dtype(add(img * non_mud, mud), input_dtype)


def _prepare_spatter_batch(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
) -> NDArray[np.float16] | NDArray[np.float32]:
    return (
        convert_dtype(images, np.float32)
        if images.dtype == np.uint8
        else cast("NDArray[np.float16] | NDArray[np.float32]", images.copy(order="C"))
    )


def spatter_rain_batch(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], rain: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply a shared rain pattern to an RGB image batch using one owned floating buffer for multi-image
    processing while preserving the original dtype.

    Args:
        images (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): RGB image batch in `(N, H, W, 3)`
            format.
        rain (np.ndarray): Shared rain pattern in `(H, W, 3)` format.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Rain-spattered batch with the same dtype and
            shape as the input.

    """
    input_dtype = images.dtype
    result = _prepare_spatter_batch(images)
    np.add(result, rain, out=result)
    if input_dtype == np.uint8:  # uint8 conversion saturates
        return convert_dtype(result, dtype=input_dtype)
    return clip(result, out=result)


def spatter_mud_batch(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], non_mud: np.ndarray, mud: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply shared mud layers to an RGB image batch using one owned floating buffer for multi-image
    processing while preserving the original dtype.

    Args:
        images (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): RGB image batch in `(N, H, W, 3)`
            format.
        non_mud (np.ndarray): Shared multiplicative background layer in `(H, W, 3)` format.
        mud (np.ndarray): Shared additive mud layer in `(H, W, 3)` format.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Mud-spattered batch with the same dtype and shape
            as the input.

    """
    input_dtype = images.dtype
    result = _prepare_spatter_batch(images)
    np.multiply(result, non_mud, out=result)
    np.add(result, mud, out=result)
    if input_dtype == np.uint8:  # uint8 conversion saturates
        return convert_dtype(result, dtype=input_dtype)
    return clip(result, out=result)


def get_rain_params(
    liquid_layer: np.ndarray,
    color: np.ndarray,
    intensity: float,
) -> dict[str, Any]:
    """Generate parameters for rain effect. liquid_layer, color, intensity. Returns dict with 'drops'
    for add_rain/spatter_rain.

    This function generates parameters for a rain effect.

    Args:
        liquid_layer (np.ndarray): Liquid layer of the image.
        color (np.ndarray): Color of the rain.
        intensity (float): Intensity of the rain.

    Returns:
        dict[str, Any]: Parameters for the rain effect.

    """
    liquid_layer = clip(liquid_layer * 255, np.dtype(np.uint8))

    # Generate distance transform with more defined edges
    dist = 255 - cv2.Canny(liquid_layer, 50, 150)
    dist = cv2.distanceTransform(dist, cv2.DIST_L2, 5)
    _, dist = cv2.threshold(dist, 20, 20, cv2.THRESH_TRUNC)

    # Use separate blur operations for better drop formation
    dist = cast(
        "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
        cv2.GaussianBlur(
            dist,
            ksize=(3, 3),
            sigmaX=1,  # Add slight sigma for smoother drops
            sigmaY=1,
            borderType=cv2.BORDER_REPLICATE,
        ),
    )
    dist = clip(dist, np.dtype(np.uint8))

    dist = dist[..., np.newaxis]

    # Enhance contrast in the distance map
    dist = equalize(dist)
    # Modified kernel for more natural drop shapes
    ker = np.array(
        [
            [-2, -1, 0],
            [-1, 1, 1],
            [0, 1, 2],
        ],
        dtype=np.float32,
    )

    dist = convolve(dist, ker)

    # Final blur with larger kernel for smoother drops
    dist = cv2.GaussianBlur(
        dist,
        ksize=(5, 5),  # Increased kernel size
        sigmaX=1.5,  # Adjusted sigma
        sigmaY=1.5,
        borderType=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    m = liquid_layer.astype(np.float32) * dist

    # Normalize with better handling of edge cases
    m_max = np.max(m, axis=(0, 1))
    if m_max > 0:
        m *= 1 / m_max
    else:
        m = np.zeros_like(m)

    drops = m[:, :, None] * color.astype(np.float32, copy=False) * np.float32(intensity * 0.9)

    return {
        "drops": drops,
    }


def get_mud_params(
    liquid_layer: np.ndarray,
    color: np.ndarray,
    cutout_threshold: float,
    sigma: float,
    intensity: float,
    random_generator: np.random.Generator,
) -> dict[str, Any]:
    """Generate parameters for mud effect. liquid_layer, color, cutout_threshold, sigma, intensity,
    random_generator. Returns dict for spatter_mud.

    This function generates parameters for a mud effect.

    Args:
        liquid_layer (np.ndarray): Liquid layer of the image.
        color (np.ndarray): Color of the mud.
        cutout_threshold (float): Cutout threshold for the mud.
        sigma (float): Sigma for the Gaussian blur.
        intensity (float): Intensity of the mud.
        random_generator (np.random.Generator): Random number generator.

    Returns:
        dict[str, Any]: Parameters for the mud effect.

    """
    height, width = liquid_layer.shape

    mask = (liquid_layer > cutout_threshold).astype(np.float32)
    if reduce_sum(mask) == 0:  # If mask is all zeros
        # Force minimum coverage of 10%
        num_pixels = height * width
        num_needed = max(1, int(0.1 * num_pixels))  # At least 1 pixel
        flat_indices = random_generator.choice(num_pixels, num_needed, replace=False)
        mask = np.zeros_like(liquid_layer, dtype=np.float32)
        mask.flat[flat_indices] = 1.0

    if sigma > 0:
        mask = cast(
            "NDArray[np.float32]",
            cv2.GaussianBlur(
                mask,
                ksize=(0, 0),
                sigmaX=sigma,
                sigmaY=sigma,
                borderType=cv2.BORDER_REPLICATE,
            ),
        )

    # Safe normalization (avoid division by zero)
    mask_max = np.max(mask)
    if mask_max > 0:
        mask = mask / mask_max
    else:
        # If mask is somehow all zeros after blur, force some effect
        mask[0, 0] = 1.0

    # Scale by intensity directly (no minimum)
    mask = mask * intensity

    mud = np.zeros((height, width, 3), dtype=np.float32)

    for i in range(3):
        mud[..., i] = mask * color[i]

    non_mud = np.ones_like(mud)
    for i in range(3):
        if color[i] > 0:
            non_mud[..., i] = np.clip((color[i] - mud[..., i]) / color[i], 0, 1)
        else:
            non_mud[..., i] = 1.0 - mask

    return {
        "mud": mud.astype(np.float32),
        "non_mud": non_mud.astype(np.float32),
    }


def apply_atmospheric_fog(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    density: float,
    fog_color: tuple[float, ...],
    depth_map: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply depth-aware atmospheric fog using standard scattering. Formula: img *
    exp(-density*depth) + fog_color*(1 - exp(-density*depth)).

    Formula: result = img * exp(-density * depth) + fog_color * (1 - exp(-density * depth))

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image (H, W, C).
        density (float): Fog density factor.
        fog_color (tuple[float, ...]): Color of the fog, values in [0, max_val].
        depth_map (np.ndarray): float32 array with values in [0, 1], where 1 is farthest, shaped (H, W) or (H, 1).

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with fog applied.

    """
    transmission, fog_term = atmospheric_fog_terms(density, fog_color, depth_map, img.shape[-1])
    result = np.multiply(img, transmission, dtype=np.float32)
    np.add(result, fog_term, out=result)
    return clip(result, img.dtype)


def atmospheric_fog_terms(
    density: float,
    fog_color: tuple[float, ...],
    depth_map: np.ndarray,
    num_channels: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return the image-independent terms of atmospheric fog: transmission (H, W, 1) and fog_color * (1 - transmission).

    Both depend only on the depth map, density and color, so one pair serves every image of a same-shape batch.
    """
    transmission = np.multiply(depth_map, np.float32(-density), dtype=np.float32)
    transmission = cast("NDArray[np.float32]", albucore_exp(transmission, out=transmission))[:, :, np.newaxis]

    fog_array = np.array(fog_color, dtype=np.float32)
    if len(fog_array) < num_channels:
        fog_array = np.pad(fog_array, (0, num_channels - len(fog_array)), mode="edge")
    fog_array = fog_array[:num_channels].reshape(1, 1, -1)

    complement = np.subtract(np.float32(1.0), transmission, dtype=np.float32)
    return transmission, np.multiply(fog_array, complement, dtype=np.float32)


def apply_atmospheric_fog_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    density: float,
    fog_color: tuple[float, ...],
    depth_map: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply `apply_atmospheric_fog` to a same-shape (N, H, W, C) batch, computing the exponential once."""
    transmission, fog_term = atmospheric_fog_terms(density, fog_color, depth_map, images.shape[-1])
    result = np.empty_like(images)
    for source, destination in zip(images, result, strict=True):
        blended = np.multiply(source, transmission, dtype=np.float32)
        np.add(blended, fog_term, out=blended)
        destination[...] = clip(blended, images.dtype)
    return result


__all__ = [
    "add_fog",
    "add_fog_images",
    "add_gravel",
    "add_rain",
    "add_rain_images",
    "add_shadow",
    "add_shadow_batch",
    "add_snow_bleach",
    "add_snow_texture",
    "add_sun_flare_overlay",
    "add_sun_flare_physics_based",
    "add_sun_flare_physics_based_images",
    "apply_atmospheric_fog",
    "apply_atmospheric_fog_images",
    "atmospheric_fog_terms",
    "fog_blend_tables",
    "fog_coverage_counts",
    "generate_snow_textures",
    "get_fog_particle_radiuses",
    "get_mud_params",
    "get_rain_params",
    "render_rain_layer",
    "render_sun_flare_physics_layer",
    "spatter_mud",
    "spatter_mud_batch",
    "spatter_rain",
    "spatter_rain_batch",
]
