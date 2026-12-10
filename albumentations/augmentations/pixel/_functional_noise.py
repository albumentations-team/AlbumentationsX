"""Noise generation and application functional helpers."""

from __future__ import annotations

import warnings
from typing import Any, Literal, cast

from numpy.typing import NDArray
from scipy import special

from ._functional_shared import (
    MAX_VALUES_BY_DTYPE,
    MONO_CHANNEL_DIMENSIONS,
    NUM_RGB_CHANNELS,
    add,
    add_weighted,
    apply_cv2_filter,
    clip,
    convert_dtype,
    cv2,
    math,
    multiply,
    np,
    power,
    random,
)


def add_noise(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], noise: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add broadcastable noise and clip floating results to the input dtype's image range.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Channel-last input image, batch, or volume.
        noise (np.ndarray): Per-channel vector or array broadcastable to the image shape.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with saturated uint8 arithmetic or floating
            values clipped to [0, 1].

    """
    if img.ndim == 3 and noise.ndim == 1:
        result = add(img, noise)
    else:
        if noise.shape != img.shape:
            try:
                noise = np.broadcast_to(noise, img.shape)
            except ValueError:
                n_tiles = int(np.prod(img.shape) // np.prod(noise.shape))
                noise = np.tile(noise, (n_tiles,) + (1,) * noise.ndim).reshape(img.shape)

        if img.dtype == np.uint8 and not noise.flags.c_contiguous:
            shared_rgb_field = (
                noise.ndim == 3
                and img.size >= 4_096 * NUM_RGB_CHANNELS
                and noise.shape[-1] == NUM_RGB_CHANNELS
                and noise.dtype == np.float32
                and noise.strides[-1] == 0
            )
            if not shared_rgb_field:
                noise = np.ascontiguousarray(noise)

        result = add(img, noise)
    return result if img.dtype == np.uint8 else clip(result, img.dtype)


def add_noise_by_patches(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], noise: np.ndarray, patches: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add pre-generated noise inside rectangular patches while preserving pixels outside the sampled regions and
    replacing earlier values where patches overlap.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image or image batch in channel-last
            layout.
        noise (np.ndarray): Dense noise map whose spatial dimensions match the image.
        patches (np.ndarray): Integer patch coordinates in `(x_min, y_min, x_max, y_max)` format.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: A copy of the input with noise applied inside the
            patches.

    Note:
        Every patch is evaluated against the original image. Later patches therefore overwrite earlier ones in
        overlapping regions instead of accumulating noise twice.

    """
    height, width = noise.shape[:2]
    if len(patches) == 1 and np.array_equal(patches[0], (0, 0, width, height)):
        return add_noise(img, noise)

    result = img.copy()
    for x_min, y_min, x_max, y_max in patches:
        image_slices = (
            (slice(y_min, y_max), slice(x_min, x_max))
            if img.ndim < 4
            else (slice(None), slice(y_min, y_max), slice(x_min, x_max))
        )
        patch_noise = noise[y_min:y_max, x_min:x_max]
        if img.ndim == MONO_CHANNEL_DIMENSIONS and patch_noise.ndim > MONO_CHANNEL_DIMENSIONS:
            patch_noise = patch_noise[..., 0]
        result[image_slices] = add_noise(img[image_slices], patch_noise)
    return result


# Resolution of the inverse-CDF tables used to sample uint8 shot noise.
_SHOT_NOISE_TABLE_BITS = 12
# The table has 256 x (1 / scale) entries before it is collapsed; very small scales draw Poisson variates directly
# so memory stays bounded by the image rather than by the scale.
_SHOT_NOISE_TABLE_MAX_OUTCOMES = 1024


def _shot_noise_table(scale: float) -> NDArray[np.uint8]:
    """Per input level, a table of 2**12 uint8 outputs that is uniform over the Poisson outcomes.

    A pixel at level l draws k ~ Poisson((l/255)**2.2 / scale) and outputs the uint8 of
    clip(k * scale, 0, 1) ** (1 / 2.2). Outcomes are collapsed to uint8 values, so a uniform draw in
    [0, 2**12) indexes the inverse CDF with probabilities resolved to 2**-12.
    """
    size = 1 << _SHOT_NOISE_TABLE_BITS
    num_outcomes = int(np.floor(1 / scale)) + 1  # k >= num_outcomes always saturates to 1
    levels = (np.arange(256, dtype=np.float32) / 255) ** np.float32(2.2)
    lam = levels.astype(np.float64) / scale + 1e-6
    cdf = special.pdtr(np.arange(num_outcomes)[None, :], lam[:, None])
    bounds = np.empty((256, num_outcomes + 2), dtype=np.int64)
    bounds[:, 0] = 0
    bounds[:, 1:-1] = np.rint(cdf * size)
    bounds[:, -1] = size
    outputs = np.rint(255 * np.clip(np.arange(num_outcomes) * scale, 0, 1) ** (1 / 2.2)).astype(np.uint8)
    outputs = np.append(outputs, np.uint8(255))
    counts = np.diff(np.maximum.accumulate(bounds, axis=1), axis=1)
    return np.repeat(np.tile(outputs, 256), counts.ravel()).reshape(256, size)


def _shot_noise_uint8(
    img: NDArray[np.uint8],
    scale: float,
    random_generator: np.random.Generator,
) -> NDArray[np.uint8]:
    """Sample uint8 shot noise from a per-level table instead of drawing one Poisson variate per element."""
    table = _shot_noise_table(scale).ravel()
    draws = random_generator.integers(0, 1 << _SHOT_NOISE_TABLE_BITS, size=img.shape, dtype=np.uint16)
    index = img.astype(np.uint32) << _SHOT_NOISE_TABLE_BITS
    index |= draws
    return table.take(index)


def shot_noise(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    scale: float,
    random_generator: np.random.Generator,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Add shot (Poisson) noise in linear light space; scale controls strength. Simulates
    sensor noise. Use for camera noise augmentation. Float32 working arithmetic with input dtype restored.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image
        scale (float): Scale factor for the noise
        random_generator (np.random.Generator): Random number generator

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Image with shot noise

    """
    input_dtype = img.dtype
    if input_dtype.type is np.uint8 and np.floor(1 / scale) < _SHOT_NOISE_TABLE_MAX_OUTCOMES:
        return _shot_noise_uint8(cast("NDArray[np.uint8]", img), scale, random_generator)
    if input_dtype.type is np.uint8 or input_dtype.type is np.float16:
        img = convert_dtype(img, np.float32)

    if img.ndim == 4:
        batch_linear = power(img, 2.2)
        scaled_img = (batch_linear + scale * 1e-6) / scale
        noisy_img = random_generator.poisson(scaled_img).astype(np.float32)
        noisy_img *= scale
        np.clip(noisy_img, 0, 1, out=noisy_img)
        return convert_dtype(power(noisy_img, 1 / 2.2), dtype=input_dtype)

    # Apply inverse gamma correction to work in linear space
    # The power is elementwise, so a one-channel view avoids OpenCV's channel limit.
    img_linear = np.empty(img.shape, dtype=img.dtype)
    cv2.pow(img.reshape(img.shape[0], -1), 2.2, dst=img_linear.reshape(img.shape[0], -1))

    # Scale image values and add small constant to avoid zero values
    scaled_img = (img_linear + scale * 1e-6) / scale

    # Generate Poisson noise
    noisy_img = random_generator.poisson(scaled_img).astype(np.float32)
    multiply(noisy_img, scale, out=noisy_img)

    # Scale back and apply gamma correction
    return convert_dtype(power(np.clip(noisy_img, 0, 1, out=noisy_img), 1 / 2.2), dtype=input_dtype)


def get_safe_brightness_contrast_params(
    alpha: float,
    beta: float,
    max_value: float,
) -> tuple[float, float]:
    """Get (alpha, beta) brightness/contrast params clipped to valid LUT range. alpha, beta, max_value.
    Returns (alpha, beta). For LUT-based brightness/contrast.

    Args:
        alpha (float): Contrast factor
        beta (float): Brightness factor
        max_value (float): Maximum pixel value

    Returns:
        tuple[float, float]: Safe alpha and beta values

    """
    if alpha > 0:
        # For x = max_value: alpha * max_value + beta <= max_value
        # For x = 0: beta >= 0
        safe_beta = np.clip(beta, 0, max_value)
        # From alpha * max_value + safe_beta <= max_value
        safe_alpha = min(alpha, (max_value - safe_beta) / max_value)
    else:
        # For x = 0: beta <= max_value
        # For x = max_value: alpha * max_value + beta >= 0
        safe_beta = min(beta, max_value)
        # From alpha * max_value + safe_beta >= 0
        safe_alpha = max(alpha, -safe_beta / max_value)

    return safe_alpha, safe_beta


def cycle_ranges(ranges: list[Any], num_channels: int) -> list[Any]:
    """Return one noise range per channel, repeating `ranges` cyclically when there are fewer than channels."""
    if 1 < len(ranges) < num_channels:
        warnings.warn(
            f"Noise has {len(ranges)} ranges for {num_channels} channels; they are repeated cyclically.",
            UserWarning,
            stacklevel=2,
        )
    return [ranges[index % len(ranges)] for index in range(num_channels)]


def generate_constant_noise_with_py_random(
    noise_type: Literal["uniform", "gaussian", "laplace", "beta"],
    shape: tuple[int, ...],
    params: dict[str, Any] | None,
    max_value: float,
    py_random: random.Random,
) -> np.ndarray:
    """Generate constant (per-channel) noise using Python's random. Faster for small
    arrays; used when one value per channel suffices.

    This function generates constant noise using Python's random generator, which is
    more efficient for generating a small number of values (one per channel).

    Args:
        noise_type (Literal['uniform', 'gaussian', 'laplace', 'beta']): The type of noise to generate.
        shape (tuple[int, ...]): The shape of the noise to generate.
        params (dict[str, Any] | None): The parameters of the noise to generate.
        max_value (float): The maximum value of the noise to generate.
        py_random (random.Random): Python's random generator to use.

    Returns:
        np.ndarray: The noise generated.

    """
    if params is None:
        return np.zeros(shape[-1], dtype=np.float32)

    num_channels = shape[-1]

    if noise_type == "uniform":
        ranges = cycle_ranges(params["ranges"], num_channels)
        # Use py_random for constant mode (faster for small number of values)
        return (
            np.array(
                [py_random.uniform(low, high) for low, high in ranges],
                dtype=np.float32,
            )
            * max_value
        )

    if noise_type == "gaussian":
        # Sample mean and std once for all channels
        mean = py_random.uniform(*params["mean_range"])
        std = py_random.uniform(*params["std_range"])
        # Python's random has gauss() method
        return (
            np.array(
                [py_random.gauss(mean, std) for _ in range(num_channels)],
                dtype=np.float32,
            )
            * max_value
        )

    if noise_type == "laplace":
        # Sample location and scale once for all channels
        loc = py_random.uniform(*params["mean_range"])
        scale = py_random.uniform(*params["scale_range"])

        # Implement laplace using inverse transform method
        # Laplace CDF inverse: F^(-1)(p) = loc - scale * sign(p - 0.5) * ln(1 - 2*|p - 0.5|)
        def laplace_sample() -> float:
            u = py_random.random()
            if u < 0.5:
                return loc + scale * math.log(2 * u)
            return loc - scale * math.log(2 * (1 - u))

        return (
            np.array(
                [laplace_sample() for _ in range(num_channels)],
                dtype=np.float32,
            )
            * max_value
        )

    if noise_type == "beta":
        # Sample alpha, beta, and scale once for all channels
        alpha = py_random.uniform(*params["alpha_range"])
        beta = py_random.uniform(*params["beta_range"])
        scale = py_random.uniform(*params["scale_range"])
        # Python's random has betavariate() method
        # Transform from [0,1] to [-scale, scale]
        return (
            np.array(
                [(2 * py_random.betavariate(alpha, beta) - 1) * scale for _ in range(num_channels)],
                dtype=np.float32,
            )
            * max_value
        )

    raise ValueError(f"Unknown noise type: {noise_type}")


def generate_spatial_noise(
    noise_type: Literal["uniform", "gaussian", "laplace", "beta"],
    spatial_mode: Literal["per_pixel", "shared"],
    shape: tuple[int, ...],
    params: dict[str, Any] | None,
    max_value: float,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate per-pixel or spatially-shared noise of the requested distribution and shape,
    scaling samples by `max_value` into the image dtype range.

    Args:
        noise_type (Literal['uniform', 'gaussian', 'laplace', 'beta']): The type of noise to generate.
        spatial_mode (Literal['per_pixel', 'shared']): The spatial mode to use.
        shape (tuple[int, ...]): The shape of the noise to generate.
        params (dict[str, Any] | None): The parameters of the noise to generate.
        max_value (float): The maximum value of the noise to generate.
        random_generator (np.random.Generator): The random number generator to use.

    Returns:
        np.ndarray: The noise generated.

    """
    if params is None:
        return np.zeros(shape, dtype=np.float32)

    cv2_seed = int(random_generator.integers(0, 2**16))
    cv2.setRNGSeed(cv2_seed)

    if spatial_mode == "shared":
        return generate_shared_noise(
            noise_type,
            shape,
            params,
            max_value,
            random_generator,
        )
    return generate_per_pixel_noise(
        noise_type,
        shape,
        params,
        max_value,
        random_generator,
    )


def generate_per_pixel_noise(
    noise_type: Literal["uniform", "gaussian", "laplace", "beta"],
    shape: tuple[int, ...],
    params: dict[str, Any],
    max_value: float,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate per-pixel noise from chosen distribution (uniform, gaussian, laplace, beta). Shape and
    spatial_mode from params.
    matches image.

    This function generates per-pixel noise by sampling from the noise distribution.

    Args:
        noise_type (Literal['uniform', 'gaussian', 'laplace', 'beta']): The type of noise to generate.
        shape (tuple[int, ...]): The shape of the noise to generate.
        params (dict[str, Any]): The parameters of the noise to generate.
        max_value (float): The maximum value of the noise to generate.
        random_generator (np.random.Generator): The random number generator to use.

    Returns:
        np.ndarray: The per-pixel noise generated.

    """
    return sample_noise(noise_type, shape, params, max_value, random_generator)


def sample_noise(
    noise_type: Literal["uniform", "gaussian", "laplace", "beta"],
    size: tuple[int, ...],
    params: dict[str, Any],
    max_value: float,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Sample from noise distribution (uniform, gaussian, laplace, beta). noise_type and params.
    Dispatches to sample_*; returns array of given size.

    This function samples from a specific noise distribution.

    Args:
        noise_type (Literal['uniform', 'gaussian', 'laplace', 'beta']): The type of noise to generate.
        size (tuple[int, ...]): The size of the noise to generate.
        params (dict[str, Any]): The parameters of the noise to generate.
        max_value (float): The maximum value of the noise to generate.
        random_generator (np.random.Generator): The random number generator to use.

    Returns:
        np.ndarray: The noise sampled.

    """
    if noise_type == "uniform":
        samples = sample_uniform(size, params, random_generator)
    elif noise_type == "gaussian":
        samples = sample_gaussian(size, params, random_generator)
    elif noise_type == "laplace":
        samples = sample_laplace(size, params, random_generator)
    elif noise_type == "beta":
        samples = sample_beta(size, params, random_generator)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    np.multiply(samples, max_value, out=samples)
    return samples.astype(np.float32, copy=False)


def sample_uniform(
    size: tuple[int, ...],
    params: dict[str, Any],
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Sample spatial uniform noise from a resolved shared range or one range per channel while preserving the seeded
    generator's value order.

    Args:
        size (tuple[int, ...]): Size of the output array
        params (dict[str, Any]): Distribution parameters
        random_generator (np.random.Generator): Random number generator

    Returns:
        np.ndarray: Sampled values

    """
    ranges = params["ranges"]
    if len(ranges) > 1:
        lows_float32, highs_float32 = np.asarray(ranges, dtype=np.float32).T
        lows = lows_float32.astype(np.float64)
        spans = highs_float32.astype(np.float64) - lows
        samples = random_generator.random(size)
        np.multiply(samples, spans, out=samples)
        np.add(samples, lows, out=samples)
        return samples

    low, high = ranges[0]
    return random_generator.uniform(low, high, size=size)


def sample_gaussian(
    size: tuple[int, ...],
    params: dict[str, Any],
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Sample from Gaussian distribution. Mean and std from params or uniform range.
    Uses cv2.randn; returns float32 array of given size.

    This function samples from a Gaussian distribution.

    Args:
        size (tuple[int, ...]): The size of the noise to generate.
        params (dict[str, Any]): The parameters of the noise to generate.
        random_generator (np.random.Generator): The random number generator to use.

    Returns:
        np.ndarray: The Gaussian noise sampled.

    """
    mean = (
        params["mean_range"][0]
        if params["mean_range"][0] == params["mean_range"][1]
        else random_generator.uniform(*params["mean_range"])
    )
    std = (
        params["std_range"][0]
        if params["std_range"][0] == params["std_range"][1]
        else random_generator.uniform(*params["std_range"])
    )
    samples = np.empty(size, dtype=np.float32)
    if samples.size:
        # Every channel uses the same parameters, rounded to float32 as in the channel-vector form.
        cv2.randn(samples.reshape(-1), np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32))
    return samples


def sample_laplace(
    size: tuple[int, ...],
    params: dict[str, Any],
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Sample from Laplace distribution. Location and scale from params.
    Returns array of given size. Heavier tails than Gaussian.

    This function samples from a Laplace distribution.

    Args:
        size (tuple[int, ...]): The size of the noise to generate.
        params (dict[str, Any]): The parameters of the noise to generate.
        random_generator (np.random.Generator): The random number generator to use.

    Returns:
        np.ndarray: The Laplace noise sampled.

    """
    loc = random_generator.uniform(*params["mean_range"])
    scale = random_generator.uniform(*params["scale_range"])
    return random_generator.laplace(loc=loc, scale=scale, size=size)


def sample_beta(
    size: tuple[int, ...],
    params: dict[str, Any],
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Sample from Beta distribution. Alpha, beta, scale from params. Returns values in
    [-scale, scale]. For structured noise augmentation.

    This function samples from a Beta distribution.

    Args:
        size (tuple[int, ...]): The size of the noise to generate.
        params (dict[str, Any]): The parameters of the noise to generate.
        random_generator (np.random.Generator): The random number generator to use.

    Returns:
        np.ndarray: The Beta noise sampled.

    """
    alpha = random_generator.uniform(*params["alpha_range"])
    beta = random_generator.uniform(*params["beta_range"])
    scale = random_generator.uniform(*params["scale_range"])

    # Sample from Beta[0,1] and transform to [-scale,scale]
    samples = random_generator.beta(alpha, beta, size=size)
    return (2 * samples - 1) * scale


def generate_shared_noise(
    noise_type: Literal["uniform", "gaussian", "laplace", "beta"],
    shape: tuple[int, ...],
    params: dict[str, Any],
    max_value: float,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Generate shared noise (one value per pixel, broadcast across channels). Used
    by MultiplicativeNoise and generate_spatial_noise when spatial_mode is shared.

    Args:
        noise_type (Literal['uniform', 'gaussian', 'laplace', 'beta']): Type of noise to generate
        shape (tuple[int, ...]): Shape of the output array
        params (dict[str, Any]): Distribution parameters
        max_value (float): Maximum value for the noise
        random_generator (np.random.Generator): Random number generator

    Returns:
        np.ndarray: Generated noise

    """
    spatial_shape = shape[:-1] if len(shape) > MONO_CHANNEL_DIMENSIONS else shape
    if len(spatial_shape) > MONO_CHANNEL_DIMENSIONS:
        packed_shape = (int(np.prod(spatial_shape[:-1])), spatial_shape[-1])
        noise_map = sample_noise(
            noise_type,
            packed_shape,
            params,
            max_value,
            random_generator,
        ).reshape(spatial_shape)
    else:
        noise_map = sample_noise(
            noise_type,
            spatial_shape,
            params,
            max_value,
            random_generator,
        )

    # If input is multichannel, broadcast noise to all channels
    if len(shape) > MONO_CHANNEL_DIMENSIONS:
        return np.broadcast_to(noise_map[..., None], shape)
    return noise_map


def generate_patch_noise(
    noise_type: Literal["uniform", "gaussian", "laplace", "beta"],
    shape: tuple[int, int, int],
    params: dict[str, Any],
    max_value: float,
    random_generator: np.random.Generator,
    patches: np.ndarray,
    per_channel: bool,
) -> np.ndarray:
    """Generate a float32 noise map inside rectangular patches, leaving zero values elsewhere and optionally sampling
    each channel independently.

    Args:
        noise_type (Literal['uniform', 'gaussian', 'laplace', 'beta']): Distribution used inside each patch.
        shape (tuple[int, int, int]): Image shape in `(height, width, channels)` order.
        params (dict[str, Any]): Parameters for the selected distribution.
        max_value (float): Maximum value for the image dtype.
        random_generator (np.random.Generator): Random number generator used for noise sampling.
        patches (np.ndarray): Integer patch coordinates in `(x_min, y_min, x_max, y_max)` format.
        per_channel (bool): Whether to sample independent noise for each channel.

    Returns:
        np.ndarray: A float32 noise map that is zero outside the sampled patches.

    Note:
        Patches are processed in order. If patches overlap, noise from a later patch replaces noise from an earlier
        patch in the overlapping region.

    """
    height, width, num_channels = shape
    is_full_image_patch = len(patches) == 1 and np.array_equal(patches[0], (0, 0, width, height))

    cv2_seed = int(random_generator.integers(0, 2**16))
    cv2.setRNGSeed(cv2_seed)

    if is_full_image_patch:
        if per_channel:
            return generate_per_pixel_noise(noise_type, shape, params, max_value, random_generator)
        return generate_shared_noise(noise_type, shape, params, max_value, random_generator)

    noise_shape = shape if per_channel else (height, width)
    noise_map = np.zeros(noise_shape, dtype=np.float32)

    for x_min, y_min, x_max, y_max in patches:
        patch_height = y_max - y_min
        patch_width = x_max - x_min
        patch_shape = (patch_height, patch_width, num_channels) if per_channel else (patch_height, patch_width)
        noise_map[y_min:y_max, x_min:x_max] = sample_noise(
            noise_type,
            patch_shape,
            params,
            max_value,
            random_generator,
        )

    if not per_channel:
        return np.broadcast_to(noise_map[..., None], shape)
    return noise_map


def sharpen_gaussian(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    alpha: float,
    kernel_size: int,
    sigma: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Sharpen via unsharp mask: subtract Gaussian blur, add back with alpha. kernel_size, sigma
    control blur; floating results clip to the input dtype range.

    This function sharpens an image using a Gaussian blur.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The image to sharpen.
        alpha (float): The alpha value to use for the sharpening.
        kernel_size (int): The kernel size to use for the Gaussian blur.
        sigma (float): The sigma value to use for the Gaussian blur.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The sharpened image.

    """
    input_dtype = img.dtype
    if input_dtype.type is np.float16:
        img = convert_dtype(img, np.float32)
    if img.shape[-1] == 1:
        blurred = np.empty(img.shape, dtype=img.dtype)
        cv2.GaussianBlur(
            img,
            ksize=(kernel_size, kernel_size),
            sigmaX=sigma,
            sigmaY=sigma,
            dst=blurred,
        )
    else:
        blurred = cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            apply_cv2_filter(
                cv2.GaussianBlur,
                img,
                ksize=(kernel_size, kernel_size),
                sigmaX=sigma,
                sigmaY=sigma,
            ),
        )
    result = add_weighted(img, 1.0 + alpha, blurred, -alpha)
    return result if input_dtype == np.uint8 else clip(result, input_dtype)


_ENHANCE_KERNELS: dict[str, np.ndarray] = {
    "edge": np.array(
        [
            [-0.5, -0.5, -0.5],
            [-0.5, 5.0, -0.5],
            [-0.5, -0.5, -0.5],
        ],
        dtype=np.float32,
    ),
    "detail": np.array(
        [
            [0.0, -1.0 / 6.0, 0.0],
            [-1.0 / 6.0, 10.0 / 6.0, -1.0 / 6.0],
            [0.0, -1.0 / 6.0, 0.0],
        ],
        dtype=np.float32,
    ),
}

_ENHANCE_IDENTITY = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
    dtype=np.float32,
)


def generate_enhance_matrix(mode: Literal["edge", "detail"], alpha: float) -> np.ndarray:
    """Build a Pillow-inspired 3x3 enhancement kernel via `(1 - alpha) * I + alpha * E`,
    where E is selected by `mode` (edge or detail). Apply via `convolve`.

    Args:
        mode (Literal['edge', 'detail']): Which native enhancement operator to use.
            - "edge": crispens contours; alpha=1 matches Pillow's EDGE_ENHANCE,
              alpha=2 matches Pillow's EDGE_ENHANCE_MORE.
            - "detail": mild local detail boost; alpha=1 matches Pillow's DETAIL.
        alpha (float): Blend strength. 0 returns the identity kernel; 1 returns the
            full preset; values >1 push past the preset for a stronger effect.

    Returns:
        np.ndarray: A `(3, 3)` float32 convolution kernel.

    Raises:
        ValueError: If `mode` is not one of the supported enhancement modes.

    """
    if mode not in _ENHANCE_KERNELS:
        msg = f"Unsupported enhance mode: {mode!r}. Supported modes are: {tuple(_ENHANCE_KERNELS)}"
        raise ValueError(msg)
    kernel = (1.0 - alpha) * _ENHANCE_IDENTITY + alpha * _ENHANCE_KERNELS[mode]
    return kernel.astype(np.float32, copy=False)


SPARSE_SALT_AND_PEPPER_THRESHOLD = 0.16


def apply_salt_and_pepper(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    salt_mask: np.ndarray | None = None,
    pepper_mask: np.ndarray | None = None,
    *,
    noise_positions: np.ndarray | None = None,
    num_salt: int = 0,
    spatial_ndim: int = 2,
    **params: Any,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Set salt pixels to the dtype maximum and pepper pixels to zero.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Channel-last image, batch, or volume.
        salt_mask (np.ndarray | None): Boolean salt mask over the spatial dimensions.
        pepper_mask (np.ndarray | None): Boolean pepper mask over the spatial dimensions.
        noise_positions (np.ndarray | None): Flat spatial indices, with salt positions first.
        num_salt (int): Number of salt positions at the start of the index array.
        spatial_ndim (int): Number of spatial dimensions indexed per sample.
        **params (Any): Additional transform metadata.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The image with salt and pepper noise applied.

    """
    if noise_positions is not None:
        return _apply_salt_and_pepper_indices(img, noise_positions, num_salt, spatial_ndim)
    if salt_mask is None or pepper_mask is None:
        raise ValueError("SaltAndPepper requires sampled noise positions or both masks.")

    max_value = MAX_VALUES_BY_DTYPE[img.dtype]
    if img.shape[-1] > 1:
        noisy_fraction = (np.count_nonzero(salt_mask) + np.count_nonzero(pepper_mask)) / salt_mask.size
        if noisy_fraction <= SPARSE_SALT_AND_PEPPER_THRESHOLD:
            result = img.copy()
            result[..., salt_mask, :] = max_value
            result[..., pepper_mask, :] = 0
            return result

    salt_mask = salt_mask[..., None]
    pepper_mask = pepper_mask[..., None]
    return np.where(salt_mask, max_value, np.where(pepper_mask, 0, img))


def _apply_salt_and_pepper_indices(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    noise_positions: np.ndarray,
    num_salt: int,
    spatial_ndim: int,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Write sampled spatial positions in a fresh channel-last image, batch, or volume."""
    result = img.copy(order="C")
    spatial_start = img.ndim - spatial_ndim - 1
    pixels = result.reshape(*img.shape[:spatial_start], math.prod(img.shape[spatial_start:-1]), img.shape[-1])
    pixels[..., noise_positions[:num_salt], :] = MAX_VALUES_BY_DTYPE[img.dtype]
    pixels[..., noise_positions[num_salt:], :] = 0
    return result


DIAMOND_KERNEL = np.array(
    [
        [0.25, 0.0, 0.25],
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.25],
    ],
    dtype=np.float32,
)

SQUARE_KERNEL = np.array(
    [
        [0.0, 0.25, 0.0],
        [0.25, 0.0, 0.25],
        [0.0, 0.25, 0.0],
    ],
    dtype=np.float32,
)

INITIAL_GRID_SIZE = (3, 3)

__all__ = [
    "DIAMOND_KERNEL",
    "INITIAL_GRID_SIZE",
    "SPARSE_SALT_AND_PEPPER_THRESHOLD",
    "SQUARE_KERNEL",
    "_ENHANCE_IDENTITY",
    "_ENHANCE_KERNELS",
    "add_noise",
    "add_noise_by_patches",
    "apply_salt_and_pepper",
    "cycle_ranges",
    "generate_constant_noise_with_py_random",
    "generate_enhance_matrix",
    "generate_patch_noise",
    "generate_per_pixel_noise",
    "generate_shared_noise",
    "generate_spatial_noise",
    "get_safe_brightness_contrast_params",
    "sample_beta",
    "sample_gaussian",
    "sample_laplace",
    "sample_noise",
    "sample_uniform",
    "sharpen_gaussian",
    "shot_noise",
]
