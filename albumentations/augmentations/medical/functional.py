"""Deterministic medical acquisition and intensity operations."""

import math
from typing import Any, cast

import cv2
import numpy as np
import torch
from albucore import add, clip, convert_dtype, matmul, multiply, resize3d, warp_affine3d
from albucore import exp as albucore_exp
from albucore import mean as albucore_mean
from albucore.tensor_bridge import numpy_to_tensor_storage, tensor_to_numpy_storage
from numpy.typing import NDArray
from scipy import fft

from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.core.type_definitions import NUM_VOLUME_DIMENSIONS, VolumeType
from albumentations.core.utils import get_volume_shape

from ._functional_histology import (
    STAIN_MATRICES,
    MacenkoNormalizer,
    SimpleNMF,
    StainAugmentationPlan,
    StainNormalizer,
    VahadaneNormalizer,
    apply_he_stain_augmentation,
    apply_he_stain_plan,
    get_normalizer,
    get_tissue_mask,
    normalize_vectors,
    order_stains_combined,
    prepare_he_stain_augmentation,
    rgb_to_optical_density,
)

_BIAS_FIELD_MIN_CONTIGUOUS_ELEMENTS = 262_144
_BIAS_FIELD_MIN_STREAMING_VOXELS = 262_144
_BIAS_FIELD_MIN_STREAMING_PLANE_PIXELS = 16_384
_K_SPACE_MIN_ANALYTIC_DEPTH = 16
_K_SPACE_MIN_ANALYTIC_PLANE_SIZE = 128
_MOTION_MIN_TORCH_ELEMENTS = 1_048_576
_RICIAN_MIN_TORCH_ELEMENTS = 1_048_576
_RICIAN_CHUNK_ELEMENTS = 262_144


__all__ = [
    "STAIN_MATRICES",
    "MacenkoNormalizer",
    "SimpleNMF",
    "StainAugmentationPlan",
    "StainNormalizer",
    "VahadaneNormalizer",
    "anisotropy_3d",
    "apply_he_stain_augmentation",
    "apply_he_stain_plan",
    "bias_field",
    "generate_bias_field",
    "get_anisotropy_downsample_shape",
    "get_normalizer",
    "get_tissue_mask",
    "ghosting_artifact",
    "gibbs_ringing",
    "k_space_spike",
    "motion_artifact",
    "normalize_vectors",
    "order_stains_combined",
    "prepare_he_stain_augmentation",
    "rgb_to_optical_density",
    "rician_noise",
]


def _unchanged_intensities(img: NDArray[Any]) -> NDArray[Any]:
    """Return an owned copy of `img` with float values clipped to [0, 1], without a float32 round trip."""
    if img.dtype == np.uint8:
        return img.copy()
    return clip(img, img.dtype)


def gibbs_ringing(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], retained_fraction: float
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Truncate a channel-last image or volume spectrum to a conjugate-symmetric central box.

    Spatial axes use signed frequency bins with abs(k) <= floor(retained_fraction * length / 2).
    Zeroing slabs of the real half-spectrum avoids shifted spectra and a dense spatial mask.
    Strong truncation transforms only retained last-axis frequencies over the remaining axes.
    The full owned spectrum is reused before the final real inverse, limiting temporary storage.
    """
    spatial_shape = img.shape[:-1]
    cutoffs = tuple(int(retained_fraction * size / 2) for size in spatial_shape)
    if all(cutoff >= size // 2 for cutoff, size in zip(cutoffs, spatial_shape, strict=True)):
        return _unchanged_intensities(img)
    input_dtype = img.dtype
    img = convert_dtype(img, np.float32)

    axes = tuple(range(len(spatial_shape)))
    if retained_fraction <= 0.5:
        spectrum = fft.rfft(img, axis=axes[-1], workers=1)
        retained = spectrum[..., : cutoffs[-1] + 1, :]
        retained = fft.fftn(retained, axes=axes[:-1], workers=1, overwrite_x=True)
        spectrum[..., cutoffs[-1] + 1 :, :] = 0
    else:
        spectrum = fft.rfftn(img, axes=axes, workers=1)
        retained = spectrum
    for axis, (size, cutoff) in enumerate(zip(spatial_shape, cutoffs, strict=True)):
        index = [slice(None)] * img.ndim
        index[axis] = slice(cutoff + 1, None if axis == axes[-1] else size - cutoff)
        retained[tuple(index)] = 0
    reconstructed = fft.ifftn(retained, axes=axes[:-1], workers=1, overwrite_x=True)
    if retained_fraction <= 0.5:
        spectrum[..., : cutoffs[-1] + 1, :] = reconstructed
    else:
        spectrum = reconstructed
    return convert_dtype(
        clip(fft.irfft(spectrum, n=spatial_shape[-1], axis=axes[-1], workers=1), img.dtype), input_dtype
    )


def bias_field(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    coarse_field: np.ndarray,
    *,
    is_batch: bool = False,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Upsample a Gaussian log-gain grid, exponentiate it, and multiply image or volume intensities.

    The coarse grid has spatial axes followed by channels. A leading image/volume batch axis in `img`
    shares one generated field; no interpolation occurs across batch or channel axes.
    """
    spatial_shape = img.shape[-coarse_field.ndim : -1]
    if (
        not is_batch
        and img.ndim == 4
        and coarse_field.ndim == 4
        and img.dtype == np.float32
        and coarse_field.shape[-1] == img.shape[-1]
        and coarse_field.shape[1] < img.shape[1]
        and coarse_field.shape[-2] < img.shape[-2]
        and img.shape[0] > 1
        and math.prod(img.shape[:3]) >= _BIAS_FIELD_MIN_STREAMING_VOXELS
        and math.prod(img.shape[1:3]) >= _BIAS_FIELD_MIN_STREAMING_PLANE_PIXELS
    ):
        return _bias_field_volume(img, coarse_field)
    field = generate_bias_field(coarse_field, spatial_shape)
    if is_batch and img.dtype == np.uint8:
        result = np.empty_like(img)
        for index, item in enumerate(img):
            _apply_bias_gain(item, field, out=result[index])
        return result
    return _apply_bias_gain(img, field)


def _bias_field_volume(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], coarse_field: np.ndarray
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Interpolate depth on the coarse grid and apply each XY gain without a full-volume field."""
    coarse_shape = (img.shape[0], coarse_field.shape[1], coarse_field.shape[-2])
    depth_field = resize3d(coarse_field, coarse_shape, cv2.INTER_LINEAR)
    result = np.empty_like(img)
    for depth, coefficients in enumerate(depth_field):
        field = fgeometric.resize(coefficients, img.shape[1:3], interpolation=cv2.INTER_LINEAR)
        _apply_bias_gain(img[depth], albucore_exp(field, out=field), out=result[depth])
    return result


def _apply_bias_gain(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    field: np.ndarray,
    *,
    out: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | None = None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Multiply normalized float32 intensities, clip, and restore the source dtype, into `out` when given."""
    input_dtype = img.dtype
    working = convert_dtype(img, np.float32)
    if input_dtype == np.float32:
        result = multiply(working, field, out=cast("NDArray[np.float32] | None", out))
        clip(result, out=result)
        return result
    result = multiply(working, field)
    clip(result, out=result)
    restored = convert_dtype(result, dtype=cast("Any", input_dtype), out=cast("Any", out))
    return cast("NDArray[np.uint8] | NDArray[np.float16]", restored)


def generate_bias_field(coarse_field: np.ndarray, spatial_shape: tuple[int, ...]) -> np.ndarray:
    """Interpolate a float32 channel-last 2D or 3D log-gain grid and exponentiate it.

    Bilinear/trilinear interpolation preserves the channel count. The input coefficients remain unchanged.
    """
    if coarse_field.shape[:-1] == spatial_shape:
        field = coarse_field.copy()
    elif len(spatial_shape) == 3:
        field = resize3d(coarse_field, (spatial_shape[0], spatial_shape[1], spatial_shape[-1]), cv2.INTER_LINEAR)
    else:
        field = fgeometric.resize(coarse_field, (spatial_shape[0], spatial_shape[1]), interpolation=cv2.INTER_LINEAR)
    if field.ndim == 4 and field.size >= _BIAS_FIELD_MIN_CONTIGUOUS_ELEMENTS:
        field = np.ascontiguousarray(field)
    return albucore_exp(field, out=field)


def _rician_leading_chunks(result: np.ndarray, imaginary_noise: np.ndarray) -> list[slice]:
    """Split the leading axis into slices whose imaginary square stays within one bounded workspace."""
    depth = result.shape[0] if result.ndim else 1
    if (
        result.ndim < 2
        or depth < 2
        or imaginary_noise.ndim != result.ndim
        or imaginary_noise.shape[0] != depth
        or result.size <= _RICIAN_CHUNK_ELEMENTS
    ):
        return [slice(None)]
    rows = max(1, _RICIAN_CHUNK_ELEMENTS // (result.size // depth))
    return [slice(start, start + rows) for start in range(0, depth, rows)]


def rician_noise(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    real_noise: np.ndarray,
    imaginary_noise: np.ndarray,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply sampled real and imaginary MRI noise fields through magnitude reconstruction."""
    input_dtype = img.dtype
    img = convert_dtype(img, np.float32)
    result = np.add(img, real_noise)
    # uint8 conversion saturates, so only float outputs need the explicit [0, 1] clip.
    needs_clip = input_dtype.type is not np.uint8
    chunks = _rician_leading_chunks(result, imaginary_noise)
    if (
        result.size >= _RICIAN_MIN_TORCH_ELEMENTS
        and result.dtype == np.float32
        and imaginary_noise.dtype == np.float32
        and imaginary_noise.flags.writeable
        and all(stride >= 0 and stride % imaginary_noise.itemsize == 0 for stride in imaginary_noise.strides)
    ):
        working = numpy_to_tensor_storage(result)
        imaginary = numpy_to_tensor_storage(imaginary_noise)
        with torch.no_grad():
            # addcmul_ is fused on some CPUs and rounds vector bodies and scalar tails differently, so the result
            # would depend on how Torch splits the array across threads. Separate IEEE ops round identically.
            for chunk in chunks:
                block = working[chunk].square_().add_(imaginary[chunk].square()).sqrt_()
                if needs_clip:
                    block.clamp_(0, 1)
        return convert_dtype(result, input_dtype)
    imaginary_square = np.empty_like(imaginary_noise[chunks[0]])
    for chunk in chunks:
        block = result[chunk]
        square = imaginary_square[: len(block)] if chunk != slice(None) else imaginary_square
        np.multiply(block, block, out=block)
        np.add(block, np.square(imaginary_noise[chunk], out=square), out=block)
        np.sqrt(block, out=block)
    if needs_clip:
        clip(result, out=result)
    return convert_dtype(result, input_dtype)


def k_space_spike(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    spikes: np.ndarray,
    intensity: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply Hermitian MRI Fourier spikes to channel-last images and volumes.

    Each spike adds a real amplitude `intensity * max|F|` at its frequency bin and at the
    conjugate mirror. Large normalized float32 volumes with up to five shared spikes and intensity <= 1
    use cosine waves. Other inputs retain real FFT reconstruction, including the uint8 rounding behavior.
    """
    if intensity == 0 or spikes.size == 0:
        return _k_space_spike_fft(img, [], intensity, 0)

    injections = _spike_injections(spikes)
    if not injections:
        return _k_space_spike_fft(img, injections, intensity, 0)

    if (
        img.dtype == np.float32
        and img.ndim == 4
        and img.shape[0] >= _K_SPACE_MIN_ANALYTIC_DEPTH
        and img.shape[1] >= _K_SPACE_MIN_ANALYTIC_PLANE_SIZE
        and img.shape[-2] >= _K_SPACE_MIN_ANALYTIC_PLANE_SIZE
        and spikes.ndim == 2
        and spikes.shape[-1] == 3
        and len(injections) <= 5
        and intensity <= 1
        and all(
            0 <= coord < size for coords, _ in injections for coord, size in zip(coords, img.shape[:3], strict=True)
        )
        and img.size
        and img.min() >= 0
        and img.max() <= 1
    ):
        return _k_space_spike_volume(cast("NDArray[np.float32]", img), injections, intensity)
    return _k_space_spike_fft(img, injections, intensity, spikes.shape[-1])


def _k_space_spike_volume(
    volume: NDArray[np.float32],
    injections: list[tuple[tuple[int, ...], int | None]],
    intensity: float,
) -> NDArray[np.float32]:
    """Accumulate shared Fourier spikes from channel-independent XY coefficients."""
    spatial_shape = volume.shape[:3]
    # The spectral maximum of nonnegative magnitude data is its DC coefficient.
    max_channel_mean = float(np.max(albucore_mean(volume, axis="per_channel")))
    depth_factors = np.empty((spatial_shape[0], 2 * len(injections)), dtype=np.float32)
    plane_factors = np.empty((2 * len(injections), spatial_shape[1] * spatial_shape[-1]), dtype=np.float32)
    for index, (coords, _) in enumerate(injections):
        factors = [
            np.exp(2j * np.pi * coord * np.arange(size) / size).astype(np.complex64)
            for coord, size in zip(coords, spatial_shape, strict=True)
        ]
        plane = factors[1][:, None] * factors[2][None, :]
        self_conjugate = all((2 * coord) % size == 0 for coord, size in zip(coords, spatial_shape, strict=True))
        amplitude = np.float32(intensity * max_channel_mean * (1 if self_conjugate else 2))
        depth_factors[:, 2 * index] = factors[0].real
        depth_factors[:, 2 * index + 1] = factors[0].imag
        np.multiply(plane.real, amplitude, out=plane_factors[2 * index].reshape(plane.shape))
        np.multiply(plane.imag, -amplitude, out=plane_factors[2 * index + 1].reshape(plane.shape))

    result = np.empty_like(volume, order="C")
    channels_per_block = min(volume.shape[-1], spatial_shape[1])
    rows_per_block = max(1, spatial_shape[1] // channels_per_block)
    for depth in range(spatial_shape[0]):
        noise = matmul(depth_factors[depth : depth + 1], plane_factors).reshape(*spatial_shape[1:], 1)
        # Add noise block by block directly into the output, one XY plane at a time.
        for channel in range(0, volume.shape[-1], channels_per_block):
            for row in range(0, spatial_shape[1], rows_per_block):
                block = (
                    depth,
                    slice(row, row + rows_per_block),
                    slice(None),
                    slice(channel, channel + channels_per_block),
                )
                add(volume[block], noise[row : row + rows_per_block], out=result[block])
    return clip(result, out=result)


def _k_space_spike_fft(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    injections: list[tuple[tuple[int, ...], int | None]],
    intensity: float,
    ndim: int,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Reconstruct general spike layouts with the original dtype-normalized real FFT operation."""
    if intensity == 0 or not injections:
        return img if img.dtype == np.float32 else img.copy()
    input_dtype = img.dtype
    img = convert_dtype(img, np.float32)
    is_batch = img.ndim == ndim + 2
    axes = tuple(range(1, ndim + 1)) if is_batch else tuple(range(ndim))
    axis_sizes = tuple(img.shape[axis] for axis in axes)

    spectrum = cast("np.ndarray", fft.rfftn(np.ascontiguousarray(img), axes=axes, workers=1))
    max_amplitudes = np.abs(spectrum).max(axis=axes, keepdims=True)

    def index_for(coords: tuple[int, ...], channel: int | None = None) -> tuple[Any, ...]:
        prefix = (slice(None),) if is_batch else ()
        return prefix + coords + ((channel,) if channel is not None else ())

    for coords, channel in injections:
        amplitude = _k_space_spike_amplitude(max_amplitudes, intensity, is_batch, img.shape[0], channel)
        for bin_coords in _rfft_spike_bins(coords, axis_sizes):
            spectrum[index_for(bin_coords, channel)] += amplitude

    reconstructed = cast("np.ndarray", fft.irfftn(spectrum, s=axis_sizes, axes=axes, workers=1))
    if input_dtype.type is not np.uint8:  # uint8 conversion saturates
        reconstructed = np.clip(reconstructed, 0.0, 1.0)
    return convert_dtype(reconstructed, input_dtype)


def _rfft_spike_bins(coords: tuple[int, ...], axis_sizes: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Return the stored rFFT bin or bins representing a real-valued spike pair."""
    stored_coords = _rfft_bin(coords, axis_sizes)
    last_size = axis_sizes[-1]
    is_boundary_plane = coords[-1] == 0 or (last_size % 2 == 0 and coords[-1] == last_size // 2)
    if not is_boundary_plane:
        return (stored_coords,)

    mirror = tuple((size - coord) % size for size, coord in zip(axis_sizes, coords, strict=True))
    stored_mirror = _rfft_bin(mirror, axis_sizes)
    return (stored_coords,) if stored_coords == stored_mirror else (stored_coords, stored_mirror)


def _rfft_bin(coords: tuple[int, ...], axis_sizes: tuple[int, ...]) -> tuple[int, ...]:
    """Map a full-spectrum coordinate to the non-redundant rFFT half-spectrum."""
    if coords[-1] <= axis_sizes[-1] // 2:
        return coords
    return tuple((size - coord) % size for size, coord in zip(axis_sizes, coords, strict=True))


def _k_space_spike_amplitude(
    max_amplitudes: np.ndarray,
    intensity: float,
    is_batch: bool,
    batch_size: int,
    channel: int | None,
) -> float | np.ndarray:
    """Scale each batch item from its own spectrum while sharing the sampled spike."""
    amplitudes = max_amplitudes if channel is None else max_amplitudes[..., channel]
    if not is_batch:
        return intensity * float(amplitudes.max())
    if channel is None:
        return intensity * amplitudes.max(axis=-1).reshape(batch_size, 1)
    return intensity * amplitudes.reshape(batch_size)


def _spike_injections(spikes: np.ndarray) -> list[tuple[tuple[int, ...], int | None]]:
    """Expand shared or per-channel spikes into (coords, channel) pairs."""
    injections: list[tuple[tuple[int, ...], int | None]] = []
    if spikes.ndim == 2:
        injections.extend((tuple(int(index) for index in spike), None) for spike in spikes)
    else:
        for channel in range(spikes.shape[0]):
            injections.extend((tuple(int(index) for index in spike), channel) for spike in spikes[channel])
    return injections


def ghosting_artifact(
    volume: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    num_ghosts: int,
    intensity: float,
    axis: int,
    restore: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Attenuate conjugate-symmetric periodic frequency planes outside a protected central band.

    The plane mask depends only on the selected spatial frequency. Transforms of the other axes cancel,
    so one axis-wise real FFT implements the full 3D spectral-plane filter without full-volume complex FFTs.
    """
    length = volume.shape[axis]
    cutoff = int(restore * length / 2)
    start = (cutoff // num_ghosts + 1) * num_ghosts
    if intensity == 0 or start > length // 2:
        return _unchanged_intensities(volume)
    input_dtype = volume.dtype
    volume = convert_dtype(volume, np.float32)

    spectrum = fft.rfft(volume, axis=axis, workers=1)
    index = [slice(None)] * volume.ndim
    index[axis] = slice(start, None, num_ghosts)
    spectrum[tuple(index)] *= 1 - intensity
    reconstructed = fft.irfft(spectrum, n=length, axis=axis, workers=1, overwrite_x=True)
    return convert_dtype(clip(np.abs(reconstructed, out=reconstructed), volume.dtype), input_dtype)


def motion_artifact(
    volume: VolumeType,
    matrices: np.ndarray,
    boundaries: tuple[int, ...],
    axis: int,
    interpolation: int,
) -> VolumeType:
    """Combine sequential centred k-space segments from absolute rigid motion states.

    The first segment is stationary. Each subsequent segment uses one forward `(x, y, z)` matrix.
    Segment masks depend only on the acquisition axis, so the other spatial FFTs cancel with their
    inverses. A full complex FFT along that axis preserves asymmetric, non-Hermitian segments.
    Large writable single-channel volumes use CPU Tensor FFTs. Only one moved volume and its spectrum
    are retained at a time, and the combined spectrum is reused for the inverse.
    """
    identity = np.eye(4, dtype=np.float32)
    if matrices.size == 0 or np.all(matrices == identity):
        return _unchanged_intensities(volume)
    input_dtype = volume.dtype
    volume = convert_dtype(volume, np.float32)

    spatial_shape = volume.shape[:3]
    use_torch = (
        volume.size >= _MOTION_MIN_TORCH_ELEMENTS
        and volume.shape[-1] == 1
        and volume.flags.writeable
        and all(stride >= 0 and stride % volume.itemsize == 0 for stride in volume.strides)
    )
    with torch.no_grad():
        if use_torch:
            spectrum = tensor_to_numpy_storage(torch.fft.fft(numpy_to_tensor_storage(volume), dim=axis))
        else:
            spectrum = fft.fft(volume, axis=axis, workers=1)
        for matrix, begin, end in zip(matrices, boundaries, (*boundaries[1:], volume.shape[axis]), strict=True):
            if np.array_equal(matrix, identity):
                continue
            moved = warp_affine3d(
                volume,
                matrix,
                spatial_shape,
                interpolation=interpolation,
                border_mode=cv2.BORDER_CONSTANT,
                border_value=0,
            )
            if use_torch:
                moved_spectrum = tensor_to_numpy_storage(torch.fft.fft(numpy_to_tensor_storage(moved), dim=axis))
            else:
                moved_spectrum = fft.fft(moved, axis=axis, workers=1)
            _replace_motion_segment(spectrum, moved_spectrum, axis, begin, end)
            del moved, moved_spectrum

        if use_torch:
            working = numpy_to_tensor_storage(spectrum)
            torch.fft.ifft(working, dim=axis, out=working)
            reconstructed = spectrum
        else:
            reconstructed = fft.ifft(spectrum, axis=axis, workers=1, overwrite_x=True)
    return convert_dtype(clip(np.abs(reconstructed), volume.dtype), input_dtype)


def _replace_motion_segment(
    spectrum: np.ndarray,
    moved_spectrum: np.ndarray,
    axis: int,
    begin: int,
    end: int,
) -> None:
    """Write a centred acquisition interval without allocating a shifted spectrum."""
    length = spectrum.shape[axis]
    start = (begin + (length + 1) // 2) % length
    stop = start + end - begin
    index = [slice(None)] * spectrum.ndim
    for lower, upper in ((start, min(stop, length)), (0, max(0, stop - length))):
        index[axis] = slice(lower, upper)
        spectrum[tuple(index)] = moved_spectrum[tuple(index)]


def get_anisotropy_downsample_shape(
    spatial_shape: tuple[int, int, int],
    axes: tuple[int, ...],
    downscale_factor: float,
) -> tuple[int, int, int]:
    """Derive an anisotropic intermediate shape by scaling selected axes while retaining non-selected axes, ensuring
    every requested spatial dimension remains valid.
    """
    return cast(
        "tuple[int, int, int]",
        tuple(
            max(1, round(axis_size / downscale_factor)) if axis_index in axes else axis_size
            for axis_index, axis_size in enumerate(spatial_shape)
        ),
    )


def anisotropy_3d(
    volume: VolumeType | torch.Tensor,
    downsample_shape: tuple[int, int, int],
    antialias: bool,
) -> VolumeType | torch.Tensor:
    """Simulate thicker or lower-resolution volume acquisition by shrinking selected spatial axes and restoring the
    original shape for 3D robustness training.

    Both routes delegate to Albucore `resize3d`, which resizes only spatial axes and preserves the input representation.
    NumPy applies antialiasing while shrinking; PyTorch does not yet provide 5D trilinear antialiasing, so Tensor input
    uses the non-antialiased native route until upstream support is available.
    """
    source_shape = get_volume_shape(volume)
    if source_shape == downsample_shape:
        return volume

    is_channel_less_numpy_volume = isinstance(volume, np.ndarray) and volume.ndim == NUM_VOLUME_DIMENSIONS - 1
    working_volume = volume[..., np.newaxis] if is_channel_less_numpy_volume else volume
    downsampled = resize3d(
        working_volume,
        downsample_shape,
        interpolation=cv2.INTER_LINEAR,
        antialias=antialias and not isinstance(volume, torch.Tensor),
    )
    restored = resize3d(downsampled, source_shape, interpolation=cv2.INTER_LINEAR)
    return restored[..., 0] if is_channel_less_numpy_volume else restored
