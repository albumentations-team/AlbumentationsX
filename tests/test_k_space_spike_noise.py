"""Functional and transform-level contracts for KSpaceSpikeNoise (k-space MRI spike artifacts).

The functional kernel injects real amplitudes at sampled Fourier bins and their conjugate
mirrors, guaranteeing a Hermitian half-spectrum and a real reconstruction via `irfftn`.
Closed-form reference values in the phantom tests were derived analytically and validated
against scipy's FFT semantics on 8x8 flat fields: a distinct conjugate pair produces a
cosine of amplitude `2a / N**2`, while a self-conjugate bin (DC or Nyquist) injects
`a / N**2` once.
"""

from __future__ import annotations

import numpy as np
import pytest
from albucore import convert_dtype
from scipy import fft

import albumentations as A
from albumentations.augmentations.medical import functional as fmedical


def _flat(h: int, w: int, value: float, channels: int = 1) -> np.ndarray:
    return np.full((h, w, channels), np.float32(value), dtype=np.float32)


def _cos_rows(n: int, freq: int) -> np.ndarray:
    """Cosine of frequency `freq` along axis 0 (rows) of an n x n grid."""
    return np.cos(2 * np.pi * freq * np.arange(n) / n)[:, None]


def _cos_cols(n: int, freq: int) -> np.ndarray:
    """Cosine of frequency `freq` along axis 1 (columns) of an n x n grid."""
    return np.cos(2 * np.pi * freq * np.arange(n) / n)[None, :]


def test_k_space_spike_injects_known_frequency_peak() -> None:
    img = _flat(8, 8, 0.5)
    a = 0.25 * np.abs(np.fft.rfftn(img, axes=(0, 1))).max()  # 0.25 * 32 = 8.0

    out = fmedical.k_space_spike(img, np.array([[1, 0]]), 0.25)

    diff = np.fft.rfftn(out, axes=(0, 1)) - np.fft.rfftn(img, axes=(0, 1))
    # The injected energy lands exactly at the sampled bin and its conjugate mirror.
    np.testing.assert_allclose(diff[1, 0, 0], a, atol=1e-4)
    np.testing.assert_allclose(diff[7, 0, 0], a, atol=1e-4)
    residual = np.abs(diff).copy()
    residual[1, 0, 0] = 0
    residual[7, 0, 0] = 0
    assert residual.max() < 1e-3
    assert np.isfinite(out).all()


@pytest.mark.parametrize(
    ("spike", "stored_bin"),
    [
        (np.array([[1, 1]]), (1, 1)),
        (np.array([[1, 7]]), (7, 1)),
    ],
)
def test_k_space_spike_interior_frequency_uses_one_rfft_bin(spike: np.ndarray, stored_bin: tuple[int, int]) -> None:
    img = _flat(8, 8, 0.5)
    a = 0.25 * np.abs(np.fft.rfftn(img, axes=(0, 1))).max()

    out = fmedical.k_space_spike(img, spike, 0.25)

    diff = np.fft.rfftn(out, axes=(0, 1)) - np.fft.rfftn(img, axes=(0, 1))
    index = (*stored_bin, 0)
    np.testing.assert_allclose(diff[index], a, atol=1e-4)
    diff[index] = 0
    assert np.abs(diff).max() < 1e-3


def test_k_space_spike_odd_boundary_frequency_stores_conjugate_pair() -> None:
    img = _flat(9, 7, 0.5)
    a = 0.25 * np.abs(np.fft.rfftn(img, axes=(0, 1))).max()

    out = fmedical.k_space_spike(img, np.array([[1, 0]]), 0.25)

    diff = np.fft.rfftn(out, axes=(0, 1)) - np.fft.rfftn(img, axes=(0, 1))
    np.testing.assert_allclose(diff[1, 0, 0], a, atol=1e-4)
    np.testing.assert_allclose(diff[8, 0, 0], a, atol=1e-4)
    diff[1, 0, 0] = 0
    diff[8, 0, 0] = 0
    assert np.abs(diff).max() < 1e-3


def test_k_space_spike_dc_self_conjugate_single_injection() -> None:
    img = _flat(8, 8, 0.5)
    # max|F| of a flat 0.5 field is 8 * 8 * 0.5 = 32; a = 0.25 * 32 = 8.
    out = fmedical.k_space_spike(img, np.array([[0, 0]]), 0.25)

    np.testing.assert_allclose(out, 0.5 + 8 / 64, atol=1e-6)


def test_k_space_spike_nyquist_self_conjugate_single_injection() -> None:
    img = _flat(8, 8, 0.5)
    rows = np.cos(np.pi * np.arange(8))
    expected = 0.5 + (8 / 64) * rows[:, None] * rows[None, :]

    out = fmedical.k_space_spike(img, np.array([[4, 4]]), 0.25)

    np.testing.assert_allclose(out[:, :, 0], expected, atol=1e-6)


def test_k_space_spike_boundary_fold_collision() -> None:
    # k = (0, 7) mirrors to (0, 1); both fold onto the single halved bin (0, 1),
    # and irfftn's halved-axis doubling yields the full pair amplitude 2a / N^2.
    img = _flat(8, 8, 0.5)
    expected = np.broadcast_to(0.5 + (2 * 8 / 64) * _cos_cols(8, 1), (8, 8))

    out = fmedical.k_space_spike(img, np.array([[0, 7]]), 0.25)

    np.testing.assert_allclose(out[:, :, 0], expected, atol=1e-6)


def test_k_space_spike_preserves_odd_shape_and_is_finite() -> None:
    img = _flat(9, 7, 0.5, channels=2)

    out = fmedical.k_space_spike(img, np.array([[4, 3], [1, 6]]), 0.25)

    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert out.min() >= 0
    assert out.max() <= 1


def test_k_space_spike_d1_volume_is_finite() -> None:
    # D=1: the depth axis has size 1, so the depth coordinate must be 0.
    volume = np.full((1, 9, 7, 1), np.float32(0.5), dtype=np.float32)

    out = fmedical.k_space_spike(volume, np.array([[0, 4, 3]]), 0.25)

    assert out.shape == (1, 9, 7, 1)
    assert np.isfinite(out).all()


def test_k_space_spike_zero_intensity_is_exact_identity_float32() -> None:
    img = _flat(17, 13, 0.5, channels=3)

    out = fmedical.k_space_spike(img, np.array([[1, 0]]), 0.0)

    np.testing.assert_array_equal(out, img)


def test_k_space_spike_per_channel_amplitude_scales_per_channel_max() -> None:
    channels = [0.5, 0.25, 0.75]
    img = np.concatenate([_flat(8, 8, c) for c in channels], axis=-1).astype(np.float32)
    spikes = np.array([[[1, 0]], [[0, 1]], [[4, 4]]])
    intensity = 0.25

    out = fmedical.k_space_spike(img, spikes, intensity)

    rows = np.cos(2 * np.pi * np.arange(8) / 8)[:, None]
    nyq = np.cos(np.pi * np.arange(8))
    # Per-channel spectrum maxima are 64c; per-channel amplitudes are 0.25 * 64c = 16c.
    expected_ch0 = np.broadcast_to(channels[0] + (2 * 16 * channels[0] / 64) * rows, (8, 8))
    expected_ch1 = np.broadcast_to(channels[1] + (2 * 16 * channels[1] / 64) * rows.T, (8, 8))
    expected_ch2 = channels[2] + (16 * channels[2] / 64) * nyq[:, None] * nyq[None, :]
    np.testing.assert_allclose(out[..., 0], expected_ch0, atol=1e-6)
    np.testing.assert_allclose(out[..., 1], expected_ch1, atol=1e-6)
    np.testing.assert_allclose(out[..., 2], expected_ch2, atol=1e-6)


@pytest.mark.parametrize("spikes", [np.array([[1, 0]]), np.array([[[1, 0]]])])
def test_k_space_spike_batch_scales_amplitudes_per_image(spikes: np.ndarray) -> None:
    images = np.stack([_flat(8, 8, 0.0), _flat(8, 8, 0.5)])

    out = fmedical.k_space_spike(images, spikes, 0.25)

    np.testing.assert_array_equal(out[0], images[0])
    expected = np.broadcast_to(0.5 + 0.25 * _cos_rows(8, 1), (8, 8))
    np.testing.assert_allclose(out[1, :, :, 0], expected, atol=1e-6)


def test_k_space_spike_reconstruction_is_real_and_hermitian() -> None:
    img = _flat(8, 8, 0.5, channels=3)
    out = fmedical.k_space_spike(img, np.array([[1, 0]]), 0.25)

    assert np.isrealobj(out)
    spectrum = np.fft.rfftn(out, axes=(0, 1))
    # The pair (1, 0) <-> (7, 0) carries equal magnitude (Hermitian symmetry).
    np.testing.assert_allclose(np.abs(spectrum[1, 0]), np.abs(spectrum[7, 0]), atol=1e-4)


def test_k_space_spike_shared_spikes_give_identical_channels() -> None:
    img = _flat(8, 8, 0.5, channels=3)

    out = fmedical.k_space_spike(img, np.array([[1, 0]]), 0.25)

    np.testing.assert_array_equal(out[..., 0], out[..., 1])
    np.testing.assert_array_equal(out[..., 1], out[..., 2])


def test_k_space_spike_3d_volume_plane_wave_along_depth() -> None:
    # A 3D spike at (1, 0, 0) produces stripes along the depth axis.
    depth, h, w = 4, 8, 8
    exact = np.full((depth, h, w, 1), np.float32(0.5), dtype=np.float32)
    max_amplitude = np.abs(np.fft.rfftn(exact, axes=(0, 1, 2))).max()  # 0.5 * 4*8*8 = 128
    a = 0.25 * max_amplitude

    out = fmedical.k_space_spike(exact, np.array([[1, 0, 0]]), 0.25)

    expected = 0.5 + (2 * a / (depth * h * w)) * np.cos(2 * np.pi * np.arange(depth) / depth)
    np.testing.assert_allclose(out[:, 0, 0, 0], expected, atol=1e-5)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 5])
def test_k_space_spike_noise_preserves_shape_dtype_and_range(dtype: np.dtype, channels: int) -> None:
    rng = np.random.default_rng(137)
    image = (
        rng.integers(0, 256, (23, 19, channels), dtype=np.uint8)
        if dtype == np.uint8
        else rng.random((23, 19, channels), dtype=np.float32).astype(dtype)
    )
    transform = A.Compose(
        [
            A.KSpaceSpikeNoise(
                num_spikes_range=(2, 4),
                intensity_range=(0.2, 0.4),
                per_channel=channels != 1,
                p=1.0,
            ),
        ],
        seed=137,
    )

    result = transform(image=image)["image"]

    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert np.isfinite(result).all()
    if dtype == np.uint8:
        assert result.min() >= 0
        assert result.max() <= 255
    else:
        assert result.min() >= 0
        assert result.max() <= 1


@pytest.mark.parametrize("channels", [1, 3, 5])
def test_k_space_spike_float16_matches_float32_reference(channels: int) -> None:
    half_image = np.random.default_rng(137).random((23, 19, channels), dtype=np.float32).astype(np.float16)
    original = half_image.copy()
    params = {"num_spikes_range": (2, 2), "intensity_range": (0.25, 0.25), "p": 1.0}

    half_result = A.Compose([A.KSpaceSpikeNoise(**params)], seed=137)(image=half_image)["image"]
    float_result = A.Compose([A.KSpaceSpikeNoise(**params)], seed=137)(image=half_image.astype(np.float32))["image"]

    assert half_result.shape == half_image.shape
    assert half_result.dtype == np.float16
    np.testing.assert_array_equal(half_result, float_result.astype(np.float16))
    np.testing.assert_array_equal(half_image, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_zero_intensity_is_an_exact_identity(dtype: np.dtype) -> None:
    rng = np.random.default_rng(137)
    image = (
        rng.integers(0, 256, (17, 13, 3), dtype=np.uint8)
        if dtype == np.uint8
        else rng.random((17, 13, 3), dtype=np.float32)
    )
    transform = A.Compose(
        [A.KSpaceSpikeNoise(intensity_range=(0.0, 0.0), per_channel=True, p=1.0)],
        seed=137,
    )

    result = transform(image=image)["image"]

    np.testing.assert_array_equal(result, image)


def test_zero_spikes_is_an_exact_identity() -> None:
    image = np.random.default_rng(137).random((17, 13, 3), dtype=np.float32)
    transform = A.Compose(
        [A.KSpaceSpikeNoise(num_spikes_range=(0, 0), p=1.0)],
        seed=137,
    )

    result = transform(image=image)["image"]

    np.testing.assert_array_equal(result, image)


def test_shared_and_per_channel_spikes_have_distinct_channel_semantics() -> None:
    image = np.zeros((31, 29, 3), dtype=np.float32)
    image[15, 14] = 1.0

    shared = A.Compose(
        [A.KSpaceSpikeNoise(num_spikes_range=(2, 2), intensity_range=(0.25, 0.25), p=1.0)],
        seed=137,
    )(image=image)["image"]
    per_channel = A.Compose(
        [
            A.KSpaceSpikeNoise(
                num_spikes_range=(2, 2),
                intensity_range=(0.25, 0.25),
                per_channel=True,
                p=1.0,
            ),
        ],
        seed=137,
    )(image=image)["image"]

    np.testing.assert_array_equal(shared[..., 0], shared[..., 1])
    assert not np.array_equal(per_channel[..., 0], per_channel[..., 1])


def test_batch_and_volume_reuse_one_spike_realization() -> None:
    image = np.random.default_rng(137).random((13, 17, 3), dtype=np.float32)
    images = np.stack([image, image], axis=0)
    volume = np.stack([image, image], axis=0)
    transform = A.Compose(
        [A.KSpaceSpikeNoise(num_spikes_range=(2, 2), intensity_range=(0.2, 0.2), p=1.0)],
        seed=137,
    )

    result = transform(images=images, volume=volume)

    # Batch items share one spike realization. SciPy may round their batched FFTs differently
    # at float32 precision; a 3D volume spike is a plane wave, so depth slices legitimately
    # differ from each other but stay finite and in range.
    np.testing.assert_allclose(result["images"][0], result["images"][1], rtol=1e-6, atol=2e-7)
    assert result["volume"].shape == volume.shape
    assert np.isfinite(result["volume"]).all()


def test_image_and_volume_targets_receive_rank_appropriate_spikes() -> None:
    image = np.random.default_rng(137).random((13, 17, 3), dtype=np.float32)
    volume = np.random.default_rng(137).random((3, 13, 17, 3), dtype=np.float32)
    transform = A.Compose(
        [A.KSpaceSpikeNoise(num_spikes_range=(3, 3), intensity_range=(0.2, 0.2), per_channel=True, p=1.0)],
        seed=137,
    )

    result = transform(image=image, volume=volume)

    assert result["image"].shape == (13, 17, 3)
    assert result["volume"].shape == (3, 13, 17, 3)
    assert np.isfinite(result["image"]).all()
    assert np.isfinite(result["volume"]).all()


def test_per_channel_handles_mismatched_target_channel_counts() -> None:
    image = np.zeros((11, 13, 3), dtype=np.float32)
    volume = np.zeros((2, 11, 13, 5), dtype=np.float32)
    transform = A.Compose(
        [
            A.KSpaceSpikeNoise(
                num_spikes_range=(1, 1),
                intensity_range=(0.1, 0.1),
                per_channel=True,
                p=1.0,
            ),
        ],
        seed=137,
    )

    result = transform(image=image, volume=volume)

    assert result["image"].shape == (11, 13, 3)
    assert result["volume"].shape == (2, 11, 13, 5)


def test_d1_volume_via_compose_is_finite() -> None:
    volume = np.random.default_rng(137).random((1, 16, 16, 1), dtype=np.float32)
    transform = A.Compose(
        [A.KSpaceSpikeNoise(num_spikes_range=(2, 2), intensity_range=(0.2, 0.2), p=1.0)],
        seed=137,
    )

    result = transform(volume=volume)["volume"]

    assert result.shape == (1, 16, 16, 1)
    assert np.isfinite(result).all()


def test_k_space_spike_noise_is_seed_reproducible() -> None:
    image = np.random.default_rng(137).random((19, 23, 3), dtype=np.float32)
    transform_kwargs = {
        "num_spikes_range": (2, 4),
        "intensity_range": (0.1, 0.3),
        "per_channel": True,
        "p": 1.0,
    }

    first = A.Compose([A.KSpaceSpikeNoise(**transform_kwargs)], seed=137)(image=image)["image"]
    second = A.Compose([A.KSpaceSpikeNoise(**transform_kwargs)], seed=137)(image=image)["image"]

    np.testing.assert_array_equal(first, second)


def test_k_space_spike_noise_replay_reuses_realized_spikes() -> None:
    image = np.random.default_rng(137).random((19, 23, 3), dtype=np.float32)
    pipeline = A.ReplayCompose(
        [
            A.KSpaceSpikeNoise(
                num_spikes_range=(3, 3),
                intensity_range=(0.2, 0.2),
                per_channel=True,
                p=1.0,
            ),
        ],
        seed=137,
    )

    original = pipeline(image=image)
    replayed = A.ReplayCompose.replay(original["replay"], image=image)

    np.testing.assert_array_equal(replayed["image"], original["image"])


def test_k_space_spike_noise_records_constructor_valid_realized_ranges() -> None:
    image = np.random.default_rng(137).random((19, 23, 3), dtype=np.float32)
    transform = A.Compose(
        [
            A.KSpaceSpikeNoise(
                num_spikes_range=(2, 6),
                intensity_range=(0.1, 0.3),
                per_channel=True,
                p=1.0,
            ),
        ],
        save_applied_params=True,
        seed=137,
    )

    result = transform(image=image)
    applied = result["applied_transforms"][0][1]

    assert applied["num_spikes_range"] in {2, 3, 4, 5, 6}
    assert 0.1 <= applied["intensity_range"] <= 0.3
    assert applied["per_channel"] is True


def test_k_space_spike_noise_serialization_roundtrip_is_runnable() -> None:
    image = np.random.default_rng(137).random((19, 23, 3), dtype=np.float32)
    transform = A.KSpaceSpikeNoise(num_spikes_range=(2, 4), intensity_range=(0.1, 0.3), p=1.0)

    restored = A.from_dict(A.to_dict(transform))

    result = A.Compose([restored], seed=137)(image=image)["image"]
    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert np.isfinite(result).all()


def test_extreme_intensity_stays_finite_and_clipped() -> None:
    image = np.full((17, 19, 5), 0.5, dtype=np.float32)
    transform = A.Compose(
        [
            A.KSpaceSpikeNoise(
                num_spikes_range=(3, 3),
                intensity_range=(100.0, 100.0),
                per_channel=True,
                p=1.0,
            ),
        ],
        seed=137,
    )

    result = transform(image=image)["image"]

    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert result.min() >= 0
    assert result.max() <= 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_spikes_range": (3, 1)}, "less than the second"),
        ({"num_spikes_range": (-1, 2)}, "must be >= 0"),
        ({"intensity_range": (0.5, 0.1)}, "less than the second"),
        ({"intensity_range": (-0.5, 0.5)}, "must be >= 0"),
    ],
)
def test_k_space_spike_noise_rejects_invalid_ranges(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        A.KSpaceSpikeNoise(**kwargs)


def _full_spectrum_spike_reference(volume: np.ndarray, spikes: np.ndarray, intensity: float) -> np.ndarray:
    axes = (0, 1, 2)
    shape = volume.shape[:3]
    spectrum = np.fft.fftn(volume.astype(np.float64), axes=axes)
    amplitude = intensity * np.abs(spectrum).max()
    for spike in spikes:
        coordinate = tuple(int(value) for value in spike)
        mirror = tuple((-value) % size for value, size in zip(coordinate, shape, strict=True))
        spectrum[coordinate] += amplitude
        if mirror != coordinate:
            spectrum[mirror] += amplitude
    return np.clip(np.fft.ifftn(spectrum, axes=axes).real, 0, 1)


@pytest.mark.parametrize(
    ("shape", "analytic_eligible"),
    [
        ((1, 9, 7, 1), False),
        ((7, 9, 11, 3), False),
        ((8, 16, 18, 5), False),
        ((16, 128, 128, 3), True),
        ((17, 129, 131, 5), True),
    ],
)
@pytest.mark.parametrize(("num_spikes", "intensity"), [(1, 0.25), (5, 0.25), (16, 0.25), (5, 1.0)])
def test_volume_spikes_match_full_spectrum_reference_without_mutating_input(
    shape: tuple[int, int, int, int], num_spikes: int, intensity: float, analytic_eligible: bool, mocker
) -> None:
    rng = np.random.default_rng(137)
    raw = rng.random((shape[0], shape[1], shape[2] * 2, shape[3]), dtype=np.float32)
    volume = raw[:, :, ::2]
    volume.setflags(write=False)
    original = volume.copy()
    spikes = rng.integers(0, shape[:3], size=(num_spikes, 3))
    analytic = mocker.spy(fmedical, "_k_space_spike_volume")
    fourier = mocker.spy(fmedical, "_k_space_spike_fft")

    result = fmedical.k_space_spike(volume, spikes, intensity)

    np.testing.assert_allclose(result, _full_spectrum_spike_reference(volume, spikes, intensity), atol=2e-6)
    np.testing.assert_array_equal(volume, original)
    assert not np.shares_memory(result, volume)
    expected_analytic = analytic_eligible and num_spikes <= 5
    assert analytic.call_count == int(expected_analytic)
    assert fourier.call_count == int(not expected_analytic)


@pytest.mark.parametrize("channels", [1, 5, 64])
def test_shared_spike_scratch_storage_is_independent_of_channels(channels: int, mocker) -> None:
    volume = np.full((16, 128, 128, channels), 0.25, dtype=np.float32)
    matrix_product = mocker.spy(fmedical, "matmul")
    additions = mocker.spy(fmedical, "add")

    result = fmedical.k_space_spike(volume, np.array([[0, 0, 0]]), 0.25)

    np.testing.assert_array_equal(result, 0.3125)
    np.testing.assert_array_equal(volume, 0.25)
    assert not np.shares_memory(result, volume)
    assert matrix_product.call_count > 0
    assert additions.call_count > 0
    for call in matrix_product.call_args_list:
        assert call.args[1].shape == (2, 128 * 128)
    for call in additions.call_args_list:
        assert call.args[0].size <= 128 * 128


@pytest.mark.parametrize("spike", [(0, 0, 0), (8, 64, 64), (1, 0, 0), (1, 3, 127)])
def test_volume_spike_dc_nyquist_mirrors_and_duplicates(spike: tuple[int, int, int]) -> None:
    volume = np.full((16, 128, 128, 3), 0.25, dtype=np.float32)
    spikes = np.array([spike, spike])

    result = fmedical.k_space_spike(volume, spikes, 0.25)

    np.testing.assert_allclose(result, _full_spectrum_spike_reference(volume, spikes, 0.25), atol=2e-6)


def test_signed_volume_spike_amplitude_uses_spectral_maximum() -> None:
    volume = np.random.default_rng(137).uniform(-0.5, 0.5, (16, 128, 128, 3)).astype(np.float32)
    spikes = np.array([[1, 3, 7], [2, 0, 0]])

    result = fmedical.k_space_spike(volume, spikes, 0.25)

    np.testing.assert_allclose(result, _full_spectrum_spike_reference(volume, spikes, 0.25), atol=2e-6)


def test_large_mri_volume_spikes_match_full_spectrum_reference() -> None:
    volume = np.random.default_rng(137).random((32, 256, 256, 1), dtype=np.float32)
    spikes = np.array([[5, 13, 127], [15, 91, 254]])

    result = fmedical.k_space_spike(volume, spikes, 0.25)

    np.testing.assert_allclose(result, _full_spectrum_spike_reference(volume, spikes, 0.25), atol=2e-6)


@pytest.mark.parametrize("shape", [(8, 9, 11, 3), (32, 256, 256, 1)])
def test_uint8_volume_keeps_half_spectrum_rounding(shape: tuple[int, int, int, int]) -> None:
    volume = np.random.default_rng(137).integers(0, 256, shape, dtype=np.uint8)
    spikes = np.array([[1, 3, 0], [0, 0, 0]])
    expected = _boundary_plane_spike_reference(volume, spikes, 0.25)

    result = fmedical.k_space_spike(volume, spikes, 0.25)

    np.testing.assert_array_equal(result, expected)


def _boundary_plane_spike_reference(volume: np.ndarray, spikes: np.ndarray, intensity: float) -> np.ndarray:
    """Reference only DC/Nyquist-plane spikes with the legacy float32 FFT rounding."""
    spectrum = fft.rfftn(
        volume if volume.dtype == np.float32 else convert_dtype(volume, np.float32), axes=(0, 1, 2), workers=1
    )
    amplitude = intensity * float(np.abs(spectrum).max())
    for spike in spikes:
        coordinate = tuple(int(value) for value in spike)
        mirror = tuple((-value) % size for value, size in zip(coordinate, volume.shape[:3], strict=True))
        spectrum[coordinate] += amplitude
        if mirror != coordinate:
            spectrum[mirror] += amplitude
    signal = fft.irfftn(spectrum, s=volume.shape[:3], axes=(0, 1, 2), workers=1)
    result = np.clip(signal, 0, 1)
    return result if volume.dtype == np.float32 else convert_dtype(result, np.uint8)


@pytest.mark.parametrize("intensity", [8.0, 1024.0])
def test_large_spike_intensity_keeps_fft_roundoff(intensity: float) -> None:
    volume = np.random.default_rng(137).random((16, 128, 128, 3), dtype=np.float32)
    spikes = np.array([[1, 3, 0]])

    result = fmedical.k_space_spike(volume, spikes, intensity)

    np.testing.assert_array_equal(result, _boundary_plane_spike_reference(volume, spikes, intensity))


def test_unnormalized_float32_volume_keeps_fft_roundoff() -> None:
    volume = np.random.default_rng(137).random((16, 128, 128, 3), dtype=np.float32) * 8
    spikes = np.array([[1, 3, 0]])

    result = fmedical.k_space_spike(volume, spikes, 0.25)

    np.testing.assert_array_equal(result, _boundary_plane_spike_reference(volume, spikes, 0.25))


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("empty_spikes", [False, True])
def test_functional_noop_preserves_dtype_specific_output_ownership(dtype: type[np.generic], empty_spikes: bool) -> None:
    raw = np.random.default_rng(137).integers(0, 256, (5, 9, 11, 3), dtype=np.uint8)
    volume = raw if dtype == np.uint8 else convert_dtype(raw, np.float32)
    spikes = np.empty((0, 3), dtype=np.int64) if empty_spikes else np.array([[1, 3, 0]])
    intensity = 0.25 if empty_spikes else 0.0

    result = fmedical.k_space_spike(volume, spikes, intensity)

    np.testing.assert_array_equal(result, volume)
    assert np.shares_memory(result, volume) == (dtype == np.float32)


@pytest.mark.parametrize("coordinate", [(16, 0, 0), (0, 128, 0), (0, 0, 129), (-17, 0, 0), (0, -129, 0)])
def test_out_of_range_volume_spikes_keep_fft_index_errors(coordinate: tuple[int, int, int]) -> None:
    volume = np.full((16, 128, 128, 1), 0.25, dtype=np.float32)

    with pytest.raises(IndexError, match="out of bounds"):
        fmedical.k_space_spike(volume, np.array([coordinate]), 0.25)


def _reference_k_space_spike_volume(volume, injections, intensity):
    """The per-block add-and-copy implementation, kept as an independent oracle."""
    spatial_shape = volume.shape[:3]
    max_channel_mean = float(np.max(fmedical.albucore_mean(volume, axis="per_channel")))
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
        plane_factors[2 * index] = (plane.real * amplitude).reshape(-1)
        plane_factors[2 * index + 1] = (plane.imag * -amplitude).reshape(-1)
    result = np.empty_like(volume, order="C")
    channels_per_block = min(volume.shape[-1], spatial_shape[1])
    rows_per_block = max(1, spatial_shape[1] // channels_per_block)
    for depth in range(spatial_shape[0]):
        noise = fmedical.matmul(depth_factors[depth : depth + 1], plane_factors).reshape(*spatial_shape[1:], 1)
        for channel in range(0, volume.shape[-1], channels_per_block):
            for row in range(0, spatial_shape[1], rows_per_block):
                block = (
                    depth,
                    slice(row, row + rows_per_block),
                    slice(None),
                    slice(channel, channel + channels_per_block),
                )
                result[block] = fmedical.add(volume[block], noise[row : row + rows_per_block])
    return fmedical.clip(result, out=result)


@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "fortran"])
@pytest.mark.parametrize("spike_count", [1, 2, 3, 5])
@pytest.mark.parametrize("intensity", [0.1, 1.0])
def test_analytic_k_space_spike_volume_matches_the_add_and_copy_oracle_bytes(
    channels, layout, spike_count, intensity
) -> None:
    rng = np.random.default_rng(137)
    shape = (16, 130, 128)
    base = rng.random((*shape, channels), dtype=np.float32)
    volume = {
        "contiguous": base,
        "strided": np.repeat(base, 2, axis=0)[::2],
        "fortran": np.asfortranarray(base),
    }[layout]
    spikes = np.stack([rng.integers(0, size, spike_count) for size in shape], axis=1).astype(np.int64)
    spikes[0] = [0, 0, 0]
    if spike_count > 2:
        spikes[2] = [size // 2 for size in shape]
    if spike_count > 3:
        spikes[3] = spikes[1]
    injections = fmedical._spike_injections(spikes)
    before = volume.copy()

    result = fmedical.k_space_spike(volume, spikes, intensity)

    expected = _reference_k_space_spike_volume(volume, injections, intensity)
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32), strict=True)
    np.testing.assert_array_equal(volume, before, strict=True)
    assert not np.shares_memory(result, volume)
