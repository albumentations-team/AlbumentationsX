"""Tests for newly added transforms: Vignetting, ChannelSwap, FilmGrain,
Halftone, GridMask, LensFlare, WaterRefraction, AtmosphericFog.
"""

import math

import cv2
import numkong as nk
import numpy as np
import pytest
from albucore import clip
from pydantic import ValidationError
from pytest_mock import MockerFixture

import albumentations as A
import albumentations.augmentations.pixel.functional as fpixel

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_image(shape=(100, 100, 3), dtype=np.uint8, seed=137):
    rng = np.random.default_rng(seed)
    if dtype == np.uint8:
        return rng.integers(0, 256, shape, dtype=np.uint8)
    return rng.uniform(0, 1, shape).astype(np.float32)


def _make_gradient_image(height=100, width=100, channels=3, dtype=np.uint8):
    """Image with clear luminance gradient: top=dark, bottom=bright."""
    grad = np.linspace(0, 1, height, dtype=np.float32)[:, np.newaxis, np.newaxis]
    grad = np.broadcast_to(grad, (height, width, channels)).copy()
    if dtype == np.uint8:
        return (grad * 255).astype(np.uint8)
    return grad.astype(np.float32)


# ===========================================================================
# Vignetting
# ===========================================================================


class TestVignetting:
    def test_corners_darker_than_center(self):
        img = np.full((100, 100, 3), 200, dtype=np.uint8)
        result = fpixel.apply_vignette(img, intensity=0.8, center_x=0.5, center_y=0.5)

        center_val = float(result[50, 50].mean())
        corner_vals = [
            float(result[0, 0].mean()),
            float(result[0, 99].mean()),
            float(result[99, 0].mean()),
            float(result[99, 99].mean()),
        ]
        for cv in corner_vals:
            assert cv < center_val, f"Corner {cv} should be darker than center {center_val}"

    def test_zero_intensity_is_identity(self):
        img = _make_image(seed=42)
        result = fpixel.apply_vignette(img, intensity=0.0, center_x=0.5, center_y=0.5)
        np.testing.assert_array_equal(result, img)

    def test_max_intensity_makes_corners_black(self):
        img = np.full((100, 100, 3), 200, dtype=np.uint8)
        result = fpixel.apply_vignette(img, intensity=1.0, center_x=0.5, center_y=0.5)
        assert result[0, 0].max() < 10, "Corners should be nearly black with intensity=1.0"

    def test_center_offset_shifts_bright_region(self):
        img = np.full((100, 100, 3), 200, dtype=np.uint8)
        result_left = fpixel.apply_vignette(img, intensity=0.8, center_x=0.2, center_y=0.5)
        result_right = fpixel.apply_vignette(img, intensity=0.8, center_x=0.8, center_y=0.5)

        left_brightness = float(result_left[:, :25].mean())
        right_brightness = float(result_right[:, :25].mean())
        assert left_brightness > right_brightness, "Left-centered vignette should be brighter on left side"

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_dtype_preserved(self, dtype):
        img = _make_image(dtype=dtype)
        aug = A.Vignetting(intensity_range=(0.3, 0.5), p=1.0)
        result = aug(image=img)["image"]
        assert result.dtype == dtype

    def test_single_channel(self):
        img = _make_image(shape=(100, 100, 1), seed=10)
        result = fpixel.apply_vignette(img, intensity=0.5, center_x=0.5, center_y=0.5)
        assert result.shape == (100, 100, 1)
        assert float(result[50, 50].mean()) > float(result[0, 0].mean())

    def test_serialization_roundtrip(self):
        aug = A.Vignetting(intensity_range=(0.2, 0.6), center_range=(0.4, 0.6), p=0.8)
        serialized = aug.to_dict()
        restored = A.from_dict(serialized)
        assert restored.intensity_range == aug.intensity_range
        assert restored.center_range == aug.center_range
        assert restored.p == aug.p

    def test_batch_builds_vignette_mask_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from albumentations.augmentations.pixel import _functional_illumination

        calls = 0
        original = _functional_illumination._create_vignette_mask

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(_functional_illumination, "_create_vignette_mask", counted)
        images = np.full((8, 32, 32, 3), 200, dtype=np.uint8)
        pipe = A.ReplayCompose([A.Vignetting(p=1.0)], seed=137)

        result = pipe(images=images)
        assert calls == 1
        replayed = A.ReplayCompose.replay(result["replay"], images=images)
        assert calls == 2
        np.testing.assert_array_equal(replayed["images"], result["images"])

    @pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
    @pytest.mark.parametrize("channels", [1, 3, 5])
    def test_batch_matches_single_image_and_preserves_input(self, dtype: type, channels: int) -> None:
        rng = np.random.default_rng(137)
        if dtype == np.uint8:
            base = rng.integers(0, 256, size=(8, 24, 24, channels), dtype=np.uint8)
        else:
            base = rng.random((8, 24, 24, channels), dtype=np.float32).astype(dtype)

        for batch in (base, base[:, ::-1, :, :], base[::2]):
            original = batch.copy()
            got = fpixel.apply_vignette_batch(batch, intensity=0.6, center_x=0.35, center_y=0.65)
            expected = np.empty_like(batch)
            for idx in range(batch.shape[0]):
                expected[idx] = fpixel.apply_vignette(batch[idx], intensity=0.6, center_x=0.35, center_y=0.65)

            np.testing.assert_array_equal(got, expected)
            np.testing.assert_array_equal(batch, original)

    @pytest.mark.parametrize("shape", [(0, 16, 16, 3), (2, 0, 16, 3), (2, 16, 0, 3)])
    def test_batch_empty_inputs(self, shape: tuple[int, int, int, int]) -> None:
        images = np.empty(shape, dtype=np.uint8)
        result = fpixel.apply_vignette_batch(images, intensity=0.5, center_x=0.5, center_y=0.5)
        assert result.shape == shape
        assert result.dtype == np.uint8


# ===========================================================================
# ChannelSwap
# ===========================================================================


class TestChannelSwap:
    @pytest.mark.parametrize("route", ["compose", "functional"])
    @pytest.mark.parametrize("column_slice", [slice(None), slice(1, -1), slice(None, None, -2)])
    @pytest.mark.parametrize(
        ("dtype", "bits_dtype"), [(np.uint8, np.uint8), (np.float16, np.uint16), (np.float32, np.uint32)]
    )
    def test_rgb_to_bgr_swap(
        self,
        route: str,
        column_slice: slice,
        dtype: type[np.uint8 | np.float16 | np.float32],
        bits_dtype: type[np.uint8 | np.uint16 | np.uint32],
        mocker: MockerFixture,
    ) -> None:
        rng = np.random.default_rng(137)
        bits = rng.integers(0, np.iinfo(bits_dtype).max, (27, 31, 3), dtype=bits_dtype, endpoint=True)
        img = bits.view(dtype)
        if dtype != np.uint8:
            img[0, :3] = (0.0, -0.0, np.nan)
        img = img[:, column_slice, :]
        img.setflags(write=False)
        expected = np.empty(img.shape, dtype=img.dtype)
        cv2.mixChannels([np.ascontiguousarray(img)], [expected], [2, 0, 1, 1, 0, 2])
        convert = mocker.spy(cv2, "cvtColor")

        if route == "compose":
            aug = A.Compose([A.ChannelSwap(p=1.0)], telemetry=False)
            result = aug(image=img)["image"]
        else:
            result = fpixel.channel_shuffle(img, [2, 1, 0])

        convert.assert_called_once()
        assert convert.call_args.args[1] == cv2.COLOR_RGB2BGR
        assert result.dtype == img.dtype
        np.testing.assert_array_equal(result.view(bits_dtype), expected.view(bits_dtype), strict=True)
        assert result.flags.c_contiguous
        assert not np.shares_memory(result, img)

    @pytest.mark.parametrize("shape", [(27, 31, 3), (4, 27, 31, 3)])
    @pytest.mark.parametrize("column_slice", [slice(1, -1), slice(None, None, -2)])
    def test_identity_order_copies_readonly_rgb_view(self, shape: tuple[int, ...], column_slice: slice) -> None:
        image = _make_image(shape=shape)[..., column_slice, :]
        image.flags.writeable = False

        result = fpixel.channel_shuffle(image, [0, 1, 2])

        np.testing.assert_array_equal(result, image, strict=True)
        assert result.flags.c_contiguous and result.flags.writeable
        assert not np.shares_memory(result, image)

    def test_double_application_is_identity(self):
        img = _make_image(seed=2)
        aug = A.ChannelSwap(channel_order=(2, 1, 0), p=1.0)
        once = aug(image=img)["image"]
        twice = aug(image=once)["image"]
        np.testing.assert_array_equal(twice, img)

    def test_cyclic_permutation(self):
        img = _make_image(seed=3)
        aug = A.ChannelSwap(channel_order=(1, 2, 0), p=1.0)
        result = aug(image=img)["image"]
        np.testing.assert_array_equal(result[:, :, 0], img[:, :, 1])
        np.testing.assert_array_equal(result[:, :, 1], img[:, :, 2])
        np.testing.assert_array_equal(result[:, :, 2], img[:, :, 0])

    def test_channel_count_mismatch_returns_unchanged(self):
        img = _make_image(shape=(50, 50, 1), seed=4)
        aug = A.ChannelSwap(channel_order=(2, 1, 0), p=1.0)
        with pytest.warns(UserWarning, match="channel_order has 3 elements but data has 1"):
            result = aug(image=img)["image"]
        np.testing.assert_array_equal(result, img)

    def test_invalid_permutation_raises(self):
        with pytest.raises(ValueError, match="permutation"):
            A.ChannelSwap(channel_order=(0, 0, 1))

    def test_too_short_raises(self):
        with pytest.raises(ValueError, match="at least 2"):
            A.ChannelSwap(channel_order=(0,))

    def test_four_channels(self):
        img = _make_image(shape=(50, 50, 4), seed=5)
        aug = A.ChannelSwap(channel_order=(3, 2, 1, 0), p=1.0)
        result = aug(image=img)["image"]
        np.testing.assert_array_equal(result[:, :, 0], img[:, :, 3])
        np.testing.assert_array_equal(result[:, :, 3], img[:, :, 0])

    def test_deterministic_across_calls(self):
        img = _make_image(seed=6)
        aug = A.ChannelSwap(channel_order=(2, 0, 1), p=1.0)
        r1 = aug(image=img)["image"]
        r2 = aug(image=img)["image"]
        np.testing.assert_array_equal(r1, r2)

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_dtype_preserved(self, dtype):
        img = _make_image(dtype=dtype, seed=7)
        aug = A.ChannelSwap(channel_order=(2, 1, 0), p=1.0)
        result = aug(image=img)["image"]
        assert result.dtype == dtype

    @pytest.mark.parametrize("route", ["compose", "functional"])
    @pytest.mark.parametrize("column_slice", [slice(None), slice(None, None, -2)])
    @pytest.mark.parametrize(
        ("dtype", "bits_dtype"), [(np.uint8, np.uint8), (np.float16, np.uint16), (np.float32, np.uint32)]
    )
    def test_batch_images_same_permutation(
        self,
        route: str,
        dtype: type[np.uint8 | np.float16 | np.float32],
        bits_dtype: type[np.uint8 | np.uint16 | np.uint32],
        column_slice: slice,
        mocker: MockerFixture,
    ) -> None:
        rng = np.random.default_rng(137)
        bits = rng.integers(0, np.iinfo(bits_dtype).max, (4, 27, 31, 3), dtype=bits_dtype, endpoint=True)
        images = bits.view(dtype)
        if dtype != np.uint8:
            images[:, 0, :3] = (0.0, -0.0, np.nan)
        images = images[:, :, column_slice, :]
        images.setflags(write=False)
        expected = images.copy()[..., [2, 1, 0]]
        convert = mocker.spy(cv2, "cvtColor")

        if route == "compose":
            aug = A.Compose([A.ChannelSwap(p=1.0)], telemetry=False)
            result = aug(images=images)["images"]
        else:
            result = fpixel.channel_shuffle(images, [2, 1, 0])

        convert.assert_called_once()
        assert convert.call_args.args[0].shape == (images.shape[0] * images.shape[1], *images.shape[2:])
        assert convert.call_args.args[1] == cv2.COLOR_RGB2BGR
        assert result.dtype == images.dtype
        np.testing.assert_array_equal(result.view(bits_dtype), expected.view(bits_dtype), strict=True)
        assert result.flags.c_contiguous
        assert not np.shares_memory(result, images)

    @pytest.mark.parametrize(
        ("shape", "order"),
        [
            ((4, 7, 11, 1), [0]),
            ((4, 7, 11, 3), [0, 2, 1]),
            ((4, 7, 11, 5), [4, 3, 2, 1, 0]),
            ((0, 7, 11, 3), [2, 1, 0]),
        ],
    )
    def test_functional_batch_general_permutation(self, shape: tuple[int, ...], order: list[int]) -> None:
        images = _make_image(shape=shape)

        result = fpixel.channel_shuffle(images, order)

        np.testing.assert_array_equal(result, images[..., order], strict=True)
        assert not np.shares_memory(result, images)

    def test_volume_channel_permutation_accepts_range(self, mocker: MockerFixture) -> None:
        volume = _make_image(shape=(4, 7, 11, 3))
        convert = mocker.spy(cv2, "cvtColor")

        result = fpixel.volume_channel_shuffle(volume, range(2, -1, -1))

        convert.assert_called_once()
        np.testing.assert_array_equal(result, volume[..., ::-1], strict=True)

    def test_volume_channel_permutation(self, mocker: MockerFixture) -> None:
        volume = _make_image(shape=(4, 50, 50, 3), seed=8)
        aug = A.ChannelSwap(channel_order=(2, 1, 0), p=1.0)
        convert = mocker.spy(cv2, "cvtColor")

        result = aug(volume=volume)["volume"]

        convert.assert_called_once()
        assert convert.call_args.args[0].shape == (200, 50, 3)
        np.testing.assert_array_equal(result, volume[..., ::-1], strict=True)

    def test_volume_channel_mismatch_unchanged(self):
        volume = _make_image(shape=(4, 50, 50, 1), seed=9)
        aug = A.ChannelSwap(channel_order=(2, 1, 0), p=1.0)
        with pytest.warns(UserWarning, match="channel_order has 3 elements but data has 1"):
            result = aug(volume=volume)["volume"]
        np.testing.assert_array_equal(result, volume)


# ===========================================================================
# FilmGrain
# ===========================================================================


class TestFilmGrain:
    def test_dark_areas_get_more_grain(self):
        img = _make_gradient_image(height=200, width=200)
        rng = np.random.default_rng(137)
        grain = rng.standard_normal((200, 200), dtype=np.float32)
        result = fpixel.apply_film_grain(img, grain, intensity=0.5)

        dark_region = img[:50, :, :]
        bright_region = img[150:, :, :]
        dark_result = result[:50, :, :]
        bright_result = result[150:, :, :]

        dark_diff = np.abs(dark_result.astype(float) - dark_region.astype(float)).mean()
        bright_diff = np.abs(bright_result.astype(float) - bright_region.astype(float)).mean()

        assert dark_diff > bright_diff, (
            f"Dark region diff ({dark_diff:.1f}) should be larger than bright ({bright_diff:.1f})"
        )

    def test_zero_intensity_preserves_image(self):
        img = _make_image(seed=10)
        rng = np.random.default_rng(10)
        grain = rng.standard_normal(img.shape[:2], dtype=np.float32)
        result = fpixel.apply_film_grain(img, grain, intensity=0.0)
        np.testing.assert_array_equal(result, img)

    def test_coarse_grain_is_spatially_correlated(self):
        img = np.full((100, 100, 3), 128, dtype=np.uint8)
        aug_fine = A.Compose([A.FilmGrain(intensity_range=(0.5, 0.5), grain_size_range=(1, 1), p=1.0)], seed=137)
        aug_coarse = A.Compose([A.FilmGrain(intensity_range=(0.5, 0.5), grain_size_range=(4, 4), p=1.0)], seed=137)

        result_fine = aug_fine(image=img)["image"]
        result_coarse = aug_coarse(image=img)["image"]

        def spatial_autocorrelation(arr):
            diff = np.abs(arr[:, 1:].astype(float) - arr[:, :-1].astype(float))
            return diff.mean()

        fine_corr = spatial_autocorrelation(result_fine)
        coarse_corr = spatial_autocorrelation(result_coarse)

        assert coarse_corr < fine_corr, (
            f"Coarse grain ({coarse_corr:.1f}) should have lower pixel-to-pixel variance "
            f"than fine grain ({fine_corr:.1f})"
        )

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_dtype_preserved(self, dtype):
        img = _make_image(dtype=dtype, seed=11)
        aug = A.FilmGrain(intensity_range=(0.2, 0.3), p=1.0)
        result = aug(image=img)["image"]
        assert result.dtype == dtype

    def test_single_channel(self):
        img = _make_image(shape=(80, 80, 1), seed=12)
        aug = A.FilmGrain(intensity_range=(0.2, 0.3), p=1.0)
        result = aug(image=img)["image"]
        assert result.shape == (80, 80, 1)
        assert not np.array_equal(result, img)

    def test_output_clipped_to_valid_range(self):
        img = _make_image(seed=13)
        aug = A.FilmGrain(intensity_range=(0.9, 1.0), grain_size_range=(1, 1), p=1.0)
        result = aug(image=img)["image"]
        assert result.min() >= 0
        assert result.max() <= 255


# ===========================================================================
# Halftone
# ===========================================================================


class TestHalftone:
    def test_blend_one_returns_original(self):
        img = _make_image(seed=20)
        result = fpixel.apply_halftone(img, dot_size=6, blend=1.0)
        np.testing.assert_array_equal(result, img)

    def test_output_differs_from_input(self):
        img = _make_image(seed=21)
        result = fpixel.apply_halftone(img, dot_size=8, blend=0.0)
        assert not np.array_equal(result, img)

    def test_larger_dots_produce_coarser_pattern(self):
        img = _make_image(shape=(200, 200, 3), seed=22)
        small = fpixel.apply_halftone(img, dot_size=4, blend=0.0)
        large = fpixel.apply_halftone(img, dot_size=20, blend=0.0)

        def count_unique_regions(arr):
            return len(np.unique(arr[::2, ::2, 0]))

        assert count_unique_regions(large) < count_unique_regions(small), (
            "Larger dots should produce fewer unique values"
        )

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_dtype_preserved(self, dtype):
        img = _make_image(dtype=dtype, seed=23)
        aug = A.Halftone(dot_size_range=(4, 8), blend_range=(0.0, 0.3), p=1.0)
        result = aug(image=img)["image"]
        assert result.dtype == dtype

    def test_shape_preserved(self):
        for shape in [(100, 100, 3), (50, 80, 1), (120, 90, 3)]:
            img = _make_image(shape=shape, seed=24)
            aug = A.Halftone(p=1.0)
            result = aug(image=img)["image"]
            assert result.shape == shape

    def test_pure_black_stays_mostly_black(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        result = fpixel.apply_halftone(img, dot_size=8, blend=0.0)
        assert result.mean() < 5, "Pure black image should produce near-black halftone"

    def test_pure_white_has_large_dots(self):
        img = np.full((100, 100, 3), 255, dtype=np.uint8)
        result = fpixel.apply_halftone(img, dot_size=8, blend=0.0)
        assert result.mean() > 100, "Pure white image should produce large dots"


# ===========================================================================
# GridMask
# ===========================================================================


class TestGridMask:
    def test_some_pixels_are_zeroed(self):
        img = np.full((100, 100, 3), 200, dtype=np.uint8)
        aug = A.GridMask(num_grid_range=(4, 4), line_width_range=(0.3, 0.3), fill=0, p=1.0)
        result = aug(image=img)["image"]
        assert result.min() == 0, "Some pixels should be filled with 0"
        assert result.max() == 200, "Non-masked pixels should be unchanged"

    def test_mask_not_all_zeroed(self):
        img = np.full((100, 100, 3), 200, dtype=np.uint8)
        aug = A.GridMask(num_grid_range=(3, 3), line_width_range=(0.2, 0.2), fill=0, p=1.0)
        result = aug(image=img)["image"]
        assert result.max() > 0, "Not all pixels should be masked"

    def test_custom_fill_value(self):
        img = np.full((100, 100, 3), 200, dtype=np.uint8)
        aug = A.GridMask(num_grid_range=(4, 4), line_width_range=(0.3, 0.3), fill=128, p=1.0)
        result = aug(image=img)["image"]
        unique = set(np.unique(result))
        assert 128 in unique, "Custom fill value should appear in masked regions"
        assert 200 in unique, "Original pixel value should remain in non-masked regions"

    def test_mask_target_modified(self):
        img = np.full((100, 100, 3), 200, dtype=np.uint8)
        mask = np.ones((100, 100), dtype=np.uint8)
        aug = A.GridMask(
            num_grid_range=(4, 4),
            line_width_range=(0.3, 0.3),
            fill=0,
            fill_mask=0,
            p=1.0,
        )
        result = aug(image=img, mask=mask)
        assert result["mask"].min() == 0

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_dtype_preserved(self, dtype):
        img = _make_image(dtype=dtype, seed=30)
        aug = A.GridMask(num_grid_range=(3, 5), p=1.0)
        result = aug(image=img)["image"]
        assert result.dtype == dtype

    def test_more_grids_more_dropout(self):
        img = np.full((200, 200, 3), 200, dtype=np.uint8)
        aug_few = A.Compose(
            [A.GridMask(num_grid_range=(2, 2), line_width_range=(0.3, 0.3), fill=0, p=1.0)],
            seed=137,
        )
        aug_many = A.Compose(
            [A.GridMask(num_grid_range=(8, 8), line_width_range=(0.3, 0.3), fill=0, p=1.0)],
            seed=137,
        )
        few_zeros = (aug_few(image=img)["image"] == 0).sum()
        many_zeros = (aug_many(image=img)["image"] == 0).sum()
        assert many_zeros > few_zeros, "More grid divisions should produce more dropout"

    def test_rotated_gridmask_affects_pixels_and_is_not_axis_aligned(self):
        img = np.full((100, 100, 3), 200, dtype=np.uint8)
        aug = A.Compose(
            [
                A.GridMask(
                    num_grid_range=(4, 4),
                    line_width_range=(0.3, 0.3),
                    rotation_range=(np.pi / 4, np.pi / 4),
                    fill=0,
                    p=1.0,
                ),
            ],
            seed=137,
        )
        result = aug(image=img)["image"]
        dropped = (result == 0).all(axis=-1)
        num_dropped = int(dropped.sum())
        total = img.shape[0] * img.shape[1]

        assert 0 < num_dropped < total, "Some pixels dropped, not all"

        row_dropout = dropped.sum(axis=1)
        col_dropout = dropped.sum(axis=0)
        assert row_dropout.std() > 0 or col_dropout.std() > 0, "Rotated grid should have variability"


# ===========================================================================
# LensFlare
# ===========================================================================


class TestLensFlare:
    def test_output_brighter_than_input(self):
        img = _make_image(shape=(100, 100, 3), seed=40)
        aug = A.LensFlare(intensity_range=(0.5, 0.8), p=1.0)
        result = aug(image=img)["image"]
        assert result.astype(float).mean() >= img.astype(float).mean() - 1, (
            "Lens flare is additive, output should be at least as bright"
        )

    def test_flare_roi_respected(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        aug = A.Compose(
            [
                A.LensFlare(
                    flare_roi=(0.0, 0.0, 0.1, 0.1),
                    intensity_range=(0.8, 1.0),
                    bloom_range=(0.01, 0.02),
                    p=1.0,
                ),
            ],
            seed=137,
        )
        result = aug(image=img)["image"]
        top_left_brightness = float(result[:20, :20].mean())
        bottom_right_brightness = float(result[180:, 180:].mean())
        assert top_left_brightness > bottom_right_brightness, (
            "Flare source in top-left ROI should make that region brightest"
        )

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_dtype_preserved(self, dtype):
        img = _make_image(dtype=dtype, seed=41)
        aug = A.LensFlare(p=1.0)
        result = aug(image=img)["image"]
        assert result.dtype == dtype

    def test_shape_preserved(self):
        img = _make_image(shape=(80, 120, 3), seed=42)
        aug = A.LensFlare(p=1.0)
        result = aug(image=img)["image"]
        assert result.shape == (80, 120, 3)

    def test_output_clipped_uint8(self):
        img = np.full((100, 100, 3), 250, dtype=np.uint8)
        aug = A.LensFlare(intensity_range=(0.8, 1.0), p=1.0)
        result = aug(image=img)["image"]
        assert result.max() <= 255
        assert result.min() >= 0

    def test_zero_ghosts(self):
        img = _make_image(seed=43)
        aug = A.LensFlare(num_ghosts_range=(0, 0), intensity_range=(0.3, 0.5), p=1.0)
        result = aug(image=img)["image"]
        assert result.shape == img.shape

    def test_non_rgb_returned_unchanged(self) -> None:
        img = _make_image(shape=(50, 50, 1), seed=44)

        with pytest.warns(UserWarning, match="LensFlare"):
            result = A.LensFlare(p=1.0)(image=img)["image"]

        np.testing.assert_array_equal(result, img, strict=True)


# ===========================================================================
# WaterRefraction
# ===========================================================================


class TestWaterRefraction:
    @pytest.mark.parametrize(
        "wavelength_range",
        [
            (1e-12, 1e-12),
            (1e-20, 1e-20),
            (float.fromhex("0x0.0000000000001p-1022"), 0.1),
            (math.nextafter(0.001, 0), 0.1),
            (0.1, math.nextafter(1.0, math.inf)),
            (0.0, 0.1),
            (-0.1, 0.1),
            (math.nan, 0.1),
            (0.1, math.nan),
            (math.inf, math.inf),
            (0.1, math.inf),
            (0.2, 0.1),
        ],
    )
    def test_invalid_wavelength_fails_pydantic_at_initialization(self, wavelength_range):
        with pytest.raises(ValueError) as exc_info:
            A.WaterRefraction(wavelength_range=wavelength_range, p=1.0)

        assert isinstance(exc_info.value.__cause__, ValidationError)

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    @pytest.mark.parametrize(
        ("shape", "map_resolution", "use_compose"),
        [
            ((16, 17, 3), 1.0, False),
            ((16, 17, 3), 1.0, True),
            ((16, 17, 3), 0.25, True),
            ((2, 257, 3), 1.0, True),
            ((2, 32766, 3), 1.0, True),
        ],
    )
    @pytest.mark.parametrize("wavelength", [0.001, 0.1, 1.0])
    def test_supported_wavelength_matches_sine_reference(
        self,
        dtype,
        shape,
        map_resolution,
        wavelength,
        use_compose,
        monkeypatch,
    ):
        image = _make_image(shape=shape, dtype=dtype)
        transform = A.WaterRefraction(
            amplitude_range=(0.05, 0.05),
            wavelength_range=(wavelength, wavelength),
            num_waves_range=(1, 1),
            map_resolution_range=(map_resolution, map_resolution),
            border_mode=cv2.BORDER_CONSTANT,
            p=1.0,
        )
        if use_compose:
            transform = A.Compose([transform], strict=True)
        transform.set_random_seed(137)

        def reference_sine(values):
            assert np.isfinite(values).all()
            return np.fromiter(map(math.sin, values), dtype=values.dtype)

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            actual = transform(image=image)["image"]
            monkeypatch.setattr(nk, "sin", reference_sine)
            transform.set_random_seed(137)
            expected = transform(image=image)["image"]

        assert np.isfinite(actual).all()
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1 if dtype == np.uint8 else 2e-6)

    def test_deforms_image(self):
        img = _make_image(seed=50)
        aug = A.WaterRefraction(amplitude_range=(0.03, 0.05), p=1.0)
        result = aug(image=img)["image"]
        assert not np.array_equal(result, img)

    def test_deforms_mask(self):
        img = _make_image(seed=51)
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[30:70, 30:70] = 1

        aug = A.WaterRefraction(amplitude_range=(0.03, 0.05), p=1.0)
        result = aug(image=img, mask=mask)
        assert not np.array_equal(result["mask"], mask), "Mask should be deformed"

    def test_tiny_amplitude_nearly_identity(self):
        img = _make_image(seed=52)
        aug = A.Compose(
            [A.WaterRefraction(amplitude_range=(0.0001, 0.0001), wavelength_range=(0.5, 0.5), p=1.0)],
            seed=137,
        )
        result = aug(image=img)["image"]
        diff = np.abs(result.astype(float) - img.astype(float)).mean()
        assert diff < 2, f"Tiny amplitude should barely change image, got diff={diff:.2f}"

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_dtype_preserved(self, dtype):
        img = _make_image(dtype=dtype, seed=53)
        aug = A.WaterRefraction(p=1.0)
        result = aug(image=img)["image"]
        assert result.dtype == dtype

    def test_shape_preserved(self):
        for shape in [(100, 100, 3), (80, 120, 3), (50, 50, 1)]:
            img = _make_image(shape=shape, seed=54)
            aug = A.WaterRefraction(p=1.0)
            result = aug(image=img)["image"]
            assert result.shape == shape

    def test_more_waves_more_complex(self):
        img = _make_image(shape=(100, 100, 3), seed=137)
        aug_few = A.Compose(
            [A.WaterRefraction(amplitude_range=(0.03, 0.03), num_waves_range=(1, 1), p=1.0)],
            seed=137,
        )
        aug_many = A.Compose(
            [A.WaterRefraction(amplitude_range=(0.03, 0.03), num_waves_range=(10, 10), p=1.0)],
            seed=137,
        )
        few = aug_few(image=img)["image"]
        many = aug_many(image=img)["image"]
        assert not np.array_equal(few, many)

    def test_bboxes_supported(self):
        img = _make_image(seed=55)
        bboxes = np.array([[20, 20, 80, 80]], dtype=np.float32)
        aug = A.Compose(
            [A.WaterRefraction(amplitude_range=(0.01, 0.02), p=1.0)],
            bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
            seed=137,
            strict=False,
        )
        result = aug(image=img, bboxes=bboxes, labels=[1])
        assert "bboxes" in result
        bboxes_out = result["bboxes"]
        assert isinstance(bboxes_out, (list, tuple, np.ndarray))
        assert len(bboxes_out) == len(bboxes)


# ===========================================================================
# AtmosphericFog
# ===========================================================================


class TestAtmosphericFog:
    def test_zero_density_is_identity(self):
        img = _make_image(seed=60)
        depth = np.linspace(1.0, 0.0, 100, dtype=np.float32)[:, np.newaxis]
        depth = np.broadcast_to(depth, (100, 100)).copy()
        result = fpixel.apply_atmospheric_fog(img, density=0.0, fog_color=(200.0, 200.0, 200.0), depth_map=depth)
        np.testing.assert_array_equal(result, img)

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_matches_numpy_exponential_reference(self, dtype: type[np.generic]) -> None:
        img = _make_image(shape=(24, 32, 3), dtype=dtype, seed=137)
        depth = np.random.default_rng(138).random((24, 32), dtype=np.float32)
        density = 1.7
        fog_color = (200.0, 210.0, 220.0) if dtype == np.uint8 else (0.7, 0.8, 0.9)
        transmission = np.exp(-density * depth).astype(np.float32)[..., np.newaxis]
        fog_array = np.asarray(fog_color, dtype=np.float32).reshape(1, 1, -1)
        expected = clip(
            img.astype(np.float32) * transmission + fog_array * (1.0 - transmission),
            img.dtype,
        )

        result = fpixel.apply_atmospheric_fog(img, density, fog_color, depth)

        tolerance = 1 if dtype == np.uint8 else 1e-6
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=tolerance)

    def test_linear_mode_top_foggier(self):
        img = np.full((200, 200, 3), 50, dtype=np.uint8)
        aug = A.Compose(
            [A.AtmosphericFog(density_range=(3.0, 3.0), fog_color=(255, 255, 255), depth_mode="linear", p=1.0)],
            seed=137,
        )
        result = aug(image=img)["image"]
        top_brightness = float(result[:30, :].mean())
        bottom_brightness = float(result[170:, :].mean())
        assert top_brightness > bottom_brightness, (
            f"Top ({top_brightness:.0f}) should be foggier (brighter with white fog) "
            f"than bottom ({bottom_brightness:.0f})"
        )

    def test_radial_mode_edges_foggier(self):
        img = np.full((200, 200, 3), 50, dtype=np.uint8)
        aug = A.Compose(
            [A.AtmosphericFog(density_range=(3.0, 3.0), fog_color=(255, 255, 255), depth_mode="radial", p=1.0)],
            seed=137,
        )
        result = aug(image=img)["image"]
        center_brightness = float(result[90:110, 90:110].mean())
        edge_brightness = float(result[:10, :10].mean())
        assert edge_brightness > center_brightness, "Edges should be foggier in radial mode"

    def test_high_density_washes_out_to_fog_color(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        fog_color = (200, 200, 200)
        aug = A.Compose(
            [A.AtmosphericFog(density_range=(50.0, 50.0), fog_color=fog_color, depth_mode="linear", p=1.0)],
            seed=137,
        )
        result = aug(image=img)["image"]
        top_region = result[:10, :]
        assert np.abs(top_region.astype(float).mean() - 200) < 10, (
            "Very high density should make distant regions converge to fog color"
        )

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_dtype_preserved(self, dtype):
        img = _make_image(dtype=dtype, seed=61)
        aug = A.AtmosphericFog(p=1.0)
        result = aug(image=img)["image"]
        assert result.dtype == dtype

    def test_single_channel(self):
        img = _make_image(shape=(100, 100, 1), seed=62)
        aug = A.AtmosphericFog(density_range=(1.0, 2.0), fog_color=(200,), p=1.0)
        result = aug(image=img)["image"]
        assert result.shape == (100, 100, 1)
        assert not np.array_equal(result, img)

    @pytest.mark.parametrize("depth_mode", ["linear", "diagonal", "radial"])
    def test_all_depth_modes_produce_different_results(self, depth_mode):
        img = _make_image(seed=63)
        aug = A.AtmosphericFog(density_range=(2.0, 2.0), depth_mode=depth_mode, p=1.0)
        result = aug(image=img)["image"]
        assert not np.array_equal(result, img)

    def test_depth_modes_are_structurally_distinct(self):
        img = _make_image(seed=63)
        modes = {}
        for depth_mode in ["linear", "diagonal", "radial"]:
            aug = A.AtmosphericFog(density_range=(2.0, 2.0), depth_mode=depth_mode, p=1.0)
            modes[depth_mode] = aug(image=img)["image"]

        for depth_mode, result in modes.items():
            assert not np.array_equal(result, img), f"{depth_mode} depth mode did not change the image"

        assert not np.array_equal(
            modes["linear"],
            modes["radial"],
        ), "linear and radial depth modes produced identical outputs"

        h, w = img.shape[:2]
        linear = modes["linear"]
        top = linear[: h // 4].mean()
        bottom = linear[3 * h // 4 :].mean()
        assert top != pytest.approx(bottom), "linear depth should show top/bottom brightness difference"

        radial = modes["radial"]
        center = radial[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean()
        corners = np.concatenate(
            [
                radial[: h // 4, : w // 4].reshape(-1, 3),
                radial[: h // 4, 3 * w // 4 :].reshape(-1, 3),
                radial[3 * h // 4 :, : w // 4].reshape(-1, 3),
                radial[3 * h // 4 :, 3 * w // 4 :].reshape(-1, 3),
            ],
            axis=0,
        ).mean()
        assert center != pytest.approx(corners), "radial depth should show center/corners difference"

    def test_output_clipped(self):
        img = _make_image(seed=64)
        aug = A.AtmosphericFog(density_range=(5.0, 5.0), fog_color=(255, 255, 255), p=1.0)
        result = aug(image=img)["image"]
        assert result.min() >= 0
        assert result.max() <= 255

    def test_fog_color_affects_result(self):
        img = np.full((100, 100, 3), 128, dtype=np.uint8)
        aug_white = A.Compose(
            [A.AtmosphericFog(density_range=(3.0, 3.0), fog_color=(255, 255, 255), p=1.0)],
            seed=137,
        )
        aug_dark = A.Compose(
            [A.AtmosphericFog(density_range=(3.0, 3.0), fog_color=(50, 50, 50), p=1.0)],
            seed=137,
        )
        white_result = aug_white(image=img)["image"]
        dark_result = aug_dark(image=img)["image"]
        assert float(white_result.mean()) > float(dark_result.mean()), (
            "White fog should produce brighter result than dark fog"
        )


# ===========================================================================
# Colorize
# ===========================================================================


def _gradient_grayscale(height: int = 64, width: int = 256, dtype=np.uint8) -> np.ndarray:
    """Horizontal grayscale ramp 0..255 (or 0..1 for float32) with a single channel dim."""
    row = np.linspace(0, 1, width, dtype=np.float32)
    img = np.broadcast_to(row, (height, width)).copy()
    if dtype == np.uint8:
        img = (img * 255).astype(np.uint8)
    else:
        img = img.astype(np.float32)
    return img[..., np.newaxis]


def _fixed(color):
    return (color, color)


class TestColorize:
    @pytest.mark.parametrize("dtype", [np.uint8, np.float32])
    def test_anchor_endpoints_match_when_range_is_fixed(self, dtype):
        img = _gradient_grayscale(dtype=dtype)
        black = (10, 20, 30)
        white = (200, 150, 100)
        aug = A.Compose(
            [A.Colorize(black_range=_fixed(black), white_range=_fixed(white), p=1.0)],
            seed=137,
        )
        out = aug(image=img)["image"]

        assert out.shape == (img.shape[0], img.shape[1], 3)
        assert out.dtype == dtype

        if dtype == np.uint8:
            np.testing.assert_array_equal(out[:, 0], np.broadcast_to(black, (img.shape[0], 3)))
            np.testing.assert_array_equal(out[:, -1], np.broadcast_to(white, (img.shape[0], 3)))
        else:
            np.testing.assert_allclose(
                out[:, 0],
                np.broadcast_to(np.array(black) / 255.0, (img.shape[0], 3)),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                out[:, -1],
                np.broadcast_to(np.array(white) / 255.0, (img.shape[0], 3)),
                atol=1e-6,
            )

    def test_uint8_batch_of_flipped_grayscale_views_matches_pillow(self) -> None:
        from PIL import Image, ImageOps

        rng = np.random.default_rng(137)
        images = rng.integers(0, 256, size=(2, 132, 141, 1), dtype=np.uint8)[:, 1:-1, 2:-2][:, :, ::-1]
        images.flags.writeable = False
        black, white = (19, 37, 83), (231, 193, 141)
        transform = A.Compose([A.Colorize(black_range=_fixed(black), white_range=_fixed(white), p=1.0)])

        result = transform(images=images)["images"]

        expected = np.stack(
            [np.asarray(ImageOps.colorize(Image.fromarray(image[..., 0]), black, white)) for image in images]
        )
        np.testing.assert_array_equal(result, expected, strict=True)

    def test_two_color_ramp_is_monotonic(self):
        img = _gradient_grayscale()
        aug = A.Compose(
            [A.Colorize(black_range=_fixed((0, 0, 255)), white_range=_fixed((255, 255, 0)), p=1.0)],
            seed=137,
        )
        out = aug(image=img)["image"]
        row = out[0].astype(np.int32)
        assert np.all(np.diff(row[:, 0]) >= 0)
        assert np.all(np.diff(row[:, 1]) >= 0)
        assert np.all(np.diff(row[:, 2]) <= 0)

    def test_three_color_ramp_hits_sampled_mid_value(self):
        img = _gradient_grayscale()
        black = (0, 0, 128)
        mid = (128, 0, 128)
        white = (255, 200, 0)
        mid_value = 137
        aug = A.Compose(
            [
                A.Colorize(
                    black_range=_fixed(black),
                    mid_range=_fixed(mid),
                    white_range=_fixed(white),
                    mid_value_range=(mid_value, mid_value),
                    p=1.0,
                ),
            ],
            seed=137,
        )
        out = aug(image=img)["image"]
        np.testing.assert_array_equal(out[:, mid_value], np.broadcast_to(mid, (img.shape[0], 3)))

    def test_output_is_3_channel_from_2d_input(self):
        img = (np.linspace(0, 255, 100 * 100).reshape(100, 100)).astype(np.uint8)
        aug = A.Compose(
            [A.Colorize(black_range=_fixed((0, 0, 0)), white_range=_fixed((255, 0, 0)), p=1.0)],
            seed=137,
        )
        out = aug(image=img)["image"]
        assert out.shape == (100, 100, 3)

    def test_multichannel_input_passes_through_with_warning(self):
        rng = np.random.default_rng(137)
        img = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        aug = A.Colorize(black_range=_fixed((0, 0, 255)), white_range=_fixed((255, 0, 0)), p=1.0)
        with pytest.warns(UserWarning, match="single-channel"):
            out = aug(image=img)["image"]
        np.testing.assert_array_equal(out, img)

    def test_random_anchors_change_with_seed(self):
        img = _gradient_grayscale()
        kwargs = dict(
            black_range=((0, 0, 0), (50, 50, 50)),
            white_range=((200, 200, 200), (255, 255, 255)),
            mid_range=((90, 90, 90), (160, 160, 160)),
            mid_value_range=(80, 180),
            p=1.0,
        )
        out_a = A.Compose([A.Colorize(**kwargs)], seed=137)(image=img)["image"]
        out_b = A.Compose([A.Colorize(**kwargs)], seed=999)(image=img)["image"]
        assert not np.array_equal(out_a, out_b), "different seeds should sample different ramps"

    def test_random_anchors_stay_within_range(self):
        img = _gradient_grayscale(width=256)
        black = ((0, 0, 64), (10, 10, 192))
        white = ((230, 200, 0), (255, 255, 32))
        aug = A.Compose(
            [A.Colorize(black_range=black, white_range=white, p=1.0)],
            seed=137,
        )
        for _ in range(8):
            out = aug(image=img)["image"]
            sampled_black = out[0, 0].astype(int)
            sampled_white = out[0, -1].astype(int)
            for channel in range(3):
                assert black[0][channel] <= sampled_black[channel] <= black[1][channel]
                assert white[0][channel] <= sampled_white[channel] <= white[1][channel]

    @pytest.mark.parametrize("mid_value", [1, 64, 127, 200, 254])
    def test_mid_value_range_accepts_range(self, mid_value):
        A.Colorize(mid_range=_fixed((50, 50, 50)), mid_value_range=(mid_value, mid_value), p=1.0)

    @pytest.mark.parametrize("mid_value_range", [(0, 100), (100, 255), (200, 100), (-1, 50)])
    def test_mid_value_range_invalid_rejected(self, mid_value_range):
        with pytest.raises(Exception):
            A.Colorize(mid_range=_fixed((50, 50, 50)), mid_value_range=mid_value_range, p=1.0)

    @pytest.mark.parametrize(
        "color_range",
        [
            ((-1, 0, 0), (10, 10, 10)),
            ((0, 0, 0), (256, 0, 0)),
            ((100, 100, 100), (50, 50, 50)),
            ((0, 0), (10, 10, 10)),
        ],
    )
    def test_invalid_color_range_rejected(self, color_range):
        with pytest.raises(Exception):
            A.Colorize(black_range=color_range, p=1.0)

    def test_serialization_round_trip(self):
        original = A.Colorize(
            black_range=((0, 0, 0), (32, 32, 32)),
            mid_range=((60, 70, 80), (100, 110, 120)),
            white_range=((200, 210, 220), (255, 255, 255)),
            mid_value_range=(100, 150),
            p=0.7,
        )
        restored = A.from_dict(A.to_dict(original))
        assert restored.black_range == original.black_range
        assert restored.mid_range == original.mid_range
        assert restored.white_range == original.white_range
        assert restored.mid_value_range == original.mid_value_range
        assert restored.p == original.p

    def test_two_color_default_collapses_to_neutral_gray(self):
        # defaults: black_range==(0,0,0), white_range==(255,255,255), no mid -> per-channel identity
        img = _gradient_grayscale()
        aug = A.Compose([A.Colorize(p=1.0)], seed=137)
        out = aug(image=img)["image"]
        gray = img[..., 0]
        for channel in range(3):
            np.testing.assert_array_equal(out[..., channel], gray)

    @pytest.mark.parametrize(
        ("black", "white", "mid", "mid_value"),
        [
            ((0, 0, 255), (255, 255, 0), None, 127),  # 2-color
            ((10, 20, 30), (200, 150, 100), None, 127),
            ((0, 0, 0), (255, 255, 255), (128, 0, 128), 137),  # 3-color
            ((0, 0, 128), (255, 200, 0), (128, 0, 128), 64),  # off-center midpoint
            ((0, 0, 128), (255, 200, 0), (128, 0, 128), 200),
        ],
    )
    def test_matches_pil_imageops_colorize_bit_exact(self, black, white, mid, mid_value):
        """Bit-exact parity with `PIL.ImageOps.colorize` on uint8 grayscale input — proves we
        compute the same transform, just faster.
        """
        from PIL import Image, ImageOps

        img = _gradient_grayscale(height=32, width=256)
        pil_in = Image.fromarray(img[..., 0], mode="L")
        pil_kwargs = {"black": black, "white": white}
        if mid is not None:
            pil_kwargs["mid"] = mid
            pil_kwargs["midpoint"] = mid_value
        pil_out = np.array(ImageOps.colorize(pil_in, **pil_kwargs))

        ours = A.Compose(
            [
                A.Colorize(
                    black_range=(black, black),
                    white_range=(white, white),
                    mid_range=(mid, mid) if mid is not None else None,
                    mid_value_range=(mid_value, mid_value),
                    p=1.0,
                ),
            ],
            seed=137,
        )(image=img)["image"]

        np.testing.assert_array_equal(ours, pil_out)


def _colorize_with_float64_interp(
    img: np.ndarray,
    black: tuple[int, int, int],
    white: tuple[int, int, int],
    mid: tuple[int, int, int] | None,
    mid_value: int,
) -> np.ndarray:
    """Oracle: the previous floating-point colorize, one float64 np.interp per color channel."""
    colors = np.array([black, white] if mid is None else [black, mid, white], dtype=np.float32) / 255.0
    positions = np.array([0.0, 1.0] if mid is None else [0.0, mid_value / 255.0, 1.0], dtype=np.float32)
    out = np.empty((*img.shape[:-1], 3), dtype=np.float32)
    for channel in range(3):
        out[..., channel : channel + 1] = np.interp(img, positions, colors[:, channel])
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("shape", [(37, 29, 1), (3, 16, 16, 1)])
@pytest.mark.parametrize(
    ("mid", "mid_value"),
    [
        (None, 0),
        ((200, 10, 30), 100),
        ((200, 10, 30), 1),
        ((200, 10, 30), 254),
        ((200, 10, 30), 0),
        ((200, 10, 30), 255),
    ],
)
def test_colorize_floating_ramp_matches_the_float64_interp_oracle(
    dtype: type, shape: tuple[int, ...], mid: tuple[int, int, int] | None, mid_value: int
) -> None:
    rng = np.random.default_rng(0)
    # Values below 0 and above 1 check that the end colors are held.
    img = (rng.random(shape) * 1.4 - 0.2).astype(dtype)
    img.flat[:3] = (0.0, 1.0, mid_value / 255.0)
    original = img.copy()
    black, white = (10, 20, 30), (250, 200, 100)

    result = fpixel.colorize(img, black, white, mid, mid_value)

    expected = _colorize_with_float64_interp(img, black, white, mid, mid_value)
    assert result.dtype == dtype
    assert result.shape == (*shape[:-1], 3)
    np.testing.assert_allclose(result.astype(np.float32), expected, rtol=0, atol=1e-6 if dtype == np.float32 else 6e-4)
    np.testing.assert_array_equal(img, original)


def test_colorize_floating_ramp_stays_inside_the_unit_range_at_a_rounding_boundary() -> None:
    img = np.full((4, 4, 1), np.float32(1 / 255), dtype=np.float32)

    result = fpixel.colorize(img, (1, 1, 1), (0, 0, 0), (255, 255, 255), 1)

    assert result.max() <= 1.0
    assert result.min() >= 0.0
    np.testing.assert_array_equal(result, 1.0)
