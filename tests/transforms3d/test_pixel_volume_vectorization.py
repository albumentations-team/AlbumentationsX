import numpy as np
import pytest
import torch

import albumentations as A


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [None, 1, 3, 5])
def test_random_gamma_volumes_match_individual_volumes_and_leave_masks3d_unchanged(
    dtype: np.dtype,
    channels: int | None,
) -> None:
    rng = np.random.default_rng(137)
    shape = (3, 2, 4, 5) + (() if channels is None else (channels,))
    volumes = rng.integers(0, 256, shape, dtype=np.uint8) if dtype == np.uint8 else rng.random(shape, dtype=np.float32)
    masks3d = rng.integers(0, 8, (2, 2, 4, 5), dtype=np.uint8)
    transform = A.Compose([A.RandomGamma(gamma_range=(90, 90), p=1)], strict=True, telemetry=False)

    result = transform(volumes=volumes, masks3d=masks3d)
    expected = np.stack([transform(volume=volume)["volume"] for volume in volumes])

    np.testing.assert_array_equal(result["volumes"], expected)
    np.testing.assert_array_equal(result["masks3d"], masks3d)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("brightness_by_max", [False, True])
@pytest.mark.parametrize("ensure_safe_output", [False, True])
@pytest.mark.parametrize(
    ("channels", "brightness", "contrast"),
    [
        (channels, brightness, contrast)
        for channels in (None, 1, 3, 5)
        for brightness, contrast in ((0.2, -0.3), (-0.2, 0.3), (0.2, 0.0), (-0.2, 0.0))
    ]
    + [(None, 0.0, -1.0), (1, 0.0, -1.0), (3, 0.0, -1.0)],
)
def test_brightness_contrast_volumes_match_individual_volumes(
    dtype: np.dtype,
    channels: int | None,
    brightness_by_max: bool,
    ensure_safe_output: bool,
    brightness: float,
    contrast: float,
) -> None:
    rng = np.random.default_rng(137)
    shape = (3, 2, 4, 5) + (() if channels is None else (channels,))
    volumes = rng.integers(0, 256, shape, dtype=np.uint8) if dtype == np.uint8 else rng.random(shape, dtype=np.float32)
    masks3d = rng.integers(0, 8, (2, 2, 4, 5), dtype=np.uint8)
    transform = A.Compose(
        [
            A.RandomBrightnessContrast(
                brightness_range=(brightness, brightness),
                contrast_range=(contrast, contrast),
                brightness_by_max=brightness_by_max,
                ensure_safe_output=ensure_safe_output,
                p=1,
            ),
        ],
        strict=True,
        telemetry=False,
    )

    result = transform(volumes=volumes, masks3d=masks3d)
    expected = np.stack([transform(volume=volume)["volume"] for volume in volumes])

    if dtype == np.float32:
        np.testing.assert_allclose(result["volumes"], expected, rtol=1e-6, atol=1e-6)
    else:
        np.testing.assert_array_equal(result["volumes"], expected)
    np.testing.assert_array_equal(result["masks3d"], masks3d)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("transform_cls", [A.RandomGamma, A.RandomBrightnessContrast])
def test_pixel_transforms_keep_empty_volume_collections(dtype: np.dtype, transform_cls: type[A.BasicTransform]) -> None:
    volumes = np.empty((0, 2, 4, 5, 1), dtype=dtype)
    masks3d = np.empty((0, 2, 4, 5), dtype=np.uint8)
    result = A.Compose([transform_cls(p=1)], strict=True, telemetry=False)(volumes=volumes, masks3d=masks3d)

    assert result["volumes"].shape == volumes.shape
    assert result["volumes"].dtype == volumes.dtype
    np.testing.assert_array_equal(result["masks3d"], masks3d)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.uint8])
@pytest.mark.parametrize("shape", [(1, 3, 5), (2, 3, 5, 2)])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_invert_mean_clips_skewed_volume_channels(dtype, shape, as_tensor):
    maximum = 255 if dtype == np.uint8 else 1
    volume = np.zeros(shape, dtype=dtype)
    volume[0, 0, 0] = maximum
    if volume.ndim == 4:
        volume[..., 1] = maximum - volume[..., 0]
    original = volume.copy()
    source = volume
    if as_tensor:
        source = torch.from_numpy(volume.reshape(*shape[:3], -1)).movedim(-1, 0)
    result = A.Compose([A.Invert(method="mean", p=1)])(volume=source)["volume"]
    if as_tensor:
        result = result.movedim(0, -1).numpy().reshape(shape)
    expected = (2 * original.mean(axis=(0, 1, 2), dtype=np.float64) - original).clip(0, maximum)
    if dtype == np.uint8:
        expected = np.rint(expected)
    np.testing.assert_allclose(result, expected, atol=0 if dtype == np.uint8 else np.finfo(dtype).eps)
    np.testing.assert_array_equal(volume, original)
    assert result.dtype == dtype


def test_invert_mean_distinguishes_depth_from_batch():
    images = np.array([[[[0.125], [0.375]]], [[[0.625], [0.875]]]], dtype=np.float32)
    pipeline = A.Compose([A.Invert(method="mean", p=1)])
    np.testing.assert_array_equal(pipeline(images=images)["images"], images[:, :, ::-1])
    inverted = pipeline(volume=images)["volume"]
    np.testing.assert_array_equal(inverted, images[::-1, :, ::-1])
    np.testing.assert_array_equal(pipeline(volume=inverted)["volume"], images)
    volumes = np.stack([images, images / 2])
    np.testing.assert_array_equal(pipeline(volumes=volumes)["volumes"], volumes[:, ::-1, :, ::-1])


def test_invert_mean_rounds_uint8_halfway_values():
    image = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    result = A.Compose([A.Invert(method="mean", p=1)])(image=image)
    np.testing.assert_array_equal(result["image"], [[2, 0], [0, 0]])


def test_invert_rejects_invalid_method():
    with pytest.raises(ValueError, match="method"):
        A.Invert(method="other")


def test_invert_img_subclass_apply_runs_on_each_volume_and_image_batch():
    class CustomInvert(A.InvertImg):
        def apply(self, img, **params):
            return img + 1

    pipeline = A.Compose([CustomInvert(p=1)])
    volume = np.arange(30, dtype=np.uint8).reshape(2, 3, 5, 1)
    np.testing.assert_array_equal(pipeline(images=volume)["images"], volume + 1)
    np.testing.assert_array_equal(pipeline(volume=volume)["volume"], volume + 1)
    np.testing.assert_array_equal(pipeline(volumes=volume[None])["volumes"], volume[None] + 1)
