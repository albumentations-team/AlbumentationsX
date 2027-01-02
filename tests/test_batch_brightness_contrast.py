"""Behavior and CUDA contracts for batch brightness and contrast."""

from __future__ import annotations

import gc
import json
import sys
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import fields
from functools import lru_cache
from itertools import count
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.autograd import forward_ad

import albumentations as A
from albumentations import batch
from albumentations.augmentations.pixel import _functional_torchvision as torchvision_functional
from albumentations.batch import (
    BrightnessContrastPlan,
    _sampling,
    apply_brightness_contrast,
    brightness_contrast,
    sample_brightness_contrast,
)
from albumentations.batch import _brightness_contrast_indices as indices
from tests.helpers.tensor_memory import measure_peak_tensor_bytes, replay_cuda_allocations, volume_cuda_allocations

CPU = torch.device("cpu")


def _plan(brightness: list[float], contrast: list[float]) -> BrightnessContrastPlan:
    return BrightnessContrastPlan(torch.tensor(brightness), torch.tensor(contrast))


def _draw(batch_size: int, **arguments: Any) -> BrightnessContrastPlan:
    keyword: dict[str, Any] = {"p": 1.0} | arguments
    return sample_brightness_contrast(
        batch_size=batch_size,
        device=CPU,
        generator=torch.Generator().manual_seed(137),
        **keyword,
    )


def test_neutral_factors_leave_the_batch_unchanged() -> None:
    for dtype in (torch.uint8, torch.float16, torch.float32):
        values = (torch.rand(3, 3, 8, 8) * 0.9).mul(255 if dtype is torch.uint8 else 1).to(dtype)
        assert torch.equal(apply_brightness_contrast(values, _plan([1.0] * 3, [1.0] * 3)), values)


def test_brightness_scales_each_sample_and_clips() -> None:
    values = torch.full((3, 1, 2, 2), 100, dtype=torch.uint8)
    result = apply_brightness_contrast(values, _plan([0.5, 1.0, 3.0], [1.0] * 3))
    assert result[:, 0, 0, 0].tolist() == [50, 100, 255]


def test_zero_contrast_collapses_each_sample_to_its_own_mean() -> None:
    values = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]]], [[[0.2, 0.2], [0.4, 0.4]]]])
    result = apply_brightness_contrast(values, _plan([1.0, 1.0], [0.0, 0.0]))
    assert torch.allclose(result[0], torch.full((1, 2, 2), 0.5))
    assert torch.allclose(result[1], torch.full((1, 2, 2), 0.3))


def test_rgb_contrast_uses_the_bt601_luminance_mean() -> None:
    values = torch.zeros(1, 3, 2, 2)
    values[0, 1] = 1.0
    result = apply_brightness_contrast(values, _plan([1.0], [0.0]))
    assert torch.allclose(result, torch.full_like(values, 0.587))


@pytest.mark.parametrize("shape", [(5, 3, 9, 7), (4, 1, 6, 6), (3, 2, 5, 5), (4, 8, 8)])
def test_every_sample_matches_a_per_sample_reference(shape: tuple[int, ...]) -> None:
    values = torch.rand(shape)
    plan = _draw(shape[0], brightness_range=(-0.5, 0.5), contrast_range=(-0.9, 0.9))
    result = apply_brightness_contrast(values, plan)
    for row in range(shape[0]):
        sample = values[row] if values.ndim == 4 else values[row : row + 1]
        weights = (
            torch.tensor([0.299, 0.587, 0.114])
            if sample.size(0) == 3
            else torch.full((sample.size(0),), 1 / sample.size(0))
        )
        mean = (sample.mean(dim=(-2, -1)) * weights).sum()
        contrast, brightness = plan.contrast[row], plan.brightness[row]
        expected = ((sample * contrast + mean * (1 - contrast)).clamp(0, 1) * brightness).clamp(0, 1)
        assert torch.allclose(result[row].reshape(expected.shape), expected, atol=1e-6)


def test_float32_matches_the_single_image_albumentations_functional() -> None:
    image = np.random.default_rng(0).random((16, 12, 3), dtype=np.float32)
    expected = torchvision_functional.apply_brightness_contrast_torchvision(
        image,
        brightness_factor=1.2,
        contrast_factor=0.7,
        brightness_first=False,
    )
    values = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).contiguous()
    result = apply_brightness_contrast(values, _plan([1.2], [0.7]))[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(result, expected, atol=1e-5)


def test_the_input_is_not_modified_and_empty_batches_pass_through() -> None:
    values = torch.rand(3, 3, 4, 4)
    original = values.clone()
    apply_brightness_contrast(values, _draw(3))
    assert torch.equal(values, original)
    assert apply_brightness_contrast(torch.zeros(0, 3, 4, 4), _plan([], [])).shape == (0, 3, 4, 4)


def test_float16_and_uint8_keep_their_dtype_and_range() -> None:
    plan = _draw(4, brightness_range=(-1.0, 1.0), contrast_range=(-1.0, 1.0))
    half = apply_brightness_contrast((torch.rand(4, 3, 6, 6)).half(), plan)
    assert half.dtype is torch.float16
    assert 0 <= half.min().item() <= half.max().item() <= 1
    raw = apply_brightness_contrast(torch.randint(0, 256, (4, 3, 6, 6), dtype=torch.uint8), plan)
    assert raw.dtype is torch.uint8


def test_sampling_is_reproducible_and_probability_extremes_select_all_or_none() -> None:
    assert torch.equal(_draw(6, p=0.5).brightness, _draw(6, p=0.5).brightness)
    none = _draw(8, p=0.0)
    assert bool((none.brightness == 1).all()) and bool((none.contrast == 1).all())
    every = _draw(500, brightness_range=(-0.3, 0.3), contrast_range=(-0.1, 0.1))
    assert 0.7 <= every.brightness.min().item() <= every.brightness.max().item() <= 1.3
    assert 0.9 <= every.contrast.min().item() <= every.contrast.max().item() <= 1.1


@pytest.mark.parametrize(
    "arguments",
    [
        {"brightness_range": (-1.5, 0.2)},
        {"contrast_range": (0.3, 0.1)},
        {"contrast_range": (0.0, float("inf"))},
        {"brightness_range": (1e39, 1e39)},
        {"contrast_range": (-1.0, 3.4e38 * 1.5)},
        {"brightness_range": (float("nan"), 0.5)},
        {"p": 1.5},
        {"batch_size": 0},
    ],
)
def test_sampling_rejects_invalid_arguments(arguments: dict[str, Any]) -> None:
    keyword: dict[str, Any] = {"batch_size": 2, "device": CPU, "generator": torch.Generator()} | arguments
    with pytest.raises(ValueError, match="Brightness and contrast"):
        sample_brightness_contrast(**keyword)


@pytest.mark.parametrize(
    "values",
    [
        torch.zeros(2, 3, 4, 4, dtype=torch.float64),
        torch.zeros(2, 4),
        torch.zeros(3, 3, 4, 4),
        torch.zeros(2, 1, 3, 4, 4, 4),
    ],
)
def test_apply_rejects_unsupported_inputs(values: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="Brightness and contrast"):
        apply_brightness_contrast(values, _plan([1.0, 1.0], [1.0, 1.0]))


def test_cpu_batches_never_reach_the_cuda_kernel() -> None:
    with patch.object(brightness_contrast, "_cuda_module") as module:
        apply_brightness_contrast(torch.rand(2, 3, 4, 4), _draw(2))
    module.assert_not_called()


@pytest.fixture(scope="module")
def triton_cuda() -> None:
    if (
        sys.platform != "linux"
        or not torch.cuda.is_available()
        or torch.version.cuda is None
        or torch.cuda.get_device_capability() < (8, 0)
    ):
        pytest.skip("Requires Linux and a CUDA GPU with compute capability 8.0 or higher.")
    pytest.importorskip("triton")


def _cuda_plan(batch_size: int) -> BrightnessContrastPlan:
    return sample_brightness_contrast(
        batch_size=batch_size,
        device=torch.device("cuda"),
        generator=torch.Generator(device="cuda").manual_seed(137),
        brightness_range=(-0.6, 0.8),
        contrast_range=(-0.9, 0.9),
        p=0.8,
    )


def _unfused(values: torch.Tensor, plan: BrightnessContrastPlan) -> torch.Tensor:
    with patch.object(brightness_contrast, "_blend_with_cuda", return_value=None):
        return apply_brightness_contrast(values, plan)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 3, 5, 7), (7, 1, 33, 31), (16, 3, 64, 64), (4, 5, 9, 9), (3, 40, 50)])
def test_cuda_matches_the_unfused_path(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    values = torch.rand(shape, device="cuda")
    values = (values * 255).to(dtype) if dtype is torch.uint8 else values.to(dtype)
    plan = _cuda_plan(shape[0])
    cuda = pytest.importorskip("albumentations.batch._brightness_contrast_cuda")
    with patch.object(cuda, "brightness_contrast", wraps=cuda.brightness_contrast) as fused:
        actual = apply_brightness_contrast(values, plan)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(values, plan))


@pytest.mark.usefixtures("triton_cuda")
def test_cuda_allocates_only_the_result_and_small_statistics() -> None:
    """The fused path must not widen the batch to compute the per-sample means."""
    values = torch.randint(0, 255, (16, 3, 128, 128), device="cuda", dtype=torch.uint8)
    plan = _cuda_plan(16)
    apply_brightness_contrast(values, plan)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = apply_brightness_contrast(values, plan)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= result.numel() * result.element_size() + 65536


@pytest.mark.usefixtures("triton_cuda")
def test_cuda_falls_back_on_compilation_failure_and_for_strided_inputs() -> None:
    values = torch.randint(0, 255, (4, 3, 8, 16), device="cuda", dtype=torch.uint8)
    plan = _cuda_plan(4)
    cuda = pytest.importorskip("albumentations.batch._brightness_contrast_cuda")
    error = cuda.COMPILATION_ERRORS[0](None, None, "Unable to compile")
    with patch.object(cuda, "brightness_contrast", side_effect=error) as fused:
        actual = apply_brightness_contrast(values[..., ::2], plan)
    fused.assert_not_called()
    assert torch.equal(actual, _unfused(values[..., ::2], plan))
    with patch.object(cuda, "brightness_contrast", side_effect=error) as fused:
        actual = apply_brightness_contrast(values, plan)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(values, plan))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(3, 3, 5, 7), (4, 1, 70, 90), (2, 5, 33, 31), (3, 40, 50)])
def test_cuda_channel_means_match_torch(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    values = torch.rand(shape, device="cuda")
    values = (values * 255).to(dtype) if dtype is torch.uint8 else values.to(dtype)
    cuda = pytest.importorskip("albumentations.batch._brightness_contrast_cuda")
    expected = values.mean(dim=(-2, -1), dtype=torch.float32).reshape(shape[0], -1)
    torch.testing.assert_close(cuda.channel_means(values), expected, atol=1e-4, rtol=1e-5)


_DEVICES = [
    CPU,
    pytest.param(torch.device("cuda:0"), marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
]
_FLOATS = [torch.float16, torch.float32]


def _volume_plan(device: torch.device, brightness: list[float], contrast: list[float]) -> BrightnessContrastPlan:
    return BrightnessContrastPlan(
        torch.tensor(brightness, device=device, dtype=torch.float32),
        torch.tensor(contrast, device=device, dtype=torch.float32),
    )


def _tolerance(dtype: torch.dtype) -> float:
    return 2**-10 if dtype == torch.float16 else 1e-5


def _compose_reference(values: torch.Tensor, plan: BrightnessContrastPlan) -> torch.Tensor:
    """Run one independent CPU transform per volume on the actual stored intensities."""
    volumes = []
    for volume, brightness, contrast in zip(
        values.cpu().float(),
        plan.brightness.tolist(),
        plan.contrast.tolist(),
        strict=True,
    ):
        transform = A.Compose(
            [
                A.RandomBrightnessContrast(
                    brightness_range=(brightness - 1, brightness - 1),
                    contrast_range=(contrast - 1, contrast - 1),
                    p=1,
                ),
            ],
            strict=True,
            telemetry=False,
        )
        slices = volume.permute(1, 2, 3, 0).contiguous().numpy()
        expected = transform(volumes=slices[None])["volumes"][0]
        if slices.shape[-1] in (1, 3):
            images = np.stack([transform(image=image)["image"] for image in slices])
            np.testing.assert_allclose(expected, images, atol=1e-5, rtol=0)
        volumes.append(torch.from_numpy(expected).permute(3, 0, 1, 2))
    return torch.stack(volumes).to(values)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _FLOATS)
def test_volume_slice_means_and_both_clips(device: torch.device, dtype: torch.dtype) -> None:
    values = torch.tensor([[0.2, 0.2, 0.8, 0.8], [0, 1, 0.25, 0.75], [0.25, 0.75, 0, 1]], device=device, dtype=dtype)
    values = values.view(3, 1, 2, 1, 2)
    plan = _volume_plan(device, [1.0, 0.5, 2.0], [0.0, 2.0, 1.0])
    result = apply_brightness_contrast(values, plan)
    expected = values.new_tensor([[0.2, 0.2, 0.8, 0.8], [0, 0.5, 0, 0.5], [0.5, 1, 0, 1]]).view_as(values)
    assert torch.equal(result, expected)
    torch.testing.assert_close(result, _compose_reference(values, plan), atol=_tolerance(dtype), rtol=0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("channels", [3, 5])
def test_volume_channel_weights(device: torch.device, channels: int) -> None:
    values = torch.eye(channels, device=device).view(1, channels, channels, 1, 1)
    expected = values.new_tensor([0.299, 0.587, 0.114] if channels == 3 else [0.2] * channels)
    result = apply_brightness_contrast(values, _volume_plan(device, [1.0], [0.0]))
    torch.testing.assert_close(result, expected.view(1, 1, channels, 1, 1).expand_as(values), rtol=0, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.parametrize(
    "shape", [(2, 1, 3, 4, 4), (2, 3, 5, 7, 11), (2, 2, 1, 1, 1), (2, 4, 1, 7, 3), (2, 5, 1, 2, 3), (2, 17, 2, 3, 5)]
)
def test_volume_matches_compose(device: torch.device, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    values = torch.rand(shape, generator=torch.Generator().manual_seed(137)).to(device, dtype)
    plan = _volume_plan(device, [0.75, 1.5], [1.25, 0.5])
    result = apply_brightness_contrast(values, plan)
    expected = _compose_reference(values, plan)
    tolerance = _tolerance(dtype)
    torch.testing.assert_close(result, expected, atol=tolerance, rtol=0)
    assert bool(((result >= 0) & (result <= 1)).all())
    axes = (1, 3, 4)
    torch.testing.assert_close(result.float().mean(axes), expected.float().mean(axes), atol=tolerance, rtol=0)
    if shape[2] == 1:
        images = apply_brightness_contrast(values.squeeze(2), plan)
        torch.testing.assert_close(result.squeeze(2), images, atol=tolerance, rtol=0)
    else:
        reversed_plan = BrightnessContrastPlan(plan.brightness.flip(0), plan.contrast.flip(0))
        repeated = values.flip(0)[:, :, [1, 0, 1]]
        actual = apply_brightness_contrast(repeated, reversed_plan)
        torch.testing.assert_close(actual, expected.flip(0)[:, :, [1, 0, 1]], atol=tolerance, rtol=0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.parametrize("layout", ["width", "channels_last", "broadcast"])
def test_volume_strides_and_replay(device: torch.device, dtype: torch.dtype, layout: str) -> None:
    backing = torch.linspace(0, 1, 2 * 3 * 5 * 7 * 22, device=device).reshape(2, 3, 5, 7, 22).to(dtype)
    values = backing[..., 1::2]
    if layout == "channels_last":
        values = values.contiguous(memory_format=torch.channels_last_3d)
    elif layout == "broadcast":
        values = values[:, :1].expand_as(values)
    plan = _volume_plan(device, [0.75, 1.5], [1.25, 0.5])
    originals = [tensor.clone() for tensor in (values, backing, plan.brightness, plan.contrast)]
    result = apply_brightness_contrast(values, plan)
    expected = _compose_reference(values, plan)
    torch.testing.assert_close(result, expected, atol=_tolerance(dtype), rtol=0)
    repeated = apply_brightness_contrast(values, plan)
    assert torch.equal(result, repeated)
    result.fill_(0)
    torch.testing.assert_close(repeated, expected, atol=_tolerance(dtype), rtol=0)
    for tensor, original in zip((values, backing, plan.brightness, plan.contrast), originals, strict=True):
        assert torch.equal(tensor, original)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("axis", range(5))
def test_volume_empty_axes(device: torch.device, axis: int) -> None:
    shape = [2, 3, 5, 7, 11]
    shape[axis] = 0
    values = torch.empty(shape, device=device)
    plan = _volume_plan(device, [1.0] * shape[0], [1.0] * shape[0])
    result = apply_brightness_contrast(values, plan)
    assert result is not values
    torch.testing.assert_close(result, values)


@pytest.mark.parametrize("device", _DEVICES)
def test_image_plan_conversion_is_not_implicit_for_volumes(device: torch.device) -> None:
    # Image plans historically accept conversion. A volume plan must be ready for replay on its device.
    plan = BrightnessContrastPlan(torch.tensor([0.5], dtype=torch.float64), torch.ones(1))
    image = torch.full((1, 1, 3, 5), 0.8, device=device)
    torch.testing.assert_close(apply_brightness_contrast(image, plan), image * 0.5)
    with pytest.raises(ValueError, match="float32"):
        apply_brightness_contrast(image.unsqueeze(2), plan)
    if device.type == "cuda":
        with pytest.raises(ValueError, match="same"):
            apply_brightness_contrast(image.unsqueeze(2), _plan([0.5], [1.0]))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16, torch.float64])
def test_volume_rejects_unsupported_dtype(dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match="Brightness and contrast"):
        apply_brightness_contrast(torch.zeros(2, 3, 4, 5, 6, dtype=dtype), _draw(2))


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("field", ["brightness", "contrast"])
@pytest.mark.parametrize(
    "bad",
    [torch.ones(1), torch.ones(2, 3), torch.ones(2).half(), torch.ones(2, device="meta"), torch.ones(2).to_sparse()],
)
def test_volume_validates_both_fields_before_returning(empty: bool, field: str, bad: torch.Tensor) -> None:
    plan = BrightnessContrastPlan(**({"brightness": torch.ones(2), "contrast": torch.ones(2)} | {field: bad}))
    with pytest.raises(ValueError, match="Brightness and contrast"):
        apply_brightness_contrast(torch.empty(2, 1, 3, 4, 0 if empty else 4), plan)


def test_volume_rejects_sparse_or_unsupported_device() -> None:
    for values in (torch.zeros(2, 1, 3, 4, 5).to_sparse(), torch.empty(2, 1, 3, 4, 5, device="meta")):
        with pytest.raises(ValueError, match="Brightness and contrast"):
            apply_brightness_contrast(values, _draw(2))


def _generator(device: torch.device) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(137)


def _global_states(device: torch.device) -> list[torch.Tensor]:
    return [torch.get_rng_state()] + ([torch.cuda.get_rng_state(device)] if device.type == "cuda" else [])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "arguments",
    [
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": True},
        {"batch_size": 1.5},
        {"brightness_range": (0.1,)},
        {"contrast_range": None},
        {"contrast_range": (0.4, 0.1)},
        {"brightness_range": (float("nan"), 0.2)},
        {"contrast_range": (0.0, float("inf"))},
        {"brightness_range": (-1.1, 0.0)},
        {"contrast_range": (-1.0, 4e38)},
        {"brightness_range": (torch.ones(1), 1.0)},
        {"contrast_range": ("0", "1")},
        {"p": torch.tensor([0.5])},
        {"p": np.array([0.5])},
        {"p": float("nan")},
        {"p": -0.1},
        {"p": 1.1},
        {"generator": None},
        {"generator": 137},
        {"device": "meta"},
    ],
)
def test_sampling_rejection_preserves_state(device: torch.device, arguments: dict[str, Any]) -> None:
    _check_rejection(device, arguments)


@pytest.mark.parametrize("device", _DEVICES)
def test_sampling_rejects_device_mismatch(device: torch.device) -> None:
    _check_rejection(device, {"device": "cpu" if device.type == "cuda" else "cuda:0"})


@pytest.mark.parametrize("index", [1, 256])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_sampling_rejects_wrong_index_before_draw(index: int) -> None:
    _check_rejection(torch.device("cuda:0"), {"device": f"cuda:{index}"})


def _check_rejection(device: torch.device, arguments: dict[str, Any]) -> None:
    generator, control = _generator(device), _generator(device)
    states = _global_states(device)
    kwargs: dict[str, Any] = {"batch_size": 8, "device": device, "generator": generator} | arguments
    with pytest.raises(TypeError if "generator" in arguments else ValueError, match="Brightness and contrast"):
        sample_brightness_contrast(**kwargs)
    assert torch.equal(generator.get_state(), control.get_state())
    actual = sample_brightness_contrast(batch_size=8, device=device, generator=generator)
    expected = sample_brightness_contrast(batch_size=8, device=device, generator=control)
    assert torch.equal(actual.brightness, expected.brightness)
    assert torch.equal(actual.contrast, expected.contrast)
    assert torch.equal(
        torch.rand(8, device=device, generator=generator), torch.rand(8, device=device, generator=control)
    )
    assert torch.equal(generator.get_state(), control.get_state())
    assert all(torch.equal(a, b) for a, b in zip(states, _global_states(device), strict=True))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("contrast", [(-0.37, 0.45), (-0.37, 0.46), (-0.38, 0.45)])
def test_sampling_independent_factors_and_rounding(device: torch.device, contrast: tuple[float, float]) -> None:
    generator, control = _generator(device), _generator(device)
    brightness = (-0.37, 0.45)
    for size in (1, 17, 1025):
        draws = torch.rand((3, size), generator=control, device=device, dtype=torch.float32)
        plan = sample_brightness_contrast(
            batch_size=size, device=device, generator=generator, brightness_range=brightness, contrast_range=contrast
        )
        for factors, row, (low, high) in zip(
            (plan.brightness, plan.contrast), draws[:2], (brightness, contrast), strict=True
        ):
            expected = (row * (high - low)).add_(1 + low).masked_fill_(draws[2] >= 0.5, 1)
            assert torch.equal(factors, expected)
        # Each field must own its storage, including for odd batch sizes.
        assert plan.brightness.untyped_storage().data_ptr() != plan.contrast.untyped_storage().data_ptr()
        assert torch.equal(generator.get_state(), control.get_state())


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_sampling_draw_order_and_depth_replay(device: torch.device, p: float) -> None:
    generator, control = _generator(device), _generator(device)
    states = _global_states(device)
    draws = torch.rand((3, 8), generator=control, device=device, dtype=torch.float32)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        plan = sample_brightness_contrast(batch_size=8, device=device, generator=generator, p=p)
    finally:
        torch.set_default_dtype(dtype)
    for factors, row in zip((plan.brightness, plan.contrast), draws[:2], strict=True):
        assert factors.dtype == torch.float32
        assert torch.equal(factors, torch.where(draws[2] < p, 0.8 + 0.4 * row, 1.0))
    for depth in (2, 5):
        values = torch.linspace(0, 1, 8 * depth * 4, device=device).view(8, 1, depth, 2, 2)
        result = apply_brightness_contrast(values, plan)
        assert torch.equal(result, apply_brightness_contrast(values, plan))
        torch.testing.assert_close(result, _compose_reference(values, plan), rtol=0, atol=1e-5)
        assert torch.equal(result[draws[2] >= p], values[draws[2] >= p])
    assert torch.equal(generator.get_state(), control.get_state())
    assert all(torch.equal(a, b) for a, b in zip(states, _global_states(device), strict=True))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("adjustment", [-1.0, 0.0, 1.0])
def test_sampling_fixed_boundaries(device: torch.device, adjustment: float) -> None:
    bounds = (adjustment, adjustment)
    plan = sample_brightness_contrast(
        batch_size=2,
        device=device,
        generator=_generator(device),
        brightness_range=bounds,
        contrast_range=bounds,
        p=1.0,
    )
    expected = torch.full((2,), 1 + adjustment, device=device)
    assert torch.equal(plan.brightness, expected)
    assert torch.equal(plan.contrast, expected)


@pytest.fixture(scope="module", params=[0.0, 0.5, 1.0])
def calibration(request: pytest.FixtureRequest) -> tuple[float, torch.Tensor]:
    """Observe the seeded CPU distribution without relying on its RNG implementation."""
    probability = float(request.param)
    transform = A.Compose(
        [A.RandomBrightnessContrast(brightness_range=(0.05, 0.2), contrast_range=(-0.2, 0.2), p=probability)],
        seed=137,
        strict=True,
        telemetry=False,
    )
    strip = np.array([0.0, 0.25, 0.75, 1.0], dtype=np.float32).reshape(1, 4, 1)
    samples = np.stack([transform(image=strip)["image"] for _ in range(32768)])
    return probability, torch.from_numpy(samples).reshape(-1, 4)


def _effect_columns(strips: torch.Tensor) -> list[torch.Tensor]:
    return [
        2 * (strips[:, 2] - strips[:, 1]),
        strips.mean(1),
        (strips == 0).float().mean(1),
        (strips == 1).float().mean(1),
    ]


def _cdf_distance(left: torch.Tensor, right: torch.Tensor) -> float:
    points = torch.cat((left, right))
    first = torch.searchsorted(left.sort().values, points, right=True) / left.numel()
    second = torch.searchsorted(right.sort().values, points, right=True) / right.numel()
    return float((first - second).abs().max())


def _check_mask(selected: torch.Tensor, probability: float) -> None:
    if probability != 0.5:
        assert bool((selected == bool(probability)).all())
        return
    masks = selected.view(-1, 8).float()
    joint = masks.T @ masks / len(masks)
    torch.testing.assert_close(joint, (torch.ones(8, 8) + torch.eye(8)) / 4, atol=0.04, rtol=0)
    assert bool((masks.amin(1) != masks.amax(1)).any())


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _FLOATS)
def test_sampling_effect_distribution(
    calibration: tuple[float, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    record_property: Any,
) -> None:
    probability, cpu = calibration
    generator = _generator(device)
    plans = [
        sample_brightness_contrast(
            batch_size=8,
            device=device,
            generator=generator,
            brightness_range=(0.05, 0.2),
            contrast_range=(-0.2, 0.2),
            p=probability,
        )
        for _ in range(4096)
    ]
    brightness = torch.cat([plan.brightness for plan in plans])
    contrast = torch.cat([plan.contrast for plan in plans])
    values = torch.tensor([0, 0.25, 0.75, 1], device=device, dtype=dtype).expand(32768, 1, 2, 1, 4)
    result = apply_brightness_contrast(values, BrightnessContrastPlan(brightness, contrast))
    assert torch.equal(result[:, :, 0], result[:, :, 1])
    observed = result[:, 0, 0, 0].float().cpu()
    brightness, contrast = brightness.cpu(), contrast.cpu()
    active = brightness != 1
    _check_mask(active, probability)
    assert torch.equal(contrast[~active], torch.ones_like(contrast[~active]))
    assert torch.equal(observed[~active], values[:, 0, 0, 0].cpu().float()[~active])
    cpu_brightness = cpu[:, 1] + cpu[:, 2]
    cpu_active = cpu_brightness > 1.025
    record_property("selected", int(active.sum()))
    record_property("cpu_selected", int(cpu_active.sum()))
    if probability == 0:
        assert not bool(cpu_active.any())
        return
    first = ((brightness[active] - 1.05) / 0.15 * 4).long().clamp(0, 3)
    second = ((contrast[active] - 0.8) / 0.4 * 4).long().clamp(0, 3)
    bins = torch.bincount(first * 4 + second, minlength=16) / active.sum()
    assert float((bins - 1 / 16).abs().max()) <= 0.02
    cpu_contrast = 2 * (cpu[:, 2] - cpu[:, 1]) / cpu_brightness
    actual = [brightness, contrast, *_effect_columns(observed)]
    expected = [cpu_brightness, cpu_contrast, *_effect_columns(cpu.to(dtype).float())]
    for name, measured, reference in zip(
        ("brightness", "contrast", "gain", "mean", "low", "high"), actual, expected, strict=True
    ):
        distance = _cdf_distance(measured[active], reference[cpu_active])
        record_property(name, distance)
        assert distance <= 0.03, name


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.parametrize("mode", ["active", "identity", "empty", "strided"])
@pytest.mark.parametrize("field", [0, 1, 2], ids=["values", "brightness", "contrast"])
@pytest.mark.parametrize("forward", [False, True])
def test_volume_training_and_storage(
    device: torch.device, dtype: torch.dtype, mode: str, field: int, forward: bool
) -> None:
    values = torch.linspace(0, 1, 48, dtype=dtype, device=device).view(2, 1, 2, 3, 4)
    plan = _volume_plan(device, [0.5, 1.5], [1.25, 0.5])
    if mode == "identity":
        plan = _volume_plan(device, [1.0] * 2, [1.0] * 2)
    elif mode == "empty":
        values = values[..., :0]
    elif mode == "strided":
        values = values[..., ::2]
    inputs = [values, plan.brightness, plan.contrast]
    expected = values.clone() if mode in ("empty", "identity") else _compose_reference(values, plan)
    originals = [(v.clone(), v.stride(), v.untyped_storage().resizable()) for v in inputs]
    source = inputs[field]
    with forward_ad.dual_level():
        if forward:
            inputs[field] = forward_ad.make_dual(source, torch.ones_like(source))
        else:
            inputs[field] = source.requires_grad_()
        replay = BrightnessContrastPlan(inputs[1], inputs[2])
        result = apply_brightness_contrast(inputs[0], replay)
        assert not result.is_inference() and not result.requires_grad and result.grad_fn is None
        assert forward_ad.unpack_dual(result).tangent is None
        model = torch.ones_like(result, requires_grad=True)
        (model * result).sum().backward()
        assert source.grad is None
        torch.testing.assert_close(model.grad, expected, atol=_tolerance(dtype), rtol=0)
        other = apply_brightness_contrast(inputs[0], replay)
        result.fill_(0)
        torch.testing.assert_close(other, expected, atol=_tolerance(dtype), rtol=0)
    for tensor, (original, stride, resizable) in zip(inputs, originals, strict=True):
        assert torch.equal(tensor, original)
        assert tensor.stride() == stride and tensor.untyped_storage().resizable() == resizable


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("rank", [3, 4, 5])
@pytest.mark.parametrize("field", [0, 1, 2])
@pytest.mark.parametrize("dtype", _FLOATS)
def test_volume_and_image_lazy_sign(device: torch.device, rank: int, field: int, dtype: torch.dtype) -> None:
    shape = (1,) * (rank - 1) + (2,)
    values = torch.tensor([0.25, 0.75], device=device, dtype=dtype).view(shape)
    inputs = [values, torch.ones(1, device=device), torch.ones(1, device=device)]
    backing = torch.tensor([-2j], device=device)
    inputs[field] = torch._neg_view(-values) if field == 0 else backing.conj().imag
    assert inputs[field].is_neg()
    result = apply_brightness_contrast(inputs[0], BrightnessContrastPlan(inputs[1], inputs[2]))
    expected = [[0.25, 0.75], [0.5, 1.0], [0.0, 1.0]][field]
    assert torch.equal(result, values.new_tensor(expected).view(shape))
    assert inputs[field].is_neg()
    assert backing.item() == -2j


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("rank", [3, 4])
@pytest.mark.parametrize("field", [0, 1, 2])
def test_volume_and_image_forward_ad(device: torch.device, rank: int, field: int) -> None:
    values = torch.full((2,) + (1,) * (rank - 1), 0.25, device=device)
    tensors = [values, torch.full((2,), 2.0, device=device), torch.ones(2, device=device)]
    with forward_ad.dual_level():
        tensors[field] = forward_ad.make_dual(tensors[field], torch.ones_like(tensors[field]))
        output = apply_brightness_contrast(tensors[0], BrightnessContrastPlan(tensors[1], tensors[2]))
        assert forward_ad.unpack_dual(output).tangent is None
        assert torch.equal(output, torch.full_like(values, 0.5))


@pytest.mark.parametrize("shape", [(4, 256, 256), (4, 3, 65, 67)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_image_cpu_reuses_owned_storage(shape: tuple[int, ...], dtype: torch.dtype, tmp_path: Path) -> None:
    # AX #1079. Repeated image allocations hid the cost of plan validation on small batches.
    data = torch.rand(shape, generator=torch.Generator().manual_seed(137))
    values = data.mul(256).floor().byte() if dtype == torch.uint8 else data.to(dtype)
    original = values.clone()
    plan = _plan([1.0, 0.5, 1.5, 1.2], [1.0, 1.5, 0.5, 0.0])
    means = values.mean(dim=(-2, -1), dtype=torch.float32).view(len(values), -1)
    if means.size(1) == 3:
        centers = (means * torch.tensor([0.299, 0.587, 0.114])).sum(dim=1)
    else:
        centers = means[:, 0]
    broadcast = (len(values),) + (1,) * (values.ndim - 1)
    offsets = centers * (1 - plan.contrast)
    top = 255.0 if dtype == torch.uint8 else 1.0
    adjusted = (values.float() * plan.contrast.view(broadcast) + offsets.view(broadcast)).clamp(0, top)
    if dtype == torch.uint8:
        adjusted = adjusted.floor()
    expected = (adjusted * plan.brightness.view(broadcast)).clamp(0, top).to(dtype)
    apply_brightness_contrast(values, plan)
    gc.collect()
    result, peak = measure_peak_tensor_bytes(lambda: apply_brightness_contrast(values, plan), tmp_path / "images.json")
    assert torch.equal(result, expected)
    # One float32 destination, plus the final cast for the narrower dtypes.
    assert result.nbytes <= peak <= values.numel() * 4 + (0 if dtype == torch.float32 else result.nbytes) + 65536
    result.zero_()
    assert torch.equal(values, original)


@pytest.mark.parametrize("batch_size", [4, 16])
@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.parametrize("layout", ["contiguous", "channels_last", "strided", "negative"])
def test_volume_cpu_memory(batch_size: int, dtype: torch.dtype, layout: str, tmp_path: Path) -> None:
    width = 256 if layout == "strided" else 128
    values = torch.full((batch_size, 3, 8, 128, width), 0.25, dtype=dtype)
    if layout == "channels_last":
        values = values.contiguous(memory_format=torch.channels_last_3d)
    if layout == "strided":
        values = values[..., ::2]
    elif layout == "negative":
        values = torch._neg_view(-values)
    plan = _volume_plan(CPU, [2.0] * batch_size, [0.5] * batch_size)
    apply_brightness_contrast(values, plan)
    # The profiler also reports CUDA frees from unreachable launch spies in earlier tests.
    gc.collect()
    result, peak = measure_peak_tensor_bytes(lambda: apply_brightness_contrast(values, plan), tmp_path / "memory.json")
    budget = 65536 + 128 * batch_size * 3 * 8 + 4 * min(1048576, (values.numel() + 1) // 2)
    assert result.nbytes <= peak <= result.nbytes + budget
    assert torch.equal(result, torch.full_like(values, 0.5))
    del result
    trace = tmp_path / "release.json"
    reference, _ = measure_peak_tensor_bytes(lambda: weakref.ref(apply_brightness_contrast(values, plan)), trace)
    assert reference() is None
    events = json.loads(trace.read_text())["traceEvents"]
    sizes = [e["args"]["Bytes"] for e in events if e.get("name") == "[memory]" and e["args"]["Device Type"] == 0]
    assert sizes and sum(sizes) == 0
    if dtype == torch.float16:
        assert max(sizes) < values.numel() * 4
        scratch = brightness_contrast._volume_scratch(values)
        assert scratch.nbytes in sizes
        assert values.nbytes in sizes
        if values.is_neg():
            tiles = brightness_contrast._volume_tiles(values.shape, scratch.numel())
            for tile in {values[index].nbytes for index in tiles}:
                assert tile in sizes and tile + scratch.nbytes <= 4 * min(1048576, (values.numel() + 1) // 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("rank", [4, 5])
def test_volume_and_image_current_stream_no_sync(rank: int) -> None:
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        values = torch.full((2, 3) + (7,) * (rank - 2), 0.25, device=device)
        plan = _volume_plan(device, [0.5, 2.0], [0.5, 2.0])
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            result = apply_brightness_contrast(values, plan)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    stream.synchronize()
    expected = values.new_tensor([0.125, 0.5]).view(2, *([1] * (rank - 1)))
    torch.testing.assert_close(result, expected.expand_as(values), atol=1e-5, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("target", ["cuda", "cuda:0", torch.device("cuda:0")])
def test_sampling_implicit_cuda_generator(target: Any) -> None:
    generator = torch.Generator(device="cuda").manual_seed(137)
    expected = _cuda_plan(2)
    actual = sample_brightness_contrast(
        batch_size=2,
        device=target,
        generator=generator,
        brightness_range=(-0.6, 0.8),
        contrast_range=(-0.9, 0.9),
        p=0.8,
    )
    assert torch.equal(actual.brightness, expected.brightness)
    assert torch.equal(actual.contrast, expected.contrast)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.parametrize("size", [1023, 1024, 1025])
def test_volume_dispatch_and_retry(device: torch.device, dtype: torch.dtype, size: int) -> None:
    values = torch.linspace(0, 1, 30 * size, device=device).reshape(2, 3, 5, 1, size).to(dtype)
    plan = _volume_plan(device, [0.75, 1.5], [1.25, 0.5])
    original = values.clone()
    with (
        patch.object(brightness_contrast, "_volume_cuda_module", return_value=None),
        patch.object(brightness_contrast, "_apply_volume_portable", side_effect=torch.OutOfMemoryError) as failed,
    ):
        with pytest.raises(torch.OutOfMemoryError):
            apply_brightness_contrast(values, plan)
        failed.assert_called_once()
    with patch.object(brightness_contrast, "_cuda_module") as image_kernel:
        result = apply_brightness_contrast(values, plan)
        image_kernel.assert_not_called()
    assert torch.equal(values, original)
    torch.testing.assert_close(result, _compose_reference(values, plan), rtol=0, atol=_tolerance(dtype))


@pytest.mark.parametrize("shape", [(1, 1, 1, 7, 11), (1, 5, 1, 5, 7), (2, 3, 2, 5, 7)])
def test_volume_split_statistics(shape: tuple[int, ...]) -> None:
    values = torch.rand(shape, generator=_generator(CPU)).half()
    plan = _volume_plan(CPU, [0.75] * len(values), [1.25] * len(values))
    # An artificially small scratch tensor forces partial rows, channels and slice tails.
    with patch.object(brightness_contrast, "_volume_scratch", return_value=torch.empty(5)):
        result = apply_brightness_contrast(values, plan)
    torch.testing.assert_close(result, _compose_reference(values, plan), rtol=0, atol=2**-10)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("negative", [False, True])
def test_volume_split_plane_mean_before_rounding(device: torch.device, negative: bool) -> None:
    # Each dark row contributes less than half an FP32 ulp of the accumulated bright rows.
    rows = torch.ones((1, 1, 1, 1024, 1), device=device, dtype=torch.float16)
    rows[..., 512:, :] = 3 / 2**17
    for bands in (rows, rows.flip(-2)):
        values = bands.expand(-1, -1, -1, -1, 32)
        if negative:
            values = torch._neg_view(-bands).expand_as(values)
        scratch = torch.empty(32, device=device, dtype=torch.float32)
        reference = bands.double().mean(dim=(1, 3, 4))
        means = brightness_contrast._volume_means(values, scratch)
        assert means.dtype == torch.float32
        torch.testing.assert_close(means.double(), reference, rtol=0, atol=1e-5)
        with (
            patch.object(brightness_contrast, "_volume_scratch", return_value=scratch),
            patch.object(brightness_contrast, "_volume_cuda_module", side_effect=AssertionError),
        ):
            result = apply_brightness_contrast(values, _volume_plan(device, [1.0], [0.0]))
        torch.testing.assert_close(result, reference.half().view(1, 1, 1, 1, 1).expand_as(values))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("size", [65535, 65536])
def test_volume_support_preserves_image_grid_limit(size: int) -> None:
    values = torch.full((size, 1, 1), 64, dtype=torch.uint8, device="cuda")
    plan = BrightnessContrastPlan(torch.ones(size, device="cuda"), torch.zeros(size, device="cuda"))
    cuda = pytest.importorskip("albumentations.batch._brightness_contrast_cuda")
    with patch.object(cuda, "brightness_contrast", wraps=cuda.brightness_contrast) as fused:
        result = apply_brightness_contrast(values, plan)
    assert fused.call_count == int(size == 65535)
    assert torch.equal(result, values)


@pytest.mark.parametrize(("channels", "depth", "pixels"), [(1, 1, 1), (3, 5, 77), (5, 2, 1025), (33, 3, 17)])
def test_volume_kernel_indices_on_cpu(channels: int, depth: int, pixels: int) -> None:
    # Run the functions compiled by Triton against the actual strides of dense NumPy arrays.
    batch_size, splits = 2, 16
    shape = (batch_size, channels, depth, pixels)
    flat = np.arange(np.prod(shape), dtype=np.int64)
    batch_id, _, level, _ = np.unravel_index(flat, shape)
    row, offset = indices.blend_indices(flat, pixels, channels, depth)
    np.testing.assert_array_equal(row, batch_id)
    np.testing.assert_array_equal(offset, np.ravel_multi_index((batch_id, level), (batch_size, depth)))

    planes = np.arange(batch_size * channels * depth).reshape(batch_size, channels, depth)
    for index, (sample, level_id) in enumerate(np.ndindex(batch_size, depth)):
        source = indices.slice_plane(index, np.arange(channels), channels, depth)
        np.testing.assert_array_equal(source, planes[sample, :, level_id])

    # Use small chunks to exercise complete, short and empty splits without allocating a large tensor.
    chunk = (pixels + splits - 1) // splits
    lanes = np.arange(chunk)
    partials = np.arange(planes.size * splits).reshape(planes.size, splits)
    for plane, expected in enumerate(flat.reshape(-1, pixels)):
        addresses = []
        for split in range(splits):
            first, remaining, target = indices.plane_indices(plane, split, pixels, chunk, splits)
            assert target == partials[plane, split]
            addresses.extend(first + lanes[lanes < remaining])
        np.testing.assert_array_equal(addresses, expected)


def test_volume_kernel_large_indices_on_cpu() -> None:
    # Sample addresses beyond signed 32-bit range without materializing the volume.
    shape = (2, 3, 5, 4096, 32768)
    pixels = shape[-2] * shape[-1]
    flat = np.array([2**31 - 1, 2**31, np.prod(shape) - 1], dtype=np.int64)
    rows, _, levels, _, _ = np.unravel_index(flat, shape)
    actual_rows, offsets = indices.blend_indices(flat, pixels, shape[1], shape[2])
    np.testing.assert_array_equal(actual_rows, rows)
    np.testing.assert_array_equal(offsets, np.ravel_multi_index((rows, levels), (shape[0], shape[2])))
    first, remaining, target = indices.plane_indices(29, 15, pixels, pixels // 16, 16)
    assert first + remaining == np.prod(shape)
    assert target == 30 * 16 - 1


@pytest.fixture
def cuda_volume(triton_cuda: None) -> tuple[Any, torch.Tensor, BrightnessContrastPlan]:
    cuda = pytest.importorskip("albumentations.batch._brightness_contrast_cuda")
    values = torch.linspace(0, 1, 2 * 3 * 5 * 7 * 11, device="cuda").view(2, 3, 5, 7, 11).half()
    return cuda, values, _volume_plan(values.device, [0.75, 1.5], [1.25, 0.5])


@pytest.fixture
def volume_warnings(monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder) -> pytest.WarningsRecorder:
    monkeypatch.setattr(brightness_contrast, "_VOLUME_SETUP_FAILURES", count())
    warnings.simplefilter("always", RuntimeWarning)
    return recwarn


def _assert_volume_warning(record: pytest.WarningsRecorder, stage: str) -> None:
    assert len(record) == 1
    message = str(record.pop(RuntimeWarning).message)
    assert f"Triton {stage}" in message and "PyTorch" in message


def test_volume_cuda_dispatch_and_grid(
    cuda_volume: tuple[Any, torch.Tensor, BrightnessContrastPlan], volume_warnings: pytest.WarningsRecorder
) -> None:
    cuda, values, plan = cuda_volume
    expected = _compose_reference(values, plan)
    limit = 2**31 - 1
    assert cuda._volume_grid_fits(limit, limit)
    assert not cuda._volume_grid_fits(limit + 1, 1)
    assert not cuda._volume_grid_fits(1, limit + 1)
    cuda._volume_kernels.cache_clear()
    with patch.object(cuda, "_prepare_launch", wraps=cuda._prepare_launch) as prepare:
        with patch.object(brightness_contrast, "_apply_volume_portable", side_effect=AssertionError):
            for _ in range(2):
                actual = apply_brightness_contrast(values, plan)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, expected, atol=2**-10, rtol=0)
        assert prepare.call_count == 3
    with patch.object(cuda, "_volume_kernels", side_effect=AssertionError) as prepare_kernels:
        for fallback in (values.float(), values[..., ::2], values.contiguous(memory_format=torch.channels_last_3d)):
            result = apply_brightness_contrast(fallback, plan)
            torch.testing.assert_close(
                result, _compose_reference(fallback, plan), atol=_tolerance(fallback.dtype), rtol=0
            )
        with patch.object(cuda, "_synchronous_compiler", return_value=False):
            actual = apply_brightness_contrast(values, plan)
            torch.testing.assert_close(actual, expected, atol=2**-10, rtol=0)
        prepare_kernels.assert_not_called()
    assert not volume_warnings


@pytest.mark.parametrize("stage", [0, 1, 2])
@pytest.mark.parametrize("error", ["compile", "cancelled", "compiler", "driver", "oom", "unexpected", "interrupt"])
def test_volume_cuda_setup_failures(
    cuda_volume: tuple[Any, torch.Tensor, BrightnessContrastPlan],
    stage: int,
    error: str,
    volume_warnings: pytest.WarningsRecorder,
) -> None:
    cuda, values, plan = cuda_volume
    cuda._volume_kernels.cache_clear()
    expected = _compose_reference(values, plan)
    failures = {
        "compile": cuda.COMPILATION_ERRORS[0](None, None, "compilation failed"),
        "cancelled": cuda._VolumeUnavailableError(),
        "compiler": RuntimeError("Failed to find C compiler."),
        "driver": AssertionError("libcuda.so cannot found!"),
        "oom": torch.cuda.OutOfMemoryError(),
        "unexpected": LookupError("unknown backend initialization error"),
        "interrupt": KeyboardInterrupt(),
    }
    problem = failures[error]
    outcomes = [None] * stage + [problem]
    with patch.object(cuda, "_prepare_launch", side_effect=outcomes) as prepare:
        with patch.object(torch, "empty_like", side_effect=AssertionError):
            if error == "interrupt":
                with pytest.raises(type(problem)):
                    cuda.apply_volume(values, plan.brightness, plan.contrast)
                assert not volume_warnings
            else:
                assert cuda.apply_volume(values, plan.brightness, plan.contrast) is None
                _assert_volume_warning(volume_warnings, "kernel preparation")
        assert prepare.call_count == stage + 1
    assert cuda._volume_kernels.cache_info().currsize == 0
    with patch.object(brightness_contrast, "_apply_volume_portable", side_effect=AssertionError):
        result = apply_brightness_contrast(values, plan)
    torch.testing.assert_close(result, expected, atol=2**-10, rtol=0)


@pytest.mark.parametrize("stage", [0, 1, 2])
@pytest.mark.parametrize("failure", [RuntimeError, torch.cuda.OutOfMemoryError])
def test_volume_cuda_launch_errors_propagate(
    cuda_volume: tuple[Any, torch.Tensor, BrightnessContrastPlan],
    stage: int,
    failure: type[Exception],
) -> None:
    cuda, values, plan = cuda_volume
    launches = [Mock(wraps=kernel) for kernel in cuda._volume_kernels(values.device, values.shape)]
    launches[stage].side_effect = failure("kernel launch")
    with patch.object(cuda, "_prepare_volume", return_value=launches), pytest.raises(failure, match="kernel launch"):
        apply_brightness_contrast(values, plan)
    assert [launch.call_count for launch in launches] == [int(i <= stage) for i in range(3)]
    result = apply_brightness_contrast(values, plan)
    torch.testing.assert_close(result, _compose_reference(values, plan), atol=2**-10, rtol=0)


def _cuda_stats() -> dict[str, int]:
    torch.cuda.synchronize()
    return torch.cuda.memory_stats()


def _workspace_limit(values: torch.Tensor, native: bool) -> int:
    batch, channels, depth = values.shape[:3]
    scratch = 0 if native else 4 * min(1048576, (values.numel() + 1) // 2)
    return values.nbytes + 65536 + 128 * batch * channels * depth + scratch


def _cuda_deltas(before: dict[str, int], held: dict[str, int], released: dict[str, int]) -> dict[str, int]:
    deltas = {}
    for counter in ("requested", "allocated"):
        current = f"{counter}_bytes.all.current"
        start = before.get(current, 0)
        end = released.get(current, 0)
        if start and end:
            assert start == end, f"{counter} live drift"
            peak = held.get(f"{counter}_bytes.all.peak", 0)
            if peak > start and held.get(current, 0) > start:
                deltas[counter] = peak - start
    return deltas


def _volume_cuda_peak(
    values: torch.Tensor,
    plan: BrightnessContrastPlan,
    expected: torch.Tensor,
    *,
    native: bool,
    allocations: list[tuple[int, int]],
) -> bool:
    before = _cuda_stats()
    torch.cuda.reset_peak_memory_stats()
    destination = replay_cuda_allocations(allocations, values.device)
    held = _cuda_stats()
    del destination
    limits = _cuda_deltas(before, held, _cuda_stats())
    if "requested" in limits:
        assert limits["requested"] <= _workspace_limit(values, native)
    source = values.clone()
    brightness, contrast = plan.brightness.clone(), plan.contrast.clone()
    states = _global_states(values.device)
    previous = torch.cuda.get_sync_debug_mode()
    measured = True
    with patch.object(
        brightness_contrast, "_apply_volume_portable", wraps=brightness_contrast._apply_volume_portable
    ) as portable:
        for iteration in (1, 2):
            before = _cuda_stats()
            torch.cuda.reset_peak_memory_stats()
            try:
                torch.cuda.set_sync_debug_mode("error")
                result = apply_brightness_contrast(values, plan)
            finally:
                torch.cuda.set_sync_debug_mode(previous)
            held = _cuda_stats()
            assert portable.call_count == (0 if native else iteration), "wrong volume route"
            assert result.data_ptr() != values.data_ptr(), "aliased result"
            torch.testing.assert_close(result, expected, atol=_tolerance(values.dtype), rtol=0)
            result.zero_()
            del result
            delta = _cuda_deltas(before, held, _cuda_stats())
            available = limits.keys() & delta.keys()
            for counter in available:
                assert values.nbytes <= delta[counter] <= limits[counter], f"{counter} peak"
            measured &= bool(available)
            assert torch.equal(source, values)
            assert torch.equal(plan.brightness, brightness) and torch.equal(plan.contrast, contrast)
            assert all(torch.equal(a, b) for a, b in zip(states, _global_states(values.device), strict=True))
    return measured


@pytest.mark.parametrize("batch_size", [4, 16])
@pytest.mark.parametrize("layout", ["native", "forced", "strided", "channels_last", "negative"])
@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_volume_cuda_workspace(
    batch_size: int, layout: str, dtype: torch.dtype, request: pytest.FixtureRequest
) -> None:
    native = layout == "native" and dtype == torch.float16
    if native:
        request.getfixturevalue("triton_cuda")
    width = 256 if layout == "strided" else 128
    values = torch.full((batch_size, 3, 8, 128, width), 0.25, dtype=dtype, device="cuda")
    if layout == "strided":
        values = values[..., ::2]
    elif layout == "channels_last":
        values = values.contiguous(memory_format=torch.channels_last_3d)
    elif layout == "negative":
        values = torch._neg_view(-values)
    plan = _volume_plan(values.device, [2.0] * batch_size, [0.5] * batch_size)
    expected = torch.full_like(values, 0.5)
    module = None if layout == "forced" else brightness_contrast._volume_cuda_module(values.device) if native else None
    with patch.object(brightness_contrast, "_volume_cuda_module", return_value=module):
        apply_brightness_contrast(values, plan)
        gc.collect()
        allocations = volume_cuda_allocations(
            lambda: apply_brightness_contrast(values, plan),
            (values, plan.brightness, plan.contrast),
            owner=module if native else brightness_contrast,
            method="apply_volume" if native else "_apply_volume_portable",
            native=native,
        )
        if not _volume_cuda_peak(values, plan, expected, native=native, allocations=allocations):
            pytest.skip("No complete calibrated CUDA memory counter")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("counter", ["requested", "allocated"])
@pytest.mark.parametrize("missing", [None, 0])
def test_volume_missing_peak_counters(counter: str, missing: int | None) -> None:
    values = torch.full((2, 1, 1, 4, 4), 0.25, device="cuda")
    plan = _volume_plan(values.device, [2.0] * 2, [1.0] * 2)
    expected = values * 2
    limit = values.nbytes
    for sample in range(9):
        for field in ["current", "peak"] if sample % 3 == 1 else ["current"]:
            records = []
            for index in range(9):
                size = limit if index == 1 else values.nbytes
                records.append(
                    {
                        f"{name}_bytes.all.{key}": 1024 + (size if index % 3 == 1 else 0)
                        for name in ("allocated", "requested")
                        for key in ("current", "peak")
                    }
                )
            broken = f"{counter}_bytes.all.{field}"
            if missing is None:
                del records[sample][broken]
            else:
                records[sample][broken] = missing
            with patch(f"{__name__}._cuda_stats", side_effect=records):
                assert _volume_cuda_peak(values, plan, expected, native=False, allocations=[(0, values.nbytes)])
            other = "allocated" if counter == "requested" else "requested"
            for record in records:
                record.pop(f"{other}_bytes.all.peak")
            with patch(f"{__name__}._cuda_stats", side_effect=records):
                assert not _volume_cuda_peak(values, plan, expected, native=False, allocations=[(0, values.nbytes)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("fault", ["result", "drift", "route", "oversize", "ownership", "clean"])
def test_volume_memory_replay_controls(fault: str) -> None:
    values = torch.full((2, 1, 1, 4, 4), 0.25, device="cuda")
    plan = _volume_plan(values.device, [2.0] * 2, [1.0] * 2)
    expected = values * 2
    calls = 0

    def run(*args: Any) -> torch.Tensor:
        nonlocal calls
        calls += 1
        result = brightness_contrast.apply_brightness_contrast(*args)
        if calls == 2:
            if fault == "result":
                result.zero_()
            if fault == "ownership":
                return values
        return result

    key = "requested_bytes.all.current"
    readings = [{key: 1024} for _ in range(9)]
    if fault == "drift":
        readings[8][key] += 256
    if fault == "oversize":
        for index in (1, 4, 7):
            readings[index][key] += values.nbytes
            readings[index]["requested_bytes.all.peak"] = 1024 + values.nbytes + (256 if index == 7 else 0)
    with (
        patch(f"{__name__}._cuda_stats", side_effect=readings),
        patch(f"{__name__}.apply_brightness_contrast", side_effect=run),
    ):
        if fault == "clean":
            assert not _volume_cuda_peak(values, plan, expected, native=False, allocations=[(0, values.nbytes)])
        else:
            with pytest.raises(AssertionError):
                _volume_cuda_peak(values, plan, expected, native=fault == "route", allocations=[(0, values.nbytes)])
    assert calls == (1 if fault == "route" else 2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_sampling_rejects_global_generator(device: torch.device, p: float) -> None:
    with torch.random.fork_rng(devices=[] if device.type == "cpu" else [0]):
        default = torch.default_generator if device.type == "cpu" else torch.cuda.default_generators[0]
        state = default.get_state()
        with pytest.raises(ValueError, match="private"):
            sample_brightness_contrast(batch_size=8, device=device, generator=default, p=p)
        assert torch.equal(default.get_state(), state)
        private = default.clone_state()
        control = default.clone_state()
        sample_brightness_contrast(batch_size=8, device=device, generator=private, p=p)
        torch.rand((3, 8), device=device, generator=control)
        assert torch.equal(private.get_state(), control.get_state())
        assert torch.equal(default.get_state(), state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("method", ["get", "set"])
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_sampling_global_generator_alias(method: str, p: float) -> None:
    device = torch.device("cuda:0")
    with torch.random.fork_rng(devices=[0]):
        owner = torch.cuda.default_generators[0]
        torch.rand(7, device=device)
        alias = owner.graphsafe_get_state()
        if method == "set":
            alias = _generator(device)
            alias.graphsafe_set_state(owner)
        with pytest.raises(ValueError, match="Brightness"):
            sample_brightness_contrast(batch_size=8, device=device, generator=alias, p=-1)
        rand = torch.rand

        def fail_after_draw(*args: Any, **kwargs: Any) -> None:
            rand(*args, **kwargs)
            raise torch.OutOfMemoryError

        before = owner.get_state()
        with patch.object(torch, "rand", fail_after_draw), pytest.raises(torch.OutOfMemoryError):
            sample_brightness_contrast(batch_size=8, device=device, generator=alias, p=p)
        assert torch.equal(owner.get_state(), before)
        torch.rand(3, device=device)
        assert torch.equal(alias.get_state(), owner.get_state())
        state = owner.get_state()
        peer = owner.clone_state()
        draws = rand((3, 8), device=device, generator=peer)

        def observe(*args: Any, **kwargs: Any) -> torch.Tensor:
            result = rand(*args, **kwargs)
            assert torch.equal(state, owner.get_state())
            return result

        with patch.object(torch, "rand", observe):
            plan = sample_brightness_contrast(
                batch_size=8, device=device, generator=alias, p=p, contrast_range=(0.5, 0.5)
            )
        torch.testing.assert_close(
            plan.brightness, torch.where(draws[2] < p, 0.8 + 0.4 * draws[0], 1.0), atol=0, rtol=0
        )
        torch.testing.assert_close(plan.contrast, torch.where(draws[2] < p, 1.5, 1.0))
        assert torch.equal(alias.get_state(), peer.get_state())
        assert torch.equal(torch.rand(4, device=device, generator=peer), torch.rand(4, device=device, generator=alias))
        assert torch.equal(owner.get_state(), state)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("rank", [3, 4, 5])
@pytest.mark.parametrize("mode", ["active", "empty", "strided", "identity", "negative"])
def test_inference_context_returns_training_tensor(device: torch.device, rank: int, mode: str) -> None:
    source = torch.full((2,) + (3,) * (rank - 1), 0.25, dtype=torch.float16, device=device)
    with torch.inference_mode():
        values = source.clone() if mode == "active" else source
        if mode == "empty":
            values = source[:0]
        elif mode == "strided":
            values = source[..., ::2]
        elif mode == "negative":
            values = torch._neg_view(-source)
        gains = [1.0 if mode == "identity" else 2.0] * len(values)
        plan = _volume_plan(device, gains, [1.0] * len(values))
        result = apply_brightness_contrast(values, plan)
        other = apply_brightness_contrast(values, plan)
        bad = _volume_plan(device, [1.0], [1.0])
        with pytest.raises(ValueError, match="Brightness"):
            apply_brightness_contrast(values, bad)
        assert torch.is_inference_mode_enabled()
    assert not result.is_inference() and not other.is_inference()
    result.zero_()
    expected = torch.full_like(other, 0.25 if mode == "identity" else 0.5)
    assert torch.equal(other, expected)
    model = torch.ones_like(other, requires_grad=True)
    (other * model).sum().backward()
    assert model.grad is not None and torch.equal(model.grad, expected)
    assert torch.equal(source, torch.full_like(source, 0.25))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("channels", "dark", "gain"), [(32, 0.125, 0.0), (33, 0.25, 0.0), (1024, 3 / 2**17, 0.0), (2**19, 3 / 256, 13 / 16)]
)
def test_volume_cuda_channel_order_precision(channels: int, dark: float, gain: float) -> None:
    cuda = pytest.importorskip("albumentations.batch._brightness_contrast_cuda")
    source = torch.ones(1, channels, 1, 1, 1, dtype=torch.float16, device="cuda")
    source[:, channels // 2 :] = dark
    plan = _volume_plan(source.device, [1.0], [gain])
    for values in (source, source.flip(1)):
        mean = values.double().mean((1, 3, 4))
        expected = (values.double() * gain + mean[:, None, :, None, None] * (1 - gain)).half()
        launches = [Mock(wraps=handle) for handle in cuda._volume_kernels(values.device, values.shape)]
        with (
            patch.object(cuda, "_prepare_volume", return_value=launches),
            patch.object(brightness_contrast, "_apply_volume_portable", side_effect=AssertionError),
        ):
            result = apply_brightness_contrast(values, plan)
        torch.cuda.synchronize()
        assert [call.call_count for call in launches] == [1, 1, 1]
        offset = launches[1].call_args.args[2]
        torch.testing.assert_close(offset.double(), mean * (1 - gain), atol=1e-5, rtol=0)
        torch.testing.assert_close(result, expected, atol=2**-10, rtol=0)
        with patch.object(brightness_contrast, "_volume_cuda_module", return_value=None):
            portable = apply_brightness_contrast(values, plan)
        torch.testing.assert_close(portable, expected, atol=2**-10, rtol=0)
        torch.testing.assert_close(
            result.squeeze(2), apply_brightness_contrast(values.squeeze(2), plan), atol=2**-10, rtol=0
        )


@pytest.mark.parametrize(
    "failure", [ImportError, AttributeError, RuntimeError, LookupError, OSError, KeyboardInterrupt]
)
def test_volume_cold_import_and_retry(
    monkeypatch: pytest.MonkeyPatch, failure: type[BaseException], volume_warnings: pytest.WarningsRecorder
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 9))
    device = torch.device("cuda:0")
    module = Mock()
    load = brightness_contrast._load_volume_cuda
    load.cache_clear()
    try:
        with patch.object(brightness_contrast, "import_module", side_effect=[failure("setup"), module]) as attempt:
            if failure is KeyboardInterrupt:
                with pytest.raises(KeyboardInterrupt):
                    brightness_contrast._volume_cuda_module(device)
            else:
                assert brightness_contrast._volume_cuda_module(device) is None
            assert brightness_contrast._volume_cuda_module(device) is module
            assert brightness_contrast._volume_cuda_module(device) is module
            assert attempt.call_count == 2
        if failure is KeyboardInterrupt:
            assert not volume_warnings
        else:
            _assert_volume_warning(volume_warnings, "import")
    finally:
        load.cache_clear()


def _backend_registry(package: Path, damage: str) -> None:
    (package / "__init__.py").write_text("import triton.backends\n")
    backend = package / "backends" / "nvidia"
    backend.mkdir(parents=True)
    (backend / "__init__.py").touch()
    name = "external_backend.driver" if damage == "plugin" else "triton.backends.nvidia.driver"
    if damage == "compiler":
        name = "triton.backends.nvidia.compiler"
    if damage == "initializer":
        (backend / "driver.py").write_text(f"raise ModuleNotFoundError(name={name!r})\n")
    (backend.parent / "__init__.py").write_text(
        f"import importlib\ndef _discover_backends():\n    importlib.import_module({name!r})\n_discover_backends()\n"
    )


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "symbol",
        "library",
        "child",
        "autotuner",
        "native",
        "explicit",
        "foreign",
        "compiler",
        "driver",
        "initializer",
        "plugin",
    ],
)
def test_volume_import_missing_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str, volume_warnings: pytest.WarningsRecorder
) -> None:
    package = tmp_path / "triton"
    extension = package / "_C"
    extension.mkdir(parents=True)
    (package / "__init__.py").write_text("from triton._C.libtriton import getenv\n")
    (extension / "__init__.py").touch()
    if damage == "child":
        (package / "__init__.py").write_text("from ._utils import warn_once\n")
    elif damage == "autotuner":
        (package / "__init__.py").write_text("from .runtime.errors import AutotunerError\n")
        (package / "runtime").mkdir()
        (package / "runtime" / "__init__.py").touch()
        (package / "runtime" / "errors.py").touch()
    elif damage == "native":
        (package / "__init__.py").write_text("from triton._C.libtriton import native_specialize_impl, ir\n")
        (extension / "libtriton.py").touch()
    elif damage == "explicit":
        (package / "__init__.py").write_text("raise ModuleNotFoundError(name='triton._utils')\n")
    elif damage == "foreign":
        (package / "__init__.py").write_text("import missing_foreign_module\n")
    elif damage == "symbol":
        (extension / "libtriton.py").touch()
    elif damage == "library":
        (extension / "libtriton.so").touch()
    elif damage in {"compiler", "driver", "initializer", "plugin"}:
        _backend_registry(package, damage)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 9))
    load = brightness_contrast._load_volume_cuda
    load.cache_clear()
    try:
        with patch.dict(sys.modules):
            for name in tuple(sys.modules):
                if name.startswith("triton.") or name in {"triton", "albumentations.batch._brightness_contrast_cuda"}:
                    sys.modules.pop(name, None)
            device = torch.device("cuda:0")
            assert brightness_contrast._volume_cuda_module(device) is None
            assert load.cache_info().currsize == 0
            _assert_volume_warning(volume_warnings, "import")
    finally:
        load.cache_clear()


@pytest.mark.parametrize("tool", ["missing", "unusable", "reject"])
def test_volume_configured_tool_fallback(
    cuda_volume: tuple[Any, torch.Tensor, BrightnessContrastPlan],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    volume_warnings: pytest.WarningsRecorder,
) -> None:
    cuda, values, plan = cuda_volume
    compiler = tmp_path / "gcc-13"
    if tool == "unusable":
        compiler.write_text("not executable")
    elif tool == "reject":
        compiler.write_text("#!/bin/sh\nexit 1\n")
        compiler.chmod(0o700)
    monkeypatch.setenv("CC", str(compiler))
    cuda._volume_kernels.cache_clear()
    expected = _compose_reference(values, plan)
    state = _global_states(values.device)

    build = pytest.importorskip("triton.runtime.build")
    # Isolate Triton's compiler selection without replacing the build or process launch.
    monkeypatch.setattr(build, "_find_compiler", lru_cache(build._find_compiler.__wrapped__))

    def prepare(*args: Any, **kwargs: Any) -> None:
        build._build("fixture", str(tmp_path / "test.c"), str(tmp_path), [], [], [], [])

    with (
        patch.object(cuda._partial_sums_kernel, "warmup", side_effect=prepare) as warm,
        patch.object(
            brightness_contrast, "_apply_volume_portable", wraps=brightness_contrast._apply_volume_portable
        ) as portable,
    ):
        first = apply_brightness_contrast(values, plan)
        second = apply_brightness_contrast(values, plan)
        assert first.data_ptr() != second.data_ptr()
        for result in (first, second):
            torch.testing.assert_close(result, expected, rtol=0, atol=2**-10)
        assert warm.call_count == portable.call_count == 2
        with patch.object(brightness_contrast, "_load_volume_cuda", side_effect=ImportError):
            assert brightness_contrast._volume_cuda_module(values.device) is None
        _assert_volume_warning(volume_warnings, "kernel preparation")
        replacement = str(tmp_path / "replacement-cc")
        monkeypatch.setenv("CC", replacement)
        assert build._find_compiler("c") == replacement
    assert cuda._volume_kernels.cache_info().currsize == 0
    monkeypatch.undo()
    with patch.object(brightness_contrast, "_apply_volume_portable", side_effect=AssertionError):
        torch.testing.assert_close(apply_brightness_contrast(values, plan), expected, rtol=0, atol=2**-10)
    assert all(torch.equal(a, b) for a, b in zip(state, _global_states(values.device), strict=True))


def test_volume_assembler_version_retry(
    cuda_volume: tuple[Any, torch.Tensor, BrightnessContrastPlan],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    volume_warnings: pytest.WarningsRecorder,
) -> None:
    cuda, values, _ = cuda_volume
    knobs = pytest.importorskip("triton.knobs")
    selector = knobs.env_nvidia_tool("ptxas")
    tool = tmp_path / "ptxas"
    selector.default_path = str(tool)
    monkeypatch.delenv(selector.key, raising=False)
    # Isolate the version cache from the real assembler used in other tests.
    lookup = lru_cache(knobs.NvidiaTool.from_path.__wrapped__)
    monkeypatch.setattr(knobs.NvidiaTool, "from_path", staticmethod(lookup))
    with patch.object(cuda, "_volume_kernels", side_effect=lambda *_: selector.get()):
        assert cuda._prepare_volume(values) is None
        _assert_volume_warning(volume_warnings, "kernel preparation")
    tool.write_text("#!/bin/sh\necho 'release 13.2'\n")
    tool.chmod(0o700)
    assert selector.get().version == "13.2"


@pytest.mark.parametrize("stage", [0, 1, 2])
@pytest.mark.parametrize("explicit", [True, False])
def test_volume_wrapped_compiler_failure(
    cuda_volume: tuple[Any, torch.Tensor, BrightnessContrastPlan],
    stage: int,
    explicit: bool,
    volume_warnings: pytest.WarningsRecorder,
) -> None:
    cuda, values, plan = cuda_volume
    kernels = (cuda._partial_sums_kernel, cuda._slice_offsets_kernel, cuda._volume_blend_kernel)
    cuda._volume_kernels.cache_clear()

    def fail(*args: Any, **kwargs: Any) -> None:
        try:
            Mock(side_effect=FileNotFoundError("missing tool"))()
        except FileNotFoundError as error:
            raise LookupError("compiler setup") from (error if explicit else None)

    expected = _compose_reference(values, plan)
    with patch.object(kernels[stage], "warmup", side_effect=fail) as warm:
        result = apply_brightness_contrast(values, plan)
        torch.testing.assert_close(result, expected, rtol=0, atol=2**-10)
        warm.assert_called_once()
        _assert_volume_warning(volume_warnings, "kernel preparation")
    assert cuda._volume_kernels.cache_info().currsize == 0
    with patch.object(brightness_contrast, "_apply_volume_portable", side_effect=AssertionError):
        torch.testing.assert_close(apply_brightness_contrast(values, plan), expected, rtol=0, atol=2**-10)


@pytest.mark.parametrize("allocation", ["empty", "empty_like"])
def test_volume_allocation_errors_propagate(
    cuda_volume: tuple[Any, torch.Tensor, BrightnessContrastPlan], allocation: str
) -> None:
    cuda, values, plan = cuda_volume
    with (
        patch.object(cuda, "_prepare_volume", return_value=(Mock(), Mock(), Mock())),
        patch.object(torch, allocation, side_effect=torch.OutOfMemoryError("allocation")),
        patch.object(brightness_contrast, "_apply_volume_portable", side_effect=AssertionError),
        pytest.raises(torch.OutOfMemoryError, match="allocation"),
    ):
        apply_brightness_contrast(values, plan)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize(
    ("leading", "following"),
    [
        ("brightness_contrast", "brightness_contrast"),
        ("brightness_contrast", "flip"),
        ("brightness_contrast", "gamma"),
        ("brightness_contrast", "d4"),
        ("brightness_contrast", "random_resized_crop"),
        ("brightness_contrast", "erasing"),
        ("brightness_contrast", "coarse_dropout"),
        ("brightness_contrast", "mixup"),
        ("brightness_contrast", "cutmix"),
        ("cutmix", "brightness_contrast"),
    ],
)
def test_cuda_concurrent_sampling(leading: str, following: str) -> None:
    device = torch.device("cuda:0")
    shared = _generator(device)
    peer = shared.clone_state()
    states = _global_states(device)
    entered, started, release = Event(), Event(), Event()
    rand = torch.rand
    size = {"height": 17, "width": 19}
    options: dict[str, dict[str, Any]] = {
        "flip": {"direction": "horizontal"},
        "random_resized_crop": size,
        "erasing": size,
        "coarse_dropout": size,
        "mixup": {"alpha": 1.0},
        "cutmix": {**size, "alpha": 1.0},
    }

    def run(name: str, generator: torch.Generator) -> Any:
        sample = getattr(batch, "sample_" + name)
        return sample(batch_size=17, device=device, generator=generator, **options.get(name, {}))

    def compete() -> Any:
        acquired = _sampling._CUDA_SAMPLE_LOCK.acquire(blocking=False)
        if acquired:
            _sampling._CUDA_SAMPLE_LOCK.release()
        started.set()
        assert not acquired
        return run(following, shared)

    def pause(*args: Any, **kwargs: Any) -> torch.Tensor:
        if not entered.is_set():
            # After cloning in BrightnessContrast, or between donor sampling and centers in CutMix.
            assert args[0] == ((17, 2) if leading == "cutmix" else (3, 17))
            entered.set()
            assert release.wait(10)
        return rand(*args, **kwargs)

    with ThreadPoolExecutor(max_workers=2) as pool, patch.object(torch, "rand", pause):
        first = pool.submit(run, leading, shared)
        try:
            assert entered.wait(10)
            second = pool.submit(compete)
            assert started.wait(10)
            # Give an unprotected sibling the opportunity to consume the original state.
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            release.set()
        actual = first.result(timeout=10), second.result(timeout=10)
    expected = run(leading, peer), run(following, peer)
    torch.cuda.synchronize()
    for result, control in zip(actual, expected, strict=True):
        for field in fields(control):
            observed, wanted = getattr(result, field.name), getattr(control, field.name)
            if isinstance(wanted, torch.Tensor):
                assert torch.equal(observed, wanted)
            else:
                assert observed == wanted
    assert torch.equal(shared.get_state(), peer.get_state())
    assert torch.equal(torch.rand(17, device=device, generator=shared), torch.rand(17, device=device, generator=peer))
    assert all(torch.equal(a, b) for a, b in zip(states, _global_states(device), strict=True))


@pytest.mark.parametrize(("rows", "dark"), [(512, 0.25), (528, 0.25), (16384, 3 / 2**17)])
def test_volume_cuda_spatial_precision(triton_cuda: Any, rows: int, dark: float) -> None:
    cuda = pytest.importorskip("albumentations.batch._brightness_contrast_cuda")
    source = torch.ones((1, 1, 1, rows, 1024), device="cuda", dtype=torch.float16)
    bands = source.view(16, -1)
    bands[:, bands.size(1) // 2 :] = dark
    plan = _volume_plan(source.device, [1.0], [0.0])
    for values in (source, source.flip(-2)):
        mean = values.double().mean()
        launches = [Mock(wraps=handle) for handle in cuda._volume_kernels(values.device, values.shape)]
        with (
            patch.object(cuda, "_prepare_volume", return_value=launches),
            patch.object(brightness_contrast, "_apply_volume_portable", side_effect=AssertionError),
        ):
            result = apply_brightness_contrast(values, plan)
        torch.cuda.synchronize()
        assert [launch.call_count for launch in launches] == [1, 1, 1]
        torch.testing.assert_close(launches[1].call_args.args[2].double().squeeze(), mean, rtol=0, atol=1e-5)
        torch.testing.assert_close(result, mean.half().expand_as(values), rtol=0, atol=2**-10)
        with patch.object(brightness_contrast, "_volume_cuda_module", return_value=None):
            portable = apply_brightness_contrast(values, plan)
        torch.testing.assert_close(portable, mean.half().expand_as(values), rtol=0, atol=2**-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("widen", [True, False])
def test_volume_cuda_transient_widening(widen: bool) -> None:
    values = torch.full((4, 3, 8, 128, 128), 0.25, device="cuda", dtype=torch.float16)
    plan = _volume_plan(values.device, [2.0] * 4, [0.5] * 4)
    assert 4 * values.numel() < _workspace_limit(values, native=False)
    portable = brightness_contrast._apply_volume_portable

    def early_cast(x: torch.Tensor, brightness: torch.Tensor, contrast: torch.Tensor) -> torch.Tensor:
        temporary = x.float() if widen else x.expand(2, *x.shape)
        del temporary
        return portable(x, brightness, contrast)

    with (
        patch.object(brightness_contrast, "_volume_cuda_module", return_value=None),
        patch.object(brightness_contrast, "_apply_volume_portable", early_cast),
        pytest.raises(AssertionError, match="widened the entire half batch") if widen else nullcontext(),
    ):
        volume_cuda_allocations(
            lambda: apply_brightness_contrast(values, plan),
            (values, plan.brightness, plan.contrast),
            owner=brightness_contrast,
            method="_apply_volume_portable",
            native=False,
        )
