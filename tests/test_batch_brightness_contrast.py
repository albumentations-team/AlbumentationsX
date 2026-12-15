"""Behavior and CUDA contracts for batch brightness and contrast."""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from albumentations.augmentations.pixel import _functional_torchvision as torchvision_functional
from albumentations.batch import (
    BrightnessContrastPlan,
    apply_brightness_contrast,
    brightness_contrast,
    sample_brightness_contrast,
)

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
        torch.zeros(2, 1, 3, 4, 4),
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
