"""Behavior and CUDA contracts for batch random resized crops."""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from albumentations.batch import (
    RandomResizedCropPlan,
    apply_random_resized_crop,
    random_resized_crop,
    sample_random_resized_crop,
)

CPU = torch.device("cpu")


def _plan(*boxes: tuple[int, int, int, int]) -> RandomResizedCropPlan:
    return RandomResizedCropPlan(torch.tensor(boxes, dtype=torch.int32))


def _draw(batch_size: int, height: int, width: int, **arguments: Any) -> RandomResizedCropPlan:
    return sample_random_resized_crop(
        batch_size=batch_size,
        height=height,
        width=width,
        device=CPU,
        generator=torch.Generator().manual_seed(137),
        **arguments,
    )


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_the_full_image_box_at_the_input_size_is_the_identity(dtype: torch.dtype) -> None:
    values = (torch.rand(3, 3, 9, 7) * 200).to(dtype)
    result = apply_random_resized_crop(values, _plan(*[(0, 0, 9, 7)] * 3), size=(9, 7))
    assert torch.equal(result, values)


def test_a_box_resized_to_one_pixel_averages_the_box() -> None:
    values = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    result = apply_random_resized_crop(values, _plan((0, 0, 2, 2)), size=(1, 1))
    assert result.tolist() == [[[[2.5]]]]


def test_a_full_image_box_matches_torch_bilinear_interpolation() -> None:
    values = torch.rand(2, 3, 12, 10)
    result = apply_random_resized_crop(values, _plan((0, 0, 12, 10), (0, 0, 12, 10)), size=(20, 17))
    expected = F.interpolate(values, size=(20, 17), mode="bilinear", align_corners=False)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("size", [(8, 8), (5, 13), (30, 21)])
def test_each_sample_matches_cv2_resize_of_its_cropped_region(dtype: torch.dtype, size: tuple[int, int]) -> None:
    generator = torch.Generator().manual_seed(1)
    values = torch.rand(5, 3, 40, 30, generator=generator)
    values = (values * 255).to(torch.uint8) if dtype is torch.uint8 else values
    plan = _draw(5, 40, 30, scale=(0.1, 0.9))
    result = apply_random_resized_crop(values, plan, size=size)
    for row, (top, left, height, width) in enumerate(plan.boxes.tolist()):
        crop = np.ascontiguousarray(values[row, :, top : top + height, left : left + width].permute(1, 2, 0).numpy())
        expected = cv2.resize(crop, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        actual = result[row].permute(1, 2, 0).numpy()
        if dtype is torch.uint8:
            assert int(np.abs(actual.astype(np.int32) - expected.astype(np.int32)).max()) <= 1
        else:
            np.testing.assert_allclose(actual, expected, atol=2e-5)


def test_boxes_outside_the_image_are_clipped_to_it() -> None:
    values = torch.rand(2, 1, 8, 8)
    clipped = apply_random_resized_crop(values, _plan((-3, -5, 6, 7), (5, 6, 20, 20)), size=(4, 4))
    exact = apply_random_resized_crop(values, _plan((0, 0, 3, 2), (5, 6, 3, 2)), size=(4, 4))
    assert torch.equal(clipped, exact)


def test_sampling_is_reproducible_and_boxes_stay_inside_the_image() -> None:
    assert torch.equal(_draw(32, 40, 30).boxes, _draw(32, 40, 30).boxes)
    top, left, height, width = _draw(500, 40, 30, scale=(0.1, 0.5), ratio=(0.5, 2.0)).boxes.unbind(dim=1)
    assert bool(
        ((top >= 0) & (left >= 0) & (height >= 1) & (width >= 1) & (top + height <= 40) & (left + width <= 30)).all()
    )
    area = (height * width).float() / (40 * 30)
    assert area.min().item() >= 0.08
    assert area.max().item() <= 0.52


@pytest.mark.parametrize(("p", "full"), [(0.0, True), (1.0, False)])
def test_probability_extremes_select_the_full_image_or_a_crop(p: float, full: bool) -> None:
    boxes = _draw(200, 40, 30, p=p, scale=(0.1, 0.5)).boxes
    assert bool((boxes == torch.tensor([0, 0, 40, 30], dtype=torch.int32)).all()) is full


@pytest.mark.parametrize(
    "arguments",
    [
        {"batch_size": 0},
        {"scale": (0.0, 0.5)},
        {"scale": (0.5, 0.2)},
        {"scale": (0.1, 1.5)},
        {"ratio": (1e-100, 2.0)},
        {"ratio": (3.0, 1.0)},
        {"p": 1.5},
    ],
)
def test_sampling_rejects_invalid_arguments(arguments: dict[str, Any]) -> None:
    keyword: dict[str, Any] = {"batch_size": 2, "height": 8, "width": 8, "device": CPU, "generator": torch.Generator()}
    with pytest.raises(ValueError, match="Random resized crop"):
        sample_random_resized_crop(**(keyword | arguments))


@pytest.mark.parametrize(
    ("values", "plan", "size"),
    [
        (torch.zeros(2, 3, 8, 8, dtype=torch.float64), _plan((0, 0, 8, 8), (0, 0, 8, 8)), (4, 4)),
        (torch.zeros(2, 8, 8), _plan((0, 0, 8, 8), (0, 0, 8, 8)), (4, 4)),
        (torch.zeros(3, 3, 8, 8), _plan((0, 0, 8, 8), (0, 0, 8, 8)), (4, 4)),
        (torch.zeros(2, 3, 8, 8), _plan((0, 0, 8, 8), (0, 0, 8, 8)), (0, 4)),
        (torch.zeros(2, 3, 8, 8), RandomResizedCropPlan(torch.zeros(2, 4)), (4, 4)),
    ],
)
def test_apply_rejects_unsupported_inputs(
    values: torch.Tensor, plan: RandomResizedCropPlan, size: tuple[int, int]
) -> None:
    with pytest.raises(ValueError, match="Random resized crop"):
        apply_random_resized_crop(values, plan, size)


def test_the_input_is_not_modified_and_empty_batches_pass_through() -> None:
    values = torch.rand(2, 3, 8, 8)
    original = values.clone()
    apply_random_resized_crop(values, _draw(2, 8, 8), size=(4, 4))
    assert torch.equal(values, original)
    assert apply_random_resized_crop(
        torch.zeros(0, 3, 8, 8), RandomResizedCropPlan(torch.zeros(0, 4, dtype=torch.int32)), (4, 4)
    ).shape == (0, 3, 4, 4)


def test_cpu_batches_never_reach_the_cuda_kernel() -> None:
    with patch.object(random_resized_crop, "_cuda_module") as module:
        apply_random_resized_crop(torch.rand(2, 3, 8, 8), _draw(2, 8, 8), size=(4, 4))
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


def _unfused(values: torch.Tensor, plan: RandomResizedCropPlan, size: tuple[int, int]) -> torch.Tensor:
    with patch.object(random_resized_crop, "_cuda_module", return_value=None):
        return apply_random_resized_crop(values, plan, size)


def _fused(values: torch.Tensor, plan: RandomResizedCropPlan, size: tuple[int, int]) -> torch.Tensor:
    """Apply the plan and fail if the unfused gather ran instead of the kernel."""
    with patch.object(random_resized_crop, "_resize", side_effect=AssertionError("fell back to the unfused path")):
        return apply_random_resized_crop(values, plan, size)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("shape", "size"),
    [((1, 3, 5, 7), (3, 4)), ((9, 1, 33, 31), (16, 16)), ((16, 3, 64, 48), (128, 96)), ((4, 5, 20, 20), (7, 9))],
)
def test_cuda_matches_the_unfused_path(dtype: torch.dtype, shape: tuple[int, ...], size: tuple[int, int]) -> None:
    values = (
        (torch.rand(shape, device="cuda") * 255).to(dtype)
        if dtype is torch.uint8
        else torch.rand(shape, device="cuda").to(dtype)
    )
    plan = sample_random_resized_crop(
        batch_size=shape[0],
        height=shape[-2],
        width=shape[-1],
        device=torch.device("cuda"),
        generator=torch.Generator(device="cuda").manual_seed(137),
        p=0.8,
    )
    assert torch.equal(_fused(values, plan, size), _unfused(values, plan, size))


@pytest.mark.usefixtures("triton_cuda")
def test_cuda_clips_boxes_outside_the_image_like_the_unfused_path() -> None:
    values = torch.rand((3, 2, 8, 8), device="cuda")
    plan = RandomResizedCropPlan(
        torch.tensor([[-3, -5, 6, 7], [5, 6, 20, 20], [20, 20, 4, 4]], dtype=torch.int32, device="cuda")
    )
    assert torch.equal(_fused(values, plan, (5, 5)), _unfused(values, plan, (5, 5)))


@pytest.mark.usefixtures("triton_cuda")
def test_cuda_widens_box_ends_before_clipping() -> None:
    values = torch.rand((1, 1, 8, 8), device="cuda")
    plan = RandomResizedCropPlan(torch.tensor([[1, 1, 2**31 - 1, 2**31 - 1]], dtype=torch.int32, device="cuda"))
    expected = _unfused(values, plan, (7, 7))
    assert torch.equal(_fused(values, plan, (7, 7)), expected)


@pytest.mark.usefixtures("triton_cuda")
def test_cuda_allocates_only_the_result() -> None:
    values = torch.randint(0, 255, (16, 3, 128, 128), device="cuda", dtype=torch.uint8)
    plan = sample_random_resized_crop(
        batch_size=16,
        height=128,
        width=128,
        device=torch.device("cuda"),
        generator=torch.Generator(device="cuda").manual_seed(137),
    )
    apply_random_resized_crop(values, plan, (64, 64))
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = apply_random_resized_crop(values, plan, (64, 64))
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= result.numel() * result.element_size() + 65536


@pytest.mark.usefixtures("triton_cuda")
def test_cuda_falls_back_on_compilation_failure_and_for_strided_inputs() -> None:
    values = torch.randint(0, 255, (4, 3, 8, 16), device="cuda", dtype=torch.uint8)
    plan = _draw(4, 8, 8)
    plan = RandomResizedCropPlan(plan.boxes.cuda())
    cuda = pytest.importorskip("albumentations.batch._random_resized_crop_cuda")
    error = cuda.COMPILATION_ERRORS[0](None, None, "Unable to compile")
    with patch.object(cuda, "random_resized_crop", side_effect=error) as fused:
        actual = apply_random_resized_crop(values[:, :, :, :8], plan, (4, 4))
    fused.assert_not_called()
    assert torch.equal(actual, _unfused(values[:, :, :, :8], plan, (4, 4)))
    contiguous = values[:, :, :, :8].contiguous()
    with patch.object(cuda, "random_resized_crop", side_effect=error) as fused:
        actual = apply_random_resized_crop(contiguous, plan, (4, 4))
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(contiguous, plan, (4, 4)))


def test_boxes_whose_ends_overflow_int32_are_clipped_to_the_image() -> None:
    values = torch.rand(1, 1, 8, 8)
    huge = apply_random_resized_crop(values, _plan((1, 1, 2**31 - 1, 2**31 - 1)), (7, 7))
    assert torch.equal(huge, apply_random_resized_crop(values, _plan((1, 1, 7, 7)), (7, 7)))


def test_zero_sized_images_are_rejected_but_empty_batches_are_not() -> None:
    with pytest.raises(ValueError, match="Random resized crop"):
        apply_random_resized_crop(torch.zeros(1, 1, 0, 8), _plan((0, 0, 1, 1)), (4, 4))
    assert apply_random_resized_crop(torch.zeros(1, 0, 8, 8), _plan((0, 0, 8, 8)), (4, 4)).shape == (1, 0, 4, 4)


def test_p_zero_keeps_image_sizes_that_float32_cannot_represent() -> None:
    boxes = _draw(2, 1, 2**24 + 1, p=0.0).boxes
    assert boxes.tolist() == [[0, 0, 1, 2**24 + 1]] * 2


def test_a_crop_at_the_last_column_of_a_huge_image_reads_that_column() -> None:
    width = 2**24 + 4
    values = torch.zeros(1, 1, 1, width)
    values[..., -1] = 1.0
    result = apply_random_resized_crop(values, _plan((0, width - 1, 1, 1)), (1, 1))
    assert result.item() == 1.0
