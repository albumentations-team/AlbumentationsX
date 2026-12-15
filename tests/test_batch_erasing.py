"""Behavior and CUDA contracts for batch random erasing."""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import patch

import pytest
import torch

from albumentations.batch import ErasingPlan, apply_erasing, erasing, sample_coarse_dropout, sample_erasing

CPU = torch.device("cpu")


def _draw(
    batch_size: int,
    height: int,
    width: int,
    *,
    p: float = 1.0,
    scale: tuple[float, float] = (0.02, 0.33),
    ratio: tuple[float, float] = (0.3, 3.3),
) -> ErasingPlan:
    return sample_erasing(
        batch_size=batch_size,
        height=height,
        width=width,
        device=CPU,
        generator=torch.Generator().manual_seed(137),
        scale=scale,
        ratio=ratio,
        p=p,
    )


def _erased(values: torch.Tensor, plan: ErasingPlan, fill: float) -> torch.Tensor:
    result = values.clone()
    for row, (top, bottom, left, right) in enumerate(plan.boxes.tolist()):
        result[row, ..., top:bottom, left:right] = fill
    return result


@pytest.mark.parametrize("shape", [(6, 3, 17, 23), (5, 9, 7), (3, 2, 4, 6, 5)])
def test_erasing_fills_the_boxes_and_keeps_every_box_inside_the_image(shape: tuple[int, ...]) -> None:
    values = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) + 1
    height, width = shape[-2:]
    plan = _draw(shape[0], height, width)
    assert torch.equal(apply_erasing(values, plan, fill=-1.0), _erased(values, plan, -1.0))
    top, bottom, left, right = plan.boxes.unbind(dim=1)
    assert bool(((top >= 0) & (bottom <= height) & (left >= 0) & (right <= width)).all())
    assert bool(((bottom > top) & (right > left)).all())


def test_erasing_area_follows_the_requested_scale_range() -> None:
    plan = _draw(2000, 64, 64, scale=(0.1, 0.2), ratio=(1.0, 1.0))
    top, bottom, left, right = plan.boxes.unbind(dim=1)
    fraction = ((bottom - top) * (right - left)).float() / (64 * 64)
    assert fraction.min().item() >= 0.09
    assert fraction.max().item() <= 0.21


@pytest.mark.parametrize(("p", "erased"), [(0.0, False), (1.0, True)])
def test_erasing_probability_extremes_select_all_or_none(p: float, erased: bool) -> None:
    values = torch.ones(8, 1, 16, 16)
    result = apply_erasing(values, _draw(8, 16, 16, p=p), fill=0.0)
    assert bool((result == 0).any(dim=(1, 2, 3)).all()) is erased
    assert bool((result == 0).any()) is erased


def test_erasing_draws_are_reproducible_and_the_input_is_not_modified() -> None:
    first, second = _draw(6, 16, 16, p=0.5), _draw(6, 16, 16, p=0.5)
    assert torch.equal(first.boxes, second.boxes)
    values = torch.rand(6, 3, 16, 16)
    original = values.clone()
    apply_erasing(values, first)
    assert torch.equal(values, original)


@pytest.mark.parametrize(
    ("dtype", "fill"),
    [(torch.uint8, 255), (torch.uint8, 0), (torch.int16, -7), (torch.float16, 0.1), (torch.bfloat16, 0.3)],
)
def test_erasing_converts_the_fill_to_the_input_dtype(dtype: torch.dtype, fill: float) -> None:
    values = torch.ones(3, 1, 8, 8, dtype=dtype)
    plan = _draw(3, 8, 8)
    assert torch.equal(apply_erasing(values, plan, fill=fill), _erased(values, plan, fill))


@pytest.mark.parametrize("bound", [torch.finfo(torch.float32).tiny, 1.0])
def test_erasing_extreme_accepted_ranges_give_nonempty_boxes(bound: float) -> None:
    plan = _draw(64, 32, 32, scale=(bound, bound), ratio=(bound, 1 / bound))
    top, bottom, left, right = plan.boxes.unbind(dim=1)
    assert bool(((top >= 0) & (bottom <= 32) & (left >= 0) & (right <= 32) & (bottom > top) & (right > left)).all())


def test_erasing_draws_do_not_depend_on_the_global_default_dtype() -> None:
    expected = _draw(4, 1024, 1024, scale=(0.25, 0.25), ratio=(1.0, 1.0), p=1.0)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        actual = _draw(4, 1024, 1024, scale=(0.25, 0.25), ratio=(1.0, 1.0), p=1.0)
    finally:
        torch.set_default_dtype(previous)
    assert torch.equal(actual.boxes, expected.boxes)
    assert bool(
        ((actual.boxes[:, 1] - actual.boxes[:, 0] == 512) & (actual.boxes[:, 3] - actual.boxes[:, 2] == 512)).all()
    )


@pytest.mark.parametrize(
    ("box", "rows", "columns"),
    [
        ([-3, -1, 0, 2], slice(0, 0), slice(0, 2)),
        ([-2, 2, -5, 3], slice(0, 2), slice(0, 3)),
        ([6, 12, 6, 12], slice(6, 8), slice(6, 8)),
        ([9, 12, 0, 8], slice(8, 8), slice(0, 8)),
    ],
)
def test_erasing_clips_boxes_to_the_image(box: list[int], rows: slice, columns: slice) -> None:
    values = torch.ones(1, 1, 8, 8)
    plan = ErasingPlan(torch.tensor([box], dtype=torch.int32))
    expected = values.clone()
    expected[0, :, rows, columns] = 0
    assert torch.equal(apply_erasing(values, plan), expected)


@pytest.mark.parametrize(("dtype", "fill"), [(torch.float16, 100000.0), (torch.bfloat16, 1e39), (torch.float32, -1e39)])
def test_erasing_rejects_a_finite_fill_outside_a_floating_dtype(dtype: torch.dtype, fill: float) -> None:
    with pytest.raises(ValueError, match="Erasing"):
        apply_erasing(torch.ones(2, 1, 4, 4, dtype=dtype), _draw(2, 4, 4), fill=fill)


@pytest.mark.parametrize("fill", [65504.0, -65504.0, float("inf"), float("-inf")])
def test_erasing_accepts_representable_and_infinite_floating_fills(fill: float) -> None:
    values = torch.ones(2, 1, 4, 4, dtype=torch.float16)
    plan = _draw(2, 4, 4)
    assert torch.equal(apply_erasing(values, plan, fill=fill), _erased(values, plan, fill))


@pytest.mark.parametrize("fill", [256, -1, 1.5])
def test_erasing_rejects_a_fill_that_does_not_fit_an_integer_dtype(fill: float) -> None:
    with pytest.raises(ValueError, match="Erasing"):
        apply_erasing(torch.ones(2, 1, 4, 4, dtype=torch.uint8), _draw(2, 4, 4), fill=fill)


@pytest.mark.parametrize("shape", [(), (4,), (2, 4), (3, 4, 4)])
def test_erasing_rejects_batches_that_do_not_match_the_plan(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="Erasing"):
        apply_erasing(torch.zeros(shape), _draw(2, 4, 4))


@pytest.mark.parametrize(
    "arguments",
    [
        {"batch_size": 0},
        {"height": 0},
        {"width": 0},
        {"scale": (0.0, 0.5)},
        {"scale": (0.5, 0.2)},
        {"scale": (0.1, 1.5)},
        {"ratio": (0.0, 2.0)},
        {"ratio": (3.0, 1.0)},
        {"scale": (1e-100, 1e-100)},
        {"ratio": (1e-100, 1e-100)},
        {"ratio": (1e100, 1e100)},
        {"ratio": (1.0, float("inf"))},
        {"ratio": (float("inf"), float("inf"))},
        {"scale": (float("nan"), 0.5)},
        {"p": 1.5},
    ],
)
def test_erasing_rejects_invalid_sampling_arguments(arguments: dict[str, Any]) -> None:
    keyword: dict[str, Any] = {
        "batch_size": 2,
        "height": 8,
        "width": 8,
        "device": CPU,
        "generator": torch.Generator(),
    } | arguments
    with pytest.raises(ValueError, match="Erasing"):
        sample_erasing(**keyword)


def test_cpu_batches_never_reach_the_cuda_kernel() -> None:
    with patch.object(erasing, "_cuda_erasing_module") as module:
        apply_erasing(torch.zeros(2, 1, 4, 4), _draw(2, 4, 4))
    module.assert_not_called()


def _dropout(batch_size: int, height: int, width: int, **arguments: Any) -> ErasingPlan:
    keyword: dict[str, Any] = {"p": 1.0} | arguments
    return sample_coarse_dropout(
        batch_size=batch_size,
        height=height,
        width=width,
        device=CPU,
        generator=torch.Generator().manual_seed(137),
        **keyword,
    )


def _erased_holes(values: torch.Tensor, plan: ErasingPlan, fill: float) -> torch.Tensor:
    result = values.clone()
    for row, sample_boxes in enumerate(plan.boxes.tolist()):
        for top, bottom, left, right in sample_boxes:
            result[row, ..., top:bottom, left:right] = fill
    return result


@pytest.mark.parametrize("shape", [(6, 3, 17, 23), (5, 9, 7), (3, 2, 4, 6, 5)])
def test_coarse_dropout_fills_every_hole(shape: tuple[int, ...]) -> None:
    values = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) + 1
    plan = _dropout(shape[0], shape[-2], shape[-1], num_holes=(2, 5))
    assert plan.boxes.shape == (shape[0], 5, 4)
    assert torch.equal(apply_erasing(values, plan, fill=-1.0), _erased_holes(values, plan, -1.0))


def test_coarse_dropout_hole_counts_and_sizes_follow_the_ranges() -> None:
    plan = _dropout(500, 40, 60, num_holes=(2, 4), hole_height=(0.1, 0.2), hole_width=(0.25, 0.5))
    top, bottom, left, right = plan.boxes.unbind(dim=-1)
    used = bottom > top
    assert set(used.sum(dim=1).tolist()) == {2, 3, 4}
    assert bool(((top >= 0) & (bottom <= 40) & (left >= 0) & (right <= 60)).all())
    assert (bottom - top)[used].min().item() >= 4
    assert (bottom - top)[used].max().item() <= 8
    assert (right - left)[used].min().item() >= 15
    assert (right - left)[used].max().item() <= 30


@pytest.mark.parametrize(("p", "dropped"), [(0.0, False), (1.0, True)])
def test_coarse_dropout_probability_extremes_select_all_or_none(p: float, dropped: bool) -> None:
    result = apply_erasing(torch.ones(8, 1, 16, 16), _dropout(8, 16, 16, p=p))
    assert bool((result == 0).any()) is dropped


@pytest.mark.parametrize(
    "arguments",
    [
        {"num_holes": (0, 3)},
        {"num_holes": (4, 2)},
        {"hole_height": (0.0, 0.5)},
        {"hole_width": (0.5, 0.2)},
        {"hole_height": (0.1, 1.5)},
        {"p": -0.1},
    ],
)
def test_coarse_dropout_rejects_invalid_arguments(arguments: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Coarse dropout"):
        _dropout(2, 8, 8, **arguments)


@pytest.mark.parametrize("box_shape", [(0, 4), (0, 3, 4)])
def test_erasing_keeps_empty_batches(box_shape: tuple[int, ...]) -> None:
    values = torch.ones(0, 1, 4, 4)
    result = apply_erasing(values, ErasingPlan(torch.zeros(box_shape, dtype=torch.int32)))
    assert result.shape == values.shape


def test_erasing_rejects_plans_with_the_wrong_box_shape() -> None:
    for boxes in (torch.zeros(2, 3, dtype=torch.int32), torch.zeros(2, 2, 2, 4, dtype=torch.int32)):
        with pytest.raises(ValueError, match="Erasing"):
            apply_erasing(torch.zeros(2, 1, 4, 4), ErasingPlan(boxes))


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


def _cuda_plan(batch_size: int, height: int, width: int) -> ErasingPlan:
    return sample_erasing(
        batch_size=batch_size,
        height=height,
        width=width,
        device=torch.device("cuda"),
        generator=torch.Generator(device="cuda").manual_seed(137),
        p=0.7,
    )


def _unfused(values: torch.Tensor, plan: ErasingPlan, fill: float) -> torch.Tensor:
    with patch.object(erasing, "_cuda_erasing_module", return_value=None):
        return apply_erasing(values, plan, fill=fill)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "fill"),
    [
        (torch.uint8, 255),
        (torch.int16, -7),
        (torch.int64, 3),
        (torch.float16, 0.1),
        (torch.bfloat16, 0.3),
        (torch.float32, -0.7),
        (torch.float64, 1e-3),
    ],
)
@pytest.mark.parametrize("shape", [(1, 3, 5, 7), (7, 3, 33, 31), (16, 3, 64, 64), (4, 2, 3, 9, 17), (3, 40, 50)])
def test_erasing_cuda_matches_the_unfused_fill(dtype: torch.dtype, fill: float, shape: tuple[int, ...]) -> None:
    values = (torch.rand(shape, device="cuda") * 100).to(dtype)
    plan = _cuda_plan(shape[0], shape[-2], shape[-1])
    cuda = pytest.importorskip("albumentations.batch._erasing_cuda")
    with patch.object(cuda, "erase", wraps=cuda.erase) as fused:
        actual = apply_erasing(values, plan, fill=fill)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(values, plan, fill))


@pytest.mark.usefixtures("triton_cuda")
def test_erasing_cuda_allocates_only_the_result() -> None:
    values = torch.randint(0, 255, (16, 3, 128, 128), device="cuda", dtype=torch.uint8)
    plan = _cuda_plan(16, 128, 128)
    apply_erasing(values, plan)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = apply_erasing(values, plan)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= result.numel() * result.element_size() + 4096


@pytest.mark.usefixtures("triton_cuda")
def test_erasing_cuda_falls_back_on_compilation_failure_and_for_strided_inputs() -> None:
    values = torch.randint(0, 255, (4, 3, 8, 16), device="cuda", dtype=torch.uint8)
    plan = _cuda_plan(4, 8, 8)
    cuda = pytest.importorskip("albumentations.batch._erasing_cuda")
    error = cuda.COMPILATION_ERRORS[0](None, None, "Unable to compile")
    with patch.object(cuda, "erase", side_effect=error) as fused:
        actual = apply_erasing(values[..., ::2], plan)
    fused.assert_not_called()
    assert torch.equal(actual, _unfused(values[..., ::2], plan, 0.0))
    with patch.object(cuda, "erase", side_effect=error) as fused:
        actual = apply_erasing(values, plan)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(values, plan, 0.0))


@pytest.mark.usefixtures("triton_cuda")
def test_erasing_cuda_clips_boxes_to_the_image_like_the_unfused_path() -> None:
    values = torch.rand((4, 2, 8, 8), device="cuda")
    boxes = torch.tensor(
        [[-3, -1, 0, 2], [-2, 2, -5, 3], [6, 12, 6, 12], [9, 12, 0, 8]], dtype=torch.int32, device="cuda"
    )
    plan = ErasingPlan(boxes)
    assert torch.equal(apply_erasing(values, plan, fill=-1.0), _unfused(values, plan, -1.0))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "fill"), [(torch.float16, 65504.0), (torch.float16, float("inf")), (torch.bfloat16, -1e30)]
)
def test_erasing_cuda_and_the_unfused_path_share_one_fill_conversion(dtype: torch.dtype, fill: float) -> None:
    values = torch.rand((3, 1, 16, 16), device="cuda").to(dtype)
    plan = _cuda_plan(3, 16, 16)
    assert torch.equal(apply_erasing(values, plan, fill=fill), _unfused(values, plan, fill))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 3, 5, 7), (7, 3, 33, 31), (16, 3, 64, 64), (3, 40, 50)])
@pytest.mark.parametrize("holes", [(1, 1), (1, 8), (16, 32)])
def test_coarse_dropout_cuda_matches_the_unfused_fill(
    dtype: torch.dtype,
    shape: tuple[int, ...],
    holes: tuple[int, int],
) -> None:
    values = (torch.rand(shape, device="cuda") * 100).to(dtype)
    plan = sample_coarse_dropout(
        batch_size=shape[0],
        height=shape[-2],
        width=shape[-1],
        device=torch.device("cuda"),
        generator=torch.Generator(device="cuda").manual_seed(137),
        num_holes=holes,
        p=0.8,
    )
    cuda = pytest.importorskip("albumentations.batch._erasing_cuda")
    with patch.object(cuda, "erase", wraps=cuda.erase) as fused:
        actual = apply_erasing(values, plan, fill=3)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(values, plan, 3))


@pytest.mark.usefixtures("triton_cuda")
def test_coarse_dropout_cuda_allocates_only_the_result() -> None:
    values = torch.randint(0, 255, (16, 3, 128, 128), device="cuda", dtype=torch.uint8)
    plan = sample_coarse_dropout(
        batch_size=16,
        height=128,
        width=128,
        device=torch.device("cuda"),
        generator=torch.Generator(device="cuda").manual_seed(137),
        num_holes=(8, 8),
        p=1.0,
    )
    apply_erasing(values, plan)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = apply_erasing(values, plan)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= result.numel() * result.element_size() + 4096
