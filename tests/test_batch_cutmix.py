"""Behavior and CUDA contracts for batch CutMix."""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import patch

import pytest
import torch

import albumentations.batch.cutmix as cutting
import albumentations.batch.mixup as mixing
from albumentations.batch import CutMixPlan, _sampling, apply_cutmix, apply_mixup, sample_cutmix
from albumentations.batch.mixup import MixingMode

CPU = torch.device("cpu")


def _draw(batch_size: int, height: int, width: int, *, mode: MixingMode = "pair", alpha: float = 1.0) -> CutMixPlan:
    return sample_cutmix(
        batch_size=batch_size,
        alpha=alpha,
        height=height,
        width=width,
        device=CPU,
        generator=torch.Generator().manual_seed(137),
        mode=mode,
    )


def _pasted(values: torch.Tensor, plan: CutMixPlan) -> torch.Tensor:
    result = values.clone()
    for row, donor in enumerate(plan.permutation.tolist()):
        top, bottom, left, right = plan.boxes[row].tolist()
        result[row, ..., top:bottom, left:right] = values[donor, ..., top:bottom, left:right]
    return result


@pytest.mark.parametrize("mode", ["pair", "element", "batch"])
def test_cutmix_uses_one_sampling_section_for_donors_and_centers(mode: MixingMode) -> None:
    # Exercise the CUDA synchronization policy on CPU without changing the actual random draws.
    draws: list[str] = []
    randperm, rand = torch.randperm, torch.rand

    def donors(*args: Any, **kwargs: Any) -> torch.Tensor:
        assert _sampling._CUDA_SAMPLE_LOCK.locked()
        draws.append("donors")
        return randperm(*args, **kwargs)

    def centers(*args: Any, **kwargs: Any) -> torch.Tensor:
        assert _sampling._CUDA_SAMPLE_LOCK.locked()
        draws.append("centers")
        return rand(*args, **kwargs)

    with (
        patch.object(cutting, "_is_cuda_generator", return_value=True) as lock,
        patch.object(mixing, "_sample_cuda_mixup", side_effect=AssertionError("nested acquisition")),
        patch.object(torch, "randperm", donors),
        patch.object(torch, "rand", centers),
    ):
        _draw(5, 11, 13, mode=mode)
    lock.assert_called_once()
    assert draws == ["donors", "centers"]
    assert not _sampling._CUDA_SAMPLE_LOCK.locked()


@pytest.mark.parametrize(
    ("batch_size", "alpha", "mode"),
    [(0, 1.0, "pair"), (4, 0.0, "batch"), (5, float("inf"), "element"), (4, 1.0, "unknown")],
)
def test_cutmix_validates_before_sampling(batch_size: int, alpha: float, mode: MixingMode) -> None:
    generator = torch.Generator().manual_seed(137)
    before = generator.get_state()
    with (
        patch.object(cutting, "_is_cuda_generator", side_effect=AssertionError),
        pytest.raises(ValueError, match="Mixing"),
    ):
        sample_cutmix(
            batch_size=batch_size, alpha=alpha, height=11, width=13, device=CPU, generator=generator, mode=mode
        )
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize("mode", ["pair", "element", "batch"])
@pytest.mark.parametrize("shape", [(5, 3, 11, 13), (4, 9, 7), (3, 2, 4, 6, 5)])
def test_cutmix_pastes_the_donor_box_and_reports_the_surviving_area(mode: MixingMode, shape: tuple[int, ...]) -> None:
    values = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    height, width = shape[-2:]
    plan = _draw(shape[0], height, width, mode=mode)
    assert torch.equal(apply_cutmix(values, plan), _pasted(values, plan))
    bottom, top = plan.boxes[:, 1], plan.boxes[:, 0]
    right, left = plan.boxes[:, 3], plan.boxes[:, 2]
    area = ((bottom - top) * (right - left)).float() / (height * width)
    torch.testing.assert_close(plan.lambdas, 1 - area)
    assert bool(
        (
            (plan.boxes[:, 0] >= 0)
            & (plan.boxes[:, 1] <= height)
            & (plan.boxes[:, 2] >= 0)
            & (plan.boxes[:, 3] <= width)
        ).all()
    )


def test_cutmix_draws_are_reproducible_and_batch_mode_shares_one_box() -> None:
    first, second = _draw(6, 16, 16, mode="batch"), _draw(6, 16, 16, mode="batch")
    assert torch.equal(first.boxes, second.boxes)
    assert torch.equal(first.permutation, second.permutation)
    assert (first.boxes == first.boxes[0]).all()


def test_cutmix_leaves_an_unpaired_sample_untouched() -> None:
    plan = _draw(3, 8, 8)
    fixed = int(torch.nonzero(plan.permutation == torch.arange(3), as_tuple=False).item())
    assert plan.lambdas[fixed] == 1
    assert plan.boxes[fixed, 1] - plan.boxes[fixed, 0] == 0 or plan.boxes[fixed, 3] - plan.boxes[fixed, 2] == 0


def test_cutmix_does_not_modify_its_input_and_mixes_labels_with_apply_mixup() -> None:
    values = torch.rand(4, 3, 9, 9)
    original = values.clone()
    plan = _draw(4, 9, 9)
    apply_cutmix(values, plan)
    assert torch.equal(values, original)
    labels = apply_mixup(torch.eye(4), plan)
    torch.testing.assert_close(labels.sum(dim=1), torch.ones(4))
    torch.testing.assert_close(labels.diagonal(), plan.lambdas)


def test_cutmix_rejects_a_nonpositive_image_size() -> None:
    with pytest.raises(ValueError, match="CutMix"):
        _draw(2, 0, 4)


@pytest.mark.parametrize("shape", [(), (4,), (2, 4), (3, 4, 4)])
def test_cutmix_rejects_batches_that_do_not_match_the_plan(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="CutMix"):
        apply_cutmix(torch.zeros(shape), _draw(2, 4, 4))


def test_cpu_batches_never_reach_the_cuda_kernel() -> None:
    plan = _draw(2, 4, 4)
    with patch.object(cutting, "_cuda_cutmix_module") as module:
        apply_cutmix(torch.zeros(2, 1, 4, 4), plan)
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


def _cuda_plan(batch_size: int, height: int, width: int, mode: MixingMode = "pair") -> CutMixPlan:
    generator = torch.Generator(device="cuda").manual_seed(137)
    return sample_cutmix(
        batch_size=batch_size,
        alpha=1.0,
        height=height,
        width=width,
        device=torch.device("cuda"),
        generator=generator,
        mode=mode,
    )


def _unfused(values: torch.Tensor, plan: CutMixPlan) -> torch.Tensor:
    with patch.object(cutting, "_cuda_cutmix_module", return_value=None):
        return apply_cutmix(values, plan)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.int16, torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("shape", [(1, 3, 5, 7), (7, 3, 33, 31), (16, 3, 64, 64), (4, 2, 3, 9, 17), (3, 40, 50)])
@pytest.mark.parametrize("mode", ["pair", "element", "batch"])
@pytest.mark.parametrize("permutation_dtype", [torch.int32, torch.int64])
def test_cutmix_cuda_matches_the_unfused_paste(
    dtype: torch.dtype, shape: tuple[int, ...], mode: MixingMode, permutation_dtype: torch.dtype
) -> None:
    values = (torch.rand(shape, device="cuda") * 100).to(dtype)
    drawn = _cuda_plan(shape[0], shape[-2], shape[-1], mode)
    plan = CutMixPlan(drawn.permutation.to(permutation_dtype), drawn.lambdas, drawn.boxes)
    cuda = pytest.importorskip("albumentations.batch._cutmix_cuda")
    with patch.object(cuda, "cutmix", wraps=cuda.cutmix) as fused:
        actual = apply_cutmix(values, plan)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(values, plan))


@pytest.mark.usefixtures("triton_cuda")
def test_cutmix_cuda_allocates_only_the_result() -> None:
    values = torch.randint(0, 255, (16, 3, 128, 128), device="cuda", dtype=torch.uint8)
    plan = _cuda_plan(16, 128, 128)
    apply_cutmix(values, plan)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = apply_cutmix(values, plan)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= result.numel() * result.element_size() + 4096


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(("donors", "valid"), [([2, 0, -3], True), ([3, 0, 1], False), ([0, 1, -4], False)])
def test_cutmix_cuda_reports_donors_outside_the_batch_through_a_device_assertion(
    donors: list[int], valid: bool
) -> None:
    values = torch.zeros((3, 1, 8, 8), device="cuda", dtype=torch.uint8)
    boxes = torch.tensor([[0, 8, 0, 8]] * 3, device="cuda", dtype=torch.int32)
    plan = CutMixPlan(torch.tensor(donors, device="cuda"), torch.full((3,), 0.5, device="cuda"), boxes)
    cuda = pytest.importorskip("albumentations.batch._cutmix_cuda")
    with patch.object(cuda.torch, "_assert_async") as assertion:
        apply_cutmix(values, plan)
    torch.cuda.synchronize()
    assertion.assert_called_once()
    assert bool(assertion.call_args.args[0].item()) is valid


@pytest.mark.usefixtures("triton_cuda")
def test_cutmix_cuda_falls_back_on_compilation_failure_and_for_strided_inputs() -> None:
    values = torch.randint(0, 255, (4, 3, 8, 16), device="cuda", dtype=torch.uint8)
    plan = _cuda_plan(4, 8, 8)
    cuda = pytest.importorskip("albumentations.batch._cutmix_cuda")
    error = cuda.COMPILATION_ERRORS[0](None, None, "Unable to compile")
    with patch.object(cuda, "cutmix", side_effect=error) as fused:
        actual = apply_cutmix(values[..., ::2], plan)
    fused.assert_not_called()
    assert torch.equal(actual, _unfused(values[..., ::2], plan))
    with patch.object(cuda, "cutmix", side_effect=error) as fused:
        actual = apply_cutmix(values, plan)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(values, plan))


def test_cutmix_clips_boxes_to_the_image() -> None:
    values = torch.arange(2 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8)
    boxes = torch.tensor([[-3, 2, -5, 3], [6, 12, 6, 12]], dtype=torch.int32)
    plan = CutMixPlan(torch.tensor([1, 0]), torch.full((2,), 0.5), boxes)
    expected = values.clone()
    expected[0, :, 0:2, 0:3] = values[1, :, 0:2, 0:3]
    expected[1, :, 6:8, 6:8] = values[0, :, 6:8, 6:8]
    assert torch.equal(apply_cutmix(values, plan), expected)


@pytest.mark.usefixtures("triton_cuda")
def test_cutmix_cuda_clips_boxes_to_the_image_like_the_unfused_path() -> None:
    values = torch.rand((4, 2, 8, 8), device="cuda")
    boxes = torch.tensor(
        [[-3, -1, 0, 2], [-2, 2, -5, 3], [6, 12, 6, 12], [9, 12, 0, 8]], dtype=torch.int32, device="cuda"
    )
    plan = CutMixPlan(torch.tensor([1, 2, 3, 0], device="cuda"), torch.full((4,), 0.5, device="cuda"), boxes)
    assert torch.equal(apply_cutmix(values, plan), _unfused(values, plan))
