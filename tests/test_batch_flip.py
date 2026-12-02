"""Per-sample geometry, shared decisions, and device-side execution of batch flips."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

import albumentations as A
from albumentations.batch import FlipPlan, apply_flip_, sample_flip
from albumentations.batch import _flip_cuda as cuda_flip

if TYPE_CHECKING:
    from albumentations.batch.flip import FlipDirection


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ]
)
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


@pytest.mark.parametrize(("direction", "transform"), [("horizontal", A.HorizontalFlip), ("vertical", A.VerticalFlip)])
def test_flip_matches_individual_compose_calls(device: torch.device, direction: FlipDirection, transform: type) -> None:
    images = torch.arange(4 * 3 * 3 * 5, dtype=torch.uint8, device=device).reshape(4, 3, 3, 5)
    flags = [True, False, False, True]
    reference = A.Compose([transform(p=1)])
    expected = []
    for image, chosen in zip(images.cpu().permute(0, 2, 3, 1).numpy(), flags, strict=True):
        expected.append(reference(image=image)["image"] if chosen else image.copy())
    assert apply_flip_(images, FlipPlan(direction, torch.tensor(flags, device=device))) is images
    np.testing.assert_array_equal(images.cpu().permute(0, 2, 3, 1).numpy(), np.stack(expected))


def test_independent_decision_per_sample(device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    expected = torch.rand(32, device=device, generator=torch.Generator(device=device).manual_seed(137)) < 0.5
    plan = sample_flip(batch_size=32, direction="horizontal", device=expected.device, generator=generator)
    assert expected.any() and not expected.all()
    assert torch.equal(plan.selected, expected)


@pytest.mark.parametrize(("count", "p"), [(0, 0.5), (7, 0.0), (7, 0.25), (7, 1.0)])
def test_explicit_generator_reproduces_draws(device: torch.device, count: int, p: float) -> None:
    first, second, reference = (torch.Generator(device=device).manual_seed(137) for _ in range(3))
    for _ in range(2):
        plans = [
            sample_flip(batch_size=count, direction="vertical", device=device, generator=rng, p=p)
            for rng in (first, second)
        ]
        expected = torch.rand(count, device=device, generator=reference) < p
        assert all(torch.equal(plan.selected, expected) for plan in plans)
    assert torch.equal(first.get_state(), reference.get_state())


def test_images_and_smaller_masks_share_a_plan(device: torch.device) -> None:
    masks = torch.tensor([[[1, 0, 0]], [[0, 1, 1]]], dtype=torch.bool, device=device)
    plan = FlipPlan("horizontal", masks[:, 0, 0])
    images = torch.arange(3 * 5, device=device).repeat(2, 1).reshape(2, 1, 3, 5)
    original = images.clone()
    apply_flip_(masks, plan)
    apply_flip_(images, plan)
    assert masks.tolist() == [[[False, False, True]], [[False, True, True]]]
    assert torch.equal(images[0], original[0].flip((-1,)))
    assert torch.equal(images[1], original[1])


@pytest.mark.parametrize(("direction", "axis"), [("horizontal", -1), ("vertical", -2)])
@pytest.mark.parametrize("layout", ["contiguous", "width_step", "transposed_planes"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bool, torch.float16, torch.float32, torch.int64])
def test_flip_6d_volumes(
    device: torch.device, direction: FlipDirection, axis: int, layout: str, dtype: torch.dtype
) -> None:
    shape = (3, 2, 3, 2, 5, 14 if layout == "width_step" else 7)
    raw = torch.arange(math.prod(shape), device=device).reshape(shape) % 11
    parent = raw < 4 if dtype == torch.bool else raw.to(dtype)
    expected = parent.clone()
    values, target = parent, expected
    if layout == "width_step":
        values, target = parent[..., 1::2], expected[..., 1::2]
    elif layout == "transposed_planes":
        values, target = parent.transpose(1, 2), expected.transpose(1, 2)
    flags = torch.tensor([False, True, True, False, False, True], device=device)[1::2]
    for index in (0, 2):
        target[index].copy_(values[index].flip((axis,)))
    assert apply_flip_(values, FlipPlan(direction, flags)) is values
    assert torch.equal(parent, expected)


@pytest.mark.parametrize("use_fallback", [False, True], ids=["automatic", "pytorch"])
@pytest.mark.parametrize(("direction", "axis"), [("horizontal", -1), ("vertical", -2)])
def test_cuda_6d_without_host_sync(
    monkeypatch: pytest.MonkeyPatch, use_fallback: bool, direction: FlipDirection, axis: int
) -> None:
    require_native = os.environ.get("ALBU_TEST_REQUIRE_CUDA_FLIP") == "1"
    if not torch.cuda.is_available():
        if require_native:
            pytest.fail("The native flip profile requires CUDA")
        pytest.skip("CUDA required")
    values = torch.arange(4 * 2 * 3 * 2 * 16 * 32, device="cuda").to(torch.uint8).view(4, 2, 3, 2, 16, 32)
    original = values.clone()
    generator = torch.Generator(device="cuda").manual_seed(137)
    if use_fallback:
        monkeypatch.setattr(cuda_flip, "get_runtime", lambda _device: None)
    runtime = cuda_flip.get_runtime(values.device)
    if not use_fallback and require_native:
        assert runtime is not None
    # Warm the kernel before enabling sync-debug and measuring tensor allocations.
    warmup = FlipPlan(direction, torch.zeros(4, device="cuda", dtype=torch.bool))
    apply_flip_(values, warmup)
    previous_sync = torch.cuda.get_sync_debug_mode()
    previous_determinism = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_sync_debug_mode("error")
        plan = sample_flip(batch_size=4, direction=direction, device="cuda", generator=generator)
        plan.selected[0] = True
        plan.selected[1] = False
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        assert apply_flip_(values, plan) is values
        peak = torch.cuda.max_memory_allocated() - allocated
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync)
        torch.set_deterministic_debug_mode(previous_determinism)
    assert peak <= (0 if runtime is not None else values[0].nbytes)
    expected = torch.where(plan.selected.view(-1, 1, 1, 1, 1, 1), original.flip((axis,)), original)
    assert torch.equal(values, expected)
