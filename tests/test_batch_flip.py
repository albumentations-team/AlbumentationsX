"""Geometry, sampling, and storage contracts for flips of collated batches."""

from __future__ import annotations

import gc
import math
import os
import tracemalloc
from functools import cache
from pathlib import Path
from threading import local
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils._triton import has_triton

import albumentations as A
import albumentations.batch._flip_rtc as rtc
import albumentations.batch._flip_strided as strided
import albumentations.batch.flip as flipping
from albumentations.batch import FlipPlan, apply_flip_, sample_flip
from tests.helpers.tensor_memory import measure_peak_tensor_bytes

if TYPE_CHECKING:
    from collections.abc import Callable

    from albumentations.batch.flip import FlipDirection


RASTER_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


@pytest.mark.parametrize(("direction", "transform"), [("horizontal", A.HorizontalFlip), ("vertical", A.VerticalFlip)])
def test_flip_matches_individual_compose_calls(direction: FlipDirection, transform: type) -> None:
    images = torch.arange(4 * 3 * 3 * 5, dtype=torch.uint8).reshape(4, 3, 3, 5)
    masks = images[:, 0].clone()
    original_images, original_masks = images.clone(), masks.clone()
    plan = FlipPlan(direction, torch.tensor([True, False, False, True]))
    reference = A.Compose([transform(p=1)])
    assert apply_flip_(images, plan) is images
    assert apply_flip_(masks, plan) is masks
    for index, chosen in enumerate([True, False, False, True]):
        image = original_images[index].permute(1, 2, 0).numpy()
        mask = original_masks[index].numpy()
        expected = reference(image=image, mask=mask) if chosen else {"image": image, "mask": mask}
        np.testing.assert_array_equal(images[index].permute(1, 2, 0).numpy(), expected["image"])
        np.testing.assert_array_equal(masks[index].numpy(), expected["mask"])
    apply_flip_(images, plan)
    apply_flip_(masks, plan)
    assert torch.equal(images, original_images)
    assert torch.equal(masks, original_masks)


@pytest.fixture(
    params=[
        torch.device("cpu"),
        pytest.param(
            torch.device("cuda", 0), marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
    ids=["cpu", "cuda"],
)
def device(request: pytest.FixtureRequest) -> torch.device:
    return request.param


@pytest.fixture(params=["horizontal", "vertical"])
def direction(request: pytest.FixtureRequest) -> FlipDirection:
    return request.param


@pytest.fixture(scope="module")
def cuda_flip_available() -> bool:
    require_native = os.environ.get("ALBU_TEST_REQUIRE_CUDA_FLIP") == "1"
    if not torch.cuda.is_available():
        if require_native:
            pytest.fail("The native Batch Flip test profile requires CUDA")
        pytest.skip("CUDA required")
    values = torch.arange(2, dtype=torch.uint8, device="cuda").view(1, 1, 2)
    available = strided.try_flip(values, torch.ones(1, dtype=torch.bool, device="cuda"), -1)
    if require_native and not available:
        pytest.fail("The native Batch Flip test profile requires a working runtime kernel")
    if available:
        assert values.flatten().tolist() == [1, 0]
    return available


@pytest.fixture
def native_cuda_flip(cuda_flip_available: bool) -> None:
    if not cuda_flip_available:
        pytest.skip("Native CUDA flip kernel unavailable")


@pytest.fixture(scope="module")
def cuda_inductor() -> None:
    if not torch.cuda.is_available() or not has_triton():
        pytest.skip("CUDA Inductor requires a usable Triton backend")


def _reverse(values: torch.Tensor, direction: FlipDirection) -> torch.Tensor:
    axis = -1 if direction == "horizontal" else -2
    positions = torch.arange(values.size(axis) - 1, -1, -1, device=values.device)
    return values.index_select(axis, positions)


def test_two_plans_align_images_volumes_and_lower_resolution_masks(device: torch.device) -> None:
    horizontal = FlipPlan("horizontal", torch.tensor([False, True, False, True], device=device))
    vertical = FlipPlan("vertical", torch.tensor([False, False, True, True], device=device))
    for shape in [(4, 3, 5), (4, 2, 6, 10), (4, 2, 3, 4, 7)]:
        values = torch.arange(np.prod(shape), device=device).reshape(shape)
        original = values.clone()
        apply_flip_(values, horizontal)
        apply_flip_(values, vertical)
        for index in range(4):
            expected = original[index]
            if index in (1, 3):
                expected = _reverse(expected, "horizontal")
            if index in (2, 3):
                expected = _reverse(expected, "vertical")
            assert torch.equal(values[index], expected)
        apply_flip_(values, horizontal)
        apply_flip_(values, vertical)
        assert torch.equal(values, original)


@pytest.mark.parametrize("shape", [(0, 2, 3), (2, 0, 3), (2, 3, 0), (2, 0, 3, 4), (1, 1, 3), (1, 3, 1)])
def test_empty_and_singleton_axes(device: torch.device, direction: FlipDirection, shape: tuple[int, ...]) -> None:
    values = torch.arange(np.prod(shape), device=device).reshape(shape)
    expected = _reverse(values, direction)
    assert apply_flip_(values, FlipPlan(direction, torch.ones(shape[0], device=device, dtype=torch.bool))) is values
    assert torch.equal(values, expected)


@pytest.mark.parametrize("rank", [65, 66])
def test_high_rank_strided_view(device: torch.device, rank: int, direction: FlipDirection) -> None:
    parent = torch.arange(2 * 2 * 2 * 2 * 4 * 5, device=device).reshape(2, 2, 2, 2, 4, 5)
    expected = parent.clone()
    crop = parent[..., 1:3, 1:4]
    values = crop.view((2, 2, 2, 2) + (1,) * (rank - 6) + (2, 3))
    expected[1, ..., 1:3, 1:4] = _reverse(crop[1], direction)
    assert apply_flip_(values, FlipPlan(direction, torch.tensor([False, True], device=device))) is values
    assert torch.equal(parent, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("sample_rank", "use_torch"), [(25, False), (26, False), (26, True)])
@pytest.mark.parametrize("chosen", [False, True])
def test_cuda_flip_uncoalescible_axes(
    sample_rank: int,
    use_torch: bool,
    chosen: bool,
    direction: FlipDirection,
    monkeypatch: pytest.MonkeyPatch,
    cuda_flip_available: bool,
) -> None:
    # Each stride spans the inner axes and differs from twice its neighbor, so PyTorch cannot coalesce them.
    strides = tuple((2 ** (axis + 2) + 1) // 3 for axis in reversed(range(sample_rank)))
    shape = (2,) * sample_rank
    expected = np.arange(1 + sum(strides), dtype=np.uint8)
    storage = torch.from_numpy(expected).to("cuda")
    values = storage.as_strided((1, *shape), (expected.size, *strides))
    if chosen:
        raster = np.ndarray(shape, dtype=np.uint8, buffer=expected, strides=strides)
        raster[...] = np.flip(raster, axis=-1 if direction == "horizontal" else -2)
    plan = FlipPlan(direction, torch.tensor([chosen], device="cuda"))
    if use_torch:
        monkeypatch.setattr(flipping, "try_flip", lambda *_args: False)

    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    previous_sync = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        result = apply_flip_(values, plan)
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync)
    torch.cuda.synchronize()
    limit = 0 if cuda_flip_available and not use_torch else values[0].nbytes
    assert torch.cuda.max_memory_allocated() - allocated <= limit
    assert result is values
    assert torch.equal(storage.cpu(), torch.from_numpy(expected))


@pytest.mark.parametrize("replace", [False, True], ids=["constructor", "assignment"])
def test_plan_snapshots_flags_sharing_target_storage(device: torch.device, replace: bool) -> None:
    storage = torch.tensor([True, False, True, True, False], device=device)
    flags, mask = storage[:2], storage[1:].view(2, 1, 2)
    plan = FlipPlan("horizontal", ~flags if replace else flags)
    if replace:
        plan.selected = flags
    image = torch.tensor([[[10, 20, 30]], [[40, 50, 60]]], device=device)
    apply_flip_(mask, plan)
    apply_flip_(image, plan)
    assert mask.tolist() == [[[True, False]], [[True, False]]]
    assert image.tolist() == [[[30, 20, 10]], [[40, 50, 60]]]
    assert plan.selected.tolist() == [True, False]


@pytest.mark.parametrize(("step", "compiled"), [(1, False), (2, False), (1, True)])
def test_rebinding_selection_view_keeps_plan_flags(device: torch.device, step: int, compiled: bool) -> None:
    original = torch.tensor([[[True, True, False]], [[True, True, False]]], device=device)
    mask = original.repeat_interleave(step, dim=-1)[..., ::step]
    flags = mask[0, 0, 1:]
    plan = FlipPlan("horizontal", flags)
    apply = torch.compile(apply_flip_, backend="eager", fullgraph=device.type == "cuda") if compiled else apply_flip_
    handle = plan.selected
    apply(mask, plan)
    apply(mask, plan)
    handle.set_(flags if step == 1 else torch.from_dlpack(flags))
    image = torch.tensor([[[1, 2]], [[3, 4]]], device=device)
    apply(mask, plan)
    apply(image, plan)
    assert mask.tolist() == [[[False, True, True]], [[True, True, False]]]
    assert image.tolist() == [[[2, 1]], [[3, 4]]]
    assert plan.selected.tolist() == [True, False]
    assert plan.selected is not handle


@pytest.mark.parametrize("mode", ["eager", "dlpack", "compile"])
def test_flip_uses_starting_flags_when_the_raster_shares_their_storage(
    device: torch.device, mode: str, request: pytest.FixtureRequest
) -> None:
    if mode == "compile" and device.type == "cuda":
        request.getfixturevalue("cuda_inductor")
    plan = FlipPlan("horizontal", torch.tensor([True, False], device=device))
    handle = plan.selected
    handle.resize_(11)
    handle.copy_(torch.tensor([1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0], device=device, dtype=torch.bool))
    # Flipping sample zero overwrites the decision for sample one. The crop leaves gaps between pixels and samples.
    mask = handle[1:].view(2, 1, 5)[..., :4:2]
    if mode == "dlpack":
        mask = torch.from_dlpack(mask)
    apply = torch.compile(apply_flip_, fullgraph=device.type == "cuda") if mode == "compile" else apply_flip_
    assert apply(mask, plan).is_set_to(mask)
    assert handle.tolist() == [1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0]
    assert plan.selected.tolist() == [True, True]

    image = torch.tensor([[[1, 2]], [[3, 4]]], device=device)
    apply(image, plan)
    assert image.tolist() == [[[2, 1]], [[4, 3]]]
    apply(mask, plan)
    assert handle.tolist() == [1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0]


def test_editing_public_plan_fields_changes_later_flips(device: torch.device) -> None:
    source = torch.tensor([True, True, False, True], device=device)
    plan = FlipPlan("vertical", source[::2])
    source.fill_(False)
    flags = plan.selected
    assert flags is plan.selected and flags.is_contiguous()
    assert flags.tolist() == [True, False]
    flags[1] = True
    values = torch.arange(8, device=device).reshape(2, 2, 2)
    apply_flip_(values, plan)
    assert values.tolist() == [[[2, 3], [0, 1]], [[6, 7], [4, 5]]]

    plan.direction = "horizontal"
    plan.selected = torch.tensor([False, False, True, False], device=device)[::2]
    apply_flip_(values, plan)
    assert values.tolist() == [[[2, 3], [0, 1]], [[7, 6], [5, 4]]]


def test_vmap_reads_edited_plan_selection() -> None:
    def invert_flags(flags: torch.Tensor) -> torch.Tensor:
        plan = FlipPlan("horizontal", flags)
        plan.selected.logical_not_()
        return plan.selected

    flags = torch.tensor([[True, False], [False, False]])
    result = torch.vmap(invert_flags)(flags)
    assert result.tolist() == [[False, True], [True, True]]
    assert flags.tolist() == [[True, False], [False, False]]


def _layout(values: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "channels_last":
        return values.contiguous(memory_format=torch.channels_last)
    if layout == "transpose":
        return values.transpose(-1, -2)
    if layout == "step":
        return values[..., 1::2]
    return values


@pytest.mark.parametrize("dtype", RASTER_DTYPES)
@pytest.mark.parametrize("layout", ["contiguous", "channels_last", "transpose", "step"])
def test_in_place_values_and_layout(
    device: torch.device, direction: FlipDirection, dtype: torch.dtype, layout: str
) -> None:
    numbers = torch.arange(2 * 3 * 4 * 7, device=device).reshape(2, 3, 4, 7)
    parent = (numbers % 3 == 0) if dtype is torch.bool else numbers.to(dtype)
    values = _layout(parent, layout)
    alias = values.view_as(values)
    original = values.clone()
    expected_parent = parent.clone()
    if layout == "step":
        expected_parent[1, ..., 1::2] = _reverse(original[1], direction)
    strides, pointer = values.stride(), values.data_ptr()
    result = apply_flip_(values, FlipPlan(direction, torch.tensor([False, True], device=device)))
    assert result is values
    assert (result.shape, result.dtype, result.device) == (original.shape, dtype, device)
    assert (result.stride(), result.data_ptr()) == (strides, pointer)
    assert torch.equal(alias[0], original[0])
    assert torch.equal(alias[1], _reverse(original[1], direction))
    if layout == "step":
        assert torch.equal(parent, expected_parent)


def _default_state(device: torch.device) -> torch.Tensor:
    return torch.get_rng_state() if device.type == "cpu" else torch.cuda.get_rng_state(device)


@pytest.mark.parametrize("probability", [0.25, 0.75, 0.2])
def test_explicit_rng_reproduces_decisions_and_next_draw(device: torch.device, probability: float) -> None:
    first, second = (torch.Generator(device=device).manual_seed(137) for _ in range(2))
    before = _default_state(device)
    args = {"batch_size": 137, "direction": "vertical", "device": device, "p": probability}
    plan = sample_flip(**args, generator=first)
    assert torch.equal(plan.selected, sample_flip(**args, generator=second).selected)
    reference = torch.Generator(device=device).manual_seed(137)
    expected = torch.rand(137, device=device, generator=reference) < probability
    assert torch.equal(plan.selected, expected)
    assert torch.equal(first.get_state(), reference.get_state())
    next_draw = torch.rand(8, device=device, generator=first)
    assert torch.equal(next_draw, torch.rand(8, device=device, generator=second))
    state = first.get_state()
    mask = plan.selected.clone()
    values = torch.arange(137 * 6, device=device).reshape(137, 2, 3)
    original = values.clone()
    apply_flip_(values, plan)
    assert torch.equal(values[mask], _reverse(original[mask], "vertical"))
    assert torch.equal(values[~mask], original[~mask])
    assert torch.equal(plan.selected, mask)
    assert torch.equal(first.get_state(), state)
    assert torch.equal(_default_state(device), before)


@pytest.mark.parametrize(("count", "probability"), [(0, 0.2), (4, 0), (4, 1)])
def test_endpoint_and_empty_sampling_matches_torch_rand(device: torch.device, count: int, probability: float) -> None:
    generator, reference = (torch.Generator(device=device).manual_seed(137) for _ in range(2))
    before = generator.get_state()
    plan = sample_flip(batch_size=count, direction="vertical", device=device, generator=generator, p=probability)
    torch.rand(count, device=device, generator=reference)
    assert plan.selected.device == device
    assert plan.selected.tolist() == [probability == 1] * count
    assert torch.equal(generator.get_state(), reference.get_state())
    if count:
        assert not torch.equal(generator.get_state(), before)


@pytest.mark.parametrize(
    "invalid",
    [
        {"p": float("nan")},
        {"p": -0.1},
        {"p": 1.01},
        {"p": "0.5"},
        {"batch_size": -1},
        {"batch_size": True},
        {"direction": "diagonal"},
        {"device": "meta"},
        {"device": "cuda", "p": 0},
        {"generator": None},
    ],
)
def test_invalid_sampling_precedes_rng_and_retry(invalid: dict) -> None:
    generator = torch.Generator().manual_seed(137)
    args = {"batch_size": 17, "direction": "horizontal", "device": "cpu", "generator": generator}
    with pytest.raises((TypeError, ValueError)):
        sample_flip(**(args | invalid))
    reference = torch.Generator().manual_seed(137)
    assert torch.equal(generator.get_state(), reference.get_state())
    assert torch.equal(sample_flip(**args).selected, sample_flip(**(args | {"generator": reference})).selected)


def test_invalid_target_and_plan_before_writing(device: torch.device) -> None:
    parent = torch.arange(12, dtype=torch.float32, device=device)
    original = parent.clone()
    target = parent.view(2, 2, 3)
    for selected in ([False, False], [True, False]):
        mask = torch.tensor(selected, device=device)
        plan = FlipPlan("horizontal", mask)
        for invalid in (parent, target[:1], target.to("meta")):
            with pytest.raises(ValueError):
                apply_flip_(invalid, plan)
        unsupported = target.to(torch.complex64)
        before = unsupported.clone()
        with pytest.raises(ValueError):
            apply_flip_(unsupported, plan)
        assert torch.equal(unsupported, before)
        for invalid_mask in (mask.long(), mask.view(2, 1)):
            with pytest.raises(ValueError):
                FlipPlan("horizontal", invalid_mask)
            plan.selected = invalid_mask
            with pytest.raises(ValueError):
                apply_flip_(target, plan)
        assert torch.equal(parent, original)


@pytest.mark.parametrize("device", ["cpu:0", torch.device("cpu:0")])
def test_cpu_zero_index_matches_generator(device: torch.device | str) -> None:
    generator = torch.Generator().manual_seed(137)
    reference = torch.Generator().manual_seed(137)
    plan = sample_flip(batch_size=17, direction="horizontal", device=device, generator=generator)
    expected = sample_flip(batch_size=17, direction="horizontal", device="cpu", generator=reference)
    assert plan.selected.device == torch.device("cpu")
    assert torch.equal(plan.selected, expected.selected)
    assert torch.equal(generator.get_state(), reference.get_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("indexed_generator", [False, True])
def test_cuda_generator_device_mismatch_preserves_state(indexed_generator: bool) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device if indexed_generator else "cuda").manual_seed(137)
    before = generator.get_state()
    for requested in ("cpu", f"cuda:{device.index + 1}", "cuda:255", f"cuda:{device.index + 256}"):
        with pytest.raises(ValueError):
            sample_flip(batch_size=4, direction="horizontal", device=requested, generator=generator)
    assert torch.equal(before, generator.get_state())
    reference = torch.Generator(device=device).manual_seed(137)
    plan = sample_flip(batch_size=4, direction="horizontal", device=str(device), generator=generator)
    assert torch.equal(plan.selected, torch.rand(4, device=device, generator=reference) < 0.5)
    assert torch.equal(generator.get_state(), reference.get_state())
    with pytest.raises(ValueError):
        apply_flip_(torch.zeros(2, 3, 4), FlipPlan("vertical", torch.ones(2, dtype=torch.bool, device=device)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("indexed_generator", [False, True])
@pytest.mark.parametrize("indexed_target", [False, True])
def test_cuda_sampling_without_host_sync(indexed_generator: bool, indexed_target: bool) -> None:
    current = torch.device("cuda", torch.cuda.current_device())
    generator_device = current if indexed_generator else torch.device("cuda")
    target = current if indexed_target else torch.device("cuda")
    first, reference = (torch.Generator(device=generator_device).manual_seed(137) for _ in range(2))
    expected = torch.rand(8, device=target, generator=reference) < 0.2
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        plan = sample_flip(batch_size=8, direction="horizontal", p=0.2, device=target, generator=first)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert torch.equal(plan.selected, expected)
    assert torch.equal(first.get_state(), reference.get_state())


def test_inference_and_model_backward(device: torch.device) -> None:
    plan = FlipPlan("horizontal", torch.tensor([True, False], device=device))
    original = torch.arange(12, device=device, dtype=torch.float32).reshape(2, 2, 3)
    expected = original.clone()
    expected[0] = _reverse(original[0], "horizontal")
    with torch.inference_mode():
        inference = original.clone()
        pointer = inference.data_ptr()
        assert apply_flip_(inference, plan) is inference
        assert inference.data_ptr() == pointer
        assert torch.equal(inference, expected)

    apply_flip_(original, plan)
    model = torch.nn.Linear(6, 1, bias=False, device=device)
    model(original.flatten(1)).sum().backward()
    assert torch.equal(model.weight.grad, expected.flatten(1).sum(dim=0, keepdim=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", RASTER_DTYPES)
@pytest.mark.parametrize(("width", "offset"), [(73, 1), (80, 8)])
def test_cuda_swaps_bits_in_offset_6d_view(
    dtype: torch.dtype, direction: FlipDirection, width: int, offset: int, cuda_flip_available: bool
) -> None:
    shape = (4, 2, 3, 2, 17, width)
    parent = torch.arange(offset + math.prod(shape) + 1, device="cuda").to(dtype)
    word_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[parent.element_size()]
    bits = parent.view(word_dtype)
    first_selected = offset + math.prod(shape[1:])
    bits[first_selected : first_selected + 4] = torch.tensor(
        [torch.iinfo(word_dtype).min, torch.iinfo(word_dtype).max, 1, 0], device="cuda", dtype=word_dtype
    )
    if word_dtype is torch.int32:
        bits[first_selected + 4] = 0x7F800001  # Also preserve a signaling float32 NaN when swapping int32 pixels.
    values = parent[offset:-1].view(shape)
    expected = bits.clone()
    region = expected[offset:-1].view(shape)
    region[1::2].copy_(_reverse(region[1::2], direction))
    plan = FlipPlan(direction, torch.tensor([False, True, False, True], device="cuda"))
    version = parent._version
    assert apply_flip_(values, plan) is values
    assert torch.equal(bits, expected)
    assert parent._version > version
    if cuda_flip_available:
        assert parent._version == version + 1


@pytest.mark.usefixtures("native_cuda_flip")
@pytest.mark.parametrize(("batch", "planes"), [(65536, 1), (1, 65536)])
def test_cuda_batch_and_planes_above_grid_limit(batch: int, planes: int) -> None:
    values = torch.arange(batch * planes * 3, dtype=torch.int32, device="cuda").view(batch, planes, 1, 3)
    expected = values.clone()
    expected[-1] = _reverse(values[-1], "horizontal")
    plan = FlipPlan("horizontal", torch.arange(len(values), device="cuda") == len(values) - 1)
    apply_flip_(values, plan)
    assert torch.equal(values, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("failure", ["properties", "runtime"])
def test_cuda_flip_setup_failure(
    failure: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Keep the failure active throughout two public calls (including cold kernel preparation).
    values = torch.arange(24, device="cuda").reshape(2, 2, 6)
    original = values.clone()
    plan = FlipPlan("vertical", torch.tensor([False, True], device="cuda"))
    expected = values.clone()
    expected[1] = _reverse(values[1], "vertical")
    monkeypatch.setattr(rtc, "device_info", cache(rtc.device_info.__wrapped__))
    monkeypatch.setattr(strided, "get_runtime", cache(strided.get_runtime.__wrapped__))
    monkeypatch.setattr(rtc, "_KERNELS", {})
    owner, name = (
        (torch.cuda, "get_device_properties") if failure == "properties" else (rtc.cuda_utils, "_get_gpu_rtc_library")
    )
    with patch.object(owner, name, side_effect=RuntimeError("Device setup unavailable")) as query:
        assert apply_flip_(values, plan) is values
        assert torch.equal(values, expected)
        apply_flip_(values, plan)
        assert torch.equal(values, original)
        if failure == "properties":
            assert rtc.device_info(values.device) == ("", 0)
        plan.direction = "horizontal"
        apply_flip_(values, plan)
        assert torch.equal(values[1], _reverse(original[1], "horizontal"))
        assert caplog.text.count("Batch Flip is using PyTorch") == 1
        assert strided.get_runtime(values.device) is None
    query.assert_called_once()


@pytest.mark.usefixtures("native_cuda_flip")
def test_cuda_compile_error_surfaces_before_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    values = torch.arange(12, device="cuda").reshape(2, 2, 3)
    original = values.clone()
    version = values._version
    plan = FlipPlan("horizontal", torch.ones(2, dtype=torch.bool, device="cuda"))
    monkeypatch.setattr(rtc, "_KERNELS", {})
    with (
        patch.object(rtc, "_compile", side_effect=RuntimeError("NVRTC diagnostic")),
        pytest.raises(RuntimeError, match="NVRTC diagnostic"),
    ):
        apply_flip_(values, plan)
    assert values._version == version and torch.equal(values, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("step", [1, 2])
def test_cuda_functionalize_flip_updates_base(step: int) -> None:
    parent = torch.arange(24, device="cuda").reshape(2, 2, 6)
    expected = parent.clone()
    expected[1, :, ::step] = _reverse(parent[1, :, ::step], "horizontal")
    plan = FlipPlan("horizontal", torch.tensor([False, True], device="cuda"))
    result = torch.func.functionalize(lambda x: apply_flip_(x, plan))(parent[..., ::step])
    assert torch.equal(parent, expected)
    assert torch.equal(result, expected[..., ::step])


@pytest.mark.usefixtures("native_cuda_flip")
def test_cuda_flip_error_after_write_invalidates_saved_tensor() -> None:
    values = torch.arange(3, dtype=torch.float32, device="cuda").reshape(1, 1, 1, 3)
    expected = _reverse(values, "horizontal")
    plan = FlipPlan("horizontal", torch.ones(1, dtype=torch.bool, device=values.device))
    weight = torch.ones_like(values, requires_grad=True)
    loss = (weight * values).sum()

    check = rtc._check

    def fail_after_launch(status: int, operation: str) -> None:
        check(status, operation)
        if operation == "kernel launch":
            raise RuntimeError("Failed after flip launch")

    with (
        patch.object(rtc, "_check", fail_after_launch),
        pytest.raises(RuntimeError, match="Failed after flip launch"),
    ):
        apply_flip_(values, plan)
    assert torch.equal(values, expected)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("route", ["contiguous", "strided", "pytorch"])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("select_odd", [False, True], ids=["none", "mixed"])
def test_cuda_6d_flip_without_host_sync(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    deterministic: bool,
    select_odd: bool,
    direction: FlipDirection,
    cuda_flip_available: bool,
) -> None:
    strided = route != "contiguous"
    width = 128 if strided else 64
    generator = torch.Generator(device="cuda").manual_seed(137)
    parent = torch.randint(256, (4, 2, 3, 2, 32, width), device="cuda", dtype=torch.uint8, generator=generator)
    values = parent[..., ::2] if strided else parent
    expected = parent.clone()
    if select_odd:
        target = expected[..., ::2] if strided else expected
        target[1::2].copy_(_reverse(target[1::2], direction))
    plan = FlipPlan(direction, torch.tensor([False, select_odd, False, select_odd], device="cuda"))
    if route == "pytorch":
        monkeypatch.setattr(flipping, "try_flip", lambda *_args: False)
    previous_sync = torch.cuda.get_sync_debug_mode()
    previous_determinism = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(deterministic)
        apply_flip_(values, plan)
        apply_flip_(values, plan)
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.set_sync_debug_mode("error")
        version = parent._version
        result = apply_flip_(values, plan)
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync)
        torch.set_deterministic_debug_mode(previous_determinism)
    torch.cuda.synchronize()
    limit = 0 if cuda_flip_available and route != "pytorch" else values[0].nbytes
    assert torch.cuda.max_memory_allocated() - allocated <= limit
    assert parent._version > version
    assert result is values and torch.equal(parent, expected)


@pytest.mark.usefixtures("native_cuda_flip")
def test_cuda_horizontal_flip_handles_single_pair_in_last_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(strided, "_l2_cache_bytes", lambda _device: 1)
    monkeypatch.setattr(strided, "_MAX_GRID_DIM", 1)
    monkeypatch.setattr(strided, "_layout", strided._layout.__wrapped__)
    # Five rows of width 411 give 1025 pairs, leaving one pair after the first 1024.
    expected = torch.arange(3 * 5 * 822, dtype=torch.float32).reshape(3, 5, 822)
    parent = expected.to("cuda")
    values = parent[..., 1::2]
    plan = FlipPlan("horizontal", torch.ones(3, dtype=torch.bool, device="cuda"))
    pixels = expected[..., 1::2]
    pixels.copy_(_reverse(pixels, "horizontal"))
    assert apply_flip_(values, plan) is values
    assert torch.equal(parent.cpu(), expected)

    plan.selected[:] = torch.tensor([False, True, False], device="cuda")
    pixels[1].copy_(_reverse(pixels[1], "horizontal"))
    apply_flip_(values, plan)
    assert torch.equal(parent.cpu(), expected)


@pytest.mark.usefixtures("native_cuda_flip")
def test_cuda_step_two_flip_reuses_recent_slice_addresses(monkeypatch: pytest.MonkeyPatch) -> None:
    parent = torch.arange(3 * 37 * 128, dtype=torch.float32, device="cuda").reshape(3, 37, 128)
    images = parent[..., 1::2]
    monkeypatch.setattr(strided, "_RECENT_IMAGES", local())
    monkeypatch.setattr(strided, "_l2_cache_bytes", lambda _device: 2 * parent[0].nbytes)
    monkeypatch.setattr(strided, "_layout", strided._layout.__wrapped__)
    plan = FlipPlan("horizontal", torch.ones(1, dtype=torch.bool, device="cuda"))
    expected = parent.cpu()
    blocks = []
    with patch.object(strided, "launch_flip", wraps=strided.launch_flip) as launch:
        for index in (0, 0, 1, 0, 0, 1, 2, 0):
            apply_flip_(images[index : index + 1], plan)
            pixels = expected[index, :, 1::2]
            pixels.copy_(_reverse(pixels, "horizontal"))
            blocks.append(launch.call_args.args[4][0])
    assert torch.equal(parent.cpu(), expected)
    cold, reused = blocks[:2]
    assert cold < reused
    assert blocks == [cold, reused, cold, reused, reused, reused, cold, cold]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("select_odd", [False, True], ids=["none", "mixed"])
def test_cuda_flip_negative_view_preserves_complex_storage(
    select_odd: bool, direction: FlipDirection, cuda_flip_available: bool
) -> None:
    ramp = torch.arange(4 * 9 * 11, dtype=torch.float32).reshape(4, 9, 11)
    expected = torch.complex(ramp * 7 - 257, ramp * 0.25 - 15)
    storage = expected.to("cuda")
    crop = storage[:, 1::2, 1::2]
    values = crop.conj().imag
    assert values.is_neg() and values.data_ptr() == crop.imag.data_ptr()
    if select_odd:
        chosen = expected.imag[1::2, 1::2, 1::2]
        chosen.copy_(_reverse(chosen, direction))
    plan = FlipPlan(direction, torch.tensor([False, select_odd, False, select_odd], device="cuda"))
    apply_flip_(values, plan)
    apply_flip_(values, plan)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
    previous_sync = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        result = apply_flip_(values, plan)
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync)
    if cuda_flip_available:
        assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == allocated
    assert result is values and values.data_ptr() == crop.imag.data_ptr()
    assert torch.equal(storage.cpu(), expected)
    assert torch.equal(values.cpu(), -expected.imag[:, 1::2, 1::2])


@pytest.mark.usefixtures("cuda_inductor")
@pytest.mark.parametrize("step", [1, 2], ids=["contiguous", "strided"])
def test_compiled_cuda_flip_preserves_bool_bytes(step: int) -> None:
    expected = torch.tensor([[[0, 2, 255, 1, 128, 137]], [[91, 37, 12, 7, 0, 1]]], dtype=torch.uint8)
    backing = expected.to("cuda")
    values = backing.view(torch.bool)[..., ::step]
    plan = FlipPlan("horizontal", torch.zeros(2, dtype=torch.bool, device="cuda"))

    @torch.compile(fullgraph=True)
    def flip(raster: torch.Tensor) -> torch.Tensor:
        return apply_flip_(raster, plan)

    assert flip(values) is values
    assert torch.equal(backing.cpu(), expected)
    plan.selected[1] = True
    chosen = expected[1, :, ::step]
    chosen.copy_(_reverse(chosen, "horizontal"))
    assert flip(values) is values
    assert torch.equal(backing.cpu(), expected)


@pytest.mark.usefixtures("cuda_inductor")
@pytest.mark.parametrize("view_inside", [False, True], ids=["external-view", "compiled-view"])
@pytest.mark.parametrize(
    ("dtype", "word", "nan_bits"),
    [
        (torch.float16, torch.int16, 0x7C89),
        (torch.float32, torch.int32, 0x7F800089),
        (torch.float64, torch.int64, 0x7FF0000000000089),
    ],
)
def test_compiled_cuda_flip_negative_view(
    view_inside: bool,
    direction: FlipDirection,
    dtype: torch.dtype,
    word: torch.dtype,
    nan_bits: int,
) -> None:
    ramp = torch.arange(4 * 10 * 14, dtype=dtype).reshape(4, 10, 14)
    expected = torch.stack((ramp, 2 * ramp - 137), dim=-1).view(word)
    # Put distinct NaN payloads and signed zero in both selected and unselected samples.
    expected[:, 1, 1:8:2, 1] = torch.tensor([nan_bits, torch.iinfo(word).min, 0, nan_bits + 1], dtype=word)
    backing = torch.view_as_complex(expected.view(dtype)).to("cuda")
    view = backing[:, 1::2, 1::2].conj().imag
    plan = FlipPlan(direction, torch.zeros(4, dtype=torch.bool, device="cuda"))

    def flip_view(tensor: torch.Tensor, selection: FlipPlan) -> torch.Tensor:
        return apply_flip_(tensor[:, 1::2, 1::2].conj().imag, selection)

    def flip_external(tensor: torch.Tensor, selection: FlipPlan) -> torch.Tensor:
        return apply_flip_(tensor, selection)

    flip = torch.compile(flip_view if view_inside else flip_external, fullgraph=True)
    for mixed in (False, True):
        plan.selected[1::2] = mixed
        if mixed:
            chosen = expected[1::2, 1::2, 1::2, 1]
            chosen.copy_(_reverse(chosen, direction))
        result = flip(backing if view_inside else view, plan)
        assert result.is_neg() and result.data_ptr() == view.data_ptr() and result.stride() == view.stride()
        if not view_inside:
            assert result is view
        assert torch.equal(torch.view_as_real(backing).cpu().view(word), expected)
        torch.testing.assert_close(
            result.cpu(), -expected[:, 1::2, 1::2, 1].view(dtype), rtol=0, atol=0, equal_nan=True
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_replays_current_selection() -> None:
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        parent = torch.arange(24, device="cuda").reshape(2, 2, 6)
        values = parent[..., ::2]
        expected = parent.clone()
        plan = FlipPlan("horizontal", torch.zeros(2, dtype=torch.bool, device="cuda"))
        apply_flip_(values, plan)  # Warm the fallback on the capture stream.
        with torch.cuda.graph(graph, stream=stream):
            apply_flip_(values, plan)

        graph.replay()
        assert torch.equal(parent, expected)
        plan.selected[1] = True
        graph.replay()
        expected[1, :, ::2] = _reverse(expected[1, :, ::2], "horizontal")
        assert torch.equal(parent, expected)


@pytest.mark.parametrize("layout", ["contiguous", "channels_last", "transpose"])
def test_flip_temporary_storage_is_at_most_one_sample(device: torch.device, layout: str, tmp_path: Path) -> None:
    values = _layout(torch.zeros((16, 3, 64, 64), dtype=torch.float32, device=device), layout)
    plan = FlipPlan("horizontal", torch.arange(len(values), device=device) % 2 == 0)
    apply_flip_(values, plan)

    def measure(operation: Callable[[], torch.Tensor], trace: str) -> tuple[torch.Tensor, int]:
        if device.type == "cpu":
            return measure_peak_tensor_bytes(operation, tmp_path / trace)
        gc.collect()  # Release CUDA tensors held in cycles before measuring the allocator baseline.
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        result = operation()
        torch.cuda.synchronize(device)
        return result, torch.cuda.max_memory_allocated(device) - before

    _, control_peak = measure(values.clone, "control.json")
    assert control_peak >= values.nbytes
    result, peak = measure(lambda: apply_flip_(values, plan), "flip.json")
    assert result is values and peak <= values[0].nbytes


@pytest.mark.parametrize("selected_count", [0, 4096])
def test_cpu_selection_uses_bounded_python_memory(selected_count: int) -> None:
    batch_size = 100_000
    values = torch.zeros((batch_size, 1, 2), dtype=torch.uint8)
    plan = FlipPlan("horizontal", torch.arange(batch_size) < selected_count)
    tracing = tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        apply_flip_(values, plan)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    assert peak - before < 8 * 1024  # Allow Python bookkeeping, well below even one bit per flag.


def test_compiled_cpu_flip_reads_current_flags() -> None:
    apply = torch.compile(apply_flip_, backend="eager")
    values = torch.tensor([[[1, 2]], [[3, 4]]])
    plan = FlipPlan("horizontal", torch.tensor([True, False]))
    assert apply(values, plan) is values
    assert values.tolist() == [[[2, 1]], [[3, 4]]]
    plan.selected.logical_not_()
    apply(values, plan)
    assert values.tolist() == [[[2, 1]], [[4, 3]]]


@pytest.mark.parametrize("manual", [True, False], ids=["manual", "sampled"])
def test_plan_only_clones_manual_flags(manual: bool) -> None:
    generator = torch.Generator().manual_seed(137)
    source = torch.zeros(8, dtype=torch.bool)[::2]
    images = torch.zeros(4, 2, 3)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        if manual:
            plan = FlipPlan("horizontal", source)
        else:
            plan = sample_flip(batch_size=4, direction="horizontal", device="cpu", generator=generator, p=0)
        stored = plan.selected
        assert plan.selected is stored
        apply_flip_(images, plan)
    clones = sum(event.count for event in trace.key_averages() if event.key == "aten::clone")
    assert clones == int(manual)
