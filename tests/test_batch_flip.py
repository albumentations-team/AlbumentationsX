"""Geometry, sampling, and storage contracts for flips of collated batches."""

from __future__ import annotations

import math
import multiprocessing
import struct
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
import torch

import albumentations as A
import albumentations.batch.flip as flipping
from albumentations.batch import FlipPlan, apply_flip_, sample_flip
from tests.helpers.tensor_memory import measure_peak_tensor_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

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
@pytest.mark.parametrize("sample_rank", [25, 26])
@pytest.mark.parametrize("chosen", [False, True])
def test_cuda_flip_uncoalescible_axes(sample_rank: int, chosen: bool, direction: FlipDirection) -> None:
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

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    previous_sync = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        result = apply_flip_(values, plan)
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= values[0].numel() * values.element_size()
    assert result is values
    assert torch.equal(storage.cpu(), torch.from_numpy(expected))


def test_manual_plan_snapshots_a_view_of_the_target(device: torch.device) -> None:
    mask = torch.tensor([[[True, False]]], device=device)
    plan = FlipPlan("horizontal", mask[:, 0, 0])
    for expected in ([[[False, True]]], [[[True, False]]]):
        apply_flip_(mask, plan)
        assert mask.tolist() == expected
        assert plan.selected.tolist() == [True]

    source = torch.tensor([True, True, False, True], device=device)
    plan = FlipPlan("vertical", source[::2])
    source.fill_(False)
    plan.selected.fill_(True)
    assert plan.direction == "vertical"
    assert plan.selected.tolist() == [True, False]
    values = torch.arange(8, device=device).reshape(2, 2, 2)
    apply_flip_(values, plan)
    assert values.tolist() == [[[2, 3], [0, 1]], [[4, 5], [6, 7]]]
    with pytest.raises(AttributeError):
        plan.direction = "horizontal"
    with pytest.raises(AttributeError):
        plan.selected = source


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


def _binary64_from_bits(bits: int) -> float:
    return struct.unpack(">d", bits.to_bytes(8, "big"))[0]


def _assert_exact_threshold(
    device: torch.device, probability: float, numerator: int, width: int, outcomes: list[int]
) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    shift = 0

    def known_words(high, size, **kwargs):
        nonlocal shift
        bits = min(30, width - shift)
        assert high == 1 << bits
        assert size == (len(outcomes),)
        assert kwargs == {"dtype": torch.int32, "device": device, "generator": generator}
        words = [(outcome >> shift) % high for outcome in outcomes]
        shift += bits
        return torch.tensor(words, dtype=torch.int32, device=device)

    with patch.object(flipping, "randint", known_words):
        plan = sample_flip(
            batch_size=len(outcomes), direction="horizontal", p=probability, device=device, generator=generator
        )
    assert shift == width
    assert plan.selected.tolist() == [outcome < numerator for outcome in outcomes]


@pytest.mark.parametrize(
    ("probability", "numerator", "width", "outcomes"),
    [
        (3 / 8, 3, 3, list(range(8))),
        (1 - 2**-30, 2**30 - 1, 30, [2**30 - 2, 2**30 - 1]),
        ((2**30 + 1) / 2**31, 2**30 + 1, 31, [2**30, 2**30 + 1, 2**30 + 2]),
        (_binary64_from_bits(1), 1, 1074, [0, *(1 << bit for bit in range(1074))]),
        (_binary64_from_bits(2**52 - 1), 2**52 - 1, 1074, [2**52 - 2, 2**52 - 1]),
        (2**-1022, 1, 1022, [0, 1]),
    ],
    ids=["three-eighths", "below-one", "two-words", "smallest-subnormal", "largest-subnormal", "smallest-normal"],
)
def test_exact_binary64_threshold(
    device: torch.device, probability: float, numerator: int, width: int, outcomes: list[int]
) -> None:
    _assert_exact_threshold(device, probability, numerator, width, outcomes)


def _check_subnormal_sampling_modes() -> bool:
    device = torch.device("cpu")
    generator = torch.Generator().manual_seed(137)
    state = generator.get_state()
    for flush in (False, True):
        if not torch.set_flush_denormal(flush):
            return False
        _assert_exact_threshold(device, _binary64_from_bits(1), 1, 1074, [0, 1])
        _assert_exact_threshold(device, _binary64_from_bits(6), 3, 1073, [2, 3])
        with pytest.raises(ValueError, match="probability"):
            sample_flip(
                batch_size=2, direction="vertical", device=device, generator=generator, p=_binary64_from_bits(2**63 + 1)
            )
        plan = sample_flip(batch_size=2, direction="vertical", device=device, generator=generator, p=-0.0)
        assert plan.selected.tolist() == [False, False]
        assert torch.equal(generator.get_state(), state)
    return True


def test_subnormal_sampling_with_flush_denormal() -> None:
    # A fresh process isolates both floating-point modes from the rest of the suite.
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
        if not executor.submit(_check_subnormal_sampling_modes).result():
            pytest.skip("This CPU does not support changing the denormal mode.")


def _default_state(device: torch.device) -> torch.Tensor:
    return torch.get_rng_state() if device.type == "cpu" else torch.cuda.get_rng_state(device)


@pytest.mark.parametrize("probability", [0.25, 0.75, 0.2])
def test_explicit_rng_reproduces_decisions_and_next_draw(device: torch.device, probability: float) -> None:
    first, second = (torch.Generator(device=device).manual_seed(137) for _ in range(2))
    before = _default_state(device)
    args = {"batch_size": 137, "direction": "vertical", "device": device, "p": probability}
    plan = sample_flip(**args, generator=first)
    assert torch.equal(plan.selected, sample_flip(**args, generator=second).selected)
    if probability in (0.25, 0.75):
        reference = torch.Generator(device=device).manual_seed(137)
        uniform = torch.randint(4, (137,), dtype=torch.int32, device=device, generator=reference)
        assert torch.equal(plan.selected, uniform < int(4 * probability))
    next_draw = torch.rand(8, device=device, generator=first)
    assert torch.equal(next_draw, torch.rand(8, device=device, generator=second))
    state = first.get_state()
    mask = plan.selected
    values = torch.arange(137 * 6, device=device).reshape(137, 2, 3)
    original = values.clone()
    apply_flip_(values, plan)
    assert torch.equal(values[mask], _reverse(original[mask], "vertical"))
    assert torch.equal(values[~mask], original[~mask])
    assert torch.equal(plan.selected, mask)
    assert torch.equal(first.get_state(), state)
    assert torch.equal(_default_state(device), before)


@pytest.mark.parametrize(("count", "probability"), [(0, 0.2), (4, 0), (4, 1)])
def test_deterministic_selection_preserves_rng(device: torch.device, count: int, probability: float) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    before, default_before = generator.get_state(), _default_state(device)
    plan = sample_flip(batch_size=count, direction="vertical", device=device, generator=generator, p=probability)
    assert plan.selected.device == device
    assert plan.selected.tolist() == [probability == 1] * count
    assert torch.equal(before, generator.get_state())
    assert torch.equal(default_before, _default_state(device))


@pytest.mark.parametrize(
    "invalid",
    [
        {"p": float("nan")},
        {"p": -0.1},
        {"p": 1.01},
        {"p": True},
        {"p": "0.5"},
        {"batch_size": -1},
        {"batch_size": True},
        {"direction": "diagonal"},
        {"device": "meta"},
        {"device": "cpu:1", "p": 1},
        {"device": "cpu:256", "batch_size": 0},
        {"device": "cuda", "p": 0},
        {"generator": None},
    ],
)
def test_invalid_sampling_precedes_rng_and_retry(invalid: dict) -> None:
    generator = torch.Generator().manual_seed(137)
    args = {"batch_size": 17, "direction": "horizontal", "device": "cpu", "generator": generator}
    with pytest.raises(ValueError):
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
        for invalid in (
            parent,
            target[:1],
            target[:1].expand_as(target),
            target.as_strided((2, 1, 2), (1, 2, 1)),
            target.detach().requires_grad_(),
            target.to("meta"),
        ):
            with pytest.raises(ValueError):
                apply_flip_(invalid, plan)
        for independent in (target.to(torch.complex64), target.to_sparse()):
            before = independent.clone()
            with pytest.raises(ValueError):
                apply_flip_(independent, plan)
            torch.testing.assert_close(independent, before, rtol=0, atol=0)
        for invalid_mask in (mask.long(), mask.view(2, 1), mask.to_sparse()):
            with pytest.raises(ValueError):
                FlipPlan("horizontal", invalid_mask)
        assert torch.equal(parent, original)


def test_width_quantized_target_is_rejected_before_writing() -> None:
    values = torch.quantize_per_channel(
        torch.tensor([[[1.0, 2.0]]]), torch.tensor([0.1, 0.5]), torch.tensor([3, 7]), axis=2, dtype=torch.quint8
    )
    original = values.int_repr()
    with pytest.raises(ValueError):
        apply_flip_(values, FlipPlan("horizontal", torch.tensor([False])))
    assert torch.equal(values.int_repr(), original)


@pytest.mark.parametrize("device", ["cpu:0", torch.device("cpu:0")])
def test_cpu_zero_index_matches_generator(device: torch.device | str) -> None:
    generator = torch.Generator().manual_seed(137)
    reference = torch.Generator().manual_seed(137)
    plan = sample_flip(batch_size=17, direction="horizontal", device=device, generator=generator)
    expected = sample_flip(batch_size=17, direction="horizontal", device="cpu", generator=reference)
    assert plan.selected.device == torch.device("cpu")
    assert torch.equal(plan.selected, expected.selected)
    assert torch.equal(generator.get_state(), reference.get_state())


@pytest.mark.parametrize("inference_mode", [False, True])
def test_forward_ad_and_invalid_arguments(inference_mode: bool) -> None:
    values = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    original = values.clone()
    tangent = torch.ones_like(values)
    plan = FlipPlan("horizontal", torch.tensor([True, False]))
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(values, tangent)
        with torch.inference_mode(inference_mode), pytest.raises(ValueError):
            apply_flip_(dual, plan)
    for invalid in [values.to("meta"), [], None]:
        with pytest.raises(ValueError):
            apply_flip_(invalid, plan)
    with pytest.raises(ValueError):
        apply_flip_(values, None)
    assert torch.equal(tangent, torch.ones_like(values))
    assert torch.equal(values, original)
    assert plan.selected.tolist() == [True, False]


def test_immutable_zero_storage_is_rejected() -> None:
    mask = torch._efficientzerotensor((2,), dtype=torch.bool)
    with pytest.raises(ValueError):
        FlipPlan("horizontal", mask)
    values = torch._efficientzerotensor((2, 2, 3))
    plan = FlipPlan("vertical", torch.tensor([False, False]))
    with pytest.raises(ValueError):
        apply_flip_(values, plan)
    assert torch.equal(values.clone(), torch.zeros(2, 2, 3))
    assert plan.selected.tolist() == [False, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_generator_device_mismatch_preserves_state() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(137)
    before = generator.get_state()
    for requested in ("cpu", f"cuda:{device.index + 1}", f"cuda:{device.index + 256}"):
        with pytest.raises(ValueError):
            sample_flip(batch_size=4, direction="horizontal", device=requested, generator=generator)
    assert torch.equal(before, generator.get_state())
    with pytest.raises(ValueError):
        apply_flip_(torch.zeros(2, 3, 4), FlipPlan("vertical", torch.ones(2, dtype=torch.bool, device=device)))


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
    with pytest.raises(ValueError):
        apply_flip_(inference, plan)
    assert torch.equal(inference, expected)
    apply_flip_(original, plan)
    model = torch.nn.Linear(6, 1, bias=False, device=device)
    model(original.flatten(1)).sum().backward()
    assert torch.equal(model.weight.grad, expected.flatten(1).sum(dim=0, keepdim=True))


@pytest.fixture
def triton_flip_backend() -> ModuleType:
    if not torch.cuda.is_available() or torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Requires a Triton-capable NVIDIA GPU.")
    pytest.importorskip("triton")
    return import_module("albumentations.batch._flip_cuda")


@pytest.mark.parametrize("dtype", RASTER_DTYPES)
def test_cuda_triton_swaps_bits_in_offset_6d_view(
    triton_flip_backend: ModuleType, dtype: torch.dtype, direction: FlipDirection
) -> None:
    shape = (4, 2, 3, 2, 17, 73)
    parent = torch.arange(math.prod(shape) + 2, device="cuda").to(dtype)
    word_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[parent.element_size()]
    bits = parent.view(word_dtype)
    first_selected = 1 + math.prod(shape[1:])
    bits[first_selected : first_selected + 4] = torch.tensor(
        [torch.iinfo(word_dtype).min, torch.iinfo(word_dtype).max, 1, 0], device="cuda", dtype=word_dtype
    )
    if word_dtype is torch.int32:
        bits[first_selected + 4] = 0x7F800001  # Also preserve a signaling float32 NaN when swapping int32 pixels.
    values = parent[1:-1].view(shape)
    expected = bits.clone()
    region = expected[1:-1].view(shape)
    region[1::2].copy_(_reverse(region[1::2], direction))
    plan = FlipPlan(direction, torch.tensor([False, True, False, True], device="cuda"))
    version = parent._version
    with patch.object(triton_flip_backend, "try_flip", wraps=triton_flip_backend.try_flip) as launch:
        assert apply_flip_(values, plan) is values
    launch.assert_called_once()
    assert torch.equal(bits, expected)
    assert parent._version == version + 1


@pytest.mark.usefixtures("triton_flip_backend")
@pytest.mark.parametrize(("batch", "planes"), [(65536, 1), (2, 32769)])
def test_cuda_planes_above_grid_y_limit(batch: int, planes: int) -> None:
    values = torch.arange(batch * planes * 3, dtype=torch.int32, device="cuda").view(batch, planes, 1, 3)
    expected = values.clone()
    expected[-1] = _reverse(values[-1], "horizontal")
    plan = FlipPlan("horizontal", torch.arange(len(values), device="cuda") == len(values) - 1)
    apply_flip_(values, plan)
    assert torch.equal(values, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("failure", ["capability", "import"])
def test_cuda_unavailable_backend_uses_pytorch(failure: str) -> None:
    values = torch.arange(24, device="cuda").reshape(2, 2, 2, 3)
    plan = FlipPlan("vertical", torch.tensor([False, True], device="cuda"))
    expected = values.clone()
    expected[1] = _reverse(values[1], "vertical")
    flipping._cuda_flip_backend.cache_clear()
    try:
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)) as capability,
            patch.object(flipping, "import_module", side_effect=ImportError("Triton unavailable")) as backend_import,
        ):
            if failure == "capability":
                capability.side_effect = RuntimeError("Device query failed")
            assert apply_flip_(values, plan) is values
        capability.assert_called_once_with(values.device)
        assert backend_import.call_count == int(failure == "import")
        assert torch.equal(values, expected)
    finally:
        flipping._cuda_flip_backend.cache_clear()


@pytest.mark.usefixtures("triton_flip_backend")
def test_cuda_flip_error_after_write_invalidates_saved_tensor() -> None:
    knobs = pytest.importorskip("triton.knobs")
    values = torch.arange(3, dtype=torch.float32, device="cuda").reshape(1, 1, 1, 3)
    expected = _reverse(values, "horizontal")
    plan = FlipPlan("horizontal", torch.ones(1, dtype=torch.bool, device=values.device))
    weight = torch.ones_like(values, requires_grad=True)
    loss = (weight * values).sum()

    def fail_after_launch(_metadata: object) -> None:
        raise RuntimeError("Failed after flip launch")

    with (
        patch.object(knobs.runtime, "launch_exit_hook", fail_after_launch),
        pytest.raises(RuntimeError, match="Failed after flip launch"),
    ):
        apply_flip_(values, plan)
    assert torch.equal(values, expected)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("route", ["auto", "pytorch", "strided"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_cuda_6d_flip_without_host_sync(
    monkeypatch: pytest.MonkeyPatch, route: str, deterministic: bool, direction: FlipDirection
) -> None:
    width = 128 if route == "strided" else 64
    generator = torch.Generator(device="cuda").manual_seed(137)
    parent = torch.randint(256, (4, 2, 3, 2, 32, width), device="cuda", dtype=torch.uint8, generator=generator)
    values = parent[..., ::2] if route == "strided" else parent
    expected = parent.clone()
    target = expected[..., ::2] if route == "strided" else expected
    target[1::2].copy_(_reverse(target[1::2], direction))
    plan = FlipPlan(direction, torch.tensor([False, True, False, True], device="cuda"))
    if route == "pytorch":
        monkeypatch.setattr(flipping, "_cuda_flip_backend", lambda _device: None)
    previous_sync = torch.cuda.get_sync_debug_mode()
    previous_determinism = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(deterministic)
        apply_flip_(values, plan)
        apply_flip_(values, plan)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.set_sync_debug_mode("error")
        result = apply_flip_(values, plan)
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync)
        torch.set_deterministic_debug_mode(previous_determinism)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= values[0].numel() * values.element_size()
    assert result is values and torch.equal(parent, expected)


@pytest.mark.parametrize("layout", ["contiguous", "channels_last", "transpose"])
def test_flip_buffers_one_sample_at_a_time(device: torch.device, layout: str, tmp_path: Path) -> None:
    values = _layout(torch.zeros((16, 3, 64, 64), dtype=torch.float32, device=device), layout)
    plan = FlipPlan("horizontal", torch.arange(len(values), device=device) % 2 == 0)
    apply_flip_(values, plan)

    def measure(operation: Callable[[], torch.Tensor], trace: str) -> tuple[torch.Tensor, int]:
        if device.type == "cpu":
            return measure_peak_tensor_bytes(operation, tmp_path / trace)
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


def test_sample_flip_owns_its_generated_mask(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(137)
    batch_size = 4096
    plan, peak = measure_peak_tensor_bytes(
        lambda: sample_flip(batch_size=batch_size, direction="horizontal", p=1, device="cpu", generator=generator),
        tmp_path / "selection.json",
    )
    assert peak == batch_size
    assert plan.selected.all()
