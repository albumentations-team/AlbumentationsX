"""Independent CPU oracles and sampling contracts for collated uint8 images."""

from __future__ import annotations

import errno
import math
import random
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from importlib.util import spec_from_file_location
from pathlib import Path
from types import FunctionType, ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode

import albumentations as A
from albumentations import batch
from albumentations.batch import _solarize_cuda as cuda
from tests.helpers.tensor_memory import assert_cuda_output_only, report_cuda_peak

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
_NVIDIA = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="NVIDIA CUDA required")
_OPERATIONS = ("solarize", "posterize", "invert")
_CODES = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=_CUDA)])
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


def _sample(name: str, generator: torch.Generator, size: int, **kwargs: Any) -> Any:
    return getattr(batch, f"sample_{name}")(batch_size=size, generator=generator, device=generator.device, **kwargs)


def test_every_solarize_threshold_matches_the_cpu_curve(device: torch.device) -> None:
    thresholds = torch.arange(256, dtype=torch.int16, device=device)
    images = torch.arange(256, dtype=torch.uint8, device=device).repeat(256, 1).view(256, 1, 16, 16)
    expected = []
    rng = torch.Generator(device=device).manual_seed(137)
    sampled = []
    for code in range(256):
        bounds = (code / 255, code / 255)
        expected.append(A.Solarize(threshold_range=bounds, p=1)(image=_CODES)["image"])
        plan = batch.sample_solarize(batch_size=1, generator=rng, device=device, threshold_range=bounds, p=1)
        sampled.append(plan.thresholds)
    assert torch.equal(torch.cat(sampled), thresholds)
    result = batch.apply_solarize(images, batch.SolarizePlan(thresholds))
    torch.testing.assert_close(result.cpu(), torch.from_numpy(np.stack(expected)).movedim(-1, 1))


@pytest.mark.parametrize(
    ("threshold", "middle"),
    [(math.nextafter(0.2, 0), 204), (0.2, 204), (math.nextafter(0.2, 1), 51), (0.200000001, 51)],
)
def test_fixed_threshold_keeps_original_precision(device: torch.device, threshold: float, middle: int) -> None:
    bounds = (threshold, threshold)
    rng = torch.Generator(device=device)
    plan = batch.sample_solarize(batch_size=1, device=device, generator=rng, threshold_range=bounds, p=1)
    values = torch.tensor([[[[50, 51, 52]]]], dtype=torch.uint8, device=device)
    assert batch.apply_solarize(values, plan).tolist() == [[[[50, middle, 203]]]]


@pytest.mark.parametrize("per_channel", [False, True])
def test_every_posterize_depth_matches_cpu(device: torch.device, *, per_channel: bool) -> None:
    rng = torch.Generator(device=device)
    image = np.repeat(_CODES, 7, axis=-1)
    values = torch.from_numpy(image).movedim(-1, 0).unsqueeze(0).to(device)
    for bits in range(1, 8):
        ranges = [((bits + offset) % 7 + 1,) * 2 for offset in range(7)] if per_channel else (bits, bits)
        plan = batch.sample_posterize(batch_size=1, device=device, generator=rng, num_bits=ranges, channels=7, p=1)
        expected = A.Posterize(num_bits=ranges, p=1)(image=image)["image"]
        result = batch.apply_posterize(values, plan)
        torch.testing.assert_close(result[0].cpu(), torch.from_numpy(expected).movedim(-1, 0))


@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("name", _OPERATIONS)
def test_selection_matches_individual_cpu_calls(device: torch.device, name: str, p: float) -> None:
    rng = torch.Generator(device=device).manual_seed(137)
    plan = _sample(name, rng, 32, p=p)
    transform = {"solarize": A.Solarize, "posterize": A.Posterize, "invert": A.InvertImg}[name](p=1)
    reference = transform(image=_CODES)["image"]
    images = torch.arange(256, dtype=torch.uint8, device=device).repeat(32, 1).view(32, 1, 16, 16)
    operation = getattr(batch, f"apply_{name}")
    result = operation(images, plan)
    selected = plan.thresholds != 256 if name == "solarize" else plan.masks != (255 if name == "posterize" else 0)
    if p == 0.5:
        assert selected.any() and not selected.all()
    else:
        assert (selected == bool(p)).all()
    expected = np.stack([reference if active else _CODES for active in selected.tolist()])
    torch.testing.assert_close(result.cpu(), torch.from_numpy(expected).movedim(-1, 1))
    if name == "invert":
        assert torch.equal(operation(result, plan), images)


@pytest.mark.parametrize("name", _OPERATIONS)
def test_bad_sampling_arguments_leave_rng_untouched(name: str, device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    fresh = torch.Generator(device=device).manual_seed(137)
    sample = getattr(batch, f"sample_{name}")
    invalid: list[dict[str, object]] = [{"batch_size": value} for value in (0, -1, True, 1.5)]
    invalid.extend({"p": value} for value in (-0.1, 1.1, math.nan, True, torch.tensor([0.25]), np.array([0.25])))
    if name == "solarize":
        invalid.extend(
            {"threshold_range": value}
            for value in [
                (-0.01, 1),
                (0, 1.01),
                (1, 0),
                (0, math.nan),
                (False, 1),
                (0, torch.tensor([0.5])),
                (0,),
                None,
            ]
        )
    elif name == "posterize":
        invalid.extend(
            {"num_bits": value}
            for value in [
                (0, 1),
                (7, 8),
                (3, 2),
                (True, 1),
                (4, 4.0),
                [4, 4],
                [],
                (3,),
                [(2, 5), (6, 8)],
                [(1, 3), (2, False)],
            ]
        )
        invalid.extend([{"num_bits": [(1, 3)], "channels": 3}, {"channels": 0}, {"channels": True}])
    devices = ["cpu"] if device.type == "cuda" else ["cuda", "cpu:256", "cuda:1", "cuda:256"]
    devices.extend(["meta", "cuda:255", "cuda:512"])
    invalid.extend({"device": other} for other in devices)
    for arguments in invalid:
        with pytest.raises(ValueError):
            sample(**({"batch_size": 8, "device": device, "generator": generator} | arguments))
        assert torch.equal(generator.get_state(), fresh.get_state())
    with pytest.raises(TypeError):
        sample(batch_size=8, device=device, generator=None)
    retried = _sample(name, generator, 8)
    control = _sample(name, fresh, 8)
    field = "thresholds" if name == "solarize" else "masks"
    assert torch.equal(getattr(retried, field), getattr(control, field))
    assert torch.equal(generator.get_state(), fresh.get_state())


@_CUDA
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("solarize", {"threshold_range": (0.2, 0.8)}),
        ("posterize", {"num_bits": (4, 4)}),
        ("posterize", {"num_bits": (1, 7)}),
        ("posterize", {"num_bits": [(1, 7), (4, 4), (2, 5)]}),
        ("invert", {}),
    ],
)
def test_cuda_sampling_accepts_current_device_aliases(name: str, parameters: dict[str, Any], p: float) -> None:
    images = torch.empty((8, 3, 1, 1), dtype=torch.uint8, device="cuda")
    index = torch.cuda.current_device()
    sample = getattr(batch, f"sample_{name}")
    field = "thresholds" if name == "solarize" else "masks"
    kwargs = {"batch_size": len(images), "p": p, **parameters}
    for source in ("cuda", str(images.device)):
        generator = torch.Generator(device=source).manual_seed(137)
        fresh = torch.Generator(device=images.device).manual_seed(137)
        for ordinal in (index + 1, index + 256):
            with pytest.raises(ValueError):
                sample(device=f"cuda:{ordinal}", generator=generator, **kwargs)
            assert torch.equal(generator.get_state(), fresh.get_state())
        for target in (images.device, str(images.device), "cuda"):
            plan = sample(device=target, generator=generator, **kwargs)
            control = sample(device=images.device, generator=fresh, **kwargs)
            assert getattr(plan, field).device == images.device
            assert torch.equal(getattr(plan, field), getattr(control, field))
            assert torch.equal(generator.get_state(), fresh.get_state())
        next_draw = torch.rand(4, device=images.device, generator=generator)
        assert torch.equal(next_draw, torch.rand(4, device=images.device, generator=fresh))


def test_independent_selection_and_conditional_parameter_laws(device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    size = 32768
    thresholds = _sample("solarize", generator, size, threshold_range=(0.0, 1.0)).thresholds.cpu()
    masks = _sample("posterize", generator, size, num_bits=((1, 7), (2, 3))).masks.cpu()
    inverted = _sample("invert", generator, size).masks.cpu()
    solarized = thresholds != 256
    posterized = masks[:, 0] != 255
    assert torch.equal(posterized, masks[:, 1] != 255)
    assert ((inverted == 0) | (inverted == 255)).all()

    # Three independent Bernoulli(0.5) decisions yield eight equiprobable combinations.
    choices = solarized.int() + 2 * posterized.int() + 4 * (inverted == 255).int()
    torch.testing.assert_close(torch.bincount(choices) / size, torch.full((8,), 1 / 8), rtol=0, atol=0.01)
    # CPU Solarize draws a continuous uniform threshold. At each integer code the CDF is code / 255.
    active = thresholds[solarized]
    assert active.min() >= 0 and active.max() <= 255
    cdf = torch.bincount(active, minlength=256).cumsum(0) / len(active)
    torch.testing.assert_close(cdf, torch.arange(256) / 255, rtol=0, atol=0.02)
    # CPU Posterize draws inclusive uniform integers independently for each channel.
    pairs, counts = torch.unique(masks[posterized], dim=0, return_counts=True)
    assert {tuple(row) for row in pairs.tolist()} == {
        (mask, other) for mask in (128, 192, 224, 240, 248, 252, 254) for other in (192, 224)
    }
    torch.testing.assert_close(counts / counts.sum(), torch.full((14,), 1 / 14), rtol=0, atol=0.01)


@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    ("low", "high", "code"),
    [
        (0.0, math.nextafter(0.0, 1.0), 0),
        (0.2, math.nextafter(0.2, 1.0), 51),
        (1 / 3, math.nextafter(math.nextafter(1 / 3, 1.0), 1.0), 85),
        (math.nextafter(0.2, 0.0), 0.2, 51),
    ],
)
def test_solarize_nearby_thresholds_match_cpu_rounding(
    device: torch.device, low: float, high: float, code: int, p: float
) -> None:
    size = 4096
    generator = torch.Generator(device=device).manual_seed(137)
    plan = _sample("solarize", generator, size, threshold_range=(low, high), p=p)
    selected = plan.thresholds != 256
    images = torch.full((size, 1, 1, 1), code, dtype=torch.uint8, device=device)
    state = generator.get_state()
    output = batch.apply_solarize(images, plan)
    assert torch.equal(output, batch.apply_solarize(images, plan))
    assert torch.equal(generator.get_state(), state)
    assert torch.equal(output[~selected], images[~selected])
    if p == 0:
        assert not selected.any()
        return
    # CPU Solarize uses Python uniform and compares the original code with threshold * 255.
    oracle = random.Random(137)
    expected = sum(code >= oracle.uniform(low, high) * 255 for _ in range(size)) / size
    active = plan.thresholds[selected]
    assert len(active) / size == pytest.approx(p, abs=0.04)
    assert set(active.tolist()) == ({code} if expected == 1 else {code, code + 1})
    assert (output[selected] == 255 - code).float().mean().item() == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize("name", _OPERATIONS)
def test_apply_validates_batch_and_plan_before_dispatch(name: str, device: torch.device) -> None:
    values = torch.ones((2, 3, 1, 1), dtype=torch.uint8, device=device)
    apply = getattr(batch, f"apply_{name}")
    plan = _sample(name, torch.Generator(device=device), 2)
    other = "invert" if name == "posterize" else "posterize"
    with pytest.raises(TypeError):
        apply(values, _sample(other, torch.Generator(device=device), 2))
    dtype = torch.int16 if name == "solarize" else torch.uint8
    for wrong in (values[0], values.unsqueeze(0), values.float().requires_grad_(), values.short(), values.to_sparse()):
        with pytest.raises(ValueError):
            apply(wrong, plan)
    for parameters in (
        torch.zeros(2, device=device, requires_grad=True),
        torch.ones((1,), device=device, dtype=dtype),
        torch.ones((2, 1), device=device, dtype=dtype),
        torch.ones((2, 3, 1), device=device, dtype=dtype),
        torch.ones(2, device="meta", dtype=dtype),
    ):
        with pytest.raises(ValueError):
            apply(values, type(plan)(parameters))


@_NVIDIA
@pytest.mark.parametrize("size", [1, 16, 256, 257])
@pytest.mark.parametrize("bounds", [(0.5, 0.5), (0.05, 0.95), (0.2, math.nextafter(0.2, 1.0))])
def test_solarize_cuda_codes_match_portable_draws(size: int, bounds: tuple[float, float]) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC")
    generator = torch.Generator(device=device).manual_seed(137)
    control = generator.clone_state()
    for p in (0.0, 0.125, 0.5, 1.0):
        launch = Mock(wraps=kernel.launch)
        with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
            plan = _sample("solarize", generator, size, threshold_range=bounds, p=p)
        with patch.dict(cuda._KERNELS, {device: None}):
            reference = _sample("solarize", control, size, threshold_range=bounds, p=p)
        assert torch.equal(plan.thresholds, reference.thresholds)
        assert torch.equal(generator.get_state(), control.get_state())
        if size <= 256 and p and (bounds == (0.05, 0.95) or (bounds[0] == bounds[1] and p < 1)):
            launch.assert_called_once()
            assert launch.call_args.args[0] == kernel.functions[cuda._THRESHOLDS]
        else:
            launch.assert_not_called()


@_NVIDIA
@pytest.mark.parametrize("size", [1, 4, 16, 256, 257])
def test_invert_cuda_reserved_draw_matches_bernoulli_and_replay(size: int) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC and CUDA Philox reservations")
    generator = torch.Generator(device=device).manual_seed(2**64 - 137)
    generator.set_offset(2**63 + 48)
    control = generator.clone_state()
    images = torch.arange(size * 4096, device=device, dtype=torch.uint8).view(size, 1, 64, 64)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for p in (0.125, 0.5, 0.999, math.nextafter(1.0, 0.0)):
            plan = _sample("invert", generator, size, p=p)
            masks = torch.empty(size, device=device, dtype=torch.uint8).bernoulli_(p, generator=control).neg_()
            assert torch.equal(generator.get_state(), control.get_state())
            assert torch.equal(
                torch.rand(7, device=device, generator=generator), torch.rand(7, device=device, generator=control)
            )
            launch = Mock(wraps=kernel.launch)
            with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
                for values in (images, images[:, :, :5].contiguous()):
                    expected = values ^ masks.view(-1, 1, 1, 1)
                    result = batch.apply_invert(values, plan)
                    assert torch.equal(result, expected)
                    assert result.data_ptr() != values.data_ptr()
            assert launch.call_count == (2 if size <= 256 else 0)
            for call in launch.call_args_list:
                assert call.args[0] == kernel.functions[cuda._INVERT_DRAW]
                assert call.args[8] == stream.cuda_stream
            assert torch.equal(plan.masks, masks)
            plan.masks.fill_(255)
            assert torch.equal(batch.apply_invert(images, plan), ~images)
            assert torch.equal(generator.get_state(), control.get_state())
    torch.cuda.current_stream().wait_stream(stream)


@_NVIDIA
def test_invert_cuda_nested_launch_and_retry() -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC and CUDA Philox reservations")
    generator = torch.Generator(device=device).manual_seed(137)
    control = generator.clone_state()
    images = torch.arange(8 * 4096, device=device, dtype=torch.uint8).view(8, 1, 64, 64)
    other = ~images
    outer = _sample("invert", generator, 8, p=0.25)
    inner = _sample("invert", generator, 8, p=0.75)
    first = torch.empty(8, device=device, dtype=torch.uint8).bernoulli_(0.25, generator=control).neg_()
    second = torch.empty(8, device=device, dtype=torch.uint8).bernoulli_(0.75, generator=control).neg_()
    expected = images ^ first[:, None, None, None]
    nested: list[torch.Tensor] = []

    def launch(*args: Any) -> tuple[Any]:
        # The outer arguments are live until the driver has copied them.
        with patch.dict(cuda._KERNELS, {device: kernel}):
            nested.append(batch.apply_invert(other, inner))
        return kernel.launch(*args)

    with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
        actual = batch.apply_invert(images, outer)
    assert torch.equal(nested[0], other ^ second[:, None, None, None])
    assert torch.equal(actual, expected)
    failed = Mock(side_effect=RuntimeError("launch interrupted"))
    with (
        patch.dict(cuda._KERNELS, {device: kernel._replace(launch=failed)}),
        pytest.raises(RuntimeError, match="launch interrupted"),
    ):
        batch.apply_invert(images, outer)
    assert torch.equal(batch.apply_invert(images, outer), expected)
    assert torch.equal(generator.get_state(), control.get_state())


@_NVIDIA
@pytest.mark.parametrize("side", [64, 512])
@pytest.mark.parametrize("first_read", ["transpose", "masks"])
def test_invert_cuda_independent_consumers(side: int, first_read: str) -> None:
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(137)
    reference = generator.clone_state()
    images = torch.full((8, 1, side, side), 51, device=device, dtype=torch.uint8)
    plan = _sample("invert", generator, 8, p=0.5)
    masks = torch.empty(8, device=device, dtype=torch.uint8).bernoulli_(0.5, generator=reference).neg_()
    expected = images ^ masks[:, None, None, None]
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    source = torch.cuda.current_stream()
    first.wait_stream(source)
    second.wait_stream(source)
    with torch.cuda.stream(first):
        # Leave the producer queued while the other consumer starts. Both waited for sampling.
        torch.cuda._sleep(100_000_000)
        view = images.transpose(2, 3)
        left = batch.apply_invert(view, plan) if first_read == "transpose" else view ^ plan.masks[:, None, None, None]
    with torch.cuda.stream(second):
        right = batch.apply_invert(images, plan)
    source.wait_stream(first)
    source.wait_stream(second)
    assert torch.equal(left, expected.transpose(2, 3))
    assert torch.equal(right, expected), (right != expected).sum().item()
    assert torch.equal(plan.masks, masks)
    assert torch.equal(generator.get_state(), reference.get_state())


@_NVIDIA
@pytest.mark.parametrize("first_read", ["transpose", "masks"])
def test_invert_cuda_first_read_in_inference_mode(first_read: str) -> None:
    generator = torch.Generator(device="cuda:0").manual_seed(137)
    images = torch.full((4, 1, 32, 32), 51, device="cuda", dtype=torch.uint8)
    plan = _sample("invert", generator, 4, p=0.5)
    state = generator.get_state()
    with torch.inference_mode():
        if first_read == "transpose":
            batch.apply_invert(images.transpose(2, 3), plan)
        else:
            assert plan.masks.size(0) == 4
    plan.masks.fill_(255)
    assert torch.equal(batch.apply_invert(images, plan), ~images)
    assert torch.equal(generator.get_state(), state)


@_NVIDIA
@pytest.mark.parametrize(("name", "p"), [("solarize", 0), ("posterize", 0), ("invert", 0), ("invert", 1)])
def test_deferred_constant_validates_and_honors_edits(name: str, p: int) -> None:
    generator = torch.Generator(device="cuda:0").manual_seed(137)
    before = generator.get_state()
    images = torch.full((4, 2, 32, 32), 137, device="cuda", dtype=torch.uint8)
    kwargs = {"num_bits": [(1, 4), (1, 7)]} if name == "posterize" else {}
    plan = _sample(name, generator, 4, p=p, **kwargs)
    apply = getattr(batch, f"apply_{name}")
    for invalid in (images[:2], images.float(), images.cpu()):
        with pytest.raises(ValueError):
            apply(invalid, plan)
    if name == "posterize":
        with pytest.raises(ValueError):
            apply(images[:, :1], plan)
    with patch.object(cuda, "_kernel", side_effect=AssertionError("unnecessary kernel")):
        result = apply(images, plan)
        assert torch.equal(result, ~images if p else images)
        assert result.data_ptr() != images.data_ptr()
    with torch.inference_mode():
        params = plan.thresholds if name == "solarize" else plan.masks
    params.fill_({"solarize": 137, "posterize": 128, "invert": 0 if p else 255}[name])
    expected = images & 128 if name == "posterize" else (images if p else ~images)
    assert torch.equal(apply(images, plan), expected)
    assert torch.equal(generator.get_state(), before)


@_NVIDIA
@pytest.mark.parametrize("bits", [1, 4, 7])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("width", [511, 512, 513])
def test_deferred_fixed_posterize_keeps_mask_editable(bits: int, width: int, *, per_channel: bool) -> None:
    generator = torch.Generator(device="cuda:0").manual_seed(137)
    before = generator.get_state()
    values = torch.arange(8 * 512 * width, dtype=torch.uint8, device="cuda").view(8, 1, 512, width)
    step = 1 << (8 - bits)
    expected = values.div(step, rounding_mode="floor").mul_(step)
    pair = (bits, bits)
    with (
        patch.object(torch, "full", wraps=torch.full) as fill,
        patch.object(torch, "empty", wraps=torch.empty) as allocate,
        patch.object(cuda, "_kernel", wraps=cuda._kernel) as lookup,
    ):
        plan = _sample("posterize", generator, 8, p=1, num_bits=[pair] if per_channel else pair)
        if per_channel:
            with pytest.raises(ValueError):
                batch.apply_posterize(values.expand(-1, 2, -1, -1), plan)
        result = batch.apply_posterize(values, plan)
        assert result.data_ptr() != values.data_ptr()
        assert torch.equal(result, expected)
        assert torch.equal(batch.apply_posterize(values.mT, plan), expected.mT)
        fill.assert_not_called()
        allocate.assert_not_called()
        lookup.assert_not_called()
    reader = torch.cuda.Stream()
    with torch.cuda.stream(reader), torch.inference_mode():
        masks = plan.masks
    assert masks.shape == ((8, 1) if per_channel else (8,))
    assert plan.masks is masks
    assert torch.equal(masks, torch.full_like(masks, 256 - step))
    masks[0] = 255
    expected[0] = values[0]
    assert torch.equal(batch.apply_posterize(values, plan), expected)
    assert torch.equal(batch.apply_posterize(values.mT, plan), expected.mT)
    assert torch.equal(generator.get_state(), before)


@_NVIDIA
def test_deferred_invert_cancel_and_concurrent_first_read() -> None:
    generator = torch.Generator(device="cuda:0").manual_seed(137)
    plan = _sample("invert", generator, 4, p=0.5)
    if not isinstance(plan, batch.uint8._DeferredInvert):
        pytest.skip("Requires CUDA Philox reservations")
    state = generator.get_state()
    with (
        patch.object(torch.cuda.Stream, "record_event", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        _ = plan.masks
    with ThreadPoolExecutor(max_workers=2) as pool:
        readers = [pool.submit(getattr, plan, "masks") for _ in range(2)]
        masks = readers[0].result()
        assert readers[1].result() is masks
    masks.bitwise_not_()
    images = torch.full((4, 1, 32, 32), 51, device="cuda", dtype=torch.uint8)
    for values in (images, images.transpose(2, 3)):
        assert torch.equal(batch.apply_invert(values, plan), values ^ masks[:, None, None, None])
    assert torch.equal(generator.get_state(), state)


@_NVIDIA
@pytest.mark.parametrize("pre_dispatch", [False, True])
@pytest.mark.parametrize("name", _OPERATIONS)
def test_cuda_trace_replays_changed_plan(name: str, *, pre_dispatch: bool) -> None:
    from torch.fx.experimental.proxy_tensor import make_fx

    apply = getattr(batch, f"apply_{name}")
    plan_type = getattr(batch, f"{name.title()}Plan")
    values = torch.full((2, 1, 1024, 1024), 51, dtype=torch.uint8, device="cuda")
    dtype = torch.int16 if name == "solarize" else torch.uint8
    identity = {"solarize": 256, "invert": 0, "posterize": 255}[name]
    controls = torch.full((2,), identity, dtype=dtype, device="cuda")
    with patch.object(cuda, "_kernel", side_effect=AssertionError("unrecorded driver call")):
        graph = make_fx(lambda x, y: apply(x, plan_type(y)), pre_dispatch=pre_dispatch)(values, controls)
    controls[0] = {"solarize": 51, "invert": 255, "posterize": 128}[name]
    output = graph(values, controls)
    assert torch.equal(output[1], values[1])
    assert torch.equal(output[0], torch.full_like(values[0], 0 if name == "posterize" else 204))


def test_invert_honors_torch_function_mode(device: torch.device) -> None:
    class OverrideXor(TorchFunctionMode):
        def __torch_function__(
            self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
        ) -> Any:
            if func is torch.Tensor.__xor__:
                return torch.full_like(args[0], 17)
            return func(*args, **(kwargs or {}))

    values = torch.full((2, 1, 1024, 1024), 253, dtype=torch.uint8, device=device)
    plan = batch.InvertPlan(torch.full((2,), 255, dtype=torch.uint8, device=device))
    expected = torch.full_like(values, 17)
    with OverrideXor(), patch.object(cuda, "_kernel", side_effect=AssertionError("unobserved driver call")):
        assert torch.equal(batch.apply_invert(values, plan), expected)
        assert torch.equal(batch.apply_invert(values.mT, plan), expected)
        assert cuda._tracing()
    assert torch.equal(batch.apply_invert(values, plan), ~values)


@_NVIDIA
@pytest.mark.parametrize("pre_dispatch", [False, True])
@pytest.mark.parametrize(
    ("name", "p", "kwargs"),
    [
        ("solarize", 0, {}),
        ("invert", 0, {}),
        ("invert", 0.5, {}),
        ("invert", 1, {}),
        ("posterize", 0, {"num_bits": [(1, 7)]}),
        ("posterize", 0.5, {"num_bits": (4, 4)}),
        ("posterize", 0.5, {"num_bits": (1, 7)}),
        ("posterize", 1, {"num_bits": (4, 4)}),
        ("posterize", 1, {"num_bits": (1, 7)}),
    ],
)
def test_cuda_trace_replays_unread_fields(name: str, p: float, kwargs: dict[str, Any], *, pre_dispatch: bool) -> None:
    from torch.fx.experimental.proxy_tensor import make_fx

    apply = getattr(batch, f"apply_{name}")
    values = torch.full((32, 1, 8, 8), 253, dtype=torch.uint8, device="cuda")
    generator = torch.Generator(device=values.device).manual_seed(137)
    plan = _sample(name, generator, len(values), p=p, **kwargs)
    if not isinstance(plan, batch.uint8._DeferredPlan):
        pytest.skip("Requires CUDA Philox reservations")
    state = generator.get_state()
    graph = make_fx(lambda x: apply(x, plan), pre_dispatch=pre_dispatch)(values)
    for images in (values, ~values, values):
        assert torch.equal(graph(images), apply(images, plan))
    params = plan.thresholds if name == "solarize" else plan.masks
    params.fill_({"solarize": 128, "invert": 0 if p else 255, "posterize": 255 if p else 128}[name])
    assert torch.equal(graph(values), apply(values, plan))
    assert torch.equal(generator.get_state(), state)


@_NVIDIA
@pytest.mark.parametrize(("size", "channels"), [(1, 1), (16, 3), (256, 8), (257, 3), (16, 9)])
def test_posterize_cuda_sampling_matches_portable_stream(size: int, channels: int) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC and CUDA Philox reservations")
    generator = torch.Generator(device=device).manual_seed(2**64 - 137)
    generator.set_offset(2**36 + 4)
    control = generator.clone_state()
    ranges = [(1, 7), (2, 2), (3, 5), (1, 4), (1, 6), (2, 3), (1, 5), (7, 7), (5, 6)][:channels]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    launch = Mock(wraps=kernel.launch)
    with torch.cuda.stream(stream):
        for probability in (0.0, 0.5, 1.0, 0.125, math.nextafter(1.0, 0.0)):
            with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
                plan = batch.sample_posterize(
                    batch_size=size, device=device, generator=generator, p=probability, num_bits=ranges
                )
            with patch.dict(cuda._KERNELS, {device: None}):
                reference = batch.sample_posterize(
                    batch_size=size, device=device, generator=control, p=probability, num_bits=ranges
                )
            assert torch.equal(plan.masks, reference.masks)
            assert torch.equal(generator.get_state(), control.get_state())
    torch.cuda.current_stream().wait_stream(stream)
    assert launch.call_count == (4 if size <= 256 and 1 < channels <= 8 else 0)
    for call in launch.call_args_list:
        assert call.args[0] == kernel.functions[cuda._SAMPLE]
        assert call.args[8] == stream.cuda_stream


def _posterize_reference(generator: torch.Generator, size: int, bits: Any, p: float) -> torch.Tensor:
    pairs = bits if isinstance(bits, list) else [bits]
    masks = torch.full((size, len(pairs)), 255, device=generator.device, dtype=torch.uint8)
    if p:
        for channel, (low, high) in enumerate(pairs):
            shift = torch.empty(size, dtype=torch.uint8, device=generator.device)
            if low == high:
                shift.fill_(8 - low)
            else:
                shift.random_(8 - high, 9 - low, generator=generator)
            masks[:, channel] <<= shift
        if p < 1:
            skip = torch.rand(size, dtype=torch.float32, device=generator.device, generator=generator) >= p
            masks.masked_fill_(skip[:, None], 255)
    return masks if isinstance(bits, list) else masks[:, 0]


@_NVIDIA
@pytest.mark.parametrize("size", [8, 256, 257])
@pytest.mark.parametrize("bits", [(1, 7), (4, 4), [(1, 7)], [(4, 4)], [(1, 7), (4, 4), (2, 6)]])
def test_posterize_cuda_probability_preserves_draws(size: int, bits: Any) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC and CUDA Philox reservations")
    pairs = bits if isinstance(bits, list) else [bits]
    values = torch.arange(256, device=device, dtype=torch.uint8).repeat(size, len(pairs), 1).view(size, -1, 16, 16)
    for p in (0.0, 0.5, 1.0):
        control = torch.Generator(device=device).manual_seed(137)
        control.set_offset(128)
        expected = _posterize_reference(control, size, bits, p)
        draws = sum(low != high for low, high in pairs) + (p < 1) if p else 0
        assert control.get_offset() == 128 + 4 * draws
        for probability in (p, np.float64(p)):
            generator = torch.Generator(device=device).manual_seed(137)
            generator.set_offset(128)
            launch = Mock(wraps=kernel.launch)
            with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
                plan = _sample("posterize", generator, size, num_bits=bits, p=probability)
                assert torch.equal(generator.get_state(), control.get_state())
                result = batch.apply_posterize(values, plan)
            functions = [call.args[0] for call in launch.call_args_list]
            op = cuda._SAMPLE if len(pairs) > 1 else cuda._POSTERIZE_DRAW
            assert functions == ([kernel.functions[op]] if draws and size <= 256 else [])
            reference = values & expected.view(size, -1, 1, 1)
            assert torch.equal(result, reference)
            assert torch.equal(batch.apply_posterize(values.mT, plan), reference.mT)
            assert torch.equal(plan.masks, expected)
            plan.masks.fill_(255)
            assert torch.equal(batch.apply_posterize(values, plan), values)
            peer = control.clone_state()
            tail = torch.rand(7, generator=generator, device=device)
            assert torch.equal(tail, torch.rand(7, generator=peer, device=device))
            next_masks = torch.empty(size, dtype=torch.uint8, device=device).bernoulli_(0.5, generator=peer).neg_()
            assert torch.equal(_sample("invert", generator, size).masks, next_masks)
            assert torch.equal(generator.get_state(), peer.get_state())


@_NVIDIA
@pytest.mark.parametrize("size", [1, 16, 256, 257])
@pytest.mark.parametrize("bits", [(1, 7), (4, 4), [(2, 6)]])
def test_deferred_posterize_draw_and_edits(size: int, bits: Any) -> None:
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(2**64 - 137)
    generator.set_offset(2**36 + 4)
    peer = generator.clone_state()
    values = torch.arange(256, device=device, dtype=torch.uint8).repeat(size, 17).view(size, 1, 16, 272)
    for p in (0.125, 0.5, 1.0):
        plan = _sample("posterize", generator, size, num_bits=bits, p=p)
        with patch.dict(cuda._KERNELS, {device: None}):
            ref = _sample("posterize", peer, size, num_bits=bits, p=p)
        if isinstance(bits, list):
            with pytest.raises(ValueError):
                batch.apply_posterize(values.expand(-1, 3, -1, -1), plan)
        expected = values & ref.masks.view(size, 1, 1, 1)
        assert torch.equal(batch.apply_posterize(values, plan), expected)
        assert torch.equal(batch.apply_posterize(values.mT, plan), expected.mT)
        assert torch.equal(plan.masks, ref.masks)
        plan.masks.fill_(255)
        assert torch.equal(batch.apply_posterize(values, plan), values)
        assert torch.equal(generator.get_state(), peer.get_state())


@_NVIDIA
@pytest.mark.parametrize("name", ["cuda", "cuda:0"])
def test_posterize_rng_reservation_on_cuda_failure(name: str) -> None:
    if cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires CUDA Philox reservations")
    if name == "cuda" and torch.cuda.device_count() != 1:
        pytest.skip("Resolving an implicit index requires a single CUDA device")
    device = torch.device("cuda:0")
    generator = torch.Generator(device=name).manual_seed(137)
    control = generator.clone_state()
    ranges = [(1, 3), (5, 5), (2, 7)]
    with patch.object(cuda, "_kernel", side_effect=RuntimeError("setup")), pytest.raises(RuntimeError, match="setup"):
        _sample("posterize", generator, 8, num_bits=ranges)
    assert torch.equal(generator.get_state(), control.get_state())
    launch = Mock(return_value=(SimpleNamespace(name="CUDA_ERROR_NOT_FOUND"),))
    kernel = cuda._Kernel(None, cuda._NAMES, launch)
    with (
        patch.dict(cuda._KERNELS, {device: kernel}),
        pytest.raises(RuntimeError, match="CUDA_ERROR_NOT_FOUND"),
    ):
        _sample("posterize", generator, 8, num_bits=ranges)
    launch.assert_called_once()
    with patch.dict(cuda._KERNELS, {device: None}):
        _sample("posterize", control, 8, num_bits=ranges)
    assert torch.equal(generator.get_state(), control.get_state())


@_CUDA
def test_cuda_apply_has_no_host_synchronization() -> None:
    images = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(8, 1).view(8, 1, 16, 16)
    generator = torch.Generator(device="cuda").manual_seed(137)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for name in _OPERATIONS:
            plan = _sample(name, generator, 8)
            apply = getattr(batch, f"apply_{name}")
            apply(images, plan)
            apply(images.transpose(2, 3), plan)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.parametrize("name", _OPERATIONS)
@pytest.mark.parametrize("shape", [(0, 3, 4, 5), (2, 0, 4, 5), (2, 1, 0, 5), (2, 3, 4, 0)])
def test_empty_batch_owns_its_storage(name: str, shape: tuple[int, ...], device: torch.device) -> None:
    values = torch.empty(shape, dtype=torch.uint8, device=device)
    plan = _sample(name, torch.Generator(device=device), max(1, len(values)))
    if not len(values):
        plan = type(plan)(torch.empty(0, dtype=torch.int16 if name == "solarize" else torch.uint8, device=device))
    output = getattr(batch, f"apply_{name}")(values, plan)
    torch.testing.assert_close(output, values)
    assert output.untyped_storage() is not values.untyped_storage()


@pytest.mark.parametrize("layout", ["offset", "transpose", "channels_last", "expand", "negative"])
def test_cpu_lut_leaves_storage_resizable(layout: str) -> None:
    owner = torch.arange(256, dtype=torch.uint8)
    images = owner[1:241].view(2, 3, 5, 8)
    if layout == "transpose":
        images = images.transpose(2, 3)
    elif layout == "channels_last":
        owner = images.contiguous(memory_format=torch.channels_last)
        images = owner.view_as(owner)
    elif layout == "expand":
        images = images[:1].expand_as(images)
    elif layout == "negative":
        images = torch._neg_view(images)
    expected = images.clone()
    expected[0] = 255 - expected[0]
    result = batch.apply_solarize(images, batch.SolarizePlan(torch.tensor([0, 256], dtype=torch.int16)))
    assert owner.untyped_storage().resizable()
    owner.resize_(owner.numel() + 1).zero_()
    assert torch.equal(result, expected)


@_NVIDIA
@pytest.mark.parametrize(
    ("name", "per_channel"), [("solarize", False), ("posterize", False), ("posterize", True), ("invert", False)]
)
@pytest.mark.parametrize("offset", [0, 1])
def test_cuda_packed_words_and_tail(
    name: str, offset: int, monkeypatch: pytest.MonkeyPatch, *, per_channel: bool
) -> None:
    # An odd plane size varies alignment across groups and leaves a partial tile.
    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    size = 4097
    owner = codes.repeat(3 * size + 1)
    images = owner[offset : offset + 256 * 3 * size].view(256, 3, 1, size)
    plan: batch.SolarizePlan | batch.PosterizePlan | batch.InvertPlan
    if name == "solarize":
        plan = batch.SolarizePlan(codes.short())
        expected = torch.where(images >= plan.thresholds.view(-1, 1, 1, 1), 255 - images, images)
    elif name == "posterize":
        masks = torch.tensor([128, 192, 240, 255], dtype=torch.uint8, device="cuda").repeat(64)
        if per_channel:
            masks = torch.stack((masks, masks.roll(1), masks.roll(2)), dim=1)
        plan = batch.PosterizePlan(masks)
        expected = images & masks.view(256, -1, 1, 1)
    else:
        plan = batch.InvertPlan((codes % 2) * 255)
        expected = images ^ plan.masks.view(-1, 1, 1, 1)
    with torch.cuda.device(images.device):
        kernel = cuda._kernel(images.device)
    if kernel is None:
        pytest.skip("Requires the optional NVRTC backend")
    launch = Mock(wraps=kernel.launch)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    if offset:
        monkeypatch.setattr(cuda, "_raw_stream", None)
        monkeypatch.setattr(cuda, "_current_device", None)
    with torch.cuda.stream(stream), patch.dict(cuda._KERNELS, {images.device: kernel._replace(launch=launch)}):
        result = getattr(batch, f"apply_{name}")(images, plan)
    torch.cuda.current_stream().wait_stream(stream)
    launch.assert_called_once()
    assert launch.call_args.args[8] == stream.cuda_stream
    assert result.data_ptr() != images.data_ptr()
    assert torch.equal(result, expected)


@_NVIDIA
def test_cuda_new_host_thread_initializes_context_once() -> None:
    images = torch.full((4, 3, 512, 512), 137, device="cuda:0", dtype=torch.uint8)
    plan = batch.InvertPlan(torch.full((4,), 255, device=images.device, dtype=torch.uint8))
    torch.cuda.synchronize()
    with (
        patch.object(torch.cuda, "set_device", wraps=torch.cuda.set_device) as select,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        first = pool.submit(batch.apply_invert, images, plan).result()
        second = pool.submit(batch.apply_invert, images, plan).result()
    select.assert_called_once_with(images.device)
    assert torch.equal(first, 255 - images)
    assert torch.equal(first, second)


@_NVIDIA
@pytest.mark.parametrize("view", ["transpose", "negative_image", "negative_mask", "strided_mask"])
def test_cuda_posterize_logical_views_use_pytorch(view: str) -> None:
    images = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(8192).view(2, 2, 512, 1024)
    masks = torch.tensor([[128, 224], [240, 255]], dtype=torch.uint8, device="cuda")
    if view == "transpose":
        images = images.transpose(2, 3)
    elif view == "negative_image":
        images = torch._neg_view(images)
    elif view == "negative_mask":
        masks = torch._neg_view(masks)
    else:
        masks = masks.transpose(0, 1)
    with patch.object(cuda, "_kernel") as lookup:
        result = batch.apply_posterize(images, batch.PosterizePlan(masks))
    lookup.assert_not_called()
    assert torch.equal(result, images & masks[:, :, None, None])


@_NVIDIA
@pytest.mark.parametrize("name", _OPERATIONS)
@pytest.mark.parametrize("size", [2**21 - 1, 2**21])
def test_cuda_dispatch_by_batch_size(name: str, size: int) -> None:
    images = torch.full((1, 1, 1, size), 137, dtype=torch.uint8, device="cuda")
    plan = _sample(name, torch.Generator(device="cuda"), 1, p=1)
    if name == "invert":
        # This threshold applies to materialized masks. Constant plans bypass dispatch.
        plan = batch.InvertPlan(plan.masks)
    elif name == "posterize":
        plan = batch.PosterizePlan(plan.masks)
    with patch.object(cuda, "_kernel", return_value=None) as lookup:
        result = getattr(batch, f"apply_{name}")(images, plan)
    assert lookup.call_count == int(name == "solarize" or size >= 2**21)
    assert torch.equal(result, torch.full_like(images, 128 if name == "posterize" else 118))


@_NVIDIA
@pytest.mark.parametrize("channels", [65535, 65536])
def test_cuda_posterize_grid_limit_counts_channel_planes(channels: int) -> None:
    images = torch.full((1, channels, 1, 64), 137, dtype=torch.uint8, device="cuda")
    masks = torch.full((1, channels), 240, dtype=torch.uint8, device="cuda")
    with patch.object(cuda, "_kernel", return_value=None) as lookup:
        result = batch.apply_posterize(images, batch.PosterizePlan(masks))
    assert lookup.call_count == int(channels == 65535)
    assert torch.equal(result, images & 240)


@_CUDA
def test_cuda_peak_detects_an_extra_uint8_buffer() -> None:
    # A non-aligned size distinguishes the requested size from an allocator's rounded size.
    images = torch.zeros((3, 1, 137, 137), dtype=torch.uint8, device="cuda")
    if not assert_cuda_output_only(images.clone, images, images):
        pytest.skip("Requires allocation statistics to detect a second buffer")
    with pytest.raises(AssertionError, match="peak grew by"):
        assert_cuda_output_only(lambda: images.clone().clone(), images, images)


@_CUDA
@pytest.mark.parametrize("stats", [{}, {"allocated_bytes.all.current": 0, "allocated_bytes.all.peak": 0}])
def test_cuda_result_checked_on_retry_without_statistics(stats: dict[str, int]) -> None:
    values = torch.full((2, 1, 4, 4), 51, dtype=torch.uint8, device="cuda")
    expected = torch.full_like(values, 204)
    operation = Mock(side_effect=[expected.clone(), values.clone()])
    previous = torch.cuda.get_sync_debug_mode()
    with patch.object(torch.cuda, "memory_stats", return_value=stats):
        assert not assert_cuda_output_only(operation, values, expected)
        with pytest.raises(AssertionError):
            assert_cuda_output_only(operation, values, expected)
    assert operation.call_count == 2
    assert torch.cuda.get_sync_debug_mode() == previous


@_CUDA
@pytest.mark.parametrize(("phase", "field"), [(0, "current"), (1, "peak"), (2, "current")])
@pytest.mark.parametrize("zero", [False, True])
def test_cuda_peak_uses_complete_counters(phase: int, field: str, *, zero: bool) -> None:
    images = torch.full((2, 1, 4, 4), 137, dtype=torch.uint8, device="cuda")
    # Each cycle records the baseline, held output and release. Only allocated bytes include rounding.
    snapshots = [
        {"requested_bytes.all.current": 64, "allocated_bytes.all.current": 1024},
        {"requested_bytes.all.peak": 96, "allocated_bytes.all.peak": 1536},
        {"requested_bytes.all.current": 64, "allocated_bytes.all.current": 1024},
    ]
    calibration = [row.copy() for row in snapshots]
    # First lose the exact measurement, then also lose the calibrated alternative.
    for cycle, metric, available in ((snapshots, "requested_bytes", True), (calibration, "allocated_bytes", False)):
        key = f"{metric}.all.{field}"
        if zero:
            cycle[phase][key] = 0
        else:
            del cycle[phase][key]
        with patch.object(torch.cuda, "memory_stats", side_effect=calibration + snapshots):
            measured = assert_cuda_output_only(images.clone, images, images)
        assert measured is available


@_CUDA
@pytest.mark.parametrize("release", [2, 5], ids=["calibration", "operation"])
@pytest.mark.parametrize("metric", ["requested_bytes", "allocated_bytes"])
def test_cuda_peak_checks_live_bytes_even_without_peak(release: int, metric: str) -> None:
    images = torch.full((2, 1, 4, 4), 137, dtype=torch.uint8, device="cuda")
    snapshots = [{"requested_bytes.all.current": 64, "allocated_bytes.all.current": 1024} for _ in range(6)]
    snapshots[release][f"{metric}.all.current"] += 256
    with (
        patch.object(torch.cuda, "memory_stats", side_effect=snapshots),
        pytest.raises(AssertionError, match="live bytes changed"),
    ):
        assert_cuda_output_only(images.clone, images, images)


@_CUDA
@pytest.mark.parametrize("size", [4, 16])
@pytest.mark.parametrize("fallback", [pytest.param(False, marks=_NVIDIA), True])
@pytest.mark.parametrize(
    ("name", "per_channel"), [("solarize", False), ("posterize", False), ("posterize", True), ("invert", False)]
)
def test_cuda_peak_and_no_sync(
    size: int, name: str, subtests: pytest.Subtests, *, fallback: bool, per_channel: bool
) -> None:
    images = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(size, 8192).view(size, 2, 1024, 1024)
    plan: batch.SolarizePlan | batch.PosterizePlan | batch.InvertPlan
    if name == "solarize":
        plan = batch.SolarizePlan(torch.tensor([51, 256] * (size // 2), device="cuda", dtype=torch.int16))
        expected = torch.where(images >= plan.thresholds.view(-1, 1, 1, 1), 255 - images, images)
    elif name == "posterize":
        masks = torch.tensor([240, 255] * (size // 2), device="cuda", dtype=torch.uint8)
        if per_channel:
            masks = torch.stack((masks, masks.roll(1)), dim=1)
        plan = batch.PosterizePlan(masks)
        expected = images & masks.view(size, -1, 1, 1)
    else:
        plan = batch.InvertPlan(torch.tensor([255, 0] * (size // 2), device="cuda", dtype=torch.uint8))
        expected = images ^ plan.masks.view(size, 1, 1, 1)
    apply = getattr(batch, f"apply_{name}")
    kernel = None if fallback else cuda._kernel(images.device)
    if not fallback and kernel is None:
        pytest.skip("Requires the optional NVRTC backend")
    launch = Mock(wraps=kernel.launch if kernel is not None else None)
    with patch.dict(cuda._KERNELS, {images.device: kernel._replace(launch=launch) if kernel is not None else None}):
        apply(images, plan)
        launch.reset_mock()
        measured = assert_cuda_output_only(lambda: apply(images, plan), images, expected)
    assert launch.call_count == int(not fallback)
    report_cuda_peak(subtests, measured=measured)


def _check_import_failure(loader: Mock, error: BaseException, *, recover: bool) -> None:
    device = torch.device("cuda:0")
    loader.side_effect = error
    if recover:
        assert cuda._kernel(device) is None
        assert cuda._kernel(device) is None
        device = torch.device("cuda:1")
    else:
        with pytest.raises(type(error)) as raised:
            cuda._kernel(device)
        assert raised.value is error
    loader.assert_called_once()
    loader.side_effect = None
    assert device not in cuda._KERNELS
    assert cuda._kernel(device) is not None


@pytest.fixture
def binary_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(__path__=[str(Path("/cuda"))]))


@pytest.mark.usefixtures("binary_package")
@pytest.mark.parametrize(
    ("target", "error", "recover"),
    [
        ("cuda.pathfinder", ModuleNotFoundError("cuda.pathfinder", name="cuda.pathfinder"), True),
        ("cuda.bindings.driver", ModuleNotFoundError("cuda.bindings"), True),
        ("cuda.bindings.driver", ModuleNotFoundError("No module named 'other'", name="other"), False),
        (
            "cuda.bindings.nvrtc",
            ImportError("libnvrtc.so: cannot open shared object file: No such file or directory"),
            True,
        ),
        (
            "cuda.bindings.nvrtc",
            ImportError("DLL load failed while importing nvrtc: The specified module could not be found."),
            True,
        ),
        ("cuda.bindings.nvrtc", ImportError("/other.so: file too short", name="nvrtc", path="/cuda/nvrtc.so"), False),
        ("cuda.bindings.driver", ImportError("/driver.so: file too short", name="driver"), False),
        ("cuda.bindings.nvrtc", ImportError("libnvrtc.so: cannot allocate memory"), False),
        ("cuda.bindings.driver", ImportError("unrelated import error"), False),
        ("cuda.pathfinder", FileNotFoundError(errno.ENOENT, "missing library"), True),
        ("cuda.bindings.driver", FileNotFoundError(errno.ENOENT, "missing", "/foreign/config.json"), False),
        ("cuda.bindings.driver", OSError(errno.ENOMEM, "cannot allocate memory"), False),
        ("cuda.bindings.nvrtc", OSError("dlopen(libnvrtc.dylib, 0x0006): no such file"), True),
        (
            "cuda.bindings.nvrtc",
            OSError("libnvrtc.so: cannot open shared object file: No such file or directory"),
            True,
        ),
        ("cuda.bindings.nvrtc", OSError("libnvrtc.so: cannot allocate memory"), False),
        ("cuda.bindings.driver", RuntimeError("device fault"), False),
        ("cuda.bindings.nvrtc", torch.cuda.OutOfMemoryError("allocation failed"), False),
        ("cuda.bindings.driver", KeyboardInterrupt(), False),
        ("cuda.bindings.driver", OSError(errno.EMFILE, "too many open files"), False),
        ("cuda.bindings.driver", ModuleNotFoundError("missing", name="cuda.unrelated"), False),
        ("cuda.bindings.nvrtc", ModuleNotFoundError("No module named 'other'"), False),
        ("cuda.bindings.nvrtc", ModuleNotFoundError("cannot allocate memory"), False),
        ("cuda.bindings.nvrtc", ModuleNotFoundError("No module named 'cuda.bindings.cynvrtc'"), True),
        (
            "cuda.bindings.nvrtc",
            ImportError(
                "DLL load failed while importing nvrtc: The specified module could not be found.",
                name="nvrtc",
                path="/cuda/nvrtc.pyd",
            ),
            True,
        ),
        (
            "cuda.bindings.nvrtc",
            ImportError("/nvrtc.py: file too short", name="nvrtc", path="/nvrtc.py"),
            False,
        ),
        ("cuda.bindings.driver", ModuleNotFoundError("cuda.bindings.driver: cannot allocate memory"), False),
    ],
)
def test_nvrtc_discovery_distinguishes_unavailable_from_runtime_errors(
    loaders: dict[str, Mock], target: str, error: BaseException, *, recover: bool
) -> None:
    _check_import_failure(loaders[target], error, recover=recover)


_BINARY_FAILURES = (
    "file too short",
    "cannot read file data",
    "invalid ELF header",
    "wrong ELF class: ELFCLASS32",
    "ELF file data encoding not little-endian",
    "ELF file version ident does not match current one",
    "only ET_DYN and ET_EXEC can be loaded",
    "object file has no dynamic section",
    "object file has no loadable segments",
    "undefined symbol: missing_dependency",
    "cannot dynamically load position-independent executable",
)


@pytest.mark.usefixtures("binary_package")
@pytest.mark.parametrize("binding", ["driver", "nvrtc"])
@pytest.mark.parametrize(
    ("name", "reason", "recover"),
    [
        *((kind, reason, True) for kind in ("short", "full") for reason in _BINARY_FAILURES),
        ("other", "file too short", False),
        ("short", "cannot allocate memory", False),
        ("short", "cannot read file data: Input/output error", False),
        ("full", "unrelated import error", False),
        ("short", "cannot import name 'unrelated'", False),
        ("short", "cannot open shared object file: Too many open files", False),
        ("short", "out of memory", False),
        ("full", "cannot open shared object file: Permission denied", False),
        ("full", "failed to map segment from shared object", False),
        ("short", "cannot map zero-fill pages", False),
        ("short", "cannot read file data: Stale file handle", False),
        ("full", "unknown loader failure", False),
        ("short", "shared object cannot be dlopen()ed", True),
    ],
)
def test_nvrtc_binary_import_is_scoped_to_requested_binding(
    loaders: dict[str, Mock], binding: str, name: str, reason: str, *, recover: bool
) -> None:
    target = f"cuda.bindings.{binding}"
    path = str(Path("/cuda", f"{binding}.so"))
    reported = {"short": binding, "full": target, "other": "other"}[name]
    error = ImportError(f"{path}: {reason}", name=reported, path=path)
    _check_import_failure(loaders[target], error, recover=recover)


@pytest.mark.usefixtures("binary_package")
@pytest.mark.parametrize(
    ("binding", "reported", "filename", "recover"),
    [
        ("driver", "cydriver", "cydriver.so", True),
        ("nvrtc", "cynvrtc", "cynvrtc.cpython-311-x86_64-linux-gnu.so", True),
        ("nvrtc", "cuda.bindings.cynvrtc", "cynvrtc.so", True),
        ("driver", "cydriver", "other.so", False),
        ("nvrtc", "other", "cynvrtc.so", False),
        ("nvrtc", "cydriver", "cydriver.so", False),
    ],
)
def test_nvrtc_import_checks_binary_dependency(
    loaders: dict[str, Mock], binding: str, reported: str, filename: str, *, recover: bool
) -> None:
    path = str(Path("/cuda", filename))
    error = ImportError(f"{path}: invalid ELF header", name=reported, path=path)
    _check_import_failure(loaders[f"cuda.bindings.{binding}"], error, recover=recover)


@pytest.mark.parametrize("binding", ["driver", "nvrtc"])
@pytest.mark.parametrize("origin", ["cuda.bindings", "foreign"])
def test_nvrtc_redirected_companion_requires_cython_initializer(
    loaders: dict[str, Mock], binding: str, origin: str
) -> None:
    def fail(error: ImportError) -> None:
        raise error

    # Cython's import of its paired extension leaves only this initializer frame.
    module = f"{origin}.{binding}"
    initializer = FunctionType(fail.__code__.replace(co_name=f"init {module}"), {"__name__": module})
    name = f"cy{binding}"
    path = str(Path("/redirect", f"{name}.so"))
    with pytest.raises(ImportError) as caught:
        initializer(ImportError(f"{path}: file too short", name=name, path=path))
    _check_import_failure(loaders[f"cuda.bindings.{binding}"], caught.value, recover=origin == "cuda.bindings")


@pytest.mark.parametrize("binding", ["driver", "nvrtc"])
@pytest.mark.parametrize("dependency", ["driver", "nvrtc", "utils"])
def test_nvrtc_missing_internal_module(loaders: dict[str, Mock], binding: str, dependency: str) -> None:
    name = f"cuda.bindings._internal.{dependency}"
    error = ModuleNotFoundError(f"No module named '{name}'", name=name)
    _check_import_failure(loaders[f"cuda.bindings.{binding}"], error, recover=True)


@pytest.mark.parametrize(
    ("target", "missing", "recover"),
    [
        ("cuda.bindings.driver", "cuda.bindings._version", True),
        ("cuda.bindings.nvrtc", "cuda.bindings.utils._envvar", True),
        ("cuda.pathfinder", "cuda.pathfinder._dynamic_libs.load_dl_common", True),
        ("cuda.bindings.driver", "cuda.bindings_extra.utils", False),
        ("cuda.pathfinder", "cuda.pathfinder_extra.loader", False),
    ],
)
def test_nvrtc_missing_package_dependency(
    loaders: dict[str, Mock], target: str, missing: str, *, recover: bool
) -> None:
    error = ModuleNotFoundError(f"No module named '{missing}'", name=missing)
    _check_import_failure(loaders[target], error, recover=recover)


@pytest.fixture
def cuda_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "cuda"
    root.mkdir()
    (root / "__init__.py").write_text("attempts = 0")
    monkeypatch.syspath_prepend(tmp_path)
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == "cuda" or name.startswith("cuda."):
                del sys.modules[name]
        yield root


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Real ELF extension load error")
@pytest.mark.parametrize("name", ["driver", "nvrtc", "cydriver", "cynvrtc"])
@pytest.mark.parametrize("redirect", [False, True])
def test_nvrtc_binary_origin(loaders: dict[str, Mock], cuda_package: Path, name: str, *, redirect: bool) -> None:
    foreign = cuda_package.parent / "foreign"
    foreign.mkdir()
    (foreign / "__init__.py").touch()
    path = foreign / f"{name}.so"
    path.touch()
    package = cuda_package / "bindings"
    package.mkdir()
    (package / "__init__.py").write_text("" if redirect else f"import foreign.{name}")
    target = f"cuda.bindings.{name}"
    loader = loaders[f"cuda.bindings.{name.removeprefix('cy')}"]
    loader.side_effect = lambda: import_module(target)
    finder = Mock()
    finder.find_spec.side_effect = lambda fullname, *_: (
        spec_from_file_location(fullname, path) if redirect and fullname == target else None
    )
    device = torch.device("cuda:0")
    with patch.object(sys, "meta_path", [finder, *sys.meta_path]):
        for _ in range(2):
            if redirect:
                assert cuda._kernel(device) is None
            else:
                with pytest.raises(ImportError) as caught:
                    cuda._kernel(device)
                assert caught.value.path == str(path)
                assert device not in cuda._KERNELS
    assert loader.call_count == (1 if redirect else 2)
    loader.side_effect = None
    if not redirect:
        kernel = cuda._kernel(device)
        assert kernel is not None and cuda._kernel(device) is kernel


@pytest.mark.parametrize(
    ("parent", "child", "init_mode", "recover"),
    [
        ("cuda.bindings", "utils", "missing", True),
        ("cuda.bindings.utils", "_add_cuda_native_handle_getter", "missing", True),
        ("cuda.bindings.utils", "_add_cuda_native_handle_getter", "empty", True),
        (
            "cuda.pathfinder._dynamic_libs",
            "load_dl_windows" if sys.platform == "win32" else "load_dl_linux",
            "missing",
            True,
        ),
        ("cuda.pathfinder._binaries", "supported_nvidia_binaries", "missing", True),
        ("cuda.pathfinder._binaries", "windows_nsight", "missing", True),
        ("cuda.pathfinder._utils", "windows_arch", "missing", True),
        ("cuda.bindings", "unknown_attribute", "missing", False),
        ("cuda.pathfinder._dynamic_libs", "utils", "missing", False),
        ("cuda.bindings_extra", "utils", "missing", False),
        ("cuda.pathfinder_extra", "load_dl_linux", "missing", False),
        ("cuda.unrelated", "utils", "missing", False),
    ],
)
def test_nvrtc_missing_from_import(
    loaders: dict[str, Mock], cuda_package: Path, parent: str, child: str, init_mode: str, *, recover: bool
) -> None:
    # Exercise CPython's actual ImportError for both a failed package initializer and a namespace package.
    _, package, *subpackages = parent.split(".")
    folder = cuda_package / package
    leaf = folder.joinpath(*subpackages)
    leaf.mkdir(parents=True)
    if init_mode == "empty":
        (leaf / "__init__.py").write_text("")
    (folder / "__init__.py").write_text(f"import cuda\ncuda.attempts += 1\nfrom {parent} import {child}\n")
    with pytest.raises(ImportError) as caught:
        import_module(f"cuda.{package}")
    assert type(caught.value) is ImportError and caught.value.name == parent
    target = "cuda.pathfinder" if package == "pathfinder" else "cuda.bindings.driver"
    _check_import_failure(loaders[target], caught.value, recover=recover)
    assert sys.modules["cuda"].attempts == 1


@pytest.mark.parametrize(
    ("parent", "symbol"),
    [
        ("bindings.utils", "_add_cuda_native_handle_getter"),
        ("pathfinder", "load_nvidia_dynamic_lib"),
        ("bindings._version", "__version__"),
        ("pathfinder._dynamic_libs.platform_loader", "LOADER"),
        ("pathfinder._dynamic_libs.load_dl_common", "DynamicLibNotFoundError"),
        ("pathfinder._dynamic_libs.search_steps", "derive_ctk_root"),
        ("pathfinder._utils.windows_arch", "windows_machine_arch"),
        ("pathfinder._binaries.supported_nvidia_binaries", "SUPPORTED_BINARIES"),
        # Direct imports observed while loading bindings 13.5.1 and pathfinder 1.10.2.
        # Keep the oracle independent of the classifier, including eagerly imported re-exports.
        ("bindings.utils._envvar", "envvar_bool"),
        ("bindings.utils._nvvm_utils", "check_nvvm_compiler_options"),
        ("bindings.utils._ptx_utils", "get_minimal_required_cuda_ver_from_ptx_ver"),
        ("bindings.utils._ptx_utils", "get_ptx_ver"),
        ("bindings.utils._version_check", "warn_if_cuda_major_version_mismatch"),
        ("pathfinder._binaries.find_nvidia_binary_utility", "find_nvidia_binary_utility"),
        ("pathfinder._dynamic_libs.canary_probe", "resolve_ctk_root_via_canary"),
        ("pathfinder._dynamic_libs.descriptor_catalog", "DESCRIPTOR_CATALOG"),
        ("pathfinder._dynamic_libs.descriptor_catalog", "DescriptorSpec"),
        ("pathfinder._dynamic_libs.descriptor_catalog", "LibRules"),
        ("pathfinder._dynamic_libs.lib_descriptor", "LIB_DESCRIPTORS"),
        ("pathfinder._dynamic_libs.lib_descriptor", "LibDescriptor"),
        ("pathfinder._dynamic_libs.load_dl_common", "DynamicLibNotAvailableError"),
        ("pathfinder._dynamic_libs.load_dl_common", "DynamicLibUnknownError"),
        ("pathfinder._dynamic_libs.load_dl_common", "LoadedDL"),
        ("pathfinder._dynamic_libs.load_dl_common", "load_dependencies"),
        ("pathfinder._dynamic_libs.load_nvidia_dynamic_lib", "load_nvidia_dynamic_lib"),
        ("pathfinder._dynamic_libs.search_platform", "FindResult"),
        ("pathfinder._dynamic_libs.search_platform", "NotFound"),
        ("pathfinder._dynamic_libs.search_platform", "SearchContext"),
        ("pathfinder._dynamic_libs.search_platform", "find_lib_in_dir"),
        ("pathfinder._dynamic_libs.search_platform", "find_lib_in_site_packages"),
        ("pathfinder._dynamic_libs.search_platform", "search_context"),
        ("pathfinder._dynamic_libs.search_steps", "EARLY_FIND_STEPS"),
        ("pathfinder._dynamic_libs.search_steps", "FindResult"),
        ("pathfinder._dynamic_libs.search_steps", "LATE_FIND_STEPS"),
        ("pathfinder._dynamic_libs.search_steps", "NotFound"),
        ("pathfinder._dynamic_libs.search_steps", "SearchContext"),
        ("pathfinder._dynamic_libs.search_steps", "find_via_ctk_root"),
        ("pathfinder._dynamic_libs.search_steps", "first_hit"),
        ("pathfinder._dynamic_libs.search_steps", "run_find_steps"),
        ("pathfinder._dynamic_libs.subprocess_protocol", "DYNAMIC_LIB_SUBPROCESS_CWD"),
        ("pathfinder._dynamic_libs.subprocess_protocol", "DynamicLibSubprocessPayload"),
        ("pathfinder._dynamic_libs.subprocess_protocol", "MODE_CANARY"),
        ("pathfinder._dynamic_libs.subprocess_protocol", "STATUS_OK"),
        ("pathfinder._dynamic_libs.subprocess_protocol", "build_dynamic_lib_subprocess_command"),
        ("pathfinder._dynamic_libs.subprocess_protocol", "parse_dynamic_lib_subprocess_payload"),
        ("pathfinder._dynamic_libs.supported_nvidia_libs", "ALL_AVAILABLE_LIBNAMES"),
        ("pathfinder._dynamic_libs.supported_nvidia_libs", "SUPPORTED_LIBNAMES"),
        ("pathfinder._headers.find_nvidia_headers", "LocatedHeaderDir"),
        ("pathfinder._headers.find_nvidia_headers", "find_nvidia_header_directory"),
        ("pathfinder._headers.find_nvidia_headers", "locate_nvidia_header_directory"),
        ("pathfinder._headers.header_descriptor", "HEADER_DESCRIPTORS"),
        ("pathfinder._headers.header_descriptor", "platform_include_subdirs"),
        ("pathfinder._headers.header_descriptor", "resolve_conda_anchor"),
        ("pathfinder._headers.header_descriptor", "system_install_dir_patterns"),
        ("pathfinder._headers.header_descriptor_catalog", "HEADER_DESCRIPTOR_CATALOG"),
        ("pathfinder._headers.header_descriptor_catalog", "HeaderDescriptorSpec"),
        ("pathfinder._headers.supported_nvidia_headers", "SUPPORTED_HEADERS_CTK"),
        ("pathfinder._static_libs.find_bitcode_lib", "BitcodeLibNotFoundError"),
        ("pathfinder._static_libs.find_bitcode_lib", "LocatedBitcodeLib"),
        ("pathfinder._static_libs.find_bitcode_lib", "SUPPORTED_BITCODE_LIBS"),
        ("pathfinder._static_libs.find_bitcode_lib", "find_bitcode_lib"),
        ("pathfinder._static_libs.find_bitcode_lib", "locate_bitcode_lib"),
        ("pathfinder._static_libs.find_static_lib", "LocatedStaticLib"),
        ("pathfinder._static_libs.find_static_lib", "SUPPORTED_STATIC_LIBS"),
        ("pathfinder._static_libs.find_static_lib", "StaticLibNotFoundError"),
        ("pathfinder._static_libs.find_static_lib", "find_static_lib"),
        ("pathfinder._static_libs.find_static_lib", "locate_static_lib"),
        ("pathfinder._static_libs.locate_file", "locate_file"),
        ("pathfinder._utils.ctk_root_canary", "CTK_ROOT_CANARY_ANCHOR_LIBNAMES"),
        ("pathfinder._utils.env_vars", "get_conda_prefix"),
        ("pathfinder._utils.env_vars", "get_cuda_path_or_home"),
        ("pathfinder._utils.find_sub_dirs", "find_sub_dirs_all_sitepackages"),
        ("pathfinder._utils.found_via", "FOUND_VIA_CONDA"),
        ("pathfinder._utils.found_via", "FOUND_VIA_CUDA_PATH"),
        ("pathfinder._utils.found_via", "FOUND_VIA_PROGRAM_FILES"),
        ("pathfinder._utils.found_via", "FOUND_VIA_SITE_PACKAGES"),
        ("pathfinder._utils.found_via", "FOUND_VIA_SUPPORTED_INSTALL_DIR"),
        ("pathfinder._utils.found_via", "FOUND_VIA_SYSTEM_CTK_ROOT"),
        ("pathfinder._utils.found_via", "FOUND_VIA_SYSTEM_SEARCH"),
        ("pathfinder._utils.found_via", "FOUND_VIA_WAS_ALREADY_LOADED_FROM_ELSEWHERE"),
        ("pathfinder._utils.path_sort", "numeric_aware_path_sort_key"),
        ("pathfinder._utils.platform_aware", "LINUX"),
        ("pathfinder._utils.platform_aware", "OsName"),
        ("pathfinder._utils.platform_aware", "Platform"),
        ("pathfinder._utils.platform_aware", "WINDOWS_ARM64"),
        ("pathfinder._utils.platform_aware", "WINDOWS_X64"),
        ("pathfinder._utils.platform_aware", "WindowsArch"),
        ("pathfinder._utils.platform_aware", "current_platform"),
        ("pathfinder._utils.resolve_path", "resolve_path"),
        ("pathfinder._utils.windows_arch", "UnsupportedArchError"),
        ("pathfinder._version", "__version__"),
    ],
)
@pytest.mark.parametrize("present", [False, True])
def test_nvrtc_from_import_requires_missing_attribute(
    loaders: dict[str, Mock], cuda_package: Path, parent: str, symbol: str, *, present: bool
) -> None:
    module = cuda_package.joinpath(*parent.split("."))
    if parent in ("bindings.utils", "pathfinder"):
        module.mkdir(parents=True)  # Namespace packages without __init__.py.
    else:
        module.parent.mkdir(parents=True)
        module.with_suffix(".py").touch()
    (cuda_package / "consumer.py").write_text(f"from cuda.{parent} import {symbol}")
    with pytest.raises(ImportError) as caught:
        import_module("cuda.consumer")
    assert caught.value.name == f"cuda.{parent}"
    if present:
        # The same message is insufficient evidence if the module actually exports the name.
        setattr(sys.modules[f"cuda.{parent}"], symbol, object())
    target = "cuda.pathfinder" if parent.startswith("pathfinder") else "cuda.bindings.driver"
    _check_import_failure(loaders[target], caught.value, recover=not present)


def test_nvrtc_nested_import_retry(loaders: dict[str, Mock], cuda_package: Path) -> None:
    package = cuda_package / "bindings" / "utils"
    package.mkdir(parents=True)
    init = package / "__init__.py"
    counter = "import cuda\ncuda.attempts += 1\n"
    init.write_text(counter + "from cuda.bindings.utils import unknown_attribute")
    driver = loaders["cuda.bindings.driver"]

    def load_driver() -> Mock:
        import_module("cuda.bindings.utils")
        return driver.return_value

    driver.side_effect = load_driver
    device = torch.device("cuda:0")
    for attempt in (1, 2):
        with pytest.raises(ImportError, match="unknown_attribute"):
            cuda._kernel(device)
        assert device not in cuda._KERNELS and sys.modules["cuda"].attempts == attempt
    init.write_text(counter)
    kernel = cuda._kernel(device)
    assert kernel is not None and cuda._kernel(device) is kernel
    assert sys.modules["cuda"].attempts == 3


@pytest.mark.parametrize(
    ("target", "stub"),
    [
        ("cuda.pathfinder", SimpleNamespace(__name__="cuda.pathfinder")),
        ("cuda.pathfinder", SimpleNamespace(__name__="cuda.pathfinder", DynamicLibNotFoundError=object())),
        ("cuda.bindings.driver", SimpleNamespace(__name__="cuda.bindings.driver")),
        ("cuda.bindings.nvrtc", SimpleNamespace(__name__="cuda.bindings.nvrtc")),
    ],
)
def test_nvrtc_missing_package_api_falls_back(loaders: dict[str, Mock], target: str, stub: SimpleNamespace) -> None:
    device = torch.device("cuda:0")
    healthy = loaders[target].return_value
    loaders[target].return_value = stub
    assert cuda._kernel(device) is None
    assert cuda._kernel(device) is None
    assert cuda._KERNELS[device] is None
    loaders[target].assert_called_once()
    if target == "cuda.pathfinder":
        loaders["cuda.bindings.driver"].assert_not_called()
        loaders["cuda.bindings.nvrtc"].assert_not_called()
    loaders[target].return_value = healthy
    other = torch.device("cuda:1")
    assert other not in cuda._KERNELS
    assert cuda._kernel(other) is not None


@pytest.mark.parametrize("kind", ["from_import", "module_not_found"])
@pytest.mark.parametrize("failure", [MemoryError, OSError])
@pytest.mark.parametrize("context", ["caller", "nested", "cause"])
def test_nvrtc_from_import_in_exception_handler(
    loaders: dict[str, Mock], cuda_package: Path, kind: str, failure: type[Exception], context: str
) -> None:
    package = cuda_package / "bindings"
    package.mkdir()
    statement = "from cuda.bindings import utils" if kind == "from_import" else "import cuda.bindings._version"
    (package / "__init__.py").write_text(statement)
    target = "cuda.bindings.driver"
    device = torch.device("cuda:0")
    caller = failure("caller")
    inner = failure("loader")

    def load_driver() -> None:
        if context == "nested":
            try:
                raise inner
            except failure:
                import_module(target)
        else:
            try:
                import_module(target)
            except ImportError as error:
                if context == "cause":
                    raise error from inner
                raise

    loader = loaders[target]
    loader.side_effect = load_driver
    try:
        raise caller
    except failure:
        if context == "caller":
            assert cuda._kernel(device) is None
            assert cuda._kernel(device) is None
        else:
            with pytest.raises(ImportError) as caught:
                cuda._kernel(device)
            assert (caught.value.__cause__ if context == "cause" else caught.value.__context__) is inner
            assert device not in cuda._KERNELS
        assert sys.exception() is caller
    loader.assert_called_once()


def _raise_missing_library() -> None:
    raise FileNotFoundError(errno.ENOENT, "missing library")


@pytest.mark.parametrize("stage", ["finder", "driver", "create", "load", "lookup"])
@pytest.mark.parametrize("failure", ["caller", "memory", "io", "foreign"])
def test_nvrtc_missing_library_preserves_nested_failures(loaders: dict[str, Mock], stage: str, failure: str) -> None:
    class NotFoundError(RuntimeError):
        pass

    finder = loaders["cuda.pathfinder"]
    finder.return_value.DynamicLibNotFoundError = NotFoundError
    driver = loaders["cuda.bindings.driver"].return_value
    method = {
        "finder": finder,
        "driver": loaders["cuda.bindings.driver"],
        "create": loaders["cuda.bindings.nvrtc"].return_value.nvrtcCreateProgram,
        "load": driver.cuModuleLoadData,
        "lookup": driver.cuModuleGetFunction,
    }[stage]
    inner = OSError(errno.EIO, "read failed") if failure == "io" else MemoryError()
    foreign = FileNotFoundError(errno.ENOENT, "No such file or directory", "/foreign/config.json")
    device = torch.device("cuda:0")

    def missing() -> None:
        if stage == "load":
            raise NotFoundError
        try:
            _raise_missing_library()
        except FileNotFoundError as error:
            if stage == "lookup":
                raise RuntimeError("Failed to dlopen /libnvrtc.so: missing") from error
            raise

    def fail(*_args: object) -> None:
        if failure == "foreign":
            raise foreign
        if failure == "caller":
            missing()
        else:
            try:
                raise inner
            except (MemoryError, OSError):
                missing()

    def check_calls(caller: BaseException) -> None:
        for _ in range(2):
            if failure == "caller":
                assert cuda._kernel(device) is None
            else:
                with pytest.raises((FileNotFoundError, RuntimeError)) as caught:
                    cuda._kernel(device)
                if failure == "foreign":
                    assert caught.value is foreign
                else:
                    assert (caught.value.__cause__ or caught.value).__context__ is inner
                assert device not in cuda._KERNELS
            assert sys.exception() is caller

    method.side_effect = fail
    try:
        raise type(inner)("caller")
    except (MemoryError, OSError) as caller:
        check_calls(caller)
    assert method.call_count == (1 if failure == "caller" else 2)
    assert driver.cuModuleUnload.call_count == (method.call_count if stage == "lookup" else 0)
    if failure != "caller":
        method.side_effect = None
        assert cuda._kernel(device) is not None


@pytest.mark.parametrize("failure", ["missing", "present", "foreign", "memory", "io", "mismatched_parent"])
def test_nvrtc_from_import_preserves_other_errors(loaders: dict[str, Mock], cuda_package: Path, failure: str) -> None:
    package = cuda_package / "bindings"
    package.mkdir()
    init = package / "__init__.py"
    init.touch()
    import_module("cuda")
    path = cuda_package / "other" / "__init__.py" if failure == "foreign" else init
    message = (
        "cannot import name 'utils' from 'other'"
        if failure == "mismatched_parent"
        else "cannot import name 'utils' from 'cuda.bindings'"
    )
    error = ImportError(f"{message} ({path})", name="cuda.bindings", path=str(path))
    if failure == "present":
        (package / "utils.py").write_text("raise ImportError('broken module')")
    elif failure == "memory":
        error.__cause__ = MemoryError()
    elif failure == "io":
        error.__cause__ = OSError(errno.EIO, "read failed")
    _check_import_failure(loaders["cuda.bindings.driver"], error, recover=failure == "missing")


def test_nvrtc_broken_present_submodule_propagates(loaders: dict[str, Mock], cuda_package: Path) -> None:
    package = cuda_package / "bindings"
    package.mkdir()
    (package / "__init__.py").write_text("from cuda.bindings import utils")
    (package / "utils.py").write_text("raise ImportError('broken module')")
    with pytest.raises(ImportError, match="broken module") as caught:
        import_module("cuda.bindings")
    _check_import_failure(loaders["cuda.bindings.driver"], caught.value, recover=False)


@pytest.mark.parametrize(
    ("origin", "message", "recover"),
    [
        ("cuda.bindings.driver", "cannot import name _add_cuda_native_handle_getter", True),
        ("cuda.bindings._internal.driver", "cannot import name load_nvidia_dynamic_lib", True),
        ("cuda.bindings._internal.nvrtc", "cannot import name load_nvidia_dynamic_lib", True),
        ("cuda.bindings.driver", "cannot import name FastEnum", True),
        ("cuda.bindings.nvrtc", "cannot import name FastEnum", True),
        ("cuda.bindings._internal.driver", "cannot import name FastEnum", False),
        ("cuda.bindings._internal.nvrtc", "cannot import name FastEnum", False),
        ("cuda.bindings.nvrtc", "cannot import name _add_cuda_native_handle_getter", False),
        ("cuda.bindings.nvrtc", "cannot import name load_nvidia_dynamic_lib", False),
        ("foreign.module", "cannot import name FastEnum", False),
        ("cuda.bindings.driver", "cannot import name load_nvidia_dynamic_lib", False),
        ("cuda.bindings._internal.driver", "cannot import name _add_cuda_native_handle_getter", False),
        ("cuda.bindings.nvrtc", "cannot import name _helper", False),
        ("cuda.bindings.driver", "broken module", False),
        ("cuda.bindings.driver", "cannot import name not an identifier", False),
        ("foreign.module", "cannot import name _add_cuda_native_handle_getter", False),
        ("cuda.bindings_extra", "cannot import name _add_cuda_native_handle_getter", False),
    ],
)
def test_nvrtc_cython_from_import_checks_origin_module(
    loaders: dict[str, Mock], origin: str, message: str, *, recover: bool
) -> None:
    def raise_import_error(text: str) -> None:
        raise ImportError(text)

    bound = FunctionType(raise_import_error.__code__, {"__name__": origin, "ImportError": ImportError})
    with pytest.raises(ImportError) as caught:
        bound(message)
    target = "cuda.bindings.nvrtc" if origin.endswith(".nvrtc") else "cuda.bindings.driver"
    _check_import_failure(loaders[target], caught.value, recover=recover)


@pytest.mark.parametrize(
    ("name", "folder", "recover"),
    [
        ("utils", "/cuda/bindings/_internal", True),
        ("cuda.bindings._internal.utils", "/cuda/bindings/_internal", True),
        ("other.utils", "/cuda/bindings/_internal", False),
        ("utils", "/other", False),
        ("utils", "/other/cuda/bindings/_internal", False),
        ("driver", "/cuda/bindings/_internal", False),
    ],
)
def test_nvrtc_internal_extension_requires_its_package(
    loaders: dict[str, Mock], monkeypatch: pytest.MonkeyPatch, name: str, folder: str, *, recover: bool
) -> None:
    package = SimpleNamespace(__path__=[str(Path("/cuda/bindings/_internal"))])
    monkeypatch.setitem(sys.modules, "cuda.bindings._internal", package)
    path = str(Path(folder, "utils.cpython-311-x86_64-linux-gnu.so"))
    error = ImportError(f"{path}: file too short", name=name, path=path)
    _check_import_failure(loaders["cuda.bindings.driver"], error, recover=recover)


@pytest.mark.usefixtures("binary_package")
@pytest.mark.parametrize("binding", ["driver", "nvrtc"])
@pytest.mark.parametrize(
    ("reason", "recover"),
    [
        ("No such file or directory", True),
        ("Cannot allocate memory", False),
        ("Input/output error", False),
        ("Permission denied", False),
    ],
)
def test_nvrtc_extension_dependency_error(
    loaders: dict[str, Mock], binding: str, reason: str, *, recover: bool
) -> None:
    # CPython identifies the extension in metadata, but the loader names its dependency.
    error = ImportError(
        f"libdependency.so: cannot open shared object file: {reason}", name=binding, path=f"/cuda/{binding}.so"
    )
    _check_import_failure(loaders[f"cuda.bindings.{binding}"], error, recover=recover)


@pytest.mark.usefixtures("binary_package")
@pytest.mark.parametrize("cause", [None, MemoryError(), OSError(errno.ENOMEM, "out of memory")])
def test_nvrtc_binary_import_preserves_memory_failure(loaders: dict[str, Mock], cause: Exception | None) -> None:
    path = str(Path("/cuda/nvrtc.so"))
    error = ImportError(f"{path}: file too short", name="nvrtc", path=path)
    error.__cause__ = cause
    _check_import_failure(loaders["cuda.bindings.nvrtc"], error, recover=cause is None)


@pytest.mark.parametrize("entry", ["nvrtc", "unrelated"])
def test_nvrtc_import_requires_the_requested_entry_point(loaders: dict[str, Mock], entry: str) -> None:
    target = "cuda.bindings.nvrtc"
    message = f"dynamic module does not define module export function (PyInit_{entry})"
    error = ImportError(message, name=target, path="/nvrtc.so")
    _check_import_failure(loaders[target], error, recover=entry == "nvrtc")


@pytest.fixture
def loaders() -> Iterator[dict[str, Mock]]:
    rtc = Mock()
    rtc.nvrtcCreateProgram.return_value = (0, "program")
    rtc.nvrtcCompileProgram.return_value = (0,)
    rtc.nvrtcDestroyProgram.return_value = (0,)
    rtc.nvrtcGetCUBINSize.return_value = (0, 1)
    rtc.nvrtcGetCUBIN.return_value = (0,)
    driver = Mock()
    driver.cuModuleLoadData.return_value = (0, "module")
    driver.cuModuleGetFunction.return_value = (0, "function")
    driver.cuModuleUnload.return_value = (0,)
    imports = {
        "cuda.bindings.driver": Mock(return_value=driver),
        "cuda.bindings.nvrtc": Mock(return_value=rtc),
        "cuda.pathfinder": Mock(return_value=SimpleNamespace(DynamicLibNotFoundError=FileNotFoundError)),
    }
    with (
        patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
        patch.object(torch.cuda, "set_device"),
        patch.object(cuda, "_CONTEXT", SimpleNamespace()),
        patch.object(cuda, "import_module", side_effect=lambda name: imports[name]()),
        patch.object(cuda, "_KERNELS", {}),
    ):
        yield imports


@pytest.fixture
def bindings(loaders: dict[str, Mock]) -> tuple[Mock, Mock]:
    return loaders["cuda.bindings.nvrtc"].return_value, loaders["cuda.bindings.driver"].return_value


@pytest.fixture
def pathfinder(cuda_package: Path) -> ModuleType:
    folder = cuda_package / "pathfinder" / "_dynamic_libs"
    folder.mkdir(parents=True)
    loader = "load_dl_windows" if sys.platform == "win32" else "load_dl_linux"
    (folder / f"{loader}.py").touch()
    # Real attribute lookups supply the owner, name and traceback Python attaches to AttributeError.
    (folder / "load_nvidia_dynamic_lib.py").write_text(
        f"from . import {loader} as LOADER\n"
        "def _load_lib_no_cache():\n"
        "    return LOADER.check_if_already_loaded_from_elsewhere() or LOADER.load_with_abs_path()\n"
        "def _load_driver_lib_no_cache(method='load_with_system_search'):\n"
        "    return getattr(LOADER, method)()\n"
    )
    return import_module("cuda.pathfinder._dynamic_libs.load_nvidia_dynamic_lib")


@pytest.mark.parametrize("missing", ["empty", "check", "absolute", "system", "unused"])
def test_nvrtc_pathfinder_loader_method(bindings: tuple[Mock, Mock], pathfinder: ModuleType, missing: str) -> None:
    rtc, driver = bindings
    loader = pathfinder.LOADER
    if missing not in ("empty", "check"):
        loader.check_if_already_loaded_from_elsewhere = Mock(return_value=missing == "unused")
    if missing not in ("empty", "absolute", "unused"):
        loader.load_with_abs_path = Mock()
    if missing not in ("empty", "system", "unused"):
        loader.load_with_system_search = Mock()
    device = torch.device("cuda:0")
    call = driver.cuModuleLoadData if missing == "system" else rtc.nvrtcCreateProgram
    lookup = pathfinder._load_driver_lib_no_cache if missing == "system" else pathfinder._load_lib_no_cache

    def prepare(*_args: object) -> Any:
        lookup()
        return call.return_value

    call.side_effect = prepare
    caller = LookupError("caller")
    try:
        raise caller
    except LookupError:
        first = cuda._kernel(device)
        assert (first is not None) == (missing == "unused")
        assert cuda._kernel(device) is first and cuda._KERNELS[device] is first
        assert sys.exception() is caller
    call.assert_called_once()
    call.side_effect = None
    assert cuda._kernel(torch.device("cuda:1")) is not None


@pytest.mark.parametrize("failure", ["owner", "name", "frame", "body", "initializer", "cause", "memory", "io"])
def test_nvrtc_pathfinder_loader_error_propagates(
    bindings: tuple[Mock, Mock], pathfinder: ModuleType, cuda_package: Path, failure: str
) -> None:
    rtc, _ = bindings
    device = torch.device("cuda:0")
    loader = pathfinder.LOADER
    lookup = pathfinder._load_driver_lib_no_cache
    if failure == "owner":
        vars(pathfinder)["LOADER"] = ModuleType(loader.__name__)
    elif failure == "body":

        def broken_loader() -> None:
            loader.load_with_abs_path()

        loader.load_with_system_search = broken_loader
    elif failure == "initializer":
        (cuda_package / "broken.py").write_text("raise AttributeError('initializer')")

    def prepare(*_args: object) -> None:
        if failure == "name":
            lookup("unknown_method")
        elif failure == "frame":
            loader.load_with_system_search()
        elif failure == "initializer":
            import_module("cuda.broken")
        elif failure in ("memory", "io"):
            try:
                raise MemoryError if failure == "memory" else OSError(errno.EIO, "read failed")
            except (MemoryError, OSError):
                lookup()
        else:
            try:
                lookup()
            except AttributeError as error:
                if failure == "cause":
                    raise error from MemoryError()
                raise

    rtc.nvrtcCreateProgram.side_effect = prepare
    for _ in range(2):
        with pytest.raises(AttributeError):
            cuda._kernel(device)
        assert device not in cuda._KERNELS
    rtc.nvrtcCreateProgram.side_effect = None
    assert cuda._kernel(device) is not None


@pytest.mark.parametrize(
    ("message", "cause", "recover"),
    [
        ("Failed to dlopen /libnvrtc.so: missing", OSError("dep.so: No such file or directory"), True),
        ("Failed to dlopen /libnvrtc.so: missing", OSError(errno.ENOENT, "missing", "/libnvrtc.so"), True),
        ("Failed to dlopen /libnvrtc.so: missing", OSError(errno.ENOENT, "missing", "/other.so"), False),
        ("Failed to dlopen /libnvrtc.so: allocation failed", OSError(errno.ENOMEM, "out of memory"), False),
        ("Failed to load DLL at nvrtc.dll: Windows error 126", None, True),
        ("Failed to load DLL at nvrtc.dll: Windows error 8", None, False),
        ("device fault", FileNotFoundError("no such file"), False),
        ("Failed to load DLL at nvrtc.dll: Windows error 193", None, True),
        *(
            (f"Failed to dlopen /libnvrtc.so: /libnvrtc.so: {reason}", OSError(f"/libnvrtc.so: {reason}"), True)
            for reason in _BINARY_FAILURES
        ),
        ("Failed to dlopen /libnvrtc.so: /other.so: file too short", OSError("/other.so: file too short"), False),
        ("Failed to dlopen /libnvrtc.so: read failed", OSError(errno.EIO, "cannot read file data"), False),
        ("Failed to dlopen /libnvrtc.so: bad format", OSError(errno.ENOEXEC, "bad format"), True),
        ("Failed to dlopen /libnvrtc.so: bad format", OSError(errno.ENOEXEC, "bad format", "/other.so"), False),
        (
            "Failed to dlopen /libnvrtc.so: read failed",
            OSError("/libnvrtc.so: cannot read file data: Input/output error"),
            False,
        ),
        ("Failed to dlopen /libnvrtc.so: allocation failed", OSError("/libnvrtc.so: cannot allocate memory"), False),
        ("Failed to dlopen /libnvrtc.so: busy", OSError(errno.EAGAIN, "try again"), False),
        ("Failed to load DLL at nvrtc.dll: Windows error 14", None, False),
        (
            "Failed to dlopen /libnvrtc.so: dependency",
            OSError("/dependency.so: version 'v2' not found (required by /libnvrtc.so)"),
            True,
        ),
        (
            "Failed to dlopen /libnvrtc.so: dependency",
            OSError("/dependency.so: version 'v2' not found (required by /other.so)"),
            False,
        ),
        *(
            ("Failed to dlopen /libnvrtc.so: load failed", OSError(f"/libnvrtc.so: {reason}"), False)
            for reason in (
                "failed to map segment from shared object",
                "cannot map zero-fill pages",
                "cannot read file data: Stale file handle",
                "unknown loader failure",
            )
        ),
    ],
)
def test_nvrtc_lazy_load_failure_is_scoped_to_device(
    bindings: tuple[Mock, Mock], message: str, cause: OSError | None, *, recover: bool
) -> None:
    rtc, driver = bindings
    device = torch.device("cuda:0")
    failure = RuntimeError(message)
    failure.__cause__ = cause
    rtc.nvrtcCreateProgram.side_effect = failure
    if recover:
        assert cuda._kernel(device) is None
        assert cuda._kernel(device) is None
        device = torch.device("cuda:1")
    else:
        with pytest.raises(RuntimeError) as raised:
            cuda._kernel(device)
        assert raised.value is failure
    rtc.nvrtcCreateProgram.assert_called_once()
    rtc.nvrtcDestroyProgram.assert_not_called()
    assert device not in cuda._KERNELS
    rtc.nvrtcCreateProgram.side_effect = None
    kernel = cuda._kernel(device)
    assert kernel is not None and cuda._kernel(device) is kernel
    driver.cuModuleUnload.assert_not_called()


@pytest.mark.parametrize("stage", ["create", "compile", "load", "lookup", "destroy", "unload"])
@pytest.mark.parametrize("origin", ["cuda.bindings._internal.utils", "unrelated"])
def test_nvrtc_missing_symbol_only_recovers_during_setup(bindings: tuple[Mock, Mock], stage: str, origin: str) -> None:
    rtc, driver = bindings
    device = torch.device("cuda:0")
    method = {
        "create": rtc.nvrtcCreateProgram,
        "compile": rtc.nvrtcCompileProgram,
        "load": driver.cuModuleLoadData,
        "lookup": driver.cuModuleGetFunction,
        "destroy": rtc.nvrtcDestroyProgram,
        "unload": driver.cuModuleUnload,
    }[stage]
    error_type = type("FunctionNotFoundError", (RuntimeError,), {"__module__": origin})
    failure = error_type("function not found")
    method.side_effect = failure
    if stage == "unload":
        driver.cuModuleGetFunction.return_value = (SimpleNamespace(name="CUDA_ERROR_NOT_FOUND"), None)
    if origin == "unrelated" or stage in ("destroy", "unload"):
        with pytest.raises(error_type) as raised:
            cuda._kernel(device)
        assert raised.value is failure and device not in cuda._KERNELS
    else:
        assert cuda._kernel(device) is None
        assert cuda._kernel(device) is None
        assert cuda._KERNELS[device] is None
    method.assert_called_once()
    assert rtc.nvrtcDestroyProgram.call_count == int(stage != "create")
    assert driver.cuModuleUnload.call_count == int(stage in ("lookup", "unload"))
    driver.cuLaunchKernel.assert_not_called()


@pytest.mark.parametrize("stage", ["create", "load"])
def test_cancel_after_nvrtc_acquisition_releases_only_owned_handles(bindings: tuple[Mock, Mock], stage: str) -> None:
    rtc, driver = bindings
    acquired = rtc.nvrtcCreateProgram if stage == "create" else driver.cuModuleLoadData
    device = torch.device("cuda:0")
    check = cuda._check

    def interrupt(status: Any, *, preparing: bool = False) -> None:
        if preparing and acquired.called:
            raise KeyboardInterrupt
        check(status, preparing=preparing)

    with patch.object(cuda, "_check", interrupt), pytest.raises(KeyboardInterrupt):
        cuda._kernel(device)
    assert device not in cuda._KERNELS
    rtc.nvrtcDestroyProgram.assert_called_once_with("program")
    if stage == "load":
        driver.cuModuleUnload.assert_called_once_with("module")
    else:
        driver.cuModuleUnload.assert_not_called()
    driver.reset_mock()
    kernel = cuda._kernel(device)
    assert kernel is not None and cuda._kernel(device) is kernel
    driver.cuModuleUnload.assert_not_called()


@pytest.mark.parametrize(
    ("stage", "failure", "expected"),
    [
        ("create", "NVRTC_ERROR_PROGRAM_CREATION_FAILURE", None),
        ("create", "NVRTC_ERROR_OUT_OF_MEMORY", MemoryError),
        ("create", "NVRTC_ERROR_INVALID_INPUT", RuntimeError),
        ("compile", "NVRTC_ERROR_COMPILATION", None),
        ("compile", "NVRTC_ERROR_OUT_OF_MEMORY", MemoryError),
        ("load", "CUDA_ERROR_NO_BINARY_FOR_GPU", None),
        ("load", "CUDA_ERROR_OUT_OF_MEMORY", torch.cuda.OutOfMemoryError),
        ("lookup", "CUDA_ERROR_NOT_FOUND", None),
        ("lookup", "CUDA_ERROR_ILLEGAL_ADDRESS", RuntimeError),
    ],
)
def test_nvrtc_preparation_releases_resources(
    bindings: tuple[Mock, Mock], stage: str, failure: str, expected: type[Exception] | None
) -> None:
    device = torch.device("cuda:0")
    rtc, driver = bindings
    status = SimpleNamespace(name=failure)
    call = {
        "create": rtc.nvrtcCreateProgram,
        "compile": rtc.nvrtcCompileProgram,
        "load": driver.cuModuleLoadData,
        "lookup": driver.cuModuleGetFunction,
    }[stage]
    call.return_value = (status, *call.return_value[1:])
    if expected is None:
        assert cuda._kernel(device) is None
        assert cuda._kernel(device) is None
    else:
        with pytest.raises(expected, match=failure):
            cuda._kernel(device)
        assert device not in cuda._KERNELS
    call.assert_called_once()
    if stage == "create":
        rtc.nvrtcDestroyProgram.assert_not_called()
    else:
        rtc.nvrtcDestroyProgram.assert_called_once_with("program")
    if stage == "lookup":
        driver.cuModuleUnload.assert_called_once_with("module")
    else:
        driver.cuModuleUnload.assert_not_called()
    driver.cuLaunchKernel.assert_not_called()


@pytest.mark.parametrize("position", range(2, len(cuda._NAMES) + 1))
def test_nvrtc_late_lookup_unloads_incomplete_module(bindings: tuple[Mock, Mock], position: int) -> None:
    rtc, driver = bindings
    device = torch.device("cuda:0")
    missing = SimpleNamespace(name="CUDA_ERROR_NOT_FOUND")
    driver.cuModuleGetFunction.side_effect = [(0, "function")] * (position - 1) + [(missing, None)]
    assert cuda._kernel(device) is None
    assert cuda._kernel(device) is None
    rtc.nvrtcCompileProgram.assert_called_once()
    driver.cuModuleUnload.assert_called_once_with("module")
    driver.cuLaunchKernel.assert_not_called()


@_CUDA
def test_solarize_without_nvidia_build_skips_nvrtc() -> None:
    values = torch.full((2, 1, 4, 4), 51, dtype=torch.uint8, device="cuda")
    plan = batch.SolarizePlan(torch.tensor([51, 256], device="cuda", dtype=torch.int16))
    with patch.object(torch.version, "cuda", None), patch.object(cuda, "solarize") as accelerated:
        result = batch.apply_solarize(values, plan)
    accelerated.assert_not_called()
    assert torch.equal(result[0], 255 - values[0])
    assert torch.equal(result[1], values[1])


@_NVIDIA
@pytest.mark.parametrize("name", _OPERATIONS)
@pytest.mark.parametrize("status", ["CUDA_ERROR_NOT_FOUND", "CUDA_ERROR_OUT_OF_MEMORY"])
def test_launch_failure_never_falls_back(name: str, status: str) -> None:
    values = torch.zeros((2, 1, 1024, 1024), dtype=torch.uint8, device="cuda")
    plan = _sample(name, torch.Generator(device="cuda"), 2)
    launch = Mock(return_value=(SimpleNamespace(name=status),))
    kernel = cuda._Kernel(None, cuda._NAMES, launch)
    expected = torch.cuda.OutOfMemoryError if "MEMORY" in status else RuntimeError
    with (
        patch.object(torch, "empty_like", wraps=torch.empty_like) as allocate,
        patch.dict(cuda._KERNELS, {values.device: kernel}),
        pytest.raises(expected, match=status),
    ):
        getattr(batch, f"apply_{name}")(values, plan)
    allocate.assert_called_once_with(values)
    launch.assert_called_once()
    deferred = isinstance(plan, (batch.uint8._DeferredInvert, batch.uint8._DeferredPosterize))
    expected_kernel = f"{name}_draw".encode() if deferred else name.encode()
    assert launch.call_args.args[0] == expected_kernel


@_NVIDIA
def test_cold_failure_before_allocation_and_cancelled_setup_retry(
    bindings: tuple[Mock, Mock], subtests: pytest.Subtests
) -> None:
    rtc, _ = bindings

    def missing(*_args: Any) -> None:
        raise RuntimeError("Failed to dlopen /libnvrtc.so: dependency missing") from OSError(
            "dep.so: No such file or directory"
        )

    rtc.nvrtcCreateProgram.side_effect = KeyboardInterrupt
    values = torch.full((8, 3, 512, 512), 51, dtype=torch.uint8, device="cuda")
    plan = batch.SolarizePlan(torch.tensor([51] + [256] * 7, device="cuda", dtype=torch.int16))
    expected = values.clone()
    expected[0].fill_(204)
    state = torch.cuda.get_rng_state()
    with patch.object(torch, "empty_like", wraps=torch.empty_like) as allocate:
        with pytest.raises(KeyboardInterrupt):
            batch.apply_solarize(values, plan)
        allocate.assert_not_called()
        assert values.device not in cuda._KERNELS
        rtc.nvrtcCreateProgram.side_effect = missing
        peaks = [
            assert_cuda_output_only(lambda: batch.apply_solarize(values, plan), values, expected) for _ in range(2)
        ]
        assert rtc.nvrtcCreateProgram.call_count == 2
        assert allocate.call_count == 2
        assert cuda._KERNELS[values.device] is None
    assert torch.equal(state, torch.cuda.get_rng_state())
    report_cuda_peak(subtests, measured=all(peaks))
