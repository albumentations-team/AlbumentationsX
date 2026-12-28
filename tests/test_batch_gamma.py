"""Per-image and per-volume gamma selection, replay, numerical accuracy and memory use."""

from __future__ import annotations

import ctypes
import errno
import gc
import inspect
import logging
import logging.handlers
import os
import py_compile
import random
import subprocess
import sys
import threading
import weakref
import zipfile
import zipimport
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from albumentations.augmentations.pixel.functional import gamma_transform
from albumentations.batch import GammaPlan, apply_gamma, gamma, sample_gamma
from tests.helpers.tensor_memory import measure_peak_tensor_bytes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import ModuleType

_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
]
_DTYPES = [torch.uint8, torch.float16, torch.float32]


def _ramp(batch_size: int, channels: int, dtype: torch.dtype, device: str) -> torch.Tensor:
    codes = torch.arange(256, device=device, dtype=torch.uint8)
    ramp = codes if dtype == torch.uint8 else (codes.float() / 255).to(dtype)
    return ramp.view(1, 1, 16, 16).repeat(batch_size, channels, 1, 1)


def _check_curves(images: torch.Tensor, plan: GammaPlan) -> None:
    before = images.clone()
    exponents = plan.exponents.clone()
    result = apply_gamma(images, plan)
    assert result.shape == images.shape and result.dtype == images.dtype and result.device == images.device
    assert not result.requires_grad
    for image, exponent, output in zip(before.cpu(), exponents.tolist(), result.cpu(), strict=True):
        if exponent == 1:
            assert torch.equal(image, output)
        elif image.dtype == torch.uint8:
            assert torch.equal(output, gamma_transform(image, exponent))
        else:
            expected = np.power(image.float().numpy(), exponent).astype(image.numpy().dtype)
            if image.dtype == torch.float16:
                np.testing.assert_array_max_ulp(output.numpy(), expected, maxulp=1)
            else:
                np.testing.assert_allclose(output.numpy(), expected, rtol=1e-5, atol=1e-6)
        assert torch.equal(output[:, 0, 0], image[:, 0, 0])
        assert torch.equal(output[:, -1, -1], image[:, -1, -1])
    result.zero_()
    assert torch.equal(images, before)
    assert torch.equal(plan.exponents, exponents)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_sampled_curves_and_replay(device: str, dtype: torch.dtype, p: float) -> None:
    images = _ramp(16, 3, dtype, device)
    generator = torch.Generator(device=device).manual_seed(137)
    get_state = torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
    global_state = get_state()
    plan = sample_gamma(batch_size=len(images), device=images.device, generator=generator, gamma_range=(125, 200), p=p)
    assert plan.exponents.device == images.device and plan.exponents.dtype == torch.float32
    selected = plan.exponents[plan.exponents != 1]
    if p == 0:
        assert len(selected) == 0
    elif p == 1:
        assert len(selected) == len(images)
    else:
        assert 0 < len(selected) < len(images)
    assert selected.unique().numel() == len(selected)
    assert bool(((selected >= 1.25) & (selected <= 2)).all())

    after_draw = generator.get_state()
    _check_curves(images, plan)
    assert torch.equal(apply_gamma(images, plan), apply_gamma(images, plan))
    assert torch.equal(generator.get_state(), after_draw)
    assert torch.equal(get_state(), global_state)
    generator.manual_seed(137)
    repeated = sample_gamma(batch_size=len(images), device=device, generator=generator, gamma_range=(125, 200), p=p)
    assert torch.equal(plan.exponents, repeated.exponents)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("strided", [False, True])
def test_fixed_curves_at_truncation_boundaries(device: str, dtype: torch.dtype, strided: bool) -> None:
    # The two representable neighbours of 1 must not round to an identity curve before truncation.
    exponents = torch.tensor([0.01, 0.5, 1 - 2**-24, 1.0, 1 + 2**-23, 1.4, 2.0], device=device)
    images = _ramp(len(exponents), 5, dtype, device)
    if strided:
        images = images.transpose(-1, -2)
        exponents = exponents.repeat_interleave(2)[::2]
    _check_curves(images, GammaPlan(exponents))


@pytest.mark.parametrize("device", _DEVICES)
def test_separate_uniform_choices_for_selection_and_exponents(device: str) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    plan = sample_gamma(batch_size=8192, device=device, generator=generator, gamma_range=(200, 400), p=0.25)
    exponents = plan.exponents.cpu()
    selected = exponents[exponents != 1]
    assert 1800 < len(selected) < 2300
    assert torch.all((selected >= 2) & (selected <= 4))
    # Reusing the decision draw as the exponent would leave most bins empty.
    counts = torch.histc(selected, bins=4, min=2, max=4)
    assert torch.all((counts > 400) & (counts < 640))


@pytest.mark.parametrize("device", _DEVICES)
def test_fixed_percent_and_single_image_outside_autograd(device: str) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    plan = sample_gamma(batch_size=1, device=device, generator=generator, gamma_range=(200, 200), p=1)
    image = torch.tensor([[[[0.25]]]], device=device, requires_grad=True)
    result = apply_gamma(image, plan)
    assert result.item() == 0.0625
    assert not result.requires_grad


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("dual_input", ["images", "exponents"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_gamma_discards_forward_derivatives(
    device: str, dtype: torch.dtype, dual_input: str, requires_grad: bool
) -> None:
    images = torch.full((2, 1, 2, 2), 0.5, dtype=dtype, device=device, requires_grad=requires_grad)
    exponents = torch.tensor([1.0, 2.0], device=device, requires_grad=requires_grad)
    with torch.autograd.forward_ad.dual_level():
        if dual_input == "images":
            images = torch.autograd.forward_ad.make_dual(images, torch.ones_like(images))
        else:
            exponents = torch.autograd.forward_ad.make_dual(exponents, torch.ones_like(exponents))
        assert images.requires_grad == exponents.requires_grad == requires_grad
        plan = GammaPlan(exponents)
        result = apply_gamma(images, plan)
        empty = apply_gamma(images[..., :0], plan)
        for output in (result, empty):
            assert torch.autograd.forward_ad.unpack_dual(output).tangent is None
            assert not output.requires_grad and not output.is_inference()
        assert empty.shape == (2, 1, 2, 0)
        assert result[:, 0, 0, 0].tolist() == [0.5, 0.25]

    model = torch.nn.Linear(4, 1, bias=False, device=device)
    model(result.float().flatten(1)).sum().backward()
    torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 0.75))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("batch_size", [1, 2])
def test_gamma_uses_logical_exponents_of_conjugate_view(device: str, batch_size: int) -> None:
    # A one-element imaginary view is contiguous even though storage holds -2 instead of +2.
    source = torch.tensor([-2j, -1j], dtype=torch.complex64, device=device)[:batch_size]
    exponents = source.conj().imag
    assert exponents.is_neg() and exponents.is_contiguous() == (batch_size == 1)
    images = torch.full((batch_size, 1, 2, 2), 128, dtype=torch.uint8, device=device)
    expected = images.clone()
    expected[0] = 64
    plan = GammaPlan(exponents)
    for batch in (images, images.transpose(2, 3)):
        assert torch.equal(apply_gamma(batch, plan), expected)
    assert torch.all(images == 128)
    assert exponents.is_neg() and exponents.tolist() == [2.0, 1.0][:batch_size]


@pytest.mark.parametrize("device", _DEVICES)
def test_gamma_uses_logical_uint8_pixels(device: str) -> None:
    # A lazy negative of unsigned bytes maps storage code 192 to 64 and keeps zero fixed.
    ramp = _ramp(3, 1, torch.uint8, device)
    storage = -ramp
    images = torch.ops.aten._neg_view.default(storage)
    assert images.is_neg() and torch.equal(images, ramp)
    _check_curves(images, GammaPlan(torch.tensor([0.5, 1.0, 2.0], device=device)))
    assert images.is_neg() and torch.equal(storage, -ramp)


@pytest.mark.parametrize("layout", ["dense", "transposed", "channels_last", "expanded", "offset", "negative"])
@pytest.mark.parametrize("exponent", [1.0, 2.0])
def test_cpu_gamma_preserves_resizable_input_storage(layout: str, exponent: float) -> None:
    owner = torch.full((2, 3, 4, 5), 128, dtype=torch.uint8)
    if layout == "channels_last":
        owner = owner.contiguous(memory_format=torch.channels_last)
    images = owner.view_as(owner)
    if layout == "transposed":
        images = images.transpose(2, 3)
    elif layout == "expanded":
        images = images[:1].expand_as(owner)
    elif layout == "offset":
        owner[..., 0] = 0
        images = images[..., 1:]
    elif layout == "negative":
        images = torch.ops.aten._neg_view.default(owner)

    before = owner.clone()
    assert owner.untyped_storage().resizable()
    plan = GammaPlan(torch.full((2,), exponent))
    output = apply_gamma(images, plan)
    assert torch.equal(output, torch.full_like(images, 128 if exponent == 1 else 64))
    output.zero_()
    del output
    assert torch.equal(owner, before) and torch.all(plan.exponents == exponent)
    assert images.untyped_storage().resizable()
    owner.resize_(owner.numel() + 1)
    assert torch.all(images == 128)


@pytest.mark.parametrize("shape", [(0, 1, 8, 8), (1, 0, 1, 1), (2, 3, 0, 4), (2, 3, 4, 0)])
def test_empty_dimensions(shape: tuple[int, ...]) -> None:
    images = torch.empty(shape, dtype=torch.uint8)
    output = apply_gamma(images, GammaPlan(torch.ones(shape[0])))
    assert output is not images and output.shape == shape and output.dtype == images.dtype


@pytest.mark.parametrize(
    "invalid",
    [
        {"batch_size": 0},
        {"batch_size": True},
        {"gamma_range": (0, 100)},
        {"gamma_range": (120, 80)},
        {"gamma_range": (1, float("inf"))},
        {"gamma_range": (float("nan"), 100)},
        {"gamma_range": (1, 1e39)},
        {"gamma_range": (np.array([80.0]), 120)},
        {"gamma_range": (80, torch.tensor([120.0]))},
        {"gamma_range": (np.array([[80.0]]), 120), "p": 0.0},
        {"gamma_range": (80, torch.tensor([[120.0]])), "p": 0.0},
        {"gamma_range": (80, np.array(120 + 1j))},
        {"gamma_range": (torch.tensor(80.0, requires_grad=True), 120)},
        {"gamma_range": (torch.tensor(2**53 + 1), torch.tensor(2**53))},
        {"p": -0.1},
        {"p": 1.1},
        {"p": float("nan")},
        {"device": "cuda", "p": 0},
    ],
)
def test_bad_arguments_do_not_consume_draws(invalid: dict[str, Any]) -> None:
    generator = torch.Generator().manual_seed(137)
    kwargs: dict[str, Any] = {"batch_size": 8, "device": "cpu", "generator": generator}
    with pytest.raises(ValueError, match="Gamma"):
        sample_gamma(**(kwargs | invalid))
    retry = sample_gamma(**kwargs)
    fresh = sample_gamma(batch_size=8, device="cpu", generator=torch.Generator().manual_seed(137))
    assert torch.equal(retry.exponents, fresh.exponents)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_gamma_global_generator(device: str, probability: float) -> None:
    # AX #1078 F1. torch.manual_seed returns the CPU default, even in a CUDA process.
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        seeded = torch.manual_seed(137)
        assert seeded is torch.default_generator
        default = seeded if device == "cpu" else torch.cuda.default_generators[torch.cuda.current_device()]
        private, peer = default.clone_state(), default.clone_state()
        cpu_state = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all()
        kwargs: dict[str, Any] = {"device": device, "batch_size": 4, "gamma_range": (125, 200), "p": probability}
        with (
            patch.object(torch, "empty", wraps=torch.empty) as allocate,
            patch.object(torch, "rand", wraps=torch.rand) as select,
            pytest.raises(ValueError, match="private"),
        ):
            sample_gamma(generator=default, **kwargs)
        allocate.assert_not_called()
        select.assert_not_called()
        assert torch.equal(default.get_state(), peer.get_state())
        actual = sample_gamma(generator=private, **kwargs)
        expected = sample_gamma(generator=peer, **kwargs)
        assert torch.equal(actual.exponents, expected.exponents)
        assert torch.equal(private.get_state(), peer.get_state())
        assert torch.equal(torch.get_rng_state(), cpu_state)
        assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_states, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("method", ["get", "set"])
@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("private", [False, True])
def test_gamma_global_generator_shared_state(method: str, probability: float, private: bool) -> None:
    # AX #1078 review 02 F1. A private owner can also share its state with the supplied handle.
    index = torch.cuda.current_device()
    with torch.random.fork_rng(devices=[index]):
        default = torch.cuda.default_generators[index]
        default.manual_seed(137)
        torch.rand(4, device=default.device, generator=default)
        owner = default.clone_state() if private else default
        generator = _linked_generator(owner, method)
        with pytest.raises(ValueError, match="Gamma"):
            sample_gamma(batch_size=4, device=default.device, generator=generator, p=-1.0)
        # Validation must leave the alias intact, even with a nonzero offset.
        torch.rand(4, device=default.device, generator=owner)
        assert torch.equal(owner.get_state(), generator.get_state())
        peer = owner.clone_state()
        original, global_state = owner.get_state(), default.get_state()
        cpu_state = torch.get_rng_state()
        for _ in range(2):
            actual = sample_gamma(batch_size=4, device=default.device, generator=generator, p=probability)
            expected = sample_gamma(batch_size=4, device=default.device, generator=peer, p=probability)
            assert torch.equal(actual.exponents, expected.exponents)
            assert torch.equal(generator.get_state(), peer.get_state())
            assert torch.equal(owner.get_state(), original)
            assert torch.equal(default.get_state(), global_state)
            assert torch.equal(torch.get_rng_state(), cpu_state)
        if probability == 0:
            torch.rand(4, device=default.device, generator=generator)
            assert torch.equal(generator.get_state(), owner.get_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("method", ["get", "set"])
@pytest.mark.parametrize("probability", [0.5, 1.0])
def test_gamma_global_generator_competing_draw(method: str, probability: float) -> None:
    # Interleave a real global draw just as the sampler starts drawing from its private state.
    index = torch.cuda.current_device()
    with torch.random.fork_rng(devices=[index]), ThreadPoolExecutor(max_workers=1) as worker:
        default = torch.cuda.default_generators[index]
        default.manual_seed(137)
        device = default.device
        torch.rand(4, device=device)
        generator = _linked_generator(default, method)
        peer, external = default.clone_state(), default.clone_state()
        expected = sample_gamma(batch_size=4, device=device, generator=peer, p=probability)
        first = torch.rand(4, device=device, generator=external)
        uniform = torch.Tensor.uniform_

        def interleave(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            other = worker.submit(torch.rand, 4, device=device).result(timeout=10)
            assert torch.equal(other, first)
            result = uniform(tensor, *args, **kwargs)
            assert torch.equal(default.get_state(), external.get_state())
            return result

        with patch.object(torch.Tensor, "uniform_", interleave):
            actual = sample_gamma(batch_size=4, device=device, generator=generator, p=probability)
        assert torch.equal(actual.exponents, expected.exponents)
        assert torch.equal(generator.get_state(), peer.get_state())
        assert torch.equal(default.get_state(), external.get_state())
        assert torch.equal(torch.rand(4, device=device), torch.rand(4, device=device, generator=external))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("shape", "probability"),
    [((1, 1), 0.5), ((1,), 0.5), ((1, 1), 0.0), ((1, 1), 1.0), ((2,), 0.5)],
)
def test_gamma_rejects_nonscalar_probability_before_draws(
    device: str, shape: tuple[int, ...], probability: float
) -> None:
    invalid = torch.full(shape, probability, dtype=torch.float32, device=device)
    _check_probability_rejection(device, invalid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_gamma_rejects_incompatible_scalar_device(probability: float) -> None:
    invalid = torch.tensor(probability, device="cuda:0")
    _check_probability_rejection("cpu", invalid)
    if torch.cuda.device_count() > 1:
        _check_probability_rejection("cuda:1", invalid)


def _check_probability_rejection(device: str, invalid: object) -> None:
    # AX #1078 F2. A comparison can succeed before either draw and fail when building the final mask.
    generator = torch.Generator(device=device).manual_seed(137)
    fresh = torch.Generator(device=device).manual_seed(137)
    kwargs: dict[str, Any] = {"batch_size": 4, "device": device, "gamma_range": (125, 200)}
    before = generator.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all()

    def global_states_unchanged() -> tuple[bool, bool]:
        return (
            torch.equal(torch.get_rng_state(), cpu_state),
            all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_states, strict=True)),
        )

    uniform = torch.Tensor.uniform_
    uniform_calls = 0

    def count_uniform(tensor: torch.Tensor, *args: Any, **options: Any) -> torch.Tensor:
        nonlocal uniform_calls
        uniform_calls += 1
        return uniform(tensor, *args, **options)

    failure: ValueError | RuntimeError | TypeError | None = None
    with patch.object(torch.Tensor, "uniform_", count_uniform), patch.object(torch, "rand", wraps=torch.rand) as select:
        try:
            sample_gamma(generator=generator, **(kwargs | {"p": invalid}))
        except (ValueError, RuntimeError, TypeError) as error:
            failure = error
        draws = uniform_calls, select.call_count
        private_unchanged = torch.equal(generator.get_state(), before)
        globals_unchanged = global_states_unchanged()

        # Collect the retry evidence even if rejection happened after a draw.
        retry = sample_gamma(generator=generator, p=0.5, **kwargs)
        retry_draws = uniform_calls - draws[0], select.call_count - draws[1]

    control = sample_gamma(generator=fresh, p=0.5, **kwargs)
    same_plan = torch.equal(retry.exponents, control.exponents)
    same_state = torch.equal(generator.get_state(), fresh.get_state())
    retry_globals_unchanged = global_states_unchanged()
    assert isinstance(failure, ValueError) and "Gamma" in str(failure), (
        f"{failure!r}, {draws=}, {private_unchanged=}, {globals_unchanged=}, "
        f"{retry_draws=}, {same_plan=}, {same_state=}, {retry_globals_unchanged=}"
    )
    assert draws == (0, 0) and private_unchanged and all(globals_unchanged)
    assert retry_draws == (1, 1) and same_plan and same_state
    assert all(retry_globals_unchanged)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_gamma_scalar_probability_draw_order(device: str, probability: float) -> None:
    control = torch.Generator(device=device).manual_seed(137)
    expected = torch.ones(16, dtype=torch.float32, device=device)
    if probability:
        expected.uniform_(1.25, 2.0, generator=control)
        if probability < 1:
            skipped = torch.rand(16, device=device, generator=control) >= probability
            expected[skipped] = 1
    scalars = (probability, np.float32(probability), np.array(probability), torch.tensor(probability, device=device))
    for scalar in (*scalars, torch.tensor(probability)):
        generator = torch.Generator(device=device).manual_seed(137)
        kwargs: dict[str, Any] = {"gamma_range": (125, 200), "p": scalar}
        plan = sample_gamma(batch_size=16, device=device, generator=generator, **kwargs)
        assert torch.equal(plan.exponents, expected)
        assert torch.equal(generator.get_state(), control.get_state())


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize(("endpoint", "toward"), [(0, -1), (0, 1), (1, 0), (1, 2)])
def test_gamma_scalar_probability_neighbors(device: str, array: bool, endpoint: int, toward: int) -> None:
    # AX #1078 review 02 F6. The branch depends on the original value even when the mask rounds it.
    with np.errstate(under="ignore"):
        value = np.nextafter(np.longdouble(endpoint), np.longdouble(toward))
    if value == endpoint:
        pytest.skip("No representable neighbor in this direction")
    probability = np.asarray(value) if array else value
    if not 0 <= value <= 1:
        _check_probability_rejection(device, probability)
        return
    generator = torch.Generator(device=device).manual_seed(137)
    control = generator.clone_state()
    kwargs: dict[str, Any] = {"batch_size": 4, "device": device, "gamma_range": (125, 200)}
    cpu_state, cuda_states = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    expected = torch.empty(4, device=device).uniform_(1.25, 2, generator=control)
    expected[torch.rand(4, device=device, generator=control) >= float(value)] = 1
    actual = sample_gamma(generator=generator, **(kwargs | {"p": probability}))
    same_state = torch.equal(generator.get_state(), control.get_state())
    following = sample_gamma(generator=generator, **kwargs)
    reference = sample_gamma(generator=control, **kwargs)
    assert torch.equal(actual.exponents, expected)
    assert same_state and torch.equal(following.exponents, reference.exponents)
    assert torch.equal(generator.get_state(), control.get_state())
    assert torch.equal(torch.get_rng_state(), cpu_state)
    assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_states, strict=True))


@pytest.mark.parametrize("device", _DEVICES)
def test_gamma_scalar_bounds(device: str) -> None:
    for bounds in [(np.array(80.0), np.float32(120)), (torch.tensor(80.0), torch.tensor(120.0, device=device))]:
        generator = torch.Generator(device=device).manual_seed(137)
        peer = generator.clone_state()
        kwargs: dict[str, Any] = {"batch_size": 4, "device": device}
        actual = sample_gamma(generator=generator, **(kwargs | {"gamma_range": bounds}))
        # Scale validated scalars in binary64 so mixed-dtype bounds share one precision.
        low, high = (float(bound.item()) / 100 for bound in bounds)
        expected = torch.empty(4, device=device).uniform_(low, high, generator=peer)
        expected[torch.rand(4, device=device, generator=peer) >= 0.5] = 1
        assert torch.equal(actual.exponents, expected)
        assert torch.equal(generator.get_state(), peer.get_state())
    mixed_equal: list[tuple[object, object]] = [
        (np.float32(80.0), 80.0),
        (torch.tensor(80.0, dtype=torch.float32), 80.0),
        (np.float16(80.0), 80.0),
        (torch.tensor(80.0, dtype=torch.float32, device=device), 80.0),
    ]
    for bounds in mixed_equal:
        generator = torch.Generator(device=device).manual_seed(137)
        peer = generator.clone_state()
        kwargs = {"batch_size": 4, "device": device}
        actual = sample_gamma(generator=generator, **(kwargs | {"gamma_range": bounds, "p": 1.0}))
        expected = torch.empty(4, device=device).uniform_(0.8, 0.8, generator=peer)
        assert torch.equal(actual.exponents, expected)
        assert torch.all(actual.exponents == torch.tensor(0.8, dtype=torch.float32, device=device))
        assert torch.equal(generator.get_state(), peer.get_state())


def _linked_generator(owner: torch.Generator, method: str) -> torch.Generator:
    if method == "get":
        return owner.graphsafe_get_state()
    linked = torch.Generator(device=owner.device)
    linked.graphsafe_set_state(owner)
    return linked


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("method", ["get", "set"])
@pytest.mark.parametrize("advance", [False, True])
@pytest.mark.parametrize(
    ("bounds", "probability"),
    [
        ((np.array([80.0]), 120), 0.5),
        ((80, torch.tensor([120.0])), 1.0),
        ((torch.tensor(80.0, requires_grad=True), 120), 0.5),
        ((120, 80), 0.5),
        ((80, 120), 0.0),
    ],
)
def test_gamma_bad_arguments_preserve_link(
    method: str, advance: bool, bounds: tuple[object, object], probability: float
) -> None:
    # AX #1078 review 02 F7. Equal bytes immediately after validation can hide a broken link.
    index = torch.cuda.current_device()
    with torch.random.fork_rng(devices=[index]):
        default = torch.cuda.default_generators[index]
        default.manual_seed(137)
        torch.rand(4, device=default.device, generator=default)
        owner = default.clone_state()
        if advance:
            torch.rand(4, device=owner.device, generator=owner)
        linked = _linked_generator(owner, method)
        before = owner.get_state()
        cpu_state, cuda_state = torch.get_rng_state(), default.get_state()
        kwargs: dict[str, Any] = {"batch_size": 4, "device": owner.device, "generator": linked}
        with patch.object(torch.Tensor, "uniform_") as uniform, patch.object(torch, "rand") as select:
            if probability:
                with pytest.raises(ValueError, match="Gamma"):
                    sample_gamma(**(kwargs | {"gamma_range": bounds, "p": probability}))
            else:
                assert torch.all(sample_gamma(p=0.0, **kwargs).exponents == 1)
        uniform.assert_not_called()
        select.assert_not_called()
        assert torch.equal(linked.get_state(), before) and torch.equal(owner.get_state(), before)
        torch.rand(4, device=owner.device, generator=owner)
        peer = owner.clone_state()
        assert torch.equal(linked.get_state(), peer.get_state())
        retry = sample_gamma(**kwargs)
        control = sample_gamma(**(kwargs | {"generator": peer}))
        assert torch.equal(retry.exponents, control.exponents)
        assert torch.equal(linked.get_state(), peer.get_state())
        assert torch.equal(torch.get_rng_state(), cpu_state) and torch.equal(default.get_state(), cuda_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("ordinal", [1, 255, 256, 512])
def test_gamma_rejects_mismatched_cuda_index_before_sampling(ordinal: int, p: float) -> None:
    with torch.cuda.device(0):
        generator = torch.Generator(device="cuda:0").manual_seed(137)
        fresh = torch.Generator(device="cuda:0").manual_seed(137)
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state()
        with pytest.raises(ValueError, match="Gamma"):
            sample_gamma(batch_size=4, device=f"cuda:{ordinal}", generator=generator, p=p)
        assert torch.equal(generator.get_state(), fresh.get_state())
        for device in ("cuda", "cuda:0", torch.device("cuda:0")):
            retry = sample_gamma(batch_size=4, device=device, generator=generator)
            control = sample_gamma(batch_size=4, device=fresh.device, generator=fresh)
            assert retry.exponents.device == fresh.device
            assert torch.equal(retry.exponents, control.exponents)
            assert torch.equal(generator.get_state(), fresh.get_state())
        assert torch.equal(torch.get_rng_state(), cpu_state)
        assert torch.equal(torch.cuda.get_rng_state(), cuda_state)


@pytest.mark.parametrize(
    ("images", "exponents"),
    [
        (torch.ones(2, 3, 4), torch.ones(2)),
        (torch.ones(2, 3, 4, 5, 6, 7), torch.ones(2)),
        (torch.ones(2, 3, 4, 5, dtype=torch.float64), torch.ones(2)),
        (torch.ones(2, 3, 4, 5), torch.ones(1)),
        (torch.ones(2, 3, 4, 5), torch.ones(2, 1)),
        (torch.ones(2, 3, 4, 5), torch.ones(2, dtype=torch.int64)),
        (torch.ones(2, 3, 4, 5), torch.ones(2, device="meta")),
    ],
)
def test_bad_batch_or_plan(images: torch.Tensor, exponents: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="Gamma"):
        apply_gamma(images, GammaPlan(exponents))


def _check_volume_reference(values: torch.Tensor, plan: GammaPlan, result: torch.Tensor) -> None:
    assert result.shape == values.shape and result.dtype == values.dtype and result.device == values.device
    assert not result.requires_grad
    for volume, exponent, output in zip(values.cpu(), plan.exponents.tolist(), result.cpu(), strict=True):
        if exponent == 1:
            assert torch.equal(output, volume)
        elif values.dtype == torch.uint8:
            for plane, actual in zip(volume.unbind(1), output.unbind(1), strict=True):
                assert torch.equal(actual, gamma_transform(plane, exponent))
        else:
            assert torch.all((output >= 0) & (output <= 1))
            expected = np.power(volume.float().numpy(), np.float32(exponent)).astype(volume.numpy().dtype)
            if values.dtype == torch.float16:
                np.testing.assert_array_max_ulp(output.numpy(), expected, maxulp=1)
            else:
                np.testing.assert_allclose(output.numpy(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("powers", [(0.5, 2.0), (1.0, 0.5)])
def test_gamma_volume_curves(device: str, dtype: torch.dtype, powers: tuple[float, float]) -> None:
    images = _ramp(2, 3, dtype, device)
    volumes = images.unsqueeze(2).repeat(1, 1, 5, 1, 1)
    plan = GammaPlan(torch.tensor(powers, device=device))
    result = apply_gamma(volumes, plan)
    _check_volume_reference(volumes, plan, result)
    assert torch.equal(result, result[:, :, :1].expand_as(result))
    ramp = result.flatten(-2)
    assert torch.all(ramp[..., 1:] >= ramp[..., :-1])
    assert torch.equal(ramp[..., [0, -1]], volumes.flatten(-2)[..., [0, -1]])
    single = apply_gamma(images.unsqueeze(2), plan)
    assert torch.equal(single.squeeze(2), apply_gamma(images, plan))
    assert torch.equal(single, result[:, :, :1])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("channels", [1, 2, 4, 5])
def test_gamma_volume_axis_order(device: str, dtype: torch.dtype, channels: int) -> None:
    # B=C=2 can silently broadcast an image-shaped exponent vector along the channel axis.
    codes = torch.arange(2 * channels * 3 * 7, dtype=torch.uint8, device=device).view(2, channels, 3, 1, 7)
    values = codes if dtype == torch.uint8 else (codes.float() / 255).to(dtype)
    plan = GammaPlan(torch.tensor([0.5, 2.0], device=device))
    if dtype != torch.uint8:
        values[:, 0, 0, 0, 0] = 0.25
    result = apply_gamma(values, plan)
    _check_volume_reference(values, plan, result)
    if dtype != torch.uint8:
        assert result[:, 0, 0, 0, 0].tolist() == [0.5, 0.0625]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_gamma_volume_replay(device: str, dtype: torch.dtype, p: float) -> None:
    values = _ramp(16, 1, dtype, device).unsqueeze(2).expand(-1, -1, 3, -1, -1)
    generator = torch.Generator(device=device).manual_seed(137)
    fresh = torch.Generator(device=device).manual_seed(137)
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None

    def sample(rng: torch.Generator) -> GammaPlan:
        return sample_gamma(batch_size=16, device=device, generator=rng, gamma_range=(125, 200), p=p)

    plan = sample(generator)
    after_draw = generator.get_state()
    saved = plan.exponents.clone()
    active = int((saved != 1).sum())
    assert (0 < active < 16) if p == 0.5 else active == int(16 * p)
    for depth in (3, 2):
        view = values[:, :, :depth]
        output = apply_gamma(view, plan)
        _check_volume_reference(view, plan, output)
        assert torch.equal(output, apply_gamma(view, plan))
    assert torch.equal(plan.exponents, saved)
    assert torch.equal(generator.get_state(), after_draw)
    assert torch.equal(sample(fresh).exponents, saved)
    assert torch.equal(sample(generator).exponents, sample(fresh).exponents)
    assert torch.equal(generator.get_state(), fresh.get_state())
    fixed = sample_gamma(batch_size=16, device=device, generator=generator, gamma_range=(200, 200), p=p)
    assert torch.all((fixed.exponents == 1) | (fixed.exponents == 2))
    _check_volume_reference(values, fixed, apply_gamma(values, fixed))
    assert torch.equal(torch.get_rng_state(), cpu_state)
    if cuda_state is not None:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_state)


def _pair_frequencies(mask: np.ndarray) -> np.ndarray:
    pairs = mask[: (mask.size // 2) * 2].reshape(-1, 2)
    return np.bincount(2 * pairs[:, 0] + pairs[:, 1], minlength=4) / len(pairs)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_gamma_volume_distribution(device: str, p: float) -> None:
    size = 16384
    generator = torch.Generator(device=device).manual_seed(137)
    plan = sample_gamma(batch_size=size, device=device, generator=generator, gamma_range=(200, 400), p=p)
    draws = plan.exponents.cpu().numpy()
    rng = random.Random(137)
    reference = np.array([rng.uniform(2, 4) if rng.random() < p else 1 for _ in range(size)])
    active = draws != 1
    chosen = reference != 1
    if p == 0.5:
        assert abs(active.mean() - p) < 0.025
        assert abs(active.mean() - chosen.mean()) < 0.04
        np.testing.assert_allclose(_pair_frequencies(active), 0.25, atol=0.03)
        np.testing.assert_allclose(_pair_frequencies(active), _pair_frequencies(chosen), atol=0.04)
    else:
        assert active.sum() == size * p
    if p:
        selected = draws[active]
        assert np.all((selected >= 2) & (selected <= 4))
        bins = np.linspace(2, 4, 9)
        frequencies = np.histogram(selected, bins)[0] / len(selected)
        control = np.histogram(reference[chosen], bins)[0] / chosen.sum()
        np.testing.assert_allclose(frequencies, 0.125, atol=0.025)
        np.testing.assert_allclose(frequencies, control, atol=0.035)
        np.testing.assert_allclose(_pair_frequencies(selected >= 3), 0.25, atol=0.04)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("depth", [0, 3])
def test_gamma_volume_validation(device: str, depth: int) -> None:
    values = torch.ones((2, 3, depth, 1, 1), device=device)
    plan = GammaPlan(torch.ones(2, device=device))
    for dtype in (torch.float64, torch.bfloat16, torch.int32):
        with pytest.raises(ValueError, match="Gamma"):
            apply_gamma(values.to(dtype), plan)
    for invalid in (
        torch.ones(1, device=device),
        torch.ones(2, 1, device=device),
        torch.ones(2, depth, device=device),
        plan.exponents.half(),
        torch.ones(2, device="meta"),
    ):
        with pytest.raises(ValueError, match="Gamma"):
            apply_gamma(values, GammaPlan(invalid))
    with pytest.raises(ValueError, match="Gamma"):
        apply_gamma(values.to("meta"), GammaPlan(plan.exponents.to("meta")))
    if device == "cuda":
        with pytest.raises(ValueError, match="Gamma"):
            apply_gamma(values, GammaPlan(plan.exponents.cpu()))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("layout", ["dense", "transposed", "offset", "expanded", "channels_last_3d", "negative"])
def test_gamma_volume_ownership(device: str, dtype: torch.dtype, layout: str) -> None:
    owner = _ramp(2, 3, dtype, device).unsqueeze(2).repeat(1, 1, 3, 1, 1)
    values = owner
    if layout == "transposed":
        values = owner.transpose(2, 4)
    elif layout == "offset":
        values = owner[..., 1:]
    elif layout == "expanded":
        values = owner[:, :, :1].expand_as(owner)
    elif layout == "channels_last_3d":
        values = owner = owner.contiguous(memory_format=torch.channels_last_3d)
    elif layout == "negative":
        owner = -owner
        values = torch.ops.aten._neg_view.default(owner)
    backing = torch.tensor([-1.0, -3.0, -2.0, -4.0], device=device)
    plan = GammaPlan(torch.ops.aten._neg_view.default(backing[::2]))
    original, weights = owner.clone(), backing.clone()
    snapshot = values.clone()
    first = apply_gamma(values, plan)
    second = apply_gamma(values, plan)
    _check_volume_reference(snapshot, GammaPlan(-weights[::2]), first)
    first.zero_()
    _check_volume_reference(snapshot, GammaPlan(-weights[::2]), second)
    assert torch.equal(owner, original) and torch.equal(backing, weights)
    assert torch.equal(values, snapshot) and plan.exponents.is_neg()
    if layout == "negative":
        singleton = GammaPlan(plan.exponents[1:])
        assert singleton.exponents.is_contiguous() and singleton.exponents.is_neg()
        _check_volume_reference(snapshot[1:], GammaPlan(-weights[2:3]), apply_gamma(values[1:], singleton))


@pytest.mark.parametrize("shape", [(1, 1, 2, 4), (2, 1, 3, 2, 4), (1, 1, 3, 2, 4), (2, 1, 2, 4)])
@pytest.mark.parametrize("stride", [1, 2])
def test_gamma_volume_cpu_half_logical_sign(shape: tuple[int, ...], stride: int) -> None:
    # AX #1078 F5. Squaring masks a lost sign and identity bypasses the widening path.
    owner = torch.full((*shape[:-1], shape[-1] * stride), -0.25, dtype=torch.float16)
    values = torch.ops.aten._neg_view.default(owner[..., ::stride])
    assert values.is_neg()
    plan = GammaPlan(torch.full((shape[0],), 0.5))
    expected = torch.full(shape, 0.5, dtype=torch.float16)
    first = apply_gamma(values, plan)
    assert torch.equal(first, expected)
    first.zero_()
    assert torch.equal(apply_gamma(values, plan), expected)
    assert torch.all(owner == -0.25) and values.is_neg() and torch.all(plan.exponents == 0.5)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_gamma_volume_empty_storage(device: str, dtype: torch.dtype) -> None:
    owner = torch.ones((2, 3, 5, 4, 7), device=device, dtype=dtype)
    empty = owner[:, :, 2:2]
    address = owner.untyped_storage().data_ptr()

    def shares_storage(tensor: torch.Tensor) -> bool:
        return tensor.untyped_storage().data_ptr() == address

    assert address and empty.numel() == 0 and empty.storage_offset() > 0 and shares_storage(empty)
    alias = empty.view_as(empty)
    assert alias is not empty and shares_storage(alias)
    plan = GammaPlan(torch.tensor([1.0, 2.0], device=device))
    for result in (apply_gamma(empty, plan), apply_gamma(empty, plan)):
        assert result.shape == empty.shape and result.dtype == dtype and result.device == owner.device
        assert result is not empty and not shares_storage(result)
    for axis in range(owner.ndim):
        view = owner.narrow(axis, 0, 0)
        result = apply_gamma(view, GammaPlan(plan.exponents[: len(view)]))
        assert result.shape == view.shape and result is not view and not shares_storage(result)


@pytest.mark.parametrize("negative", [False, True])
def test_gamma_volume_cpu_byte_storage(negative: bool) -> None:
    owner = torch.full((2, 3, 5, 4, 7), 192 if negative else 128, dtype=torch.uint8)
    values = torch.ops.aten._neg_view.default(owner) if negative else owner.view_as(owner)
    plan = GammaPlan(torch.tensor([1.0, 2.0]))
    assert owner.untyped_storage().resizable()
    with patch.object(gamma, "apply_uint8_lut", wraps=gamma.apply_uint8_lut) as lut:
        result = apply_gamma(values, plan)
        if negative:
            lut.assert_not_called()
        else:
            lut.assert_called_once()
            pixels, tables = lut.call_args.args
            assert pixels.shape == values.shape and tables.shape == (2, 256)
    assert owner.untyped_storage().resizable()
    owner.resize_(owner.numel() + 1).zero_()
    assert not values.any()
    assert torch.all(result[0] == (64 if negative else 128))
    assert torch.all(result[1] == (16 if negative else 64))
    del result
    owner.resize_(owner.numel() + 1)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("source_index", [0, 1], ids=["data", "plan"])
@pytest.mark.parametrize("forward", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_gamma_volume_autograd(device: str, dtype: torch.dtype, source_index: int, forward: bool, empty: bool) -> None:
    values = torch.full((2, 1, 0 if empty else 3, 2, 4), 0.5, dtype=dtype, device=device)[..., ::2]
    powers = torch.tensor([1.0, 2.0], device=device)
    inputs = [values, powers]
    source = inputs[source_index]
    expected = values.clone()
    expected[1].fill_(0.25)
    with torch.autograd.forward_ad.dual_level():
        if forward:
            inputs[source_index] = torch.autograd.forward_ad.make_dual(source, torch.ones_like(source))
        else:
            source.requires_grad_()
        result = apply_gamma(inputs[0], GammaPlan(inputs[1]))
        assert torch.autograd.forward_ad.unpack_dual(result).tangent is None
        assert not result.requires_grad and result.grad_fn is None and not result.is_inference()
        weight = torch.ones_like(result, requires_grad=True)
        (result * weight).sum().backward()
        assert torch.equal(weight.grad, expected)
        assert values.grad is None and powers.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_portable_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gamma, "_cuda_module", lambda device: None)
    images = _ramp(3, 1, torch.uint8, "cuda")
    _check_curves(images, GammaPlan(torch.tensor([0.5, 1.0, 1 + 2**-23], device="cuda")))


@pytest.mark.parametrize("batch_size", [4, 16])
def test_cpu_half_uses_at_most_one_float_image(batch_size: int, tmp_path: Path) -> None:
    images = torch.full((batch_size, 3, 128, 128), 0.5, dtype=torch.float16)
    plan = GammaPlan(torch.full((batch_size,), 1.4))
    result, peak = measure_peak_tensor_bytes(lambda: apply_gamma(images, plan), tmp_path / "gamma.json")
    assert peak <= result.nbytes + images[0].numel() * torch.float32.itemsize + 4096
    assert torch.equal(result, torch.full_like(images, 0.5**1.4))


def _ensure_working_nvrtc(device: torch.device) -> ModuleType:
    module = gamma._cuda_module(device)
    if module is None:
        pytest.skip("Requires an available NVRTC CUDA runtime")
    probe = module.apply_tables(
        torch.full((1, 1, 1, 1), 128, dtype=torch.uint8, device=device),
        torch.tensor([2.0], dtype=torch.float32, device=device),
    )
    if probe is None:
        pytest.skip("Requires a working NVRTC CUDA kernel")
    assert probe.item() == 64
    return module


@pytest.fixture
def cuda_gamma(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    module = _ensure_working_nvrtc(device)
    runtime = module.get_runtime(device)
    assert runtime is not None
    real_unload = runtime.driver.module_unload
    isolated_kernels: dict[torch.device, Any] = {}
    # Exercise cold discovery and compilation without invalidating other tests' caches.
    monkeypatch.setattr(gamma, "_cuda_module", cache(gamma._cuda_module.__wrapped__))
    monkeypatch.setattr(module, "get_runtime", cache(module.get_runtime.__wrapped__))
    monkeypatch.setattr(module, "_KERNELS", isolated_kernels)
    try:
        yield module
    finally:
        torch.cuda.synchronize()
        for dev, kernels in list(isolated_kernels.items()):
            if kernels is not None and kernels[1].value:
                with torch.cuda.device(dev):
                    assert real_unload(kernels[1]) == 0
        isolated_kernels.clear()


def _check_cached_fallback(device: torch.device) -> None:
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([0.5, 2.0], device="cuda"))
    with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
        _check_curves(images, plan)
        _check_curves(images, plan)
        assert portable.call_count == 2
    module = gamma._cuda_module(device)
    assert module is None or device in module._KERNELS


def _rtc_proxy(rtc: ctypes.CDLL, **overrides: Any) -> SimpleNamespace:
    names = (
        "nvrtcGetNumSupportedArchs",
        "nvrtcGetSupportedArchs",
        "nvrtcCreateProgram",
        "nvrtcCompileProgram",
        "nvrtcGetProgramLogSize",
        "nvrtcGetProgramLog",
        "nvrtcGetCUBINSize",
        "nvrtcGetCUBIN",
        "nvrtcGetPTXSize",
        "nvrtcGetPTX",
        "nvrtcDestroyProgram",
    )
    attrs = {name: getattr(rtc, name) for name in names}
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _runtime_with(
    runtime: Any,
    *,
    rtc_overrides: dict[str, Any] | None = None,
    driver_overrides: dict[str, Any] | None = None,
) -> Any:
    rtc_api = replace(runtime.rtc, **(rtc_overrides or {}))
    driver_api = replace(runtime.driver, **(driver_overrides or {}))
    return replace(runtime, rtc=rtc_api, driver=driver_api)


def _check_weak_release(
    batch_size: int,
    device: torch.device,
    baseline: int,
) -> tuple[weakref.ReferenceType[torch.Tensor], ...]:
    images = torch.full((batch_size, 3, 256, 256), 128, dtype=torch.uint8, device=device)
    powers = torch.tensor([1.0, 2.0] * (batch_size // 2), device=device)
    plan = GammaPlan(powers)
    expected = images.clone()
    expected[1::2].fill_(64)
    output = apply_gamma(images, plan)
    assert torch.equal(output, expected)
    assert baseline >= 0
    return (weakref.ref(images), weakref.ref(plan.exponents), weakref.ref(output))


class _NoAllocTorch:
    def __getattr__(self, name: str) -> Any:
        if name in {"empty", "empty_like"}:
            raise AssertionError(f"allocated via torch.{name} on failed build")
        return getattr(torch, name)


class _FailingSetDict(dict[torch.device, Any]):
    fail: bool = True

    def __setitem__(self, key: torch.device, value: Any) -> None:
        if self.fail:
            raise MemoryError("cache insert failed")
        super().__setitem__(key, value)


class _FailingAfterSetDict(dict[torch.device, Any]):
    fail: bool = True

    def __setitem__(self, key: torch.device, value: Any) -> None:
        super().__setitem__(key, value)
        if self.fail:
            raise MemoryError("after cache insert")


class _OwnershipTracker:
    def __init__(self, runtime: Any, *, fail_lookup: str | None = None) -> None:
        self.runtime = runtime
        self.fail_lookup = fail_lookup
        self.should_fail = fail_lookup is not None
        self.live_programs: set[int] = set()
        self.live_modules: set[int] = set()
        self.fn_to_module: dict[int, int] = {}
        self.load_statuses: list[int] = []
        self.program_creates = 0
        self.program_destroys = 0
        self.program_destroy_attempts = 0
        self.invalid_program_destroys = 0
        self.loads = 0
        self.unloads = 0
        self.unload_attempts = 0
        self.invalid_unloads = 0
        self.launches = 0

    def _create_program(self, *args: Any) -> int:
        status: int = self.runtime.rtc.create_program(*args)
        if status == 0:
            handle = args[0]._obj.value
            assert handle
            self.live_programs.add(handle)
            self.program_creates += 1
        return status

    def _destroy_program(self, *args: Any) -> int:
        self.program_destroy_attempts += 1
        handle = args[0]._obj.value
        if handle not in self.live_programs:
            self.invalid_program_destroys += 1
            raise AssertionError(f"invalid destroy handle {handle!r}")
        status: int = self.runtime.rtc.destroy_program(*args)
        assert status == 0
        self.live_programs.remove(handle)
        self.program_destroys += 1
        return status

    def _load_data(self, *args: Any) -> int:
        status: int = self.runtime.driver.module_load_data(*args)
        self.load_statuses.append(status)
        if status == 0:
            self.live_modules.add(args[0]._obj.value)
            self.loads += 1
        return status

    def _get_function(self, fn_ptr: Any, module: Any, name: bytes) -> int:
        if self.should_fail and self.fail_lookup is not None and name == self.fail_lookup.encode():
            raise RuntimeError("injected lookup exception")
        status: int = self.runtime.driver.module_get_function(fn_ptr, module, name)
        if status == 0:
            self.fn_to_module[fn_ptr._obj.value] = module.value
        return status

    def _unload_module(self, module: Any) -> int:
        self.unload_attempts += 1
        if module.value not in self.live_modules:
            self.invalid_unloads += 1
            raise AssertionError(f"invalid unload handle {module.value!r}")
        status: int = self.runtime.driver.module_unload(module)
        assert status == 0
        self.live_modules.remove(module.value)
        self.unloads += 1
        return status

    def _launch_kernel(self, *args: Any) -> int:
        # Block any launch targeting a function whose owning module has already been unloaded.
        assert self.fn_to_module[args[0].value] in self.live_modules
        self.launches += 1
        status: int = self.runtime.driver.launch_kernel(*args)
        return status

    def unload_live(self, kernels: dict[torch.device, Any]) -> None:
        torch.cuda.synchronize()
        try:
            while kernels:
                dev, entry = kernels.popitem()
                if entry is not None and entry[1].value in self.live_modules:
                    # Claim ownership before calling unload so outer cleanup never retries a failed handle.
                    self.live_modules.remove(entry[1].value)
                    with torch.cuda.device(dev):
                        assert self.runtime.driver.module_unload(entry[1]) == 0
        finally:
            kernels.clear()

    def patched_runtime(
        self,
        *,
        rtc_overrides: dict[str, Any] | None = None,
        driver_overrides: dict[str, Any] | None = None,
    ) -> Any:
        rtc = {
            "create_program": self._create_program,
            "destroy_program": self._destroy_program,
        }
        if rtc_overrides:
            rtc.update(rtc_overrides)
        driver = {
            "module_load_data": self._load_data,
            "module_get_function": self._get_function,
            "module_unload": self._unload_module,
            "launch_kernel": self._launch_kernel,
        }
        if driver_overrides:
            driver.update(driver_overrides)
        return _runtime_with(self.runtime, rtc_overrides=rtc, driver_overrides=driver)


def _run_with_line_interrupt(target_fn: Any, target_line: int, action: Callable[[], Any]) -> None:
    target_code = target_fn.__code__
    previous_trace = sys.gettrace()
    armed = True

    def trace_fn(frame: Any, event: str, _arg: Any) -> Any:
        nonlocal armed
        if not armed:
            return None
        if frame.f_code is target_code and event == "line" and frame.f_lineno == target_line:
            armed = False
            raise RuntimeError("trace interrupt")
        return trace_fn

    sys.settrace(trace_fn)
    try:
        with pytest.raises(RuntimeError, match="trace interrupt"):
            action()
    finally:
        sys.settrace(previous_trace)
    assert not armed
    assert sys.gettrace() is previous_trace


def _make_winerror(err_cls: type[OSError], winerror: int) -> OSError:
    err: Any = err_cls(errno.ENOMEM if winerror in {8, 14} else errno.EINVAL, f"winerror {winerror}")
    err.winerror = winerror
    result: OSError = err
    return result


def _require_nvrtc_for_subprocess() -> int:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device_index = torch.cuda.current_device()
    _ensure_working_nvrtc(torch.device("cuda", device_index))
    return device_index


def test_open_library_fallback_and_audit_error_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    from albumentations.batch import _gamma_cuda

    with pytest.raises(_gamma_cuda._RtcSetupError, match="Could not load test"):
        _gamma_cuda._open_library(("/nonexistent/ax1041-rtc-loader.so",), "test")
    if sys.platform.startswith("linux"):
        libc = _gamma_cuda._open_library(("/nonexistent/ax1041-rtc-loader.so", "libc.so.6"), "test")
        with pytest.raises(_gamma_cuda._RtcSetupError, match="nonexistent_ax1041_sym"):
            _gamma_cuda._resolve_symbol(libc, "nonexistent_ax1041_sym")
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(sys, "platform", "win32")
    assert _gamma_cuda._nvrtc_library_names() == ("nvrtc64_130_0.dll",)
    assert _gamma_cuda._driver_library_names() == ("nvcuda.dll",)
    monkeypatch.setattr(_gamma_cuda, "_is_ctypes_traceback", lambda _err, *, allow_empty=False: True)
    for err_cls, code in ((FileNotFoundError, 126), (PermissionError, 5), (OSError, 193)):
        assert _gamma_cuda._is_missing_library_error(_make_winerror(err_cls, code))
    for code in (8, 14, 1455):
        assert not _gamma_cuda._is_missing_library_error(_make_winerror(OSError, code))
    monkeypatch.setattr(_gamma_cuda, "_is_ctypes_traceback", lambda _err, *, allow_empty=False: False)
    for err_cls, code in ((FileNotFoundError, 126), (PermissionError, 5), (OSError, 8), (OSError, 1455)):
        assert not _gamma_cuda._is_missing_library_error(_make_winerror(err_cls, code))
    monkeypatch.setattr(sys, "platform", "linux")
    assert _gamma_cuda._nvrtc_library_names() == ("libnvrtc.so.13", "libnvrtc.so")
    assert _gamma_cuda._driver_library_names() == ("libcuda.so.1",)
    monkeypatch.setattr(_gamma_cuda, "_is_ctypes_traceback", lambda _err, *, allow_empty=False: True)
    assert not _gamma_cuda._is_missing_library_error(OSError("libnvrtc.so.13: cannot allocate dependency list"))
    assert not _gamma_cuda._is_missing_library_error(OSError("libcuda.so.1: Cannot allocate memory"))
    assert not _gamma_cuda._is_missing_library_error(
        OSError("libnvrtc.so.13: failed to map segment from shared object")
    )
    assert not _gamma_cuda._is_missing_library_error(
        OSError("libnvrtc.so.13: cannot open shared object file: Cannot allocate memory")
    )
    assert not _gamma_cuda._is_missing_library_error(OSError("libnvrtc.so.13: unexpected loader failure"))
    assert _gamma_cuda._is_missing_library_error(
        OSError("libnvrtc.so.13: cannot open shared object file: No such file or directory")
    )
    assert _gamma_cuda._is_missing_library_error(OSError("libnvrtc.so.13: wrong ELF class: ELFCLASS32"))
    assert _gamma_cuda._is_missing_library_error(OSError("dlopen(libnvrtc.so.13, 0x0006): image not found"))
    assert _gamma_cuda._is_missing_library_error(
        OSError(
            "dlopen(/nonexistent/ax1041-rtc-loader.so, 0x0006): tried: '/nonexistent/ax1041-rtc-loader.so' (no such file)"
        )
    )


def _build_ctypes_zip(tmp_path: Path) -> Path:
    zip_path = tmp_path / "stdlib.zip"
    loader = getattr(ctypes, "__loader__", None)
    with zipfile.ZipFile(zip_path, "w") as archive:
        if isinstance(loader, zipimport.zipimporter):
            with zipfile.ZipFile(loader.archive, "r") as source_zip:
                for info in source_zip.infolist():
                    if info.filename.startswith("ctypes/") and not info.is_dir():
                        archive.writestr(info.filename, source_zip.read(info.filename))
        else:
            ctypes_dir = Path(ctypes.__file__).parent
            for src_file in ctypes_dir.glob("*.py"):
                pyc_file = tmp_path / f"{src_file.name}c"
                py_compile.compile(str(src_file), cfile=str(pyc_file), doraise=True)
                archive.write(pyc_file, arcname=f"ctypes/{src_file.name}c")
    with zipfile.ZipFile(zip_path, "r") as archive:
        if not any(name.startswith("ctypes/") for name in archive.namelist()):
            pytest.skip("Unable to package ctypes bytecode into test archive")
    return zip_path


def test_zipimported_ctypes_fallback_and_missing_symbol(tmp_path: Path) -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux libc.so.6 probe")
    zip_path = _build_ctypes_zip(tmp_path)
    script = f"""
import sys
sys.path.insert(0, {str(zip_path)!r})
import ctypes
from albumentations.batch import _gamma_cuda

assert ctypes.__file__.startswith({str(zip_path)!r}), ctypes.__file__
assert ctypes.__file__ != ctypes.CDLL.__init__.__code__.co_filename
try:
    _gamma_cuda._open_library(("/nonexistent/ax1041-rtc-loader.so",), "test")
except _gamma_cuda._RtcSetupError:
    pass
else:
    raise AssertionError("expected _RtcSetupError for missing library")
lib = _gamma_cuda._open_library(("/nonexistent/ax1041-rtc-loader.so", "libc.so.6"), "test")
try:
    _gamma_cuda._resolve_symbol(lib, "nonexistent_ax1041_sym")
except _gamma_cuda._RtcSetupError:
    pass
else:
    raise AssertionError("expected _RtcSetupError for missing symbol")
armed = True
def hook(event, args):
    global armed
    if armed and event == "ctypes.dlopen" and args[0] == "/nonexistent/ax1041-hook-test.so":
        armed = False
        raise OSError("external audit")
sys.addaudithook(hook)
try:
    _gamma_cuda._open_library(("/nonexistent/ax1041-hook-test.so",), "test")
except OSError as exc:
    assert type(exc) is OSError and str(exc) == "external audit"
else:
    raise AssertionError("expected bare OSError from audit hook")
"""
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def _patch_windows_loader_error(
    cuda_gamma: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    library: str,
    winerror: int,
    err_cls: type[OSError],
) -> SimpleNamespace:
    rtc_names = cuda_gamma._nvrtc_library_names()
    driver_names = cuda_gamma._driver_library_names()
    target_names = set(rtc_names if library == "nvrtc" else driver_names)
    target_desc = "NVRTC" if library == "nvrtc" else "CUDA driver"
    real_cdll = ctypes.CDLL
    real_is_ctypes_tb = cuda_gamma._is_ctypes_traceback
    real_open = cuda_gamma._open_library
    injected_errors: set[int] = set()
    state = SimpleNamespace(fail_active=True, discovery_calls=0)

    def fake_cdll(name: Any, *args: Any, **kwargs: Any) -> Any:
        if state.fail_active and isinstance(name, str) and name in target_names:
            err = _make_winerror(err_cls, winerror)
            injected_errors.add(id(err))
            raise err
        return real_cdll(name, *args, **kwargs)

    def fake_is_ctypes_tb(error: BaseException, *, allow_empty: bool) -> bool:
        if id(error) in injected_errors:
            return True
        return bool(real_is_ctypes_tb(error, allow_empty=allow_empty))

    def tracked_open(names: tuple[str, ...], description: str) -> Any:
        if description == target_desc:
            state.discovery_calls += 1
        return real_open(names, description)

    monkeypatch.setattr(cuda_gamma, "_nvrtc_library_names", lambda: rtc_names)
    monkeypatch.setattr(cuda_gamma, "_driver_library_names", lambda: driver_names)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(cuda_gamma, "_is_ctypes_traceback", fake_is_ctypes_tb)
    monkeypatch.setattr(cuda_gamma, "_open_library", tracked_open)
    return state


def _patch_linux_loader_oom(
    cuda_gamma: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    message: str,
    use_errno: bool,
) -> SimpleNamespace:
    real_rtc_names = cuda_gamma._nvrtc_library_names()
    real_driver_names = cuda_gamma._driver_library_names()
    rtc_names = ("/nonexistent/ax1041-first.so", *real_rtc_names) if target == "nvrtc-second" else real_rtc_names
    failing_name = real_driver_names[0] if target == "driver" else real_rtc_names[0]
    ctypes_module: Any = ctypes
    real_dlopen = ctypes_module._dlopen
    state = SimpleNamespace(
        fail_active=True,
        attempted=[],
        real_rtc_names=real_rtc_names,
        real_driver_names=real_driver_names,
    )

    def fake_dlopen(name: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(name, str):
            state.attempted.append(name)
        if state.fail_active and name == failing_name:
            raise OSError(errno.ENOMEM, message) if use_errno else OSError(f"{name}: {message}")
        return real_dlopen(name, *args, **kwargs)

    # Patch _dlopen inside ctypes so the real _is_ctypes_traceback check executes unmocked.
    # For the fake frame itself, keep only ctypes globals on the error by matching the injected path in a wrapper.
    monkeypatch.setattr(cuda_gamma, "_nvrtc_library_names", lambda: rtc_names)
    monkeypatch.setattr(cuda_gamma, "_driver_library_names", lambda: real_driver_names)
    monkeypatch.setattr(ctypes, "_dlopen", fake_dlopen)
    real_is_ctypes_tb = cuda_gamma._is_ctypes_traceback

    def is_ctypes_tb_without_fake(error: BaseException, *, allow_empty: bool) -> bool:
        tb = error.__traceback__
        if tb is not None:
            tb = tb.tb_next
        if tb is None:
            return allow_empty
        while tb is not None:
            if tb.tb_frame.f_globals is not ctypes.__dict__ and tb.tb_frame.f_code is not fake_dlopen.__code__:
                return False
            tb = tb.tb_next
        return bool(real_is_ctypes_tb)

    monkeypatch.setattr(cuda_gamma, "_is_ctypes_traceback", is_ctypes_tb_without_fake)
    return state


@pytest.mark.parametrize("target", ["nvrtc-first", "nvrtc-second", "driver"])
@pytest.mark.parametrize(
    ("message", "use_errno"),
    [
        ("cannot allocate dependency list", False),
        ("Cannot allocate memory", False),
        ("Cannot allocate memory", True),
        ("failed to map segment from shared object", False),
    ],
)
def test_cuda_linux_loader_oom_propagates_and_retries(
    cuda_gamma: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    message: str,
    use_errno: bool,
) -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux dlopen probe")
    state = _patch_linux_loader_oom(cuda_gamma, monkeypatch, target, message, use_errno)
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]
    with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
        with pytest.raises(OSError, match=message):
            apply_gamma(images, plan)
        portable.assert_not_called()
        if target == "nvrtc-first":
            assert state.attempted == [state.real_rtc_names[0]]
        elif target == "nvrtc-second":
            assert state.attempted == ["/nonexistent/ax1041-first.so", state.real_rtc_names[0]]
        else:
            assert state.real_driver_names[0] in state.attempted
        assert not cuda_gamma._KERNELS
        assert gamma._cuda_module.cache_info().currsize == 0
        assert cuda_gamma.get_runtime.cache_info().currsize == 0
        state.fail_active = False
        _check_curves(images, plan)
        portable.assert_not_called()
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["requested_bytes.all.current"] == baseline
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)


@pytest.mark.parametrize("library", ["nvrtc", "driver"])
@pytest.mark.parametrize(
    ("winerror", "err_cls", "should_fallback"),
    [
        (8, OSError, False),
        (14, OSError, False),
        (1455, OSError, False),
        (126, FileNotFoundError, True),
        (5, PermissionError, True),
    ],
)
def test_cuda_windows_loader_error_classification(
    cuda_gamma: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    library: str,
    winerror: int,
    err_cls: type[OSError],
    should_fallback: bool,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    state = _patch_windows_loader_error(cuda_gamma, monkeypatch, library, winerror, err_cls)
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state()
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]
    if should_fallback:
        _check_cached_fallback(device)
        assert gamma._cuda_module(device) is None
        assert state.discovery_calls == 1
    else:
        with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
            with pytest.raises(err_cls):
                apply_gamma(images, plan)
            portable.assert_not_called()
            assert state.discovery_calls == 1 and not cuda_gamma._KERNELS
            assert gamma._cuda_module.cache_info().currsize == 0
            assert cuda_gamma.get_runtime.cache_info().currsize == 0
            state.fail_active = False
            _check_curves(images, plan)
            portable.assert_not_called()
        assert cuda_gamma._KERNELS.get(device) is not None
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["requested_bytes.all.current"] == baseline
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)


def test_cuda_nvrtc_matches_cpu_across_boundary_and_tiny_curves(cuda_gamma: ModuleType) -> None:
    exponents = [0.01, 0.5, 1.0 - 2**-24, 1.0, 1.0 + 2**-23, 1.4, 2.0]
    for shift in range(45, 62):
        exponents.extend((np.linspace(0.5, 1.0, 33) * (2.0 ** (-shift))).astype(np.float32).tolist())
    powers = torch.tensor(exponents, dtype=torch.float32, device="cuda")
    codes = torch.arange(256, device="cuda", dtype=torch.uint8).view(1, 1, 16, 16)
    images = codes.repeat(len(powers), 3, 1, 1)
    # Vary channels and rows so addressing defects cannot hide behind repeated planes.
    images[:, 1] = images[:, 1].transpose(-1, -2).clone()
    images[:, 2] = (
        (images[:, 2].int() + torch.arange(len(powers), device="cuda").view(-1, 1, 1) * 7).remainder(256).byte()
    )
    plan = GammaPlan(powers)
    with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
        result = apply_gamma(images, plan)
        portable.assert_not_called()
    assert result.shape == images.shape and result.dtype == torch.uint8 and result.device == images.device
    for image, exponent, output in zip(images.cpu(), powers.tolist(), result.cpu(), strict=True):
        expected = image if exponent == 1 else gamma_transform(image, exponent)
        assert torch.equal(output, expected)


def test_cuda_nvrtc_handles_combined_lazy_negative_views(cuda_gamma: ModuleType) -> None:
    ramp = _ramp(3, 1, torch.uint8, "cuda")
    storage = -ramp
    images = torch.ops.aten._neg_view.default(storage)
    backing = torch.tensor([-0.5j, -1.0j, -2.0j], dtype=torch.complex64, device="cuda")
    exponents = backing.conj().imag
    assert images.is_neg() and exponents.is_neg()
    with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
        _check_curves(images, GammaPlan(exponents))
        portable.assert_not_called()
    assert images.is_neg() and exponents.is_neg()
    assert torch.equal(storage, -ramp)


@pytest.mark.parametrize(
    "cause",
    ["missing-rtc", "missing-driver", "arch-query-error", "empty-archs", "unsupported-arch"],
)
def test_cuda_falls_back_once_when_runtime_discovery_fails(cuda_gamma: ModuleType, cause: str) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    real_rtc_lib, real_driver_lib = cuda_gamma._load_libraries()
    calls = 0
    real_open = cuda_gamma._open_library

    def fake_open(names: tuple[str, ...], description: str) -> Any:
        nonlocal calls
        if description == "NVRTC":
            calls += 1
        if cause == "arch-query-error" and description == "NVRTC":
            return _rtc_proxy(real_rtc_lib, nvrtcGetNumSupportedArchs=lambda _count: 3)
        if cause == "empty-archs" and description == "NVRTC":

            def empty_count(count_ptr: Any) -> int:
                count_ptr._obj.value = 0
                return 0

            return _rtc_proxy(real_rtc_lib, nvrtcGetNumSupportedArchs=empty_count)
        if cause == "unsupported-arch" and description == "NVRTC":

            def future_count(count_ptr: Any) -> int:
                count_ptr._obj.value = 1
                return 0

            def future_archs(archs: Any) -> int:
                archs[0] = 999
                return 0

            return _rtc_proxy(
                real_rtc_lib,
                nvrtcGetNumSupportedArchs=future_count,
                nvrtcGetSupportedArchs=future_archs,
            )
        return real_open(names, description)

    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state()
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]
    rtc_names = ("libnonexistent_ax1041_rtc.so",) if cause == "missing-rtc" else cuda_gamma._nvrtc_library_names()
    driver_names = (
        ("libnonexistent_ax1041_driver.so",) if cause == "missing-driver" else cuda_gamma._driver_library_names()
    )
    with (
        patch.object(cuda_gamma, "_nvrtc_library_names", return_value=rtc_names),
        patch.object(cuda_gamma, "_driver_library_names", return_value=driver_names),
        patch.object(cuda_gamma, "_open_library", side_effect=fake_open),
    ):
        _check_cached_fallback(device)
        assert gamma._cuda_module(device) is None
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["requested_bytes.all.current"] == baseline
    assert calls == 1
    assert torch.equal(torch.get_rng_state(), cpu_state)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_state)
    assert real_rtc_lib is not None and real_driver_lib is not None
    cpu_images = torch.full((2, 1, 4, 4), 128, dtype=torch.uint8)
    cpu_result = apply_gamma(cpu_images, GammaPlan(torch.tensor([1.0, 2.0])))
    assert cpu_result[:, 0, 0, 0].tolist() == [128, 64]


@pytest.mark.parametrize(
    "failure",
    [
        torch.cuda.OutOfMemoryError("CUDA OOM"),
        RuntimeError("unrelated runtime error"),
        AssertionError("unrelated assertion"),
        FileNotFoundError("external hook failure"),
        PermissionError("external permission failure"),
        ValueError("external value error"),
    ],
)
def test_cuda_runtime_discovery_errors_propagate(cuda_gamma: ModuleType, failure: Exception) -> None:
    images = _ramp(2, 1, torch.uint8, "cuda")
    with (
        patch.object(cuda_gamma, "_load_libraries", side_effect=failure),
        pytest.raises(type(failure), match=str(failure)),
    ):
        apply_gamma(images, GammaPlan(torch.ones(2, device="cuda")))
    assert not cuda_gamma._KERNELS


@pytest.mark.parametrize(
    ("stage", "load_status"),
    [
        ("compile", 0),
        ("module-load", 200),
        ("module-load", 209),
        ("module-load", 218),
        ("module-load", 221),
        ("module-load", 222),
        ("module-load", 223),
        ("module-load", 302),
        ("module-load", 303),
        ("lookup-build", 0),
        ("lookup-map", 0),
    ],
)
@pytest.mark.parametrize("batch_size", [4, 16])
def test_cuda_compile_and_load_failures_cache_fallback_without_allocating(
    cuda_gamma: ModuleType, batch_size: int, stage: str, load_status: int
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    runtime = cuda_gamma.get_runtime(device)
    attempts = 0
    unloaded = 0

    def fake_compile(*args: Any) -> int:
        nonlocal attempts
        attempts += 1
        return 6 if stage == "compile" else runtime.rtc.compile_program(*args)

    def fake_load(*args: Any) -> int:
        return load_status if stage == "module-load" else runtime.driver.module_load_data(*args)

    def fake_get_fn(fn_ptr: Any, module: Any, name: bytes) -> int:
        if (stage == "lookup-build" and name == b"build_gamma_tables") or (
            stage == "lookup-map" and name == b"map_gamma_lut"
        ):
            return 500
        return runtime.driver.module_get_function(fn_ptr, module, name)

    def fake_unload(module: Any) -> int:
        nonlocal unloaded
        unloaded += 1
        return runtime.driver.module_unload(module)

    patched = _runtime_with(
        runtime,
        rtc_overrides={"compile_program": fake_compile},
        driver_overrides={
            "module_load_data": fake_load,
            "module_get_function": fake_get_fn,
            "module_unload": fake_unload,
        },
    )
    images = torch.full((batch_size, 3, 256, 256), 128, dtype=torch.uint8, device=device)
    powers = torch.tensor([1.0, 2.0] * (batch_size // 2), device=device)
    saved_powers = powers.clone()
    plan = GammaPlan(powers)
    expected = images.clone()
    expected[1::2].fill_(64)
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]
    budget = images.nbytes + images[0].numel() * torch.int32.itemsize + 65536
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()

    with (
        patch.object(cuda_gamma, "get_runtime", return_value=patched),
        patch.object(cuda_gamma, "torch", _NoAllocTorch()),
        patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
    ):
        for _ in range(2):
            torch.cuda.reset_peak_memory_stats()
            output = apply_gamma(images, plan)
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["requested_bytes.all.peak"] - baseline <= budget
            assert torch.equal(output, expected)
            del output
            gc.collect()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["requested_bytes.all.current"] == baseline
        assert portable.call_count == 2

    assert attempts == 1 and cuda_gamma._KERNELS[device] is None
    assert unloaded == (1 if stage in {"lookup-build", "lookup-map"} else 0)
    assert torch.all(images == 128) and torch.equal(plan.exponents, saved_powers)
    assert torch.equal(torch.get_rng_state(), cpu_state) and torch.equal(torch.cuda.get_rng_state(), cuda_state)


@pytest.mark.parametrize(
    ("stage", "status", "expected_error"),
    [
        ("create", 1, MemoryError),
        ("compile", 1, MemoryError),
        ("module-load", 2, torch.cuda.OutOfMemoryError),
        ("module-load", 700, RuntimeError),
        ("lookup-build", 700, RuntimeError),
        ("lookup-map", 700, RuntimeError),
    ],
)
def test_cuda_native_oom_and_execution_statuses_propagate_without_poisoning(
    cuda_gamma: ModuleType, stage: str, status: int, expected_error: type[Exception]
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    runtime = cuda_gamma.get_runtime(device)
    triggered = False
    log_calls = 0
    unloads = 0

    def maybe_create(*args: Any) -> int:
        nonlocal triggered
        if stage == "create" and not triggered:
            triggered = True
            return status
        return runtime.rtc.create_program(*args)

    def maybe_compile(*args: Any) -> int:
        nonlocal triggered
        if stage == "compile" and not triggered:
            triggered = True
            return status
        return runtime.rtc.compile_program(*args)

    def count_log(*args: Any) -> int:
        nonlocal log_calls
        log_calls += 1
        return runtime.rtc.get_program_log_size(*args)

    def maybe_load(*args: Any) -> int:
        nonlocal triggered
        if stage == "module-load" and not triggered:
            triggered = True
            return status
        return runtime.driver.module_load_data(*args)

    def maybe_get_fn(fn_ptr: Any, module: Any, name: bytes) -> int:
        nonlocal triggered
        want_build = stage == "lookup-build" and name == b"build_gamma_tables"
        want_map = stage == "lookup-map" and name == b"map_gamma_lut"
        if (want_build or want_map) and not triggered:
            triggered = True
            return status
        return runtime.driver.module_get_function(fn_ptr, module, name)

    def count_unload(module: Any) -> int:
        nonlocal unloads
        unloads += 1
        return runtime.driver.module_unload(module)

    patched = _runtime_with(
        runtime,
        rtc_overrides={
            "create_program": maybe_create,
            "compile_program": maybe_compile,
            "get_program_log_size": count_log,
        },
        driver_overrides={
            "module_load_data": maybe_load,
            "module_get_function": maybe_get_fn,
            "module_unload": count_unload,
        },
    )
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    with (
        patch.object(cuda_gamma, "get_runtime", return_value=patched),
        patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
    ):
        with pytest.raises(expected_error):
            apply_gamma(images, plan)
        assert not cuda_gamma._KERNELS
        assert log_calls == 0
        assert unloads == (1 if stage in {"lookup-build", "lookup-map"} else 0)
        _check_curves(images, plan)
        portable.assert_not_called()
    assert cuda_gamma._KERNELS.get(device) is not None


def test_cuda_ptx_jit_disabled_falls_back_cleanly() -> None:
    device_index = _require_nvrtc_for_subprocess()
    script = """
import ctypes
import gc
import os
import sys
from unittest.mock import patch
import torch
from albumentations.augmentations.pixel.functional import gamma_transform
from albumentations.batch import GammaPlan, _gamma_cuda, apply_gamma, gamma

assert os.environ.get("CUDA_DISABLE_PTX_JIT") == "1"
device_index = int(os.environ["AX1041_DEVICE_INDEX"])
torch.cuda.set_device(device_index)
device = torch.device("cuda", device_index)
props = torch.cuda.get_device_properties(device)
cap = props.major * 10 + props.minor
rtc_lib, _ = _gamma_cuda._load_libraries()
get_num = _gamma_cuda._resolve_symbol(rtc_lib, "nvrtcGetNumSupportedArchs")
get_archs = _gamma_cuda._resolve_symbol(rtc_lib, "nvrtcGetSupportedArchs")
count = ctypes.c_int()
assert get_num(ctypes.byref(count)) == 0 and count.value > 0
supported = (ctypes.c_int * count.value)()
assert get_archs(supported) == 0
older_arch = max((int(arch) for arch in supported if int(arch) < cap), default=None)
if older_arch is None:
    sys.exit(77)
real_resolve = _gamma_cuda._resolve_symbol

def restricted_resolve(lib, name):
    if name == "nvrtcGetNumSupportedArchs":
        def fake_count(ptr):
            ptr._obj.value = 1
            return 0
        return fake_count
    if name == "nvrtcGetSupportedArchs":
        def fake_archs(arr):
            arr[0] = older_arch
            return 0
        return fake_archs
    return real_resolve(lib, name)

with patch.object(_gamma_cuda, "_resolve_symbol", side_effect=restricted_resolve):
    runtime = _gamma_cuda.get_runtime(device)
assert runtime is not None and runtime.target == f"--gpu-architecture=compute_{older_arch}".encode()

loads = []
unloads = 0
launches = 0
real_load = runtime.driver.module_load_data
real_unload = runtime.driver.module_unload
real_launch = runtime.driver.launch_kernel

def spy_load(*args):
    status = real_load(*args)
    loads.append(status)
    return status

def spy_unload(mod):
    global unloads
    unloads += 1
    return real_unload(mod)

def spy_launch(*args):
    global launches
    launches += 1
    return real_launch(*args)

from dataclasses import replace
patched = replace(
    runtime,
    driver=replace(runtime.driver, module_load_data=spy_load, module_unload=spy_unload, launch_kernel=spy_launch),
)
images = torch.arange(256, device=device, dtype=torch.uint8).view(1, 1, 16, 16).repeat(4, 3, 1, 1)
powers = torch.tensor([1.0, 2.0, 1.0, 2.0], device=device)
plan = GammaPlan(powers)
saved_images, saved_powers = images.clone(), powers.clone()
cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
gc.collect()
torch.cuda.synchronize()
baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]
with (
    patch.object(_gamma_cuda, "get_runtime", return_value=patched),
    patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
):
    for _ in range(2):
        out = apply_gamma(images, plan)
        for img, exp, res in zip(saved_images.cpu(), saved_powers.tolist(), out.cpu(), strict=True):
            assert torch.equal(res, img if exp == 1.0 else gamma_transform(img, exp))
        del out
        gc.collect()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["requested_bytes.all.current"] == baseline
    assert portable.call_count == 2
assert loads == [223], loads
assert unloads == 0 and launches == 0
assert _gamma_cuda._KERNELS[device] is None
assert torch.equal(images, saved_images) and torch.equal(plan.exponents, saved_powers)
assert torch.equal(torch.get_rng_state(), cpu_rng) and torch.equal(torch.cuda.get_rng_state(), cuda_rng)
cpu_x = torch.full((2, 1, 4, 4), 128, dtype=torch.uint8)
assert apply_gamma(cpu_x, GammaPlan(torch.tensor([1.0, 2.0])))[:, 0, 0, 0].tolist() == [128, 64]
"""
    env = os.environ | {
        "CUDA_DISABLE_PTX_JIT": "1",
        "CUDA_CACHE_DISABLE": "1",
        "AX1041_DEVICE_INDEX": str(device_index),
    }
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=60,
    )
    if completed.returncode == 77:
        pytest.skip("NVRTC has no supported architecture older than this GPU")
    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [
        ("lookup-build-500-unload-700", RuntimeError),
        ("lookup-map-500-unload-201", RuntimeError),
        ("lookup-map-2-unload-oserror", torch.cuda.OutOfMemoryError),
        ("compile-0-destroy-4", RuntimeError),
        ("compile-6-destroy-4", RuntimeError),
    ],
)
def test_cuda_cleanup_errors_propagate_and_preserve_primary_oom(
    cuda_gamma: ModuleType, scenario: str, expected_error: type[Exception]
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    runtime = cuda_gamma.get_runtime(device)
    triggered = False
    destroys = 0
    unloads = 0

    def fake_compile(*args: Any) -> int:
        if scenario == "compile-6-destroy-4" and not triggered:
            return 6
        return runtime.rtc.compile_program(*args)

    def fake_destroy(ptr: Any) -> int:
        nonlocal triggered, destroys
        status: int = runtime.rtc.destroy_program(ptr)
        assert status == 0
        destroys += 1
        if scenario.startswith("compile-") and not triggered:
            triggered = True
            return 4
        return status

    def fake_get_fn(fn_ptr: Any, module: Any, name: bytes) -> int:
        if not triggered:
            if scenario == "lookup-build-500-unload-700" and name == b"build_gamma_tables":
                return 500
            if scenario == "lookup-map-500-unload-201" and name == b"map_gamma_lut":
                return 500
            if scenario == "lookup-map-2-unload-oserror" and name == b"map_gamma_lut":
                return 2
        return runtime.driver.module_get_function(fn_ptr, module, name)

    def fake_unload(module: Any) -> int:
        nonlocal triggered, unloads
        status: int = runtime.driver.module_unload(module)
        assert status == 0
        unloads += 1
        if scenario.startswith("lookup-") and not triggered:
            triggered = True
            if scenario == "lookup-build-500-unload-700":
                return 700
            if scenario == "lookup-map-500-unload-201":
                return 201
            raise OSError("unload failed")
        return status

    patched = _runtime_with(
        runtime,
        rtc_overrides={"compile_program": fake_compile, "destroy_program": fake_destroy},
        driver_overrides={"module_get_function": fake_get_fn, "module_unload": fake_unload},
    )
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    expected_unloads = 1 if scenario.startswith("lookup-") else 0
    with (
        patch.object(cuda_gamma, "get_runtime", return_value=patched),
        patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
    ):
        with pytest.raises(expected_error) as exc_info:
            apply_gamma(images, plan)
        assert destroys == 1 and unloads == expected_unloads and not cuda_gamma._KERNELS
        portable.assert_not_called()
        if scenario == "lookup-map-2-unload-oserror":
            assert any("unload failed" in note for note in getattr(exc_info.value, "__notes__", ()))
        elif scenario != "compile-0-destroy-4":
            assert isinstance(exc_info.value.__cause__, cuda_gamma._RtcSetupError)
        _check_curves(images, plan)
        portable.assert_not_called()
    assert destroys == 2 and unloads == expected_unloads
    assert cuda_gamma._KERNELS.get(device) is not None


@pytest.mark.parametrize("batch_size", [4, 16])
@pytest.mark.parametrize("cause", ["missing-rtc", "compile-error", "module-load-200"])
def test_cuda_fallback_warning_does_not_retain_tensors(cuda_gamma: ModuleType, batch_size: int, cause: str) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    handler = logging.handlers.BufferingHandler(10)
    logger = cuda_gamma._LOGGER
    previous_level = logger.level
    logger.setLevel(logging.WARNING)
    logger.addHandler(handler)
    try:
        gc.collect()
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]
        if cause == "missing-rtc":
            with patch.object(cuda_gamma, "_nvrtc_library_names", return_value=("libnonexistent_ax1041_rtc.so",)):
                refs = _check_weak_release(batch_size, device, baseline)
                second_refs = _check_weak_release(batch_size, device, baseline)
        else:
            runtime = cuda_gamma.get_runtime(device)
            patched = _runtime_with(
                runtime,
                rtc_overrides={"compile_program": lambda *_args: 6} if cause == "compile-error" else None,
                driver_overrides={"module_load_data": lambda *_args: 200} if cause == "module-load-200" else None,
            )
            with patch.object(cuda_gamma, "get_runtime", return_value=patched):
                refs = _check_weak_release(batch_size, device, baseline)
                second_refs = _check_weak_release(batch_size, device, baseline)
        gc.collect()
        torch.cuda.synchronize()
        assert len(handler.buffer) == 1
        assert all(ref() is None for ref in (*refs, *second_refs))
        assert torch.cuda.memory_stats()["requested_bytes.all.current"] == baseline
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


@pytest.mark.parametrize(
    "failing_point", ["build_gamma_tables", "map_gamma_lut", "select_exponents", "apply_half", "cache_insert"]
)
def test_cuda_load_exception_unloads_module_and_retries(
    cuda_gamma: ModuleType, failing_point: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    runtime = cuda_gamma.get_runtime(device)
    tracker = _OwnershipTracker(runtime, fail_lookup=None if failing_point == "cache_insert" else failing_point)
    target_kernels = _FailingSetDict() if failing_point == "cache_insert" else cuda_gamma._KERNELS
    if isinstance(target_kernels, _FailingSetDict):
        monkeypatch.setattr(cuda_gamma, "_KERNELS", target_kernels)
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    expected_exc = MemoryError if failing_point == "cache_insert" else RuntimeError
    try:
        with (
            patch.object(cuda_gamma, "get_runtime", return_value=tracker.patched_runtime()),
            patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
        ):
            for _ in range(3):
                with pytest.raises(expected_exc):
                    apply_gamma(images, plan)
                portable.assert_not_called()
            assert tracker.loads == 3 and tracker.unloads == 3 and tracker.launches == 0
            assert tracker.program_creates == 3 and tracker.program_destroys == 3
            assert not tracker.live_modules and not target_kernels
            tracker.should_fail = False
            if isinstance(target_kernels, _FailingSetDict):
                target_kernels.fail = False
            _check_curves(images, plan)
            portable.assert_not_called()
        assert tracker.loads == 4 and tracker.unloads == 3 and tracker.launches == 2
        assert len(tracker.live_modules) == 1 and target_kernels.get(device) is not None
    finally:
        if isinstance(target_kernels, _FailingSetDict):
            tracker.unload_live(target_kernels)


def test_cuda_cache_insert_failure_after_commit_keeps_live_module(
    cuda_gamma: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    runtime = cuda_gamma.get_runtime(device)
    tracker = _OwnershipTracker(runtime)
    target_kernels = _FailingAfterSetDict()
    monkeypatch.setattr(cuda_gamma, "_KERNELS", target_kernels)
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    try:
        with (
            patch.object(cuda_gamma, "get_runtime", return_value=tracker.patched_runtime()),
            patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
        ):
            with pytest.raises(MemoryError, match="after cache insert"):
                apply_gamma(images, plan)
            assert tracker.loads == 1 and tracker.unloads == 0 and tracker.launches == 0
            assert tracker.program_creates == 1 and tracker.program_destroys == 1
            entry = target_kernels.get(device)
            assert entry is not None and entry[1].value in tracker.live_modules
            portable.assert_not_called()
            target_kernels.fail = False
            _check_curves(images, plan)
            portable.assert_not_called()
        assert tracker.loads == 1 and tracker.unloads == 0 and tracker.launches == 2
    finally:
        tracker.unload_live(target_kernels)


@pytest.mark.parametrize("point", ["before_publish", "at_return"])
def test_cuda_load_trace_interrupt_preserves_ownership(cuda_gamma: ModuleType, point: str) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    runtime = cuda_gamma.get_runtime(device)
    tracker = _OwnershipTracker(runtime)
    lines, start_line = inspect.getsourcelines(cuda_gamma._load_into_cache)
    needle = "_KERNELS[device] = kernels" if point == "before_publish" else "return kernels"
    matches = [start_line + offset for offset, text in enumerate(lines) if text.strip() == needle]
    assert len(matches) == 1
    target_line = matches[0]
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    sentinel_events = 0

    def sentinel(_frame: Any, event: str, _arg: Any) -> Any:
        nonlocal sentinel_events
        if event == "line":
            sentinel_events += 1
        return sentinel

    previous_trace = sys.gettrace()
    sys.settrace(sentinel)
    try:
        with (
            patch.object(cuda_gamma, "get_runtime", return_value=tracker.patched_runtime()),
            patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
        ):
            _run_with_line_interrupt(cuda_gamma._load_into_cache, target_line, lambda: apply_gamma(images, plan))
            assert sys.gettrace() is sentinel
            before_events = sentinel_events
            assert tracker.launches == 0
            portable.assert_not_called()
            if point == "before_publish":
                assert tracker.loads == 1 and tracker.unloads == 1
                assert not tracker.live_modules and not cuda_gamma._KERNELS
                _check_curves(images, plan)
                assert tracker.loads == 2 and tracker.unloads == 1 and tracker.launches == 2
            else:
                assert tracker.loads == 1 and tracker.unloads == 0
                assert len(tracker.live_modules) == 1 and cuda_gamma._KERNELS.get(device) is not None
                _check_curves(images, plan)
                assert tracker.loads == 1 and tracker.unloads == 0 and tracker.launches == 2
            assert sentinel_events > before_events
            portable.assert_not_called()
    finally:
        sys.settrace(previous_trace)
        tracker.unload_live(cuda_gamma._KERNELS)


def _runtime_for_code_kind(cuda_gamma: ModuleType, device: torch.device, code_kind: str) -> Any:
    runtime = cuda_gamma.get_runtime(device)
    if code_kind == "cubin":
        if not runtime.target.startswith(b"--gpu-architecture=sm_"):
            pytest.skip("Native CUBIN target unavailable")
        return runtime
    rtc_lib, _ = cuda_gamma._load_libraries()
    get_num = cuda_gamma._resolve_symbol(rtc_lib, "nvrtcGetNumSupportedArchs")
    get_archs = cuda_gamma._resolve_symbol(rtc_lib, "nvrtcGetSupportedArchs")
    count = ctypes.c_int()
    assert get_num(ctypes.byref(count)) == 0 and count.value > 0
    supported = (ctypes.c_int * count.value)()
    assert get_archs(supported) == 0
    props = torch.cuda.get_device_properties(device)
    cap = props.major * 10 + props.minor
    older_arch = max((int(arch) for arch in supported if int(arch) < cap), default=None)
    if older_arch is None:
        pytest.skip("NVRTC has no supported architecture older than this GPU")
    return replace(
        runtime,
        rtc=cuda_gamma._load_nvrtc_api(rtc_lib, native=False),
        target=f"--gpu-architecture=compute_{older_arch}".encode(),
    )


def _check_compile_retry(
    cuda_gamma: ModuleType,
    device: torch.device,
    tracker: _OwnershipTracker,
    code_kind: str,
    images: torch.Tensor,
    plan: GammaPlan,
    portable: Any,
) -> None:
    _check_curves(images, plan)
    assert tracker.program_creates == 4 and tracker.program_destroys == 4
    assert tracker.program_destroy_attempts == 4 and tracker.invalid_program_destroys == 0
    assert not tracker.live_programs
    if code_kind == "ptx" and tracker.load_statuses == [223]:
        assert portable.call_count == 1 and tracker.loads == 0 and tracker.unloads == 0
        assert tracker.launches == 0 and cuda_gamma._KERNELS[device] is None
        _check_curves(images, plan)
        assert portable.call_count == 2 and tracker.load_statuses == [223]
    else:
        portable.assert_not_called()
        assert tracker.loads == 1 and tracker.unloads == 0 and tracker.launches == 2
        assert len(tracker.live_modules) == 1


@pytest.mark.parametrize("code_kind", ["cubin", "ptx"])
@pytest.mark.parametrize("point", ["before_binary", "before_destroy", "after_destroy", "at_return"])
def test_cuda_compile_trace_interrupt_destroys_program(cuda_gamma: ModuleType, code_kind: str, point: str) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    runtime = _runtime_for_code_kind(cuda_gamma, device, code_kind)
    tracker = _OwnershipTracker(runtime)
    inject_after_destroy = point == "after_destroy"

    def destroy_then_fail(*args: Any) -> int:
        status = tracker._destroy_program(*args)
        if inject_after_destroy:
            raise RuntimeError("after destroy")
        return status

    patched = tracker.patched_runtime(
        rtc_overrides={"destroy_program": destroy_then_fail} if point == "after_destroy" else None
    )
    needles = {
        "before_binary": '_check_nvrtc(rtc.get_binary(program, code), "binary retrieval")',
        "before_destroy": "destroy_status = owned.release_once()",
        "at_return": "return code",
    }
    target_line = _find_unique_line(cuda_gamma._compile, needles[point]) if point in needles else 0
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    saved_images, saved_powers = images.clone(), plan.exponents.clone()
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    try:
        with (
            patch.object(cuda_gamma, "get_runtime", return_value=patched),
            patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
        ):
            for _ in range(3):
                if point == "after_destroy":
                    with pytest.raises(RuntimeError, match="after destroy") as exc_info:
                        apply_gamma(images, plan)
                    assert not getattr(exc_info.value, "__notes__", ())
                else:
                    _run_with_line_interrupt(cuda_gamma._compile, target_line, lambda: apply_gamma(images, plan))
                portable.assert_not_called()
            assert tracker.program_creates == 3 and tracker.program_destroys == 3
            assert tracker.program_destroy_attempts == 3 and tracker.invalid_program_destroys == 0
            assert not tracker.live_programs and not cuda_gamma._KERNELS
            assert tracker.loads == 0 and tracker.unloads == 0 and tracker.launches == 0
            assert torch.equal(images, saved_images) and torch.equal(plan.exponents, saved_powers)
            assert torch.equal(torch.get_rng_state(), cpu_rng)
            assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
            inject_after_destroy = False
            _check_compile_retry(cuda_gamma, device, tracker, code_kind, images, plan, portable)
    finally:
        tracker.unload_live(cuda_gamma._KERNELS)


def _find_unique_line(fn: Any, needle: str) -> int:
    lines, start_line = inspect.getsourcelines(fn)
    matches = [start_line + offset for offset, text in enumerate(lines) if text.strip() == needle]
    assert len(matches) == 1, f"Expected 1 match for {needle!r}, found {matches}"
    return matches[0]


@pytest.mark.parametrize("scenario", ["compile-6", "lookup-build-500", "lookup-map-500"])
@pytest.mark.parametrize("interrupt_in", ["inner_except", "release_helper"])
def test_cuda_error_handler_trace_interrupt_frees_resource(
    cuda_gamma: ModuleType, scenario: str, interrupt_in: str
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    tracker = _OwnershipTracker(cuda_gamma.get_runtime(device))
    inject_setup_error = True

    def fake_compile(*args: Any) -> int:
        if inject_setup_error and scenario == "compile-6":
            return 6
        return int(tracker.runtime.rtc.compile_program(*args))

    def fake_get_fn(fn_ptr: Any, module: Any, name: bytes) -> int:
        if inject_setup_error:
            if scenario == "lookup-build-500" and name == b"build_gamma_tables":
                return 500
            if scenario == "lookup-map-500" and name == b"map_gamma_lut":
                return 500
        return tracker._get_function(fn_ptr, module, name)

    patched = tracker.patched_runtime(
        rtc_overrides={"compile_program": fake_compile} if scenario == "compile-6" else None,
        driver_overrides={"module_get_function": fake_get_fn} if scenario.startswith("lookup-") else None,
    )
    if interrupt_in == "release_helper":
        target_fn = cuda_gamma._OwnedHandle.release_on_error
        needle = "check_status(self._pending.pop()(ctypes.byref(self.handle) if self._byref else self.handle))"
    elif scenario == "compile-6":
        target_fn = cuda_gamma._compile
        needle = "owned.release_on_error(_check_destroy_status, primary)"
    else:
        target_fn = cuda_gamma._load_into_cache
        needle = "owned.release_on_error(_check_unload_status, primary)"
    target_line = _find_unique_line(target_fn, needle)
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    saved_images, saved_powers = images.clone(), plan.exponents.clone()
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    expected_loads = 0 if scenario == "compile-6" else 3
    try:
        with (
            patch.object(cuda_gamma, "get_runtime", return_value=patched),
            patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
        ):
            for _ in range(3):
                _run_with_line_interrupt(target_fn, target_line, lambda: apply_gamma(images, plan))
                portable.assert_not_called()
            assert tracker.program_creates == 3 and tracker.program_destroys == 3
            assert tracker.program_destroy_attempts == 3 and tracker.invalid_program_destroys == 0
            assert tracker.loads == expected_loads and tracker.unloads == expected_loads
            assert tracker.unload_attempts == expected_loads and tracker.invalid_unloads == 0
            assert not tracker.live_programs and not tracker.live_modules and not cuda_gamma._KERNELS
            assert tracker.launches == 0
            assert torch.equal(images, saved_images) and torch.equal(plan.exponents, saved_powers)
            assert torch.equal(torch.get_rng_state(), cpu_rng) and torch.equal(torch.cuda.get_rng_state(), cuda_rng)
            inject_setup_error = False
            _check_curves(images, plan)
            portable.assert_not_called()
        assert tracker.invalid_program_destroys == 0 and tracker.invalid_unloads == 0
        assert not tracker.live_programs and len(tracker.live_modules) == 1 and tracker.launches == 2
    finally:
        tracker.unload_live(cuda_gamma._KERNELS)


@pytest.mark.parametrize(
    "stage",
    ["compile", "build-launch", "map-launch"],
)
@pytest.mark.parametrize(
    "error",
    [torch.cuda.OutOfMemoryError, RuntimeError, AssertionError, ValueError, OSError, AttributeError],
)
def test_unrelated_cuda_errors_propagate(cuda_gamma: ModuleType, stage: str, error: type[Exception]) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.ones(2, device="cuda"))
    exc = error("unexpected failure")
    if stage == "compile":
        with (
            patch.object(cuda_gamma, "_load_into_cache", side_effect=exc),
            pytest.raises(error, match="unexpected failure"),
        ):
            apply_gamma(images, plan)
        assert not cuda_gamma._KERNELS
        return

    target_helper = "_launch_build" if stage == "build-launch" else "_launch_map"
    with (
        patch.object(cuda_gamma, target_helper, side_effect=exc),
        pytest.raises(error, match="unexpected failure"),
    ):
        apply_gamma(images, plan)
    assert cuda_gamma._KERNELS.get(device) is not None


@pytest.mark.parametrize(
    ("event_name", "target", "kind"),
    [
        ("ctypes.dlsym", "nvrtcGetNumSupportedArchs", "file"),
        ("ctypes.dlsym", "nvrtcCreateProgram", "file"),
        ("ctypes.dlsym", "nvrtcCompileProgram", "file"),
        ("ctypes.dlsym", "cuModuleLoadData", "file"),
        ("ctypes.dlsym", "cuModuleGetFunction", "file"),
        ("ctypes.dlsym", "cuLaunchKernel", "file"),
        ("ctypes.dlsym", "nvrtcDestroyProgram", "file"),
        ("ctypes.dlsym", "cuModuleUnload", "file"),
        ("ctypes.create_string_buffer", "", "file"),
        ("ctypes.dlopen", "driver", "bare_oserror"),
        ("ctypes.dlopen", "nvrtc", "file"),
        ("ctypes.dlsym", "cuModuleGetFunction", "nested_sym"),
    ],
)
def test_cuda_external_audit_hook_error_propagates_and_retries(
    tmp_path: Path, event_name: str, target: str, kind: str
) -> None:
    device_index = _require_nvrtc_for_subprocess()
    missing = tmp_path / "missing_dir" / "missing.txt"
    expected_name = {"file": "FileNotFoundError", "bare_oserror": "OSError", "nested_sym": "AttributeError"}[kind]
    script = f"""
import ctypes
import sys
from pathlib import Path
from unittest.mock import patch
import torch
from albumentations.augmentations.pixel.functional import gamma_transform
from albumentations.batch import GammaPlan, _gamma_cuda, apply_gamma, gamma

device = torch.device("cuda", {device_index})
torch.cuda.set_device(device)
images = torch.arange(256, device=device, dtype=torch.uint8).view(1, 1, 16, 16).repeat(2, 1, 1, 1)
plan = GammaPlan(torch.tensor([1.0, 2.0], device=device))
before = images.clone()
before_exp = plan.exponents.clone()
cpu_rng = torch.get_rng_state()
cuda_rng = torch.cuda.get_rng_state()
missing = Path({str(missing)!r})
dlopen_targets = (
    set(_gamma_cuda._driver_library_names())
    if {target!r} == "driver"
    else set(_gamma_cuda._nvrtc_library_names())
    if {target!r} == "nvrtc"
    else set()
)
hits = 0
ignored = 0

def audit(event, args):
    global hits, ignored
    if event != {event_name!r}:
        return
    if event == "ctypes.dlopen":
        matched = isinstance(args[0], str) and args[0] in dlopen_targets
    elif {target!r}:
        matched = args[1] == {target!r}
    else:
        matched = True
    if not matched:
        ignored += 1
        return
    if hits:
        return
    hits += 1
    if {kind!r} == "bare_oserror":
        raise OSError("external audit callback")
    if {kind!r} == "nested_sym":
        getattr(ctypes.pythonapi, "nonexistent_foreign_sym")
    missing.read_bytes()

sys.addaudithook(audit)
if {event_name!r} == "ctypes.dlopen":
    ctypes.CDLL("kernel32.dll" if sys.platform == "win32" else None)
with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
    try:
        apply_gamma(images, plan)
    except {expected_name} as exc:
        assert type(exc) is {expected_name}, type(exc)
        if {kind!r} == "nested_sym":
            assert "nonexistent_foreign_sym" in str(exc), str(exc)
    else:
        raise AssertionError("expected {expected_name} from external audit hook")
    portable.assert_not_called()
    assert hits == 1, hits
    if {event_name!r} == "ctypes.dlopen":
        assert ignored >= 1, ignored
    assert torch.equal(images, before) and torch.equal(plan.exponents, before_exp)
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
    result = apply_gamma(images, plan)
    portable.assert_not_called()
    assert hits == 1, hits
assert torch.equal(result[0].cpu(), images[0].cpu())
assert torch.equal(result[1].cpu(), gamma_transform(images[1].cpu(), 2.0))
"""
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.parametrize("kernel", ["build", "map"])
@pytest.mark.parametrize(("status", "expected_error"), [(700, RuntimeError), (2, torch.cuda.OutOfMemoryError)])
def test_cuda_launch_status_error_propagates_without_poisoning(
    cuda_gamma: ModuleType, kernel: str, status: int, expected_error: type[Exception]
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    runtime = cuda_gamma.get_runtime(device)
    call_count = 0

    def failing_launch(*args: Any) -> int:
        nonlocal call_count
        call_count += 1
        if (kernel == "build" and call_count == 1) or (kernel == "map" and call_count == 2):
            return status
        return runtime.driver.launch_kernel(*args)

    patched = _runtime_with(runtime, driver_overrides={"launch_kernel": failing_launch})
    images = _ramp(2, 1, torch.uint8, "cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    with (
        patch.object(cuda_gamma, "get_runtime", return_value=patched),
        patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
    ):
        with pytest.raises(expected_error, match=f"status {status}"):
            apply_gamma(images, plan)
        portable.assert_not_called()
        assert cuda_gamma._KERNELS.get(device) is not None
        _check_curves(images, plan)
        portable.assert_not_called()


@pytest.mark.parametrize("warm", [False, True])
def test_cuda_nvrtc_independent_of_triton_async_compile_mode(cuda_gamma: ModuleType, warm: bool) -> None:
    triton = pytest.importorskip("triton")
    if not hasattr(triton, "AsyncCompileMode"):
        pytest.skip("Triton AsyncCompileMode unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    images = torch.full((16, 3, 256, 256), 128, dtype=torch.uint8, device=device)
    plan = GammaPlan(torch.tensor([1.0, 2.0] * 8, device=device))
    expected = images.clone()
    expected[1::2].fill_(64)
    if warm:
        assert torch.equal(apply_gamma(images, plan), expected)
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]
    with (
        patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
        ThreadPoolExecutor(1) as pool,
        triton.AsyncCompileMode(pool) as context,
    ):
        for _ in range(2):
            torch.cuda.reset_peak_memory_stats()
            output = apply_gamma(images, plan)
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["requested_bytes.all.peak"] - baseline <= output.nbytes + 65536
            assert torch.equal(output, expected)
            del output
            gc.collect()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["requested_bytes.all.current"] == baseline
        assert not context.raw_futures
        portable.assert_not_called()


@pytest.mark.parametrize(("depth", "width"), [(5, 819), (8, 512), (17, 241), (16, 1024), (16, 1025)])
@pytest.mark.parametrize("offset", [0, 1])
def test_gamma_volume_cuda_blocks(cuda_gamma: ModuleType, depth: int, width: int, offset: int) -> None:
    # Distinguish adjacent volume rows even at the exact 16384-byte block boundary.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        storage = torch.arange(3 * depth * width + offset, device="cuda").byte()
        values = storage[offset:].view(3, 1, depth, 1, width)
        values[1].add_(37)
        values[2].add_(73)
        assert values.is_contiguous() and values.data_ptr() % 4 == offset
        plan = GammaPlan(torch.tensor([0.5, 1.0, 2.0], device="cuda"))
        with (
            patch.object(cuda_gamma, "_launch_build", wraps=cuda_gamma._launch_build) as build,
            patch.object(cuda_gamma, "_launch_map", wraps=cuda_gamma._launch_map) as mapping,
            patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
        ):
            result = apply_gamma(values, plan)
        build.assert_called_once()
        mapping.assert_called_once()
        portable.assert_not_called()
        blocks = (depth * width + 16383) // 16384
        assert mapping.call_args.args[5:8] == (depth * width, blocks, blocks)
        assert mapping.call_args.args[8] == stream.cuda_stream
        assert mapping.call_args.args[9] == 3
    stream.synchronize()
    _check_volume_reference(values, plan, result)


def test_gamma_volume_byte_routes(cuda_gamma: ModuleType) -> None:
    powers = torch.tensor([1 - 2**-24, 1.0, 1 + 2**-23, 2.0], device="cuda")
    plan = GammaPlan(torch.ops.aten._neg_view.default(-powers))
    ramp = _ramp(4, 1, torch.uint8, "cuda").unsqueeze(2).repeat(1, 1, 3, 1, 1)
    volumes = torch.ops.aten._neg_view.default(-ramp)
    assert volumes.is_neg() and volumes.is_contiguous() and plan.exponents.is_neg()
    with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
        native = apply_gamma(volumes, plan)
        portable.assert_not_called()
        with patch.object(gamma, "_cuda_module", return_value=None):
            fallback = apply_gamma(volumes, plan)
        transposed = apply_gamma(volumes.transpose(2, 4), plan)
        assert portable.call_count == 2
    _check_volume_reference(ramp, GammaPlan(powers), native)
    assert torch.equal(fallback, native) and torch.equal(transposed, native.transpose(2, 4))
    assert native[3, 0, 0, 8, 0].item() == 64
    assert torch.equal(volumes, ramp) and torch.equal(plan.exponents, powers)


def test_gamma_volume_launch_arguments() -> None:
    from albumentations.batch import _gamma_cuda

    sample_size = 2**32 + 1
    blocks = (sample_size + 16383) // 16384
    seen: list[int] = []

    def record(*args: Any) -> int:
        # The pointers refer to pooled argument buffers that return to the pool after this callback.
        seen.extend(ctypes.c_uint64.from_address(args[9][index]).value for index in (3, 4))
        return 0

    tiny = torch.empty(1, dtype=torch.uint8)
    _gamma_cuda._launch_map(record, ctypes.c_void_p(), tiny, tiny, tiny, sample_size, blocks, blocks, ctypes.c_void_p())
    assert seen == [sample_size, blocks]


@pytest.mark.parametrize("blocks", [2**31 - 1, 2**31])
def test_gamma_volume_grid_boundary(blocks: int) -> None:
    from albumentations.batch import _gamma_cuda

    class Metadata:
        device = torch.device("cuda:0")

        def size(self, dim: int) -> int:
            assert dim == 0
            return 1

        def numel(self) -> int:
            return blocks * 16384

    values: Any = Metadata()
    with (
        patch.object(_gamma_cuda, "_KERNELS", {}),
        patch.object(_gamma_cuda, "get_runtime", return_value=None) as lookup,
    ):
        assert _gamma_cuda.apply_tables(values, torch.ones(1)) is None
    if blocks == 2**31 - 1:
        lookup.assert_called_once_with(values.device)
    else:
        lookup.assert_not_called()


@pytest.mark.parametrize("stage", ["_load_into_cache", "_launch_build", "_launch_map"])
@pytest.mark.parametrize("error_type", [RuntimeError, torch.cuda.OutOfMemoryError])
def test_gamma_volume_cuda_retry(cuda_gamma: ModuleType, stage: str, error_type: type[Exception]) -> None:
    values = torch.full((2, 1, 3, 4, 5), 128, dtype=torch.uint8, device="cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    with (
        patch.object(gamma, "_apply_uint8_portable") as portable,
        patch.object(cuda_gamma, stage, side_effect=error_type("injected")) as fail,
        pytest.raises(error_type, match="injected"),
    ):
        apply_gamma(values, plan)
    fail.assert_called_once()
    portable.assert_not_called()
    with patch.object(gamma, "_apply_uint8_portable") as retry_portable:
        result = apply_gamma(values, plan)
        retry_portable.assert_not_called()
    assert torch.all(result[0] == 128) and torch.all(result[1] == 64)


def test_gamma_volume_compile_fallback(cuda_gamma: ModuleType) -> None:
    values = _ramp(2, 1, torch.uint8, "cuda").unsqueeze(2).repeat(1, 1, 3, 1, 1)
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    with (
        patch.object(cuda_gamma, "_load_into_cache", side_effect=cuda_gamma._RtcSetupError("compile")) as compile_lut,
        patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable,
        patch.object(torch, "empty_like", wraps=torch.empty_like) as allocate,
    ):
        for _ in range(2):
            result = apply_gamma(values, plan)
            _check_volume_reference(values, plan, result)
    compile_lut.assert_called_once()
    assert portable.call_count == allocate.call_count == 2
    assert cuda_gamma._KERNELS[values.device] is None


@pytest.mark.parametrize("batch_size", [4, 16])
@pytest.mark.parametrize("strided", [False, True])
def test_gamma_volume_peak_cpu_half(batch_size: int, strided: bool, tmp_path: Path) -> None:
    values = torch.full((batch_size, 3, 8, 128, 128), 0.5, dtype=torch.float16)
    if strided:
        values = values.transpose(2, 4)
    plan = GammaPlan(torch.full((batch_size,), 2.0))
    apply_gamma(values, plan)
    output, peak = measure_peak_tensor_bytes(lambda: apply_gamma(values, plan), tmp_path / "peak.json")
    assert torch.all(output == 0.25)
    assert output.nbytes <= peak <= output.nbytes + values[0].numel() * torch.float32.itemsize + 4096


def _volume_cuda_stats() -> dict[str, int]:
    torch.cuda.synchronize()
    return torch.cuda.memory_stats()


def _volume_peak_delta(before: dict[str, int], after: dict[str, int], counter: str) -> int | None:
    start = before.get(f"{counter}_bytes.all.current", 0)
    peak = after.get(f"{counter}_bytes.all.peak", 0)
    if not start or not after.get(f"{counter}_bytes.all.current") or peak <= start:
        return None
    return peak - start


def _volume_peak_limits(values: torch.Tensor, workspace: tuple[int, ...]) -> dict[str, int]:
    # Calibrate allocator rounding on the same device using separate scratch allocations.
    # A second live output must exceed this limit.
    before = _volume_cuda_stats()
    torch.cuda.reset_peak_memory_stats()
    output = torch.empty_like(values)
    scratch = [torch.empty(size, dtype=torch.uint8, device=values.device) for size in workspace]
    allowed = _volume_cuda_stats()
    extra = torch.empty_like(values)
    over = _volume_cuda_stats()
    del output, scratch, extra
    limits = {}
    for counter in ("requested", "allocated"):
        limit = _volume_peak_delta(before, allowed, counter)
        excess = _volume_peak_delta(before, over, counter)
        if limit is not None and excess is not None:
            assert excess > limit
            if counter == "requested":
                assert limit == values.nbytes + sum(workspace)
            limits[counter] = limit
    return limits


def _check_volume_release(before: dict[str, int], released: dict[str, int]) -> None:
    # A retained allocation is visible even when the peak is missing or a different counter is selected.
    for counter in ("requested", "allocated"):
        key = f"{counter}_bytes.all.current"
        start, end = before.get(key, 0), released.get(key, 0)
        if start > 0 and end > 0:
            assert end == start, f"{counter} drift"


def _check_volume_cuda_peak(
    values: torch.Tensor, plan: GammaPlan, expected: torch.Tensor, workspace: tuple[int, ...]
) -> bool:
    # Collect cycles from earlier tests before fixing the live allocation baseline.
    gc.collect()
    limits = _volume_peak_limits(values, workspace)
    original, exponents = values.clone(), plan.exponents.clone()
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
    measured = True
    previous = torch.cuda.get_sync_debug_mode()
    for _ in range(2):
        before = _volume_cuda_stats()
        torch.cuda.reset_peak_memory_stats()
        try:
            torch.cuda.set_sync_debug_mode("error")
            output = gamma.apply_gamma(values, plan)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        after = _volume_cuda_stats()
        assert torch.equal(output, expected), "incorrect volume result"
        output.zero_()
        del output
        released = _volume_cuda_stats()
        assert torch.equal(values, original) and torch.equal(plan.exponents, exponents), "ownership"
        _check_volume_release(before, released)
        pass_measured = False
        for counter, budget in limits.items():
            delta = _volume_peak_delta(before, after, counter)
            if delta is None:
                continue
            assert values.nbytes <= delta <= budget
            if released.get(f"{counter}_bytes.all.current", 0) > 0:
                pass_measured = True
        if not pass_measured:
            # Missing release data invalidates this measurement, never the remaining replay checks.
            measured = False
    assert torch.equal(torch.get_rng_state(), cpu_state), "cpu rng"
    assert torch.equal(torch.cuda.get_rng_state(), cuda_state), "cuda rng"
    return measured


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size", [4, 16])
@pytest.mark.parametrize(
    ("dtype", "layout"),
    [(dtype, layout) for dtype in _DTYPES for layout in ("dense", "transposed")] + [(torch.uint8, "forced-portable")],
)
def test_gamma_volume_peak(
    batch_size: int, layout: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    if not _run_volume_peak(batch_size, layout, dtype, monkeypatch):
        with subtests.test(msg="volume memory counters"):
            pytest.skip("No usable requested or allocated byte counters")


def _run_volume_peak(batch_size: int, layout: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> bool:
    byte = dtype == torch.uint8
    values = torch.full((batch_size, 3, 8, 128, 128), 128 if byte else 0.5, dtype=dtype, device="cuda")
    if layout == "transposed":
        values = values.transpose(2, 4)
    if layout == "forced-portable":
        monkeypatch.setattr(gamma, "_cuda_module", lambda device: None)
    elif byte and layout == "dense":
        _ensure_working_nvrtc(values.device)
    plan = GammaPlan(torch.full((batch_size,), 2.0, device="cuda"))
    expected = torch.full_like(values, 64 if byte else 0.25)
    fallback = byte and layout != "dense"
    workspace: tuple[int, ...] = (65536,)
    if fallback:
        item = values[0].numel()
        workspace = (65536, item * 4, item) if layout == "transposed" else (65536, item * 4)
    assert torch.equal(apply_gamma(values, plan), expected)
    with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
        measured = _check_volume_cuda_peak(values, plan, expected, workspace)
        assert portable.call_count == (2 if fallback else 0), "route"
    return measured


def _volume_peak_samples() -> list[dict[str, int]]:
    # AX #1078 F3. Three calibration reads, then two complete before/held/released cycles.
    size = 4 * 3 * 8 * 128 * 128 * torch.float32.itemsize
    budget = size + 65536
    return [
        {f"{name}_bytes.all.{key}": 1024 + delta for name in ("requested", "allocated") for key in ("current", "peak")}
        for delta in (0, budget, budget + size, 0, size, 0, 0, size, 0)
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("read", "key"),
    [(0, "current"), (1, "peak"), (3, "current"), (4, "peak"), (5, "current"), (7, "current"), (8, "current")],
)
@pytest.mark.parametrize("missing", [None, 0])
@pytest.mark.parametrize("alternate", [False, True])
def test_gamma_volume_peak_incomplete_read(
    read: int, key: str, missing: int | None, alternate: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = _volume_peak_samples()
    for counter in ("requested",) if alternate else ("requested", "allocated"):
        field = f"{counter}_bytes.all.{key}"
        if missing is None:
            del samples[read][field]
        else:
            samples[read][field] = missing
    with (
        patch.object(torch.cuda, "memory_stats", side_effect=samples) as stats,
        patch.object(gamma, "apply_gamma", wraps=gamma.apply_gamma) as calls,
    ):
        assert _run_volume_peak(4, "dense", torch.float32, monkeypatch) is alternate
    assert calls.call_count == 2 and stats.call_count == len(samples)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gamma_volume_peak_checks_allocated_when_requested_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    size = 4 * 3 * 8 * 128 * 128 * torch.float32.itemsize
    samples = _volume_peak_samples()
    # Keep requested bytes inside budget while allocated bytes exceed the 64 KiB workspace allowance.
    samples[4]["requested_bytes.all.peak"] = 1024 + size + 256
    samples[4]["allocated_bytes.all.peak"] = 1024 + size + 131072
    with (
        patch.object(torch.cuda, "memory_stats", side_effect=samples),
        pytest.raises(AssertionError),
    ):
        _run_volume_peak(4, "dense", torch.float32, monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("p", [1.0, 0.5])
def test_gamma_cuda_concurrent_shared_generator(p: float) -> None:
    shared = torch.Generator(device="cuda").manual_seed(137)
    control = shared.clone_state()
    rounds = 32
    expected = sorted(
        tuple(
            sample_gamma(batch_size=8, device="cuda", generator=control, gamma_range=(50, 150), p=p).exponents.tolist()
        )
        for _ in range(2 * rounds)
    )
    results: list[tuple[float, ...]] = []
    errors: list[BaseException] = []
    results_lock = threading.Lock()
    barrier = threading.Barrier(2)

    def worker() -> None:
        local: list[tuple[float, ...]] = []
        try:
            for _ in range(rounds):
                barrier.wait(timeout=30.0)
                plan = sample_gamma(batch_size=8, device="cuda", generator=shared, gamma_range=(50, 150), p=p)
                local.append(tuple(plan.exponents.tolist()))
        except BaseException as exc:
            with results_lock:
                errors.append(exc)
            barrier.abort()
            return
        with results_lock:
            results.extend(local)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
        assert not thread.is_alive(), "concurrent gamma worker timed out"
    if errors:
        raise errors[0]
    assert torch.equal(shared.get_state(), control.get_state())
    assert sorted(results) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cycle", [0, 1])
@pytest.mark.parametrize("counter", ["requested", "allocated"])
@pytest.mark.parametrize("calibration", [False, True])
@pytest.mark.parametrize("missing", [None, 0])
@pytest.mark.parametrize("alternate", [False, True])
def test_gamma_volume_peak_drift_with_incomplete_peaks(
    cycle: int, counter: str, calibration: bool, missing: int | None, alternate: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # AX #1078 review 02 F3. The other counter can be absent or yield a complete measurement.
    samples = _volume_peak_samples()
    if not alternate:
        samples = [{key: value for key, value in sample.items() if key.startswith(counter)} for sample in samples]
    read = 1 if calibration else 4 + 3 * cycle
    peak = f"{counter}_bytes.all.peak"
    if missing is None:
        del samples[read][peak]
    else:
        samples[read][peak] = missing
    samples[5 + 3 * cycle][f"{counter}_bytes.all.current"] += 256
    with (
        patch.object(torch.cuda, "memory_stats", side_effect=samples) as stats,
        patch.object(gamma, "apply_gamma", wraps=gamma.apply_gamma) as calls,
        pytest.raises(AssertionError, match="drift"),
    ):
        _run_volume_peak(4, "dense", torch.float32, monkeypatch)
    assert calls.call_count == cycle + 1 and stats.call_count == 6 + 3 * cycle


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fault", ["drift", "result", "route", "rng", "ownership"])
def test_gamma_volume_peak_detects_fault(fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    samples = _volume_peak_samples()
    if fault == "drift":
        samples[5]["requested_bytes.all.current"] += 256
    elif fault == "route":
        samples = [{} for _ in samples]
    else:
        samples[5] = {}

    def apply(values: torch.Tensor, plan: GammaPlan) -> torch.Tensor:
        assert torch.cuda.get_sync_debug_mode() == 2  # error
        if fault == "route":
            # Correct values without the required portable dispatch must still fail.
            return torch.full_like(values, 64)
        output = apply_gamma(values, plan)
        if calls.call_count == 2:
            if fault == "result":
                output.zero_()
            elif fault == "rng":
                torch.rand(1, device="cuda")
            elif fault == "ownership":
                values.zero_()
        return output

    layout, dtype = ("forced-portable", torch.uint8) if fault == "route" else ("dense", torch.float32)
    with (
        torch.random.fork_rng(devices=[torch.cuda.current_device()]),
        patch.object(torch.cuda, "memory_stats", side_effect=samples),
        patch.object(gamma, "apply_gamma", side_effect=apply) as calls,
        pytest.raises(AssertionError, match=fault),
    ):
        _run_volume_peak(4, layout, dtype, monkeypatch)
    assert calls.call_count == (1 if fault == "drift" else 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("stats", [{}, {"current": 0, "peak": 0}, {"current": 128}, {"peak": 256}])
def test_gamma_volume_peak_missing_counters(stats: dict[str, int]) -> None:
    values = torch.full((2, 1, 2, 2, 2), 0.5, device="cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0], device="cuda"))
    expected = values.clone()
    expected[1].fill_(0.25)
    counters = {f"{name}_bytes.all.{key}": value for name in ("allocated", "requested") for key, value in stats.items()}
    with patch.object(torch.cuda, "memory_stats", return_value=counters):
        assert not _check_volume_cuda_peak(values, plan, expected, (65536,))
        with (
            patch.object(gamma, "apply_gamma", side_effect=[expected.clone(), values.clone()]) as calls,
            pytest.raises(AssertionError, match="incorrect volume result"),
        ):
            _check_volume_cuda_peak(values, plan, expected, (65536,))
        assert calls.call_count == 2


def test_cuda_nvrtc_runs_without_host_sync(cuda_gamma: ModuleType) -> None:
    images = torch.full((4, 3, 128, 128), 128, dtype=torch.uint8, device="cuda")
    plan = GammaPlan(torch.tensor([1.0, 2.0, 0.5, 1.0], device="cuda"))
    with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
        expected = apply_gamma(images, plan)
        previous_sync = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            result = apply_gamma(images, plan)
        finally:
            torch.cuda.set_sync_debug_mode(previous_sync)
        portable.assert_not_called()
    assert torch.equal(result, expected)


@pytest.mark.parametrize(("batch_size", "width"), [(3, 1025), (3, 4097), (3, 16385), (65535, 1), (65536, 1)])
def test_cuda_table_kernel_handles_tails_and_large_batches(cuda_gamma: ModuleType, batch_size: int, width: int) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    images = torch.full((batch_size, 1, 1, width), 128, dtype=torch.uint8, device=device)
    exponents = torch.ones(batch_size * 2, device=device)[::2]
    exponents[1::2] = 2
    expected = images.clone()
    expected[1::2] = 64
    assert torch.equal(cuda_gamma.apply_tables(images, exponents), expected)


def test_cuda_table_kernel_handles_unaligned_contiguous_slice(cuda_gamma: ModuleType) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    backing = torch.arange(2 * 4097 + 1, device=device, dtype=torch.int64).remainder(256).byte()
    images = backing[1:].view(2, 1, 1, 4097)
    assert images.is_contiguous() and images.data_ptr() % 4 == 1
    result = cuda_gamma.apply_tables(images, torch.tensor([1.0, 2.0], device=device))
    assert torch.equal(result[0].cpu(), images[0].cpu())
    assert torch.equal(result[1].cpu(), gamma_transform(images[1].cpu(), 2.0))
    # Also exercise aligned 4096-byte packed word path with varying bytes in every lane plus 1-byte tail.
    aligned = backing[: 2 * 4097].view(2, 1, 1, 4097).contiguous()
    assert aligned.data_ptr() % 4 == 0
    aligned_result = cuda_gamma.apply_tables(aligned, torch.tensor([2.0, 1.0], device=device))
    assert torch.equal(aligned_result[0].cpu(), gamma_transform(aligned[0].cpu(), 2.0))
    assert torch.equal(aligned_result[1].cpu(), aligned[1].cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
def test_cuda_does_not_widen_the_batch(dtype: torch.dtype) -> None:
    images = torch.ones((16, 3, 256, 256), device="cuda", dtype=dtype)
    plan = sample_gamma(batch_size=len(images), device=images.device, generator=torch.Generator(device="cuda"))
    apply_gamma(images, plan)
    torch.cuda.synchronize()
    # The caching allocator may reuse a larger block left by another test.
    before = torch.cuda.memory_stats()["requested_bytes.all.current"]
    torch.cuda.reset_peak_memory_stats()
    with patch.object(gamma, "_apply_uint8_portable", wraps=gamma._apply_uint8_portable) as portable:
        output = apply_gamma(images, plan)
    torch.cuda.synchronize()
    workspace = images[0].numel() * torch.int32.itemsize if portable.called else 0
    assert torch.cuda.memory_stats()["requested_bytes.all.peak"] - before <= output.nbytes + workspace + 65536
