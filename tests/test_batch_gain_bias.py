"""Independent CPU oracles and tensor contracts for per-sample RGB offsets and gains."""

from __future__ import annotations

import math
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.autograd import forward_ad
from torch.utils._python_dispatch import TorchDispatchMode

import albumentations as A
from albumentations import batch
from albumentations.batch import _sampling, gamma
from tests.helpers.tensor_memory import measure_peak_tensor_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from pathlib import Path
    from typing import Any, Never

    _Plan = batch.RGBShiftPlan | batch.MultiplicativeNoisePlan

DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
DTYPES = (torch.uint8, torch.float16, torch.float32)
MODES = ("rgb", "image", "channel")


def _images(dtype: torch.dtype, channels: int = 3) -> torch.Tensor:
    codes = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
    pixels = torch.stack([codes.roll(i * 7, dims=1) for i in range(channels)])
    return pixels if dtype == torch.uint8 else pixels.float().div(255).to(dtype)


def _cpu(transform: A.BasicTransform, image: torch.Tensor) -> torch.Tensor:
    hwc = image.movedim(0, -1).contiguous().numpy().copy()
    result = A.Compose([transform], seed=137, telemetry=False)(image=hwc)["image"]
    return torch.from_numpy(result.reshape(hwc.shape)).movedim(-1, 0)


def _cpu_row(mode: str, image: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    if mode == "rgb":
        red, green, blue = field.tolist()
        return _cpu(A.RGBShift((red, red), (green, green), (blue, blue), p=1), image)
    if mode == "image":
        gain = field.item()
        return _cpu(A.MultiplicativeNoise(multiplier=(gain, gain), per_channel=False, p=1), image)
    return torch.cat(
        [
            _cpu(A.MultiplicativeNoise(multiplier=(gain, gain), p=1), image[index : index + 1])
            for index, gain in enumerate(field.tolist())
        ]
    )


def _compare(actual: torch.Tensor, expected: torch.Tensor) -> None:
    value = actual.cpu()
    assert value.dtype == expected.dtype
    if value.dtype == torch.float16:
        assert torch.all((value.view(torch.int16).int() - expected.view(torch.int16).int()).abs() <= 1)
    elif value.dtype == torch.float32:
        torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6)
    else:
        assert torch.equal(value, expected)
    upper = 255 if value.dtype == torch.uint8 else 1
    endpoints = (expected == 0) | (expected == upper)
    assert torch.equal(value[endpoints], expected[endpoints])
    assert torch.all((value >= 0) & (value <= upper))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rgb_shift_cpu_parity(device: str, dtype: torch.dtype) -> None:
    from albumentations.batch import RGBShiftPlan, apply_rgb_shift

    source = _images(dtype)
    controls = torch.tensor([[-1.5 / 255, 2 / 255, -0.25], [1, -1, 0.5], [0, 0, 0], [-0.125, 0.25, 0.75]])
    expected = torch.stack(
        [
            _cpu(A.RGBShift((red, red), (green, green), (blue, blue), p=1), source)
            for red, green, blue in controls.tolist()
        ]
    )
    values = source.expand(4, -1, -1, -1).to(device)
    output = apply_rgb_shift(values, RGBShiftPlan(controls.to(device)))
    _compare(output, expected)
    assert torch.equal(output[2], values[2])
    if dtype == torch.uint8:
        assert output[0, 0, 0, 10] == 9
        assert output[0, 1][values[0, 1] == 254].item() == 255


def _generator(device: str) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(137)


def _cuda_default_generator() -> torch.Generator:
    index = torch.cuda.current_device()
    return torch.cuda.default_generators[index]


def _draw(mode: str, rng: torch.Generator, **changes: Any) -> _Plan:
    kwargs: dict[str, Any] = dict(batch_size=9, generator=rng, device=rng.device, p=0.5)
    if mode == "rgb":
        return batch.sample_rgb_shift(**(kwargs | changes))
    kwargs.update(channels=3, per_channel=mode == "channel")
    return batch.sample_multiplicative_noise(**(kwargs | changes))


def _field(plan: _Plan) -> torch.Tensor:
    return plan.shifts if isinstance(plan, batch.RGBShiftPlan) else plan.multipliers


def _plan(mode: str, control: torch.Tensor) -> _Plan:
    return batch.RGBShiftPlan(control) if mode == "rgb" else batch.MultiplicativeNoisePlan(control)


def _apply(mode: str, values: torch.Tensor, plan: _Plan) -> torch.Tensor:
    # Select by mode even when a negative test supplies the wrong plan.
    if mode == "rgb":
        return batch.apply_rgb_shift(values, cast("batch.RGBShiftPlan", plan))
    return batch.apply_multiplicative_noise(values, cast("batch.MultiplicativeNoisePlan", plan))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("p", [0, 0.5, 1])
def test_sampled_plan_cpu_parity(mode: str, device: str, p: float) -> None:
    # Exclude identity from every interval so identity rows unambiguously identify skips.
    limits = (
        dict(r_shift_range=(-20, -2), g_shift_range=(0.125, 0.375), b_shift_range=(0.5, 0.75))
        if mode == "rgb"
        else dict(multiplier_range=(1.25, 1.75))
    )
    generator = _generator(device)
    plan = _draw(mode, generator, p=p, **limits)
    state = generator.get_state()
    fields = _field(plan).cpu()
    skipped = (fields.reshape(len(fields), -1) == (0 if mode == "rgb" else 1)).all(1)
    assert skipped.all() == (p == 0)
    assert skipped.any() == (p < 1)
    for dtype in DTYPES:
        pattern = _images(dtype)
        images = torch.stack([pattern.roll(row, dims=-1) for row in range(len(fields))])
        expected = torch.stack([_cpu_row(mode, image, field) for image, field in zip(images, fields, strict=True)])
        inputs = images.to(device)
        for step in (1, 2):
            actual = _apply(mode, inputs[..., ::step], plan).cpu()
            _compare(actual, expected[..., ::step])
            assert torch.equal(actual[skipped], images[skipped, ..., ::step])
    assert torch.equal(generator.get_state(), state)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("p", [0, 0.5, 1])
def test_reject_global_generator_and_retry(mode: str, device: str, p: float) -> None:
    with torch.random.fork_rng():
        cpu_default = torch.manual_seed(137)
        assert cpu_default is torch.default_generator
        default = cpu_default if device == "cpu" else _cuda_default_generator()
        state = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all()
        private, peer = _generator(device), _generator(device)
        assert torch.equal(private.get_state(), default.get_state())
        fixed = dict(r_shift_range=(0.25, 0.25)) if mode == "rgb" else dict(multiplier_range=(1.5, 1.5))
        for target, limits in ((device, {}), (default.device, fixed)):
            with pytest.raises(ValueError, match="private"):
                _draw(mode, default, device=target, p=p, **limits)
        assert torch.equal(_field(_draw(mode, private, p=p)), _field(_draw(mode, peer, p=p)))
        assert torch.equal(private.get_state(), peer.get_state())
        assert torch.equal(
            torch.rand(1, device=device, generator=private), torch.rand(1, device=device, generator=peer)
        )
        assert torch.equal(torch.get_rng_state(), state)
        assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_states, strict=True))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("p", "fail_at"), [(1.0, None), (0.5, None), (0.5, 1), (0.5, 2)])
def test_cuda_sampling_shares_gamma_lock_on_cpu(
    mode: str, p: float, fail_at: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Emulate a CUDA handle, using real CPU random draws to check the committed state.
    handle = Mock(spec=torch.Generator, device=torch.device("cuda:0"))
    source = _generator("cpu")
    peer = source.clone_state()
    expected = _draw(mode, peer, p=p)
    steps: list[str] = []
    rand = torch.rand

    def clone() -> torch.Generator:
        assert _sampling._CUDA_SAMPLE_LOCK.locked()
        steps.append("clone")
        return source.clone_state()

    def draw(
        size: int | tuple[int, ...], *, generator: torch.Generator, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        assert _sampling._CUDA_SAMPLE_LOCK.locked()
        assert device == handle.device
        steps.append("draw")
        if steps.count("draw") == fail_at:
            raise torch.OutOfMemoryError("draw failed")
        return rand(size, generator=generator, dtype=dtype)

    def commit(state: torch.Generator) -> None:
        assert _sampling._CUDA_SAMPLE_LOCK.locked()
        steps.append("commit")
        source.set_state(state.get_state())

    handle.clone_state.side_effect = clone
    handle.graphsafe_set_state.side_effect = commit
    monkeypatch.setattr(torch, "rand", draw)
    if fail_at is not None:
        with pytest.raises(torch.OutOfMemoryError, match="draw failed"):
            _draw(mode, handle, p=p)
        assert steps == ["clone"] + ["draw"] * fail_at
        assert not _sampling._CUDA_SAMPLE_LOCK.locked()
        assert torch.equal(source.get_state(), _generator("cpu").get_state())
        steps.clear()
        fail_at = None
    actual = _draw(mode, handle, p=p)
    assert steps == ["clone"] + ["draw"] * (2 if p < 1 else 1) + ["commit"]
    assert not _sampling._CUDA_SAMPLE_LOCK.locked()
    assert torch.equal(_field(actual), _field(expected))
    assert torch.equal(source.get_state(), peer.get_state())


@pytest.mark.parametrize(
    ("inner_check", "outer_check"),
    [
        pytest.param(pytest.raises(RuntimeError, match="Reentrant CUDA sampling"), nullcontext(), id="caught"),
        pytest.param(nullcontext(), pytest.raises(RuntimeError, match="Reentrant CUDA sampling"), id="propagated"),
    ],
)
def test_cuda_sampling_reentry_on_cpu(
    inner_check: AbstractContextManager[object], outer_check: AbstractContextManager[object]
) -> None:
    # Exercise the actual critical sections without allocating on CUDA.
    outer = Mock(spec=torch.Generator)
    inner = Mock(spec=torch.Generator, device=torch.device("cuda:0"))
    exponents = Mock(spec=torch.Tensor)

    def sample() -> None:
        gamma._sample_cuda_draws(exponents, 0.8, 1.2, 1.0, outer)

    def available() -> bool:
        if not _sampling._CUDA_SAMPLE_LOCK.acquire(False):
            return False
        _sampling._CUDA_SAMPLE_LOCK.release()
        return True

    def callback(*_args: object, **_kwargs: object) -> None:
        assert not worker.submit(available).result(timeout=5)
        with pytest.raises(RuntimeError, match="Reentrant CUDA sampling"):
            _draw("rgb", inner)
        # Handling one rejection must not clear the outer guard.
        with pytest.raises(RuntimeError, match="Reentrant CUDA sampling"):
            _draw("channel", inner)
        with inner_check:
            _draw("image", inner)

    with ThreadPoolExecutor(max_workers=1) as worker:
        exponents.uniform_.side_effect = callback
        with outer_check:
            sample()
        inner.clone_state.assert_not_called()
        inner.graphsafe_set_state.assert_not_called()
        assert worker.submit(available).result(timeout=5)
        exponents.uniform_.side_effect = None
        sample()
        worker.submit(sample).result(timeout=5)
    assert exponents.uniform_.call_count == 3
    assert not _sampling._CUDA_SAMPLE_LOCK.locked()


def test_interrupted_cuda_sampling_can_retry_on_cpu() -> None:
    generator = Mock(spec=torch.Generator)
    exponents = Mock(spec=torch.Tensor)
    exponents.uniform_.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        gamma._sample_cuda_draws(exponents, 0.8, 1.2, 1.0, generator)
    assert not _sampling._CUDA_SAMPLE_LOCK.locked()
    exponents.uniform_.side_effect = None
    gamma._sample_cuda_draws(exponents, 0.8, 1.2, 1.0, generator)
    assert exponents.uniform_.call_count == 2


def test_interrupt_after_cuda_draw_releases_lock_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate a potential leaked lock so a regression cannot block the rest of the suite.
    from threading import Lock

    lock = Lock()
    monkeypatch.setattr(_sampling, "_CUDA_SAMPLE_LOCK", lock)
    monkeypatch.setattr(_sampling, "_sampling_state", _sampling._SamplingState())
    finished = False

    @_sampling._cuda_sampling
    def draw() -> None:
        nonlocal finished
        assert lock.locked()
        finished = True

    def interrupt(frame: Any, event: str, _arg: Any) -> Any:
        if finished and frame.f_code is draw.__code__ and event == "line":
            raise KeyboardInterrupt
        return interrupt

    previous = sys.gettrace()
    try:
        sys.settrace(interrupt)
        with pytest.raises(KeyboardInterrupt):
            draw()
    finally:
        sys.settrace(previous)
    assert not lock.locked()
    draw()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [0.5, 1.0])
def test_rgb_ranges_preserve_independent_draws_and_rounding(device: str, p: float) -> None:
    generator, reference = _generator(device), _generator(device)
    raw = torch.rand((9, 3), device=device, dtype=torch.float64, generator=reference)
    # A fused multiply-add can leave a residual where the two rounded operations cancel.
    low = -float(raw[0, 0]) * 0.7
    bounds = (low, low + 0.7)
    expected = (raw * (bounds[1] - bounds[0]) + low).float()
    if p < 1:
        expected[torch.rand(9, device=device, dtype=torch.float64, generator=reference) >= p] = 0
    plan = _draw("rgb", generator, p=p, r_shift_range=bounds, g_shift_range=bounds, b_shift_range=bounds)
    assert torch.equal(_field(plan), expected)
    assert torch.equal(generator.get_state(), reference.get_state())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("p", [0, 0.5, 1])
def test_private_draw_order_replay_and_selection(mode: str, device: str, p: float) -> None:
    generator, reference = _generator(device), _generator(device)
    state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all()
    inputs = torch.full((9, 3, 3, 7), 0.5, device=device)
    plan = _draw(mode, generator, p=p, device=device)
    shape = (9,) if mode == "image" else (9, 3)
    identity = 0 if mode == "rgb" else 1
    expected = torch.full(shape, identity, dtype=torch.float32, device=device)
    if p:
        raw = torch.rand(shape, generator=reference, device=device, dtype=torch.float64)
        low, high = (-20 / 255, 20 / 255) if mode == "rgb" else (0.9, 1.1)
        expected = (raw * (high - low) + low).float()
        if p < 1:
            mask = torch.rand(9, generator=reference, device=device, dtype=torch.float64) >= p
            assert mask.any() and not mask.all()
            expected[mask] = identity
    assert torch.equal(_field(plan), expected)
    for values in (inputs, inputs[..., :1, :2]):
        active = expected.reshape(9, -1, 1, 1)
        wanted = values + active if mode == "rgb" else values * active
        assert torch.equal(_apply(mode, values, plan), wanted)
    assert torch.equal(generator.get_state(), reference.get_state())
    assert torch.equal(_field(_draw(mode, generator)), _field(_draw(mode, reference)))
    assert torch.equal(torch.get_rng_state(), state)
    assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_states, strict=True))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
def test_validation_precedes_sampling(mode: str, device: str) -> None:
    rng, reference = _generator(device), _generator(device)
    name = "b_shift_range" if mode == "rgb" else "multiplier_range"
    invalid: list[tuple[dict[str, Any], type[Exception]]] = [
        ({"batch_size": True}, TypeError),
        ({"batch_size": 1.5}, TypeError),
        ({"batch_size": "4", "p": 0}, TypeError),
        ({"batch_size": -1}, ValueError),
        ({"batch_size": 0}, ValueError),
        ({"batch_size": 2**63}, ValueError),
        ({"generator": None}, TypeError),
        ({"p": True}, TypeError),
        ({"p": [0.5]}, TypeError),
        ({"p": torch.tensor(0.5)}, TypeError),
        ({"p": math.nan}, ValueError),
        ({"p": -1}, ValueError),
        ({"p": 1.1}, ValueError),
        ({"device": "cuda:256"}, ValueError),
        ({"device": "cpu:0"}, ValueError),
        ({"device": torch.device("cpu:0")}, ValueError),
        ({"device": "cuda:9999999999999999999999"}, ValueError),
        ({"device": 0}, TypeError),
        ({"device": "meta"}, ValueError),
        ({"device": "cpu" if device == "cuda" else "cuda"}, ValueError),
        ({name: [0]}, ValueError),
        ({name: (0, 1, 2)}, ValueError),
        ({name: (1, 0)}, ValueError),
        ({name: (0, math.inf)}, ValueError),
        ({name: (0, math.nan)}, ValueError),
        ({name: (0, True)}, TypeError),
        ({name: (0, [1])}, TypeError),
        ({name: (0, torch.tensor(1))}, TypeError),
        ({name: (0, 256 if mode == "rgb" else 1e39), "p": 0}, ValueError),
    ]
    if mode != "rgb":
        invalid.extend(
            [
                ({"channels": False}, TypeError),
                ({"channels": 1.5}, TypeError),
                ({"channels": "4", "p": 0}, TypeError),
                ({"channels": -1}, ValueError),
                ({"channels": 0}, ValueError),
                ({"channels": 2**63}, ValueError),
                ({"per_channel": 1}, TypeError),
                ({"multiplier_range": (-1, 1)}, ValueError),
            ]
        )
    else:
        invalid.extend(
            [
                ({name: (0, math.nextafter(255, math.inf))}, ValueError),
                ({name: (math.nextafter(-255, -math.inf), 0)}, ValueError),
            ]
        )
    for changes, exception in invalid:
        with pytest.raises(exception):
            _draw(mode, rng, **changes)
        assert torch.equal(rng.get_state(), reference.get_state())
    assert torch.equal(_field(_draw(mode, rng)), _field(_draw(mode, reference)))
    assert torch.equal(rng.get_state(), reference.get_state())


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("p", [0, 0.5, 1])
def test_validation_precedes_sampling_storage_limit(mode: str, p: float, monkeypatch: pytest.MonkeyPatch) -> None:
    generator = _generator("cpu")
    # Image gains allocate one value per row even when the declared channel count is large.
    row_width = {"rgb": 3, "image": 1, "channel": 5}[mode]
    kwargs = {} if mode == "rgb" else {"channels": 2**63 - 1 if mode == "image" else row_width}
    last = (2**63 - 1) // (row_width * (4 if p == 0 else 8))

    def stop_allocation(*args: object, **kwargs: object) -> Never:
        raise torch.OutOfMemoryError("reached tensor allocation")

    monkeypatch.setattr(torch, "full", stop_allocation)
    monkeypatch.setattr(torch, "rand", stop_allocation)
    with pytest.raises(ValueError):
        _draw(mode, generator, batch_size=last + 1, p=p, **kwargs)
    with pytest.raises(torch.OutOfMemoryError, match="reached tensor allocation"):
        _draw(mode, generator, batch_size=last, p=p, **kwargs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [0, 0.5, 1])
def test_channels_required_only_for_per_channel_gains(device: str, p: float) -> None:
    generator, peer = _generator(device), _generator(device)
    with pytest.raises(ValueError, match="channels"):
        batch.sample_multiplicative_noise(batch_size=9, device=device, generator=generator, per_channel=True, p=p)
    assert torch.equal(generator.get_state(), peer.get_state())
    plan = batch.sample_multiplicative_noise(batch_size=9, device=device, generator=generator, p=p)
    expected = batch.sample_multiplicative_noise(batch_size=9, channels=3, device=device, generator=peer, p=p)
    assert plan.multipliers.shape == (9,)
    assert torch.equal(plan.multipliers, expected.multipliers)
    assert torch.equal(generator.get_state(), peer.get_state())
    for channels in (1, 5):
        images = torch.full((9, channels, 1, 1), 0.25, device=device)
        output = batch.apply_multiplicative_noise(images, plan)
        assert torch.equal(output, images * expected.multipliers[:, None, None, None])


@pytest.mark.parametrize("device", DEVICES)
def test_units_before_float32_rounding(device: str) -> None:
    for limit in (1.0, math.nextafter(1, 0), math.nextafter(1, 2), 255.0):
        plan = batch.sample_rgb_shift(
            batch_size=7,
            device=device,
            generator=_generator(device),
            p=1,
            r_shift_range=[limit, limit],
            g_shift_range=(-limit, -limit),
            b_shift_range=(-0.25, -0.25),
        )
        value = limit / 255 if limit > 1 else limit
        assert torch.equal(plan.shifts.cpu(), torch.tensor([value, -value, -0.25]).expand(7, 3))
    rng = _generator(device)
    plan = batch.sample_rgb_shift(
        batch_size=9,
        device=device,
        generator=rng,
        p=1,
        r_shift_range=(-0.5, 20),
        g_shift_range=(-0.25, 0.5),
        b_shift_range=(-20, 20),
    )
    raw = torch.rand((9, 3), device=device, generator=_generator(device), dtype=torch.float64)
    for i, (low, high) in enumerate(((-0.5 / 255, 20 / 255), (-0.25, 0.5), (-20 / 255, 20 / 255))):
        assert torch.equal(plan.shifts[:, i], (raw[:, i] * (high - low) + low).float())


@pytest.mark.parametrize("mode", MODES)
def test_reject_bad_tensor_metadata_even_when_empty(mode: str) -> None:
    images = torch.empty(4, 3, 0, 3)
    for bad in (
        torch.ones(3, 3),
        torch.ones(4, 2),
        torch.ones(4, 3, 1),
        torch.ones(4, 3).double(),
        torch.ones(4, 3).to_sparse(),
        torch.empty(4, 3, device="meta"),
    ):
        with pytest.raises(ValueError):
            _apply(mode, images, _plan(mode, bad))
    plan = _plan(mode, torch.ones(4, 3))
    for values in (images[0], images.double(), images.to_sparse(), images[:, :0], images.to("meta")):
        with pytest.raises(ValueError):
            _apply(mode, values, plan)
    missing: Any = None
    for values, invalid in [(images, missing), (images, _plan(mode, missing)), (missing, plan)]:
        with pytest.raises(TypeError):
            _apply(mode, values, invalid)
    if mode == "rgb":
        for channels in (1, 2, 4):
            with pytest.raises(ValueError):
                _apply(mode, torch.zeros(4, channels, 0, 3), _plan(mode, torch.zeros(4, channels)))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("dtype", "source"),
    [(dtype, source) for dtype in DTYPES for source in ("reverse", "dual_field")]
    + [(torch.float16, "dual_image"), (torch.float32, "dual_image")],
)
@pytest.mark.parametrize("identity", [False, True])
def test_training_and_duals(mode: str, device: str, dtype: torch.dtype, source: str, identity: bool) -> None:
    scalar = 0.0 if mode == "rgb" else 1.0
    active = 0.25 if mode == "rgb" else 2.0
    size = (2,) if mode == "image" else (2, 3)
    controls = torch.full(size, scalar if identity else active, device=device)
    images = torch.full((2, 3, 3, 7), 64 if dtype == torch.uint8 else 0.25, device=device, dtype=dtype)
    if source == "reverse":
        controls.requires_grad_()
        images.requires_grad_(dtype != torch.uint8)
    with forward_ad.dual_level():
        data = forward_ad.make_dual(images, torch.ones_like(images)) if source == "dual_image" else images
        field = forward_ad.make_dual(controls, torch.ones_like(controls)) if source == "dual_field" else controls
        for view in (data, data[..., ::2], data[..., :0]):
            output = _apply(mode, view, _plan(mode, field))
            assert forward_ad.unpack_dual(output).tangent is None
            assert output.grad_fn is None and not output.requires_grad and not output.is_inference()
            expected = 127 if mode == "rgb" else 128
            target = view if identity else torch.full_like(view, expected if dtype == torch.uint8 else 0.5)
            assert torch.equal(output, target)
            weight = torch.ones_like(output, dtype=torch.float32, requires_grad=True)
            (weight * output).sum().backward()
            assert weight.grad is not None and torch.equal(weight.grad, output.float())
    assert images.grad is None and controls.grad is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("identity", [False, True])
def test_inference_context(mode: str, device: str, dtype: torch.dtype, identity: bool) -> None:
    factor = 0.25 if mode == "rgb" else 2.0
    if identity:
        factor = 0.0 if mode == "rgb" else 1.0
    field = torch.full((2,) if mode == "image" else (2, 3), factor, device=device, requires_grad=True)
    byte = dtype == torch.uint8
    images = torch.full((2, 3, 3, 7), 64 if byte else 0.25, dtype=dtype, device=device, requires_grad=not byte)
    original = images.detach().clone()
    for view in (images, images[..., ::2], images[:0], images[:, :, :0], images[..., :0]):
        plan = _plan(mode, field[: len(view)])
        with torch.inference_mode():
            first = _apply(mode, view, plan)
            second = _apply(mode, view, plan)
            assert torch.is_inference_mode_enabled()
            with pytest.raises(ValueError, match="Controls"):
                _apply(mode, view, _plan(mode, field[:1]))
            assert torch.is_inference_mode_enabled()
        assert not torch.is_inference_mode_enabled()
        assert not first.is_inference() and not second.is_inference()
        assert not second.requires_grad and second.grad_fn is None
        assert first.untyped_storage() is not second.untyped_storage()
        code = 127 if mode == "rgb" else 128
        expected = view.detach() if identity else torch.full_like(view, code if byte else 0.5)
        assert torch.equal(first, expected)
        first.zero_()
        assert torch.equal(second, expected)
        weight = torch.ones_like(second, dtype=torch.float32, requires_grad=True)
        (weight * second).sum().backward()
        assert weight.grad is not None and torch.equal(weight.grad, expected.float())
    assert torch.equal(images, original) and torch.all(field == factor)
    assert images.grad is None and field.grad is None


@pytest.mark.parametrize("device", DEVICES)
def test_inference_context_restored_after_allocation_failure(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    images = torch.ones(2, 3, 1, 1, device=device)
    plan = batch.RGBShiftPlan(torch.zeros(2, 3, device=device))

    def fail_allocation(*args: object, **kwargs: object) -> Never:
        assert not torch.is_inference_mode_enabled()
        raise torch.OutOfMemoryError("output allocation")

    with torch.inference_mode():
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty_like", fail_allocation)
            with pytest.raises(torch.OutOfMemoryError, match="output allocation"):
                batch.apply_rgb_shift(images, plan)
        assert torch.is_inference_mode_enabled()
        retry = batch.apply_rgb_shift(images, plan)
    assert not retry.is_inference() and torch.equal(retry, images)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_logical_views_and_ownership(mode: str, device: str, dtype: torch.dtype) -> None:
    controls = torch.full((3, 4), -0.25 if mode == "rgb" else -2.0, device=device)
    original = controls.clone()
    fields = torch._neg_view(controls.T)
    if mode == "image":
        fields = fields[:, 0]
    value = 64 if dtype == torch.uint8 else 0.25
    backing = torch.full((4, 3, 7, 9), value, device=device, dtype=dtype)
    views = [
        backing.transpose(2, 3),
        backing[..., ::2],
        backing[:1].expand_as(backing),
        backing.contiguous(memory_format=torch.channels_last),
        backing[:, :, 0:0],
        backing[..., :0],
        backing[:0],
    ]
    views.extend([torch._neg_view(-backing), torch._neg_view(-backing[:1, :, :1, :1])])
    for view in views:
        control = fields[: len(view)]
        if len(view) == 1:
            control = torch._neg_view(-control.contiguous())
        snapshots = [(t.clone(), t.untyped_storage().resizable()) for t in (view, control)]
        plan = _plan(mode, control)
        first = _apply(mode, view, plan)
        second = _apply(mode, view, plan)
        expected_code = 127 if mode == "rgb" else 128
        expected = torch.full_like(view, expected_code if dtype == torch.uint8 else 0.5)
        assert torch.equal(first, expected)
        first.zero_()
        assert torch.equal(second, expected)
        assert first.untyped_storage() is not second.untyped_storage()
        for tensor, (before, resizable) in zip((view, control), snapshots, strict=True):
            assert torch.equal(tensor, before)
            assert tensor.untyped_storage() is not first.untyped_storage()
            assert tensor.untyped_storage().resizable() == resizable
    assert torch.equal(controls, original)
    assert torch.all(backing == value)


def _padded_view(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    storage = source.new_full((source.numel() + 2,), 11)
    view = storage[1:-1].view_as(source)
    view.copy_(source)
    return storage, view


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cpu_odd_storage_offsets(mode: str, dtype: torch.dtype) -> None:
    pattern = _images(dtype)
    images = torch.stack([pattern, pattern.flip(-1)])
    controls = {
        "rgb": torch.tensor([[0.25, 0, -0.25], [0, 0, 0]]),
        "image": torch.tensor([1.5, 1.0]),
        "channel": torch.tensor([[0.5, 1, 2], [1, 1, 1]]),
    }[mode]
    expected = torch.stack([_cpu_row(mode, images[0], controls[0]), images[1]])
    pixels, values = _padded_view(images)
    parameters, field = _padded_view(controls)
    before_pixels, before_parameters = pixels.clone(), parameters.clone()
    plan = _plan(mode, field)
    for view, reference in ((values, expected), (values.transpose(2, 3), expected.transpose(2, 3))):
        assert view.storage_offset() == field.storage_offset() == 1
        first = _apply(mode, view, plan)
        second = _apply(mode, view, plan)
        _compare(first, reference)
        first.zero_()
        _compare(second, reference)
        assert torch.equal(second[1], view[1])
        assert torch.equal(pixels, before_pixels)
        assert torch.equal(parameters, before_parameters)


@pytest.mark.parametrize(("mode", "channels"), [("rgb", 3), ("image", 3), ("channel", 1), ("channel", 3)])
@pytest.mark.parametrize("mixed", [False, True])
def test_cpu_byte_identity_rows_avoid_promotion(
    mode: str, channels: int, mixed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = torch._neg_view(-_images(torch.uint8, channels)).expand(3, -1, -1, -1).transpose(2, 3)
    fields = torch.full((3,) if mode == "image" else (3, channels), 0.5 / 255 if mode == "rgb" else 1.0)
    expected = images.clone()
    if mixed:
        fields[1] = 1 if mode == "rgb" else 0
        expected[1].fill_(255 if mode == "rgb" else 0)
    copy = torch.Tensor.copy_
    promoted: list[int] = []

    def record_copy(destination: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        if destination.dtype == torch.float32 and source.dtype == torch.uint8:
            promoted.append(source.numel())
        return copy(destination, source)

    monkeypatch.setattr(torch.Tensor, "copy_", record_copy)
    result = _apply(mode, images, _plan(mode, torch._neg_view(-fields)))
    assert promoted == ([images[0].numel()] if mixed else [])
    assert result.is_contiguous() and result.data_ptr() != images.data_ptr()
    assert torch.equal(result, expected)


class _CheckPromotion(TorchDispatchMode):
    def __init__(self, images: torch.Tensor) -> None:
        super().__init__()
        # Even a batch of one must split a non-scalar image.
        self.limit = min(images[0].numel(), images.numel() - 1)

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        result = func(*args, **(kwargs or {}))
        for tensor in result if isinstance(result, (tuple, list)) else (result,):
            if isinstance(tensor, torch.Tensor) and tensor.dtype in (torch.float32, torch.int32):
                # Broadcast controls have BCHW shape but only B or BC elements in storage.
                elements = tensor.untyped_storage().nbytes() // tensor.element_size()
                assert elements <= self.limit, (func, tensor.shape, tensor.dtype, elements)
        return result


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
def test_bounded_promotion(mode: str, device: str, dtype: torch.dtype) -> None:
    shapes = [(size, 3, side, side) for size in (4, 16) for side in (128, 512)]
    shapes.append((1, 3, 5, 7))
    if mode != "rgb":
        shapes.extend([(1, 1, 5, 7), (1, 1, 1, 7)])
    for shape in shapes:
        size, channels = shape[:2]
        values = torch.full(shape, 64 if dtype == torch.uint8 else 0.25, device=device, dtype=dtype)
        field_shape = (size,) if mode == "image" else (size, channels)
        plan = _plan(mode, torch.full(field_shape, 0.25 if mode == "rgb" else 2.0, device=device))
        for view in (values, values.transpose(2, 3)):
            with _CheckPromotion(view):
                result = _apply(mode, view, plan)
            assert result.shape == view.shape and result.dtype == dtype


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", [4, 16])
@pytest.mark.parametrize("side", [128, 512])
@pytest.mark.parametrize("dtype", DTYPES)
def test_cpu_peak(mode: str, size: int, side: int, dtype: torch.dtype, tmp_path: Path) -> None:
    values = torch.full((size, 3, side, side), 64 if dtype == torch.uint8 else 0.25, dtype=dtype)
    plan = _plan(mode, torch.full((size,) if mode == "image" else (size, 3), 0.25 if mode == "rgb" else 2.0))
    for view in (values, values.transpose(2, 3)):
        result, peak = measure_peak_tensor_bytes(partial(_apply, mode, view, plan), tmp_path / "trace.json")
        expected_code = 127 if mode == "rgb" else 128
        assert torch.all(result == (expected_code if dtype == torch.uint8 else 0.5))
        assert result.nbytes <= peak <= result.nbytes + 8 * view[0].numel() + 64 * size * 3 + 4096
        del result


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("size", "channels"), [(2, 5), (3, 3), (2, 1), (1, 4)])
def test_multiplicative_noise_cpu_parity(device: str, dtype: torch.dtype, size: int, channels: int) -> None:
    from albumentations.batch import MultiplicativeNoisePlan, apply_multiplicative_noise

    source = _images(dtype, channels)
    inputs = source.expand(size, -1, -1, -1).to(device)
    for factor in (0.0, 0.5, 1.0, 1.5, 2.0, 1e10, float(np.nextafter(np.float32(0.5), np.float32(0)))):
        controls = torch.full((size,), factor, device=device)
        actual = apply_multiplicative_noise(inputs, MultiplicativeNoisePlan(controls))
        expected = _cpu(A.MultiplicativeNoise(multiplier=(factor, factor), per_channel=False, p=1), source)
        _compare(actual, expected.expand_as(inputs))
        if dtype == torch.uint8 and factor == 0.5:
            assert actual[0, 0, 0, 3] == 1
        if dtype == torch.uint8 and factor == 1.5:
            assert actual[0, 0, 5, 11] == 255
    rows = torch.arange(channels * size, dtype=torch.float32).reshape(channels, size).T * 0.25
    actual = apply_multiplicative_noise(inputs, MultiplicativeNoisePlan(rows.to(device)))
    reference = torch.stack([_cpu_row("channel", source, row) for row in rows])
    _compare(actual, reference)
    compose = A.ReplayCompose(
        [A.MultiplicativeNoise(multiplier=(0.5, 1.5), per_channel=True, p=1)], seed=137, telemetry=False
    )
    result = compose(image=source.movedim(0, -1).contiguous().numpy())
    recorded = result["replay"]["transforms"][0]["params"]["target_params"][0]["params"]["multiplier"]
    plan = MultiplicativeNoisePlan(torch.as_tensor(recorded, dtype=torch.float32, device=device).reshape(1, channels))
    expected = torch.from_numpy(result["image"]).movedim(-1, 0).unsqueeze(0)
    _compare(apply_multiplicative_noise(inputs[:1], plan), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("channels", [1, 3, 4, 5, 512, 513])
def test_channel_count_and_singletons(device: str, channels: int) -> None:
    for per_channel in (False, True):
        plan = batch.sample_multiplicative_noise(
            batch_size=1,
            device=device,
            generator=_generator(device),
            channels=channels,
            multiplier_range=(1.5, 1.5),
            per_channel=per_channel,
            p=1,
        )
        assert plan.multipliers.shape == ((1, channels) if per_channel else (1,))
        values = torch.tensor([0.0, 0.25, 0.75, 1.0], device=device).expand(1, channels, 1, 4)
        expected = torch.tensor([0.0, 0.375, 1.0, 1.0], device=device).expand_as(values)
        assert torch.equal(batch.apply_multiplicative_noise(values, plan), expected)
        for dtype in (torch.uint8, torch.float16):
            point = values[..., 1:2] if dtype == torch.float16 else values[..., 1:2] * 12
            output = batch.apply_multiplicative_noise(point.to(dtype), plan)
            assert torch.all(output == (4 if dtype == torch.uint8 else 0.375))


@pytest.mark.parametrize("device", DEVICES)
def test_interleaved_modes(device: str) -> None:
    rng, replay = _generator(device), _generator(device)
    fresh = [_generator(device) for _ in MODES]
    interleaved = [_draw(mode, rng) for mode in MODES]
    for other, mode, actual in zip(fresh, MODES, interleaved, strict=True):
        assert torch.equal(_field(actual), _field(_draw(mode, replay)))
        assert torch.equal(_field(_draw(mode, other)), _field(_draw(mode, _generator(device))))
    assert torch.equal(rng.get_state(), replay.get_state())
    rgb, image, channel = interleaved
    assert isinstance(image, batch.MultiplicativeNoisePlan) and isinstance(channel, batch.MultiplicativeNoisePlan)
    assert not torch.equal(image.multipliers, channel.multipliers[:, 0])
    with pytest.raises(TypeError):
        _apply("rgb", torch.zeros(9, 3, 1, 1, device=device), channel)
    with pytest.raises(TypeError):
        _apply("image", torch.zeros(9, 3, 1, 1, device=device), rgb)
