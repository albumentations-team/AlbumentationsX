"""Independent CPU oracles and tensor contracts for per-sample RGB offsets and gains."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from torch.autograd import forward_ad

import albumentations as A
from albumentations import batch
from tests.helpers.tensor_memory import measure_peak_tensor_bytes

if TYPE_CHECKING:
    from pathlib import Path

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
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


def _draw(mode, generator, **changes):
    kwargs = dict(batch_size=9, generator=generator, device=generator.device, p=0.5)
    if mode == "rgb":
        return batch.sample_rgb_shift(**(kwargs | changes))
    kwargs.update(channels=3, per_channel=mode == "channel")
    return batch.sample_multiplicative_noise(**(kwargs | changes))


def _field(plan):
    return plan.shifts if isinstance(plan, batch.RGBShiftPlan) else plan.multipliers


def _plan(mode, control):
    return batch.RGBShiftPlan(control) if mode == "rgb" else batch.MultiplicativeNoisePlan(control)


def _apply(mode, values, plan):
    if mode == "rgb":
        return batch.apply_rgb_shift(values, plan)
    return batch.apply_multiplicative_noise(values, plan)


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
    invalid = [
        ({"batch_size": True}, ValueError),
        ({"batch_size": 0}, ValueError),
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
                ({"channels": False}, ValueError),
                ({"channels": 0}, ValueError),
                ({"per_channel": 1}, TypeError),
                ({"multiplier_range": (-1, 1)}, ValueError),
            ]
        )
    for changes, exception in invalid:
        with pytest.raises(exception):
            _draw(mode, rng, **changes)
        assert torch.equal(rng.get_state(), reference.get_state())
    if mode == "rgb":
        with pytest.raises(TypeError):
            batch.sample_rgb_shift(batch_size=1, device=device, generator=None)
    else:
        with pytest.raises(TypeError):
            batch.sample_multiplicative_noise(batch_size=1, channels=3, device=device, generator=None)
    assert torch.equal(_field(_draw(mode, rng)), _field(_draw(mode, reference)))
    assert torch.equal(rng.get_state(), reference.get_state())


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
    for values, invalid in [(images, None), (images, _plan(mode, None)), (None, plan)]:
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
def test_training_and_duals(mode, device, dtype, source, identity):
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
            assert torch.equal(weight.grad, output.float())
    assert images.grad is None and controls.grad is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_logical_views_and_ownership(mode, device, dtype):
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", [4, 16])
@pytest.mark.parametrize("side", [128, 512])
@pytest.mark.parametrize("dtype", DTYPES)
def test_cpu_peak(mode: str, size: int, side: int, dtype: torch.dtype, tmp_path: Path) -> None:
    values = torch.full((size, 3, side, side), 64 if dtype == torch.uint8 else 0.25, dtype=dtype)
    plan = _plan(mode, torch.full((size,) if mode == "image" else (size, 3), 0.25 if mode == "rgb" else 2.0))
    for view in (values, values.transpose(2, 3)):
        result, peak = measure_peak_tensor_bytes(lambda view=view: _apply(mode, view, plan), tmp_path / "trace.json")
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
    reference = torch.stack(
        [
            torch.cat(
                [
                    _cpu(A.MultiplicativeNoise(multiplier=(gain, gain), p=1), source[i : i + 1])
                    for i, gain in enumerate(row)
                ]
            )
            for row in rows.tolist()
        ]
    )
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
    assert not torch.equal(interleaved[1].multipliers, interleaved[2].multipliers[:, 0])
    with pytest.raises(TypeError):
        batch.apply_rgb_shift(torch.zeros(9, 3, 1, 1, device=device), interleaved[2])
    with pytest.raises(TypeError):
        batch.apply_multiplicative_noise(torch.zeros(9, 3, 1, 1, device=device), interleaved[0])
