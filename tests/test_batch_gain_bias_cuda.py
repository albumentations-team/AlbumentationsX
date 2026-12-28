"""CUDA contracts for the batch RGB shift and multiplicative noise paths."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, TypeVar
from unittest.mock import patch

import pytest
import torch

from albumentations import batch
from albumentations.batch import gain_bias

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    _Plan = batch.RGBShiftPlan | batch.MultiplicativeNoisePlan
    _Apply = Callable[[torch.Tensor, Any], torch.Tensor]
    _Peaks = dict[str, int | None]

_Result = TypeVar("_Result")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
MODES = ("rgb", "image", "channel")
DTYPES = (torch.uint8, torch.float16, torch.float32)


def _case(
    mode: str, dtype: torch.dtype, shape: tuple[int, int, int, int] = (4, 3, 257, 259)
) -> tuple[_Apply, torch.Tensor, _Plan]:
    size, channels, height, width = shape
    values = torch.arange(size * channels * height * width, device="cuda", dtype=torch.int32).byte().reshape(shape)
    if dtype != torch.uint8:
        values = values.float().div_(255).to(dtype)
    if mode == "rgb":
        control = torch.tensor(
            [[-1.5 / 255, 0.25, -0.5], [1.0, -1.0, 0.0], [0.5, -0.25, 0.25], [0.0, 0.0, 0.0]], device="cuda"
        )
        plan = batch.RGBShiftPlan(control.repeat((size + 3) // 4, 1)[:size])
        return batch.apply_rgb_shift, values, plan
    field_shape = (size,) if mode == "image" else (size, channels)
    gains = torch.arange(1, 1 + size * (channels if mode == "channel" else 1), device="cuda").float().view(field_shape)
    return batch.apply_multiplicative_noise, values, batch.MultiplicativeNoisePlan(gains.remainder_(7).mul_(0.5))


def _expected(images: torch.Tensor, plan: _Plan) -> torch.Tensor:
    byte = images.dtype == torch.uint8
    if isinstance(plan, batch.RGBShiftPlan):
        offsets = (plan.shifts * 255).trunc() if byte else plan.shifts
        result = images.float() + offsets[:, :, None, None]
    else:
        result = images.float() * plan.multipliers.view(len(images), -1, 1, 1)
    return result.clamp_(0, 255 if byte else 1).to(images.dtype)


def _read_stats() -> dict[tuple[str, str], int | None]:
    stats = torch.cuda.memory_stats()
    # Nonempty CUDA fixtures stay live through release and calibration, so zero means unavailable.
    return {
        (name, measure): stats.get(f"{name}_bytes.all.{measure}") or None
        for name in ("requested", "allocated")
        for measure in ("current", "peak")
    }


def _peak(operation: Callable[[], _Result]) -> tuple[_Result, _Peaks]:
    torch.cuda.synchronize()
    initial = _read_stats()
    torch.cuda.reset_peak_memory_stats()
    value = operation()
    torch.cuda.synchronize()
    after = _read_stats()
    delta: _Peaks = {}
    for name in ("requested", "allocated"):
        current, peak = initial[name, "current"], after[name, "peak"]
        delta[name] = peak - current if current is not None and peak is not None and peak > current else None
    return value, delta


def _check_twice(call: _Apply, images: torch.Tensor, plan: _Plan, expected: torch.Tensor) -> _Peaks:
    # Discard tensors held by unrelated mock/traceback cycles before sampling the baseline.
    gc.collect()
    torch.cuda.synchronize()
    state = torch.cuda.get_rng_state()
    initial = _read_stats()
    first, peaks = _peak(lambda: call(images, plan))
    debug_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        second = call(images, plan)
    finally:
        torch.cuda.set_sync_debug_mode(debug_mode)
    assert torch.equal(first, expected)
    first.zero_()
    assert torch.equal(second, expected), "second output"
    assert torch.equal(torch.cuda.get_rng_state(), state)
    del first, second
    torch.cuda.synchronize()
    restored = _read_stats()
    for name in peaks:
        before, after = initial[name, "current"], restored[name, "current"]
        if before is None or after is None:
            peaks[name] = None
        else:
            assert after == before, f"{name} live bytes changed after release"
    return peaks


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [4, 16])
@pytest.mark.parametrize(("side", "transpose"), [(128, False), (512, False), (512, True)])
def test_cuda_peak_and_replay(mode: str, dtype: torch.dtype, size: int, side: int, transpose: bool) -> None:
    call, images, plan = _case(mode, dtype, (size, 3, side, side))
    if transpose:
        images = images.transpose(2, 3)
    _check_peak_and_replay(call, images, plan)


def _check_peak_and_replay(call: _Apply, images: torch.Tensor, plan: _Plan) -> None:
    expected = _expected(images, plan)
    before = images.clone()
    assert torch.equal(call(images, plan), expected)
    with patch.object(gain_bias, "_portable", wraps=gain_bias._portable) as portable:
        peaks = _check_twice(call, images, plan, expected)
    assert portable.call_count == 2, "portable route"
    assert torch.equal(images, before)
    single, calibration = _peak(lambda: torch.empty_like(images))
    del single
    double, control = _peak(lambda: (torch.empty_like(images), torch.empty_like(images)))
    del double
    budget = 8 * images[0].numel() + 64 * images.size(0) * images.size(1) + 4096
    compared = False
    for name, measured in peaks.items():
        single_bytes, double_bytes = calibration[name], control[name]
        if measured is None or single_bytes is None or double_bytes is None:
            continue
        if name == "requested" and torch.cuda.get_allocator_backend() == "native":
            assert single_bytes == images.nbytes
        assert double_bytes > single_bytes >= images.nbytes
        assert single_bytes <= measured <= single_bytes + budget, f"{name} peak outside portable budget"
        compared = True
    if not compared:
        pytest.skip("No usable peak counters. Both calls, routing and replay verified.")


@pytest.mark.parametrize(
    "stats",
    [
        {},
        {"allocated_bytes.all.peak": 1024},
        {"allocated_bytes.all.current": 10},
        {"allocated_bytes.all.current": 0, "allocated_bytes.all.peak": 0},
    ],
)
def test_missing_peak_counters_still_check_second_result(
    monkeypatch: pytest.MonkeyPatch, stats: dict[str, int]
) -> None:
    call, images, plan = _case("rgb", torch.float16, (4, 3, 128, 128))
    expected = _expected(images, plan)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *args, **kwargs: stats)
    with pytest.raises(pytest.skip.Exception, match="No usable peak counters"):
        _check_peak_and_replay(call, images, plan)
    # A premature measurement skip must fail these negative controls, even on async allocators.
    monkeypatch.setattr(pytest, "skip", pytest.fail)
    attempts = 0

    def corrupt(values: torch.Tensor, parameters: _Plan) -> torch.Tensor:
        nonlocal attempts
        result = call(values, parameters)
        attempts += 1
        # One warmup precedes the two measured replay checks.
        return result.zero_() if attempts == 3 else result

    with pytest.raises(AssertionError, match="second output"):
        _check_peak_and_replay(corrupt, images, plan)
    assert attempts == 3
    with pytest.raises(AssertionError, match="portable route"):
        _check_peak_and_replay(lambda *_: expected.clone(), images, plan)


# Each entry is a separate memory_stats() call. Only the indicated reading contributes to that step.
_PEAK_SAMPLES = {
    "baseline": ("current", 0),
    "operation_start": ("current", 0),
    "operation_peak": ("peak", 1),
    "release": ("current", 0),
    "single_start": ("current", 0),
    "single_peak": ("peak", 1),
    "double_start": ("current", 0),
    "double_peak": ("peak", 2),
}


def _mock_peak_counters(
    monkeypatch: pytest.MonkeyPatch, metrics: tuple[str, ...], output_bytes: int
) -> dict[str, dict[str, int]]:
    readings = {
        phase: {f"{name}_bytes.all.{measure}": 1024 + count * output_bytes for name in metrics}
        for phase, (measure, count) in _PEAK_SAMPLES.items()
    }
    samples = iter(readings.values())
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: next(samples))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    return readings


@pytest.mark.parametrize("metric", ["requested", "allocated"])
@pytest.mark.parametrize("phase", _PEAK_SAMPLES)
@pytest.mark.parametrize("zero", [False, True], ids=["absent", "zero"])
@pytest.mark.parametrize("alternative", [False, True])
def test_missing_peak_counters_require_matching_calibration(
    metric: str, phase: str, zero: bool, alternative: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    call, images, plan = _case("rgb", torch.float16, (4, 3, 4, 4))
    metrics = ("requested", "allocated") if alternative else (metric,)
    readings = _mock_peak_counters(monkeypatch, metrics, images.nbytes)
    measure, _ = _PEAK_SAMPLES[phase]
    key = f"{metric}_bytes.all.{measure}"
    if zero:
        readings[phase][key] = 0
    else:
        del readings[phase][key]

    if alternative:
        monkeypatch.setattr(pytest, "skip", pytest.fail)
        _check_peak_and_replay(call, images, plan)
    else:
        with pytest.raises(pytest.skip.Exception, match="No usable peak counters"):
            _check_peak_and_replay(call, images, plan)


@pytest.mark.parametrize("metric", ["requested", "allocated"])
@pytest.mark.parametrize("alternative", [False, True])
def test_missing_peak_counters_detect_release_drift(
    metric: str, alternative: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    call, images, plan = _case("rgb", torch.float16, (4, 3, 4, 4))
    metrics = ("requested", "allocated") if alternative else (metric,)
    readings = _mock_peak_counters(monkeypatch, metrics, images.nbytes)
    readings["release"][f"{metric}_bytes.all.current"] += 1
    monkeypatch.setattr(pytest, "skip", pytest.fail)
    with pytest.raises(AssertionError, match="live bytes"):
        _check_peak_and_replay(call, images, plan)


@pytest.mark.parametrize(("missing", "valid"), [("requested", "allocated"), ("allocated", "requested")])
def test_missing_peak_counters_still_enforce_other_budget(
    missing: str, valid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    call, images, plan = _case("rgb", torch.float16, (4, 3, 4, 4))
    readings = _mock_peak_counters(monkeypatch, (missing, valid), images.nbytes)
    readings["release"][f"{missing}_bytes.all.current"] = 0
    readings["operation_peak"][f"{valid}_bytes.all.peak"] += 1 << 20
    monkeypatch.setattr(pytest, "skip", pytest.fail)
    with pytest.raises(AssertionError, match=f"{valid} peak"):
        _check_peak_and_replay(call, images, plan)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_offset_tail_and_stream(mode: str, dtype: torch.dtype) -> None:
    call, images, plan = _case(mode, dtype)
    backing = torch.empty(images.numel() + 1, device="cuda", dtype=dtype)
    offset = backing[1:].view_as(images)
    control = plan.shifts if isinstance(plan, batch.RGBShiftPlan) else plan.multipliers
    storage = torch.empty(control.numel() + 1, device="cuda")
    shifted = storage[1:].view_as(control)
    shifted.copy_(control)
    plan = type(plan)(shifted)
    expected = _expected(images, plan)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        offset.copy_(images)
        first = call(offset, plan)
        second = call(offset, plan)
        ready = stream.record_event()
    torch.cuda.current_stream().wait_event(ready)
    for result in (first, second):
        assert torch.equal(result, expected)
    assert torch.equal(offset, images)
    assert torch.equal(shifted, control)


@pytest.mark.parametrize("mode", MODES)
def test_cuda_logical_contiguous_views(mode: str) -> None:
    call, images, plan = _case(mode, torch.float16)
    field = plan.shifts if isinstance(plan, batch.RGBShiftPlan) else plan.multipliers
    expected = _expected(images, plan)
    with patch.object(gain_bias, "_portable", wraps=gain_bias._portable) as portable:
        assert torch.equal(call(torch._neg_view(-images), plan), expected)
        assert torch.equal(call(images, type(plan)(torch._neg_view(-field))), expected)
        assert portable.call_count == 2
