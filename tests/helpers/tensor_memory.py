"""Tensor allocator measurements, excluding inputs created before profiling."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, TypeVar

import pytest
import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


_Result = TypeVar("_Result")


def measure_peak_tensor_bytes(operation: Callable[[], _Result], path: Path) -> tuple[_Result, int]:
    """Return the result and peak live bytes added during the operation."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        result = operation()
    profile.export_chrome_trace(str(path))
    trace = json.loads(path.read_text())
    events = sorted(
        (event for event in trace["traceEvents"] if event.get("name") == "[memory]"),
        key=lambda event: event["ts"],
    )
    live = peak = 0
    for event in events:
        live += int(event["args"]["Bytes"])
        peak = max(peak, live)
    return result, peak


_REQUESTED = "requested_bytes.all"
_ALLOCATED = "allocated_bytes.all"


def _cuda_peak_deltas(
    operation: Callable[[], torch.Tensor], source: torch.Tensor, expected: torch.Tensor | None = None
) -> dict[str, int]:
    device = source.device
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_stats(device)
    if any(before.get(f"{metric}.current") for metric in (_REQUESTED, _ALLOCATED)):
        torch.cuda.reset_peak_memory_stats(device)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        result = operation()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize(device)
    held = torch.cuda.memory_stats(device)
    if expected is not None:
        assert result.dtype == source.dtype and result.device == device
        assert result.data_ptr() != source.data_ptr()
        assert torch.equal(result, expected)
    del result
    torch.cuda.synchronize(device)
    after = torch.cuda.memory_stats(device)
    deltas = {}
    for metric in (_REQUESTED, _ALLOCATED):
        initial = before.get(f"{metric}.current", 0)
        released = after.get(f"{metric}.current", 0)
        # The source is live throughout. Zero counters are unavailable on some allocators.
        if initial and released:
            assert released == initial, f"{metric} live bytes changed from {initial} to {released}"
            peak = held.get(f"{metric}.peak", 0)
            if peak > initial:
                deltas[metric] = peak - initial
    return deltas


def assert_cuda_output_only(
    operation: Callable[[], torch.Tensor], source: torch.Tensor, expected: torch.Tensor
) -> bool:
    """Always check result, ownership and sync. Return whether the peak and release could also be checked."""
    # Calibrate allocator rounding before the call in case requested bytes disappear during it.
    calibration = _cuda_peak_deltas(lambda: source.new_empty(source.shape), source)
    measured = _cuda_peak_deltas(operation, source, expected)
    if _REQUESTED in measured:
        metric, budget = _REQUESTED, source.nbytes
    elif _ALLOCATED in measured and _ALLOCATED in calibration:
        metric, budget = _ALLOCATED, calibration[_ALLOCATED]
    else:
        return False
    assert budget >= source.nbytes
    assert measured[metric] == budget, f"{metric} peak grew by {measured[metric]} bytes, expected {budget}"
    return True


def report_cuda_peak(subtests: pytest.Subtests, *, measured: bool) -> None:
    """Limit a missing-counter skip to the memory check."""
    if not measured:
        with subtests.test("CUDA allocation peak"):
            pytest.skip("CUDA allocator does not expose allocation statistics")
