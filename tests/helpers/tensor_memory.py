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


def _cuda_budget(source: torch.Tensor, metric: str) -> tuple[int, int] | None:
    device = source.device
    stats = torch.cuda.memory_stats(device)
    initial = stats.get(f"{metric}.current")
    if initial is None or f"{metric}.peak" not in stats:
        return None
    if metric == "requested_bytes.all":
        return (initial, source.nbytes) if initial else None

    # cudaMallocAsync reports zero requested bytes. Measure rounding on one equivalent allocation.
    torch.cuda.reset_peak_memory_stats(device)
    probe = source.new_empty(source.shape)
    torch.cuda.synchronize(device)
    peak = torch.cuda.memory_stats(device).get(f"{metric}.peak")
    del probe
    torch.cuda.synchronize(device)
    return (initial, peak - initial) if peak is not None and peak != initial else None


def assert_cuda_output_only(
    operation: Callable[[], torch.Tensor], source: torch.Tensor, expected: torch.Tensor
) -> bool:
    """Always check result, ownership and sync. Return whether the peak and release could also be checked."""
    device = source.device
    torch.cuda.synchronize(device)
    metric = "requested_bytes.all" if torch.cuda.get_allocator_backend() == "native" else "allocated_bytes.all"
    limits = _cuda_budget(source, metric)
    if limits is not None:
        torch.cuda.reset_peak_memory_stats(device)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        result = operation()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize(device)
    peak = torch.cuda.memory_stats(device).get(f"{metric}.peak") if limits is not None else None
    assert result.dtype == source.dtype and result.device == device
    assert result.data_ptr() != source.data_ptr()
    assert torch.equal(result, expected)
    del result
    torch.cuda.synchronize(device)
    if limits is None or peak is None:
        return False
    initial, budget = limits
    measured = peak - initial
    assert budget >= source.nbytes
    assert measured == budget, f"{metric} peak grew by {measured} bytes, expected {budget}"
    current = torch.cuda.memory_stats(device).get(f"{metric}.current")
    if current is None:
        return False
    assert current == initial
    return True


def report_cuda_peak(subtests: pytest.Subtests, *, measured: bool) -> None:
    """Limit a missing-counter skip to the memory check."""
    if not measured:
        with subtests.test("CUDA allocation peak"):
            pytest.skip("CUDA allocator does not expose allocation statistics")
