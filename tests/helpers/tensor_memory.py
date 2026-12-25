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


def assert_cuda_output_only(
    operation: Callable[[], torch.Tensor], source: torch.Tensor, expected: torch.Tensor
) -> None:
    """Check a same-size CUDA result, its allocation peak and release without counting the comparison."""
    device = source.device
    torch.cuda.synchronize(device)
    native = torch.cuda.get_allocator_backend() == "native"
    metric = "requested_bytes.all" if native else "allocated_bytes.all"
    current = f"{metric}.current"
    peak = f"{metric}.peak"
    initial = torch.cuda.memory_stats(device)[current]
    budget = source.nbytes
    if not native:
        # cudaMallocAsync reports zero requested bytes. Measure rounding on one equivalent allocation.
        torch.cuda.reset_peak_memory_stats(device)
        probe = source.new_empty(source.shape)
        torch.cuda.synchronize(device)
        budget = torch.cuda.memory_stats(device)[peak] - initial
        del probe
        torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        result = operation()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize(device)
    measured = torch.cuda.memory_stats(device)[peak] - initial
    assert result.dtype == source.dtype and result.device == device
    assert result.data_ptr() != source.data_ptr()
    assert torch.equal(result, expected)
    del result
    torch.cuda.synchronize(device)
    if budget == 0:
        pytest.skip("CUDA allocator does not expose allocation statistics")
    assert budget >= source.nbytes
    assert measured == budget, f"{metric} peak grew by {measured} bytes, expected {budget}"
    assert torch.cuda.memory_stats(device)[current] == initial
