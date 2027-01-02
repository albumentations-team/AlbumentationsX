"""Tensor allocator measurements, excluding inputs created before profiling."""

from __future__ import annotations

import gc
import json
from typing import TYPE_CHECKING, Any, TypeVar
from unittest.mock import patch

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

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
    # Reclaim tensors held by reference cycles from earlier tests before taking the live-byte baseline.
    gc.collect()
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


class _StorageTrace(TorchDispatchMode):
    """Observe CUDA storage, including ephemeral casts that fit under an aggregate peak."""

    def __init__(self, inputs: tuple[torch.Tensor, ...]) -> None:
        super().__init__()
        self.inputs = {value.untyped_storage().data_ptr() for value in inputs}
        self.live: dict[int, tuple[StorageWeakRef, int]] = {}
        self.events: list[tuple[int, int]] = []

    def release(self) -> None:
        for address, (ref, slot) in list(self.live.items()):
            if ref.expired():
                self.events.append((slot, 0))
                del self.live[address]

    def __torch_dispatch__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        self.release()
        result = func(*args, **(kwargs or {}))
        for value in tree_leaves(result):
            if isinstance(value, torch.Tensor) and value.is_cuda:
                storage = value.untyped_storage()
                address = storage.data_ptr()
                if address and address not in self.inputs and address not in self.live:
                    slot = len(self.events)
                    self.live[address] = (StorageWeakRef(storage), slot)
                    self.events.append((slot, storage.nbytes()))
        return result


def volume_cuda_allocations(
    operation: Callable[[], torch.Tensor],
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    owner: Any,
    method: str,
    native: bool,
) -> list[tuple[int, int]]:
    """Trace the selected implementation after dispatch so tracing cannot disable native kernels."""
    trace = _StorageTrace(inputs)
    selected = getattr(owner, method)

    def capture(*args: Any, **kwargs: Any) -> torch.Tensor:
        with trace:
            return selected(*args, **kwargs)

    with patch.object(owner, method, capture):
        result = operation()
    trace.release()
    assert set(trace.live) == {result.untyped_storage().data_ptr()}
    values = inputs[0]
    sizes = [size for _, size in trace.events if size]
    assert result.nbytes == values.nbytes and values.nbytes in sizes
    batch, channels, depth = values.shape[:3]
    if values.dtype == torch.float16:
        assert max(sizes) < 4 * values.numel(), "widened the entire half batch"
    capacity = min(1048576, (values.numel() + 1) // 2)
    limit = values.nbytes + 65536 + 128 * batch * channels * depth + (0 if native else 4 * capacity)
    live: dict[int, int] = {}
    for slot, size in trace.events:
        if size:
            live[slot] = size
            assert sum(live.values()) <= limit, "workspace peak"
        else:
            del live[slot]
    assert list(live.values()) == [values.nbytes]
    if native:
        assert 64 * batch * channels * depth in sizes and 4 * batch * depth in sizes
    elif values.dtype == torch.float16:
        scratch = 4 * (capacity // 2 if values.is_neg() else capacity)
        assert scratch in sizes
        if values.is_neg():
            # These fixtures fit whole channels and planes. Signed copies can only overlap one tile.
            slice_size = values[0, :, 0].nbytes
            assert min(scratch // 2 // slice_size, depth) * slice_size in sizes
    else:
        assert sizes.count(values.nbytes) == 1
    del result
    assert all(ref.expired() for ref, _ in trace.live.values())
    return trace.events


def replay_cuda_allocations(events: list[tuple[int, int]], device: torch.device) -> torch.Tensor:
    """Reproduce the recorded allocation order and release points for allocator rounding."""
    live: dict[int, torch.Tensor] = {}
    for slot, size in events:
        if size:
            live[slot] = torch.empty(size, dtype=torch.uint8, device=device)
        else:
            del live[slot]
    (destination,) = live.values()
    return destination
