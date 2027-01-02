"""Tensor allocator measurements, excluding inputs created before profiling."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, TypeVar
from unittest.mock import patch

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
