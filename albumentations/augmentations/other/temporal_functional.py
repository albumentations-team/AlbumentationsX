"""Frame selection for temporal image and mask sequences."""

from collections.abc import Sequence
from typing import TypeVar, cast

import numpy as np
import torch

__all__ = ["uniform_temporal_subsample"]


ArrayType = TypeVar("ArrayType", bound=np.ndarray | torch.Tensor)


def uniform_temporal_subsample(
    frames: ArrayType,
    frame_indices: Sequence[int] | np.ndarray,
) -> ArrayType:
    """Select frames along the leading axis without changing their spatial layout."""
    if isinstance(frames, torch.Tensor):
        indices = torch.as_tensor(frame_indices, dtype=torch.long, device=frames.device)
        return cast("ArrayType", torch.index_select(frames, 0, indices))
    return cast("ArrayType", frames[np.asarray(frame_indices, dtype=np.intp)])


def _select_annotation_rows_direct(
    frame_ids: np.ndarray,
    frame_indices: Sequence[int] | np.ndarray,
    instance_ids: np.ndarray | None,
    instance_frame_ids: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    # The empty seeds let an empty video, which selects no frame, concatenate to empty index arrays.
    rows = [np.empty(0, dtype=np.intp)]
    frames = [np.empty(0, dtype=np.intp)]
    instances = [np.empty(0, dtype=np.intp)]
    offset = 0
    for new_frame, old_frame in enumerate(frame_indices):
        selected = np.flatnonzero(frame_ids == old_frame)
        rows.append(selected)
        frames.append(np.full(len(selected), new_frame, dtype=np.intp))
        if instance_ids is not None:
            parents = np.flatnonzero(instance_frame_ids == old_frame)
            instances.append(np.searchsorted(parents, instance_ids[selected]) + offset)
            offset += len(parents)
    return (
        np.concatenate(rows),
        np.concatenate(frames),
        np.concatenate(instances) if instance_ids is not None else None,
    )


def _rebase_selected_instances(
    rows: np.ndarray,
    counts: np.ndarray,
    frame_indices: Sequence[int] | np.ndarray,
    instance_ids: np.ndarray,
    instance_frame_ids: np.ndarray,
) -> np.ndarray:
    p_order = np.argsort(instance_frame_ids, kind="stable")
    sorted_pfids = instance_frame_ids[p_order]
    n_parents = len(sorted_pfids)
    local_rank = np.empty(n_parents, dtype=np.intp)
    if n_parents > 0:
        breaks = np.flatnonzero(sorted_pfids[1:] != sorted_pfids[:-1]) + 1
        group_starts = np.concatenate(([0], breaks))
        group_ends = np.concatenate((breaks, [n_parents]))
        local_rank_sorted = np.arange(n_parents, dtype=np.intp) - np.repeat(group_starts, group_ends - group_starts)
        local_rank[p_order] = local_rank_sorted

    p_arr = np.asarray(frame_indices, dtype=sorted_pfids.dtype)
    p_starts = np.searchsorted(sorted_pfids, p_arr, side="left")
    p_ends = np.searchsorted(sorted_pfids, p_arr, side="right")
    p_counts = p_ends - p_starts
    offsets = np.empty(len(frame_indices), dtype=np.intp)
    offsets[0] = 0
    if len(frame_indices) > 1:
        np.cumsum(p_counts[:-1], out=offsets[1:])
    return local_rank[instance_ids[rows]] + np.repeat(offsets, counts)


def select_annotation_rows(
    frame_ids: np.ndarray,
    frame_indices: Sequence[int] | np.ndarray,
    instance_ids: np.ndarray | None = None,
    instance_frame_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    k = len(frame_indices)
    n_rows = len(frame_ids)
    if k == 0 or n_rows == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, (np.empty(0, dtype=np.intp) if instance_ids is not None else None)

    # Direct scans beat O(N log N) sorting when few frames are selected relative to row count.
    if k <= 4 or (n_rows > 512 and k < 16) or (n_rows > 2048 and k < 64):
        return _select_annotation_rows_direct(frame_ids, frame_indices, instance_ids, instance_frame_ids)

    order = np.argsort(frame_ids, kind="stable")
    sorted_fids = frame_ids[order]
    frame_arr = np.asarray(frame_indices, dtype=sorted_fids.dtype)
    starts = np.searchsorted(sorted_fids, frame_arr, side="left")
    ends = np.searchsorted(sorted_fids, frame_arr, side="right")
    counts = ends - starts
    total = int(counts.sum())
    if total == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, (np.empty(0, dtype=np.intp) if instance_ids is not None else None)

    rows = np.empty(total, dtype=np.intp)
    pos = 0
    for start, end, count in zip(starts, ends, counts, strict=True):
        if count:
            rows[pos : pos + count] = order[start:end]
            pos += count
    frames = np.repeat(np.arange(k, dtype=np.intp), counts)

    if instance_ids is None or instance_frame_ids is None:
        return rows, frames, None

    instances = _rebase_selected_instances(rows, counts, frame_indices, instance_ids, instance_frame_ids)
    return rows, frames, instances
