"""Run the annotation code of the mixing transforms once per bound frame (#1324).

With `frame_binding`, `Compose` flattens the annotations of all frames. Donors and their placement are sampled once;
each frame then goes through the single-image annotation code with its own rows.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from albumentations.core.binding import FrameBinding, TargetResult
from albumentations.core.invocation import get_current_invocation
from albumentations.core.transform_params import TargetParams, TargetSet, requirements_for_views
from albumentations.core.type_definitions import StackedMasks4D


@dataclass(frozen=True, slots=True)
class BoundFrames:
    """View the flattened annotations of one Compose call frame by frame."""

    state: FrameBinding
    count: int
    semantic: Mapping[str, str]
    """Data names holding one semantic mask per frame, mapped to their name in a single-image call."""

    def present(self, name: str, frame: int) -> bool:
        """Tell whether this frame was given the target; mask collections and instances cover every frame."""
        if not self.state.frames or self.state.instance_frames is not None:
            return True
        return name in self.state.frames[self.state.sources[frame]]

    def single_image_data(self, data: dict[str, Any]) -> dict[str, Any]:
        """Return `data` with each per-frame semantic mask stack replaced by its first plane, to check donors."""
        result = dict(data)
        for name, single in self.semantic.items():
            stack = result.pop(name)
            result[single] = stack[0] if len(stack) else np.zeros(stack.shape[1:], stack.dtype)
        return result

    def semantic_row(self, name: str, frame: int) -> int | None:
        """Return the row of this frame's semantic mask in the flattened `name` stack."""
        rows = np.flatnonzero(self.state.rows[name].frame_ids == frame)
        return int(rows[0]) if len(rows) else None

    def coordinates(self, values: np.ndarray, name: str, frame: int) -> np.ndarray:
        """Return this frame's rows as a single-image call holds them: no frame column and local instance IDs."""
        if not len(values):
            return values  # an empty result may not keep the frame and label columns
        column = self.state.frame_columns[name]
        rows = np.delete(values[values[:, column] == frame], column, axis=1)
        if self.state.instance_frames is not None and len(rows):
            rows[:, -1] -= np.searchsorted(self.state.instance_frames, frame)
        return rows

    def view(self, data: Mapping[str, Any], frame: int) -> dict[str, Any]:
        """Return the annotation targets of one frame, keyed as in a single-image call."""
        result: dict[str, Any] = {}
        for name in self.state.frame_columns:
            if name in data and self.present(name, frame):
                result[name] = self.coordinates(data[name], name, frame)
        for name, rows in self.state.rows.items():
            if name not in data or not self.present(name, frame):
                continue
            if (single := self.semantic.get(name)) is None:
                result[name] = data[name][rows.frame_ids == frame]
            elif (row := self.semantic_row(name, frame)) is not None:
                result[single] = data[name][row]
        return result


def bound_frames(data: Mapping[str, Any], additional_targets: Mapping[str, str]) -> BoundFrames | None:
    """Return the per-frame view of this call, or None when no annotation is bound to frames."""
    invocation = get_current_invocation()
    state = None if invocation is None else invocation.frame_state
    if state is None or not any(name in data for name in (*state.rows, *state.frame_columns)):
        return None
    # `frame_binding=["images", "masks"]` flattens no frames: every mask collection is semantic.
    semantic = {
        name: "mask" if name == "masks" and not state.frames else name
        for name in state.rows
        if name in data and (not state.frames or additional_targets.get(name, name) == "mask")
    }
    return BoundFrames(state, len(data["images"]), semantic)


def mask_target_params(targets: TargetSet, bound: BoundFrames | None) -> tuple[TargetParams, ...]:
    """Name the semantic mask each `masks` handler call holds, or None for a stack of instance masks."""
    semantic = {} if bound is None else bound.semantic
    return tuple(
        TargetParams(
            targets=(view.name,),
            params={"semantic_mask": semantic.get(view.name)},
            requirements=requirements_for_views((view,), shape=True, dtype=True),
        )
        for view in targets.by_canonical_type("masks")
    )


def join_coordinates(
    values: np.ndarray,
    frame_id_column: int,
    instance_frame_ids: np.ndarray | None,
    frame_params: list[dict[str, Any]],
    apply: Callable[..., np.ndarray],
) -> np.ndarray:
    """Apply a single-image coordinate handler to each frame and restore the frame column."""
    owners = values[:, frame_id_column]
    results = []
    for frame, own in enumerate(frame_params):
        rows = np.delete(values[owners == frame], frame_id_column, axis=1)
        if instance_frame_ids is not None and len(rows):
            rows[:, -1] -= np.searchsorted(instance_frame_ids, frame)
        result = apply(rows, **own)
        result = np.insert(result, result.shape[1] + frame_id_column + 1, frame, axis=1)
        if instance_frame_ids is not None:
            result[:, -1] += own["instance_offset"]
        results.append(result)
    # An empty frame may lack the label columns that donor rows bring, so only rows are joined.
    filled = [result for result in results if len(result)]
    return np.concatenate(filled) if filled else values[:0]


def join_instance_masks(
    masks: StackedMasks4D,
    frame_ids: np.ndarray,
    instance_ids: np.ndarray | None,
    frame_params: list[dict[str, Any]],
    apply: Callable[..., StackedMasks4D],
) -> StackedMasks4D | TargetResult[StackedMasks4D]:
    """Apply a single-image instance-mask handler to each frame and record which frame owns each output row."""
    if not frame_params:
        return masks
    stacks = [apply(masks[frame_ids == frame], **own) for frame, own in enumerate(frame_params)]
    owners = np.repeat(np.arange(len(stacks)), [len(stack) for stack in stacks])
    return TargetResult(
        StackedMasks4D(np.concatenate(stacks)),
        owners,
        None if instance_ids is None else np.arange(len(owners)),
    )
