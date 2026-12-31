"""Instance binding for annotations copied by tiled border modes."""

from __future__ import annotations

from abc import ABC
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from typing import Any, cast

import cv2
import numpy as np

from albumentations.core.invocation import InvocationContext, TransformInvocationState, get_current_invocation
from albumentations.core.transforms_interface import DualTransform
from albumentations.core.type_definitions import TILED_BORDER_MODES, StackedMasks4D

from ._functional_shared import border_tile_offsets

_TILE_EDGE_TOLERANCE = 1e-6


def bbox_copy_id_stride() -> int:
    """Return the number of bound instances while a transform copies their boxes at its border, otherwise 0."""
    invocation = get_current_invocation()
    return 0 if invocation is None else invocation.copy_id_strides[0]


def keypoint_copy_id_stride() -> int:
    """Return the stride of `bbox_copy_id_stride` when keypoints are bound too, otherwise 0."""
    invocation = get_current_invocation()
    return 0 if invocation is None else invocation.copy_id_strides[1]


@contextmanager
def _free_padding_keypoints(invocation: InvocationContext) -> Generator[None]:
    """Keep box IDs active and restore the enclosing binding even when a handler raises."""
    saved = invocation.copy_id_strides
    invocation.copy_id_strides = saved[0], 0
    try:
        yield
    finally:
        invocation.copy_id_strides = saved


class _PaddingKeypointAlias:
    """Call the registered padding handler with a free keypoint stride, even beside bound boxes."""

    def __init__(self, owner: BorderCopyInstances, handler: Callable[..., Any]) -> None:
        self._owner = owner
        self._handler = handler

    @property
    def __wrapped__(self) -> Callable[..., Any]:
        """Keep the bound signature for sampled parameter validation, including replay."""
        return self._handler

    @property
    def __func__(self) -> Callable[..., Any]:
        """Let the Tensor capability cache inspect the implementation without retaining the leaf."""
        return getattr(self._handler, "__func__", self._handler)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        invocation = get_current_invocation()
        if self._owner.border_mode != cv2.BORDER_REFLECT_101 or invocation is None or not invocation.copy_id_strides[1]:
            return self._handler(*args, **kwargs)

        with _free_padding_keypoints(invocation):
            return self._handler(*args, **kwargs)


class BorderCopyInstances:
    """Make every box copied by a reflect or wrap border a separate bound instance with its own mask and keypoints.

    Annotation kernels give copies negative instance IDs; Compose rebases them like any other ID. This mixin must
    precede the transform base class. Subclasses return the source-to-output pixel matrix of their geometry.
    """

    border_mode: int

    def _register_padding_keypoint_aliases(
        self,
        handlers: dict[str, Callable[..., Any]],
        additional_targets: Mapping[str, str],
    ) -> None:
        """Adapt resolved padding aliases once, including chains and remapped target names."""
        handler = handlers.get("keypoints")
        if handler is None:
            return
        # A later registration can resolve "keypoints" through an already adapted alias.
        # Only independent destinations should suppress the instance stride.
        if isinstance(handler, _PaddingKeypointAlias):
            handler = handler.__wrapped__
            handlers["keypoints"] = handler
        for name in additional_targets:
            if name != "keypoints" and handlers.get(name) is handler:
                handlers[name] = _PaddingKeypointAlias(self, handler)

    def _source_to_output(self, params: Mapping[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def _border_source_shape(self, params: Mapping[str, Any]) -> tuple[int, int]:
        """Return the (height, width) of the image whose border the mode copies; a crop before padding overrides it."""
        return cast("tuple[int, int]", tuple(params["shape"][:2]))

    def _start_border_copies(self, bboxes: Any) -> Callable[[dict[str, Any] | None, Mapping[str, Any]], None] | None:
        if bboxes is None or self.border_mode not in TILED_BORDER_MODES:
            return None
        invocation = get_current_invocation()
        policy = None if invocation is None else invocation.annotation_policy
        binding = None if policy is None else policy._instance_binding  # noqa: SLF001 - root binding policy
        if invocation is None or binding is None or "bboxes" not in binding or not len(bboxes):
            return None
        stride = len(bboxes)
        context = invocation  # a non-optional name for the closure
        outer = context.copy_id_strides  # a transform called from another's handler must not clear its strides
        context.copy_id_strides = stride, stride if "keypoints" in binding else 0

        def split(result: dict[str, Any] | None, params: Mapping[str, Any]) -> None:
            context.copy_id_strides = outer
            if result is not None:
                self._split_border_copies(result, binding, params, stride)

        return split

    def _split_border_copies(
        self,
        result: dict[str, Any],
        binding: frozenset[str],
        params: Mapping[str, Any],
        stride: int,
    ) -> None:
        """Drop copies outside the output and cut each remaining instance's mask down to its own border tile."""
        bboxes = result["bboxes"]
        ids = bboxes[:, -1].astype(np.int64)
        copies = ids < 0
        if not copies.any():
            return
        if params.get("bbox_type") != "obb":  # a rotated box's extent is not its first four columns
            keep = ~copies | ((bboxes[:, 2] > 0) & (bboxes[:, 3] > 0) & (bboxes[:, 0] < 1) & (bboxes[:, 1] < 1))
            result["bboxes"] = bboxes[keep]
            ids = ids[keep]
        codes, parents = np.divmod(np.where(ids < 0, -ids - 1, ids), stride)
        codes[ids >= 0] = 0

        key = "masks" if "masks" in binding else "mask"
        masks = result.get(key) if key in binding else None
        if masks is None:
            return
        height, width = masks.shape[1:3] if key == "masks" else masks.shape[:2]
        selectors = self._border_tile_selectors(params, (height, width), np.unique(codes))
        if key == "masks":
            split = np.empty((len(ids), *masks.shape[1:]), dtype=masks.dtype)
            for row, (parent, code) in enumerate(zip(parents, codes, strict=True)):
                np.multiply(masks[parent], selectors[code][..., None], out=split[row], casting="unsafe")
            result[key] = StackedMasks4D(split)
        else:
            split = np.empty((height, width, len(ids)), dtype=masks.dtype)
            for channel, (parent, code) in enumerate(zip(parents, codes, strict=True)):
                np.multiply(masks[..., parent], selectors[code], out=split[..., channel], casting="unsafe")
            result[key] = split

    def _border_tile_selectors(
        self,
        params: Mapping[str, Any],
        output_shape: tuple[int, int],
        codes: np.ndarray,
    ) -> dict[int, np.ndarray]:
        """Mask the output pixels of each requested border tile by mapping them back into the source image."""
        height, width = self._border_source_shape(params)
        matrix = np.eye(3)
        matrix[:2] = self._source_to_output(params)[:2]
        inverse = np.linalg.inv(matrix)
        y, x = np.ogrid[: output_shape[0], : output_shape[1]]
        # Without rotation or shear each source axis depends on one output axis, which keeps the tile arrays 1-D.
        source_x = inverse[0, 0] * x + inverse[0, 2]
        if inverse[0, 1]:
            source_x = source_x + inverse[0, 1] * y
        source_y = inverse[1, 1] * y + inverse[1, 2]
        if inverse[1, 0]:
            source_y = source_y + inverse[1, 0] * x
        columns = self._border_tile(source_x, width)
        rows = self._border_tile(source_y, height)
        selectors = {}
        for code in codes.tolist():
            row_offset, col_offset = border_tile_offsets(code)
            selectors[code] = np.broadcast_to((rows == row_offset) & (columns == col_offset), output_shape)
        return selectors

    def _border_tile(self, source: np.ndarray, size: int) -> np.ndarray:
        """Return the tile index along one axis, following the period of the image's border mode."""
        # The inverse of the output matrix leaves rounding noise of about 1e-14 px on a tile boundary.
        pixel = np.floor(source + (0.5 + _TILE_EDGE_TOLERANCE)).astype(np.int32)
        if self.border_mode != cv2.BORDER_REFLECT_101 or size == 1:
            return pixel // size
        # REFLECT_101 does not repeat edge pixels, so the period is size - 1 and tile 0 keeps both of its edges.
        return np.where(pixel < 0, pixel // (size - 1), np.maximum((pixel - 1) // (size - 1), 0))


class BasePaddingBorderCopies(BorderCopyInstances, DualTransform, ABC):
    """Let a nested padding call establish its own binding, including when there are no boxes.

    The dual dispatcher sets a stride only for nonempty bound boxes. Start a nested call with
    free points so an enclosing handler's stride cannot turn a payload column into instance IDs.
    """

    def add_targets(self, additional_targets: dict[str, str]) -> None:
        """Keep padding keypoint aliases independent of the canonical bound points."""
        super().add_targets(additional_targets)
        self._register_padding_keypoint_aliases(self._key2func, additional_targets)

    def apply_with_uniform_params(self, params: Mapping[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Keep free points independent when a nested call dispatches parameters directly."""
        # Uniform dispatch skips sampling, replay and the usual box binding setup.
        invocation = get_current_invocation()
        boxes = kwargs.get("bboxes")
        if (
            invocation is not None
            and invocation.copy_id_strides[1]
            and self.border_mode == cv2.BORDER_REFLECT_101
            and (boxes is None or not len(boxes))
        ):
            with _free_padding_keypoints(invocation):
                return super().apply_with_uniform_params(params, *args, **kwargs)
        return super().apply_with_uniform_params(params, *args, **kwargs)

    def _apply_sampled(
        self,
        state: TransformInvocationState | None,
        collect_applied: bool,
        invocation: InvocationContext | None,
        **kwargs: Any,
    ) -> Any:
        if invocation is not None and invocation.copy_id_strides[1] and self.border_mode == cv2.BORDER_REFLECT_101:
            with _free_padding_keypoints(invocation):
                return super()._apply_sampled(state, collect_applied, invocation, **kwargs)
        return super()._apply_sampled(state, collect_applied, invocation, **kwargs)

    def _apply_replay(
        self,
        state: TransformInvocationState | None,
        *,
        invocation: InvocationContext | None,
        **kwargs: Any,
    ) -> Any:
        if invocation is not None and invocation.copy_id_strides[1] and self.border_mode == cv2.BORDER_REFLECT_101:
            with _free_padding_keypoints(invocation):
                return super()._apply_replay(state, invocation=invocation, **kwargs)
        return super()._apply_replay(state, invocation=invocation, **kwargs)


def translation(dx: float, dy: float) -> np.ndarray:
    """Return the 2x3 matrix of a pure shift."""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
