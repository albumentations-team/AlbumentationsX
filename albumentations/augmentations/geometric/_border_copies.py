"""Instance binding for annotations copied by tiled border modes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, cast

import cv2
import numpy as np

from albumentations.core.invocation import get_current_invocation
from albumentations.core.transform_params import SampledParams
from albumentations.core.type_definitions import TILED_BORDER_MODES, StackedMasks4D

from ._functional_shared import border_tile_offsets

if TYPE_CHECKING:
    from albumentations.core.transforms_interface import TargetSet


_TILE_EDGE_TOLERANCE = 1e-6
# Handlers of these targets take no copy stride, so calls with nothing else skip building the strides.
_PIXEL_TARGETS = frozenset({"image", "images", "mask", "masks", "volume", "volumes", "mask3d", "masks3d"})


class BorderCopyInstances:
    """Make every box copied by a reflect or wrap border a separate bound instance with its own mask and keypoints.

    Annotation kernels give copies negative instance IDs; Compose rebases them like any other ID. This mixin must
    precede the transform base class. Subclasses return the source-to-output pixel matrix of their geometry.
    """

    border_mode: int
    # Filled in for each call; it never enters sampled or replayed parameters.
    _runtime_generated_params: ClassVar[frozenset[str]] = frozenset({"copy_id_stride", "keypoint_copy_id_stride"})

    def _source_to_output(self, params: Mapping[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def _border_source_shape(self, params: Mapping[str, Any]) -> tuple[int, int]:
        """Return the (height, width) of the image whose border the mode copies; a crop before padding overrides it."""
        return cast("tuple[int, int]", tuple(params["shape"][:2]))

    def _takes_no_stride(self, data: Mapping[str, Any]) -> bool:
        """Whether no input reaches an annotation handler; frame routes only rename inputs to images."""
        if not self._additional_targets:  # type: ignore[attr-defined]  # pyrefly: ignore[missing-attribute]
            return data.keys() <= _PIXEL_TARGETS
        # Additional targets can chain a name to any handler, so only the handlers themselves tell.
        handlers = self._key2func  # type: ignore[attr-defined]  # pyrefly: ignore[missing-attribute]
        annotation_handlers = (self.apply_to_bboxes, self.apply_to_keypoints)  # type: ignore[attr-defined]  # pyrefly: ignore[missing-attribute]
        return not any(handlers.get(name) in annotation_handlers for name in data)

    def apply_with_uniform_params(self, params: Mapping[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        apply = super().apply_with_uniform_params  # type: ignore[misc]  # pyrefly: ignore[missing-attribute]
        if self._takes_no_stride(kwargs):
            return apply(params, *args, **kwargs)
        return apply({**params, "copy_id_stride": 0, "keypoint_copy_id_stride": 0}, *args, **kwargs)

    def _apply_with_params(
        self,
        sampled_params: SampledParams,
        targets: TargetSet | None,
        /,
        **kwargs: Any,
    ) -> dict[str, Any]:
        apply = super()._apply_with_params  # type: ignore[misc]  # pyrefly: ignore[missing-attribute]
        if self._takes_no_stride(kwargs):
            return apply(sampled_params, targets, **kwargs)
        stride, binding = 0, None
        bboxes = kwargs.get("bboxes")
        if self.border_mode in TILED_BORDER_MODES and bboxes is not None:
            invocation = get_current_invocation()
            policy = None if invocation is None else invocation.annotation_policy
            binding = None if policy is None else policy._instance_binding  # noqa: SLF001 - root binding policy
            if binding is not None and "bboxes" in binding:
                stride = len(bboxes)

        keypoint_stride = stride if binding is not None and "keypoints" in binding else 0
        params = {**sampled_params.params, "copy_id_stride": stride, "keypoint_copy_id_stride": keypoint_stride}
        runtime_params = SampledParams(params, sampled_params.target_params, sampled_params.target_schema)
        result = apply(runtime_params, targets, **kwargs)
        if stride:
            self._split_border_copies(result, cast("frozenset[str]", binding), sampled_params.params, stride)
        return result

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


def translation(dx: float, dy: float) -> np.ndarray:
    """Return the 2x3 matrix of a pure shift."""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
