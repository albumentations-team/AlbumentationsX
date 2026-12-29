"""Geometric transformation classes for image augmentation.
This module provides a collection of transforms that modify the geometric properties
of images and associated data (masks, bounding boxes, keypoints). Includes implementations
for flipping, transposing, affine transformations, distortions, padding, and more complex
transformations like grid shuffling and thin plate splines.
"""

import random
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal, Self, TypeVar, cast

import cv2
import numpy as np
from albucore import warp_affine
from numpy.typing import NDArray
from pydantic import (
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.functional_validators import AfterValidator

from albumentations.augmentations.utils import check_range, fit_fill
from albumentations.core.bbox_utils import (
    BboxProcessor,
    denormalize_bboxes,
    normalize_bboxes,
)
from albumentations.core.invocation import SamplingContext
from albumentations.core.pydantic import (
    check_range_bounds,
    nondecreasing,
)
from albumentations.core.transform_params import (
    SampledParams,
    SampledParamsError,
    TargetParams,
    TargetSet,
    TargetView,
    requirements_for_views,
)
from albumentations.core.transforms_interface import (
    BaseTransformInitSchema,
    BasicTransform,
    DualTransform,
)
from albumentations.core.type_definitions import (
    ALL_GEOMETRIC_TARGETS,
    ALL_TARGETS,
    CV2_BORDER_CONSTANT,
    CV2_INTER_LINEAR,
    CV2_INTER_NEAREST,
    VECTOR_FIELD_TARGET_NAMES,
    BorderModeType,
    InterpolationType,
    StackedMasks4D,
)

from . import functional as fgeometric
from ._border_copies import BorderCopyInstances, bbox_copy_id_stride, keypoint_copy_id_stride
from ._functional_grid import GridElasticGeometry, compose_perspective_output_scale, prepare_grid_elastic_geometry
from ._functional_vector_fields import (
    _project_points_2d,
    restore_vector_field_dtype,
    warp_vector_field_from_pull_map_2d,
)

__all__ = [
    "Affine",
    "GridElasticDeform",
    "Morphological",
    "Perspective",
    "RandomGridShuffle",
    "ShiftScaleRotate",
]

NUM_PADS_XY = 2
NUM_PADS_ALL_SIDES = 4
RangeValueT = TypeVar("RangeValueT", int, float)
_AFFINE_ALIGNED_TARGETS = VECTOR_FIELD_TARGET_NAMES | {"bboxes", "keypoints"}


def _validate_shared_affine_replay(
    params: Mapping[str, Any],
    targets: TargetSet,
    transform: BasicTransform,
) -> Mapping[str, Any]:
    if transform.replay_mode and "matrix" in params:
        targets.aligned_spatial_shape(2)
    return params


def _materialize_perspective_params(
    params: Mapping[str, Any],
    targets: TargetSet,
    transform: BasicTransform,
) -> Mapping[str, Any]:
    shape = targets.aligned_spatial_shape(2) or params["shape"][:2]
    try:
        warp_shape = (params["max_height"], params["max_width"])
        matrix = params["matrix"]
    except KeyError as exc:
        msg = f"Perspective is missing parameter {exc.args[0]!r}. Use the original replay record."
        raise SampledParamsError(msg) from exc
    if cast("Perspective", transform).keep_size:
        matrix = compose_perspective_output_scale(matrix, warp_shape, shape)
        output_shape = shape
    else:
        output_shape = warp_shape
    return {**params, "shape": shape, "output_matrix": matrix, "output_shape": output_shape}


def _mark_pull_map_seams(
    map_x: np.ndarray,
    map_y: np.ndarray,
    owner: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    seam = owner < 0
    horizontal_seams = owner[:, 1:] != owner[:, :-1]
    vertical_seams = owner[1:, :] != owner[:-1, :]
    seam[:, 1:] |= horizontal_seams
    seam[:, :-1] |= horizontal_seams
    seam[1:, :] |= vertical_seams
    seam[:-1, :] |= vertical_seams
    map_x[seam] = np.nan
    map_y[seam] = np.nan
    return map_x, map_y


def _grid_shuffle_seams(map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    seam = np.zeros(map_x.shape, dtype=bool)
    horizontal = (np.abs(map_x[:, 1:] - map_x[:, :-1] - 1) > 1e-4) | (np.abs(map_y[:, 1:] - map_y[:, :-1]) > 1e-4)
    vertical = (np.abs(map_x[1:, :] - map_x[:-1, :]) > 1e-4) | (np.abs(map_y[1:, :] - map_y[:-1, :] - 1) > 1e-4)
    seam[:, 1:] |= horizontal
    seam[:, :-1] |= horizontal
    seam[1:, :] |= vertical
    seam[:-1, :] |= vertical
    return seam


def _reindex_vector_field_tiles_2d(
    field: np.ndarray,
    tiles: np.ndarray,
    destination_sources: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = field.shape[:2]
    result = np.empty(field.shape, dtype=np.float32)
    map_y, map_x = np.mgrid[:height, :width].astype(np.float32)
    for destination_index, source_index_value in enumerate(destination_sources):
        source_y0, source_x0, source_y1, source_x1 = (int(value) for value in tiles[int(source_index_value)])
        dest_y0, dest_x0, dest_y1, dest_x1 = (int(value) for value in tiles[destination_index])
        destination_slice = (slice(dest_y0, dest_y1), slice(dest_x0, dest_x1))
        source_slice = (slice(source_y0, source_y1), slice(source_x0, source_x1))
        result[destination_slice] = field[source_slice].astype(np.float32, copy=False)
        map_x[destination_slice] += np.float32(source_x0 - dest_x0)
        map_y[destination_slice] += np.float32(source_y0 - dest_y0)
    return result, map_x, map_y


def _map_tile_endpoints_2d(
    endpoint_x: np.ndarray,
    endpoint_y: np.ndarray,
    valid: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = shape
    mapped_x = np.full(endpoint_x.shape, np.nan, dtype=np.float32)
    mapped_y = np.full_like(mapped_x, np.nan)
    assigned = np.zeros(endpoint_x.shape, dtype=bool)
    ambiguous = np.zeros(endpoint_x.shape, dtype=bool)
    for source_index, tile in enumerate(tiles):
        source_y0, source_x0, source_y1, source_x1 = (int(value) for value in tile)
        matches = valid & (endpoint_x >= source_x0 - 0.5) & (endpoint_x < source_x1 - 0.5)
        matches &= (endpoint_y >= source_y0 - 0.5) & (endpoint_y < source_y1 - 0.5)
        if not matches.any():
            continue
        dest_y0, dest_x0, _, _ = (int(value) for value in tiles[mapping[source_index]])
        mapped_x[matches] = np.float32(dest_x0) + endpoint_x[matches] - np.float32(source_x0)
        mapped_y[matches] = np.float32(dest_y0) + endpoint_y[matches] - np.float32(source_y0)
        assigned |= matches
        for edge, length, endpoint, source_start, source_end in (
            (source_x0, width, endpoint_x, source_x0, source_x1),
            (source_y0, height, endpoint_y, source_y0, source_y1),
        ):
            if edge > 0:
                ambiguous |= matches & (np.abs(endpoint - (source_start - 0.5)) <= 1e-4)
            if source_end < length:
                ambiguous |= matches & (np.abs(endpoint - (source_end - 0.5)) <= 1e-4)
    return mapped_x, mapped_y, valid & assigned & ~ambiguous


def _shuffle_displacement_tiles_2d(
    result: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
    destination_sources: np.ndarray,
) -> np.ndarray:
    height, width = result.shape[:2]
    output_y, output_x = np.mgrid[:height, :width].astype(np.float32)
    for destination_index, source_index_value in enumerate(destination_sources):
        source_y0, source_x0, _, _ = (int(value) for value in tiles[int(source_index_value)])
        dest_y0, dest_x0, dest_y1, dest_x1 = (int(value) for value in tiles[destination_index])
        destination_slice = (slice(dest_y0, dest_y1), slice(dest_x0, dest_x1))
        local_y, local_x = np.mgrid[: dest_y1 - dest_y0, : dest_x1 - dest_x0].astype(np.float32)
        source_x = local_x + np.float32(source_x0)
        source_y = local_y + np.float32(source_y0)
        tile_field = result[destination_slice]
        endpoint_x = source_x + tile_field[..., 0]
        endpoint_y = source_y + tile_field[..., 1]
        finite_endpoint = np.isfinite(tile_field).all(axis=-1)
        finite_endpoint &= (endpoint_x >= -0.5) & (endpoint_x < width - 0.5)
        finite_endpoint &= (endpoint_y >= -0.5) & (endpoint_y < height - 0.5)
        mapped_x, mapped_y, valid = _map_tile_endpoints_2d(
            endpoint_x,
            endpoint_y,
            finite_endpoint,
            tiles,
            mapping,
            (height, width),
        )
        tile_field[..., 0] = mapped_x - output_x[destination_slice]
        tile_field[..., 1] = mapped_y - output_y[destination_slice]
        tile_field[~valid] = np.nan
    return result


def _shuffle_vector_field_2d(
    field: np.ndarray,
    target: str,
    tiles: np.ndarray,
    mapping: list[int],
) -> np.ndarray:
    if field.ndim == 4:
        return np.stack(
            [_shuffle_vector_field_2d(field[depth], target, tiles, mapping) for depth in range(field.shape[0])],
            axis=0,
        )
    if mapping == list(range(len(mapping))):
        return field

    destination_sources = np.empty(len(mapping), dtype=np.intp)
    for source_index, destination_index in enumerate(mapping):
        destination_sources[destination_index] = source_index
    result, map_x, map_y = _reindex_vector_field_tiles_2d(field, tiles, destination_sources)
    if target in {"displacement", "displacement3d"}:
        return _shuffle_displacement_tiles_2d(result, tiles, mapping, destination_sources)
    result[_grid_shuffle_seams(map_x, map_y)] = np.nan
    return result


class Perspective(DualTransform):
    """Apply random four-point perspective transformation. Params: scale, keep_size, border_mode,
    fill, interpolation. Supports image, mask, bboxes, keypoints.

    Args:
        scale (tuple of float): Standard deviation range `(low, high)` for the normal distribution
            used to sample random corner displacements (as a fraction of image size).
            Must be a non-decreasing 2-tuple of non-negative floats. Default: (0.05, 0.1).
        keep_size (bool): Whether to keep the input dimensions by composing an output scale into the warp.
            If False, use the dimensions of the perspective frame. Default: True.
        border_mode (OpenCV flag): OpenCV border mode used for padding.
            Default: cv2.BORDER_CONSTANT.
        fill (tuple[float, ...] | float): Padding value if border_mode is cv2.BORDER_CONSTANT.
            Default: 0.
        fill_mask (tuple[float, ...] | float): Padding value for mask if border_mode is
            cv2.BORDER_CONSTANT. Default: 0.
        fit_output (bool): If True, the image plane size and position will be adjusted to still capture
            the whole image after perspective transformation. With keep_size=True the warp maps that frame back
            to the input dimensions. If False, parts of the transformed image may be outside of the image plane.
            This setting should not be set to True when using large scale values as it could lead to very large images.
            Default: False.
        interpolation (int): Interpolation method to be used for image transformation. Should be one
            of the OpenCV interpolation types. Default: cv2.INTER_LINEAR
        mask_interpolation (int): Flag that is used to specify the interpolation algorithm for mask.
            Should be one of: cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_LANCZOS4.
            Default: cv2.INTER_NEAREST.
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb, obb
    Note:
        This transformation creates a perspective effect by randomly moving the four corners of the image.
        The amount of movement is controlled by the 'scale' parameter.

        The four sampled corners become the corners of the output. When 'keep_size' is True, that
        rectangle is resized to the input size.

        When 'fit_output' is True, the transformation ensures that the entire transformed image is visible,
        which may result in a larger output image if keep_size is False.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> bboxes = np.array([[10, 10, 50, 50], [40, 40, 80, 80]], dtype=np.float32)
        >>> bbox_labels = [1, 2]
        >>> keypoints = np.array([[20, 30], [60, 70]], dtype=np.float32)
        >>> keypoint_labels = [0, 1]
        >>>
        >>> # Define transform with parameters as tuples when possible
        >>> transform = A.Compose([
        ...     A.Perspective(
        ...         scale=(0.05, 0.1),
        ...         keep_size=True,
        ...         fit_output=False,
        ...         border_mode=cv2.BORDER_CONSTANT,
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']),
        ...    keypoint_params=A.KeypointParams(coord_format='xy', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> transformed_image = transformed['image']      # Perspective-transformed image
        >>> transformed_mask = transformed['mask']        # Perspective-transformed mask
        >>> transformed_bboxes = transformed['bboxes']    # Perspective-transformed bounding boxes
        >>> transformed_bbox_labels = transformed['bbox_labels']  # Labels for transformed bboxes
        >>> transformed_keypoints = transformed['keypoints']  # Perspective-transformed keypoints
        >>> transformed_keypoint_labels = transformed['keypoint_labels']  # Labels for transformed keypoints

    """

    _targets = ALL_GEOMETRIC_TARGETS
    _supported_bbox_types: frozenset[str] = frozenset({"hbb", "obb"})
    _runtime_generated_params = frozenset({"output_matrix", "output_shape"})
    _runtime_param_materializer = staticmethod(_materialize_perspective_params)

    class InitSchema(BaseTransformInitSchema):
        scale: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, None)),
            AfterValidator(nondecreasing),
        ]
        keep_size: bool
        fit_output: bool
        interpolation: InterpolationType
        mask_interpolation: InterpolationType
        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float
        border_mode: BorderModeType

    def __init__(
        self,
        scale: tuple[float, float] = (0.05, 0.1),
        keep_size: bool = True,
        fit_output: bool = False,
        interpolation: InterpolationType = CV2_INTER_LINEAR,
        mask_interpolation: InterpolationType = CV2_INTER_NEAREST,
        border_mode: BorderModeType = CV2_BORDER_CONSTANT,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 0.5,
    ):
        super().__init__(p)
        self.scale = scale
        self.keep_size = keep_size
        self.border_mode = border_mode
        self.fill = fill
        self.fill_mask = fill_mask
        self.fit_output = fit_output
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        output_matrix: np.ndarray,
        output_shape: tuple[int, int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        result = fgeometric.perspective(
            img,
            output_matrix,
            output_shape[1],
            output_shape[0],
            self.fill,
            self.border_mode,
            False,
            self.interpolation,
        )
        return fgeometric.clip_if_interpolation_can_overshoot(result, self.interpolation, source=img)

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        output_matrix: np.ndarray,
        output_shape: tuple[int, int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        result = fgeometric.perspective_images(
            images,
            output_matrix,
            output_shape[1],
            output_shape[0],
            self.fill,
            self.border_mode,
            False,
            self.interpolation,
        )
        return fgeometric.clip_if_interpolation_can_overshoot(result, self.interpolation, source=images)

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        output_matrix: np.ndarray,
        output_shape: tuple[int, int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fgeometric.perspective(
            mask,
            output_matrix,
            output_shape[1],
            output_shape[0],
            self.fill_mask,
            self.border_mode,
            False,
            self.mask_interpolation,
        )

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        output_matrix: np.ndarray,
        output_shape: tuple[int, int],
        shape: tuple[int, int],
        bbox_type: Literal["hbb", "obb"],
        **params: Any,
    ) -> np.ndarray:
        return fgeometric.perspective_bboxes(
            bboxes,
            shape,
            output_matrix,
            output_shape[1],
            output_shape[0],
            False,
            bbox_type=bbox_type,
        )

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        matrix: np.ndarray,
        output_matrix: np.ndarray,
        max_height: int,
        max_width: int,
        shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        return fgeometric.perspective_keypoints(
            keypoints,
            shape,
            matrix,
            max_width,
            max_height,
            self.keep_size,
            output_matrix=output_matrix,
        )

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        image_shape = targets.require_aligned_spatial_shape(2)
        scale = sampling.py_random.uniform(*self.scale)

        points = fgeometric.generate_perspective_points(
            image_shape,
            scale,
            sampling.random_generator,
        )
        points = fgeometric.order_points(points)

        matrix, max_width, max_height = fgeometric.compute_perspective_params(points)

        if self.fit_output:
            matrix, max_width, max_height = fgeometric.expand_transform(
                matrix,
                image_shape,
            )

        sampling.applied_overrides["scale"] = scale

        return SampledParams(
            params={
                "matrix": matrix,
                "max_height": max_height,
                "max_width": max_width,
                "matrix_bbox": matrix,  # Retain the replay field for older readers.
            }
        )


class _AffineInitSchema(BaseTransformInitSchema):
    scale: tuple[float, float] | dict[str, tuple[float, float]]
    translate_percent: tuple[float, float] | dict[str, tuple[float, float]] | None
    translate_px: tuple[int, int] | dict[str, tuple[int, int]] | None
    rotate: tuple[float, float]
    shear: tuple[float, float] | dict[str, tuple[float, float]]
    interpolation: InterpolationType
    mask_interpolation: InterpolationType

    fill: tuple[float, ...] | float
    fill_mask: tuple[float, ...] | float | None
    border_mode: BorderModeType

    fit_output: bool
    keep_ratio: bool
    rotate_method: Literal["largest_box", "ellipse"]
    balanced_scale: bool

    @field_validator("shear", "scale")
    @classmethod
    def _expand_shear_scale(
        cls,
        value: tuple[float, float] | dict[str, tuple[float, float]],
        info: ValidationInfo,
    ) -> dict[str, tuple[float, float]]:
        return cls._handle_dict_arg(value, info.field_name)

    @model_validator(mode="after")
    def _handle_translate(self) -> Self:
        if self.translate_percent is None and self.translate_px is None:
            self.translate_px = (0, 0)

        if self.translate_percent is not None and self.translate_px is not None:
            msg = "Expected either translate_percent or translate_px to be provided, but both were provided."
            raise ValueError(msg)

        if self.translate_percent is not None:
            self.translate_percent = self._handle_dict_arg(
                self.translate_percent,
                "translate_percent",
            )

        if self.translate_px is not None:
            self.translate_px = self._handle_dict_arg(
                self.translate_px,
                "translate_px",
            )

        return self

    @model_validator(mode="after")
    def _validate_keep_ratio_scale_compatibility(self) -> Self:
        """Validate that when keep_ratio is True, x and y scale ranges are identical. Prevents
        inconsistent Affine scale config; raises ValueError if scale x and y differ.
        """
        if self.keep_ratio and isinstance(self.scale, dict) and self.scale["x"] != self.scale["y"]:
            raise ValueError(
                f"When keep_ratio is True, the x and y scale range should be identical. got {self.scale}",
            )
        return self

    @staticmethod
    def _handle_dict_arg(
        val: tuple[RangeValueT, RangeValueT] | dict[str, tuple[RangeValueT, RangeValueT]],
        name: str | None,
    ) -> dict[str, tuple[RangeValueT, RangeValueT]]:
        if isinstance(val, dict):
            if "x" not in val and "y" not in val:
                raise ValueError(
                    f'Expected {name} dictionary to contain at least key "x" or key "y". Found neither of them.',
                )
            default = val["x"] if "x" in val else val["y"]
            x = val.get("x", default)
            y = val.get("y", default)
            return {"x": x, "y": y}
        return {"x": val, "y": val}


class Affine(BorderCopyInstances, DualTransform):
    """Apply affine transformations: translation, rotation, scale, shear. Params: scale, translate,
    rotate, shear, interpolation, fill.

    Affine transformations involve:

    - Translation ("move" image on the x-/y-axis)
    - Rotation
    - Scaling ("zoom" in/out)
    - Shear (move one side of the image, turning a square into a trapezoid)

    All such transformations can create "new" pixels in the image without a defined content, e.g.
    if the image is translated to the left, pixels are created on the right.
    A method has to be defined to deal with these pixel values.
    The parameters `fill` and `fill_mask` of this class deal with this.

    Some transformations involve interpolations between several pixels
    of the input image to generate output pixel values. The parameters `interpolation` and
    `mask_interpolation` deals with the method of interpolation used for this.

    With `Compose(is_check_shapes=False)`, raster targets may have different heights and widths.
    They share the sampled rotation, scale, shear, and translation. Each target uses its own
    center and size for `translate_percent` and `fit_output`; `translate_px` uses the same pixel
    offset for every target. Volumes are transformed slice by slice without changing their depth.
    When passing bounding boxes, keypoints, or vector fields, use a common height and width.

    Args:
        scale (tuple of number or dict): Scaling factor, where `1.0` denotes "no change".
                * If a tuple `(a, b)`, then a value will be uniformly sampled per image from `[a, b]`
                  and used identically for x- and y-axis.
                * If a dict with keys `"x"` and/or `"y"`, each entry must itself be a `(a, b)` tuple.
                  When `keep_ratio=True`, x and y ranges must be identical.
        translate_percent (tuple of number or dict, optional): Translation as a fraction of image
            size, where `0` denotes "no change" and `0.5` denotes "half the axis size".
                * If `None`, equivalent to `0.0` unless `translate_px` is set.
                * If a tuple `(a, b)`, sampled value applies to both x- and y-axis.
                * If a dict with keys `"x"` and/or `"y"`, each entry must be a `(a, b)` tuple.
                  Sampling happens independently per axis.
        translate_px (tuple of int or dict, optional): Translation in pixels. Same shape rules
            as `translate_percent`. If `None`, equivalent to `0` unless `translate_percent` is set.
        rotate (tuple of number): Rotation in degrees (**NOT** radians) around image center.
            A `(a, b)` tuple from which the rotation angle is uniformly sampled.
        shear (tuple of number or dict): Shear in degrees (**NOT** radians).
                * If a tuple `(a, b)`, used as `[a, b]` for both x- and y-shear.
                * If a dict with keys `"x"` and/or `"y"`, each entry must be a `(a, b)` tuple.
                  Sampling happens independently per axis.
        interpolation (int): OpenCV interpolation flag.
        mask_interpolation (int): OpenCV interpolation flag.
        fill (tuple[float, ...] | float): The constant value to use when filling in newly created pixels.
            (E.g. translating by 1px to the right will create a new 1px-wide column of pixels
            on the left of the image).
            The value is only used when `mode=constant`. The expected value range is `[0, 255]` for `uint8` images.
        fill_mask (tuple[float, ...] | float): Same as fill but only for masks.
        border_mode (int): OpenCV border flag.
        fit_output (bool): If True, the image plane size and position will be adjusted to tightly capture
            the whole image after affine transformation (`translate_percent` and `translate_px` are ignored).
            Otherwise (`False`),  parts of the transformed image may end up outside the image plane.
            Fitting the output shape can be useful to avoid corners of the image being outside the image plane
            after applying rotations. Default: False
        keep_ratio (bool): When True, the original aspect ratio will be kept when the random scale is applied.
            Default: True.
        rotate_method (Literal['largest_box', 'ellipse']): rotation method used for the bounding boxes.
            Should be one of "largest_box" or "ellipse"[1]. Default: "largest_box"
        balanced_scale (bool): When True, scaling factors are chosen to be either entirely below or above 1,
            ensuring balanced scaling. Default: False.

            This is important because without it, scaling tends to lean towards upscaling. For example, if we want
            the image to zoom in and out by 2x, we may pick an interval [0.5, 2]. Since the interval [0.5, 1] is
            three times smaller than [1, 2], values above 1 are picked three times more often if sampled directly
            from [0.5, 2]. With `balanced_scale`, the  function ensures that half the time, the scaling
            factor is picked from below 1 (zooming out), and the other half from above 1 (zooming in).
            This makes the zooming in and out process more balanced.
        p (float): probability of applying the transform. Default: 0.5.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb, obb
    References:
        Towards Rotation Invariance in Object Detection: https://arxiv.org/abs/2109.13488

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> bboxes = np.array([[10, 10, 50, 50], [40, 40, 80, 80]], dtype=np.float32)
        >>> bbox_labels = [1, 2]
        >>> keypoints = np.array([[20, 30], [60, 70]], dtype=np.float32)
        >>> keypoint_labels = [0, 1]
        >>>
        >>> # Define transform with different parameter types
        >>> transform = A.Compose([
        ...     A.Affine(
        ...         # Tuple for scale (will be used for both x and y)
        ...         scale=(0.8, 1.2),
        ...         # Dictionary with tuples for different x/y translations
        ...         translate_percent={"x": (-0.2, 0.2), "y": (-0.1, 0.1)},
        ...         # Tuple for rotation range
        ...         rotate=(-30, 30),
        ...         # Dictionary with tuples for different x/y shearing
        ...         shear={"x": (-10, 10), "y": (-5, 5)},
        ...         # Interpolation methods
        ...         interpolation=cv2.INTER_LINEAR,
        ...         mask_interpolation=cv2.INTER_NEAREST,
        ...         # Other parameters
        ...         fit_output=False,
        ...         keep_ratio=True,
        ...         rotate_method="largest_box",
        ...         balanced_scale=True,
        ...         border_mode=cv2.BORDER_CONSTANT,
        ...         fill=0,
        ...         fill_mask=0,
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']),
        ...    keypoint_params=A.KeypointParams(coord_format='xy', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> transformed_image = transformed['image']      # Image with affine transforms applied
        >>> transformed_mask = transformed['mask']        # Mask with affine transforms applied
        >>> transformed_bboxes = transformed['bboxes']    # Bounding boxes with affine transforms applied
        >>> transformed_bbox_labels = transformed['bbox_labels']  # Labels for transformed bboxes
        >>> transformed_keypoints = transformed['keypoints']  # Keypoints with affine transforms applied
        >>> transformed_keypoint_labels = transformed['keypoint_labels']  # Labels for transformed keypoints
        >>>
        >>> # Simpler example with only essential parameters
        >>> simple_transform = A.Compose([
        ...     A.Affine(
        ...         scale=(1.1, 1.1),
        ...         rotate=(15, 15),
        ...         translate_px=(30, 30),
        ...         p=1.0
        ...     ),
        ... ])
        >>> simple_result = simple_transform(image=image)
        >>> simple_transformed = simple_result['image']

    """

    _targets = ALL_GEOMETRIC_TARGETS
    _supported_bbox_types: frozenset[str] = frozenset({"hbb", "obb"})
    _sampling_spatial_rank = None
    _runtime_param_materializer = staticmethod(_validate_shared_affine_replay)

    InitSchema: ClassVar[type[BaseTransformInitSchema]] = _AffineInitSchema

    def __init__(
        self,
        scale: tuple[float, float] | dict[str, tuple[float, float]] = (1.0, 1.0),
        translate_percent: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
        translate_px: tuple[int, int] | dict[str, tuple[int, int]] | None = None,
        rotate: tuple[float, float] = (0.0, 0.0),
        shear: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0),
        interpolation: InterpolationType = CV2_INTER_LINEAR,
        mask_interpolation: InterpolationType = CV2_INTER_NEAREST,
        fit_output: bool = False,
        keep_ratio: bool = True,
        rotate_method: Literal["largest_box", "ellipse"] = "largest_box",
        balanced_scale: bool = False,
        border_mode: BorderModeType = CV2_BORDER_CONSTANT,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float | None = None,
        p: float = 0.5,
    ):
        super().__init__(p=p)

        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation
        self.fill = fill
        self.fill_mask = fill_mask
        self.border_mode = border_mode
        self.scale = cast("dict[str, tuple[float, float]]", scale)
        self.translate_percent = cast("dict[str, tuple[float, float]] | None", translate_percent)
        self.translate_px = cast("dict[str, tuple[int, int]] | None", translate_px)
        self.rotate = rotate
        self.fit_output = fit_output
        self.shear = cast("dict[str, tuple[float, float]]", shear)
        self.keep_ratio = keep_ratio
        self.rotate_method = rotate_method
        self.balanced_scale = balanced_scale

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        matrix: np.ndarray,
        output_shape: tuple[int, int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        height, width = output_shape

        result = warp_affine(
            img,
            matrix,
            dsize=(width, height),
            flags=self.interpolation,
            border_mode=self.border_mode,
            border_value=fit_fill(self.fill, img.shape[-1], "fill"),
        )
        return fgeometric.clip_if_interpolation_can_overshoot(result, self.interpolation, source=img)

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        matrix: np.ndarray,
        output_shape: tuple[int, int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        height, width = output_shape
        result = np.empty((len(images), height, width, images.shape[-1]), dtype=images.dtype)
        border_value = fit_fill(self.fill, images.shape[-1], "fill")
        for i, image in enumerate(images):
            warp_affine(
                image,
                matrix,
                dsize=(width, height),
                flags=self.interpolation,
                border_mode=self.border_mode,
                border_value=border_value,
                dst=result[i],
            )
        return fgeometric.clip_if_interpolation_can_overshoot(
            cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", result),
            self.interpolation,
            source=images,
        )

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        matrix: np.ndarray,
        output_shape: tuple[int, int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        height, width = output_shape
        return warp_affine(
            mask,
            matrix,
            flags=self.mask_interpolation,
            border_mode=self.border_mode,
            border_value=fit_fill(self.fill_mask, mask.shape[-1], "fill_mask"),
            dsize=(width, height),
        )

    def apply_to_masks(
        self,
        masks: StackedMasks4D,
        matrix: np.ndarray,
        output_shape: tuple[int, int],
        **params: Any,
    ) -> StackedMasks4D:
        if masks.shape == (0,):
            return masks
        height, width = output_shape
        result = np.zeros((len(masks), height, width, masks.shape[-1]), dtype=masks.dtype)
        # OpenCV cannot sample a plane without pixels; such masks stay background.
        border_value = fit_fill(self.fill_mask, masks.shape[-1], "fill_mask") if masks.size else 0
        for i, mask in enumerate(masks if masks.size else ()):
            warp_affine(
                mask,
                matrix,
                flags=self.mask_interpolation,
                border_mode=self.border_mode,
                border_value=border_value,
                dsize=(width, height),
                dst=result[i],
            )
        return StackedMasks4D(result)

    def _source_to_output(self, params: Mapping[str, Any]) -> np.ndarray:
        return params["matrix"]

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        bbox_matrix: np.ndarray,
        output_shape: tuple[int, int],
        shape: tuple[int, int],
        bbox_type: Literal["hbb", "obb"],
        **params: Any,
    ) -> np.ndarray:
        return fgeometric.bboxes_affine(
            bboxes,
            bbox_matrix,
            self.rotate_method,
            shape[:2],
            self.border_mode,
            output_shape,
            bbox_type=bbox_type,
            copy_id_stride=bbox_copy_id_stride(),
        )

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        matrix: np.ndarray,
        scale: dict[str, float],
        shape: tuple[int, int],
        output_shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        return fgeometric.keypoints_affine(
            keypoints,
            matrix,
            shape,
            scale,
            self.border_mode,
            copy_id_stride=keypoint_copy_id_stride(),
            visible_window=(0, 0, output_shape[1], output_shape[0]),
        )

    @staticmethod
    def _get_scale(
        scale: dict[str, tuple[float, float]],
        keep_ratio: bool,
        balanced_scale: bool,
        random_state: random.Random,
    ) -> dict[str, float]:
        result_scale = {}
        for key, value in scale.items():
            if isinstance(value, (int, float)):
                result_scale[key] = float(value)
            elif balanced_scale:
                lower_interval = (value[0], min(value[1], 1.0)) if value[0] < 1 else None
                upper_interval = (max(value[0], 1.0), value[1]) if value[1] > 1 else None

                if lower_interval is not None and upper_interval is not None:
                    selected_interval = random_state.choice(
                        [lower_interval, upper_interval],
                    )
                elif lower_interval is not None:
                    selected_interval = lower_interval
                elif upper_interval is not None:
                    selected_interval = upper_interval
                else:
                    result_scale[key] = 1.0
                    continue

                result_scale[key] = random_state.uniform(*selected_interval)
            else:
                result_scale[key] = random_state.uniform(*value)

        if keep_ratio:
            result_scale["y"] = result_scale["x"]

        return result_scale

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        translate = self._sample_translation(sampling)
        shear_x = sampling.py_random.uniform(*self.shear["x"])
        shear_y = sampling.py_random.uniform(*self.shear["y"])
        scale = self._get_scale(
            self.scale,
            self.keep_ratio,
            self.balanced_scale,
            sampling.py_random,
        )
        rotate = sampling.py_random.uniform(*self.rotate)

        sampling.applied_overrides.update({"rotate": rotate, "scale": scale, "shear": {"x": shear_x, "y": shear_y}})
        if self.translate_percent is not None:
            sampling.applied_overrides["translate_percent"] = translate
        elif self.translate_px is not None:
            sampling.applied_overrides["translate_px"] = translate

        warp_shear = {"x": -shear_x, "y": -shear_y}
        if len(targets.ordered) <= 1 or any(view.canonical_type in _AFFINE_ALIGNED_TARGETS for view in targets.ordered):
            shape = targets.require_aligned_spatial_shape(2)
            warp = self._warp_params(
                shape, translate, warp_shear, scale, rotate, include_bbox=self.deterministic or "bbox_type" in params
            )
            return SampledParams(params={"rotate": rotate, "scale": scale, **warp})

        return self._sample_raster_warps(targets, translate, warp_shear, scale, rotate)

    def _sample_raster_warps(
        self,
        targets: TargetSet,
        translate: Mapping[str, float],
        shear: dict[str, float],
        scale: dict[str, float],
        rotate: float,
    ) -> SampledParams:
        groups: dict[tuple[int, int], list[TargetView]] = {}
        without_spatial_shape = []
        for view in targets.ordered:
            shape = view.descriptor.spatial_shape
            if shape is None or len(shape) < 2:
                without_spatial_shape.append(view)
            else:
                groups.setdefault((shape[-2], shape[-1]), []).append(view)

        shared = {"rotate": rotate, "scale": scale}
        first_shape = next(iter(groups)) if groups else targets.require_aligned_spatial_shape(2)
        if len(groups) <= 1:
            warp = self._warp_params(first_shape, translate, shear, scale, rotate, include_bbox=self.deterministic)
            return SampledParams(params={**shared, **warp})

        groups[first_shape].extend(without_spatial_shape)
        return SampledParams(
            params=shared,
            target_params=tuple(
                TargetParams(
                    targets=tuple(view.name for view in views),
                    params=self._warp_params(shape, translate, shear, scale, rotate),
                    requirements=requirements_for_views(tuple(views), spatial_shape_suffix=True),
                )
                for shape, views in groups.items()
            ),
        )

    def _sample_translation(self, sampling: SamplingContext) -> Mapping[str, float]:
        if self.translate_px is not None:
            return {
                "x": sampling.py_random.randint(self.translate_px["x"][0], self.translate_px["x"][1]),
                "y": sampling.py_random.randint(self.translate_px["y"][0], self.translate_px["y"][1]),
            }
        if self.translate_percent is not None:
            return {key: sampling.py_random.uniform(*value) for key, value in self.translate_percent.items()}
        return {"x": 0, "y": 0}

    def _warp_params(
        self,
        shape: tuple[int, int],
        translate: Mapping[str, float],
        shear: dict[str, float],
        scale: dict[str, float],
        rotate: float,
        *,
        include_bbox: bool = False,
    ) -> dict[str, Any]:
        if self.translate_percent is not None:
            height, width = shape
            translate = {"x": int(translate["x"] * width), "y": int(translate["y"] * height)}
        matrix = fgeometric.create_affine_transformation_matrix(
            translate, shear, scale, rotate, fgeometric.center(shape)
        )
        output_shape = shape
        if self.fit_output:
            matrix, output_shape = fgeometric.compute_affine_warp_output_shape(matrix, shape)
        warp: dict[str, Any] = {"matrix": matrix, "output_shape": output_shape}
        if include_bbox:
            warp["bbox_matrix"] = fgeometric.pixel_to_bbox_matrix(matrix)
        return warp


class ShiftScaleRotate(Affine):
    """One-step affine: random shift, scale, and rotation. Limits sampled per call; good
    for pose or scale augmentation without separate transforms.

    Args:
        shift_range (tuple of float): shift factor range `(low, high)` for both height and width.
            Absolute values must lie in [-1, 1]. Default: (-0.0625, 0.0625).
        scale_range (tuple of float): scaling factor range `(low, high)`. Note that this range
            is biased by 1, so sampling happens from `(1 + low, 1 + high)`. Default: (-0.1, 0.1).
        rotate_range (tuple of int): rotation range `(low, high)`. Default: (-45, 45).
        interpolation (OpenCV flag): flag that is used to specify the interpolation algorithm. Should be one of:
            cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_LANCZOS4.
            Default: cv2.INTER_LINEAR.
        border_mode (OpenCV flag): flag that is used to specify the pixel extrapolation method. Should be one of:
            cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT, cv2.BORDER_WRAP, cv2.BORDER_REFLECT_101.
            Default: cv2.BORDER_CONSTANT
        fill (tuple[float, ...] | float): padding value if border_mode is cv2.BORDER_CONSTANT.
        fill_mask (tuple[float, ...] | float): padding value if border_mode is cv2.BORDER_CONSTANT applied for masks.
        shift_range_x (tuple of float, optional): shift factor range `(low, high)` for width. If set,
            overrides `shift_range` along the x-axis. Absolute values must lie in [-1, 1].
        shift_range_y (tuple of float, optional): shift factor range `(low, high)` for height. If set,
            overrides `shift_range` along the y-axis. Absolute values must lie in [-1, 1].
        rotate_method (str): rotation method used for the bounding boxes. Should be one of "largest_box" or "ellipse".
            Default: "largest_box"
        mask_interpolation (OpenCV flag): Flag that is used to specify the interpolation algorithm for mask.
            Should be one of: cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_LANCZOS4.
            Default: cv2.INTER_NEAREST.
        p (float): probability of applying the transform. Default: 0.5.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb, obb
    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> bboxes = np.array([[10, 10, 50, 50], [40, 40, 80, 80]], dtype=np.float32)
        >>> bbox_labels = [1, 2]
        >>> keypoints = np.array([[20, 30], [60, 70]], dtype=np.float32)
        >>> keypoint_labels = [0, 1]
        >>>
        >>> # Define transform with parameters as tuples when possible
        >>> transform = A.Compose([
        ...     A.ShiftScaleRotate(
        ...         shift_range=(-0.0625, 0.0625),
        ...         scale_range=(-0.1, 0.1),
        ...         rotate_range=(-45, 45),
        ...         interpolation=cv2.INTER_LINEAR,
        ...         border_mode=cv2.BORDER_CONSTANT,
        ...         rotate_method="largest_box",
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']),
        ...    keypoint_params=A.KeypointParams(coord_format='xy', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> transformed_image = transformed['image']      # Shifted, scaled and rotated image
        >>> transformed_mask = transformed['mask']        # Shifted, scaled and rotated mask
        >>> transformed_bboxes = transformed['bboxes']    # Shifted, scaled and rotated bounding boxes
        >>> transformed_bbox_labels = transformed['bbox_labels']  # Labels for transformed bboxes
        >>> transformed_keypoints = transformed['keypoints']  # Shifted, scaled and rotated keypoints
        >>> transformed_keypoint_labels = transformed['keypoint_labels']  # Labels for transformed keypoints

    """

    _targets = ALL_GEOMETRIC_TARGETS
    _applied_replay_class = Affine

    class InitSchema(BaseTransformInitSchema):
        shift_range: tuple[float, float]
        scale_range: tuple[float, float]
        rotate_range: tuple[float, float]
        interpolation: InterpolationType

        border_mode: BorderModeType

        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float

        shift_range_x: tuple[float, float] | None
        shift_range_y: tuple[float, float] | None
        rotate_method: Literal["largest_box", "ellipse"]
        mask_interpolation: InterpolationType

        @model_validator(mode="after")
        def _check_shift_range(self) -> Self:
            bounds = -1, 1
            if self.shift_range_x is None:
                self.shift_range_x = self.shift_range
            check_range(self.shift_range_x, *bounds, "shift_range_x")
            if self.shift_range_y is None:
                self.shift_range_y = self.shift_range
            check_range(self.shift_range_y, *bounds, "shift_range_y")

            return self

        @field_validator("scale_range")
        @classmethod
        def _check_scale_range(
            cls,
            value: tuple[float, float],
            info: ValidationInfo,
        ) -> tuple[float, float]:
            bounds = 0, float("inf")
            result = (1.0 + value[0], 1.0 + value[1])
            check_range(result, *bounds, str(info.field_name))
            return result

    def __init__(
        self,
        shift_range: tuple[float, float] = (-0.0625, 0.0625),
        scale_range: tuple[float, float] = (-0.1, 0.1),
        rotate_range: tuple[float, float] = (-45, 45),
        interpolation: InterpolationType = CV2_INTER_LINEAR,
        border_mode: BorderModeType = CV2_BORDER_CONSTANT,
        shift_range_x: tuple[float, float] | None = None,
        shift_range_y: tuple[float, float] | None = None,
        rotate_method: Literal["largest_box", "ellipse"] = "largest_box",
        mask_interpolation: InterpolationType = CV2_INTER_NEAREST,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 0.5,
    ):
        translate_percent = {
            "x": shift_range if shift_range_x is None else shift_range_x,
            "y": shift_range if shift_range_y is None else shift_range_y,
        }
        super().__init__(
            scale=scale_range,
            translate_percent=translate_percent,
            rotate=rotate_range,
            shear=(0, 0),
            interpolation=interpolation,
            mask_interpolation=mask_interpolation,
            fill=fill,
            fill_mask=fill_mask,
            border_mode=border_mode,
            fit_output=False,
            keep_ratio=True,
            rotate_method=rotate_method,
            p=p,
        )
        self.shift_range_x = shift_range_x
        self.shift_range_y = shift_range_y

        self.scale_range = scale_range
        self.rotate_range = rotate_range
        self.border_mode = border_mode
        self.fill = fill
        self.fill_mask = fill_mask

    def get_transform_init_args(self) -> dict[str, Any]:
        return {
            "shift_range_x": self.shift_range_x,
            "shift_range_y": self.shift_range_y,
            "scale_range": (self.scale_range[0] - 1.0, self.scale_range[1] - 1.0),
            "rotate_range": self.rotate_range,
            "interpolation": self.interpolation,
            "border_mode": self.border_mode,
            "fill": self.fill,
            "fill_mask": self.fill_mask,
            "rotate_method": self.rotate_method,
            "mask_interpolation": self.mask_interpolation,
        }


def _materialize_grid_elastic_params(
    params: Mapping[str, Any],
    _targets: TargetSet,
    _transform: BasicTransform,
) -> Mapping[str, Any]:
    return {**params, "generated_mesh": prepare_grid_elastic_geometry(params["generated_mesh"])}


def _grid_elastic_pull_map(generated_mesh: Any, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the seam-marked (map_x, map_y) pull map of a GridElasticDeform mesh over a (height, width) frame."""
    map_x = np.full((height, width), np.nan, dtype=np.float32)
    map_y = np.full_like(map_x, np.nan)
    owner = np.full((height, width), -1, dtype=np.int32)
    geometry = prepare_grid_elastic_geometry(generated_mesh)
    # Both triangles of a split cell share an owner: the map is continuous across their diagonal.
    for cell_index, matrix, contour in zip(
        geometry.cell_indices,
        geometry.matrices,
        geometry.destination_contours,
        strict=True,
    ):
        try:
            inverse = np.asarray(np.linalg.inv(np.asarray(matrix, dtype=np.float32)), dtype=np.float32)
        except np.linalg.LinAlgError:
            continue
        polygon = contour.astype(np.int32, copy=False)
        # A cell only owns pixels inside its contour, so projection and rasterization run on its clipped bounds.
        left, top, box_width, box_height = cv2.boundingRect(polygon)
        right, bottom = min(left + box_width, width), min(top + box_height, height)
        left, top = max(left, 0), max(top, 0)
        if right <= left or bottom <= top:
            continue
        window = (slice(top, bottom), slice(left, right))
        source_x, source_y, finite = _project_points_2d(
            inverse,
            np.arange(left, right, dtype=np.float32)[np.newaxis, :],
            np.arange(top, bottom, dtype=np.float32)[:, np.newaxis],
        )
        cell_mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
        cv2.fillConvexPoly(cell_mask, polygon - np.array([left, top], dtype=np.int32), 1)
        active = (cell_mask != 0) & finite
        map_x[window][active] = source_x[active]
        map_y[window][active] = source_y[active]
        owner[window][active] = cell_index
    map_x, map_y = _mark_pull_map_seams(map_x, map_y, owner)
    return map_x, map_y


class GridElasticDeform(DualTransform):
    """Elastic deformations via a grid: displace control points and interpolate. num_grid_xy
    and magnitude control density and strength. Good for local stretching.

    This transformation overlays a grid on the input and applies random displacements to the grid points,
    resulting in local elastic distortions. The granularity and intensity of the distortions can be
    controlled using the dimensions of the overlaying distortion grid and the magnitude parameter.


    Args:
        num_grid_xy (tuple[int, int]): Number of grid cells along the width and height.
            Specified as (grid_width, grid_height). Each value must be greater than 1.
        magnitude (int): Maximum pixel-wise displacement for distortion. Must be greater than 0.
        interpolation (int): Interpolation method to be used for the image transformation.
            Default: cv2.INTER_LINEAR
        mask_interpolation (int): Interpolation method to be used for mask transformation.
            Default: cv2.INTER_NEAREST
        p (float): Probability of applying the transform. Default: 1.0.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb
    Number of channels:
        Any

    Note:
        Raster targets repeat the edge pixel where a cell samples past the source frame.
        A large magnitude relative to the cell size can make a destination cell concave, folded or flat.
        Such a cell is mapped as two affine triangles.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> bboxes = np.array([[10, 10, 50, 50], [40, 40, 80, 80]], dtype=np.float32)
        >>> bbox_labels = [1, 2]
        >>> keypoints = np.array([[20, 30], [60, 70]], dtype=np.float32)
        >>> keypoint_labels = [0, 1]
        >>>
        >>> # Define transform with parameters as tuples when possible
        >>> transform = A.Compose([
        ...     A.GridElasticDeform(
        ...         num_grid_xy=(4, 4),
        ...         magnitude=10,
        ...         interpolation=cv2.INTER_LINEAR,
        ...         mask_interpolation=cv2.INTER_NEAREST,
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']),
        ...    keypoint_params=A.KeypointParams(coord_format='xy', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> transformed_image = transformed['image']      # Elastically deformed image
        >>> transformed_mask = transformed['mask']        # Elastically deformed mask
        >>> transformed_bboxes = transformed['bboxes']    # Elastically deformed bounding boxes
        >>> transformed_bbox_labels = transformed['bbox_labels']  # Labels for transformed bboxes
        >>> transformed_keypoints = transformed['keypoints']  # Elastically deformed keypoints
        >>> transformed_keypoint_labels = transformed['keypoint_labels']  # Labels for transformed keypoints

    Note:
        This transformation is particularly useful for data augmentation in medical imaging
        and other domains where elastic deformations can simulate realistic variations.

    """

    _targets = ALL_GEOMETRIC_TARGETS
    _runtime_param_materializer = staticmethod(_materialize_grid_elastic_params)

    class InitSchema(BaseTransformInitSchema):
        num_grid_xy: Annotated[tuple[int, int], AfterValidator(check_range_bounds(1, None))]
        magnitude: int = Field(gt=0)
        interpolation: InterpolationType
        mask_interpolation: InterpolationType

    def __init__(
        self,
        num_grid_xy: tuple[int, int],
        magnitude: int,
        interpolation: InterpolationType = CV2_INTER_LINEAR,
        mask_interpolation: InterpolationType = CV2_INTER_NEAREST,
        p: float = 1.0,
    ):
        super().__init__(p=p)
        self.num_grid_xy = num_grid_xy
        self.magnitude = magnitude
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation

    @staticmethod
    def _generate_mesh(polygons: np.ndarray, dimensions: np.ndarray) -> np.ndarray:
        return np.hstack((dimensions.reshape(-1, 4), polygons))

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        image_shape = targets.require_aligned_spatial_shape(2)

        # Replace calculate_grid_dimensions with split_uniform_grid
        tiles = fgeometric.split_uniform_grid(
            image_shape,
            self.num_grid_xy,
            sampling.random_generator,
        )

        dimensions = np.array(
            [
                [
                    tile[1],
                    tile[0],
                    tile[3],
                    tile[2],
                ]  # Reorder to [x_min, y_min, x_max, y_max]
                for tile in tiles
            ],
        ).reshape(
            (*self.num_grid_xy[::-1], 4),
        )  # Reshape to (grid_height, grid_width, 4)

        polygons = fgeometric.generate_distorted_grid_polygons(
            dimensions,
            self.magnitude,
            sampling.random_generator,
        )

        generated_mesh = self._generate_mesh(polygons, dimensions)

        return SampledParams(params={"generated_mesh": generated_mesh})

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        generated_mesh: GridElasticGeometry,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        result = fgeometric.distort_image(img, generated_mesh, self.interpolation)
        return fgeometric.clip_if_interpolation_can_overshoot(result, self.interpolation, source=img)

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        generated_mesh: GridElasticGeometry,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fgeometric.distort_image(mask, generated_mesh, self.mask_interpolation)

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        generated_mesh: GridElasticGeometry,
        shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        bboxes_denorm = denormalize_bboxes(bboxes, shape[:2])
        return normalize_bboxes(
            fgeometric.bbox_distort_image(
                bboxes_denorm,
                generated_mesh,
                shape[:2],
            ),
            shape[:2],
        )

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        generated_mesh: GridElasticGeometry,
        shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        return fgeometric.distort_image_keypoints(
            keypoints,
            generated_mesh,
            shape[:2],
        )

    def _apply_vector_field_target(self, target: str, field: np.ndarray, **params: Any) -> np.ndarray:
        height, width = field.shape[-3:-1] if field.ndim == 4 else field.shape[:2]
        map_x, map_y = _grid_elastic_pull_map(params["generated_mesh"], height, width)
        return warp_vector_field_from_pull_map_2d(field, map_x, map_y, semantics=target)


class RandomGridShuffle(DualTransform):
    """Split image into a grid and randomly permute cells; same shuffle for all targets.
    Grid size from grid (e.g. (3, 3)). Breaks global layout, keeps local content.

    Args:
        grid (tuple[int, int]): Size of the grid for splitting the image into cells. Each cell is shuffled randomly.
            For example, (3, 3) will divide the image into a 3x3 grid, resulting in 9 cells to be shuffled.
            Default: (3, 3)
        p (float): Probability that the transform will be applied. Should be in the range [0, 1].
            Default: 0.5

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb
    Note:
        - This transform maintains consistency across all targets. If applied to an image and its corresponding
          mask or keypoints, the same shuffling will be applied to all.
        - The number of cells in the grid should be at least 2 (i.e., grid should be at least (1, 2), (2, 1), or (2, 2))
          for the transform to have any effect.
        - Keypoints are moved along with their corresponding grid cell.
        - This transform could be useful when only micro features are important for the model, and memorizing
          the global structure could be harmful. For example:
          - Identifying the type of cell phone used to take a picture based on micro artifacts generated by
            phone post-processing algorithms, rather than the semantic features of the photo.
            See more at https://ieeexplore.ieee.org/abstract/document/8622031
          - Identifying stress, glucose, hydration levels based on skin images.

    Mathematical Formulation:
        1. The image is divided into a grid of size (m, n) as specified by the 'grid' parameter.
        2. A random permutation P of integers from 0 to (m*n - 1) is generated.
        3. Each cell in the grid is assigned a number from 0 to (m*n - 1) in row-major order.
        4. The cells are then rearranged according to the permutation P.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> bboxes = np.array([[10, 10, 50, 50], [40, 40, 80, 80]], dtype=np.float32)
        >>> bbox_labels = [1, 2]
        >>> keypoints = np.array([[20, 30], [60, 70]], dtype=np.float32)
        >>> keypoint_labels = [0, 1]
        >>>
        >>> # Define transform with grid as a tuple
        >>> transform = A.Compose([
        ...     A.RandomGridShuffle(grid=(3, 3), p=1.0),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']),
        ...    keypoint_params=A.KeypointParams(coord_format='xy', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> transformed_image = transformed['image']     # Grid-shuffled image
        >>> transformed_mask = transformed['mask']       # Grid-shuffled mask
        >>> transformed_bboxes = transformed['bboxes']   # Grid-shuffled bounding boxes
        >>> transformed_keypoints = transformed['keypoints']  # Grid-shuffled keypoints
        >>>
        >>> # Visualization example with a simpler grid
        >>> simple_image = np.array([
        ...     [1, 1, 1, 2, 2, 2],
        ...     [1, 1, 1, 2, 2, 2],
        ...     [1, 1, 1, 2, 2, 2],
        ...     [3, 3, 3, 4, 4, 4],
        ...     [3, 3, 3, 4, 4, 4],
        ...     [3, 3, 3, 4, 4, 4]
        ... ])
        >>> simple_transform = A.RandomGridShuffle(grid=(2, 2), p=1.0)
        >>> simple_result = simple_transform(image=simple_image)
        >>> simple_transformed = simple_result['image']
        >>> # The result could look like:
        >>> # array([[4, 4, 4, 2, 2, 2],
        >>> #        [4, 4, 4, 2, 2, 2],
        >>> #        [4, 4, 4, 2, 2, 2],
        >>> #        [3, 3, 3, 1, 1, 1],
        >>> #        [3, 3, 3, 1, 1, 1],
        >>> #        [3, 3, 3, 1, 1, 1]])

    """

    class InitSchema(BaseTransformInitSchema):
        grid: Annotated[tuple[int, int], AfterValidator(check_range_bounds(1, None))]

    _targets = ALL_GEOMETRIC_TARGETS

    def __init__(
        self,
        grid: tuple[int, int] = (3, 3),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.grid = grid

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        tiles: np.ndarray,
        mapping: list[int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fgeometric.swap_tiles_on_image(img, tiles, mapping)

    def _apply_vector_field_target(
        self,
        target: str,
        field: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        tiles = params["tiles"]
        mapping = params["mapping"]
        result = _shuffle_vector_field_2d(field, target, tiles, mapping)
        return field if result is field else restore_vector_field_dtype(result, field.dtype)

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        tiles: np.ndarray,
        mapping: list[int],
        shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        image_shape = shape[:2]
        bboxes_denorm = denormalize_bboxes(bboxes, image_shape)
        processor = cast("BboxProcessor", self.get_processor("bboxes"))
        if processor is None:
            return bboxes
        bbox_type = processor.params.bbox_type
        bboxes_returned = fgeometric.bboxes_grid_shuffle(
            bboxes_denorm,
            tiles,
            mapping,
            image_shape,
            min_area=processor.params.min_area,
            min_visibility=processor.params.min_visibility,
            bbox_type=bbox_type,
        )
        return normalize_bboxes(bboxes_returned, image_shape)

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        tiles: np.ndarray,
        mapping: list[int],
        **params: Any,
    ) -> np.ndarray:
        return fgeometric.swap_tiles_on_keypoints(keypoints, tiles, mapping)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        image_shape = targets.require_aligned_spatial_shape(2)

        original_tiles = fgeometric.split_uniform_grid(
            image_shape,
            self.grid,
            sampling.random_generator,
        )
        shape_groups = fgeometric.create_shape_groups(original_tiles)
        mapping = fgeometric.shuffle_tiles_within_shape_groups(
            shape_groups,
            sampling.random_generator,
        )

        return SampledParams(params={"tiles": original_tiles, "mapping": mapping})


class Morphological(DualTransform):
    """Dilation or erosion with a structuring element (scale). For document scans: dilation
    fills gaps in text; erosion removes noise. Operation and scale per call.

    Morphological operations modify the structure of the image.
    Dilation expands the white (foreground) regions in a binary or grayscale image, while erosion shrinks them.
    These operations are beneficial in document processing, for example:
    - Dilation helps in closing up gaps within text or making thin lines thicker,
        enhancing legibility for OCR (Optical Character Recognition).
    - Erosion can remove small white noise and detach connected objects,
        making the structure of larger objects more pronounced.

    Args:
        scale (tuple[int, int]): Fixed (width, height) of the elliptical structuring element. It is not a
            sampling range: every call uses the same kernel. Default: (2, 3).
        operation (Literal['erosion', 'dilation']): The morphological operation to apply.
            Default is 'dilation'.
        p (float, optional): The probability of applying this transformation. Default is 0.5.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb
    References:
        Nougat: https://github.com/facebookresearch/nougat

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Create a document-like binary image with text
        >>> image = np.ones((200, 500), dtype=np.uint8) * 255  # White background
        >>> # Add some "text" (black pixels)
        >>> cv2.putText(image, "Document Text", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        >>> # Add some "noise" (small black dots)
        >>> for _ in range(50):
        ...     x, y = np.random.randint(0, image.shape[1]), np.random.randint(0, image.shape[0])
        ...     cv2.circle(image, (x, y), 1, 0, -1)
        >>>
        >>> # Create a mask representing text regions
        >>> mask = np.zeros_like(image)
        >>> mask[image < 128] = 1  # Binary mask where text exists
        >>>
        >>> # Example 1: Apply dilation to thicken text and fill gaps
        >>> dilation_transform = A.Morphological(
        ...     scale=(3, 3),          # Width and height of the structuring element
        ...     operation="dilation",  # Expand white regions (or black if inverted)
        ...     p=1.0                  # Always apply
        ... )
        >>> result = dilation_transform(image=image, mask=mask)
        >>> dilated_image = result['image']    # Text is thicker, gaps are filled
        >>> dilated_mask = result['mask']      # Mask is expanded around text regions
        >>>
        >>> # Example 2: Apply erosion to thin text or remove noise
        >>> erosion_transform = A.Morphological(
        ...     scale=(2, 3),          # Width and height of the structuring element
        ...     operation="erosion",   # Shrink white regions (or expand black if inverted)
        ...     p=1.0                  # Always apply
        ... )
        >>> result = erosion_transform(image=image, mask=mask)
        >>> eroded_image = result['image']     # Text is thinner, small noise may be removed
        >>> eroded_mask = result['mask']       # Mask is contracted around text regions
        >>>
        >>> # Note: For document processing, dilation often helps enhance readability for OCR
        >>> # while erosion can help remove noise or separate connected components

    """

    _targets = ALL_TARGETS
    _skip_when_vector_fields_present = True
    _sampling_spatial_rank = None
    _replay_reference_shape = (2, "shape")

    class InitSchema(BaseTransformInitSchema):
        scale: Annotated[
            tuple[int, int],
            AfterValidator(check_range_bounds(1, None)),
        ]
        operation: Literal["erosion", "dilation"]

    def __init__(
        self,
        scale: tuple[int, int] = (2, 3),
        operation: Literal["erosion", "dilation"] = "dilation",
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.scale = scale
        self.operation = operation

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        kernel: np.ndarray,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fgeometric.morphology(img, kernel, self.operation)

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        kernel: np.ndarray,
        shape: tuple[int, int],
        bbox_type: Literal["hbb", "obb"],
        **params: Any,
    ) -> np.ndarray:
        image_shape = shape

        denormalized_boxes = denormalize_bboxes(bboxes, image_shape)

        result = fgeometric.bboxes_morphology(
            denormalized_boxes,
            kernel,
            self.operation,
            image_shape,
            bbox_type=bbox_type,
        )

        return normalize_bboxes(result, image_shape)

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        return keypoints

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        return SampledParams(
            params={
                "kernel": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, self.scale),
            }
        )
