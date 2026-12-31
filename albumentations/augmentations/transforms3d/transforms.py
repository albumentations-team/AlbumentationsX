"""Module containing 3D transformation classes for volumetric data augmentation.

This module provides a collection of transformation classes designed specifically for
3D volumetric data (such as medical CT/MRI scans). These transforms can manipulate properties
such as spatial dimensions, apply dropout effects, and perform symmetry operations on
3D volume data, masks, and keypoints. Each transformation inherits from a base transform
interface and implements specific 3D augmentation logic.
"""

import math
from collections.abc import Mapping
from itertools import permutations, product
from typing import Annotated, Any, ClassVar, Final, Literal, Self, cast

import numpy as np
import torch
from albucore import ImageInputT, flip_volume
from pydantic import AfterValidator, NonNegativeInt, field_validator, model_validator

from albumentations.augmentations.crops._sampling import SamplingMethod, sample_3d_crop_shape
from albumentations.augmentations.geometric import functional as fgeometric
from albumentations.augmentations.geometric._functional_vector_fields import (
    reorient_vector_field,
    restore_vector_field_dtype,
    warp_vector_field_from_pull_grid_3d,
)
from albumentations.augmentations.transforms3d import functional as f3d
from albumentations.augmentations.transforms3d.functional import _filter_keypoints_in_holes3d
from albumentations.core.invocation import SamplingContext
from albumentations.core.keypoints_utils import KeypointsProcessor
from albumentations.core.pydantic import check_range_bounds, nondecreasing
from albumentations.core.transform_params import SampledParams, SampledParamsError, TargetSet
from albumentations.core.transforms_interface import (
    BaseTransformInitSchema,
    BasicTransform,
    Transform3D,
    VolumeOnlyTransform,
)
from albumentations.core.type_definitions import (
    C4_INVERSE,
    CV2_BORDER_CONSTANT,
    CV2_INTER_LINEAR,
    CV2_INTER_NEAREST,
    VECTOR_FIELD_3D_TARGET_NAMES,
    VOLUME_GEOMETRIC_TARGETS,
    C4GroupElement,
    VolumeType,
    c4_group_elements,
)

__all__ = [
    "Affine3D",
    "CenterCrop3D",
    "ClipPercentiles",
    "CoarseDropout3D",
    "CoarseShuffle3D",
    "CubicSymmetry",
    "ElasticTransform3D",
    "FixedMeanContrast",
    "Flip3D",
    "GridShuffle3D",
    "Pad3D",
    "PadIfNeeded3D",
    "PatchSwap3D",
    "RandomCrop3D",
    "RandomResizedCrop3D",
    "RandomRotate90_3D",
    "Resize3D",
    "StdShiftIntensity",
    "TransposeAxes3D",
]

NUM_DIMENSIONS: Final = 3
AxisIndex3D = Literal[0, 1, 2]
AxisOrder3D = tuple[AxisIndex3D, AxisIndex3D, AxisIndex3D]
AxisPair3D = tuple[AxisIndex3D, AxisIndex3D]
RotationCount3D = Literal[0, 1, 2, 3]
AxisName3D = Literal["x", "y", "z"]
AxisRange3D = Annotated[tuple[float, float], AfterValidator(nondecreasing)]
PositiveAxisRange3D = Annotated[
    tuple[float, float],
    AfterValidator(check_range_bounds(0, None, min_inclusive=False)),
    AfterValidator(nondecreasing),
]
AxisRanges3D = dict[AxisName3D, AxisRange3D]
PositiveAxisRanges3D = dict[AxisName3D, PositiveAxisRange3D]
DEFAULT_ROTATION_AXIS_PAIRS: tuple[AxisPair3D, ...] = ((0, 1), (0, 2), (1, 2))
SPATIAL_AXES_3D: tuple[AxisIndex3D, ...] = (0, 1, 2)
AXIS_NAMES_3D: tuple[AxisName3D, ...] = ("x", "y", "z")


def _sampling_volume_shape(targets: TargetSet) -> tuple[int, int, int]:
    return targets.require_aligned_spatial_shape(NUM_DIMENSIONS)


def _reference_volume_shape(targets: TargetSet) -> tuple[int, int, int]:
    shape = targets.reference_spatial_shape(NUM_DIMENSIONS)
    if shape is None:
        raise SampledParamsError("transform sampling requires a spatial target")
    return shape


_CUBE_AXIS_PROBE = np.empty((2, 2, 2), dtype=np.uint8)
_XYZ_AXIS_BY_STRIDE = {1: 1, 2: 2, 4: 3, -1: -1, -2: -2, -4: -3}


def _apply_reindexed_vector_field_3d(
    field: np.ndarray,
    reindexed_probe: np.ndarray,
) -> np.ndarray:
    # Unique strides identify the source XYZ axes and their signs even for singleton field axes.
    component_order = tuple(_XYZ_AXIS_BY_STRIDE[stride] for stride in reversed(reindexed_probe.strides))
    return reorient_vector_field(field, component_order, spatial_rank=3)


def _reindex_vector_field_tiles_3d(
    field: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    source_to_destination = np.empty(len(mapping), dtype=np.intp)
    result = np.empty(field.shape, dtype=np.float32)
    for destination_index, source_index in enumerate(mapping):
        source_to_destination[source_index] = destination_index
        dest_z0, dest_y0, dest_x0, dest_z1, dest_y1, dest_x1 = (int(value) for value in tiles[destination_index])
        src_z0, src_y0, src_x0, src_z1, src_y1, src_x1 = (int(value) for value in tiles[source_index])
        result[dest_z0:dest_z1, dest_y0:dest_y1, dest_x0:dest_x1] = field[
            src_z0:src_z1,
            src_y0:src_y1,
            src_x0:src_x1,
        ].astype(np.float32, copy=False)
    return result, source_to_destination


def _tile_boundary_mask_3d(
    points_x: np.ndarray,
    points_y: np.ndarray,
    points_z: np.ndarray,
    matches: np.ndarray,
    tile: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    depth, height, width = shape
    z0, y0, x0, z1, y1, x1 = (int(value) for value in tile)
    ambiguous = np.zeros(matches.shape, dtype=bool)
    for coordinate, lower, upper, length in (
        (points_x, x0, x1, width),
        (points_y, y0, y1, height),
        (points_z, z0, z1, depth),
    ):
        if lower > 0:
            ambiguous |= matches & (np.abs(coordinate - (lower - 0.5)) <= 1e-4)
        if upper < length:
            ambiguous |= matches & (np.abs(coordinate - (upper - 0.5)) <= 1e-4)
    return ambiguous


def _map_tile_endpoints_3d(
    endpoint_x: np.ndarray,
    endpoint_y: np.ndarray,
    endpoint_z: np.ndarray,
    valid: np.ndarray,
    tiles: np.ndarray,
    source_to_destination: np.ndarray,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mapped_x = np.full(endpoint_x.shape, np.nan, dtype=np.float32)
    mapped_y = np.full_like(mapped_x, np.nan)
    mapped_z = np.full_like(mapped_x, np.nan)
    assigned = np.zeros(endpoint_x.shape, dtype=bool)
    ambiguous = np.zeros(endpoint_x.shape, dtype=bool)
    for source_index, tile in enumerate(tiles):
        z0, y0, x0, z1, y1, x1 = (int(value) for value in tile)
        matches = valid & (endpoint_x >= x0 - 0.5) & (endpoint_x < x1 - 0.5)
        matches &= (endpoint_y >= y0 - 0.5) & (endpoint_y < y1 - 0.5)
        matches &= (endpoint_z >= z0 - 0.5) & (endpoint_z < z1 - 0.5)
        if not matches.any():
            continue
        dest_z0, dest_y0, dest_x0, _, _, _ = (int(value) for value in tiles[int(source_to_destination[source_index])])
        mapped_x[matches] = np.float32(dest_x0) + endpoint_x[matches] - np.float32(x0)
        mapped_y[matches] = np.float32(dest_y0) + endpoint_y[matches] - np.float32(y0)
        mapped_z[matches] = np.float32(dest_z0) + endpoint_z[matches] - np.float32(z0)
        assigned |= matches
        ambiguous |= _tile_boundary_mask_3d(endpoint_x, endpoint_y, endpoint_z, matches, tile, shape)
    return mapped_x, mapped_y, mapped_z, valid & assigned & ~ambiguous


def _shuffle_displacement_tiles_3d(
    field: np.ndarray,
    result: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
    source_to_destination: np.ndarray,
) -> np.ndarray:
    depth, height, width = field.shape[:3]
    for destination_index, source_index in enumerate(mapping):
        z0, y0, x0, z1, y1, x1 = (int(value) for value in tiles[destination_index])
        src_z0, src_y0, src_x0, _, _, _ = (int(value) for value in tiles[source_index])
        destination_slice = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        tile_depth, tile_height, tile_width = result[destination_slice].shape[:3]
        local_z = np.arange(tile_depth, dtype=np.float32).reshape(-1, 1, 1)
        local_y = np.arange(tile_height, dtype=np.float32).reshape(1, -1, 1)
        local_x = np.arange(tile_width, dtype=np.float32).reshape(1, 1, -1)
        query_x, query_y, query_z = local_x + x0, local_y + y0, local_z + z0
        tile_field = result[destination_slice]
        endpoint_x = local_x + src_x0 + tile_field[..., 0]
        endpoint_y = local_y + src_y0 + tile_field[..., 1]
        endpoint_z = local_z + src_z0 + tile_field[..., 2]
        valid = np.isfinite(tile_field).all(axis=-1)
        valid &= (endpoint_x >= -0.5) & (endpoint_x < width - 0.5)
        valid &= (endpoint_y >= -0.5) & (endpoint_y < height - 0.5)
        valid &= (endpoint_z >= -0.5) & (endpoint_z < depth - 0.5)
        mapped_x, mapped_y, mapped_z, valid = _map_tile_endpoints_3d(
            endpoint_x,
            endpoint_y,
            endpoint_z,
            valid,
            tiles,
            source_to_destination,
            (depth, height, width),
        )
        tile_field[..., 0] = mapped_x - query_x
        tile_field[..., 1] = mapped_y - query_y
        tile_field[..., 2] = mapped_z - query_z
        tile_field[~valid] = np.nan
    return result


def _invalidate_shuffle_tile_faces_3d(result: np.ndarray, tiles: np.ndarray) -> np.ndarray:
    depth, height, width = result.shape[:3]
    for tile in tiles:
        z0, y0, x0, z1, y1, x1 = (int(value) for value in tile)
        tile_result = result[z0:z1, y0:y1, x0:x1]
        if z0 > 0:
            tile_result[0, ...] = np.nan
        if z1 < depth:
            tile_result[-1, ...] = np.nan
        if y0 > 0:
            tile_result[:, 0, ...] = np.nan
        if y1 < height:
            tile_result[:, -1, ...] = np.nan
        if x0 > 0:
            tile_result[:, :, 0, :] = np.nan
        if x1 < width:
            tile_result[:, :, -1, :] = np.nan
    return result


def _shuffle_vector_field_3d(
    field: np.ndarray,
    tiles: np.ndarray,
    mapping: list[int],
    *,
    displacement: bool,
) -> np.ndarray:
    if tiles.size == 0 or mapping == list(range(len(mapping))):
        return field
    result, source_to_destination = _reindex_vector_field_tiles_3d(field, tiles, mapping)
    if displacement:
        return _shuffle_displacement_tiles_3d(field, result, tiles, mapping, source_to_destination)
    return _invalidate_shuffle_tile_faces_3d(result, tiles)


def _crop_3d(
    volume: VolumeType | torch.Tensor,
    crop_coords: tuple[int, int, int, int, int, int],
) -> VolumeType | torch.Tensor:
    if isinstance(volume, torch.Tensor):
        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
        return volume[:, z_min:z_max, y_min:y_max, x_min:x_max]
    return f3d.crop3d(volume, crop_coords)


class Affine3D(Transform3D):
    """Apply a sampled 3D affine mapping to volume and mask3d by rotating, scaling, and shifting
    voxel coordinates for robust medical-imaging augmentation.

    `Affine3D` resamples depth, height, and width jointly through Albucore `warp_affine3d`; it never treats depth as a
    batch axis. The output grid keeps the input `(D, H, W)` shape. It samples positive per-axis scales, rotations, and
    relative translations independently, then applies the same forward matrix to `volume`, `mask3d`, and `xyz`
    keypoints.

    Args:
        rotate_range (dict[str, tuple[float, float]]): Inclusive degree ranges around the `x`, `y`, and `z` axes.
            Axis names use the `(x, y, z)` voxel coordinate order. Default: all `(0.0, 0.0)`.
        scale_range (dict[str, tuple[float, float]]): Positive multiplicative scale ranges for `x`, `y`, and `z`.
            `1.0` leaves an axis unchanged. Default: all `(1.0, 1.0)`.
        translate_percent_range (dict[str, tuple[float, float]]): Relative translation ranges for `x`, `y`, and `z`.
            A value of `1.0` moves by the corresponding input-axis length. Default: all `(0.0, 0.0)`.
        interpolation (Literal[0, 1]): Volume interpolation: `cv2.INTER_NEAREST` or `cv2.INTER_LINEAR`.
            Default: `cv2.INTER_LINEAR`.
        mask_interpolation (Literal[0, 1]): `mask3d` interpolation: `cv2.INTER_NEAREST` or `cv2.INTER_LINEAR`.
            Default: `cv2.INTER_NEAREST`.
        border_mode (Literal[0, 1]): Border policy: `cv2.BORDER_CONSTANT` or `cv2.BORDER_REPLICATE`.
            Default: `cv2.BORDER_CONSTANT`.
        fill (tuple[float, ...] | float): Constant fill for volume channels when `border_mode` is constant.
            Default: `0`.
        fill_mask (tuple[float, ...] | float): Constant fill for `mask3d` when `border_mode` is constant.
            Default: `0`.
        p (float): Probability of applying the transform. Default: `0.5`.

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Notes:
        - Volume arrays are `(D, H, W, C)` and keypoints are `(x, y, z)`.
          The centred forward matrix applies scale, then x-, y-, and z-axis rotations, then translation. One sampled
          matrix is shared across all elements of a sampled transform.
        - Scale factors must be positive, so this transform does not sample reflections. Use `Flip3D` for reflections.
        - Transform parameters use voxel coordinates only; physical spacing, orientation, and affine metadata remain
          unchanged.

    Examples:
        >>> import albumentations as A
        >>> import cv2
        >>> import numpy as np
        >>> volume = np.random.default_rng(137).random((16, 64, 96, 1), dtype=np.float32)
        >>> mask3d = np.zeros((16, 64, 96), dtype=np.uint8)
        >>> keypoints = np.array([[48.0, 32.0, 8.0]], dtype=np.float32)
        >>> transform = A.Compose([
        ...     A.Affine3D(
        ...         rotate_range={"x": (-10.0, 10.0), "y": (-5.0, 5.0), "z": (-15.0, 15.0)},
        ...         scale_range={"x": (0.9, 1.1), "y": (0.9, 1.1), "z": (0.95, 1.05)},
        ...         translate_percent_range={"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05)},
        ...         interpolation=cv2.INTER_LINEAR,
        ...         mask_interpolation=cv2.INTER_NEAREST,
        ...         p=1.0,
        ...     ),
        ... ], keypoint_params=A.KeypointParams(coord_format="xyz"), strict=True)
        >>> result = transform(volume=volume, mask3d=mask3d, keypoints=keypoints)
        >>> result["volume"].shape, result["mask3d"].shape
        ((16, 64, 96, 1), (16, 64, 96))

    See Also:
        - `Resize3D`: Resize every spatial axis without sampling an affine matrix.
        - `RandomRotate90_3D`: Use exact right-angle rotations without interpolation.
        - `Flip3D`: Apply discrete axis reflections without resampling.

    Returns:
        dict[str, Any]: Augmented targets when the transform is executed through `Compose`.

    """

    _targets = VOLUME_GEOMETRIC_TARGETS

    class InitSchema(BaseTransformInitSchema):
        rotate_range: AxisRanges3D
        scale_range: PositiveAxisRanges3D
        translate_percent_range: AxisRanges3D
        interpolation: Literal[0, 1]
        mask_interpolation: Literal[0, 1]
        border_mode: Literal[0, 1]
        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float

        @model_validator(mode="after")
        def _validate_axis_ranges(self) -> Self:
            expected_axes = set(AXIS_NAMES_3D)
            for field_name, axis_ranges in (
                ("rotate_range", self.rotate_range),
                ("scale_range", self.scale_range),
                ("translate_percent_range", self.translate_percent_range),
            ):
                if set(axis_ranges) != expected_axes:
                    raise ValueError(f"{field_name} must define exactly the x, y, and z axes")
            return self

    def __init__(
        self,
        rotate_range: AxisRanges3D = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
        scale_range: PositiveAxisRanges3D = {"x": (1.0, 1.0), "y": (1.0, 1.0), "z": (1.0, 1.0)},
        translate_percent_range: AxisRanges3D = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
        interpolation: Literal[0, 1] = CV2_INTER_LINEAR,
        mask_interpolation: Literal[0, 1] = CV2_INTER_NEAREST,
        border_mode: Literal[0, 1] = CV2_BORDER_CONSTANT,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.rotate_range = rotate_range
        self.scale_range = scale_range
        self.translate_percent_range = translate_percent_range
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation
        self.border_mode = border_mode
        self.fill = fill
        self.fill_mask = fill_mask

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        source_shape = _sampling_volume_shape(targets)
        rotate = {axis: sampling.py_random.uniform(*self.rotate_range[axis]) for axis in AXIS_NAMES_3D}
        scale = {axis: sampling.py_random.uniform(*self.scale_range[axis]) for axis in AXIS_NAMES_3D}
        translate_percent = {
            axis: sampling.py_random.uniform(*self.translate_percent_range[axis]) for axis in AXIS_NAMES_3D
        }
        depth, height, width = source_shape
        translate = {
            "x": translate_percent["x"] * width,
            "y": translate_percent["y"] * height,
            "z": translate_percent["z"] * depth,
        }
        matrix = f3d.create_affine_transformation_matrix_3d(translate, scale, rotate, source_shape)

        sampling.applied_overrides.update(
            {
                "rotate_range": {axis: (rotate[axis], rotate[axis]) for axis in AXIS_NAMES_3D},
                "scale_range": {axis: (scale[axis], scale[axis]) for axis in AXIS_NAMES_3D},
                "translate_percent_range": {
                    axis: (translate_percent[axis], translate_percent[axis]) for axis in AXIS_NAMES_3D
                },
            },
        )
        return SampledParams(params={"matrix": matrix, "output_shape": source_shape})

    def apply_to_volume(
        self,
        volume: VolumeType | torch.Tensor,
        matrix: np.ndarray,
        output_shape: tuple[int, int, int],
        **params: Any,
    ) -> VolumeType:
        return cast(
            "VolumeType",
            f3d.affine_3d(volume, matrix, output_shape, self.interpolation, self.border_mode, self.fill),
        )

    def apply_to_mask3d(
        self,
        mask3d: VolumeType | torch.Tensor,
        matrix: np.ndarray,
        output_shape: tuple[int, int, int],
        **params: Any,
    ) -> VolumeType:
        return cast(
            "VolumeType",
            f3d.affine_3d(
                mask3d,
                matrix,
                output_shape,
                self.mask_interpolation,
                self.border_mode,
                self.fill_mask,
                is_mask=True,
            ),
        )

    def apply_to_volumes(
        self,
        volumes: Annotated[np.ndarray, torch.Tensor],
        matrix: np.ndarray,
        output_shape: tuple[int, int, int],
        **params: Any,
    ) -> np.ndarray | torch.Tensor:
        return f3d.affine_3d_batch(
            volumes,
            matrix,
            output_shape,
            self.interpolation,
            self.border_mode,
            self.fill,
        )

    def apply_to_masks3d(
        self,
        masks3d: Annotated[np.ndarray, torch.Tensor],
        matrix: np.ndarray,
        output_shape: tuple[int, int, int],
        **params: Any,
    ) -> np.ndarray | torch.Tensor:
        return f3d.affine_3d_batch(
            masks3d,
            matrix,
            output_shape,
            self.mask_interpolation,
            self.border_mode,
            self.fill_mask,
            is_mask=True,
        )

    def apply_to_keypoints(self, keypoints: np.ndarray, matrix: np.ndarray, **params: Any) -> np.ndarray:
        return f3d.keypoints_affine_3d(keypoints, matrix)


class ElasticTransform3D(Transform3D):
    """Apply a smooth bounded 3D elastic deformation from compact cubic control planes, useful for volumetric
    segmentation and anatomy-shape robustness.

    The transform samples XY, XZ, and YZ cubic B-spline coefficient planes, averages their embedded displacement
    fields, and resamples each raster target once through Albucore `remap3d`. The same compact field drives volume,
    `mask3d`, and XYZ keypoint geometry. `displacement_range` scales coefficients by the shortest active voxel-center
    span, so the policy transfers across volume sizes without a dense noise or smoothing pass.

    Volumes with spatial shape `(1, 1, 1)` are returned unchanged for every valid displacement range, without
    coefficient generation or resampling.

    Args:
        displacement_range (tuple[float, float]): Inclusive relative coefficient-radius range. Default: `(0.02, 0.05)`.
        control_grid_shape (tuple[int, int]): Cubic coefficient rows and columns for each plane. Default:
            `(7, 7)`.
        interpolation (Literal[0, 1]): Volume interpolation: `cv2.INTER_NEAREST` or `cv2.INTER_LINEAR`. Default:
            `cv2.INTER_LINEAR`.
        mask_interpolation (Literal[0, 1]): `mask3d` interpolation: `cv2.INTER_NEAREST` or `cv2.INTER_LINEAR`.
            Default: `cv2.INTER_NEAREST`.
        border_mode (Literal[0, 1]): Border policy: `cv2.BORDER_CONSTANT` or `cv2.BORDER_REPLICATE`. Default:
            `cv2.BORDER_CONSTANT`.
        fill (tuple[float, ...] | float): Constant fill for volume channels. Default: `0`.
        fill_mask (tuple[float, ...] | float): Constant fill for `mask3d`. Default: `0`.
        p (float): Probability of applying the transform. Default: `0.5`.

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Notes:
        - The constructor enforces `2 * high * sqrt((rows - 3)^2 + (columns - 3)^2) < 0.75`, which bounds the
          deformation's Lipschitz constant below one.
        - Replay stores compact coefficients and requires the same `(depth, height, width)` shape. Applied
          configuration fixes only the realized magnitude and samples fresh coefficient planes.
        - CPU Tensor volumes run natively for every channel count and retain their `(C, D, H, W)` layout.
        - This transform changes voxel-index coordinates. Physical spacing, orientation metadata, and 3D bounding
          boxes are outside its contract.

    See Also:
        - ElasticTransform: Applies the same bounded cubic field policy to 2D images and annotations.
        - Affine3D: Applies global rotation, scale, and translation when local elastic deformation is unnecessary.

    Examples:
        >>> import albumentations as A
        >>> import cv2
        >>> import numpy as np
        >>> volume = np.random.default_rng(137).random((16, 64, 96, 1), dtype=np.float32)
        >>> mask3d = np.zeros((16, 64, 96), dtype=np.uint8)
        >>> keypoints = np.array([[48.0, 32.0, 8.0]], dtype=np.float32)
        >>> keypoint_labels = [3]
        >>> transform = A.Compose([
        ...     A.ElasticTransform3D(
        ...         displacement_range=(0.02, 0.05),
        ...         control_grid_shape=(7, 7),
        ...         interpolation=cv2.INTER_LINEAR,
        ...         mask_interpolation=cv2.INTER_NEAREST,
        ...         p=1.0,
        ...     ),
        ... ], keypoint_params=A.KeypointParams(coord_format="xyz", label_fields=["keypoint_labels"]))
        >>> result = transform(
        ...     volume=volume,
        ...     mask3d=mask3d,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels,
        ... )
        >>> result["volume"].shape, result["mask3d"].shape, result["keypoint_labels"]
        ((16, 64, 96, 1), (16, 64, 96), [3])

    """

    _targets = VOLUME_GEOMETRIC_TARGETS

    class InitSchema(BaseTransformInitSchema):
        displacement_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0)),
            AfterValidator(nondecreasing),
        ]
        control_grid_shape: tuple[int, int]
        interpolation: Literal[0, 1]
        mask_interpolation: Literal[0, 1]
        border_mode: Literal[0, 1]
        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float

        @field_validator("control_grid_shape")
        @classmethod
        def _validate_control_grid_shape(cls, value: tuple[int, int]) -> tuple[int, int]:
            if len(value) != 2 or min(value) < 4:
                raise ValueError("control_grid_shape must contain two dimensions, each at least 4")
            return value

        @model_validator(mode="after")
        def _validate_topology_bound(self) -> Self:
            rows, columns = self.control_grid_shape
            high = self.displacement_range[1]
            bound = 2 * high * float(np.sqrt((rows - 3) ** 2 + (columns - 3) ** 2))
            if bound >= 0.75:
                raise ValueError(
                    "displacement_range and control_grid_shape violate the strict topology bound: "
                    "2 * high * sqrt((rows - 3)^2 + (columns - 3)^2) must be less than 0.75",
                )
            return self

    def __init__(
        self,
        displacement_range: tuple[float, float] = (0.02, 0.05),
        control_grid_shape: tuple[int, int] = (7, 7),
        interpolation: Literal[0, 1] = CV2_INTER_LINEAR,
        mask_interpolation: Literal[0, 1] = CV2_INTER_NEAREST,
        border_mode: Literal[0, 1] = CV2_BORDER_CONSTANT,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.displacement_range = displacement_range
        self.control_grid_shape = control_grid_shape
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation
        self.border_mode = border_mode
        self.fill = fill
        self.fill_mask = fill_mask

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        del params, data
        volume_shape = _sampling_volume_shape(targets)
        raster_target_count = sum(
            len(view.value) if view.canonical_type in {"volumes", "masks3d"} else 1
            for view in targets.ordered
            if view.canonical_type in {"volume", "volumes", "mask3d", "masks3d", *VECTOR_FIELD_3D_TARGET_NAMES}
        )
        low, high = self.displacement_range
        magnitude = low if low == high else sampling.py_random.uniform(low, high)
        sampling.applied_overrides["displacement_range"] = (magnitude, magnitude)
        if magnitude == 0 or volume_shape == (1, 1, 1):
            return SampledParams(
                params={
                    "sampler": f3d.ElasticTransform3DSampler({}, volume_shape, raster_target_count),
                }
            )

        shortest_active_span = min(axis_length - 1 for axis_length in volume_shape if axis_length > 1)
        coefficient_radius = magnitude * shortest_active_span
        control_coefficients = {
            plane: fgeometric.sample_elastic_control_coefficients(
                self.control_grid_shape,
                coefficient_radius,
                sampling.random_generator,
            ).tolist()
            for plane in ("xy", "xz", "yz")
        }
        return SampledParams(
            params={
                "sampler": f3d.ElasticTransform3DSampler(
                    control_coefficients,
                    volume_shape,
                    raster_target_count,
                ),
            }
        )

    def apply_to_volume(
        self,
        volume: VolumeType | torch.Tensor,
        sampler: Mapping[str, Any],
        **params: Any,
    ) -> VolumeType:
        return cast(
            "VolumeType",
            f3d.elastic_transform_3d(
                volume,
                sampler,
                self.interpolation,
                self.border_mode,
                self.fill,
            ),
        )

    def apply_to_mask3d(
        self,
        mask3d: VolumeType | torch.Tensor,
        sampler: Mapping[str, Any],
        **params: Any,
    ) -> VolumeType:
        return cast(
            "VolumeType",
            f3d.elastic_transform_3d(
                mask3d,
                sampler,
                self.mask_interpolation,
                self.border_mode,
                self.fill_mask,
                is_mask=True,
            ),
        )

    def _apply_vector_field_target(
        self,
        target: str,
        field: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        sampler = params["sampler"]
        if not sampler["control_coefficients"]:
            return field
        sampling_grid = getattr(sampler, "sampling_grid", None)
        uses_cached_grid = sampling_grid is not None
        if sampling_grid is None:
            sampling_grid = f3d.create_elastic_grid_3d(
                sampler["control_coefficients"],
                tuple(sampler["volume_shape"]),
            )
        try:
            return warp_vector_field_from_pull_grid_3d(
                field,
                sampling_grid,
                semantics=target,
                inverse_model=sampler["control_coefficients"] if target == "displacement3d" else None,
            )
        finally:
            if uses_cached_grid:
                release_sampling_grid = getattr(sampler, "release_sampling_grid", None)
                if callable(release_sampling_grid):
                    release_sampling_grid()

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        sampler: Mapping[str, Any],
        **params: Any,
    ) -> np.ndarray:
        control_coefficients = sampler["control_coefficients"]
        if not control_coefficients:
            return keypoints
        return f3d.remap_elastic_keypoints_3d(
            keypoints,
            control_coefficients,
            tuple(sampler["volume_shape"]),
        )


class Resize3D(Transform3D):
    """Resize a volume to a fixed `(depth, height, width)` shape, preserving all\
    channels, dtype, and its public layout intact.

    `Resize3D` resamples all three spatial axes together; depth is never treated as a
    batch axis. Single-volume intensity data and categorical masks use independently configurable
    interpolation. The routed Albucore backend supports only linear and nearest-neighbor
    interpolation, ensuring the same public contract for NumPy and CPU Tensor inputs.

    Args:
        size (tuple[int, int, int]): Target spatial shape in `(depth, height, width)` order.
        interpolation (Literal[0, 1]): Interpolation for a volume: `cv2.INTER_LINEAR` or
            `cv2.INTER_NEAREST`. Default: `cv2.INTER_LINEAR`.
        mask_interpolation (Literal[0, 1]): Interpolation for `mask3d`:
            `cv2.INTER_LINEAR` or `cv2.INTER_NEAREST`. Default: `cv2.INTER_NEAREST`.
        p (float): Probability of applying the transform. Default: `1.0`.

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Notes:
        - NumPy volume data use channel-last `(D, H, W, C)` layout. CPU Tensor volume data
          use channel-first `(C, D, H, W)` layout.
        - `uint8` output preserves dtype; linear resampling rounds and saturates to
          `[0, 255]`. Float32 output remains float32.
        - Keypoints use `(x, y, z)` order and scale from the voxel-grid origin by
          `(W2 / W1, H2 / H1, D2 / D1)`, matching the 2D resize convention.
        - This transform changes voxel-grid coordinates only. It does not update physical
          voxel spacing or orientation metadata.

    Examples:
        >>> import albumentations as A
        >>> import cv2
        >>> import numpy as np
        >>> volume = np.random.default_rng(137).random((16, 64, 96, 1), dtype=np.float32)
        >>> mask3d = np.zeros((16, 64, 96), dtype=np.uint8)
        >>> transform = A.Compose([
        ...     A.Resize3D(
        ...         size=(32, 128, 128),
        ...         interpolation=cv2.INTER_LINEAR,
        ...         mask_interpolation=cv2.INTER_NEAREST,
        ...     ),
        ... ])
        >>> result = transform(volume=volume, mask3d=mask3d)
        >>> result["volume"].shape, result["mask3d"].shape
        ((32, 128, 128, 1), (32, 128, 128))

    See Also:
        - `Affine3D`: Sample continuous rotations, scales, and translations while keeping the input output grid.

    """

    _targets = VOLUME_GEOMETRIC_TARGETS
    _sampling_spatial_rank = None
    _replay_reference_shape = (3, "source_shape")

    class InitSchema(BaseTransformInitSchema):
        size: Annotated[tuple[int, int, int], AfterValidator(check_range_bounds(1, None))]
        interpolation: Literal[0, 1]
        mask_interpolation: Literal[0, 1]

    def __init__(
        self,
        size: tuple[int, int, int],
        interpolation: Literal[0, 1] = CV2_INTER_LINEAR,
        mask_interpolation: Literal[0, 1] = CV2_INTER_NEAREST,
        p: float = 1.0,
    ):
        super().__init__(p=p)
        self.size = size
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        return SampledParams(params={"source_shape": _reference_volume_shape(targets)})

    def apply_to_volume(self, volume: VolumeType | torch.Tensor, **params: Any) -> VolumeType:
        return cast("VolumeType", f3d.resize_3d(volume, self.size, self.interpolation))

    def apply_to_mask3d(self, mask3d: VolumeType, **params: Any) -> VolumeType:
        return cast("VolumeType", f3d.resize_3d(mask3d, self.size, self.mask_interpolation))

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        source_shape: tuple[int, int, int],
        **params: Any,
    ) -> np.ndarray:
        return f3d.keypoints_scale_3d(keypoints, source_shape, self.size)


class RandomResizedCrop3D(Transform3D):
    """Crop a random feasible 3D region and resize it to a fixed volume shape for classification, sharing geometry
    across volumes, masks, and XYZ keypoints.

    The transform is intended for volume classification: it changes the sampled source
    field of view while always returning `size`. It applies the same crop and resize to
    `volume`, `mask3d`, and XYZ keypoints.

    Args:
        size (tuple[int, int, int]): Output `(depth, height, width)`.
        scale (tuple[float, float]): Inclusive range of source-volume fractions before
            integer rounding. Default: `(0.08, 1.0)`.
        ratio (float | None): Maximum allowed ratio of the largest crop edge to its
            smallest edge. `1.0` forces a cube. `None` fixes crop proportions to
            `size`. Default: `4 / 3`.
        interpolation (Literal[0, 1]): Volume interpolation: `cv2.INTER_LINEAR` or
            `cv2.INTER_NEAREST`. Default: `cv2.INTER_LINEAR`.
        mask_interpolation (Literal[0, 1]): `mask3d` interpolation: `cv2.INTER_LINEAR`
            or `cv2.INTER_NEAREST`. Default: `cv2.INTER_NEAREST`.
        p (float): Probability of applying the transform. Default: `1.0`.
        sampling_method (Literal["standard", "uniform_scale"]): `"standard"` preserves
            the conditional distribution of feasible uniform-volume and log-shape
            proposals. `"uniform_scale"` samples uniformly from feasible source volumes.
            Default: `"standard"`.

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Notes:
        - NumPy volumes use `(D, H, W)` or `(D, H, W, C)`; CPU tensors use `(C, D, H, W)`.
        - Keypoints use `(x, y, z)` voxel coordinates. Cropping shifts them before
          output-grid scaling.
        - The sampler draws directly from feasible crop geometry. It takes a centered
          crop only when no valid geometric region exists.
        - Voxel spacing, orientation, and other physical metadata remain unchanged.

    Examples:
        >>> import albumentations as A
        >>> import numpy as np
        >>> volume = np.random.default_rng(137).random((64, 128, 128, 1), dtype=np.float32)
        >>> transform = A.Compose([A.RandomResizedCrop3D(size=(32, 64, 64), p=1.0)], strict=True)
        >>> transform(volume=volume)["volume"].shape
        (32, 64, 64, 1)

    """

    _targets = VOLUME_GEOMETRIC_TARGETS

    class InitSchema(BaseTransformInitSchema):
        size: Annotated[tuple[int, int, int], AfterValidator(check_range_bounds(1, None))]
        scale: Annotated[tuple[float, float], AfterValidator(check_range_bounds(0, 1)), AfterValidator(nondecreasing)]
        ratio: float | None
        interpolation: Literal[0, 1]
        mask_interpolation: Literal[0, 1]
        sampling_method: SamplingMethod

        @field_validator("ratio")
        @classmethod
        def _validate_ratio(cls, value: float | None) -> float | None:
            if value is not None and (not math.isfinite(value) or value < 1.0):
                raise ValueError("ratio must be finite and at least 1, or None")
            return value

    def __init__(
        self,
        size: tuple[int, int, int],
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: float | None = 4.0 / 3.0,
        interpolation: Literal[0, 1] = CV2_INTER_LINEAR,
        mask_interpolation: Literal[0, 1] = CV2_INTER_NEAREST,
        p: float = 1.0,
        *,
        sampling_method: SamplingMethod = "standard",
    ):
        super().__init__(p=p)
        self.size = size
        self.scale = scale
        self.ratio = ratio
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation
        self.sampling_method = sampling_method

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        source_shape = _sampling_volume_shape(targets)
        source_depth, source_height, source_width = source_shape
        crop_shape = sample_3d_crop_shape(
            source_depth,
            source_height,
            source_width,
            self.size,
            self.scale,
            self.ratio,
            self.sampling_method,
            sampling.py_random,
        )
        if crop_shape is None:
            if self.ratio is None:
                output_depth, output_height, output_width = self.size
                depth_to_height = output_depth / output_height
                width_to_height = output_width / output_height
                crop_height = min(
                    source_height,
                    max(1, round(min(source_height, source_depth / depth_to_height, source_width / width_to_height))),
                )
                crop_depth = min(source_depth, max(1, round(depth_to_height * crop_height)))
                crop_width = min(source_width, max(1, round(width_to_height * crop_height)))
            else:
                smallest_axis = min(source_shape)
                crop_depth = min(source_depth, max(1, round(self.ratio * smallest_axis)))
                crop_height = min(source_height, max(1, round(self.ratio * smallest_axis)))
                crop_width = min(source_width, max(1, round(self.ratio * smallest_axis)))
            crop_shape = (crop_depth, crop_height, crop_width)
            z_start = (source_depth - crop_depth) // 2
            y_start = (source_height - crop_height) // 2
            x_start = (source_width - crop_width) // 2
        else:
            crop_depth, crop_height, crop_width = crop_shape
            z_start = int(sampling.py_random.random() * (source_depth - crop_depth + 1))
            y_start = int(sampling.py_random.random() * (source_height - crop_height + 1))
            x_start = int(sampling.py_random.random() * (source_width - crop_width + 1))

        crop_coords = (
            z_start,
            z_start + crop_depth,
            y_start,
            y_start + crop_height,
            x_start,
            x_start + crop_width,
        )
        sampling.applied_overrides["scale"] = (
            (crop_depth * crop_height * crop_width) / (source_depth * source_height * source_width),
        ) * 2
        return SampledParams(params={"crop_coords": crop_coords})

    def apply_to_volume(
        self,
        volume: VolumeType | torch.Tensor,
        crop_coords: tuple[int, int, int, int, int, int],
        **params: Any,
    ) -> VolumeType:
        return cast("VolumeType", f3d.resize_3d(_crop_3d(volume, crop_coords), self.size, self.interpolation))

    def apply_to_mask3d(
        self,
        mask3d: VolumeType | torch.Tensor,
        crop_coords: tuple[int, int, int, int, int, int],
        **params: Any,
    ) -> VolumeType:
        return cast("VolumeType", f3d.resize_3d(_crop_3d(mask3d, crop_coords), self.size, self.mask_interpolation))

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        crop_coords: tuple[int, int, int, int, int, int],
        **params: Any,
    ) -> np.ndarray:
        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
        cropped = fgeometric.shift_keypoints(keypoints, np.array([-x_min, -y_min, -z_min]))
        return f3d.keypoints_scale_3d(cropped, (z_max - z_min, y_max - y_min, x_max - x_min), self.size)


class _BaseCropAndPad3DInitSchema(BaseTransformInitSchema):
    pad_if_needed: bool
    fill: tuple[float, ...] | float
    fill_mask: tuple[float, ...] | float
    pad_position: Literal["center", "random"]


class BasePad3D(Transform3D):
    """Base class for 3D padding transforms. Common logic for volume data, masks, keypoints; fill, fill_mask.
    Subclasses implement sample_parameters.

    This class serves as a foundation for all 3D transforms that perform padding operations
    on volumetric data. It provides common functionality for padding 3D volume data, masks,
    and processing 3D keypoints during padding operations.

    The class handles different types of padding values (scalar or per-channel) and
    provides separate fill values for volume data and masks.

    Args:
        fill (tuple[float, ...] | float): Value to fill the padded voxels for volume data.
            Can be a single value for all channels or a tuple of values per channel.
        fill_mask (tuple[float, ...] | float): Value to fill the padded voxels for 3D masks.
            Can be a single value for all channels or a tuple of values per channel.
        p (float): Probability of applying the transform. Default: 1.0.

    Targets:
        volume, mask3d, keypoints

    Note:
        This is a base class and not intended to be used directly. Use its derivatives
        like Pad3D or PadIfNeeded3D instead, or create a custom padding transform
        by inheriting from this class.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> from albumentations.augmentations.transforms3d.transforms import BasePad3D
        >>> from albumentations.core.transform_params import SampledParams
        >>>
        >>> # Example of a custom padding transform inheriting from BasePad3D
        >>> class CustomPad3D(BasePad3D):
        ...     def __init__(self, padding_size: tuple[int, int, int] = (5, 5, 5), *args, **kwargs):
        ...         super().__init__(*args, **kwargs)
        ...         self.padding_size = padding_size
        ...
        ...     def sample_parameters(self, params, data, targets, sampling):
        ...         # Create symmetric padding: same amount on all sides of each dimension
        ...         pad_d, pad_h, pad_w = self.padding_size
        ...         padding = (pad_d, pad_d, pad_h, pad_h, pad_w, pad_w)
        ...         return SampledParams(params={"padding": padding})
        >>>
        >>> # Prepare sample data
        >>> volume = np.random.randint(0, 256, (10, 100, 100), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (10, 100, 100), dtype=np.uint8)    # (D, H, W)
        >>> keypoints = np.array([[20, 30, 5], [60, 70, 8]], dtype=np.float32)  # (x, y, z)
        >>> keypoint_labels = [1, 2]  # Labels for each keypoint
        >>>
        >>> # Use the custom transform in a pipeline
        >>> transform = A.Compose([
        ...     CustomPad3D(
        ...         padding_size=(2, 10, 10),
        ...         fill=0,
        ...         fill_mask=1,
        ...         p=1.0
        ...     )
        ... ], keypoint_params=A.KeypointParams(coord_format='xyz', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     volume=volume,
        ...     mask3d=mask3d,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> transformed_volume = transformed["volume"]           # Shape: (14, 120, 120)
        >>> transformed_mask3d = transformed["mask3d"]           # Shape: (14, 120, 120)
        >>> transformed_keypoints = transformed["keypoints"]     # Keypoints shifted by padding offsets
        >>> transformed_keypoint_labels = transformed["keypoint_labels"]  # Labels remain unchanged

    """

    _targets = VOLUME_GEOMETRIC_TARGETS

    class InitSchema(BaseTransformInitSchema):
        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float

    def __init__(
        self,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 1.0,
    ):
        super().__init__(p=p)
        self.fill = fill
        self.fill_mask = fill_mask

    def apply_to_volume(
        self,
        volume: VolumeType | torch.Tensor,
        padding: tuple[int, int, int, int, int, int],
        **params: Any,
    ) -> VolumeType:
        return cast(
            "VolumeType",
            f3d.pad_3d_with_params(
                volume=volume,
                padding=padding,
                value=self.fill,
            ),
        )

    def apply_to_mask3d(
        self,
        mask3d: VolumeType | torch.Tensor,
        padding: tuple[int, int, int, int, int, int],
        **params: Any,
    ) -> VolumeType:
        return cast(
            "VolumeType",
            f3d.pad_3d_with_params(
                volume=mask3d,
                padding=padding,
                value=cast("tuple[float, ...] | float", self.fill_mask),
            ),
        )

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        padding: tuple[int, int, int, int, int, int],
        **params: Any,
    ) -> np.ndarray:
        shift_vector = np.array([padding[4], padding[2], padding[0]])
        return fgeometric.shift_keypoints(keypoints, shift_vector)


class Pad3D(BasePad3D):
    """Add voxels around a 3D volume. Padding: int or per-side (depth, height, width); fill,
    fill_mask. For fixed-size batches or avoiding crop boundaries.

    Args:
        padding (int, tuple[int, int, int] or tuple[int, int, int, int, int, int]): Padding values. Can be:
            * int - pad all sides by this value
            * tuple[int, int, int] - symmetric padding (depth, height, width) where each value
              is applied to both sides of the corresponding dimension
            * tuple[int, int, int, int, int, int] - explicit padding per side in order:
              (depth_front, depth_back, height_top, height_bottom, width_left, width_right)

        fill (tuple[float, ...] | float): Padding value for image
        fill_mask (tuple[float, ...] | float): Padding value for mask
        p (float): probability of applying the transform. Default: 1.0.

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Note:
        NumPy input uses (depth, height, width) with an optional channel-last axis. CPU Tensor input uses
        channel-first (channels, depth, height, width); Compose adds the channel axis for channel-less inputs.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> # Prepare sample data
        >>> volume = np.random.randint(0, 256, (10, 100, 100), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (10, 100, 100), dtype=np.uint8)    # (D, H, W)
        >>> keypoints = np.array([[20, 30, 5], [60, 70, 8]], dtype=np.float32)  # (x, y, z)
        >>> keypoint_labels = [1, 2]  # Labels for each keypoint
        >>>
        >>> # Create the transform with symmetric padding
        >>> transform = A.Compose([
        ...     A.Pad3D(
        ...         padding=(2, 5, 10),  # (depth, height, width) applied symmetrically
        ...         fill=0,
        ...         fill_mask=1,
        ...         p=1.0
        ...     )
        ... ], keypoint_params=A.KeypointParams(coord_format='xyz', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     volume=volume,
        ...     mask3d=mask3d,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> padded_volume = transformed["volume"]  # Shape: (14, 110, 120)
        >>> padded_mask3d = transformed["mask3d"]  # Shape: (14, 110, 120)
        >>> padded_keypoints = transformed["keypoints"]  # Keypoints shifted by padding
        >>> padded_keypoint_labels = transformed["keypoint_labels"]  # Labels remain unchanged

    """

    _sampling_spatial_rank = None

    class InitSchema(BasePad3D.InitSchema):
        padding: int | tuple[int, int, int] | tuple[int, int, int, int, int, int]

        @field_validator("padding")
        @classmethod
        def validate_padding(
            cls,
            v: int | tuple[int, int, int] | tuple[int, int, int, int, int, int],
        ) -> int | tuple[int, int, int] | tuple[int, int, int, int, int, int]:
            """Validate padding: int or tuple of 3 or 6 non-negative ints. Raises if invalid or wrong length.
            For Pad3D InitSchema field validator.

            Args:
                cls (type): The class object
                v (int | tuple[int, int, int] | tuple[int, int, int, int, int, int]): The padding value to validate,
                    can be an integer or tuple of integers

            Returns:
                int | tuple[int, int, int] | tuple[int, int, int, int, int, int]: The validated padding value

            Raises:
                ValueError: If padding is negative or contains negative values

            """
            if isinstance(v, int) and v < 0:
                raise ValueError("Padding value must be non-negative")
            if isinstance(v, tuple) and not all(isinstance(i, int) and i >= 0 for i in v):
                raise ValueError("Padding tuple must contain non-negative integers")

            return v

    def __init__(
        self,
        padding: int | tuple[int, int, int] | tuple[int, int, int, int, int, int],
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 1.0,
    ):
        super().__init__(fill=fill, fill_mask=fill_mask, p=p)
        self.padding = padding
        self.fill = fill
        self.fill_mask = fill_mask

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        """Get padding parameters from input data (volume shape) as a structured plan with a padding tuple
        (d_front, d_back, h_top, h_bottom, w_left, w_right). For Pad3D.

        Args:
            params (dict[str, Any]): Common execution parameters.
            data (dict[str, Any]): Preprocessed invocation data.
            targets (TargetSet): Active target metadata.
            sampling (SamplingContext): Call-local random streams and applied-configuration capture.

        Returns:
            SampledParams: Plan containing the padding parameter tuple in format:
                (depth_front, depth_back, height_top, height_bottom, width_left, width_right)

        """
        if isinstance(self.padding, int):
            pad_d = pad_h = pad_w = self.padding
            padding = (pad_d, pad_d, pad_h, pad_h, pad_w, pad_w)
        elif len(self.padding) == NUM_DIMENSIONS:
            pad_d, pad_h, pad_w = self.padding
            padding = (pad_d, pad_d, pad_h, pad_h, pad_w, pad_w)
        else:
            padding = self.padding

        return SampledParams(params={"padding": padding})


class PadIfNeeded3D(BasePad3D):
    """Pad 3D volume to min dimensions (min_zyx) and/or divisibility (pad_divisor_zyx). position,
    fill, fill_mask. At least one of min_zyx or pad_divisor_zyx required.

    Args:
        min_zyx (tuple[int, int, int] | None): Minimum desired size as (depth, height, width).
            Ensures volume dimensions are at least these values.
            If not specified, pad_divisor_zyx must be provided.
        pad_divisor_zyx (tuple[int, int, int] | None): If set, pads each dimension to make it
            divisible by corresponding value in format (depth_div, height_div, width_div).
            When min_zyx is also set, rounds each minimum-adjusted dimension up to a multiple of its divisor.
            If not specified, min_zyx must be provided.
        position (Literal['center', 'random']): Position where the volume is to be placed after padding.
            Default is 'center'.
        fill (tuple[float, ...] | float): Value to fill the border voxels for volume. Default: 0
        fill_mask (tuple[float, ...] | float): Value to fill the border voxels for masks. Default: 0
        p (float): Probability of applying the transform. Default: 1.0

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Note:
        NumPy input uses (depth, height, width) with an optional channel-last axis. CPU Tensor input uses
        channel-first (channels, depth, height, width); Compose adds the channel axis for channel-less inputs.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> # Prepare sample data
        >>> volume = np.random.randint(0, 256, (10, 100, 100), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (10, 100, 100), dtype=np.uint8)    # (D, H, W)
        >>> keypoints = np.array([[20, 30, 5], [60, 70, 8]], dtype=np.float32)  # (x, y, z)
        >>> keypoint_labels = [1, 2]  # Labels for each keypoint
        >>>
        >>> # Create a transform with both min_zyx and pad_divisor_zyx
        >>> transform = A.Compose([
        ...     A.PadIfNeeded3D(
        ...         min_zyx=(16, 128, 128),        # Minimum size (depth, height, width)
        ...         pad_divisor_zyx=(8, 16, 16),   # Make dimensions divisible by these values
        ...         position="center",              # Center the volume in the padded space
        ...         fill=0,                         # Fill value for volume
        ...         fill_mask=1,                    # Fill value for mask
        ...         p=1.0
        ...     )
        ... ], keypoint_params=A.KeypointParams(coord_format='xyz', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     volume=volume,
        ...     mask3d=mask3d,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> padded_volume = transformed["volume"]           # Shape: (16, 128, 128)
        >>> padded_mask3d = transformed["mask3d"]           # Shape: (16, 128, 128)
        >>> padded_keypoints = transformed["keypoints"]     # Keypoints shifted by padding
        >>> padded_keypoint_labels = transformed["keypoint_labels"]  # Labels remain unchanged

    """

    class InitSchema(BasePad3D.InitSchema):
        min_zyx: Annotated[tuple[int, int, int] | None, AfterValidator(check_range_bounds(0, None))]
        pad_divisor_zyx: Annotated[tuple[int, int, int] | None, AfterValidator(check_range_bounds(1, None))]
        position: Literal["center", "random"]

        @model_validator(mode="after")
        def validate_params(self) -> Self:
            """Validate that at least one of min_zyx or pad_divisor_zyx is provided.

            Returns:
                Self: Self reference for method chaining

            Raises:
                ValueError: If both min_zyx and pad_divisor_zyx are None

            """
            if self.min_zyx is None and self.pad_divisor_zyx is None:
                msg = "At least one of min_zyx or pad_divisor_zyx must be set"
                raise ValueError(msg)
            return self

    def __init__(
        self,
        min_zyx: tuple[int, int, int] | None = None,
        pad_divisor_zyx: tuple[int, int, int] | None = None,
        position: Literal["center", "random"] = "center",
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 1.0,
    ):
        super().__init__(fill=fill, fill_mask=fill_mask, p=p)
        self.min_zyx = min_zyx
        self.pad_divisor_zyx = pad_divisor_zyx
        self.position = position

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        """Calculate padding parameters from volume shape to meet min_zyx or pad_divisor_zyx.
        Returns a structured plan with a padding tuple. For PadIfNeeded3D.

        Args:
            params (dict[str, Any]): Common execution parameters.
            data (dict[str, Any]): Preprocessed invocation data.
            targets (TargetSet): Active target metadata.
            sampling (SamplingContext): Call-local random streams and applied-configuration capture.

        Returns:
            SampledParams: Plan containing calculated padding parameters

        """
        depth, height, width = _sampling_volume_shape(targets)
        sizes = (depth, height, width)

        paddings = [
            fgeometric.get_dimension_padding(
                current_size=size,
                min_size=self.min_zyx[i] if self.min_zyx else None,
                divisor=self.pad_divisor_zyx[i] if self.pad_divisor_zyx else None,
            )
            for i, size in enumerate(sizes)
        ]

        padding = f3d.adjust_padding_by_position3d(
            paddings=paddings,
            position=self.position,
            py_random=sampling.py_random,
        )

        return SampledParams(params={"padding": padding})


class BaseCropAndPad3D(Transform3D):
    """Base class for 3D transforms that crop and optionally pad. pad_if_needed, fill, fill_mask,
    pad_position. Subclasses implement sample_parameters.

    This class serves as a foundation for transforms that combine cropping and padding operations
    on 3D volumetric data. It provides functionality for calculating padding parameters,
    applying crop and pad operations to volume data, masks, and handling keypoint coordinate shifts.

    Args:
        pad_if_needed (bool): Whether to pad when needed. Volumes smaller than the target are padded even when this
            is False
        fill (tuple[float, ...] | float): Value to fill the padded voxels for volume
        fill_mask (tuple[float, ...] | float): Value to fill the padded voxels for mask
        pad_position (Literal['center', 'random']): How to distribute padding when needed
            "center" - equal amount on both sides, "random" - random distribution
        p (float): Probability of applying the transform. Default: 1.0

    Targets:
        volume, mask3d, keypoints

    Note:
        This is a base class and not intended to be used directly. Use its derivatives
        like CenterCrop3D or RandomCrop3D instead, or create a custom transform
        by inheriting from this class.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> from albumentations.augmentations.transforms3d.transforms import BaseCropAndPad3D
        >>>
        >>> # Example of a custom crop transform inheriting from BaseCropAndPad3D
        >>> class CustomFixedCrop3D(BaseCropAndPad3D):
        ...     def __init__(self, crop_size: tuple[int, int, int] = (8, 64, 64), *args, **kwargs):
        ...         super().__init__(
        ...             pad_if_needed=True,
        ...             fill=0,
        ...             fill_mask=0,
        ...             pad_position="center",
        ...             *args,
        ...             **kwargs
        ...         )
        ...         self.crop_size = crop_size
        ...
        ...     def sample_parameters(self, params, data, targets, sampling):
        ...         # Get the validated spatial frame
        ...         z, h, w = targets.require_aligned_spatial_shape(3)
        ...         target_z, target_h, target_w = self.crop_size
        ...
        ...         # Check if padding is needed and calculate parameters
        ...         pad_params = self._get_pad_params(
        ...             image_shape=(z, h, w),
        ...             target_shape=self.crop_size,
        ...             sampling=sampling,
        ...         )
        ...
        ...         # Update dimensions if padding is applied
        ...         if pad_params is not None:
        ...             z = z + pad_params["pad_front"] + pad_params["pad_back"]
        ...             h = h + pad_params["pad_top"] + pad_params["pad_bottom"]
        ...             w = w + pad_params["pad_left"] + pad_params["pad_right"]
        ...
        ...         # Calculate fixed crop coordinates - always start at position (0,0,0)
        ...         crop_coords = (0, target_z, 0, target_h, 0, target_w)
        ...
        ...         from albumentations.core.transform_params import SampledParams
        ...
        ...         return SampledParams(params={
        ...             "crop_coords": crop_coords,
        ...             "pad_params": pad_params,
        ...         })
        >>>
        >>> # Prepare sample data
        >>> volume = np.random.randint(0, 256, (10, 100, 100), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (10, 100, 100), dtype=np.uint8)    # (D, H, W)
        >>> keypoints = np.array([[20, 30, 5], [60, 70, 8]], dtype=np.float32)  # (x, y, z)
        >>> keypoint_labels = [1, 2]  # Labels for each keypoint
        >>>
        >>> # Use the custom transform in a pipeline
        >>> transform = A.Compose([
        ...     CustomFixedCrop3D(
        ...         crop_size=(8, 64, 64),  # Crop first 8x64x64 voxels (with padding if needed)
        ...         p=1.0
        ...     )
        ... ], keypoint_params=A.KeypointParams(coord_format='xyz', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     volume=volume,
        ...     mask3d=mask3d,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> cropped_volume = transformed["volume"]           # Shape: (8, 64, 64)
        >>> cropped_mask3d = transformed["mask3d"]           # Shape: (8, 64, 64)
        >>> cropped_keypoints = transformed["keypoints"]     # Keypoints shifted relative to crop
        >>> cropped_keypoint_labels = transformed["keypoint_labels"]  # Labels remain unchanged

    """

    _targets = VOLUME_GEOMETRIC_TARGETS

    InitSchema: ClassVar[type[BaseTransformInitSchema]] = _BaseCropAndPad3DInitSchema

    def __init__(
        self,
        pad_if_needed: bool,
        fill: tuple[float, ...] | float,
        fill_mask: tuple[float, ...] | float,
        pad_position: Literal["center", "random"],
        p: float = 1.0,
    ):
        super().__init__(p=p)
        self.pad_if_needed = pad_if_needed
        self.fill = fill
        self.fill_mask = fill_mask
        self.pad_position = pad_position

    def _random_pad(self, pad: int, sampling: SamplingContext) -> tuple[int, int]:
        """Generate random (front, back) padding that sum to pad. Used when pad_position is random.
        Returns tuple (front, back) for one dimension.

        Args:
            pad (int): Total padding value to distribute
            sampling (SamplingContext): Call-local random streams for selecting the split.

        Returns:
            tuple[int, int]: Random padding values (front, back)

        """
        if pad > 0:
            pad_start = sampling.py_random.randint(0, pad)
            pad_end = pad - pad_start
        else:
            pad_start = pad_end = 0
        return pad_start, pad_end

    def _center_pad(self, pad: int) -> tuple[int, int]:
        """Generate centered (front, back) padding that sum to pad. Used when pad_position is center.
        Returns tuple (front, back) for one dimension. For BaseCropAndPad3D.

        Args:
            pad (int): Total padding value to distribute

        Returns:
            tuple[int, int]: Centered padding values (front, back)

        """
        pad_start = pad // 2
        pad_end = pad - pad_start
        return pad_start, pad_end

    def _get_pad_params(
        self,
        image_shape: tuple[int, int, int],
        target_shape: tuple[int, int, int],
        sampling: SamplingContext,
    ) -> dict[str, int] | None:
        """Calculate padding to reach target shape from image_shape. Returns dict or None. A volume smaller than the
        target is always padded, so the output keeps the requested size.

        Args:
            image_shape (tuple[int, int, int]): Current shape (depth, height, width)
            target_shape (tuple[int, int, int]): Target shape (depth, height, width)
            sampling (SamplingContext): Call-local random streams for random padding.

        Returns:
            dict[str, int] | None: Padding parameters or None if no padding needed

        """
        z, h, w = image_shape
        target_z, target_h, target_w = target_shape

        z_pad = max(0, target_z - z)
        h_pad = max(0, target_h - h)
        w_pad = max(0, target_w - w)

        if z_pad == 0 and h_pad == 0 and w_pad == 0:
            return None

        # For center padding, split equally
        if self.pad_position == "center":
            z_front, z_back = self._center_pad(z_pad)
            h_top, h_bottom = self._center_pad(h_pad)
            w_left, w_right = self._center_pad(w_pad)
        # For random padding, randomly distribute the padding
        else:  # random
            z_front, z_back = self._random_pad(z_pad, sampling)
            h_top, h_bottom = self._random_pad(h_pad, sampling)
            w_left, w_right = self._random_pad(w_pad, sampling)

        return {
            "pad_front": z_front,
            "pad_back": z_back,
            "pad_top": h_top,
            "pad_bottom": h_bottom,
            "pad_left": w_left,
            "pad_right": w_right,
        }

    def apply_to_volume(
        self,
        volume: VolumeType,
        crop_coords: tuple[int, int, int, int, int, int],
        pad_params: dict[str, int] | None,
        **params: Any,
    ) -> VolumeType:
        # First crop
        cropped = f3d.crop3d(volume, crop_coords)

        # Then pad if needed
        if pad_params is not None:
            padding = (
                pad_params["pad_front"],
                pad_params["pad_back"],
                pad_params["pad_top"],
                pad_params["pad_bottom"],
                pad_params["pad_left"],
                pad_params["pad_right"],
            )
            return cast(
                "VolumeType",
                f3d.pad_3d_with_params(
                    cropped,
                    padding=padding,
                    value=self.fill,
                ),
            )

        return cropped

    def apply_to_mask3d(
        self,
        mask3d: VolumeType,
        crop_coords: tuple[int, int, int, int, int, int],
        pad_params: dict[str, int] | None,
        **params: Any,
    ) -> VolumeType:
        # First crop
        cropped = f3d.crop3d(mask3d, crop_coords)

        # Then pad if needed
        if pad_params is not None:
            padding = (
                pad_params["pad_front"],
                pad_params["pad_back"],
                pad_params["pad_top"],
                pad_params["pad_bottom"],
                pad_params["pad_left"],
                pad_params["pad_right"],
            )
            return cast(
                "VolumeType",
                f3d.pad_3d_with_params(
                    cropped,
                    padding=padding,
                    value=cast("tuple[float, ...] | float", self.fill_mask),
                ),
            )

        return cropped

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        crop_coords: tuple[int, int, int, int, int, int],
        pad_params: dict[str, int] | None,
        **params: Any,
    ) -> np.ndarray:
        crop_z1, _, crop_y1, _, crop_x1, _ = crop_coords

        shift = np.array(
            [
                -crop_x1,  # X shift
                -crop_y1,  # Y shift
                -crop_z1,  # Z shift
            ],
        )

        # Add padding shift if needed
        if pad_params is not None:
            shift += np.array(
                [
                    pad_params["pad_left"],  # X shift
                    pad_params["pad_top"],  # Y shift
                    pad_params["pad_front"],  # Z shift
                ],
            )

        return fgeometric.shift_keypoints(keypoints, shift)


class CenterCrop3D(BaseCropAndPad3D):
    """Take the center sub-volume to fixed (depth, height, width). pad_if_needed fills when smaller;
    fill, fill_mask. For fixed-size 3D inputs (e.g. CT, MRI).

    Args:
        size (tuple[int, int, int]): Desired output size of the crop in format (depth, height, width)
        pad_if_needed (bool): Whether to pad when needed. Volumes smaller than the crop are padded even when this is
            False, so the output keeps the requested size. Default: False
        fill (tuple[float, ...] | float): Padding value, scalar or per channel, for image when padding is
            needed. Default: 0
        fill_mask (tuple[float, ...] | float): Padding value, scalar or per channel, for mask when padding is
            needed. Default: 0
        p (float): probability of applying the transform. Default: 1.0

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Note:
        If you want to perform cropping only in the XY plane while preserving all slices along
        the Z axis, consider using CenterCrop instead. CenterCrop will apply the same XY crop
        to each slice independently, maintaining the full depth of the volume.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> # Prepare sample data
        >>> volume = np.random.randint(0, 256, (20, 200, 200), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (20, 200, 200), dtype=np.uint8)    # (D, H, W)
        >>> keypoints = np.array([[100, 100, 10], [150, 150, 15]], dtype=np.float32)  # (x, y, z)
        >>> keypoint_labels = [1, 2]  # Labels for each keypoint
        >>>
        >>> # Create the transform - crop to 16x128x128 from center
        >>> transform = A.Compose([
        ...     A.CenterCrop3D(
        ...         size=(16, 128, 128),        # Output size (depth, height, width)
        ...         pad_if_needed=True,         # Pad if input is smaller than crop size
        ...         fill=0,                     # Fill value for volume padding
        ...         fill_mask=1,                # Fill value for mask padding
        ...         p=1.0
        ...     )
        ... ], keypoint_params=A.KeypointParams(coord_format='xyz', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     volume=volume,
        ...     mask3d=mask3d,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> cropped_volume = transformed["volume"]           # Shape: (16, 128, 128)
        >>> cropped_mask3d = transformed["mask3d"]           # Shape: (16, 128, 128)
        >>> cropped_keypoints = transformed["keypoints"]     # Keypoints shifted relative to center crop
        >>> cropped_keypoint_labels = transformed["keypoint_labels"]  # Labels remain unchanged
        >>>
        >>> # Example with a small volume that requires padding
        >>> small_volume = np.random.randint(0, 256, (10, 100, 100), dtype=np.uint8)
        >>> small_transform = A.Compose([
        ...     A.CenterCrop3D(
        ...         size=(16, 128, 128),
        ...         pad_if_needed=True,   # Will pad since the input is smaller
        ...         fill=0,
        ...         p=1.0
        ...     )
        ... ])
        >>> small_result = small_transform(volume=small_volume)
        >>> padded_and_cropped = small_result["volume"]  # Shape: (16, 128, 128), padded to size

    """

    class InitSchema(BaseTransformInitSchema):
        size: Annotated[tuple[int, int, int], AfterValidator(check_range_bounds(1, None))]
        pad_if_needed: bool
        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float

    def __init__(
        self,
        size: tuple[int, int, int],
        pad_if_needed: bool = False,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 1.0,
    ):
        super().__init__(
            pad_if_needed=pad_if_needed,
            fill=fill,
            fill_mask=fill_mask,
            pad_position="center",  # Center crop always uses center padding
            p=p,
        )
        self.size = size

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        """Calculate center crop coordinates from volume shape and self.size as a structured plan with
        crop_coords (z_min, z_max, y_min, y_max, x_min, x_max). For CenterCrop3D.

        Args:
            params (dict[str, Any]): Common execution parameters.
            data (dict[str, Any]): Preprocessed invocation data.
            targets (TargetSet): Active target metadata.
            sampling (SamplingContext): Call-local random streams and applied-configuration capture.

        Returns:
            SampledParams: Plan containing crop coordinates and optional padding parameters

        """
        z, h, w = _sampling_volume_shape(targets)
        target_z, target_h, target_w = self.size

        pad_params = self._get_pad_params(
            image_shape=(z, h, w),
            target_shape=self.size,
            sampling=sampling,
        )

        # Update dimensions if padding is applied
        if pad_params is not None:
            z = z + pad_params["pad_front"] + pad_params["pad_back"]
            h = h + pad_params["pad_top"] + pad_params["pad_bottom"]
            w = w + pad_params["pad_left"] + pad_params["pad_right"]

        # For CenterCrop3D:
        z_start = (z - target_z) // 2
        h_start = (h - target_h) // 2
        w_start = (w - target_w) // 2

        crop_coords = (
            z_start,
            z_start + target_z,
            h_start,
            h_start + target_h,
            w_start,
            w_start + target_w,
        )

        return SampledParams(
            params={
                "crop_coords": crop_coords,
                "pad_params": pad_params,
            }
        )


class RandomCrop3D(BaseCropAndPad3D):
    """Extract a random 3D sub-volume of given (depth, height, width). pad_if_needed when smaller;
    fill, fill_mask. For spatial augmentation of volumetric data.

    Args:
        size (tuple[int, int, int]): Desired output size of the crop in format (depth, height, width)
        pad_if_needed (bool): Whether to pad when needed. Volumes smaller than the crop are padded even when this is
            False, so the output keeps the requested size. Default: False
        fill (tuple[float, ...] | float): Padding value, scalar or per channel, for image when padding is
            needed. Default: 0
        fill_mask (tuple[float, ...] | float): Padding value, scalar or per channel, for mask when padding is
            needed. Default: 0
        p (float): probability of applying the transform. Default: 1.0

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Note:
        If you want to perform random cropping only in the XY plane while preserving all slices along
        the Z axis, consider using RandomCrop instead. RandomCrop will apply the same XY crop
        to each slice independently, maintaining the full depth of the volume.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> # Prepare sample data
        >>> volume = np.random.randint(0, 256, (20, 200, 200), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (20, 200, 200), dtype=np.uint8)    # (D, H, W)
        >>> keypoints = np.array([[100, 100, 10], [150, 150, 15]], dtype=np.float32)  # (x, y, z)
        >>> keypoint_labels = [1, 2]  # Labels for each keypoint
        >>>
        >>> # Create the transform with random crop and padding if needed
        >>> transform = A.Compose([
        ...     A.RandomCrop3D(
        ...         size=(16, 128, 128),        # Output size (depth, height, width)
        ...         pad_if_needed=True,         # Pad if input is smaller than crop size
        ...         fill=0,                     # Fill value for volume padding
        ...         fill_mask=1,                # Fill value for mask padding
        ...         p=1.0
        ...     )
        ... ], keypoint_params=A.KeypointParams(coord_format='xyz', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     volume=volume,
        ...     mask3d=mask3d,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> cropped_volume = transformed["volume"]           # Shape: (16, 128, 128)
        >>> cropped_mask3d = transformed["mask3d"]           # Shape: (16, 128, 128)
        >>> cropped_keypoints = transformed["keypoints"]     # Keypoints shifted relative to random crop
        >>> cropped_keypoint_labels = transformed["keypoint_labels"]  # Labels remain unchanged

    """

    class InitSchema(BaseTransformInitSchema):
        size: Annotated[tuple[int, int, int], AfterValidator(check_range_bounds(1, None))]
        pad_if_needed: bool
        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float

    def __init__(
        self,
        size: tuple[int, int, int],
        pad_if_needed: bool = False,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        p: float = 1.0,
    ):
        super().__init__(
            pad_if_needed=pad_if_needed,
            fill=fill,
            fill_mask=fill_mask,
            pad_position="random",  # Random crop uses random padding position
            p=p,
        )
        self.size = size

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        """Calculate random crop coordinates from volume shape and self.size as a structured plan with
        crop_coords (z_min, z_max, y_min, y_max, x_min, x_max). For RandomCrop3D.

        Args:
            params (dict[str, Any]): Common execution parameters.
            data (dict[str, Any]): Preprocessed invocation data.
            targets (TargetSet): Active target metadata.
            sampling (SamplingContext): Call-local random streams and applied-configuration capture.

        Returns:
            SampledParams: Plan containing randomly generated crop coordinates and optional padding parameters

        """
        z, h, w = _sampling_volume_shape(targets)
        target_z, target_h, target_w = self.size

        pad_params = self._get_pad_params(
            image_shape=(z, h, w),
            target_shape=self.size,
            sampling=sampling,
        )

        # Update dimensions if padding is applied
        if pad_params is not None:
            z = z + pad_params["pad_front"] + pad_params["pad_back"]
            h = h + pad_params["pad_top"] + pad_params["pad_bottom"]
            w = w + pad_params["pad_left"] + pad_params["pad_right"]

        z_start = sampling.py_random.randint(0, max(0, z - target_z))
        h_start = sampling.py_random.randint(0, max(0, h - target_h))
        w_start = sampling.py_random.randint(0, max(0, w - target_w))

        crop_coords = (
            z_start,
            z_start + target_z,
            h_start,
            h_start + target_h,
            w_start,
            w_start + target_w,
        )

        return SampledParams(
            params={
                "crop_coords": crop_coords,
                "pad_params": pad_params,
            }
        )


def _materialize_dropout3d_params(
    params: Mapping[str, Any],
    targets: TargetSet,
    transform: BasicTransform,
    /,
) -> Mapping[str, Any]:
    """Supply the current volume bounds at dispatch, including when replaying a saved cut."""
    if not targets.by_canonical_type("keypoints"):
        return params
    shape = targets.aligned_spatial_shape(NUM_DIMENSIONS)
    return params if shape is None else {**params, "volume_shape": shape}


class CoarseDropout3D(Transform3D):
    """Randomly drop cuboid regions from a 3D volume (and optionally mask) to simulate occlusion.
    Hole size/count configurable.

    Args:
        num_holes_range (tuple[int, int]): Range (min, max) for the number of cuboid
            regions to drop out. Default: (1, 1)
        hole_depth_range (tuple[float, float]): Range (min, max) for the depth
            of dropout regions as a fraction of the volume depth (between 0 and 1). Default: (0.1, 0.2)
        hole_height_range (tuple[float, float]): Range (min, max) for the height
            of dropout regions as a fraction of the volume height (between 0 and 1). Default: (0.1, 0.2)
        hole_width_range (tuple[float, float]): Range (min, max) for the width
            of dropout regions as a fraction of the volume width (between 0 and 1). Default: (0.1, 0.2)
        fill (tuple[float, float] | float): Value for the dropped voxels. Can be:
            - int or float: all channels are filled with this value
            - tuple: tuple of values for each channel
            Default: 0
        fill_mask (tuple[float, float] | float | None): Fill value for dropout regions in the 3D mask.
            If None, mask regions corresponding to volume dropouts are unchanged. Default: None
        p (float): Probability of applying the transform. Default: 0.5

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Note:
        - The actual number and size of dropout regions are randomly chosen within the specified ranges.
        - All values in hole_depth_range, hole_height_range and hole_width_range must be between 0 and 1.
        - With `remove_invisible=True`, a keypoint is removed when its voxel is erased.
          On each axis, a point halfway between two centers belongs to the higher index.
          The outer faces at -0.5 and size - 0.5 belong to the first and last voxels.
          With `remove_invisible=False`, the cut leaves all keypoints in place.
        - If you want to apply dropout only in the XY plane while preserving the full depth dimension,
          consider using CoarseDropout instead. CoarseDropout will apply the same rectangular dropout
          to each slice independently, effectively creating cylindrical dropout regions that extend
          through the entire depth of the volume.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> volume = np.random.randint(0, 256, (10, 100, 100), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (10, 100, 100), dtype=np.uint8)    # (D, H, W)
        >>> aug = A.CoarseDropout3D(
        ...     num_holes_range=(3, 6),
        ...     hole_depth_range=(0.1, 0.2),
        ...     hole_height_range=(0.1, 0.2),
        ...     hole_width_range=(0.1, 0.2),
        ...     fill=0,
        ...     p=1.0
        ... )
        >>> transformed = aug(volume=volume, mask3d=mask3d)
        >>> transformed_volume, transformed_mask3d = transformed["volume"], transformed["mask3d"]

    """

    _targets = VOLUME_GEOMETRIC_TARGETS
    _runtime_param_materializer = staticmethod(_materialize_dropout3d_params)

    class InitSchema(BaseTransformInitSchema):
        num_holes_range: Annotated[
            tuple[int, int],
            AfterValidator(check_range_bounds(0, None)),
            AfterValidator(nondecreasing),
        ]
        hole_depth_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, 1)),
            AfterValidator(nondecreasing),
        ]
        hole_height_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, 1)),
            AfterValidator(nondecreasing),
        ]
        hole_width_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, 1)),
            AfterValidator(nondecreasing),
        ]
        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float | None

        @staticmethod
        def validate_range(range_value: tuple[float, float], range_name: str) -> None:
            """Validate that range values are in [0, 1] and non-decreasing. Raises ValueError if not.
            For CoarseDropout3D InitSchema depth/height/width range fields.

            Args:
                range_value (tuple[float, float]): Tuple of (min, max) values to check
                range_name (str): Name of the range for error reporting

            Raises:
                ValueError: If range values are invalid

            """
            if not 0 <= range_value[0] <= range_value[1] <= 1:
                raise ValueError(
                    f"All values in {range_name} should be in [0, 1] range and first value "
                    f"should be less or equal than the second value. Got: {range_value}",
                )

        @model_validator(mode="after")
        def _check_ranges(self) -> Self:
            self.validate_range(self.hole_depth_range, "hole_depth_range")
            self.validate_range(self.hole_height_range, "hole_height_range")
            self.validate_range(self.hole_width_range, "hole_width_range")
            return self

    def __init__(
        self,
        num_holes_range: tuple[int, int] = (1, 1),
        hole_depth_range: tuple[float, float] = (0.1, 0.2),
        hole_height_range: tuple[float, float] = (0.1, 0.2),
        hole_width_range: tuple[float, float] = (0.1, 0.2),
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float | None = None,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.num_holes_range = num_holes_range
        self.hole_depth_range = hole_depth_range
        self.hole_height_range = hole_height_range
        self.hole_width_range = hole_width_range
        self.fill = fill
        self.fill_mask = fill_mask

    def calculate_hole_dimensions(
        self,
        volume_shape: tuple[int, int, int],
        depth_range: tuple[float, float],
        height_range: tuple[float, float],
        width_range: tuple[float, float],
        size: int,
        sampling: SamplingContext,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculate 3D dropout hole dimensions from volume shape and fraction ranges. Returns
        (depths, heights, widths) arrays. For CoarseDropout3D.

        Args:
            volume_shape (tuple[int, int, int]): Shape of the volume (depth, height, width)
            depth_range (tuple[float, float]): Range for hole depth as fraction of volume depth
            height_range (tuple[float, float]): Range for hole height as fraction of volume height
            width_range (tuple[float, float]): Range for hole width as fraction of volume width
            size (int): Number of holes to generate
            sampling (SamplingContext): Call-local random streams for hole dimensions.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Arrays of hole dimensions (depths, heights, widths)

        """
        depth, height, width = volume_shape

        hole_depths = np.maximum(1, np.ceil(depth * sampling.random_generator.uniform(*depth_range, size=size))).astype(
            int,
        )
        hole_heights = np.maximum(
            1, np.ceil(height * sampling.random_generator.uniform(*height_range, size=size))
        ).astype(
            int,
        )
        hole_widths = np.maximum(1, np.ceil(width * sampling.random_generator.uniform(*width_range, size=size))).astype(
            int,
        )

        return hole_depths, hole_heights, hole_widths

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        """Generate hole parameters for CoarseDropout3D from volume shape as a structured plan with holes
        (n, 6) and params. Uses depth/height/width ranges, num_holes.

        Args:
            params (dict[str, Any]): Common execution parameters.
            data (dict[str, Any]): Preprocessed invocation data.
            targets (TargetSet): Active target metadata.
            sampling (SamplingContext): Call-local random streams and applied-configuration capture.

        Returns:
            SampledParams: Plan containing generated hole parameters for dropout

        """
        volume_shape = _sampling_volume_shape(targets)

        num_holes = sampling.py_random.randint(*self.num_holes_range)

        hole_depths, hole_heights, hole_widths = self.calculate_hole_dimensions(
            volume_shape,
            self.hole_depth_range,
            self.hole_height_range,
            self.hole_width_range,
            size=num_holes,
            sampling=sampling,
        )

        depth, height, width = volume_shape

        z_min = sampling.random_generator.integers(0, depth - hole_depths + 1, size=num_holes)
        y_min = sampling.random_generator.integers(0, height - hole_heights + 1, size=num_holes)
        x_min = sampling.random_generator.integers(0, width - hole_widths + 1, size=num_holes)
        z_max = z_min + hole_depths
        y_max = y_min + hole_heights
        x_max = x_min + hole_widths

        holes = np.stack([z_min, y_min, x_min, z_max, y_max, x_max], axis=-1)

        sampling.applied_overrides.update(
            {
                "num_holes_range": num_holes,
                "hole_depth_range": (float(hole_depths.min() / depth), float(hole_depths.max() / depth)),
                "hole_height_range": (float(hole_heights.min() / height), float(hole_heights.max() / height)),
                "hole_width_range": (float(hole_widths.min() / width), float(hole_widths.max() / width)),
            },
        )

        return SampledParams(params={"holes": holes})

    def apply_to_volume(self, volume: VolumeType, holes: np.ndarray, **params: Any) -> VolumeType:
        if holes.size == 0:
            return volume

        return f3d.cutout3d(volume, holes, self.fill)

    def apply_to_mask3d(self, mask3d: VolumeType, holes: np.ndarray, **params: Any) -> VolumeType:
        if self.fill_mask is None or holes.size == 0:
            return mask3d

        return f3d.cutout3d(mask3d, holes, self.fill_mask)

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        holes: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        if holes.size == 0:
            return keypoints
        processor = cast("KeypointsProcessor", self.get_processor("keypoints"))

        if processor is None or not processor.params.remove_invisible:
            return keypoints
        return _filter_keypoints_in_holes3d(keypoints, holes, **params)


class Flip3D(Transform3D):
    """Reflect a volume across one randomly chosen spatial axis or a subset of axes to vary orientation
    while keeping masks and landmarks aligned.

    By default, each allowed axis has a 50% chance of being flipped independently, so the volume can
    stay unchanged. Set `flip_axes` to a fixed subset, including `()`, for reversible test-time
    augmentation. Reflections are self-inverse. This operation leaves affine metadata unchanged. NumPy
    outputs can share storage with the input, including when processing a batch.

    Args:
        axes (tuple[int, ...]): Non-empty spatial axes that random mode may flip, in `(depth, height, width)` order.
            Default: `(0, 1, 2)`.
        flip_axes (tuple[int, ...] | None): Fixed subset of `axes` to reflect for deterministic test-time augmentation.
            Use `()` for identity. Default: None.
        p (float): Probability of applying the transform. Default: 1.0.
        single_axis (bool): If True, choose exactly one axis uniformly from `axes` on each application.
            A fixed `flip_axes` must then contain exactly one axis. Default: False.

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Note:
        - Load random single-axis recipes only with versions that support `single_axis`. Older versions can
          ignore this option and sample each allowed axis independently.
        - A realized reflection across an odd number of axes emits the `Flip3D` label-mapping event. Its semantic-mask
          mapping applies only to `mask3d` and `masks3d`; keypoint label mappings rename label values without changing
          coordinate-row order.
        - A reflection across an even number of axes, including identity, preserves orientation and does not emit this
          event. Without an explicit mapping, labels stay unchanged.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> volume = np.arange(2 * 3 * 5, dtype=np.uint8).reshape(2, 3, 5, 1)
        >>> transform = A.Flip3D(axes=(0, 2), single_axis=True)
        >>> result = transform(volume=volume)
        >>> result["volume"].shape
        (2, 3, 5, 1)

    See Also:
        - `Affine3D`: Use positive scales and continuous rotations or translations without sampling reflections.

    """

    _targets = VOLUME_GEOMETRIC_TARGETS
    _sampling_spatial_rank = None
    _replay_reference_shape = (3, "volume_shape")

    _target_apply_methods: ClassVar[Mapping[str, str]] = {
        "volumes": "_flip_batch",
        "masks3d": "_flip_batch",
    }

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # The inherited batch handlers dispatch through the subclass's single-item methods.
        if cls._target_apply_methods is Flip3D._target_apply_methods:
            cls._target_apply_methods = {}

    class InitSchema(BaseTransformInitSchema):
        axes: tuple[AxisIndex3D, ...]
        flip_axes: tuple[AxisIndex3D, ...] | None
        single_axis: bool

        @model_validator(mode="after")
        def _validate_flip_config(self) -> Self:
            if not self.axes:
                raise ValueError("axes must contain at least one spatial axis")
            if len(self.axes) != len(set(self.axes)):
                raise ValueError("axes must not contain duplicate spatial axes")
            if self.flip_axes is not None:
                if self.single_axis and len(self.flip_axes) != 1:
                    raise ValueError("single_axis=True requires exactly one axis in flip_axes when specified")
                if len(self.flip_axes) != len(set(self.flip_axes)):
                    raise ValueError("flip_axes must not contain duplicate spatial axes")
                if not set(self.flip_axes).issubset(self.axes):
                    raise ValueError("flip_axes must be a subset of axes")
            return self

    def __init__(
        self,
        axes: tuple[AxisIndex3D, ...] = SPATIAL_AXES_3D,
        flip_axes: tuple[AxisIndex3D, ...] | None = None,
        p: float = 1.0,
        *,
        single_axis: bool = False,
    ):
        super().__init__(p=p)
        self.axes = axes
        self.flip_axes = flip_axes
        self.single_axis = single_axis

    def get_transform_init_args(self) -> dict[str, Any]:
        """Return constructor arguments while preserving the empty axis tuple that selects deterministic identity
        instead of random sampling.
        """
        args = super().get_transform_init_args()
        if not self.single_axis and type(self).__init__ is Flip3D.__init__:
            args.pop("single_axis")
        if self.flip_axes == ():
            args["flip_axes"] = self.flip_axes
        return args

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        flip_axes = self.flip_axes
        if flip_axes is None:
            if self.single_axis:
                flip_axes = (sampling.py_random.choice(self.axes),)
            else:
                flip_axes = tuple(axis for axis in self.axes if sampling.py_random.random() < 0.5)

        sampling.applied_overrides["flip_axes"] = flip_axes
        return SampledParams(params={"flip_axes": flip_axes, "volume_shape": _reference_volume_shape(targets)})

    def _get_label_transform_name(self, **params: Any) -> str | None:
        """Return the Flip3D semantic-mapping event for a realized orientation-reversing reflection, allowing mask3d
        and keypoint labels to follow it.

        Each voxel-index reflection changes orientation parity. An odd number of reflected axes has determinant
        negative and therefore applies the configured semantic mapping; an even number, including identity, preserves
        orientation.
        """
        flip_axes = params.get("flip_axes", ())
        return "Flip3D" if len(flip_axes) % 2 else None

    def _reads_strided(self, key: str, value: np.ndarray) -> bool:
        return type(self) is Flip3D

    def apply_to_volume(
        self,
        volume: Annotated[VolumeType, torch.Tensor],
        flip_axes: tuple[AxisIndex3D, ...],
        **params: Any,
    ) -> VolumeType:
        if not flip_axes:
            return volume
        axes = tuple(axis - 3 for axis in flip_axes) if isinstance(volume, torch.Tensor) else flip_axes
        return flip_volume(volume, axes)

    def apply_to_mask3d(
        self,
        mask3d: Annotated[VolumeType, torch.Tensor],
        flip_axes: tuple[AxisIndex3D, ...],
        **params: Any,
    ) -> VolumeType:
        return Flip3D.apply_to_volume(self, mask3d, flip_axes)

    def _flip_batch(
        self,
        volumes: Annotated[np.ndarray, torch.Tensor],
        flip_axes: tuple[AxisIndex3D, ...],
        **params: Any,
    ) -> np.ndarray:
        if not flip_axes:
            return volumes
        offset = -3 if isinstance(volumes, torch.Tensor) else 1
        return flip_volume(volumes, tuple(axis + offset for axis in flip_axes))

    def _apply_vector_field_target(
        self,
        target: str,
        field: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        flip_axes = params["flip_axes"]
        if not flip_axes:
            return field
        order = tuple(-(3 - axis) if axis in flip_axes else 3 - axis for axis in (2, 1, 0))
        return reorient_vector_field(field, order, spatial_rank=3)

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        flip_axes: tuple[AxisIndex3D, ...],
        volume_shape: tuple[int, int, int],
        **params: Any,
    ) -> np.ndarray:
        if not flip_axes:
            return keypoints
        return f3d.keypoints_flip_3d(keypoints, flip_axes, volume_shape)

    def inverse(self) -> Self:
        """Return a fixed self-inverse reflection for test-time augmentation when this transform has a deterministic
        axis subset configured.

        Raises:
            ValueError: If this transform is configured in random mode.

        """
        if self.flip_axes is None:
            raise ValueError("Cannot invert Flip3D in random mode. Set flip_axes for TTA.")
        return type(self)(axes=self.axes, flip_axes=self.flip_axes, p=1.0)


def _axis_orders(axes: tuple[AxisIndex3D, ...]) -> tuple[AxisOrder3D, ...]:
    return tuple(
        (depth, height, width)
        for depth, height, width in permutations(SPATIAL_AXES_3D)
        if all(axis == source or axis in axes for axis, source in enumerate((depth, height, width)))
    )


class TransposeAxes3D(Transform3D):
    """Permute spatial axes without flipping or interpolating voxels to train on scans stored in different
    axis orders while preserving landmark alignment.

    Swapping two axes reverses orientation and triggers configured label mappings. The identity and
    cyclic permutations preserve orientation. The output can share storage with the input.

    Args:
        axes (tuple[int, ...]): Two or three distinct axes eligible for permutation. Depth, height and
            width are numbered 0, 1 and 2. All permutations, including the identity, are equally likely.
            Default: (0, 1, 2).
        order (tuple[int, int, int] | None): Source axes in output depth, height and width order.
            Axes outside `axes` must stay in place. Default: None (sample a permutation).
        p (float): Probability of applying the transform. Default: 1.0.

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Examples:
        >>> import albumentations as A
        >>> import numpy as np
        >>> volume = np.zeros((2, 3, 5), dtype=np.float32)
        >>> pipeline = A.Compose([A.TransposeAxes3D(order=(2, 0, 1))])
        >>> pipeline(volume=volume)["volume"].shape
        (5, 2, 3)

    See Also:
        - `CubicSymmetry`: Include rotations and reflections.
        - `RandomRotate90_3D`: Rotate in a selected plane by multiples of 90 degrees.

    """

    _targets = VOLUME_GEOMETRIC_TARGETS
    _sampling_spatial_rank = None

    _target_apply_methods: ClassVar[Mapping[str, str]] = {
        "volume": "apply_to_volume",
        "mask3d": "apply_to_volume",
        "masks3d": "apply_to_volumes",
    }

    class InitSchema(BaseTransformInitSchema):
        axes: tuple[AxisIndex3D, ...]
        order: AxisOrder3D | None

        @model_validator(mode="after")
        def _validate_axes(self) -> Self:
            if len(self.axes) < 2 or len(set(self.axes)) != len(self.axes):
                raise ValueError("axes must contain two or three distinct spatial axes")
            if self.order is not None and self.order not in _axis_orders(self.axes):
                raise ValueError("order must permute only the selected axes")
            return self

    def __init__(
        self,
        axes: tuple[AxisIndex3D, ...] = SPATIAL_AXES_3D,
        order: AxisOrder3D | None = None,
        p: float = 1.0,
    ):
        super().__init__(p=p)
        self.axes = axes
        self.order = order
        self._orders = _axis_orders(axes) if order is None else ()

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        order = self.order if self.order is not None else sampling.py_random.choice(self._orders)
        sampling.applied_overrides["order"] = order
        return SampledParams(params={"order": order})

    def _get_label_transform_name(self, **params: Any) -> str | None:
        return "TransposeAxes3D" if params["order"] in ((0, 2, 1), (1, 0, 2), (2, 1, 0)) else None

    def _reads_strided(self, key: str, value: np.ndarray) -> bool:
        return True

    def apply_to_volume(
        self,
        volume: Annotated[VolumeType, torch.Tensor],
        order: AxisOrder3D,
        **params: Any,
    ) -> VolumeType:
        return f3d.transpose_axes_3d(volume, order)

    def apply_to_volumes(
        self,
        volumes: Annotated[np.ndarray, torch.Tensor],
        order: AxisOrder3D,
        **params: Any,
    ) -> np.ndarray:
        return f3d.transpose_axes_3d(volumes, order, batched=True)

    def apply_to_keypoints(self, keypoints: np.ndarray, order: AxisOrder3D, **params: Any) -> np.ndarray:
        return f3d.keypoints_transpose_axes_3d(keypoints, order)

    def _apply_vector_field_target(self, target: str, field: np.ndarray, **params: Any) -> np.ndarray:
        order = params["order"]
        if order == SPATIAL_AXES_3D:
            return field
        return _apply_reindexed_vector_field_3d(field, _CUBE_AXIS_PROBE.transpose(order))


class CubicSymmetry(Transform3D):
    """Randomly reorient a 3D volume with one of 48 exact cubic symmetries, using only axis permutations and
    reflections for interpolation-free augmentation.

    This transform is intended for augmentation. Use a transform with explicit deterministic parameters for TTA.

    This transform is a 3D extension of D4. While D4 handles the 8 symmetries
    of a square (4 rotations x 2 reflections), CubicSymmetry handles all 48 symmetries of a cube.
    Like D4, this transform does not create any interpolation artifacts as it only remaps voxels
    from one position to another without any interpolation.

    The 48 transformations consist of:
    - 24 rotations (orientation-preserving):
        * 4 rotations around each face diagonal (6 face diagonals x 4 rotations = 24)
    - 24 rotoreflections (orientation-reversing):
        * Reflection through a plane followed by any of the 24 rotations

    For a cube, these transformations preserve:
    - All face centers (6)
    - All vertex positions (8)
    - All edge centers (12)

    works with 3D volume data and masks of the shape (D, H, W) or (D, H, W, C)

    Args:
        p (float): Probability of applying the transform. Default: 1.0

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Note:
        - This transform is particularly useful for data augmentation in 3D medical imaging,
          crystallography, and voxel-based 3D modeling where the object's orientation
          is arbitrary.
        - All transformations preserve the object's chirality (handedness) when using
          pure rotations (indices 0-23) and invert it when using rotoreflections
          (indices 24-47).
        - A realized rotoreflection emits the `CubicSymmetry` label-mapping event. Configured semantic-mask mappings
          remap `mask3d` labels and aliases; configured keypoint mappings remap label fields without moving their
          transformed coordinate rows. Rotations do not emit this event.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> volume = np.random.randint(0, 256, (10, 100, 100), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (10, 100, 100), dtype=np.uint8)    # (D, H, W)
        >>> transform = A.CubicSymmetry(p=1.0)
        >>> transformed = transform(volume=volume, mask3d=mask3d)
        >>> transformed_volume = transformed["volume"]
        >>> transformed_mask3d = transformed["mask3d"]

    See Also:
        - D4: The 2D version that handles the 8 symmetries of a square

    """

    _targets = VOLUME_GEOMETRIC_TARGETS
    _sampling_spatial_rank = None
    _replay_reference_shape = (3, "volume_shape")

    def __init__(
        self,
        p: float = 1.0,
    ):
        super().__init__(p=p)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        """Generate cubic symmetry parameters: random index 0-47. Returns a structured plan with index for
        transform_cube and transform_cube_keypoints. For CubicSymmetry.

        Args:
            params (dict[str, Any]): Common execution parameters.
            data (dict[str, Any]): Preprocessed invocation data.
            targets (TargetSet): Active target metadata.
            sampling (SamplingContext): Call-local random streams and applied-configuration capture.

        Returns:
            SampledParams: Plan containing the randomly selected transformation index

        """
        # Randomly select one of 48 possible transformations
        volume_shape = _reference_volume_shape(targets)
        return SampledParams(params={"index": sampling.py_random.randint(0, 47), "volume_shape": volume_shape})

    def _get_label_transform_name(self, **params: Any) -> str | None:
        """Return the CubicSymmetry mapping event for a rotoreflection, while pure cube rotations preserve class
        meanings and must not alter semantic labels.
        """
        index = params.get("index")
        return "CubicSymmetry" if isinstance(index, int) and index >= 24 else None

    def apply_to_volume(self, volume: VolumeType, index: int, **params: Any) -> VolumeType:
        return f3d.transform_cube(volume, index)

    def _apply_vector_field_target(self, target: str, field: np.ndarray, **params: Any) -> np.ndarray:
        index = params["index"]
        if index == 0:
            return field
        return _apply_reindexed_vector_field_3d(field, f3d.transform_cube(_CUBE_AXIS_PROBE, index))

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        index: int,
        volume_shape: tuple[int, int, int],
        **params: Any,
    ) -> np.ndarray:
        return f3d.transform_cube_keypoints(keypoints, index, volume_shape=volume_shape)


class RandomRotate90_3D(Transform3D):  # noqa: N801 - Public API name specified by issue #388.
    """Rotate a volume by a random 90-degree multiple across one spatial axis pair, rotating mask3d and XYZ keypoints
    without reflections.

    Quarter turns swap the selected depth, height, or width lengths while preserving the channel axis.

    Axis indices always use `(depth, height, width)` order: `(0, 1)` rotates depth with height,
    `(0, 2)` rotates depth with width, and `(1, 2)` rotates height with width. A 90-degree or
    270-degree turn swaps the two selected lengths, so non-cubic input can change shape.
    A 180-degree turn and the identity preserve the original shape. The transform does not reflect data.

    Set both `axis_pair` and `group_element` for deterministic test-time augmentation. `inverse()`
    then returns the rotation that restores the original voxel and keypoint coordinates.

    Args:
        axis_pairs (tuple[tuple[int, int], ...]): Non-empty set of axis pairs sampled in random mode.
            Each pair must list two distinct axes in ascending `(depth, height, width)` order.
            Default: `((0, 1), (0, 2), (1, 2))`.
        axis_pair (tuple[int, int] | None): Fixed spatial axis pair. Set with `group_element` for
            deterministic TTA. Default: None.
        group_element (C4GroupElement | None): If set, always apply this C4 group element:
            `"e"`=identity, `"r90"`=90°, `"r180"`=180°, `"r270"`=270° counterclockwise.
            Use for TTA. Default: None (random choice).
        p (float): Probability of applying the transform. Default: 1.0.

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> volume = np.arange(2 * 3 * 5, dtype=np.uint8).reshape(2, 3, 5, 1)
        >>> transform = A.RandomRotate90_3D(axis_pair=(0, 2), group_element="r90", p=1.0)
        >>> result = transform(volume=volume)
        >>> result["volume"].shape
        (5, 3, 2, 1)

    See Also:
        - `Affine3D`: Sample continuous rotations with interpolation and optional scale or translation.

    """

    _targets = VOLUME_GEOMETRIC_TARGETS
    _sampling_spatial_rank = None
    _replay_reference_shape = (3, "volume_shape")

    class InitSchema(BaseTransformInitSchema):
        axis_pairs: tuple[AxisPair3D, ...]
        axis_pair: AxisPair3D | None
        group_element: C4GroupElement | None

        @model_validator(mode="after")
        def _validate_rotation_config(self) -> Self:
            if not self.axis_pairs:
                raise ValueError("axis_pairs must contain at least one spatial axis pair")
            if len(self.axis_pairs) != len(set(self.axis_pairs)):
                raise ValueError("axis_pairs must not contain duplicate axis pairs")
            pairs_to_validate = (*self.axis_pairs, *((self.axis_pair,) if self.axis_pair is not None else ()))
            for axis_pair in pairs_to_validate:
                if axis_pair[0] >= axis_pair[1]:
                    raise ValueError(
                        "Each axis pair must contain distinct axes in ascending (depth, height, width) order",
                    )
            return self

    def __init__(
        self,
        axis_pairs: tuple[AxisPair3D, ...] = DEFAULT_ROTATION_AXIS_PAIRS,
        axis_pair: AxisPair3D | None = None,
        group_element: C4GroupElement | None = None,
        p: float = 1.0,
    ):
        super().__init__(p=p)
        self.axis_pairs = axis_pairs
        self.axis_pair = axis_pair
        self.group_element = group_element

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        axis_pair = self.axis_pair if self.axis_pair is not None else sampling.py_random.choice(self.axis_pairs)
        if self.group_element is not None:
            group_element = self.group_element
        else:
            group_element = cast("C4GroupElement", sampling.py_random.choice(c4_group_elements))

        rotation_count = cast("RotationCount3D", fgeometric.C4_GROUP_ELEMENT_TO_K[group_element])

        sampling.applied_overrides.update({"axis_pair": axis_pair, "group_element": group_element})
        return SampledParams(
            params={
                "axis_pair": axis_pair,
                "rotation_count": rotation_count,
                "volume_shape": _reference_volume_shape(targets),
            }
        )

    def apply_to_volume(
        self,
        volume: VolumeType,
        axis_pair: AxisPair3D,
        rotation_count: RotationCount3D,
        **params: Any,
    ) -> VolumeType:
        return f3d.rotate90_3d(volume, rotation_count, axis_pair)

    def apply_to_mask3d(
        self,
        mask3d: VolumeType,
        axis_pair: AxisPair3D,
        rotation_count: RotationCount3D,
        **params: Any,
    ) -> VolumeType:
        return f3d.rotate90_3d(mask3d, rotation_count, axis_pair)

    def _apply_vector_field_target(
        self,
        target: str,
        field: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        axis_pair = params["axis_pair"]
        rotation_count = params["rotation_count"]
        if rotation_count == 0:
            return field
        return _apply_reindexed_vector_field_3d(
            field,
            f3d.rotate90_3d(_CUBE_AXIS_PROBE, rotation_count, axis_pair),
        )

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        axis_pair: AxisPair3D,
        rotation_count: RotationCount3D,
        volume_shape: tuple[int, int, int],
        **params: Any,
    ) -> np.ndarray:
        return f3d.keypoints_rotate90_3d(keypoints, rotation_count, axis_pair, volume_shape)

    def inverse(self) -> Self:
        """Return a deterministic transform whose quarter turns undo this rotation. Use after inference in TTA
        to restore predictions to the original orientation.

        Raises:
            ValueError: If this transform is configured in random mode.

        """
        if self.axis_pair is None or self.group_element is None:
            raise ValueError(
                "Cannot invert RandomRotate90_3D in random mode. Set axis_pair and group_element for TTA.",
            )
        return type(self)(
            axis_pair=self.axis_pair,
            group_element=C4_INVERSE[self.group_element],
            p=1.0,
        )


PatchOrigin3D = Annotated[tuple[int, int, int], AfterValidator(check_range_bounds(0, None))]
PatchPair3D = tuple[PatchOrigin3D, PatchOrigin3D]


def _patches_overlap(starts: PatchPair3D, patch_size: tuple[int, int, int]) -> bool:
    first, second = starts
    return (
        abs(first[0] - second[0]) < patch_size[0]
        and abs(first[1] - second[1]) < patch_size[1]
        and abs(first[2] - second[2]) < patch_size[2]
    )


def _patch_start_limits(targets: TargetSet, patch_size: tuple[int, int, int]) -> tuple[int, int, int]:
    depth, height, width = targets.ordered[0].raster_shape
    for view in targets.ordered[1:]:
        other_depth, other_height, other_width = view.raster_shape
        depth = min(depth, other_depth)
        height = min(height, other_height)
        width = min(width, other_width)
    patch_depth, patch_height, patch_width = patch_size
    return (depth - patch_depth, height - patch_height, width - patch_width)


def _patches_fit(starts: tuple[PatchOrigin3D, ...], limits: tuple[int, int, int]) -> bool:
    return all(z <= limits[0] and y <= limits[1] and x <= limits[2] for z, y, x in starts)


def _materialize_patch_operation(
    params: Mapping[str, Any],
    targets: TargetSet,
    transform: BasicTransform,
) -> Mapping[str, Any] | None:
    starts = params["starts"]
    if starts is None or not targets.ordered:
        return None
    if transform.replay_mode:
        limits = _patch_start_limits(targets, cast("PatchSwap3D | CoarseShuffle3D", transform).patch_size)
        if not _patches_fit(starts, limits):
            return None
    return params


class PatchSwap3D(VolumeOnlyTransform):
    """Exchange two disjoint cuboids within a volume to disrupt local context while preserving voxel values
    for self-supervised restoration tasks.

    The same regions move in every channel and every volume in a batch. Masks and annotations stay in
    place. For targets of different sizes, both patches must fit inside their shared spatial extent.
    If either patch cannot fit or the pair cannot be separated, all targets stay unchanged.
    After eight overlapping draws, the transform uses opposite corners.

    Args:
        patch_size (tuple[int, int, int]): Positive depth, height and width in voxels. Default: (4, 8, 8).
        starts (tuple[tuple[int, int, int], tuple[int, int, int]] | Literal["identity"] | None): Two
            nonnegative origins in (depth, height, width) order. The cuboids may touch but cannot overlap.
            Use "identity" to keep the input unchanged even when a swap would fit. Default: None (random).
        p (float): Probability of applying the swap. Default: 0.5.

    Targets:
        volume, volumes

    Image types:
        uint8, float16, float32

    Examples:
        >>> import albumentations as A
        >>> import numpy as np
        >>> volume = np.arange(8, dtype=np.uint8).reshape(1, 2, 4)
        >>> swap = A.PatchSwap3D(patch_size=(1, 2, 2), p=1)
        >>> A.Compose([swap])(volume=volume)["volume"].tolist()
        [[[2, 3, 0, 1], [6, 7, 4, 5]]]

    See Also:
        - `GridShuffle3D`: Rearrange whole grid cells together with their annotations.
        - `CoarseDropout3D`: Replace regions with a fill value.

    """

    _target_apply_methods: ClassVar[Mapping[str, str]] = {"volumes": "apply_to_volume"}
    _runtime_param_materializer = staticmethod(_materialize_patch_operation)

    class InitSchema(BaseTransformInitSchema):
        patch_size: Annotated[tuple[int, int, int], AfterValidator(check_range_bounds(1, None))]
        starts: PatchPair3D | Literal["identity"] | None

        @model_validator(mode="after")
        def _validate_disjoint_patches(self) -> Self:
            if isinstance(self.starts, tuple) and _patches_overlap(self.starts, self.patch_size):
                raise ValueError("starts must define two non-overlapping patches")
            return self

    def __init__(
        self,
        patch_size: tuple[int, int, int] = (4, 8, 8),
        starts: PatchPair3D | Literal["identity"] | None = None,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.patch_size = patch_size
        self.starts = starts

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        starts = self.starts
        if starts == "identity" or not targets.ordered:
            sampling.applied_overrides["starts"] = "identity"
            return SampledParams(params={"starts": None})
        limits = _patch_start_limits(targets, self.patch_size)
        corners = ((0, 0, 0), limits)
        cannot_fit = (
            min(limits) < 0 or _patches_overlap(corners, self.patch_size)
            if starts is None
            else not _patches_fit(starts, limits)
        )
        if cannot_fit:
            sampling.applied_overrides["starts"] = "identity"
            return SampledParams(params={"starts": None})

        if starts is None:
            # One flat draw selects two independent origins, including the last legal start on every axis.
            columns = limits[2] + 1
            plane = columns * (limits[1] + 1)
            count = plane * (limits[0] + 1)
            for _ in range(8):
                first, second = divmod(sampling.py_random.randrange(count * count), count)
                first_z, first_plane = divmod(first, plane)
                second_z, second_plane = divmod(second, plane)
                first_y, first_x = divmod(first_plane, columns)
                second_y, second_x = divmod(second_plane, columns)
                starts = ((first_z, first_y, first_x), (second_z, second_y, second_x))
                if not _patches_overlap(starts, self.patch_size):
                    break
            else:
                starts = corners
            sampling.applied_overrides["starts"] = starts
        return SampledParams(params={"starts": starts})

    def _reads_strided(self, key: str, value: np.ndarray) -> bool:
        return True

    def apply_to_volume(
        self,
        volume: Annotated[ImageInputT, torch.Tensor],
        starts: PatchPair3D,
        **params: Any,
    ) -> ImageInputT:
        return f3d.swap_patches_3d(volume, self.patch_size, starts)


def _sample_shuffle_starts(
    limits: tuple[int, int, int],
    size: tuple[int, int, int],
    count: int,
    sampling: SamplingContext,
) -> tuple[PatchOrigin3D, ...]:
    rng = sampling.py_random
    if count == 1:
        return ((rng.randint(0, limits[0]), rng.randint(0, limits[1]), rng.randint(0, limits[2])),)
    layers, rows, columns = (limit // step + 1 for limit, step in zip(limits, size, strict=True))
    capacity = layers * rows * columns
    z0, y0, x0 = (rng.randint(0, limit % step) for limit, step in zip(limits, size, strict=True))
    starts = []
    for index in rng.sample(range(capacity), min(count, capacity)):
        layer, cell = divmod(index, rows * columns)
        row, column = divmod(cell, columns)
        starts.append((z0 + layer * size[0], y0 + row * size[1], x0 + column * size[2]))
    return tuple(starts)


_NEIGHBORING_PATCH_CELLS: Final = tuple(product((-1, 0, 1), repeat=3))


def _has_overlapping_patches(starts: tuple[PatchOrigin3D, ...], size: tuple[int, int, int]) -> bool:
    if len(starts) <= 1:
        return False
    depth, height, width = size
    first_z, first_y, first_x = starts[0]
    offset = (first_z % depth, first_y % height, first_x % width)
    if all((z % depth, y % height, x % width) == offset for z, y, x in starts):
        return len(set(starts)) != len(starts)

    # Overlapping origins can only occupy the same cell or neighboring cells.
    occupied: dict[tuple[int, int, int], PatchOrigin3D] = {}
    for origin in starts:
        z, y, x = origin
        cell = (z // depth, y // height, x // width)
        for dz, dy, dx in _NEIGHBORING_PATCH_CELLS:
            neighbor = occupied.get((cell[0] + dz, cell[1] + dy, cell[2] + dx))
            if neighbor is not None and _patches_overlap((origin, neighbor), size):
                return True
        occupied[cell] = origin
    return False


class FixedMeanContrast(VolumeOnlyTransform):
    """Scale a volume's contrast around its global mean to change intensity spread while keeping the
    same center whenever clipping permits.

    Args:
        factor_range (tuple[float, float]): Inclusive range for the nonnegative contrast factor.
            Zero produces a constant at the global mean. One preserves the input. Values above one
            increase contrast. Default: (0.75, 1.25).
        clip_to_input_bounds (bool): Clip to the minimum and maximum of each input volume when enabled.
            Otherwise clip to the dtype's image range. Default: False.
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        volume, volumes

    Image types:
        uint8, float16, float32

    Note:
        - The mean includes every channel and voxel in each volume. The same factor applies across a batch.
        - Clipping or integer quantization can change the mean. Masks and landmarks stay unchanged.

    Examples:
        >>> import albumentations as A
        >>> import numpy as np
        >>> volume = np.array([[[0.25]], [[0.75]]], dtype=np.float32)
        >>> pipeline = A.Compose([A.FixedMeanContrast(factor_range=(2, 2), p=1)])
        >>> pipeline(volume=volume)["volume"].ravel().tolist()
        [0.0, 1.0]

    See Also:
        - `RandomBrightnessContrast`: Adjust brightness and contrast in images and volumes.
        - `Invert`: Reverse contrast about the midpoint or individual channel means.

    """

    class InitSchema(BaseTransformInitSchema):
        factor_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, float(np.finfo(np.float32).max))),
            AfterValidator(nondecreasing),
        ]
        clip_to_input_bounds: bool

    def __init__(
        self,
        factor_range: tuple[float, float] = (0.75, 1.25),
        clip_to_input_bounds: bool = False,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.factor_range = factor_range
        self.clip_to_input_bounds = clip_to_input_bounds

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        lower, upper = self.factor_range
        factor = lower if lower == upper else sampling.py_random.uniform(lower, upper)
        sampling.applied_overrides["factor_range"] = (factor, factor)
        return SampledParams(params={"factor": factor})

    def apply_to_volume(
        self,
        volume: Annotated[ImageInputT, torch.Tensor],
        factor: float,
        **params: Any,
    ) -> ImageInputT:
        return f3d.fixed_mean_contrast(volume, factor, self.clip_to_input_bounds)


class ClipPercentiles(VolumeOnlyTransform):
    """Clamp a volume's intensity tails at chosen percentiles to suppress outliers while preserving
    values between the two cutoffs.

    Args:
        percentiles (tuple[float, float]): Lower and upper percentiles from 0 to 100, using linear
            interpolation between ranks. Equal percentiles select a single value. Default: (1, 99).
        scope (Literal["volume", "channel"]): Use shared cutoffs from the full volume or separate
            cutoffs from each channel's spatial values. Default: "volume".
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        volume, volumes

    Image types:
        uint8, float16, float32

    Note:
        - Each volume in a batch computes its own cutoffs. Constant volumes stay unchanged.
        - Cutoffs are represented in the input dtype. For uint8, fractional cutoffs round to the
          nearest integer with ties to even.

    Examples:
        >>> import albumentations as A
        >>> import numpy as np
        >>> volume = np.array([[[0, 4, 8, 12]]], dtype=np.uint8)
        >>> pipeline = A.Compose([A.ClipPercentiles(percentiles=(25, 75), p=1)])
        >>> pipeline(volume=volume)["volume"].tolist()
        [[[3, 4, 8, 9]]]

    See Also:
        - `AutoContrast`: Stretch the remaining intensity range after cutting histogram tails.
        - `FixedMeanContrast`: Scale deviations around the volume mean.

    """

    class InitSchema(BaseTransformInitSchema):
        percentiles: Annotated[
            tuple[float, float], AfterValidator(check_range_bounds(0, 100)), AfterValidator(nondecreasing)
        ]
        scope: Literal["volume", "channel"]

    def __init__(
        self,
        percentiles: tuple[float, float] = (1, 99),
        scope: Literal["volume", "channel"] = "volume",
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.percentiles = percentiles
        self.scope = scope

    def apply_to_volume(self, volume: Annotated[ImageInputT, torch.Tensor], **params: Any) -> ImageInputT:
        return f3d.clip_percentiles(volume, self.percentiles, self.scope)


class StdShiftIntensity(VolumeOnlyTransform):
    """Shift a volume's brightness by a multiple of its population standard deviation to scale the
    perturbation with the input's contrast.

    Args:
        factor_range (tuple[float, float]): Inclusive range of signed multipliers. Negative values
            darken the volume and positive values brighten it. Default: (-0.1, 0.1).
        scope (Literal["volume", "channel"]): Compute one statistic over every voxel and channel,
            or compute one over the spatial axes of each channel. Default: "volume".
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        volume, volumes

    Image types:
        uint8, float16, float32

    Note:
        - A batch shares the sampled factor. Each volume computes its own standard deviation.
        - A zero standard deviation gives zero shift. The output is clipped to the dtype's image range.
          For uint8, the offset is truncated toward zero before addition.

    Examples:
        >>> import albumentations as A
        >>> import numpy as np
        >>> volume = np.array([[[0.25, 0.75]]], dtype=np.float32)
        >>> pipeline = A.Compose([A.StdShiftIntensity(factor_range=(0.5, 0.5), p=1)])
        >>> pipeline(volume=volume)["volume"].tolist()
        [[[0.375, 0.875]]]

    See Also:
        - `FixedMeanContrast`: Scale intensity deviations around the volume mean.
        - `RandomBrightnessContrast`: Adjust brightness with an offset independent of standard deviation.

    """

    class InitSchema(BaseTransformInitSchema):
        factor_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(-float(np.finfo(np.float32).max), float(np.finfo(np.float32).max))),
            AfterValidator(nondecreasing),
        ]
        scope: Literal["volume", "channel"]

    def __init__(
        self,
        factor_range: tuple[float, float] = (-0.1, 0.1),
        scope: Literal["volume", "channel"] = "volume",
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.factor_range = factor_range
        self.scope = scope

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        lower, upper = self.factor_range
        factor = lower if lower == upper else sampling.py_random.uniform(lower, upper)
        sampling.applied_overrides["factor_range"] = (factor, factor)
        return SampledParams(params={"factor": factor})

    def apply_to_volume(
        self,
        volume: Annotated[ImageInputT, torch.Tensor],
        factor: float,
        **params: Any,
    ) -> ImageInputT:
        return f3d.std_shift_intensity(volume, factor, self.scope)


class CoarseShuffle3D(VolumeOnlyTransform):
    """Shuffle voxels within local cuboids to disrupt texture while preserving each channel's histogram
    and leaving the surrounding volume unchanged.

    Each channel gets an independent permutation. A batch shares the regions and permutations across items.
    Masks and annotations stay in place. If a patch cannot fit in every volume, all volumes stay unchanged.

    Args:
        patch_size (tuple[int, int, int]): Positive depth, height and width in voxels. Default: (4, 8, 8).
        num_patches (int): Number of non-overlapping cuboids. A single patch can start anywhere it fits.
            Multiple patches occupy distinct cells of a randomly offset grid, up to its capacity.
            Zero selects the identity. Default: 1.
        starts (tuple[tuple[int, int, int], ...] | None): Fixed origins in (depth, height, width) order.
            Provide one per patch or use None for random locations. Default: None.
        shuffle_seed (int | None): Nonnegative seed for the within-patch permutations. Set together
            with `starts` to reproduce the same shuffle. Default: None (sample on each call).
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        volume, volumes

    Image types:
        uint8, float16, float32

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> volume = np.arange(64, dtype=np.uint8).reshape(2, 4, 8)
        >>> pipeline = A.Compose([A.CoarseShuffle3D(patch_size=(2, 2, 3), num_patches=2, p=1)])
        >>> output = pipeline(volume=volume)["volume"]
        >>> np.array_equal(np.sort(output, axis=None), volume.ravel())
        True

    See Also:
        - `PatchSwap3D`: Exchange two patches while keeping their contents intact.
        - `GridShuffle3D`: Move grid cells and associated annotations together.

    """

    _target_apply_methods: ClassVar[Mapping[str, str]] = {"volumes": "apply_to_volume"}
    _runtime_param_materializer = staticmethod(_materialize_patch_operation)

    class InitSchema(BaseTransformInitSchema):
        patch_size: Annotated[tuple[int, int, int], AfterValidator(check_range_bounds(1, None))]
        num_patches: NonNegativeInt
        starts: tuple[PatchOrigin3D, ...] | None
        shuffle_seed: NonNegativeInt | None

        @model_validator(mode="after")
        def _validate_origins(self) -> Self:
            if self.starts is not None:
                if len(self.starts) != self.num_patches:
                    raise ValueError("starts must contain one origin per patch")
                if _has_overlapping_patches(self.starts, self.patch_size):
                    raise ValueError("starts must define non-overlapping patches")
            return self

    def __init__(
        self,
        patch_size: tuple[int, int, int] = (4, 8, 8),
        num_patches: int = 1,
        starts: tuple[PatchOrigin3D, ...] | None = None,
        shuffle_seed: int | None = None,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.starts = starts
        self.shuffle_seed = shuffle_seed

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        starts = self.starts
        if self.num_patches and targets.ordered and self.patch_size != (1, 1, 1):
            limits = _patch_start_limits(targets, self.patch_size)
            if starts is None and min(limits) >= 0:
                starts = _sample_shuffle_starts(limits, self.patch_size, self.num_patches, sampling)
            elif starts is not None and not _patches_fit(starts, limits):
                starts = None
        else:
            starts = None
        if not starts:
            sampling.applied_overrides.update({"starts": None, "num_patches": 0})
            return SampledParams(params={"starts": None, "shuffle_seed": None})

        seed = self.shuffle_seed if self.shuffle_seed is not None else sampling.py_random.getrandbits(63)
        sampling.applied_overrides.update({"num_patches": len(starts), "starts": starts, "shuffle_seed": seed})
        return SampledParams(params={"starts": starts, "shuffle_seed": seed})

    def _reads_strided(self, key: str, value: np.ndarray) -> bool:
        return True

    def apply_to_volume(
        self,
        volume: Annotated[ImageInputT, torch.Tensor],
        starts: tuple[PatchOrigin3D, ...],
        shuffle_seed: int,
        **params: Any,
    ) -> ImageInputT:
        return f3d.shuffle_patches_3d(volume, self.patch_size, starts, np.random.default_rng(shuffle_seed))


class GridShuffle3D(Transform3D):
    """Randomly shuffles the grid's cells on a 3D volume, mask3d, or keypoints,
    effectively rearranging patches within the volume.

    This transformation divides the volume into a 3D grid and then permutes these grid cells based on a random mapping.
    Unlike the 2D version, this does not support bounding boxes as 3D bounding boxes are not yet implemented.

    Args:
        grid_zyx (tuple[int, int, int]): Size of the grid for splitting the volume into cells along (Z, Y, X) axes,
            corresponding to (depth, height, width) dimensions. Each cell is shuffled randomly.
            For example, (2, 3, 3) will divide the volume into 2 slices along Z, 3 along Y, and 3 along X,
            resulting in 18 cells to be shuffled.
            Default: (2, 2, 2)
        p (float): Probability that the transform will be applied. Should be in the range [0, 1].
            Default: 0.5

    Targets:
        volume, volumes, mask3d, masks3d, keypoints, gradient3d, displacement3d, vector_field3d, normal3d

    Image types:
        uint8, float16, float32

    Note:
        - This transform maintains consistency across all targets. If applied to a volume and its corresponding
          mask3d or keypoints, the same shuffling will be applied to all.
        - The number of cells in the grid should be at least 2 (i.e., grid_zyx should be at least (1, 1, 2), (1, 2, 1),
          (2, 1, 1) or larger) for the transform to have any effect.
        - Keypoints are moved along with their corresponding grid cell.
        - The grid_zyx parameter corresponds to volume dimensions: Z (depth), Y (height), X (width).

    Mathematical Formulation:
        1. The volume is divided into a grid of size (d, m, n) as specified by the 'grid_zyx' parameter.
        2. A random permutation P of integers from 0 to (d*m*n - 1) is generated.
        3. Each cell in the grid is assigned a number from 0 to (d*m*n - 1) in depth-row-column-major order.
        4. The cells are then rearranged according to the permutation P.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> # Prepare sample data
        >>> volume = np.random.randint(0, 256, (10, 100, 100), dtype=np.uint8)  # (D, H, W)
        >>> mask3d = np.random.randint(0, 2, (10, 100, 100), dtype=np.uint8)    # (D, H, W)
        >>> keypoints = np.array([[20, 30, 5], [60, 70, 8]], dtype=np.float32)  # (x, y, z)
        >>> keypoint_labels = [1, 2]  # Labels for each keypoint
        >>>
        >>> # Define transform with grid_zyx as a tuple (Z, Y, X)
        >>> transform = A.Compose([
        ...     A.GridShuffle3D(grid_zyx=(2, 3, 3), p=1.0),
        ... ], keypoint_params=A.KeypointParams(coord_format='xyz', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     volume=volume,
        ...     mask3d=mask3d,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> transformed_volume = transformed['volume']           # Grid-shuffled volume
        >>> transformed_mask3d = transformed['mask3d']           # Grid-shuffled mask
        >>> transformed_keypoints = transformed['keypoints']     # Grid-shuffled keypoints
        >>> transformed_keypoint_labels = transformed['keypoint_labels']  # Labels remain unchanged

    """

    class InitSchema(BaseTransformInitSchema):
        grid_zyx: Annotated[tuple[int, int, int], AfterValidator(check_range_bounds(1, None))]

    _targets = VOLUME_GEOMETRIC_TARGETS

    def __init__(
        self,
        grid_zyx: tuple[int, int, int] = (2, 2, 2),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.grid_zyx = grid_zyx

    def apply_to_volume(
        self,
        volume: VolumeType,
        tiles: np.ndarray,
        mapping: list[int],
        **params: Any,
    ) -> VolumeType:
        return f3d.swap_tiles_on_volume(volume, tiles, mapping)

    def _apply_vector_field_target(
        self,
        target: str,
        field: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        tiles = params["tiles"]
        mapping = params["mapping"]
        result = _shuffle_vector_field_3d(
            field,
            tiles,
            mapping,
            displacement=target == "displacement3d",
        )
        return field if result is field else restore_vector_field_dtype(result, field.dtype)

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        tiles: np.ndarray,
        mapping: list[int],
        **params: Any,
    ) -> np.ndarray:
        return f3d.swap_tiles_on_keypoints_3d(keypoints, tiles, mapping)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        volume_shape = _sampling_volume_shape(targets)

        original_tiles = f3d.split_uniform_grid_3d(
            volume_shape,
            self.grid_zyx,
            sampling.random_generator,
        )
        shape_groups = f3d.create_shape_groups_3d(original_tiles)
        mapping = f3d.shuffle_tiles_within_shape_groups_3d(
            shape_groups,
            sampling.random_generator,
        )

        return SampledParams(params={"tiles": original_tiles, "mapping": mapping})
