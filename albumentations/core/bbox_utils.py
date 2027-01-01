"""Utilities for handling bounding box operations during image augmentation. o

This module provides tools for processing bounding boxes in various formats (COCO, Pascal VOC, YOLO, cxcywh),
converting between coordinate systems, normalizing and denormalizing coordinates, filtering
boxes based on visibility and size criteria, and performing transformations on boxes to match
image augmentations. It forms the core functionality for all bounding box-related operations
in the albumentations library.
"""

import math
from collections.abc import Sequence
from typing import Annotated, Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from albumentations.augmentations.utils import handle_empty_array
from albumentations.core._bbox_precision import _hbb_minimum_mask, _hbb_small_mask
from albumentations.core.type_definitions import MONO_CHANNEL_DIMENSIONS, NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS

from .utils import DataProcessor, Params, name_renamed_parameter

__all__ = [
    "BboxParams",
    "BboxProcessor",
    "check_bboxes",
    "convert_bboxes_from_albumentations",
    "convert_bboxes_to_albumentations",
    "denormalize_bboxes",
    "filter_bboxes",
    "normalize_bboxes",
    "obb_corner_extents",
    "obb_polygons_reach_image",
    "obb_to_polygons",
    "polygons_to_obb",
    "union_of_bboxes",
]

BBOX_OBB_MIN_COLUMNS = 5
# Normalized overshoot that float32 coordinates and trigonometry can add to a corner lying exactly on the image edge.
_OBB_EDGE_TOLERANCE = 1e-6


class BboxParams(Params):
    """Configure how Compose reads, clips and filters bounding boxes to keep object labels aligned
    with the boxes that survive augmentation.

    Args:
        coord_format (Literal['coco', 'pascal_voc', 'albumentations', 'yolo', 'cxcywh']):
            Coordinate format of bounding boxes.
            Should be one of:
            - 'coco': [x_min, y_min, width, height], e.g. [97, 12, 150, 200].
            - 'pascal_voc': [x_min, y_min, x_max, y_max], e.g. [97, 12, 247, 212].
            - 'albumentations': like pascal_voc but normalized in [0, 1] range, e.g. [0.2, 0.3, 0.4, 0.5].
            - 'yolo': [x_center, y_center, width, height] normalized in [0, 1] range, e.g. [0.1, 0.2, 0.3, 0.4].
            - 'cxcywh': [x_center, y_center, width, height] in pixel coordinates, e.g. [50, 50, 40, 60].

        bbox_type (Literal['hbb', 'obb']): Bounding box type.
            - 'hbb': axis-aligned boxes with 4 coords (default).
            - 'obb': oriented boxes with angle as the 5th coord.

        label_fields (Sequence[str] | None): List of fields that are joined with boxes,
            e.g., ['class_labels', 'scores']. Default: None. A field that `KeypointParams.label_fields` also lists needs
            one value per box and per keypoint, and returns the labels of the boxes. An array field whose dtype cannot
            hold a label that a donor or `label_mapping` adds returns as a float or object array.

        min_area (float): Minimum box area in square pixels after any requested clipping. Default: 0.0.

        min_visibility (float): Minimum fraction of area for a bounding box to remain this box in the result.
            Should be in [0.0, 1.0] range. Default: 0.0. The fraction is the clipped area divided by the area of the box
            as it entered the current filtering step, so it can drop below 1 only with `clip_after_transform=True`.
            With clipping and `check_each_transform=True`, each step measures against the box already clipped by
            earlier steps, so across several cropping or affine transforms the fractions multiply and the visible part
            of the original box can end below `min_visibility`. `check_each_transform=False` filters once at the end
            against the transformed, unclipped box, which for chained crops is the visible fraction of the original
            box. Without clipping the box passes this test, though `min_area`, `min_width`, `min_height` and transforms
            that filter boxes themselves, such as `MaskDropout`, can still remove it. The fraction is the visible share
            only for horizontal boxes: a clipped oriented box is measured by its axis-aligned wrapper, so its ratio can
            differ from the visible share of the polygon and even exceed 1.

        min_width (float): Minimum box width in output pixels, even for normalized input. Default: 0.0.

        min_height (float): Minimum box height in output pixels, even for normalized input. Default: 0.0.

        check_each_transform (bool): Filter after operations that can affect boxes. If False, filter only
            at the end of the pipeline. Default: True.

        clip_bboxes_on_input (bool): If True, clips bounding boxes to image boundaries once at pipeline start
            (during preprocessing). Use this to fix invalid input data (e.g., YOLO coordinates like -1e-6).
            For OBB: clipping is lossy—boxes with corners outside [0, 1] become axis-aligned (angle=0).
            Recommend False for OBB when using Affine/rotation. Default: False.

        filter_invalid_bboxes (bool): If True, filters out invalid bounding boxes (e.g., boxes with negative dimensions
            or boxes where x_max < x_min or y_max < y_min) at the beginning of the pipeline. If
            clip_bboxes_on_input=True, filtering is applied after clipping. Default: False.

        max_accept_ratio (float | None): Maximum allowed aspect ratio for bounding boxes. The aspect ratio is calculated
            as max(width/height, height/width), so it's always >= 1. Boxes with aspect ratio greater than this value
            will be filtered out. For example, if max_accept_ratio=3.0, boxes with width:height or height:width ratios
            greater than 3:1 will be removed. Set to None to disable aspect ratio filtering. Default: None.

        clip_after_transform (bool): Clip boxes to the current image at each filtering step. For horizontal
            boxes, clip coordinates to [0, 1]. For oriented boxes that cross the frame, clip the rotated
            corners and return their axis-aligned wrapper with angle 0. If False, measure boxes with any
            part outside the image included. Default: True.

    Note:
        - Compose converts boxes to normalized corners before input clipping and invalid-box removal.
          It applies any outstanding filter before converting the surviving boxes back to the input format.
        - Horizontal boxes must meet every enabled minimum after any requested clipping. Equality counts.
          Near a limit, the filter checks whether the stored edges can represent a qualifying side or area
          after rounding. It leaves the coordinates unchanged by this comparison.
        - Float64 inputs return float64 boxes. Other inputs return float32 boxes. Normalized float64 corners
          retain their precision for the comparison. Pascal VOC corners can round to float32 both in pixels
          and during normalization, even for float64 input.

    Examples:
        >>> import albumentations as A
        >>> import numpy as np
        >>> from albumentations import BboxParams
        >>> # A 32 by 32 box meets the area minimum exactly.
        >>> bbox_params = BboxParams(
        ...     coord_format='coco',
        ...     label_fields=['class_labels'],
        ...     min_area=1024,
        ...     min_visibility=0.1
        ... )
        >>> augment = A.Compose([A.NoOp(p=1)], bbox_params=bbox_params)
        >>> boxes = np.array([[16, 16, 32, 32], [0, 0, 31, 32]], dtype=np.float32)
        >>> result = augment(image=np.zeros((64, 64, 3), dtype=np.uint8), bboxes=boxes, class_labels=["cat", "dog"])
        >>> result["class_labels"]
        ['cat']

        >>> # Create BboxParams that clips and filters invalid boxes
        >>> bbox_params = BboxParams(
        ...     coord_format='pascal_voc',
        ...     clip_bboxes_on_input=True,
        ...     filter_invalid_bboxes=True
        ... )
        >>> # Create BboxParams that filters extremely elongated boxes
        >>> bbox_params = BboxParams(
        ...     coord_format='yolo',
        ...     max_accept_ratio=5.0,  # Filter boxes with aspect ratio > 5:1
        ...     clip_bboxes_on_input=True
        ... )
        >>> # Create BboxParams for OBB with clipping after transforms
        >>> bbox_params = BboxParams(
        ...     coord_format='albumentations',
        ...     bbox_type='obb',
        ...     clip_after_transform=True,  # Clip all corners inside bounds
        ... )
        >>> # Create BboxParams with lenient clipping (allows temporary excursions)
        >>> bbox_params = BboxParams(
        ...     coord_format='yolo',
        ...     clip_bboxes_on_input=True,  # Fix input errors
        ...     clip_after_transform=False  # Allow boxes to go outside temporarily
        ... )
        >>> # Create BboxParams for cxcywh (center + wh in pixels)
        >>> bbox_params = BboxParams(
        ...     coord_format='cxcywh',
        ...     label_fields=['class_ids'],
        ... )

    """

    class InitSchema(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        # Coordinate format
        coord_format: Literal["coco", "pascal_voc", "albumentations", "yolo", "cxcywh"]

        # Bbox type
        bbox_type: Literal["hbb", "obb"]

        # Label fields
        label_fields: Sequence[str] | None

        # Filtering parameters with validation using Field constraints
        min_area: Annotated[float, Field(ge=0)]
        min_visibility: Annotated[float, Field(ge=0, le=1)]
        min_width: Annotated[float, Field(ge=0)]
        min_height: Annotated[float, Field(ge=0)]
        max_accept_ratio: Annotated[float, Field(ge=1)] | None

        # Clipping parameters
        clip_bboxes_on_input: bool
        filter_invalid_bboxes: bool
        clip_after_transform: bool

        # Other
        check_each_transform: bool

    @name_renamed_parameter({"format": "coord_format"})
    def __init__(
        self,
        coord_format: Literal["coco", "pascal_voc", "albumentations", "yolo", "cxcywh"],
        label_fields: Sequence[Any] | None = None,
        bbox_type: Literal["hbb", "obb"] = "hbb",
        min_area: float = 0.0,
        min_visibility: float = 0.0,
        min_width: float = 0.0,
        min_height: float = 0.0,
        check_each_transform: bool = True,
        filter_invalid_bboxes: bool = False,
        max_accept_ratio: float | None = None,
        clip_bboxes_on_input: bool = False,
        clip_after_transform: bool = True,
    ):
        # Validate all parameters using InitSchema
        validated = self.InitSchema(
            coord_format=coord_format,
            bbox_type=bbox_type,
            label_fields=label_fields,
            min_area=min_area,
            min_visibility=min_visibility,
            min_width=min_width,
            min_height=min_height,
            check_each_transform=check_each_transform,
            clip_bboxes_on_input=clip_bboxes_on_input,
            filter_invalid_bboxes=filter_invalid_bboxes,
            max_accept_ratio=max_accept_ratio,
            clip_after_transform=clip_after_transform,
        )

        # Use validated values
        super().__init__(validated.coord_format, validated.label_fields)
        self.coord_format = validated.coord_format

        self.bbox_type = validated.bbox_type
        self.min_area = validated.min_area
        self.min_visibility = validated.min_visibility
        self.min_width = validated.min_width
        self.min_height = validated.min_height
        self.check_each_transform = validated.check_each_transform
        self.clip_bboxes_on_input = validated.clip_bboxes_on_input
        self.filter_invalid_bboxes = validated.filter_invalid_bboxes
        self.max_accept_ratio = validated.max_accept_ratio
        self.clip_after_transform = validated.clip_after_transform

    def to_dict_private(self) -> dict[str, Any]:
        """Return private dict of BboxParams for serialization. Contains bbox_type,
        min_area, etc. For save/load pipelines; not public API.

        Returns:
            dict[str, Any]: Dictionary containing the bounding box parameters.

        """
        data = super().to_dict_private()
        data.update(
            {
                "bbox_type": self.bbox_type,
                "min_area": self.min_area,
                "min_visibility": self.min_visibility,
                "min_width": self.min_width,
                "min_height": self.min_height,
                "check_each_transform": self.check_each_transform,
                "clip_bboxes_on_input": self.clip_bboxes_on_input,
                "filter_invalid_bboxes": self.filter_invalid_bboxes,
                "max_accept_ratio": self.max_accept_ratio,
                "clip_after_transform": self.clip_after_transform,
            },
        )
        return data

    @classmethod
    def is_serializable(cls) -> bool:
        """Return True; BboxParams can be serialized (to_dict_private, from_dict). Check when
        saving or loading Compose to decide whether to persist params.

        Returns:
            bool: Always returns True as BboxParams is serializable.

        """
        return True

    @classmethod
    def get_class_fullname(cls) -> str:
        """Return the full class name 'BboxParams' for serialization/deserialization. Call when
        saving or loading Compose to reconstruct BboxParams from dict.

        Returns:
            str: The string "BboxParams".

        """
        return "BboxParams"

    def __repr__(self) -> str:
        return (
            f"BboxParams(coord_format={self.coord_format}, label_fields={self.label_fields}, "
            f"bbox_type={self.bbox_type}, min_area={self.min_area},"
            f" min_visibility={self.min_visibility}, min_width={self.min_width}, min_height={self.min_height},"
            f" check_each_transform={self.check_each_transform}, clip_bboxes_on_input={self.clip_bboxes_on_input},"
            f" clip_after_transform={self.clip_after_transform})"
        )

    def make_empty_bboxes_array(self) -> np.ndarray:
        """Build an empty (0, C) float32 bboxes ndarray for an empty instance list; C is HBB width or
        minimum OBB columns for preprocess.
        """
        cols = NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS if self.bbox_type == "hbb" else BBOX_OBB_MIN_COLUMNS
        return np.array([], dtype=np.float32).reshape(0, cols)


class BboxProcessor(DataProcessor[BboxParams]):
    """DataProcessor for bboxes: conversion, validation, clipping, filtering. Uses
    BboxParams; supports additional_targets so one Compose handles multiple bbox fields.

    This class handles the preprocessing and postprocessing of bounding boxes
    during the augmentation pipeline. Use additional_targets to process multiple
    bbox fields in one Compose (e.g. {'bbox2': 'bboxes'}). Includes format
    conversion, validation, clipping, and filtering.

    Args:
        params (BboxParams): Parameters that control bounding box processing.
            See BboxParams class for details.
        additional_targets (dict[str, str] | None): Dictionary with additional targets to process.
            Keys are names of additional targets, values are their types.
            For example: {'bbox2': 'bboxes'} will handle 'bbox2' as another bounding box target.
            Default: None.

    Note:
        The processing order for bounding boxes is:
        1. Convert to albumentations format (normalized pascal_voc)
        2. Clip boxes to image boundaries (if params.clip=True)
        3. Filter invalid boxes (if params.filter_invalid_bboxes=True)
        4. Apply transformations
        5. Filter boxes based on min_area, min_visibility, min_width, min_height
        6. Convert back to the original format

    Examples:
        >>> import albumentations as A
        >>> # Process COCO format bboxes with class labels
        >>> params = A.BboxParams(
        ...     coord_format='coco',
        ...     label_fields=['class_labels'],
        ...     min_area=1024,
        ...     min_visibility=0.1
        ... )
        >>> processor = BboxProcessor(params)
        >>>
        >>> # Process multiple bbox fields
        >>> params = A.BboxParams('pascal_voc')
        >>> processor = BboxProcessor(
        ...     params,
        ...     additional_targets={'bbox2': 'bboxes'}
        ... )

    """

    binds_instance_masks: bool = False  # `instance_binding` keeps one `masks` row per box

    def __init__(self, params: BboxParams, additional_targets: dict[str, str] | None = None):
        super().__init__(params, additional_targets)

    @property
    def default_data_name(self) -> str:
        """Return the default key for bbox data in the pipeline: 'bboxes'. Required by
        DataProcessor base for add_targets and data_fields.

        Returns:
            str: The string 'bboxes'.

        """
        return "bboxes"

    def _create_empty_array(self) -> np.ndarray:
        """Create an empty bbox array (0 rows, 4 or 5 cols for hbb/obb). Call when the user
        passes an empty list for bboxes so the pipeline has a valid array shape.
        """
        return self.params.make_empty_bboxes_array()

    @property
    def _coordinate_count(self) -> int:
        return NUM_BBOXES_COLUMNS_IN_ALBUMENTATIONS if self.params.bbox_type == "hbb" else BBOX_OBB_MIN_COLUMNS

    def ensure_transforms_valid(self, transforms: Sequence[object]) -> None:
        """Validate that all transforms support configured bbox_type (e.g. OBB). Raises if any
        DualTransform lacks OBB support. Called at Compose init.

        Args:
            transforms (Sequence[object]): Sequence of transforms to validate.

        Raises:
            ValueError: If any DualTransform doesn't support OBB when bbox_type='obb'.

        """
        if self.params.bbox_type != "obb":
            return  # Only validate for OBB

        from albumentations.core.composition import BaseCompose
        from albumentations.core.transforms_interface import DualTransform, ImageOnlyTransform

        unsupported: list[str] = []

        def check_transform(transform: object) -> None:
            # Skip ImageOnly (they don't touch bboxes)
            if isinstance(transform, ImageOnlyTransform):
                return

            # Recursively check nested BaseCompose
            if isinstance(transform, BaseCompose):
                for t in transform.transforms:
                    check_transform(t)
                return

            if isinstance(transform, DualTransform):
                supported_types = getattr(transform, "_supported_bbox_types", frozenset({"hbb"}))
                if "obb" not in supported_types:
                    unsupported.append(transform.__class__.__name__)

        for transform in transforms:
            check_transform(transform)

        if unsupported:
            msg = (
                f"The following transforms do not support OBB bounding boxes: {unsupported}. "
                f"Either remove these transforms or use bbox_type='hbb'."
            )
            raise ValueError(msg)

    def filter_with_keep_mask(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter bboxes and also return the boolean keep mask so Compose can mirror the same
        survival decision onto masks (positional) and keypoints (by surviving id).

        Compose's `check_data_post_transform` calls this so it can mirror the bbox survival
        decision onto positional masks and onto keypoints (by surviving `_instance_id`
        membership) without recomputing the criteria.

        Args:
            data (np.ndarray): Array of bounding boxes in Albumentations format.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information for validation.

        Returns:
            tuple[np.ndarray, np.ndarray]: `(filtered_bboxes, keep_mask)` where `keep_mask` has
                the same length as the input `data`.

        """
        if not len(data):
            return _empty_filter_result(data, self.params.bbox_type), np.zeros(0, dtype=bool)
        shape_2d = shape[:2] if len(shape) == 3 else shape
        params = self.params
        return filter_bboxes_with_mask(
            data,
            shape_2d,
            params.bbox_type,
            min_area=params.min_area,
            min_visibility=params.min_visibility,
            min_width=params.min_width,
            min_height=params.min_height,
            max_accept_ratio=params.max_accept_ratio,
            clip_after_transform=params.clip_after_transform,
        )

    def filter(self, data: np.ndarray, shape: tuple[int, int] | tuple[int, int, int]) -> np.ndarray:
        """Remove bboxes that fail min_area, min_visibility, min_width, min_height. Optionally
        clip. Uses params. Called in postprocess.

        Args:
            data (np.ndarray): Array of bounding boxes in Albumentations format.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information for validation.

        Returns:
            np.ndarray: Filtered bounding boxes that meet the criteria.

        """
        return self.filter_with_keep_mask(data, shape)[0]

    def check_and_convert(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
        direction: Literal["to", "from"] = "to",
    ) -> np.ndarray:
        """Convert bboxes to/from albumentations format; optionally clip and filter invalid.
        direction 'to' = preprocess, 'from' = postprocess.

        Args:
            data (np.ndarray): Array of bounding boxes to process.
            shape (tuple[int, int] | tuple[int, int, int]): Image shape as (height, width) or (depth, height, width).
            direction (Literal['to', 'from']): Direction of conversion:
                - "to": Convert from original format to albumentations format
                - "from": Convert from albumentations format to original format
                Default: "to".

        Returns:
            np.ndarray: Processed bounding boxes.

        Note:
            When direction="to":
            1. Converts to albumentations format
            2. Clips boxes if params.clip=True
            3. Filters invalid boxes if params.filter_invalid_bboxes=True
            4. Validates remaining boxes

            When direction="from":
            1. Validates boxes
            2. Converts back to original format

        """
        # BboxProcessor only works with 2D shapes
        shape_2d = shape[:2] if len(shape) == 3 else shape

        if direction == "to":
            # First convert to albumentations format
            if self.params.coord_format == "albumentations":
                converted_data = data
            else:
                converted_data = convert_bboxes_to_albumentations(
                    data,
                    self.params.coord_format,
                    shape_2d,
                    self.params.bbox_type,
                    check_validity=False,  # Don't check validity yet
                )

            if self.params.clip_bboxes_on_input and converted_data.size > 0:
                if self.params.bbox_type == "obb":
                    # The stored coordinates of an OBB describe it before rotation; clip its rotated corners.
                    # This returns a new array only when a corner is outside.
                    converted_data = clip_bboxes_geometry(converted_data, shape_2d, "obb")
                else:
                    # Canonical input is caller-owned. Clipping is the first operation that
                    # writes coordinates, so take one working copy only for this opt-in path.
                    if self.params.coord_format == "albumentations":
                        converted_data = converted_data.copy()
                    corners = converted_data[:, :4]
                    corners.clip(0, 1, out=corners)

            # Then filter invalid boxes if requested
            if self.params.filter_invalid_bboxes:
                converted_data = filter_bboxes(
                    converted_data,
                    shape_2d,
                    self.params.bbox_type,
                    min_area=0,
                    min_visibility=0,
                    min_width=0,
                    min_height=0,
                    clip_after_transform=self.params.clip_after_transform,
                )

            # Finally check the remaining boxes
            self.check(converted_data, shape)
            return converted_data
        self.check(data, shape)
        if self.params.coord_format == "albumentations":
            return data
        return convert_bboxes_from_albumentations(
            data,
            self.params.coord_format,
            shape_2d,
            self.params.bbox_type,
        )

    def check(self, data: np.ndarray, shape: tuple[int, int] | tuple[int, int, int]) -> None:
        """Validate normalized bboxes (coords in [0,1], x_max > x_min, y_max > y_min). Skipped
        when clip_after_transform is False so boxes may lie outside [0, 1].

        Args:
            data (np.ndarray): Array of bounding boxes to validate.
            shape (tuple[int, int] | tuple[int, int, int]): Shape to check against.

        """
        # Skip validation if clip_after_transform=False (boxes may be outside [0, 1])
        if self.params.clip_after_transform:
            check_bboxes(data, shape[:2], self.params.bbox_type)

    def convert_from_albumentations(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> np.ndarray:
        """Convert from internal format to params.coord_format. shape (H,W) or (D,H,W).
        Call after transforms to return bboxes in user's requested format.

        Args:
            data (np.ndarray): Bounding boxes in Albumentations format.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information for validation.

        Returns:
            np.ndarray: Converted bounding boxes in the target format.

        """
        # BboxProcessor only works with 2D shapes
        shape_2d = shape[:2] if len(shape) == 3 else shape
        return np.array(
            convert_bboxes_from_albumentations(
                data,
                self.params.coord_format,
                shape_2d,
                self.params.bbox_type,
                check_validity=self.params.clip_after_transform,
            ),
            dtype=data.dtype,
        )

    def convert_to_albumentations(self, data: np.ndarray, shape: tuple[int, int] | tuple[int, int, int]) -> np.ndarray:
        """Convert from params.coord_format to internal albumentations format. shape (H,W) or
        (D,H,W). Call before transforms so all bbox ops use normalized pascal_voc.

        Args:
            data (np.ndarray): Bounding boxes in source format.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information for validation.

        Returns:
            np.ndarray: Converted bounding boxes in Albumentations format.

        """
        # BboxProcessor only works with 2D shapes
        shape_2d = shape[:2] if len(shape) == 3 else shape

        if self.params.clip_bboxes_on_input:
            data_np = convert_bboxes_to_albumentations(
                data,
                self.params.coord_format,
                shape_2d,
                self.params.bbox_type,
                check_validity=False,
            )
            data_np = filter_bboxes(
                data_np,
                shape_2d,
                self.params.bbox_type,
                min_area=0,
                min_visibility=0,
                min_width=0,
                min_height=0,
                clip_after_transform=True,
            )
            check_bboxes(data_np, shape_2d, self.params.bbox_type)
            return data_np

        return convert_bboxes_to_albumentations(
            data,
            self.params.coord_format,
            shape_2d,
            self.params.bbox_type,
            check_validity=True,
        )


@handle_empty_array("bboxes")
def normalize_bboxes(bboxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Convert pixel coords to [0,1] by dividing x by width, y by height. shape (H, W). Format
    [x_min, y_min, x_max, y_max, ...].

    Args:
        bboxes (np.ndarray): Denormalized bounding boxes `[(x_min, y_min, x_max, y_max, ...)]`.
        shape (tuple[int, int]): Image shape `(height, width)`.

    Returns:
        np.ndarray: Normalized bounding boxes `[(x_min, y_min, x_max, y_max, ...)]`.

    """
    rows, cols = shape[:2]

    if bboxes.shape[1:] == (4,) and bboxes.dtype == np.float32:
        # Convert the coordinates to binary64 as part of the division.
        # One contiguous result replaces a cast and two strided divisions.
        scale = cols if rows == cols else np.array((cols, rows, cols, rows), dtype=float)
        return np.divide(bboxes, scale, dtype=float, order="C")

    normalized = bboxes.astype(float, order="C")
    normalized[:, 0:4:2] /= cols  # basic slices: columns 0 and 2, then 1 and 3
    normalized[:, 1:4:2] /= rows
    return normalized


@handle_empty_array("bboxes")
def obb_to_polygons(bboxes: np.ndarray) -> np.ndarray:
    """Convert OBBs to corner polygons (N, 4, 2). Vectorized. Same convention as cv2.boxPoints;
    consistent with polygons_to_obb.

    Same convention as cv2.minAreaRect/cv2.boxPoints for consistency with
    polygons_to_obb. Base rect corners [-w/2,-h/2], [w/2,-h/2], [w/2,h/2], [-w/2,h/2]
    rotated by angle and translated to center.

    Args:
        bboxes (np.ndarray): Array of shape (N, >=5) where each row is
            [x_min, y_min, x_max, y_max, angle_deg, ...]. Coordinate-system agnostic.
            Additional columns beyond the first 5 are preserved but not used.

    Returns:
        np.ndarray: Array of shape (N, 4, 2) containing the corner coordinates of each
            bounding box. Each corner is [x, y] in the same coordinate system as input.

    """
    if bboxes.shape[1] < BBOX_OBB_MIN_COLUMNS:
        return np.zeros((len(bboxes), 0, 2), dtype=bboxes.dtype)

    width = bboxes[:, 2] - bboxes[:, 0]
    height = bboxes[:, 3] - bboxes[:, 1]
    center_x = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
    center_y = (bboxes[:, 1] + bboxes[:, 3]) * 0.5

    base = np.array(
        [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        dtype=bboxes.dtype,
    )
    scaled = base[None, :, :] * np.stack([width, height], axis=1)[:, None, :]

    # OpenCV RotatedRect uses clockwise angle; standard rotation matrix is CCW.
    # Negate angle so our corners match cv2.boxPoints.
    angles_rad = np.deg2rad(-bboxes[:, 4]).astype(bboxes.dtype)
    cos_a = np.cos(angles_rad)
    sin_a = np.sin(angles_rad)
    rotation = np.stack(
        [
            np.stack([cos_a, -sin_a], axis=1),
            np.stack([sin_a, cos_a], axis=1),
        ],
        axis=1,
    )
    rotated = np.einsum("nki,nij->nkj", scaled, rotation)
    return rotated + np.stack([center_x, center_y], axis=1)[:, None, :]


@handle_empty_array("points")
def polygons_to_obb(
    polygons: np.ndarray,
    extra_fields: np.ndarray | None = None,
) -> np.ndarray:
    """Fit minimum-area oriented boxes in the input coordinate system.

    OpenCV fits each rectangle. Its fitted corners define the center and
    side lengths. The edge closer to horizontal is the width, with its angle
    expressed in degrees in the range [-90, 90).

    Args:
        polygons (np.ndarray): array of shape (N, 4, 2) with corners in any coordinate system.
        extra_fields (np.ndarray | None): optional array (N, M) to append after bbox coords + angle.

    Returns:
        np.ndarray: Array of OBB bounding boxes in the same coordinate system as input polygons.
        Format: [x_min, y_min, x_max, y_max, angle, *extra_fields].

    """
    if polygons.size == 0:
        if extra_fields is None:
            return np.zeros((0, BBOX_OBB_MIN_COLUMNS), dtype=polygons.dtype)
        return np.zeros(
            (0, BBOX_OBB_MIN_COLUMNS + extra_fields.shape[1]),
            dtype=polygons.dtype,
        )

    fitted_corners = np.empty((len(polygons), 4, 2), dtype=np.float32)
    polygons32 = np.ascontiguousarray(polygons, dtype=np.float32)
    for polygon, fitted in zip(polygons32, fitted_corners, strict=True):
        cv2.boxPoints(cv2.minAreaRect(polygon), fitted)

    centers = fitted_corners.mean(axis=1, dtype=np.float64)
    edges = np.subtract(fitted_corners[:, 1:3], fitted_corners[:, :2], dtype=np.float64)
    edge_x, edge_y = edges[..., 0], edges[..., 1]
    half_lengths = np.sqrt(edge_x * edge_x + edge_y * edge_y) * 0.5

    angles = np.degrees(np.arctan2(edge_y, edge_x))
    angles %= 360
    np.subtract(angles, 360, out=angles, where=angles >= 270)
    np.subtract(angles, 180, out=angles, where=angles >= 90)
    first_is_width = np.abs(angles[:, 0]) <= np.abs(angles[:, 1])
    half_sizes = np.where(first_is_width[:, None], half_lengths, half_lengths[:, ::-1])

    obb = np.empty((len(polygons), BBOX_OBB_MIN_COLUMNS), dtype=polygons.dtype)
    obb[:, :2] = centers - half_sizes
    obb[:, 2:4] = centers + half_sizes
    obb[:, 4] = np.where(first_is_width, angles[:, 0], angles[:, 1])

    if extra_fields is not None:
        return np.concatenate([obb, extra_fields], axis=1)
    return obb


@handle_empty_array("bboxes")
def denormalize_bboxes(
    bboxes: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Convert [0,1] normalized bboxes to pixel coordinates. shape (H, W). Inverse of
    normalize_bboxes; extra columns unchanged.

    Args:
        bboxes (np.ndarray): Normalized bounding boxes `[(x_min, y_min, x_max, y_max, ...)]`.
        shape (tuple[int, int]): Image shape `(height, width)`.

    Returns:
        np.ndarray: Denormalized bounding boxes `[(x_min, y_min, x_max, y_max, ...)]`.

    """
    if bboxes.shape[1:] == (4,) and bboxes.dtype == np.float32:
        height, width = shape[:2]
        factors = width if height == width else np.array((width, height, width, height), dtype=float)
        return np.multiply(bboxes, factors, dtype=float)

    scale_factors = (shape[1], shape[0])

    # Vectorized scaling of bbox coordinates
    scale = [*scale_factors, *scale_factors, *[1] * (bboxes.shape[1] - 4)]
    return bboxes * np.array(scale, dtype=float)


def calculate_bbox_areas_in_pixels(bboxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Compute area in pixels for each bbox from normalized coords and shape (H, W). Returns 1D
    array; useful for filtering by min_area. HBB only.

    This function computes the areas of bounding boxes given their normalized coordinates
    and the dimensions of the image they belong to. The bounding boxes are expected to be
    in the format [x_min, y_min, x_max, y_max] with normalized coordinates (0 to 1).

    Args:
        bboxes (np.ndarray): A numpy array of shape (N, 4+) where N is the number of bounding boxes.
                             Each row contains [x_min, y_min, x_max, y_max] in normalized coordinates.
                             Additional columns beyond the first 4 are ignored.
        shape (tuple[int, int]): A tuple containing the height and width of the image (height, width).

    Returns:
        np.ndarray: A 1D numpy array of shape (N,) containing the areas of the bounding boxes in pixels.
                    Returns an empty array if the input `bboxes` is empty.

    Note:
        - The function assumes that the input bounding boxes are valid (i.e., x_max > x_min and y_max > y_min).
          Invalid bounding boxes may result in negative areas.
        - The function preserves the input array and creates a copy for internal calculations.
        - The returned areas are in pixel units, not normalized.

    Examples:
        >>> import numpy as np
        >>> from albumentations.core.bbox_utils import calculate_bbox_areas_in_pixels
        >>> bboxes = np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.8, 0.8]])
        >>> image_shape = (100, 100)
        >>> areas = calculate_bbox_areas_in_pixels(bboxes, image_shape)
        >>> print(areas)
        [1600. 3600.]

    """
    if len(bboxes) == 0:
        return np.array([], dtype=np.float32)

    # Unpack shape to variables
    height, width = shape

    # Directly compute denormalized bbox dimensions and areas
    widths = (bboxes[:, 2] - bboxes[:, 0]) * width
    heights = (bboxes[:, 3] - bboxes[:, 1]) * height

    return widths * heights


@handle_empty_array("bboxes")
def convert_bboxes_to_albumentations(
    bboxes: np.ndarray,
    source_format: Literal["coco", "pascal_voc", "yolo", "cxcywh"],
    shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
    check_validity: bool = False,
) -> np.ndarray:
    """Convert bboxes from coco/pascal_voc/yolo/cxcywh to albumentations normalized format.
    shape (H,W); bbox_type hbb/obb. Label/extra columns kept.

    Args:
        bboxes (np.ndarray): A numpy array of bounding boxes with shape (num_bboxes, 4+).
        source_format (Literal['coco', 'pascal_voc', 'yolo', 'cxcywh']): Format of the input bounding boxes.
        shape (tuple[int, int]): Image shape (height, width).
        bbox_type (Literal['hbb', 'obb']): Bounding box type; required for cxcywh OBB conversion.
        check_validity (bool): Check if all boxes are valid boxes.

    Returns:
        np.ndarray: An array of bounding boxes in albumentations format with shape (num_bboxes, 4+).

    Raises:
        ValueError: If `source_format` is not 'coco', 'pascal_voc', 'yolo' or 'cxcywh'.
        ValueError: If in YOLO format, any coordinates are not in the range (0, 1].

    """
    if source_format not in {"coco", "pascal_voc", "yolo", "cxcywh"}:
        raise ValueError(
            f"Unknown source_format {source_format}. Supported formats are: 'coco', 'pascal_voc', 'yolo' and 'cxcywh'",
        )

    converted_bboxes = bboxes.astype(np.float32, order="C")  # Owned copy, converted in place

    if source_format == "cxcywh" and bbox_type == "obb":
        # OBB cxcywh is typically OpenCV minAreaRect format; convert via corners
        corners = np.empty((len(converted_bboxes), 4, 2), dtype=np.float32)
        for (x, y, box_width, box_height, angle), box_corners in zip(
            converted_bboxes[:, :5].tolist(),
            corners,
            strict=True,
        ):
            cv2.boxPoints(((x, y), (box_width, box_height), angle), box_corners)
        internal_px = polygons_to_obb(corners)
        converted_bboxes[:, :4] = normalize_bboxes(internal_px[:, :4], shape)
        converted_bboxes[:, 4:5] = internal_px[:, 4:5]
    else:
        if source_format == "coco":
            right = converted_bboxes[:, 2]
            bottom = converted_bboxes[:, 3]
            right += converted_bboxes[:, 0]
            bottom += converted_bboxes[:, 1]
        elif source_format in {"yolo", "cxcywh"}:
            # The unrotated width or height of an OBB inside the image can exceed the image side.
            if (
                check_validity
                and source_format == "yolo"
                and bbox_type == "hbb"
                and np.any((converted_bboxes[:, :4] <= 0) | (converted_bboxes[:, :4] > 1))
            ):
                raise ValueError(
                    f"In YOLO format all coordinates must be float and in range (0, 1], got {converted_bboxes}",
                )
            # Center and size to corners: the max corner is written while columns 0 and 1 still hold the center.
            w_half, h_half = converted_bboxes[:, 2] / 2, converted_bboxes[:, 3] / 2
            converted_bboxes[:, 2] = converted_bboxes[:, 0] + w_half
            converted_bboxes[:, 3] = converted_bboxes[:, 1] + h_half
            converted_bboxes[:, 0] -= w_half
            converted_bboxes[:, 1] -= h_half
        if source_format != "yolo":
            converted_bboxes[:, :4] = normalize_bboxes(converted_bboxes[:, :4], shape)

    if check_validity:
        check_bboxes(converted_bboxes, shape, bbox_type)

    return converted_bboxes


@handle_empty_array("bboxes")
def convert_bboxes_from_albumentations(
    bboxes: np.ndarray,
    target_format: Literal["coco", "pascal_voc", "yolo", "cxcywh"],
    shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
    check_validity: bool = False,
) -> np.ndarray:
    """Convert bboxes from albumentations format to coco/pascal_voc/yolo/cxcywh. shape (H,W);
    bbox_type hbb/obb. Label/extra columns kept.

    Args:
        bboxes (np.ndarray): A numpy array of albumentations bounding boxes with shape (num_bboxes, 4+).
                The first 4 columns are [x_min, y_min, x_max, y_max].
        target_format (Literal['coco', 'pascal_voc', 'yolo', 'cxcywh']): Required format of the output bounding boxes.
        shape (tuple[int, int]): Image shape (height, width).
        check_validity (bool): Check if all boxes are valid boxes.
        bbox_type (Literal['hbb', 'obb']): Bounding box type; required for cxcywh OBB conversion.

    Returns:
        np.ndarray: An array of bounding boxes in the target format with shape (num_bboxes, 4+).

    Raises:
        ValueError: If `target_format` is not 'coco', 'pascal_voc', 'yolo' or 'cxcywh'.

    """
    if target_format not in {"coco", "pascal_voc", "yolo", "cxcywh"}:
        raise ValueError(
            f"Unknown target_format {target_format}. Supported formats are: 'coco', 'pascal_voc', 'yolo' and 'cxcywh'",
        )

    if check_validity:
        check_bboxes(bboxes, shape, bbox_type)

    converted_bboxes = bboxes.copy(order="K")  # Keeps additional columns

    denormalized_bboxes = denormalize_bboxes(bboxes[:, :4], shape) if target_format != "yolo" else bboxes[:, :4]

    if target_format == "coco":
        if (
            bboxes.ndim == 2
            and bboxes.shape[1] >= 4
            and len(bboxes) <= 8
            and bboxes.dtype == np.float32
            and bbox_type == "hbb"
        ):
            # The pixel array is already binary64. Subtract in that precision
            # before storing a float32 row. Let NumPy handle nonfinite
            # operands so invalid subtraction still honors np.seterr.
            for i, (x0, y0, x1, y1) in enumerate(denormalized_bboxes.tolist()):
                if not math.isfinite(x0 + y0 + x1 + y1):
                    break
                converted_bboxes[i, :4] = x0, y0, x1 - x0, y1 - y0
            else:
                return converted_bboxes
        converted_bboxes[:, 0] = denormalized_bboxes[:, 0]
        converted_bboxes[:, 1] = denormalized_bboxes[:, 1]
        converted_bboxes[:, 2] = denormalized_bboxes[:, 2] - denormalized_bboxes[:, 0]
        converted_bboxes[:, 3] = denormalized_bboxes[:, 3] - denormalized_bboxes[:, 1]
    elif target_format in {"yolo", "cxcywh"}:
        # Normalized or pixel center and size. Preserve the OBB angle and payload.
        converted_bboxes[:, 0] = (denormalized_bboxes[:, 0] + denormalized_bboxes[:, 2]) / 2  # x_center
        converted_bboxes[:, 1] = (denormalized_bboxes[:, 1] + denormalized_bboxes[:, 3]) / 2  # y_center
        converted_bboxes[:, 2] = denormalized_bboxes[:, 2] - denormalized_bboxes[:, 0]  # width
        converted_bboxes[:, 3] = denormalized_bboxes[:, 3] - denormalized_bboxes[:, 1]  # height
    else:  # pascal_voc
        converted_bboxes[:, :4] = denormalized_bboxes

    return converted_bboxes


def obb_corner_extents(bboxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Return normalized (x_min, y_min, x_max, y_max) of the rotated corners of normalized OBBs. Rotation does not
    commute with the unequal x and y normalization, so the extents are taken in pixels.
    """
    height, width = shape[:2]
    scale = (width, height, width, height)
    pixels = bboxes[:, :4] * np.array(scale, dtype=float)
    centers = (pixels[:, 2:] + pixels[:, :2]) * 0.5
    halves = np.abs(pixels[:, 2:] - pixels[:, :2]) * 0.5
    angles = np.deg2rad(bboxes[:, 4:5], dtype=float)
    # Half extents of the four rotated corners, without materializing them.
    radii = np.abs(np.cos(angles)) * halves + np.abs(np.sin(angles)) * halves[:, ::-1]
    return np.concatenate((centers - radii, centers + radii), axis=1) / scale


def obb_polygons_reach_image(bboxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Return which normalized OBBs have a rotated polygon that overlaps the image.

    The corner extents of a rotated box can overlap the image although the polygon lies outside it, so the extent test
    is refined with the separating axes of the box; the extents give the separating axes of the image.
    """
    height, width = shape[:2]
    pixels = bboxes[:, :4].astype(np.float64) * np.array((width, height, width, height))
    center_x, center_y = (pixels[:, 0] + pixels[:, 2]) * 0.5, (pixels[:, 1] + pixels[:, 3]) * 0.5
    half_width, half_height = np.abs(pixels[:, 2] - pixels[:, 0]) * 0.5, np.abs(pixels[:, 3] - pixels[:, 1]) * 0.5
    angles = np.deg2rad(-bboxes[:, 4].astype(np.float64))  # same convention as obb_to_polygons
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    radius_x = np.abs(cos_a) * half_width + np.abs(sin_a) * half_height
    radius_y = np.abs(sin_a) * half_width + np.abs(cos_a) * half_height
    reaches = (
        (center_x + radius_x > 0)
        & (center_x - radius_x < width)
        & (center_y + radius_y > 0)
        & (center_y - radius_y < height)
    )
    # The image projected on a box axis (axis_x, axis_y) spans [low, high]; the box spans center +- half.
    for axis_x, axis_y, half_extent in ((cos_a, -sin_a, half_width), (sin_a, cos_a, half_height)):
        box_center = center_x * axis_x + center_y * axis_y
        image_low = np.minimum(0, width * axis_x) + np.minimum(0, height * axis_y)
        image_high = np.maximum(0, width * axis_x) + np.maximum(0, height * axis_y)
        reaches &= (box_center + half_extent > image_low) & (box_center - half_extent < image_high)
    return np.asarray(reaches)


@handle_empty_array("bboxes")
def check_bboxes(
    bboxes: np.ndarray,
    shape: tuple[int, int] | None = None,
    bbox_type: Literal["hbb", "obb"] = "hbb",
) -> None:
    """Validate normalized bboxes: coords in [0,1], x_max > x_min, y_max > y_min.
    Raises ValueError on first invalid; use when clip_after_transform is True.

    The stored coordinates of an OBB describe it before rotation, so they may leave [0,1] while the box stays inside
    the image. Such an OBB is valid when all of its rotated corners are inside.

    Args:
        bboxes (np.ndarray): A numpy array of bounding boxes with shape (num_bboxes, 4+).
        shape (tuple[int, int] | None): Image shape (height, width), needed to rotate OBB corners. Default: None.
        bbox_type (Literal['hbb', 'obb']): Bounding box type. Default: "hbb".

    Raises:
        ValueError: If any bounding box is invalid.

    """
    coordinates = bboxes[:, :4]
    if (
        bbox_type == "hbb"
        and len(bboxes) <= 8
        and coordinates.ndim == 2
        and coordinates.shape[1] == 4
        and bboxes.dtype in (np.float32, np.float64)
    ):
        for left, top, right, bottom in coordinates.tolist():
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                break
        else:
            return
    valid_range = (coordinates >= 0) & (coordinates <= 1)
    if not np.all(valid_range):
        valid_range |= np.isclose(coordinates, 0) | np.isclose(coordinates, 1)
        if bbox_type == "obb" and shape is not None and bboxes.shape[1] >= BBOX_OBB_MIN_COLUMNS:
            extents = obb_corner_extents(bboxes, shape)
            inside = np.maximum(-extents, extents - 1).max(axis=1) <= _OBB_EDGE_TOLERANCE
            valid_range |= inside[:, None]
        if not np.all(valid_range):
            row, column = np.unravel_index(valid_range.argmin(), valid_range.shape)
            invalid_bbox = bboxes[row]
            invalid_coord = ("x_min", "y_min", "x_max", "y_max")[column]
            raise ValueError(
                f"Expected {invalid_coord} for bbox {invalid_bbox} to be in the range [0.0, 1.0], "
                f"got {coordinates[row, column]}.",
            )

    valid_order = (bboxes[:, 2] > bboxes[:, 0]) & (bboxes[:, 3] > bboxes[:, 1])

    if not np.all(valid_order):
        invalid_idx = np.where(~valid_order)[0][0]
        invalid_bbox = bboxes[invalid_idx]
        if invalid_bbox[2] <= invalid_bbox[0]:
            raise ValueError(f"x_max is less than or equal to x_min for bbox {invalid_bbox}.")

        raise ValueError(f"y_max is less than or equal to y_min for bbox {invalid_bbox}.")


@handle_empty_array("bboxes")
def clip_bboxes(bboxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Clip normalized boxes on a fresh array, retaining caller ownership, source dtype, and all
    trailing payload columns without mutating input data.

    Args:
        bboxes (np.ndarray): A numpy array of bounding boxes with shape (num_bboxes, 4+).
        shape (tuple[int, int]): The shape of the image (height, width).

    Returns:
        np.ndarray: A numpy array of bounding boxes with shape (num_bboxes, 4+).

    """
    del shape
    result = bboxes.copy()
    np.clip(result[:, :4], 0, 1, out=result[:, :4])
    return result


@handle_empty_array("bboxes")
def clip_bboxes_geometry(bboxes: np.ndarray, shape: tuple[int, int], bbox_type: Literal["hbb", "obb"]) -> np.ndarray:
    """Clip bboxes to image bounds: HBB by coords; an OBB crossing the edge becomes the axis-aligned
    wrap (angle=0) of its clipped pixel corners. shape (H, W).

    This function provides geometry-aware clipping that works correctly for both HBB and OBB:
    - For HBB: clips (x_min, y_min, x_max, y_max) coordinates to [0, 1] (fast path)
    - For OBB: if any rotated corner is outside the image, clips the corners in pixel coordinates and returns
      the axis-aligned wrapping box with angle=0. A box whose corners are all inside is returned unchanged.
    - For OBB: a box whose rotated polygon misses the image, although its corner extents overlap a corner of it,
      collapses to zero size, like an HBB beyond the edge, so that filtering removes it.

    Args:
        bboxes (np.ndarray): Array of bounding boxes in albumentations format (normalized).
                            Shape: (N, 4+) for HBB or (N, 5+) for OBB.
        shape (tuple[int, int]): Image shape (height, width).
        bbox_type (Literal['hbb', 'obb']): Either "hbb" or "obb".

    Returns:
        np.ndarray: Clipped bounding boxes. For OBB, returns (N, 5+); angle is 0 only for boxes that were clipped.

    Note:
        For HBB, this is equivalent to clip_bboxes() (fast coordinate clipping).
        For OBB, a corner touching the edge counts as inside despite floating-point rounding.
        cv2.minAreaRect is NOT used for clipping - only for actual rotations.

    Examples:
        >>> # HBB - simple coordinate clipping
        >>> hbb = np.array([[0.2, 0.3, 1.2, 0.8]])
        >>> clipped = clip_bboxes_geometry(hbb, (100, 100), "hbb")
        >>> # Result: [[0.2, 0.3, 1.0, 0.8]]

        >>> # OBB crossing the edge - clips corners and returns wrapping HBB with angle=0
        >>> obb = np.array([[0.2, 0.3, 1.2, 0.8, 45.0]])  # rotated 45 degrees
        >>> clipped = clip_bboxes_geometry(obb, (100, 100), "obb")
        >>> # Result: [[x_min, y_min, x_max, y_max, 0.0]] - angle reset to 0

    """
    if bbox_type == "hbb" or bboxes.shape[1] < BBOX_OBB_MIN_COLUMNS:
        # HBB fast path - just clip coordinates (current behavior)
        return clip_bboxes(bboxes, shape)

    extents = obb_corner_extents(bboxes, shape)
    # The extents use absolute side lengths, so a row with a reversed or empty side would turn into a valid box.
    # Such a row is left for the filter or the bounds check to reject.
    positive_size = (bboxes[:, 2] > bboxes[:, 0]) & (bboxes[:, 3] > bboxes[:, 1])
    outside = (np.maximum(-extents, extents - 1).max(axis=1) > _OBB_EDGE_TOLERANCE) & positive_size

    if not outside.any():
        return bboxes

    result = bboxes.copy()
    result[outside, :4] = extents[outside].clip(0, 1)
    result[outside, 4] = 0.0
    # A polygon that misses the image has nothing to clip to; like an HBB beyond the edge it collapses to zero size.
    # Only a box whose extents cross an x edge and a y edge can miss the image there: the polygon touches every side of
    # its extents, so with one axis inside the image it always reaches it.
    x_min, y_min, x_max, y_max = extents.T
    corner = outside & ((x_min < 0) | (x_max > 1)) & ((y_min < 0) | (y_max > 1))
    if corner.any():
        misses = corner.copy()
        misses[corner] = ~obb_polygons_reach_image(bboxes[corner], shape)
        result[misses, 2:4] = result[misses, :2]
    return result


def _empty_filter_result(bboxes: np.ndarray, bbox_type: Literal["hbb", "obb"]) -> np.ndarray:
    """Construct the canonical empty-result array for `filter_bboxes` / `filter_bboxes_with_mask`,
    preserving column count: OBB needs 5+ columns, HBB needs 4+.
    """
    if bbox_type == "obb":
        num_cols = max(bboxes.shape[1] if bboxes.ndim > 1 else BBOX_OBB_MIN_COLUMNS, BBOX_OBB_MIN_COLUMNS)
    else:
        num_cols = max(bboxes.shape[1] if bboxes.ndim > 1 else 4, 4)
    return np.array([], dtype=np.float32).reshape(0, num_cols)


def filter_bboxes_with_mask(
    bboxes: np.ndarray,
    shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
    min_area: float = 0.0,
    min_visibility: float = 0.0,
    min_width: float = 1.0,
    min_height: float = 1.0,
    max_accept_ratio: float | None = None,
    clip_after_transform: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter normalized bounding boxes and return a boolean mask to select the corresponding
    labels, instance masks or keypoint groups in input order.

    Args:
        bboxes (np.ndarray): Normalized corners with an optional angle and extra fields per row.
        shape (tuple[int, int]): Image height and width in pixels.
        bbox_type (Literal["hbb", "obb"]): Horizontal or oriented boxes.
        min_area (float): Minimum area in square pixels. Default: 0.0.
        min_visibility (float): Minimum fraction of the pre-clip area to retain. Default: 0.0.
        min_width (float): Minimum width in pixels. Default: 1.0.
        min_height (float): Minimum height in pixels. Default: 1.0.
        max_accept_ratio (float | None): Maximum ratio of the longer side to the shorter side. Default: None.
        clip_after_transform (bool): Clip to the image before checking the minima. Default: True.

    Returns:
        tuple[np.ndarray, np.ndarray]: `(filtered_bboxes, keep_mask)`. `keep_mask` has shape
            `(len(bboxes),)` with `True` for surviving rows. For empty input `keep_mask`
            is empty.

    Note:
        For horizontal boxes, size and area minima are inclusive after any requested clipping.
        The rounding rules for float32 and float64 corners are the same as in `filter_bboxes`.
        Set both side minima to zero to match the defaults of `BboxParams`.

    Examples:
        >>> import numpy as np
        >>> from albumentations.core.bbox_utils import filter_bboxes_with_mask
        >>> boxes = np.array([[0, 0, 0.5, 0.5], [0, 0, 0.25, 0.5]], dtype=np.float32)
        >>> kept, mask = filter_bboxes_with_mask(boxes, (64, 64), "hbb", min_area=1024)
        >>> np.array([10, 20])[mask].tolist()
        [10]

    """
    epsilon = 1e-7

    if len(bboxes) == 0:
        return _empty_filter_result(bboxes, bbox_type), np.zeros(0, dtype=bool)

    if bbox_type == "hbb":
        return _filter_hbb_with_mask(
            bboxes,
            shape,
            min_area=min_area,
            min_visibility=min_visibility,
            min_width=min_width,
            min_height=min_height,
            max_accept_ratio=max_accept_ratio,
            clip_after_transform=clip_after_transform,
        )

    denormalized_box_areas = calculate_bbox_areas_in_pixels(bboxes, shape)

    clipped_bboxes = bboxes if not clip_after_transform else clip_bboxes_geometry(bboxes, shape, bbox_type)

    clipped_box_areas = calculate_bbox_areas_in_pixels(clipped_bboxes, shape)

    denormalized_bboxes = denormalize_bboxes(clipped_bboxes[:, :4], shape)

    clipped_widths = denormalized_bboxes[:, 2] - denormalized_bboxes[:, 0]
    clipped_heights = denormalized_bboxes[:, 3] - denormalized_bboxes[:, 1]

    if max_accept_ratio is not None:
        aspect_ratios = np.maximum(
            clipped_widths / (clipped_heights + epsilon),
            clipped_heights / (clipped_widths + epsilon),
        )
        valid_ratios = aspect_ratios <= max_accept_ratio
    else:
        valid_ratios = np.ones_like(denormalized_box_areas, dtype=bool)

    keep_mask = (
        (denormalized_box_areas >= epsilon)
        & (clipped_box_areas >= epsilon)
        & (clipped_box_areas >= min_area - epsilon)
        & (clipped_box_areas >= min_visibility * denormalized_box_areas)
        & (clipped_widths >= min_width - epsilon)
        & (clipped_heights >= min_height - epsilon)
        & valid_ratios
    )

    filtered_bboxes = clipped_bboxes[keep_mask]

    if len(filtered_bboxes) == 0:
        return _empty_filter_result(bboxes, bbox_type), keep_mask

    return filtered_bboxes, keep_mask


def _hbb_supported(rows: np.ndarray) -> bool:
    """Both byte orders use the same precision. Leave malformed shapes to NumPy."""
    return rows.ndim == 2 and rows.shape[1] >= 4 and rows.dtype.kind == "f" and rows.dtype.itemsize in (4, 8)


def _hbb_legacy_minima(
    widths: np.ndarray, heights: np.ndarray, areas: np.ndarray, limits: tuple[float, float, float]
) -> np.ndarray:
    """Retain the original NumPy scalar promotion for unsupported or nonfinite inputs."""
    min_width, min_height, min_area = limits
    return (widths >= min_width - 1e-7) & (heights >= min_height - 1e-7) & (areas >= min_area - 1e-7)


def _hbb_filter_mask(
    rows: np.ndarray,
    shape: tuple[int, int],
    limits: tuple[float, float, float],
    clip: bool,
    widths: np.ndarray,
    heights: np.ndarray,
    areas: np.ndarray,
    keep: np.ndarray,
) -> None:
    if not any(limits) or not _hbb_supported(rows) or not all(map(math.isfinite, limits)):
        keep &= _hbb_legacy_minima(widths, heights, areas, limits)
        return
    # Positive area already excludes collapsed sides. Reversed pairs cannot
    # pass both of the old side guards at that floor.
    keep &= widths > 0
    if clip or np.isfinite(rows[:, :4]).all():
        _hbb_minimum_mask(rows, shape, limits, clip, keep)
        return
    finite = np.isfinite(rows[:, :4]).all(axis=1)
    legacy = keep & ~finite & _hbb_legacy_minima(widths, heights, areas, limits)
    keep &= finite
    _hbb_minimum_mask(rows, shape, limits, clip, keep)
    keep |= legacy


def _hbb_frame_extrema(rows: np.ndarray) -> tuple[float, float]:
    """Scan just the four corners, ignoring any appended labels or payload."""
    corners = rows[:, :4]
    # OpenCV accepts row padding, but needs native byte order and
    # a signed 32-bit index for the last of the four values per row.
    if rows.flags.c_contiguous and rows.flags.aligned and rows.dtype.isnative and len(rows) < 1 << 29:
        low, high, _, _ = cv2.minMaxLoc(corners)
        return low, high
    return corners.min(), corners.max()


def _filter_hbb_with_mask(
    bboxes: np.ndarray,
    shape: tuple[int, int],
    *,
    min_area: float,
    min_visibility: float,
    min_width: float,
    min_height: float,
    max_accept_ratio: float | None,
    clip_after_transform: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter normalized HBBs with one optional clipping copy, evaluating geometric keep conditions
    without materializing a full denormalized bounding-box array.
    """
    epsilon = 1e-7
    height, width = shape
    limits = min_width, min_height, min_area
    simple = (
        not min_visibility
        and max_accept_ratio is None
        and _hbb_supported(bboxes)
        and math.isfinite(min_width)
        and math.isfinite(min_height)
        and math.isfinite(min_area)
    )
    if simple and len(bboxes) <= 8:
        small = _hbb_small_mask(bboxes, shape, limits, clip_after_transform)
        if small is not None:
            return _hbb_select(bboxes, small, owned=False)
    simple = simple and any(limits)
    if (
        simple
        and clip_after_transform
        and max(shape) < 1 << 60
        and (extrema := _hbb_frame_extrema(bboxes))[0] >= 0
        and extrema[1] <= 1
    ):
        # The floor check below also requires positive, ordered sides
        # and rejects any NaN skipped by the extrema scan.
        keep_mask = np.empty(len(bboxes), dtype=bool)
        keep_mask.fill(True)
        interior_highs = bboxes.dtype.itemsize == 4 and extrema[1] < 1 and max(shape) <= 1 << 24
        if _hbb_minimum_mask(bboxes, shape, limits, True, keep_mask, check_floor=True, interior_highs=interior_highs):
            return _hbb_select(bboxes, keep_mask, owned=False)
    if clip_after_transform:
        clipped_bboxes = bboxes.copy()
        np.clip(clipped_bboxes[:, :4], 0, 1, out=clipped_bboxes[:, :4])
    else:
        clipped_bboxes = bboxes

    original_widths = (bboxes[:, 2] - bboxes[:, 0]) * width
    original_heights = (bboxes[:, 3] - bboxes[:, 1]) * height
    original_areas = original_widths * original_heights
    if clip_after_transform:
        clipped_widths = (clipped_bboxes[:, 2] - clipped_bboxes[:, 0]) * width
        clipped_heights = (clipped_bboxes[:, 3] - clipped_bboxes[:, 1]) * height
        clipped_areas = clipped_widths * clipped_heights
    else:
        clipped_widths, clipped_heights, clipped_areas = original_widths, original_heights, original_areas
    # Evaluate visibility even at zero. An overflowing original area
    # must still honor the caller's invalid-operation policy for 0 * inf.
    keep_mask = (clipped_areas >= epsilon) & (clipped_areas >= min_visibility * original_areas)
    _hbb_filter_mask(
        clipped_bboxes, shape, limits, clip_after_transform, clipped_widths, clipped_heights, clipped_areas, keep_mask
    )
    if max_accept_ratio is not None:
        ratios = np.maximum(
            clipped_widths / (clipped_heights + epsilon),
            clipped_heights / (clipped_widths + epsilon),
        )
        keep_mask &= ratios <= max_accept_ratio

    return _hbb_select(clipped_bboxes, keep_mask, owned=clip_after_transform)


def _hbb_select(rows: np.ndarray, keep: np.ndarray, *, owned: bool) -> tuple[np.ndarray, np.ndarray]:
    """Reuse an independent buffer only when every row survives."""
    # For short borrowed inputs a single selection costs less than scanning the mask first.
    scan = owned or (len(rows) > 8 and keep.ndim == 1)
    use_all = keep.all() if scan else len(rows) == 1 and keep.ndim == 1 and keep[0]
    if use_all:
        return (rows if owned else rows.copy()), keep
    # compress can first copy an entire strided array. Index those rows directly.
    selected = rows.compress(keep, axis=0) if keep.ndim == 1 and rows.flags.c_contiguous else rows[keep]
    return (selected if len(selected) else _empty_filter_result(rows, "hbb")), keep


def filter_bboxes(
    bboxes: np.ndarray,
    shape: tuple[int, int],
    bbox_type: Literal["hbb", "obb"],
    min_area: float = 0.0,
    min_visibility: float = 0.0,
    min_width: float = 1.0,
    min_height: float = 1.0,
    max_accept_ratio: float | None = None,
    clip_after_transform: bool = True,
) -> np.ndarray:
    """Filter normalized bounding boxes by size, visibility and aspect ratio to remove objects
    that are too small or mostly outside the image.

    Args:
        bboxes (np.ndarray): Normalized corners with an optional angle and extra fields per row.
        shape (tuple[int, int]): The shape of the image (height, width).
        bbox_type (Literal['hbb', 'obb']): Type of bounding boxes. Used for geometry-aware clipping.
            Required parameter, no default.
        min_area (float): Minimum area in square pixels. Default: 0.0.
        min_visibility (float): Minimum fraction of the pre-clip area to retain. Default: 0.0.
        min_width (float): Minimum width in pixels. Default: 1.0.
        min_height (float): Minimum height in pixels. Default: 1.0.
        max_accept_ratio (float | None): Maximum allowed aspect ratio, calculated as max(width/height, height/width).
            Boxes with higher ratios will be filtered out. Default: None.
        clip_after_transform (bool): If True, clip bounding boxes to image bounds (HBB: coords, OBB: corners).
            If False, boxes may extend outside [0, 1]. Default: True.

    Returns:
        np.ndarray: Filtered bounding boxes.

    Note:
        - Horizontal boxes must meet all inclusive size and area minima after any requested clipping.
          For float32 and float64 corners, a limit counts as met if the stored precision can represent
          a qualifying span after rounding. Both sides of an area must come from the same conversion.
          The comparison preserves float64 corner precision and leaves the returned coordinates unchanged.
        - `filter_bboxes_with_mask` also returns the input rows to keep as a boolean mask.

    Examples:
        >>> import numpy as np
        >>> from albumentations.core.bbox_utils import filter_bboxes
        >>> boxes = np.array([[0, 0, 0.5, 1], [0, 0, 0.25, 1]], dtype=np.float32)
        >>> filter_bboxes(boxes, (64, 64), "hbb", min_width=32).tolist()
        [[0.0, 0.0, 0.5, 1.0]]

    """
    return filter_bboxes_with_mask(
        bboxes,
        shape,
        bbox_type,
        min_area=min_area,
        min_visibility=min_visibility,
        min_width=min_width,
        min_height=min_height,
        max_accept_ratio=max_accept_ratio,
        clip_after_transform=clip_after_transform,
    )[0]


def union_of_bboxes(bboxes: np.ndarray, erosion_rate: float) -> np.ndarray | None:
    """Compute axis-aligned union of bboxes with optional erosion. erosion_rate in [0,1];
    0 = no shrink. Returns (x_min, y_min, x_max, y_max) or None.

    Args:
        bboxes (np.ndarray): List of bounding boxes
        erosion_rate (float): Fraction of the union's width and height removed around its center, useful for
            erosive cropping. One box is its own union. In [0, 1]: 0 keeps the union, 1.0 leaves nothing.

    Returns:
        np.ndarray | None: A bounding box `(x_min, y_min, x_max, y_max)` or None if no bboxes are given or if
                    the bounding boxes become invalid after erosion.

    """
    if not bboxes.size:
        return None

    if erosion_rate == 1:
        return None

    if erosion_rate == 0 and bboxes.shape[0] == 1:
        return bboxes[0][:4]  # nothing to erode: keep the box at its own precision

    epsilon = 1e-6

    x_min, y_min = np.min(bboxes[:, :2], axis=0)
    x_max, y_max = np.max(bboxes[:, 2:4], axis=0)

    width = x_max - x_min
    height = y_max - y_min

    erosion_x = width * erosion_rate * 0.5
    erosion_y = height * erosion_rate * 0.5

    x_min += erosion_x
    y_min += erosion_y
    x_max -= erosion_x
    y_max -= erosion_y

    if abs(x_max - x_min) < epsilon or abs(y_max - y_min) < epsilon:
        return None

    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


def bboxes_from_masks(masks: np.ndarray) -> np.ndarray:
    """Create (N, 4) bboxes from binary masks (H, W) or (N, H, W). Pixel coords. Empty mask
    yields [-1,-1,-1,-1]. For PiecewiseAffine, BboxMorphology.

    Args:
        masks (np.ndarray): Binary masks of shape (H, W) or (N, H, W) where N is the number of masks,
                           and H, W are the height and width of each mask.

    Returns:
        np.ndarray: An array of bounding boxes with shape (N, 4), where each row is
                   (x_min, y_min, x_max, y_max).

    """
    # Handle single mask case by adding batch dimension
    if len(masks.shape) == MONO_CHANNEL_DIMENSIONS:
        masks = masks[np.newaxis, ...]

    rows = np.any(masks, axis=-1)
    cols = np.any(masks, axis=1)
    height, width = rows.shape[1], cols.shape[1]
    if height == 0 or width == 0:
        return np.full((masks.shape[0], 4), -1, dtype=np.int32)

    # The first and last occupied row/column come from argmax on the flags and on their reverse.
    y_min = rows.argmax(axis=1)
    y_max = height - rows[:, ::-1].argmax(axis=1)
    x_min = cols.argmax(axis=1)
    x_max = width - cols[:, ::-1].argmax(axis=1)
    bboxes = np.stack([x_min, y_min, x_max, y_max], axis=1).astype(np.int32)
    bboxes[~rows.any(axis=1)] = -1

    return bboxes


def masks_from_bboxes(bboxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Convert bboxes to binary masks (N, H, W). shape (H, W). Each row fills one mask. For
    PiecewiseAffine, BboxMorphology. HBB only.

    Args:
        bboxes (np.ndarray): A numpy array of bounding boxes with shape (num_bboxes, 4+).
        shape (tuple[int, int]): Image shape (height, width).

    Returns:
        np.ndarray: A numpy array of masks with shape (num_bboxes, height, width).

    """
    height, width = shape[:2]

    masks = np.zeros((len(bboxes), height, width), dtype=np.uint8)
    # A negative slice bound would wrap around, so out-of-image coordinates are raised to 0.
    corners = np.maximum(bboxes[:, :4].astype(int), 0).tolist()
    for mask, (x_min, y_min, x_max, y_max) in zip(masks, corners, strict=True):
        mask[y_min:y_max, x_min:x_max] = 1

    return masks


def bboxes_to_mask(
    bboxes: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Merge bboxes into one (H, W) mask with 1 where any bbox covers. image_shape (H, W).
    Returns uint8. Different from masks_from_bboxes (per-bbox).

    Args:
        bboxes (np.ndarray): A numpy array of bounding boxes with shape (num_bboxes, 4+).
        image_shape (tuple[int, int]): Image shape (height, width).

    Returns:
        np.ndarray: A numpy array of shape (height, width) with 1s where any bounding box is present.

    """
    height, width = image_shape[:2]
    num_boxes = len(bboxes)

    bbox_masks = np.zeros((height, width, num_boxes), dtype=np.uint8)

    # Fill each bbox in its channel
    for idx, box in enumerate(bboxes):
        x_min, y_min, x_max, y_max = (round(float(value)) for value in np.asarray(box[:4]))
        x_min = max(0, min(width - 1, x_min))
        x_max = max(0, min(width - 1, x_max))
        y_min = max(0, min(height - 1, y_min))
        y_max = max(0, min(height - 1, y_max))
        bbox_masks[y_min : y_max + 1, x_min : x_max + 1, idx] = 1

    return bbox_masks


def mask_to_bboxes(
    masks: np.ndarray,
    original_bboxes: np.ndarray,
    bbox_type: Literal["hbb", "obb"],
) -> np.ndarray:
    """Convert (N, H, W) masks back to bboxes. OBB uses polygons_to_obb; HBB uses
    bboxes_from_masks. original_bboxes provide extra columns. Used after remap.

    Args:
        masks (np.ndarray): A numpy array of masks with shape (num_masks, height, width).
        original_bboxes (np.ndarray): Original bounding boxes with shape (num_bboxes, 4+) for HBB
            or (num_bboxes, 5+) for OBB.
        bbox_type (Literal['hbb', 'obb']): Type of bounding box - "hbb" for axis-aligned or "obb" for oriented.
            Default: "hbb".

    Returns:
        np.ndarray: A numpy array of bounding boxes with shape (num_masks, 4+) for HBB
            or (num_masks, 5+) for OBB.

    """
    num_boxes = masks.shape[-1]
    new_bboxes = []

    if num_boxes == 0:
        return np.zeros((0, original_bboxes.shape[1]), dtype=original_bboxes.dtype)

    for idx in range(num_boxes):
        y_coords, x_coords = np.nonzero(masks[..., idx])
        if y_coords.size:
            if bbox_type == "obb":
                # Use boxPoints + polygons_to_obb for OpenCV-version-invariant OBB
                points = np.column_stack([x_coords, y_coords]).astype(np.float32)
                rect = cv2.minAreaRect(points)
                corners = cv2.boxPoints(rect).astype(np.float64)
                obb = polygons_to_obb(corners.reshape(1, 4, 2))[0]
                new_bboxes.append(obb.tolist())
            else:
                # HBB: axis-aligned bounding box
                x_min, x_max = x_coords.min(), x_coords.max()
                y_min, y_max = y_coords.min(), y_coords.max()
                new_bboxes.append([x_min, y_min, x_max, y_max])
        else:
            # If bbox disappeared, use original coords
            bbox_coords_count = 5 if bbox_type == "obb" else 4
            new_bboxes.append(original_bboxes[idx, :bbox_coords_count].tolist())

    bbox_array = np.array(new_bboxes)
    del new_bboxes

    # Preserve additional columns (labels, etc.)
    bbox_coords_count = 5 if bbox_type == "obb" else 4
    return (
        np.column_stack([bbox_array, original_bboxes[:, bbox_coords_count:]])
        if original_bboxes.shape[1] > bbox_coords_count
        else bbox_array
    )
