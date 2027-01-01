"""Utilities for handling bounding box operations during image augmentation. o

This module provides tools for processing bounding boxes in various formats (COCO, Pascal VOC, YOLO, cxcywh),
converting between coordinate systems, normalizing and denormalizing coordinates, filtering
boxes based on visibility and size criteria, and performing transformations on boxes to match
image augmentations. It forms the core functionality for all bounding box-related operations
in the albumentations library.
"""

import math
import struct
from collections.abc import Sequence
from typing import Annotated, Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from albumentations.augmentations.utils import handle_empty_array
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
        if self.params.bbox_type == "hbb":
            params = self.params
            return _filter_hbb_with_mask(
                data,
                shape_2d,
                min_area=params.min_area,
                min_visibility=params.min_visibility,
                min_width=params.min_width,
                min_height=params.min_height,
                max_accept_ratio=params.max_accept_ratio,
                clip_after_transform=params.clip_after_transform,
                hint=params.coord_format,
            )
        return filter_bboxes_with_mask(
            data,
            shape_2d,
            self.params.bbox_type,
            min_area=self.params.min_area,
            min_visibility=self.params.min_visibility,
            min_width=self.params.min_width,
            min_height=self.params.min_height,
            max_accept_ratio=self.params.max_accept_ratio,
            clip_after_transform=self.params.clip_after_transform,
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


# Only rows at a minimum need rounding cells. Work on the float32 lattice in
# units of 2**-151, so even half of a subnormal cell midpoint is integral.
# A signed magnitude key orders both signs and identifies the two zeros.
_HBB_UNIT = 1 << 151
_HBB_LAST = 0x7F7FFFFF
_HBB_ONE = 0x3F800000
# Relative and absolute screening margins. Rows inside the margin
# still use exact bounds for the minimum decision.
_HBB_FLOAT32_MARGIN = (2**-20, 2**-142)
_HBB_FLOAT64_MARGIN = (2**-49, 2**-1071)
_HBB_SIDE_FACTOR = 1 + 2**-49
_HBB_AREA_FACTOR = 1 + 2**-48
_HbbSpan = tuple[int, bool]  # supremum and whether it belongs to the cell
_HbbLimits = tuple[_HbbSpan, _HbbSpan, _HbbSpan]
_HbbRange = tuple[int, int]  # inclusive


def _hbb_value(key: int) -> int:
    """Decode a float32 key, extending the last spacing by one at overflow."""
    mag = abs(key)
    exponent = mag >> 23
    units = ((0x800000 | (mag & 0x7FFFFF)) << (exponent + 1)) if exponent else mag << 2
    return -units if key < 0 else units


def _hbb_floor(units: int) -> int:
    """Last key at or below an exact endpoint. An out-of-range key signals overflow."""
    mag = abs(units)
    shift = max(2, mag.bit_length() - 24)
    mantissa = mag >> shift
    key = mantissa + ((shift - 2) << 23)
    return -key - int((mantissa << shift) != mag) if units < 0 else key


def _hbb_midpoint(key: int, direction: int) -> int:
    mag = abs(key)
    exponent = mag >> 23
    if not exponent:
        return (key << 2) + (direction << 1)
    mantissa = 0x800000 | (mag & 0x7FFFFF)
    step = 1 << exponent
    if mantissa == 0x800000 and exponent > 1 and (key < 0) != (direction < 0):
        step >>= 1
    center = mantissa << (exponent + 1)
    return (-center if key < 0 else center) + (step if direction > 0 else -step)


def _hbb_last_pixel(key: int, size: int) -> int:
    """Invert float32(float64(pixel) / size) at an upper rounding boundary.

    The float32 midpoint is exact and even in binary64. For an even key the
    division can round up to half a double step beyond the midpoint. For an
    odd key it must stop strictly before the tie on the other side. Inverting
    both roundings gives the extremal pixel directly, even across a gap.
    """
    midpoint = _hbb_midpoint(key, 1)
    # Up to 25 significant bits for a midpoint and 27 for the
    # dimension leave space for half a binary64 rounding step.
    if size < 1 << 27:
        return min(_HBB_LAST, _hbb_floor(midpoint * size - (key & 1)))
    closed = key % 2 == 0
    direction = 1 if closed else -1
    # In 2**-205 units the half-step equals 2**bit_length, halved on
    # the denser side of a power of two. No midpoint here is zero.
    mag = abs(midpoint)
    half_step = 1 << mag.bit_length()
    if midpoint * direction < 0 and mag & (mag - 1) == 0:
        half_step //= 2
    # Match the binary64 divisor used by normalize_bboxes. Keep this
    # rounding local so clipping still uses the exact integer frame.
    divisor = int(float(size))
    limit = ((midpoint << 54) + direction * half_step) * divisor - int(not closed)
    return min(_HBB_LAST, _hbb_floor(limit >> 54))


def _hbb_pixels(key: int, size: int) -> _HbbRange:
    """Inverse of one normalized coordinate, or a reversed interval for a gap."""
    # A power-of-two dimension just shifts a normal exponent. At the
    # smallest normal or a subnormal the spacing needs the full inverse.
    if size & (size - 1) == 0:
        if abs(key) > 0x800000:
            shift = (size.bit_length() - 1) << 23
            pixel = key + shift if key > 0 else key - shift
            return (pixel, pixel) if abs(pixel) <= _HBB_LAST else (1, 0)
        if not key and size <= 1 << 24:
            return -(size // 2), size // 2
    magnitude = abs(key)
    mantissa = magnitude & 0x7FFFFF
    if size < 1 << 27 and 0x800000 < magnitude < 0x70000000 and mantissa:
        # Both midpoints use this exponent. Scale only the 25-bit
        # significands, then round the endpoints directly onto pixel keys.
        exp = (magnitude >> 23) - 2
        twice = (mantissa | 0x800000) << 1
        low, high = (twice - 1) * size, (twice + 1) * size
        lo_shift, hi_shift = low.bit_length() - 24, high.bit_length() - 24
        odd = magnitude & 1
        first = ((exp + lo_shift) << 23) + ((low - 1 + odd) >> lo_shift) + 1
        last = ((exp + hi_shift) << 23) + ((high - odd) >> hi_shift)
        return (first, last) if key > 0 else (-last, -first)
    return -_hbb_last_pixel(-key, size), _hbb_last_pixel(key, size)


def _hbb_corner_span(left: int, right: int) -> int:
    """Use one common spacing when neither outer midpoint crosses a power of two."""
    magnitude = abs(left)
    exponent = magnitude >> 23
    if (left ^ right) >= 0 and exponent == (abs(right) >> 23) and left & 0x7FFFFF and right & 0x7FFFFF:
        return (right - left + 1) << (exponent + 1 if exponent else 2)
    return _hbb_midpoint(right, 1) - _hbb_midpoint(left, -1)


def _hbb_pixel_span(
    lo: _HbbRange,
    hi: _HbbRange,
    low: int,
    high: int,
    size: int,
    clip: bool,
) -> _HbbSpan:
    left, last = lo
    first, right = hi
    # A dimension above 2**24 may round to a pixel whose normalized
    # value is *below* one. Restrict the pixel keys before testing for
    # a match, then intersect their original rounding cells with [0, D].
    if clip:
        left = max(0, left)
        if size > 1 << 24:
            last_pixel = _hbb_floor(int(np.float32(size)) * _HBB_UNIT)
            right = min(right, last_pixel)
            last = min(last, last_pixel)
    if left > last:
        return 0, False
    if clip and high == _HBB_ONE:
        # An overhanging pixel can clip to one even when no in-frame
        # pixel normalizes to one. The frame is closed, but the low
        # pixel must still exist and its lower midpoint may be open.
        start = 0 if low == 0 else _hbb_midpoint(left, -1)
        return size * _HBB_UNIT - start, left % 2 == 0
    if first > right:
        return 0, False
    if not clip or (size <= 1 << 24 and low != 0):
        return _hbb_corner_span(left, right), (left | right) & 1 == 0
    start, end = _hbb_midpoint(left, -1), _hbb_midpoint(right, 1)
    left_closed, right_closed = left % 2 == 0, right % 2 == 0
    # Strict intersection puts the endpoint inside the cell. At an
    # exact midpoint the pixel's parity still decides inclusion.
    if start < 0:
        start, left_closed = 0, True
    frame = size * _HBB_UNIT
    if end > frame:
        end, right_closed = frame, True
    return end - start, left_closed and right_closed


def _hbb_native_span(low: float, high: float, size: int, clip: bool) -> _HbbSpan:
    """Midpoints of binary64 neighbors in units of 2**-1075, including overflow."""

    def outward(value: float) -> _HbbSpan:
        numerator, denominator = value.as_integer_ratio()
        center = numerator << (1075 - (denominator.bit_length() - 1))
        shift = max(1, abs(center).bit_length() - 53)
        if value < 0 and shift > 1 and abs(center).bit_count() == 1:
            shift -= 1
        return center + (1 << (shift - 1)), (center >> shift) % 2 == 0

    left, left_closed = (0, True) if clip and low == 0 else outward(-low)
    right, right_closed = (1 << 1075, True) if clip and high == 1 else outward(high)
    return (right + left) * size, left_closed and right_closed


def _hbb_field_keys(lo: int, hi: int) -> _HbbRange:
    """Keys of the representable values in a closed interval."""
    return max(-_HBB_LAST, -_hbb_floor(-lo)), min(_HBB_LAST, _hbb_floor(hi))


def _hbb_corner_cells(keys: _HbbRange) -> _HbbRange:
    # Sums of rounded operands are integral in our units. Move one unit
    # inside an open midpoint to encode the forward ties-to-even test.
    lo, hi = keys
    if lo == hi and lo > 0x800000:
        exponent = lo >> 23
        mantissa = 0x800000 | (lo & 0x7FFFFF)
        center = mantissa << (exponent + 1)
        half = 1 << exponent
        left = half if mantissa != 0x800000 or exponent == 1 else half >> 1
        return center - left + (lo & 1), center + half - (lo & 1)
    return _hbb_midpoint(lo, -1) + lo % 2, _hbb_midpoint(hi, 1) - hi % 2


def _hbb_half(key: int) -> int:
    """Rounded half of a size. Only a subnormal half can require rounding."""
    if key >= 1 << 24:
        return _hbb_value(key) // 2
    return ((key + 1) // 2 - int(key % 4 == 1)) * 4


def _hbb_sizes(lo: int, hi: int, centered: bool) -> _HbbRange:
    """Invert the permitted size or twice the rounded half-size."""
    first, last = _hbb_field_keys(lo, hi)
    if centered and lo <= 1 << 26:
        half = max(0, (lo + 7) // 8)
        first = 2 * half - 1 + half % 2
    if centered and hi < 1 << 26:
        half = hi // 8
        last = 2 * half + 1 - half % 2
    return max(1, first), last


def _hbb_visible_span(
    anchors: _HbbRange,
    size_key: int,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    """Maximize the visible length over the unrounded anchor and size cells."""
    width = _hbb_midpoint(size_key, 1)
    closed = size_key % 2 == 0
    if not (clamp[0] or clamp[1]):
        return width, closed
    start, end = anchors
    offset = width // 2 if centered else 0
    best = (width, closed)
    if clamp[0]:
        best = min(best, (_hbb_midpoint(end, 1) + width - offset, closed and end % 2 == 0))
    if clamp[1]:
        best = min(best, (frame - _hbb_midpoint(start, -1) + offset, start % 2 == 0 and (closed or not centered)))
        if clamp[0]:
            best = min(best, (frame, True))
    return best if best[0] > 0 else (0, False)


def _hbb_anchor_interval(low: _HbbRange, high: _HbbRange, size_key: int, centered: bool) -> _HbbRange:
    """At a fixed size both corner constraints are monotone in the anchor."""
    left = _hbb_half(size_key) if centered else 0
    right = left if centered else _hbb_value(size_key)
    return _hbb_field_keys(max(low[0] + left, high[0] - right), min(low[1] + left, high[1] - right))


def _hbb_candidate_sizes(low: _HbbRange, high: _HbbRange, anchors: _HbbRange, centered: bool) -> _HbbRange:
    start, end = _hbb_value(anchors[0]), _hbb_value(anchors[1])
    lo, hi = high[0] - end, high[1] - start
    if centered:
        lo = max(2 * lo, 2 * (start - low[1]), high[0] - low[1])
        hi = min(2 * hi, 2 * (end - low[0]), high[1] - low[0])
    return _hbb_sizes(lo, hi, centered)


def _hbb_matching_span(
    low: _HbbRange,
    high: _HbbRange,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    """Intersect both forward corner cells, without enumerating pairs of fields."""
    if centered:
        anchors = _hbb_field_keys((low[0] + high[0] + 1) // 2, (low[1] + high[1]) // 2)
    else:
        anchors = _hbb_field_keys(*low)
    if anchors[0] > anchors[1]:
        return 0, False
    if anchors[0] == anchors[1]:
        anchor = _hbb_value(anchors[0])
        lo, hi = high[0] - anchor, high[1] - anchor
        if centered:
            lo, hi = 2 * max(lo, anchor - low[1]), 2 * min(hi, anchor - low[0])
        if lo > hi:
            return 0, False
        if hi >= 1 << 26:
            # At this scale halving the largest size is exact.
            last = min(_HBB_LAST, _hbb_floor(hi))
            if _hbb_value(last) < lo:
                return 0, False
        else:
            first, last = _hbb_sizes(lo, hi, centered)
            if first > last:
                return 0, False
        return _hbb_visible_span(anchors, last, centered, frame, clamp)
    return _hbb_search_anchors(low, high, anchors, centered, frame, clamp)


_HbbBlock = tuple[_HbbRange, int, int]


def _hbb_split_grid(block: _HbbRange, first: int, last: int) -> tuple[_HbbBlock, _HbbBlock] | None:
    """Isolate a single spacing on each axis before bounding a wide search."""
    start, end = block
    if start < 0 <= end or abs(start) >> 23 != abs(end) >> 23:
        # Signed keys reverse the order of negative magnitudes.
        edge = (end & ~0x7FFFFF) if end >= 0 else 1 - (abs(start) & ~0x7FFFFF)
        return ((edge, end), first, last), ((start, edge - 1), first, last)
    if first >> 23 != last >> 23:
        edge = last & ~0x7FFFFF
        return (block, first, edge - 1), (block, edge, last)
    return None


def _hbb_sum_cap(anchor: int, size: int, centered: bool, high: int) -> _HbbSpan:
    """Bound the original high corner via the rounded sum on two uniform grids."""
    anchor_step = 1 << max(2, (abs(anchor) >> 23) + 1)
    size_step = 1 << max(2, (size >> 23) + 1)
    # Rounded operands and their sum are multiples of the finer spacing.
    # Add back at most half a step of each original field. A rounded
    # subnormal half can lose two further units, only at an odd size key.
    if centered and size < 1 << 24:
        return high - high % 4 + anchor_step // 2 + 3, False
    offset_step = size_step // 2 if centered else size_step
    step = min(anchor_step, offset_step)
    cap = high - high % step
    # Equality needs even keys for both original fields.
    return cap + (anchor_step + offset_step) // 2, cap % (2 * step) == 0


def _hbb_probe_sizes(
    low: _HbbRange,
    high: _HbbRange,
    block: _HbbRange,
    last: int,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
    upper: _HbbSpan,
) -> _HbbSpan:
    """Try the upper size and a full cycle of subnormal half-size ties."""
    best = (0, False)
    for key in range(last, last - 5, -1):
        left, right = _hbb_anchor_interval(low, high, key, centered)
        left, right = max(block[0], left), min(block[1], right)
        if left <= right:
            best = max(best, _hbb_visible_span((left, right), key, centered, frame, clamp))
            if best >= upper:
                break
    return best


def _hbb_fixed_size(
    low: _HbbRange,
    high: _HbbRange,
    key: int,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    left, right = _hbb_anchor_interval(low, high, key, centered)
    if left > right:
        return 0, False
    return _hbb_visible_span((left, right), key, centered, frame, clamp)


def _hbb_bisect(block: _HbbRange, first: int, last: int) -> tuple[_HbbBlock, _HbbBlock]:
    """Split the narrower range. Put the most promising half on the stack last."""
    start, end = block
    if end - start < last - first:
        middle = (start + end) // 2
        return ((middle + 1, end), first, last), ((start, middle), first, last)
    middle = (first + last) // 2
    return (block, first, middle), (block, middle + 1, last)


def _hbb_search_anchors(
    low: _HbbRange,
    high: _HbbRange,
    anchors: _HbbRange,
    centered: bool,
    frame: int,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    """Split only ambiguous anchor ranges, pruning by attainable visible length."""
    best = (0, False)
    pending = [(anchors, 1, _HBB_LAST)]
    while pending:
        block, first, last = pending.pop()
        start, end = block
        lo, hi = _hbb_candidate_sizes(low, high, block, centered)
        first, last = max(lo, first), min(hi, last)
        if first > last:
            continue
        upper = _hbb_visible_span(block, last, centered, frame, clamp)
        if upper <= best:
            continue
        # Near zero an entire band of subnormals can normalize to one
        # edge. Independent maxima for the two fields then grossly exceed
        # the visible span. Use the high corner as a joint constraint.
        if end - start >= 16 and last - first >= 16:
            if clamp[0]:
                parts = _hbb_split_grid(block, first, last)
                if parts is not None:
                    pending.extend(parts)
                    continue
                upper = min(upper, _hbb_sum_cap(start, first, centered, high[1]))
            best = max(best, _hbb_probe_sizes(low, high, block, last, centered, frame, clamp, upper))
            if upper <= best:
                continue
        if start == end:
            best = upper
        elif first == last:
            best = max(best, _hbb_fixed_size(low, high, last, centered, frame, clamp))
        else:
            pending.extend(_hbb_bisect(block, first, last))
    return best


def _hbb_size_span(
    lo: _HbbRange,
    hi: _HbbRange,
    size: int,
    path: str,
    clamp: tuple[bool, bool],
) -> _HbbSpan:
    """Maximize the span of a compatible COCO or center-size representation."""
    if lo[0] > lo[1] or hi[0] > hi[1]:
        return 0, False
    centered = path != "C"
    # If a > h >= 0 are float32 center and rounded half-size, a - h
    # is at least a * 2**-24 and a + h at most 2*a. Rounding preserves
    # these bounds. The corners cannot be over 25 binary exponents apart.
    if centered and lo[0] > 0 and hi[0] - lo[1] > 25 << 23:
        return 0, False
    if not centered:
        # The first COCO field is already a pixel key. At the largest
        # possible size find all matching anchors with one subtraction.
        high_min, high_max = _hbb_corner_cells(hi)
        last = min(_HBB_LAST, _hbb_floor(high_max - _hbb_value(lo[0])))
        if last <= 0:
            return 0, False
        width = _hbb_value(last)
        top = min(lo[1], _hbb_floor(high_max - width))
        if top >= lo[0] and _hbb_value(top) >= high_min - width:
            # Without a right cap the largest feasible anchor dominates.
            start = max(lo[0], -_hbb_floor(width - high_min)) if clamp[1] else top
            best = _hbb_visible_span((start, top), last, False, size * _HBB_UNIT, clamp)
            if not (clamp[0] or clamp[1]) or best[0] > _hbb_midpoint(last - 1, 1):
                return best
        elif lo[0] == lo[1]:
            return 0, False
    # COCO's first field is itself the low pixel, with no addition.
    anchors = _hbb_corner_cells(lo) if centered else (_hbb_value(lo[0]), _hbb_value(lo[1]))
    frame = _HBB_UNIT if path == "Y" else size * _HBB_UNIT
    span, closed = _hbb_matching_span(anchors, _hbb_corner_cells(hi), centered, frame, clamp)
    return (span * size if path == "Y" else span), closed


def _hbb_center_span(left: int, right: int, scale: int) -> _HbbSpan:
    """Solve center and size for two positive normal corners on the same float32 grid."""
    # The only possible center is the midpoint. With an odd gap the two
    # nearest centers each need both rounding ties, but one corner is odd.
    gap = right - left
    if gap & 1:
        return 0, False
    # For an even gap, increase the size by one corner step (half a
    # step on each side). This upper size has an odd number of steps,
    # fits in 23 bits, and lies strictly between two powers of two.
    steps = gap + 1
    exponent = left >> 23
    upper = steps << (exponent + 1)
    half_step = 1 << (exponent + steps.bit_length() - 24)
    # Even corners admit upper itself (an even size key). Odd corners
    # admit its predecessor. Recover the original size's outer midpoint.
    if left & 1:
        return (upper - half_step) * scale, False
    return (upper + half_step) * scale, True


_HBB_PACK = struct.Struct("=ff").pack
_HBB_BITS = struct.Struct("=II").unpack


class _HbbAxis:
    """Reuse exact endpoints and inverse pixel ranges within a single filter call."""

    __slots__ = (
        "bounds",
        "clip",
        "high",
        "interior",
        "left",
        "low",
        "native",
        "pixels",
        "right",
        "same_scale",
        "size",
        "touches",
    )

    def __init__(self, low: float, high: float, size: int, clip: bool, native: bool) -> None:
        self.low = low
        self.high = high
        self.size = int(size) if type(size) is not int and isinstance(size, np.integer) else size
        self.clip = clip
        self.native = native
        if native:
            self.left = self.right = 0
        else:
            left, right = _HBB_BITS(_HBB_PACK(low, high))
            self.left = left if left < 0x80000000 else 0x80000000 - left
            self.right = right if right < 0x80000000 else 0x80000000 - right
        self.interior = self.left != 0 and self.right != _HBB_ONE
        # For normal coordinates and a dyadic scale, the P midpoint
        # equals N exactly, or there is no finite pixel preimage.
        self.same_scale = (
            self.size & (self.size - 1) == 0
            and (abs(self.left) > 0x800000 or (clip and self.left == 0))
            and abs(self.right) > 0x800000
        )
        self.touches = not (clip or self.native or self.interior)
        self.pixels: tuple[_HbbRange, _HbbRange] | None = None
        self.bounds: dict[str, _HbbSpan] = {}

    def pixel_span(self) -> _HbbSpan:
        """Invert both cells together when the corners share a float32 spacing."""
        size = self.size
        left, right = self.left, self.right
        if right < 0:
            left, right = -right, -left
        exponent = left >> 23
        # Stay inside normal spacings, away from a power-of-two low
        # corner. Up to 2**24 the frame itself is an exact pixel.
        if self.pixels is None and 0 < exponent == right >> 23 < 224 and left & 0x7FFFFF and size <= 1 << 24:
            # As in _hbb_pixels, scale 25-bit midpoints exactly. Equal
            # bit lengths give one pixel spacing for both ends. The lower
            # product has an odd factor > 1, so it cannot land at a power
            # of two where the first pixel would have a smaller left step.
            step = 2 * size
            lower = (0x800000 | (left & 0x7FFFFF)) * step - size
            upper = lower + (right - left + 1) * step
            if lower.bit_length() == upper.bit_length():
                shift = lower.bit_length() - 24
                # Round inward, excluding ties for odd normalized keys.
                first = ((lower - 1 + (left & 1)) >> shift) + 1
                last = (upper - (right & 1)) >> shift
                # A pixel outside its other midpoint means a skipped cell.
                if first << shift > lower + step - (left & 1) or last << shift < upper - step + (right & 1):
                    return 0, False
                return (last - first + 1) << (exponent + shift), (first | last) & 1 == 0
        return _hbb_pixel_span(*self.pixel_ranges(), self.left, self.right, size, self.clip)

    def pixel_ranges(self) -> tuple[_HbbRange, _HbbRange]:
        if self.pixels is None:
            self.pixels = _hbb_pixels(self.left, self.size), _hbb_pixels(self.right, self.size)
        return self.pixels

    def center_grid(self) -> bool:
        """Uniform corner spacing, normal half-sizes and no active clamp."""
        return self.left >> 23 == self.right >> 23 >= 24 and bool(self.left & 0x7FFFFF) and self.right < _HBB_ONE

    def fields(self, path: str, clamp: tuple[bool, bool]) -> _HbbSpan:
        if path == "Y":
            lo, hi = (self.left, self.left), (self.right, self.right)
        else:
            lo, hi = self.pixel_ranges()
        if clamp[0] and self.left == 0:
            gap = 1 << max(2, (self.right >> 23) + 1)
            key = _hbb_floor(-gap)
            lo = (key if path == "Y" else -_hbb_last_pixel(-key, self.size), lo[1])
        if clamp[1] and self.right == _HBB_ONE:
            key = _HBB_ONE + 1
            hi = (hi[0], key if path == "Y" else _hbb_last_pixel(key, self.size))
        return _hbb_size_span(lo, hi, self.size, path, clamp)

    def _hbb_side_upper_bound(self, path: str, prior_clip: bool) -> _HbbSpan:
        """Maximal pixel span in exact units, with a flag for midpoint ties."""
        if self.native:
            return _hbb_native_span(self.low, self.high, self.size, self.clip)
        if path == "N":
            if self.clip and not self.interior:
                lo = 0 if self.left == 0 else _hbb_midpoint(self.left, -1)
                hi = _HBB_UNIT if self.right == _HBB_ONE else _hbb_midpoint(self.right, 1)
                units = hi - lo
            else:
                units = _hbb_corner_span(self.left, self.right)
            return units * self.size, (self.left | self.right) & 1 == 0
        if path == "P":
            return self.pixel_span()
        if path == "C" and self.size <= 1 << 24 and self.size & (self.size - 1) == 0:
            return self.dyadic_coco(prior_clip)
        # Require equal spacing on both sides of both corners, room for
        # a normal half-size and no clipping. A power-of-two pixel scale
        # just shifts these exponents without changing any of the ties.
        if (path == "Y" or (path == "X" and self.same_scale and self.size <= 1 << 24)) and self.center_grid():
            return _hbb_center_span(self.left, self.right, self.size)
        return self.size_span(path, prior_clip)

    def dyadic_coco(self, prior_clip: bool) -> _HbbSpan:
        """Solve COCO fields directly where normalization only shifts the exponent."""
        if self.left == 0 and 2.0**-100 <= self.high <= 0.5:
            # Work in normalized units and scale once at the end.
            # Without clipping the near-zero anchor cannot affect a sum
            # this far above the subnormal grid. With clipping the most
            # negative anchor is one high step below zero. Only the
            # next larger size can improve on the unshifted high cell.
            right = self.right
            center = int(self.high * 2.0**151)
            half = 1 << (right >> 23)
            if not (prior_clip or self.clip):
                return (center + half) * self.size, right % 2 == 0
            # The largest permitted anchor is -half for even high keys
            # and its predecessor for odd ones. Its upper midpoint uses
            # the spacing toward zero in the former case. Either the
            # anchor or the new size is odd, excluding equality.
            offset = -(half >> 24) if right & 1 else half >> 25
            next_half = 1 << ((right + 1) >> 23)
            return (center + half + next_half + offset) * self.size, False
        if (
            self.same_scale
            and not prior_clip
            and abs(self.high) < 2.0**100
            and abs(self.low) < 2.0**100
            and (not self.clip or (self.low > 0 and self.high < 1))
        ):
            # A crop through the center leaves opposite signed corners.
            # The anchor is fixed. Twice the high is an exact size and
            # its successor moves the sum two high steps, outside the cell.
            if self.low == -self.high:
                upper_high = int(self.high * 2.0**151) + (1 << (self.right >> 23))
                return 2 * upper_high * self.size, self.right & 1 == 0
            # When normalization is exact, the low pixel is fixed. Round
            # the upper endpoint of the remaining size interval down to a
            # float32 grid point and test the other end of that interval.
            anchor = int(self.low * 2.0**151)
            difference = int(self.high * 2.0**151) - anchor
            half = 1 << (abs(self.right) >> 23)
            odd = self.right & 1
            power = not (self.right & 0x7FFFFF)
            upper = difference + (half >> 1 if power and self.right < 0 else half) - odd
            shift = upper.bit_length() - 24
            if shift > 2:
                mantissa = upper >> shift
                span = mantissa << shift
                if span < difference - (half >> 1 if power and self.right > 0 else half) + odd:
                    return 0, False
                # This anchor realizes the unclipped supremum if its
                # original size cell fits entirely inside the frame.
                bound = span + (1 << (shift - 1))
                if not self.clip or anchor + bound <= _HBB_UNIT:
                    return bound * self.size, mantissa & 1 == 0
        return self.size_span("C", prior_clip)

    def size_span(self, path: str, prior_clip: bool) -> _HbbSpan:
        """Maximize over the eligible clipping histories for a size field."""
        # A full clipped frame is attainable with anchor 0 (COCO) or
        # center D/2 and size D. Normalized center/size uses 1/2 and 1
        # regardless of D. Pixel fields need an exactly representable D.
        if self.clip and self.left == 0 and self.right == _HBB_ONE and (path == "Y" or self.size <= 1 << 24):
            return self.size * _HBB_UNIT, True
        if not prior_clip:
            return self.fields(path, (self.clip, self.clip))
        if self.right != _HBB_ONE:
            return self.fields(path, (True, False))
        if self.left != 0:
            return self.fields(path, (False, True))
        return max(self.fields(path, (True, False)), self.fields(path, (False, True)), self.fields(path, (True, True)))

    def field_ceiling(self) -> int:
        """Exclude a size path even before solving for an anchor at interior edges."""

        # The rounded corner difference cannot exceed P for pixel fields
        # or N for normalized fields. Exclude an open tie before inverting
        # the half-size. A subnormal half may shift the size by one step.
        def ceiling(path: str, scale: int) -> int:
            units, closed = self.bounds[path]
            width = units // scale - int(not closed)
            if width <= 0:
                return 0
            key = min(_HBB_LAST, _hbb_floor(width))
            if width < 1 << 26:
                key = max(key, _hbb_sizes(0, width, centered=True)[1])
            return _hbb_midpoint(key, 1) * scale

        pixel, included = self.bounds["P"]
        native = self.bounds["N"][0]
        # If this open boundary itself is a normal float32 size, even
        # its predecessor's upper midpoint falls strictly below it.
        if (
            not included
            and 1 << 27 <= pixel < 1 << 278
            and pixel & ((1 << (pixel.bit_length() - 24)) - 1) == 0
            and native >= self.size << 26
            and native + (native >> 24) < pixel
        ):
            return pixel - 1
        return max(ceiling("P", 1), ceiling("N", self.size))

    def bound(self, path: str) -> _HbbSpan:
        result = self.bounds.get(path)
        if result is None:
            result = self._hbb_side_upper_bound(path, False)
            if self.touches and path in "CXY":
                result = max(result, self._hbb_side_upper_bound(path, True))
            self.bounds[path] = result
        return result


def _hbb_limit(value: float, shift: int) -> _HbbSpan:
    """Round a binary limit up to lattice units, preserving exact ties."""
    if isinstance(value, float):
        if shift == 151 and 2.0**-98 <= value <= 2.0**127:
            return int(value * 2.0**151), True
        if shift == 302 and 2.0**-249 <= value <= 2.0**255:
            return int(value * 2.0**302), True
    elif isinstance(value, int):
        return value << shift, True
    num, den = value.as_integer_ratio()
    units, remainder = divmod(num << shift, den)
    return (units + 1, False) if remainder else (units, True)


def _hbb_paths(x: _HbbAxis, y: _HbbAxis, hint: str) -> str:
    """Try likely conversions first, retaining all candidates.

    N and P are normalized and pixel corners. C, X and Y use COCO,
    pixel center/size and normalized center/size fields, respectively.
    """
    touched = x.touches or y.touches
    if x.native:
        paths = "N"
    elif touched or (hint == "coco" and not x.clip):
        paths = "CNPXY"
    elif hint == "coco":
        paths = "NCPXY"
    elif hint == "cxcywh" or (hint == "yolo" and x.same_scale and y.same_scale):
        paths = "XNCPY"
    elif hint == "yolo":
        paths = "YNPCX"
    elif x is y and not x.same_scale:
        # A shared pixel result may prove both dimensions and the area.
        paths = "NPYCX"
    elif x.center_grid() and (x is y or y.center_grid()):
        # Resolve uniform grids before the more expensive inverse pixel search.
        paths = "NXCPY" if x.same_scale and y.same_scale else "NYPCX"
    else:
        paths = "NPCXY"
    return paths


def _hbb_meets_minima(
    x: _HbbAxis,
    y: _HbbAxis,
    width: _HbbSpan,
    height: _HbbSpan,
    area: _HbbSpan,
    hint: str,
) -> bool:
    """Resolve independent minima in one pass. Area always uses a single path."""
    check_x, check_y, check_area = width[0] > 0, height[0] > 0, area[0] > 0
    paths = _hbb_paths(x, y, hint)
    for path in paths:
        if path == "P" and x.same_scale and y.same_scale:
            continue
        width_span = x.bound(path) if check_x or check_area or x is y else (0, False)
        # A missing horizontal preimage rules out a positive product.
        # Height can still qualify independently on this path.
        if not width_span[0] and not check_y:
            continue
        height_span = width_span if x is y else y.bound(path) if check_y or check_area else (0, False)
        check_x = check_x and width_span < width
        check_y = check_y and height_span < height
        check_area = check_area and (width_span[0] * height_span[0], width_span[1] and height_span[1]) < area
        if not (check_x or check_y or check_area):
            return True
        # A size field is bounded by the complete pixel cells. Above
        # 2**24 the frame can truncate a cell even at an interior edge,
        # so an open pixel tie cannot rule out a larger center-size box.
        if (
            path == "P"
            and x is y
            and x.interior
            and (not x.clip or x.size <= 1 << 24)
            and (
                (check_x and width_span[0] == width[0])
                or (check_y and width_span[0] == height[0])
                or (check_area and width_span[0] ** 2 == area[0])
            )
        ):
            upper = x.field_ceiling()
            if (check_x and upper < width[0]) or (check_y and upper < height[0]) or (check_area and upper**2 < area[0]):
                return False
    return False


def _hbb_limits(limits: tuple[float, float, float], native: bool) -> _HbbLimits:
    """Convert enabled thresholds once, only when a row requires exact bounds."""
    shift = 1075 if native else 151
    width, height, area = limits
    horizontal = _hbb_limit(width, shift) if width else (0, False)
    vertical = horizontal if height == width else _hbb_limit(height, shift) if height else (0, False)
    return horizontal, vertical, _hbb_limit(area, shift * 2) if area else (0, False)


def _hbb_cached_coco_pass(
    x: _HbbAxis,
    top: float,
    bottom: float,
    height: int,
    limits: _HbbLimits,
    required: tuple[bool, bool, bool],
) -> bool:
    """Try a feasible COCO height before maximizing a second axis for a repeated clipped width."""
    span = x.bounds.get("C")
    if span is None or (required[0] and span < limits[0]):
        return False
    if not (0 < top < bottom < 1 and isinstance(height, int) and 0 < height <= 1 << 24 and height & (height - 1) == 0):
        return False
    # FastTwoSum: bottom dominates top, so the reverse subtraction
    # checks the exact residual. A difference on the 2**-24 grid below
    # one fits float32. Power-of-two scaling preserves both the anchor
    # and the size, and their sum reproduces the stored bottom exactly.
    dy = bottom - top
    if bottom - dy != top or not (dy * 2**24).is_integer():
        return False
    attained = int(dy * height * 2.0**151)
    return (not required[1] or attained >= limits[1][0]) and (span[0] * attained, span[1]) >= limits[2]


def _hbb_uncertain_row(
    coords: tuple[float, float, float, float],
    shape: tuple[int, int],
    limits: _HbbLimits,
    clip: bool,
    native: bool,
    required: tuple[bool, bool, bool],
    axes: dict[tuple[float, float, int], _HbbAxis],
    hint: str = "",
) -> bool:
    """Resolve only undecided predicates, sharing all work on identical axes."""
    # For height alone both references point to the vertical axis.
    # The unused width limit is zero, so no second axis is needed.
    key = (coords[0], coords[2], shape[1]) if required[0] or required[2] else (coords[1], coords[3], shape[0])
    x = axes.get(key)
    if x is None:
        x = axes[key] = _HbbAxis(key[0], key[1], key[2], clip, native)
    elif required[2] and x.touches and _hbb_cached_coco_pass(x, coords[1], coords[3], shape[0], limits, required):
        return True
    y = x
    if required[2] or (required[0] and required[1]):
        key_y = coords[1], coords[3], shape[0]
        if key != key_y:
            cached = axes.get(key_y)
            if cached is None:
                cached = axes[key_y] = _HbbAxis(key_y[0], key_y[1], key_y[2], clip, native)
            y = cached
    width, height, area = limits
    if x.touches or y.touches or (x.same_scale and y.same_scale and not x.center_grid()):
        # COCO can often prove all three limits directly at a frame edge
        # or on dyadic scales. Leave uniform grids to the center shortcut.
        width_span = x.bound("C")
        height_span = width_span if x is y else y.bound("C")
        if (
            (not required[0] or width_span >= width)
            and (not required[1] or height_span >= height)
            and (not required[2] or (width_span[0] * height_span[0], width_span[1] and height_span[1]) >= area)
        ):
            return True
    if x is y and required[0] and required[1]:
        # A single path realizes both identical axes. If the stronger
        # side also proves the area, compare just that side.
        side = max(width, height)
        if not required[2] or (side[0] ** 2, side[1]) >= area:
            return _hbb_meets_minima(x, x, side, (0, False), (0, False), hint)
    return _hbb_meets_minima(
        x,
        y,
        width if required[0] else (0, False),
        height if required[1] else (0, False),
        area if required[2] else (0, False),
        hint,
    )


def _hbb_scalar_limits(limits: tuple[float, float, float]) -> tuple[float, float, float]:
    """Unbox only for exact HBB screening. Legacy comparisons rely on NumPy scalar promotion."""
    # NumPy 2 can round a Python operand to the scalar's precision,
    # erasing the screening margin. Keep integer thresholds exact.
    min_width, min_height, min_area = limits
    if type(min_width) is type(min_height) is type(min_area) is float:
        return limits
    return (
        min_width.item() if isinstance(min_width, np.generic) else min_width,
        min_height.item() if isinstance(min_height, np.generic) else min_height,
        min_area.item() if isinstance(min_area, np.generic) else min_area,
    )


def _hbb_small_mask(
    rows: np.ndarray,
    shape: tuple[int, int],
    limits: tuple[float, float, float],
    clip: bool,
    hint: str,
) -> np.ndarray | None:
    """Avoid building vectors for small, ordered inputs that need no coordinate repair."""
    height, width = shape
    limits = _hbb_scalar_limits(limits)
    min_width, min_height, min_area = limits
    native = rows.dtype.itemsize == 8
    factor, tiny = _HBB_FLOAT64_MARGIN if native else _HBB_FLOAT32_MARGIN
    axes: dict[tuple[float, float, int], _HbbAxis] = {}
    exact = None
    keep = np.empty(len(rows), dtype=bool)
    for index, (x0, y0, x1, y1) in enumerate(rows[:, :4].tolist()):
        width_px = (x1 - x0) * width
        height_px = (y1 - y0) * height
        # Use the original guard arithmetic near its floor or possible
        # overflow, for malformed boxes, and for any actual clipping.
        if not (0.0 < width_px < 1e18 and 0.0 < height_px < 1e18 and width_px * height_px > 1.01e-7):
            return None
        if clip and (x0 < 0.0 or y0 < 0.0 or x1 > 1.0 or y1 > 1.0):
            return None
        want_x = width_px * (1 - 2**-50) < min_width
        want_y = height_px * (1 - 2**-50) < min_height
        area_px = width_px * height_px
        want_area = area_px * (1 - 2**-49) < min_area
        # A float32 edge times a dimension of at most 29 bits is exact
        # in binary64. Test the exact sum if subtraction alone ties.
        # An unresolved area already needs both axes in the exact solver.
        if not native and not want_area:
            if want_x and width_px == min_width and width < 1 << 29:
                want_x = math.fsum((x1 * width, -x0 * width, -min_width)) < 0
            if want_y and height_px == min_height and height < 1 << 29:
                want_y = math.fsum((y1 * height, -y0 * height, -min_height)) < 0
        # As in the batch check, an interior high edge has room to
        # absorb binary64 roundoff on the same normalized path.
        if not (want_x or want_y or want_area) or (
            want_area
            and clip
            and not native
            and x1 < 1
            and y1 < 1
            and width <= 1 << 24
            and height <= 1 << 24
            and area_px >= min_area
            and width_px >= min_width
            and height_px >= min_height
        ):
            keep[index] = True
            continue
        max_width = width_px + ((abs(x0) + abs(x1)) * factor + tiny) * width
        max_height = height_px + ((abs(y0) + abs(y1)) * factor + tiny) * height
        if max_width < min_width or max_height < min_height or max_width * max_height < min_area:
            keep[index] = False
            continue
        if exact is None:
            exact = _hbb_limits(limits, native)
        keep[index] = _hbb_uncertain_row(
            (x0, y0, x1, y1), shape, exact, clip, native, (want_x, want_y, want_area), axes, hint
        )
    return keep


def _hbb_axis_error(rows: np.ndarray, axis: int, size: int, clip: bool) -> float | np.ndarray:
    """Enclose rounding across the candidate conversion paths."""
    # Cover sixteen half-steps of the endpoint magnitude. At a clipped
    # edge eight suffice per endpoint, including the one-step overhang.
    factor, tiny = _HBB_FLOAT32_MARGIN if rows.dtype.itemsize == 4 else _HBB_FLOAT64_MARGIN
    if clip:
        return size * factor
    magnitude = np.abs(rows[:, axis], dtype=float) + np.abs(rows[:, axis + 2], dtype=float)
    return (magnitude * factor + tiny) * size


def _hbb_normalized_pending(
    rows: np.ndarray, pending: np.ndarray, shape: tuple[int, int], limits: tuple[float, float, float]
) -> np.ndarray:
    """Remove strict passes on the normalized path from a clipped float32 batch."""
    height, width = shape
    min_width, min_height, min_area = limits
    corners = rows[pending, :4]
    # Both nextafter and the padding of subnormal scalar limits can
    # underflow. Keep the screening arithmetic local to this context.
    with np.errstate(under="ignore"):
        # Move outward, leaving the clamped endpoints 0 and 1 fixed.
        # Adjacent float32 values sum exactly in binary64.
        neighbor = np.nextafter(corners, (0, 0, 1, 1), dtype=np.float32)
        twice = np.add(corners, neighbor, dtype=float)
        widths = (twice[:, 2] - twice[:, 0]) * (width * 0.5)
        heights = (twice[:, 3] - twice[:, 1]) * (height * 0.5)
        # A strict pass with room for arithmetic error works even with
        # open midpoints. The exact solver handles ties and other paths.
        proven = widths * heights > min_area * _HBB_AREA_FACTOR
        if min_width:
            proven &= widths > min_width * _HBB_SIDE_FACTOR
        if min_height:
            proven &= heights > min_height * _HBB_SIDE_FACTOR
    return pending[~proven]


def _hbb_minimum_mask(
    rows: np.ndarray,
    shape: tuple[int, int],
    limits: tuple[float, float, float],
    clip: bool,
    keep: np.ndarray,
    *,
    check_floor: bool = False,
    interior_highs: bool = False,
) -> bool:
    """Refine the guard mask for finite ordered HBBs, including apparent passes."""
    limits = _hbb_scalar_limits(limits)
    min_width, min_height, min_area = limits
    height, width = shape
    # Tiny auxiliary terms may round to zero. The outward padding
    # covers that loss. The original geometry guards run separately.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        widths = np.subtract(rows[:, 2], rows[:, 0], dtype=float)
        heights = np.subtract(rows[:, 3], rows[:, 1], dtype=float)
        widths *= width
        heights *= height
        area = widths * heights
        # A positive float32 high edge below 1 can grow by at least
        # 2**-26 of itself strictly inside its normalized cell. This
        # covers binary64 roundoff on both sides and their product.
        # Elsewhere allow for subtraction, scaling and the product.
        side_factor = 1 if interior_highs else _HBB_SIDE_FACTOR
        area_factor = 1 if interior_highs else _HBB_AREA_FACTOR
        if check_floor:
            least_width = widths.min()
            least_area = area.min()
            if not (least_width > 0 and least_area > 1.01e-7):
                return False
            if (
                least_area >= min_area * area_factor
                and least_width >= min_width * side_factor
                and (not min_height or heights.min() >= min_height * side_factor)
            ):
                return True
        off = np.zeros(len(rows), dtype=bool)
        check_width = widths < min_width * side_factor if min_width else off
        check_height = heights < min_height * side_factor if min_height else off
        check_area = area < min_area * area_factor if min_area else off
        if min_width or min_area:
            widths += _hbb_axis_error(rows, 0, width, clip)
        if min_height or min_area:
            heights += _hbb_axis_error(rows, 1, height, clip)
        if min_width:
            keep &= widths >= min_width
        if min_height:
            keep &= heights >= min_height
        if min_area:
            # An unclipped float64 side can overflow before multiplication
            # by a tiny second side. The exact area may still be below the limit.
            if not clip and rows.dtype.itemsize == 8:
                check_area |= area == np.inf
            widths *= heights
            keep &= widths >= min_area
    # With area alone neither side can contribute a pending row.
    uncertain = check_width | check_height | check_area if min_width or min_height else check_area
    pending = (keep & uncertain).nonzero()[0]
    _hbb_resolve_pending(rows, shape, limits, clip, keep, pending, (check_width, check_height, check_area))
    return True


def _hbb_resolve_pending(
    rows: np.ndarray,
    shape: tuple[int, int],
    limits: tuple[float, float, float],
    clip: bool,
    keep: np.ndarray,
    pending: np.ndarray,
    checks: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Resolve only surviving rows whose stored coordinates did not prove all active minima."""
    height, width = shape
    check_width, check_height, check_area = checks
    # Amortize the temporary arrays only across enough unresolved rows.
    if pending.size >= 12 and clip and rows.dtype.itemsize == 4 and 0 < width <= 1 << 24 and 0 < height <= 1 << 24:
        pending = _hbb_normalized_pending(rows, pending, shape, limits)
    if not pending.size:
        return
    native = rows.dtype.itemsize == 8
    exact = _hbb_limits(limits, native)
    axes: dict[tuple[float, float, int], _HbbAxis] = {}
    for i in pending.tolist():
        required = check_width[i], check_height[i], check_area[i]
        keep[i] = _hbb_uncertain_row(rows[i, :4].tolist(), shape, exact, clip, native, required, axes)


def _hbb_supported(rows: np.ndarray) -> bool:
    """Both byte orders use the same precision. Leave malformed shapes to NumPy."""
    return rows.ndim == 2 and rows.shape[1] >= 4 and rows.dtype.kind == "f" and rows.dtype.itemsize in (4, 8)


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
    min_width, min_height, min_area = limits
    if not any(limits) or not _hbb_supported(rows) or not all(map(math.isfinite, limits)):
        keep &= (widths >= min_width - 1e-7) & (heights >= min_height - 1e-7) & (areas >= min_area - 1e-7)
        return
    # Positive area already excludes collapsed sides. Reversed pairs cannot
    # pass both of the old side guards at that floor.
    keep &= widths > 0
    if clip or np.isfinite(rows[:, :4]).all():
        _hbb_minimum_mask(rows, shape, limits, clip, keep)
        return
    finite = np.isfinite(rows[:, :4]).all(axis=1)
    legacy = keep & ~finite & (widths >= min_width - 1e-7) & (heights >= min_height - 1e-7) & (areas >= min_area - 1e-7)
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
    hint: str = "",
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
        small = _hbb_small_mask(bboxes, shape, limits, clip_after_transform, hint)
        if small is not None:
            return _hbb_gather(bboxes, small)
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
            return _hbb_gather(bboxes, keep_mask)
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

    return _hbb_select(clipped_bboxes, keep_mask, clip_after_transform)


def _hbb_gather(rows: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return owned rows without copying an entire strided input before selection."""
    if len(rows) <= 8:
        if len(rows) == 1 and keep[0]:
            return rows.copy(), keep
        selected = rows.compress(keep, axis=0)
        return (selected if len(selected) else _empty_filter_result(rows, "hbb")), keep
    if keep.all():
        return rows.copy(), keep
    if not rows.flags.c_contiguous:
        return _hbb_select(rows, keep, False)
    out = rows.take(keep.nonzero()[0], axis=0)
    return (out if len(out) else _empty_filter_result(rows, "hbb")), keep


def _hbb_select(
    clipped_bboxes: np.ndarray, keep_mask: np.ndarray, clip_after_transform: bool
) -> tuple[np.ndarray, np.ndarray]:
    if clip_after_transform and keep_mask.all():
        return clipped_bboxes, keep_mask
    filtered_bboxes = clipped_bboxes[keep_mask]
    if len(filtered_bboxes) == 0:
        return _empty_filter_result(clipped_bboxes, "hbb"), keep_mask
    return filtered_bboxes, keep_mask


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
