"""Module for handling keypoint operations during augmentation.
This module provides utilities for working with keypoints in various formats during
the augmentation process. It includes functions for converting between coordinate systems,
filtering keypoints based on visibility, validating keypoint data, and applying
transformations to keypoints. The module supports different keypoint formats including
xy, yx, and those with additional angle or size information.
"""

import math
import warnings
from array import array
from collections.abc import Callable, Sequence
from contextlib import suppress
from numbers import Real
from typing import Any, Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict

from albumentations.core.label_manager import LabelMetadata, has_values_beyond_float32
from albumentations.core.type_definitions import NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS

from .utils import DataProcessor, Params, name_renamed_parameter

__all__ = [
    "KeypointParams",
    "KeypointsProcessor",
    "angle_to_2pi_range",
    "check_keypoints",
    "convert_keypoints_from_albumentations",
    "convert_keypoints_to_albumentations",
    "filter_keypoints",
]

keypoint_formats = {"xy", "yx", "xya", "xys", "xyas", "xysa", "xyz"}
_KEYPOINTS_TO_ALBUMENTATIONS_INDICES: dict[str, tuple[int | None, ...]] = {
    "xy": (0, 1, None, None, None),
    "yx": (1, 0, None, None, None),
    "xya": (0, 1, None, 2, None),
    "xys": (0, 1, None, None, 2),
    "xyas": (0, 1, None, 2, 3),
    "xysa": (0, 1, None, 3, 2),
    "xyz": (0, 1, 2, None, None),
}
_KEYPOINTS_FROM_ALBUMENTATIONS_INDICES: dict[str, tuple[int, ...]] = {
    "xy": (0, 1),
    "yx": (1, 0),
    "xya": (0, 1, 3),
    "xys": (0, 1, 4),
    "xyas": (0, 1, 3, 4),
    "xysa": (0, 1, 4, 3),
    "xyz": (0, 1, 2),
}


def _converts_to_number(label: Any) -> bool:
    try:
        float(label)
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _parse_number(label: Any) -> Any:
    """Return the number that a string spells, with every digit of a large id; other labels as they are."""
    if not isinstance(label, (str, bytes)):
        return label
    try:
        return int(label)
    except ValueError:
        return float(label)


def _numeric_pairs(mapping: dict[Any, Any]) -> dict[Any, Any]:
    """Return the pairs of a label_mapping that apply to a numeric label field and warn about the others. Strings such
    as "1" apply: a JSON round trip makes them. Whether a field is numeric depends on the sample, so this never raises.
    """
    # array() checks a mapping of plain numbers in one pass; it rejects numeric strings, which the loop below accepts.
    with suppress(TypeError, OverflowError):
        array("d", [*mapping, *mapping.values()])
        return mapping

    numeric: dict[Any, Any] = {}
    skipped: dict[Any, Any] = {}
    for source, target in mapping.items():
        applies = _converts_to_number(source) and _converts_to_number(target)
        if applies:
            numeric[_parse_number(source)] = _parse_number(target)
        else:
            skipped[source] = target
    if skipped:
        warnings.warn(
            f"label_mapping pairs {skipped} are not numbers, but the labels of this field are. "
            "These mappings will be ignored. Check your label_mapping configuration.",
            UserWarning,
            stacklevel=4,
        )
    return numeric


def _column_mapping(mapping: dict[Any, Any], metadata: LabelMetadata) -> dict[Any, Any]:
    """Express a mapping in the values of a numeric column, with reserved codes for labels that float32 cannot hold."""
    targets = metadata.column_values(mapping.values(), register=True)
    column_mapping = dict(zip(metadata.column_values(mapping, register=True), targets, strict=True))
    # Rows that arrived as float32 hold a fraction rounded. A source that spells the rounded value keeps its target.
    for source, target in zip(mapping, targets, strict=True):
        if isinstance(source, Real) and source % 1:
            column_mapping.setdefault(np.float32(source), target)
    return column_mapping


def angle_to_2pi_range(angles: np.ndarray) -> np.ndarray:
    """Normalize angles in radians to [0, 2π). Same shape in/out. Call when converting
    keypoint angles to or from user coord format.

    This function takes an array of angles and ensures they are all within
    the range of 0 to 2π (exclusive) by applying modulo 2π. A tiny negative angle,
    whose modulo rounds up to 2π in its dtype, maps to 0.

    Args:
        angles (np.ndarray): Array of angle values in radians.

    Returns:
        np.ndarray: Array of the same shape as input with angles normalized to [0, 2π).

    """
    wrapped = np.mod(angles, 2 * np.pi)
    return np.where(wrapped >= 2 * np.pi, 0, wrapped)


class KeypointParams(Params):
    """Params for keypoints in Compose: coord_format, label_fields, remove_invisible,
    angle_in_degrees, check_each_transform, label_mapping.

    Args:
        coord_format (Literal['xy', 'yx', 'xya', 'xys', 'xyas', 'xysa', 'xyz']): Coordinate format of keypoints.
            Should be one of: 'xy', 'yx', 'xya', 'xys', 'xyas', 'xysa', 'xyz'.

            x - X coordinate,

            y - Y coordinate

            z - Z coordinate (for 3D keypoints)

            s - Keypoint scale

            a - Keypoint orientation in radians or degrees (depending on KeypointParams.angle_in_degrees)

        label_fields (list[str]): list of fields that are joined with keypoints, e.g labels.
            Should be same type as keypoints. A field that `BboxParams.label_fields` also lists needs one value per box
            and per keypoint, and returns the labels of the boxes, or of the keypoints when no boxes are passed.
            An array field whose dtype cannot hold a label that a donor or `label_mapping` adds returns as a float or
            object array.
        remove_invisible (bool): to remove invisible points after transform or not
        angle_in_degrees (bool): angle in degrees or radians in 'xya', 'xyas', 'xysa' keypoints
        check_each_transform (bool): if `True`, then keypoints will be checked after each dual transform.
            Default: `True`
        label_mapping (dict[str, dict[str, dict[Any, Any]]] | None): Dictionary mapping transform names
            to label field mappings. Structure: {transform_name: {label_field: {from_label: to_label}}}.
            For example: {'HorizontalFlip': {'keypoint_labels': {'left_eye': 'right_eye', 'right_eye': 'left_eye'}}}
            or {'HorizontalFlip': {'keypoint_labels': {0: 1, 1: 0}}}. Works with any hashable label type.
            Can map multiple label fields per transform. Default: None.

            Every point is renamed: for each mapped field it gets the mapped value of its own label, in 2D and 3D.

            2D transforms also reorder rows, so that code which reads the row index (row 0 is the left eye) keeps
            working: points whose mapped labels replace each other trade rows, and the mapped fields then read the
            same by row index as in the input. Other columns move with their point. With several mapped fields, a
            row's label is the combination of all of them. Points are paired in row order; a point without a partner,
            for example a second left eye when there is one right eye, stays in its row. List both directions of a
            swap: a one-way mapping only renames. With instance or frame binding, pairs are formed inside each
            instance or frame. 3D transforms never move rows.

            The mapping applies to `keypoints` and to every `additional_targets` entry of type "keypoints". These
            targets share the label fields: the returned labels are those of `keypoints`, or of the first declared
            alias when `keypoints` is not passed. With `frame_binding`, the same rule applies in each frame, and a field
            that `bbox_params` also lists gets the labels of `bboxes` or their aliases when the frame has one.

    Note:
        The internal Albumentations format is [x, y, z, angle, scale]. For 2D formats (xy, yx, xya, xys, xyas, xysa),
        z coordinate is set to 0. For formats without angle or scale, these values are set to 0.
        Integer spatial coordinates denote pixel centers. A point remains inside an axis of length N while its
        coordinate is in [-0.5, N - 0.5].
        Returned keypoints are float64 for float64 input and float32 for every other input dtype. Calculations may use
        float32, so a float64 result does not carry float64 precision.

    """

    class InitSchema(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        # Coordinate format
        coord_format: Literal["xy", "yx", "xya", "xys", "xyas", "xysa", "xyz"]

        # Label fields
        label_fields: Sequence[str] | None

        # Other parameters
        remove_invisible: bool
        angle_in_degrees: bool
        check_each_transform: bool
        label_mapping: dict[str, dict[str, dict[Any, Any]]] | None

    @name_renamed_parameter({"format": "coord_format"})
    def __init__(
        self,
        coord_format: Literal["xy", "yx", "xya", "xys", "xyas", "xysa", "xyz"],
        label_fields: Sequence[str] | None = None,
        remove_invisible: bool = True,
        angle_in_degrees: bool = True,
        check_each_transform: bool = True,
        label_mapping: dict[str, dict[str, dict[Any, Any]]] | None = None,
    ):
        # Validate all parameters using InitSchema
        validated = self.InitSchema(
            coord_format=coord_format,
            label_fields=label_fields,
            remove_invisible=remove_invisible,
            angle_in_degrees=angle_in_degrees,
            check_each_transform=check_each_transform,
            label_mapping=label_mapping,
        )

        # Use validated values
        super().__init__(validated.coord_format, validated.label_fields)
        self.coord_format = validated.coord_format
        self.remove_invisible = validated.remove_invisible
        self.angle_in_degrees = validated.angle_in_degrees
        self.check_each_transform = validated.check_each_transform
        self.label_mapping = validated.label_mapping if validated.label_mapping is not None else {}

    def to_dict_private(self) -> dict[str, Any]:
        """Return private dict of KeypointParams for serialization (coord_format, label_fields, etc.).
        Required for Compose save/load. Not public API.

        Returns:
            dict[str, Any]: Dictionary containing the keypoint parameters.

        """
        data = super().to_dict_private()
        data.update(
            {
                "remove_invisible": self.remove_invisible,
                "angle_in_degrees": self.angle_in_degrees,
                "check_each_transform": self.check_each_transform,
                "label_mapping": self.label_mapping,
            },
        )
        return data

    @classmethod
    def is_serializable(cls) -> bool:
        """Return True; KeypointParams is serializable. Required for pipeline save/load;
        check when saving or loading Compose to persist keypoint params.

        Returns:
            bool: Always returns True as KeypointParams is serializable.

        """
        return True

    @classmethod
    def get_class_fullname(cls) -> str:
        """Return full class name 'KeypointParams' for serialization. Call when saving or loading
        Compose to reconstruct processor params.

        Returns:
            str: The string "KeypointParams" representing the class name.

        """
        return "KeypointParams"

    def __repr__(self) -> str:
        return (
            f"KeypointParams(coord_format={self.coord_format}, label_fields={self.label_fields},"
            f" remove_invisible={self.remove_invisible}, angle_in_degrees={self.angle_in_degrees},"
            f" check_each_transform={self.check_each_transform}, label_mapping={self.label_mapping})"
        )

    def make_empty_keypoints_array(self) -> np.ndarray:
        """Build an empty (0, K) float32 keypoints ndarray for an empty instance list so column width matches
        coord_format before coordinate preprocessing.
        """
        return np.array([], dtype=np.float32).reshape(0, len(self.coord_format))


class KeypointsProcessor(DataProcessor[KeypointParams]):
    """DataProcessor for keypoints: conversion, validation, filtering. Uses KeypointParams
    and label_mapping. Compose uses this when keypoint_params is set.

    This class handles the conversion, validation, and filtering of keypoints
    during transformations. label_mapping is used for transform swap (e.g.
    left/right keypoint labels on HorizontalFlip). It ensures keypoints are
    correctly formatted and processed according to the specified keypoint parameters.

    Args:
        params (KeypointParams): Parameters for keypoint processing.
        additional_targets (dict[str, str] | None): Dictionary mapping additional target names to their types.

    """

    _recover_overflow: Callable[[np.ndarray, int], np.ndarray | None] | None = None

    def __init__(self, params: KeypointParams, additional_targets: dict[str, str] | None = None):
        super().__init__(params, additional_targets)
        # Filled during preprocessing, per keypoint target: with frame binding the targets hold different labels,
        # so their codes differ.
        self.encoded_label_mappings: dict[str, dict[str, dict[str, dict[int, int]]]] = {}
        # Per keypoint target and label field: codes that stand for the same value as another code.
        self.equal_label_codes: dict[str, dict[str, dict[int, int]]] = {}

    def ensure_transforms_valid(self, transforms: Sequence[object]) -> None:
        # Only the first consumer can recover a failed input cast before any other transform sees the rows.
        self._recover_overflow = getattr(transforms[0], "_recover_keypoint_overflow", None) if transforms else None

    @property
    def default_data_name(self) -> str:
        return "keypoints"

    def _create_empty_keypoints_array(self) -> np.ndarray:
        return self.params.make_empty_keypoints_array()

    def _create_empty_array(self) -> np.ndarray:
        return self.params.make_empty_keypoints_array()

    @property
    def _coordinate_count(self) -> int:
        return len(self.params.coord_format)

    def filter(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> np.ndarray:
        """Remove keypoints outside bounds. shape (H,W) or (D,H,W); uses params.remove_invisible.
        Call during pipeline postprocess.

        Args:
            data (np.ndarray): Keypoints in [x, y, z, angle, scale] format
            shape (tuple[int, int] | tuple[int, int, int]): Shape to check against as (height, width) or
                (depth, height, width)

        Returns:
            np.ndarray: Filtered keypoints

        """
        return filter_keypoints(data, shape, remove_invisible=self.params.remove_invisible)

    def check(self, data: np.ndarray, shape: tuple[int, int] | tuple[int, int, int]) -> None:
        """Validate keypoints are inside shape; raises on invalid. shape (H,W) or (D,H,W).
        Call during check_and_convert before applying transforms.

        Args:
            data (np.ndarray): Keypoints to validate.
            shape (tuple[int, int] | tuple[int, int, int]): Shape to check against.

        """
        check_keypoints(data, shape)

    def convert_label_mappings_to_encoded(self) -> None:
        """Convert label_mapping to encoded ints per keypoint target and transform. Call after preprocessing.
        Fills encoded_label_mappings for label swap.

        This should be called after labels are encoded during preprocessing.
        """
        if not self.params.label_mapping or not self.params.label_fields:
            return

        self.encoded_label_mappings = {}
        self.equal_label_codes = {}
        for data_name, fields in self.label_manager.metadata.items():
            # First, update encoders with all labels from mappings so that every one of them can be encoded
            self._update_encoders_with_mapping_labels(fields)
            self.encoded_label_mappings[data_name] = self._convert_mappings_to_encoded(fields)
            self.equal_label_codes[data_name] = {
                label_field: codes
                for label_field, metadata in fields.items()
                if metadata.encoder is not None and (codes := metadata.encoder.first_codes_of_equal_labels())
            }

    def _update_encoders_with_mapping_labels(self, fields: dict[str, LabelMetadata]) -> None:
        """Update encoders with all labels from label_mapping so encoding succeeds.
        Private. Called before _convert_mappings_to_encoded.
        """
        for field_mappings in self.params.label_mapping.values():
            for label_field, mapping in field_mappings.items():
                metadata = fields.get(label_field)
                if metadata and metadata.encoder is not None:
                    # Collect all labels (both from and to) from the mapping
                    all_mapping_labels = set(mapping.keys()) | set(mapping.values())
                    # Update encoder with all labels that might be needed
                    metadata.encoder.add_missing_values(list(all_mapping_labels))

    def _convert_mappings_to_encoded(
        self,
        fields: dict[str, LabelMetadata],
    ) -> dict[str, dict[str, dict[int, int]]]:
        """Build transform_name -> {field -> {from_encoded: to_encoded}} for one target's encoders.
        Private. Called after _update_encoders.
        """
        return {
            transform_name: {
                label_field: self._convert_single_mapping(mapping, metadata)
                for label_field, mapping in field_mappings.items()
                if (metadata := fields.get(label_field))
            }
            for transform_name, field_mappings in self.params.label_mapping.items()
        }

    def _convert_single_mapping(self, mapping: dict[Any, Any], metadata: LabelMetadata) -> dict[int, int]:
        """Convert one label field mapping to encoded ints (private). Call from convert_label_mappings_to_encoded."""
        encoded_mapping: dict[int, int] = {}

        if metadata.encoder is not None:
            # The encoder holds every mapping label, so each pair applies. A source that this sample does not have
            # matches no point, and a target that it does not have is a rename.
            encoded_mapping.update(metadata.encoder.encode_mapping(mapping))
        elif metadata.maps_other_labels:
            # Recorded rows hold numbers, which a JSON round trip spells as strings; this call's rows hold other labels.
            strings = {source: target for source, target in mapping.items() if isinstance(source, str)}
            numbers = {
                _parse_number(source): _parse_number(target)
                for source, target in mapping.items()
                if _converts_to_number(source) and _converts_to_number(target)
            }
            encoded_mapping.update(_column_mapping({**strings, **numbers}, metadata))
        else:
            numeric_mapping = _numeric_pairs(mapping)
            if has_values_beyond_float32([*numeric_mapping.keys(), *numeric_mapping.values()]):
                numeric_mapping = _column_mapping(numeric_mapping, metadata)
            encoded_mapping.update(cast("dict[int, int]", numeric_mapping))

        return encoded_mapping

    def add_label_fields_to_data(self, data: dict[str, Any]) -> dict[str, Any]:
        """Add encoded label columns to keypoint arrays then convert label_mapping to
        encoded form. Call during preprocess before applying transforms.
        """
        result = super().add_label_fields_to_data(data)
        # After labels are encoded, convert the mappings to work with encoded integers
        self.convert_label_mappings_to_encoded()
        return result

    def convert_from_albumentations(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> np.ndarray:
        """Convert from internal format to params.coord_format. shape (H,W) or (D,H,W).
        Uses remove_invisible, angle_in_degrees. Call during postprocess.

        Args:
            data (np.ndarray): Keypoints in Albumentations format.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information for validation.

        Returns:
            np.ndarray: Converted keypoints in the target format.

        """
        if not data.size:
            return data

        params = self.params
        return convert_keypoints_from_albumentations(
            data,
            params.coord_format,
            shape,  # Pass full shape for proper 3D keypoint validation
            check_validity=params.remove_invisible,
            angle_in_degrees=params.angle_in_degrees,
        )

    def convert_to_albumentations(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> np.ndarray:
        """Convert from params.coord_format to internal format. shape (H,W) or (D,H,W).
        Uses remove_invisible, angle_in_degrees. Call during preprocess.

        Args:
            data (np.ndarray): Keypoints in source format.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information for validation.

        Returns:
            np.ndarray: Converted keypoints in Albumentations format.

        """
        if not data.size:
            return data
        params = self.params
        # Validate x and y on input. Depth visibility is checked after transforms.
        try:
            return convert_keypoints_to_albumentations(
                data, params.coord_format, shape[-2:], params.remove_invisible, params.angle_in_degrees
            )
        except FloatingPointError:
            if self._recover_overflow is None or data.shape[1] != len(params.coord_format):
                raise
            if params.remove_invisible:
                check_keypoints(
                    data[:, [1, 0]] if params.coord_format == "yx" else data[:, :2],
                    shape[-2:],
                )
            recovered = self._recover_overflow(data, 3 if params.coord_format == "xyz" else 2)
            if recovered is None:
                raise
            return convert_keypoints_to_albumentations(
                recovered, params.coord_format, shape[-2:], params.remove_invisible, params.angle_in_degrees
            )


def check_keypoints(keypoints: np.ndarray, shape: tuple[int, int] | tuple[int, int, int]) -> None:
    """Validate keypoints in bounds and angles in [0, 2π). Raises ValueError with details.
    Call when clip_after_transform is True after converting keypoints.

    This function validates that:
    1. All x-coordinates are within [-0.5, width - 0.5]
    2. All y-coordinates are within [-0.5, height - 0.5]
    3. For 3D keypoints: All z-coordinates are within [-0.5, depth - 0.5]
    4. Angles are within the range [0, 2π)

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (N, 2+) in [x, y, z, angle, scale, ...] order.
            - z (column 2) is range-checked only for a 3D shape
            - angle (column 3) is range-checked when present
        shape (tuple[int, int] | tuple[int, int, int]): The shape of the image/volume
            - (height, width) for 2D
            - (depth, height, width) for 3D

    Raises:
        ValueError: If any keypoint coordinate is outside the valid range, or if angles are invalid.
                   The error message will detail which keypoints are invalid and why.

    Note:
        - The function assumes that keypoint coordinates are in absolute pixel values, not normalized
        - Angles are in radians

    """
    # Handle 3D case
    if len(shape) == 3:
        depth, height, width = shape
    else:
        height, width = shape
        depth = None

    # Check x and y coordinates (always present). Keep boolean masks until a
    # failure is known; successful calls are the hot path and need no index or
    # error-string allocations.
    x, y = keypoints[:, 0], keypoints[:, 1]
    invalid_x = (x < -0.5) | (x > width - 0.5)
    invalid_y = (y < -0.5) | (y > height - 0.5)
    invalid_z: np.ndarray | None = None
    invalid_angles: np.ndarray | None = None

    if depth is not None and keypoints.shape[1] > 2:
        z = keypoints[:, 2]
        invalid_z = (z < -0.5) | (z > depth - 0.5)

    if keypoints.shape[1] > 3:
        angles = keypoints[:, 3]
        invalid_angles = (angles < 0) | (angles >= 2 * math.pi)

    if (
        not invalid_x.any()
        and not invalid_y.any()
        and not (invalid_z is not None and invalid_z.any())
        and not (invalid_angles is not None and invalid_angles.any())
    ):
        return

    error_messages = _keypoint_validation_errors(
        keypoints,
        x,
        y,
        invalid_x,
        invalid_y,
        invalid_z,
        invalid_angles,
        width=width,
        height=height,
        depth=depth,
    )
    if error_messages:
        raise ValueError("\n".join(error_messages))


def _keypoint_validation_errors(
    keypoints: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    invalid_x: np.ndarray,
    invalid_y: np.ndarray,
    invalid_z: np.ndarray | None,
    invalid_angles: np.ndarray | None,
    *,
    width: int,
    height: int,
    depth: int | None,
) -> list[str]:
    """Create detailed messages only after vectorized masks find an invalid keypoint, keeping the
    common valid-input path free from diagnostic allocations and scans.
    """
    error_messages: list[str] = []
    invalid_indices = np.flatnonzero(invalid_x | invalid_y)
    for idx in invalid_indices:
        if invalid_x[idx]:
            error_messages.append(
                f"Expected x for keypoint {keypoints[idx]} to be in range [-0.5, {width - 0.5}], got {x[idx]}",
            )
        if invalid_y[idx]:
            error_messages.append(
                f"Expected y for keypoint {keypoints[idx]} to be in range [-0.5, {height - 0.5}], got {y[idx]}",
            )

    if invalid_z is not None and depth is not None:
        error_messages.extend(
            f"Expected z for keypoint {keypoints[idx]} to be in range [-0.5, {depth - 0.5}], got {keypoints[idx, 2]}"
            for idx in np.flatnonzero(invalid_z)
        )

    if invalid_angles is not None:
        error_messages.extend(
            f"Expected angle for keypoint {keypoints[idx]} to be in range [0, 2π), got {keypoints[idx, 3]}"
            for idx in np.flatnonzero(invalid_angles)
        )

    return error_messages


def filter_keypoints(
    keypoints: np.ndarray,
    shape: tuple[int, int] | tuple[int, int, int],
    remove_invisible: bool,
) -> np.ndarray:
    """Return keypoints inside shape; drop others if remove_invisible. shape (H,W) or (D,H,W).
    Call during pipeline postprocess to filter by visibility.

    Args:
        keypoints (np.ndarray): A numpy array of shape (N, 3+) where N is the number of keypoints.
                               Each row represents a keypoint (x, y, z, ...) for 3D or (x, y, ...) for 2D.
        shape (tuple[int, int] | tuple[int, int, int]): Shape to check against as (height, width) for 2D
                                                        or (depth, height, width) for 3D.
        remove_invisible (bool): If True, remove keypoints outside the boundaries.

    Returns:
        np.ndarray: Filtered keypoints.

    """
    if not remove_invisible:
        return keypoints

    if not keypoints.size:
        return keypoints

    # Handle 3D case (depth, height, width)
    if len(shape) == 3:
        depth, height, width = shape

        x, y, z = keypoints[:, 0], keypoints[:, 1], keypoints[:, 2]
        visible = (
            (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5) & (z >= -0.5) & (z <= depth - 0.5)
        )
    else:
        # Handle 2D case (height, width)
        height, width = shape

        x, y = keypoints[:, 0], keypoints[:, 1]
        visible = (x >= -0.5) & (x <= width - 0.5) & (y >= -0.5) & (y <= height - 0.5)

    # Keep the public ownership contract: filtering returns a detached array even
    # when every keypoint survives.
    return keypoints.copy() if visible.all() else keypoints[visible]


def convert_keypoints_to_albumentations(
    keypoints: np.ndarray,
    source_format: Literal["xy", "yx", "xya", "xys", "xyas", "xysa", "xyz"],
    shape: tuple[int, int] | tuple[int, int, int],
    check_validity: bool = False,
    angle_in_degrees: bool = True,
) -> np.ndarray:
    """Convert keypoints from user format (xy, yx, xya, etc.) to internal format. Extra columns
    kept. Shape (H,W) or (D,H,W). Call in preprocess.

    This function takes keypoints in different formats and converts them to the standard
    Albumentations format: [x, y, z, angle, scale]. For 2D formats, z is set to 0.
    For formats without angle or scale, these values are set to 0.

    Args:
        keypoints (np.ndarray): Array of keypoints with shape (N, 2+), where N is the number of keypoints.
                                The number of columns depends on the source_format.
        source_format (Literal['xy', 'yx', 'xya', 'xys', 'xyas', 'xysa', 'xyz']): The format of the input keypoints.
            - "xy": [x, y]
            - "yx": [y, x]
            - "xya": [x, y, angle]
            - "xys": [x, y, scale]
            - "xyas": [x, y, angle, scale]
            - "xysa": [x, y, scale, angle]
            - "xyz": [x, y, z]
        shape (tuple[int, int] | tuple[int, int, int]): The shape of the image (height, width) or
            volume (depth, height, width).
        check_validity (bool, optional): If True, check if the converted keypoints are within the
            image/volume boundaries. Defaults to False.
        angle_in_degrees (bool, optional): If True, convert input angles from degrees to radians.
                                           Defaults to True.

    Returns:
        np.ndarray: Array of keypoints in Albumentations format [x, y, z, angle, scale] with shape (N, 5+).
                    Any additional columns from the input keypoints are preserved and appended after the
                    first 5 columns.

    Raises:
        ValueError: If the source_format is not one of the supported formats.

    Note:
        - For 2D formats (xy, yx, xya, xys, xyas, xysa), z coordinate is set to 0
        - Angles are converted to the range [0, 2π) radians
        - If the input keypoints have additional columns beyond what's specified in the source_format,
          these columns are preserved in the output

    """
    if source_format not in keypoint_formats:
        raise ValueError(f"Unknown source_format {source_format}. Supported formats are: {keypoint_formats}")

    indices = _KEYPOINTS_TO_ALBUMENTATIONS_INDICES[source_format]
    source_width = len(source_format)
    extra_columns = keypoints.shape[1] - source_width
    output_width = NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS + max(extra_columns, 0)
    output_dtype = np.result_type(np.float32, keypoints.dtype) if extra_columns > 0 else np.float32
    processed_keypoints = np.zeros((keypoints.shape[0], output_width), dtype=output_dtype)

    for i, idx in enumerate(indices):
        if idx is not None:
            processed_keypoints[:, i] = keypoints[:, idx]

    if indices[3] is not None:  # angle is now at index 3
        if angle_in_degrees:
            processed_keypoints[:, 3] = np.radians(processed_keypoints[:, 3])
        processed_keypoints[:, 3] = angle_to_2pi_range(processed_keypoints[:, 3])

    if extra_columns > 0:
        processed_keypoints[:, NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS:] = keypoints[:, source_width:]

    if check_validity:
        check_keypoints(processed_keypoints, shape)

    return processed_keypoints


def convert_keypoints_from_albumentations(
    keypoints: np.ndarray,
    target_format: Literal["xy", "yx", "xya", "xys", "xyas", "xysa", "xyz"],
    shape: tuple[int, int] | tuple[int, int, int],
    check_validity: bool = False,
    angle_in_degrees: bool = True,
) -> np.ndarray:
    """Convert from internal format to target (xy, yx, xya, etc.). shape (H,W) or
    (D,H,W). Inverse of convert_keypoints_to_albumentations.

    This function takes keypoints in the standard Albumentations format [x, y, z, angle, scale]
    and converts them to the specified target format.

    Args:
        keypoints (np.ndarray): Array of keypoints in Albumentations format with shape (N, 5+),
                                where N is the number of keypoints. Each row represents a keypoint
                                [x, y, z, angle, scale, ...].
        target_format (Literal['xy', 'yx', 'xya', 'xys', 'xyas', 'xysa', 'xyz']): The desired output format.
            - "xy": [x, y]
            - "yx": [y, x]
            - "xya": [x, y, angle]
            - "xys": [x, y, scale]
            - "xyas": [x, y, angle, scale]
            - "xysa": [x, y, scale, angle]
            - "xyz": [x, y, z]
        shape (tuple[int, int] | tuple[int, int, int]): The shape of the image (height, width) or
            volume (depth, height, width).
        check_validity (bool, optional): If True, check if the keypoints are within the
            image/volume boundaries. Defaults to False.
        angle_in_degrees (bool, optional): If True, convert output angles to degrees.
                                           If False, angles remain in radians.
                                           Defaults to True.

    Returns:
        np.ndarray: Array of keypoints in the specified target format with shape (N, 2+).
                    Any additional columns from the input keypoints beyond the first 5
                    are preserved and appended after the converted columns.

    Raises:
        ValueError: If the target_format is not one of the supported formats.

    Note:
        - Input angles are assumed to be in the range [0, 2π) radians
        - If the input keypoints have additional columns beyond the first 5,
          these columns are preserved in the output

    """
    if target_format not in keypoint_formats:
        raise ValueError(f"Unknown target_format {target_format}. Supported formats are: {keypoint_formats}")

    if check_validity:
        # Coordinates only: the angle is range-reduced below.
        check_keypoints(keypoints[:, :3], shape)

    source_indices = _KEYPOINTS_FROM_ALBUMENTATIONS_INDICES[target_format]
    extra_columns = keypoints.shape[1] - NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS
    result = np.empty(
        (keypoints.shape[0], len(source_indices) + max(extra_columns, 0)),
        dtype=np.result_type(keypoints.dtype, 0.0),
    )
    for output_index, source_index in enumerate(source_indices):
        if source_index == 3:
            angle = angle_to_2pi_range(keypoints[:, 3])
            result[:, output_index] = np.degrees(angle) if angle_in_degrees else angle
        else:
            result[:, output_index] = keypoints[:, source_index]
    if extra_columns > 0:
        result[:, len(source_indices) :] = keypoints[:, NUM_KEYPOINTS_COLUMNS_IN_ALBUMENTATIONS:]
    return result
