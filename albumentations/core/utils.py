"""Module containing utility functions and classes for the core Albumentations framework.

This module provides a collection of helper functions and base classes used throughout
the Albumentations library. It includes utilities for shape handling, parameter processing,
data conversion, and serialization. The module defines abstract base classes for data
processors that implement the conversion logic between different data formats used in
the transformation pipeline.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any, Generic, Literal, TypeVar, cast

import cv2
import numpy as np
import torch
from albucore import get_opencv_max_channels

from albumentations.core.label_manager import LabelManager, LabelReplayState

from .serialization import Serializable
from .type_definitions import NUM_VOLUME_DIMENSIONS


def call_with_channel_axis(
    function: Callable[..., np.ndarray], img: np.ndarray, *args: Any, **kwargs: Any
) -> np.ndarray:
    """Call a function that needs a channel axis, such as an Albucore operation. `(H, W)` input stays `(H, W)`."""
    if img.ndim == 2:
        return function(img[..., np.newaxis], *args, **kwargs)[..., 0]
    return function(img, *args, **kwargs)


def split_channels(img: np.ndarray) -> Sequence[np.ndarray]:
    """Return writable 2D copies of the channels, like `cv2.split`, also above OpenCV's channel limit."""
    if img.ndim > 2 and img.shape[-1] > get_opencv_max_channels():
        return [img[..., channel].copy() for channel in range(img.shape[-1])]
    return cv2.split(img)


def get_shape(data: dict[str, Any]) -> tuple[int, int]:
    """Extract (height, width) from data dict. Keys: image, images, volume.
    Raises if no image/volume present. Call for spatial checks during pipeline.

    After grayscale preprocessing, all data has channel dimension at the end.

    Args:
        data (dict[str, Any]): Dictionary containing image or volume data with one of:
            - 'volume': 3D array of shape (D, H, W, C)
            - 'image': 2D array of shape (H, W, C)
            - 'images': Batch of arrays of shape (N, H, W, C)

    Returns:
        tuple[int, int]: (height, width) dimensions

    """
    if "image" in data:
        return _get_shape_from_image(data["image"])
    if "images" in data:
        return _get_shape_from_images(data["images"])
    if "volume" in data:
        return _get_shape_from_volume(data["volume"])
    if "volumes" in data:
        return _get_shape_from_volumes(data["volumes"])
    raise ValueError("No image or volume found in data", data.keys())


def get_image_data(data: dict[str, Any]) -> dict[str, Any]:
    """Extract dtype, spatial dimensions, and channel count from the first canonical image, image batch, or
    volume in core pipelines.

    NumPy inputs use HWC, NHWC, or DHWC layout. Tensor inputs use CHW, NCHW, or CDHW layout.

    Args:
        data (dict[str, Any]): Dictionary potentially containing image/volume arrays.

    Returns:
        dict[str, Any]: Dictionary with 'dtype', 'height', 'width', 'num_channels' keys.

    Raises:
        ValueError: If no valid image/volume data keys are found in the dictionary.

    """
    for target in ("image", "images", "volume", "volumes"):
        array = data.get(target)
        if array is None:
            continue
        shape = array.shape
        if isinstance(array, torch.Tensor):
            if target == "image":
                height, width = shape[-2:]
                num_channels = int(shape[0])
            elif target == "images":
                height, width = shape[-2:]
                num_channels = int(shape[1])
            elif target == "volume":
                _, height, width = get_volume_shape(array)
                num_channels = int(shape[0])
            else:
                _, height, width = get_volumes_shape(array)
                num_channels = int(shape[1]) if len(shape) == 5 else 1
        elif target == "image":
            height, width = shape[0], shape[1]
            num_channels = shape[-1]
        elif target == "images":
            height, width = shape[1:3]
            num_channels = shape[-1]
        elif target == "volume":
            _, height, width = get_volume_shape(array)
            num_channels = shape[-1]
        else:
            _, height, width = get_volumes_shape(array)
            num_channels = shape[-1] if len(shape) == 5 else 1
        return {
            "dtype": array.dtype,
            "height": height,
            "width": width,
            "num_channels": num_channels,
        }
    raise ValueError("No valid image/volume data found in data dict")


def get_volume_shape(volume: np.ndarray | torch.Tensor) -> tuple[int, int, int]:
    """Return `(D, H, W)` from a volume in its canonical container layout.

    NumPy volumes are `(D, H, W, C)` and Tensor volumes are `(C, D, H, W)` inside Compose. Channel-less `(D, H, W)`
    arrays are retained for direct functional calls.
    """
    if volume.ndim == NUM_VOLUME_DIMENSIONS - 1:
        return cast("tuple[int, int, int]", tuple(volume.shape))
    if volume.ndim != NUM_VOLUME_DIMENSIONS:
        raise ValueError(f"A single volume must have 3 or 4 dimensions, got shape {tuple(volume.shape)}")
    return cast(
        "tuple[int, int, int]",
        tuple(volume.shape[1:] if isinstance(volume, torch.Tensor) else volume.shape[:-1]),
    )


def get_volumes_shape(volumes: np.ndarray | torch.Tensor) -> tuple[int, int, int]:
    """Return `(D, H, W)` from a collection in NDHWC or NCDHW layout."""
    if volumes.ndim == 4:
        return cast("tuple[int, int, int]", tuple(volumes.shape[1:]))
    if volumes.ndim != 5:
        raise ValueError(f"A volume collection must have 4 or 5 dimensions, got shape {tuple(volumes.shape)}")
    if isinstance(volumes, torch.Tensor):
        return cast("tuple[int, int, int]", tuple(volumes.shape[2:]))
    return cast("tuple[int, int, int]", tuple(volumes.shape[1:4]))


def _get_shape_from_image(img: np.ndarray | torch.Tensor) -> tuple[int, int]:
    """Extract (height, width) from a single image. Handles numpy HWC or PyTorch CHW. Private
    helper for get_shape when data has 'image' key.
    """
    if isinstance(img, torch.Tensor):
        return img.shape[-2], img.shape[-1]
    # Regular numpy array in HWC format
    return img.shape[0], img.shape[1]


def _get_shape_from_images(imgs: np.ndarray | torch.Tensor) -> tuple[int, int]:
    """Extract height and width from a NumPy NHWC batch or CPU Tensor NCHW sequence."""
    if isinstance(imgs, torch.Tensor):
        return imgs.shape[-2], imgs.shape[-1]
    height, width = imgs.shape[1:3]
    return height, width


def _get_shape_from_volume(vol: np.ndarray | torch.Tensor) -> tuple[int, int]:
    """Extract (height, width) from a single volume (D,H,W or D,H,W,C). Private helper for
    get_shape when data has 'volume' key.
    """
    _, height, width = get_volume_shape(vol)
    return height, width


def _get_shape_from_volumes(volumes: np.ndarray | torch.Tensor) -> tuple[int, int]:
    """Extract `(H, W)` from an NDHWC NumPy or NCDHW Tensor collection."""
    _, height, width = get_volumes_shape(volumes)
    return height, width


def format_args(args_dict: dict[str, Any]) -> str:
    """Format a dict of argument names and values as "key1='val1', key2=val2" for repr.
    Strings are quoted; other values passed through str(). For transform __repr__.

    Args:
        args_dict (dict[str, Any]): Dictionary of argument names and values.

    Returns:
        str: Formatted string of arguments in the form "key1='value1', key2=value2".

    """
    formatted_args = []
    for k, v in args_dict.items():
        v_formatted = f"'{v}'" if isinstance(v, str) else str(v)
        formatted_args.append(f"{k}={v_formatted}")
    return ", ".join(formatted_args)


def name_renamed_parameter(renames: dict[str, str]) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Wrap a constructor so an old 2.0.8 keyword raises a TypeError that names its replacement."""

    def decorator(init: Callable[..., None]) -> Callable[..., None]:
        @wraps(init)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> None:
            for old, new in renames.items():
                if old in kwargs:
                    msg = f"{type(self).__name__}() got an unexpected keyword argument '{old}'. "
                    raise TypeError(f"{msg}'{old}' was renamed to '{new}'.")
            init(self, *args, **kwargs)

        return wrapper

    return decorator


class Params(Serializable, ABC):
    """Base class for transform data params: coord_format and label_fields.
    BboxParams and KeypointParams subclass this. Serializable.

    Args:
        coord_format (Any): The coordinate format of the data this parameter object will process.
        label_fields (Sequence[str] | None): List of fields that are joined with the data, such as labels.

    """

    def __init__(self, coord_format: Any, label_fields: Sequence[str] | None):
        self.coord_format = coord_format
        self.label_fields = label_fields

    def to_dict_private(self) -> dict[str, Any]:
        """Return dict of private params (coord_format, label_fields) for serialization.
        BboxParams/KeypointParams override; not part of public API.

        Returns:
            dict[str, Any]: Dictionary with coord_format and label_fields parameters.

        """
        return {"coord_format": self.coord_format, "label_fields": self.label_fields}


ParamsT = TypeVar("ParamsT", bound=Params)


def coordinate_dtype(dtype: np.dtype) -> type[np.float32 | np.float64]:
    """Return the dtype of processed coordinates: float64 for float64 input, float32 for every other input."""
    return np.float64 if dtype.kind == "f" and dtype.itemsize == 8 else np.float32


def _keep_positive_extents(result: np.ndarray, exact: np.ndarray) -> None:
    """Round a box edge outwards where the dtype conversion left a box of positive size with none."""
    collapsed = (result[:, 2:4] <= result[:, :2]) & (exact[:, 2:4] > exact[:, :2])
    if not collapsed.any():
        return
    for edges, direction in ((slice(0, 2), -np.inf), (slice(2, 4), np.inf)):
        values = result[:, edges]
        inward = values > exact[:, edges] if direction < 0 else values < exact[:, edges]
        np.nextafter(values, result.dtype.type(direction), out=values, where=collapsed & inward)


class DataProcessor(ABC, Generic[ParamsT]):
    """Abstract base for data processors: convert, validate, filter. Subclasses: BboxProcessor,
    KeypointsProcessor. Uses Params.

    Data processors handle the conversion, validation, and filtering of data
    during transformations.

    Args:
        params (Params): Parameters for data processing.
        additional_targets (dict[str, str] | None): Dictionary mapping additional target names to their types.

    """

    def __init__(self, params: ParamsT, additional_targets: dict[str, str] | None = None):
        self.params = params
        self.data_fields = [self.default_data_name]
        self.label_manager = LabelManager()
        self.label_data: dict[str, dict[str, Any]] | None = None
        self.coordinate_dtypes: dict[str, type[np.float32 | np.float64]] = {}
        # Cached so get_shape lookups can resolve aliased image/mask/volume keys
        # (e.g. {'custom_image_key': 'image'}). Updated by add_targets.
        self._additional_targets: dict[str, str] = {}

        if additional_targets is not None:
            self.add_targets(additional_targets)

    @property
    @abstractmethod
    def default_data_name(self) -> str:
        """Return the default key for this processor's data (e.g. 'bboxes', 'keypoints').
        Used to resolve additional_targets and data_fields. Abstract.

        Returns:
            str: Default data field name.

        """
        raise NotImplementedError

    def add_targets(self, additional_targets: dict[str, str]) -> None:
        """Register additional target keys processed like `default_data_name`, and cache
        the full alias map so shape-helper lookups resolve aliased image/mask/volume keys.

        Maps name to type; type must match `default_data_name`. Caching the full alias
        map lets `get_shape`/`get_volume_shape` resolve aliased image/mask/volume keys.
        Compose calls this when building the pipeline.
        """
        self._additional_targets.update(additional_targets)
        for k, v in additional_targets.items():
            if v == self.default_data_name and k not in self.data_fields:
                self.data_fields.append(k)

    def _present_data_fields(self, data: dict[str, Any]) -> list[str]:
        """Return the targets in `data`: the canonical one first, then aliases in the order they were added."""
        return [name for name in self.data_fields if name in data]

    def ensure_data_valid(self, data: dict[str, Any]) -> None:
        """Check that labels configured for this processor were supplied."""
        missing = [name for name in self.params.label_fields or () if name not in data]
        if missing:
            raise ValueError(
                f"{self.default_data_name} requires label_fields {missing!r}. "
                "Pass these fields with the annotations or remove them from label_fields.",
            )

    @property
    @abstractmethod
    def _coordinate_count(self) -> int:
        """Number of coordinate columns required by the configured format."""

    def ensure_transforms_valid(self, transforms: Sequence[object]) -> None:
        """Validate that the transform list is compatible with this processor (e.g. bbox_type).
        Override in BboxProcessor. Called at Compose init.

        Args:
            transforms (Sequence[object]): Sequence of transforms to validate.

        """

    def get_coordinate_shape(self, data: dict[str, Any]) -> tuple[int, int] | tuple[int, int, int]:
        """Use the current volume dimensions for xyz points even when the sample also contains images."""
        if getattr(self.params, "coord_format", None) == "xyz":
            volume = data.get("volume")
            if volume is not None:
                return get_volume_shape(volume)
            volumes = data.get("volumes")
            if volumes is not None:
                return get_volumes_shape(volumes)
        return get_shape(data)

    def postprocess(self, data: dict[str, Any], *, filter_already_applied: bool = False) -> dict[str, Any]:
        """Convert data from Albumentations format back to user format and remove label fields.
        Called after all transforms have been applied.

        Args:
            data (dict[str, Any]): Data dictionary after transformation.
            filter_already_applied (bool): Skip the final filter when target-aware execution already produced the
                current annotation rows.

        Returns:
            dict[str, Any]: Processed data dictionary.

        """
        shape = self.get_coordinate_shape(data)
        data = self._process_data_fields(data, shape, filter_already_applied=filter_already_applied)
        return self.remove_label_fields_from_data(data)

    def _process_data_fields(
        self,
        data: dict[str, Any],
        shape: tuple[int, int] | tuple[int, int, int],
        *,
        filter_already_applied: bool,
    ) -> dict[str, Any]:
        for data_name in self._present_data_fields(data):
            data[data_name] = self._process_single_field(
                data_name,
                data[data_name],
                shape,
                filter_already_applied=filter_already_applied,
            )
        return data

    def _process_single_field(
        self,
        data_name: str,
        field_data: Any,
        shape: tuple[int, int] | tuple[int, int, int],
        *,
        filter_already_applied: bool,
    ) -> Any:
        if not filter_already_applied:
            field_data = self.filter(field_data, shape)

        dtype = self.coordinate_dtypes.get(data_name, field_data.dtype)
        if self.default_data_name != "keypoints":
            # Cast after the check: rounding could collapse a thin box and make the check raise.
            converted = self.check_and_convert(field_data, shape, direction="from")
            result = converted.astype(dtype, copy=False)
            if self.params.coord_format in {"albumentations", "pascal_voc"}:  # formats that store both edges
                _keep_positive_extents(result, converted)
            return result

        if len(field_data) == 0:
            field_data = self._create_empty_keypoints_array()
        # Cast before the conversion, so that it reduces an angle that rounds up to a full turn.
        return self.check_and_convert(field_data.astype(dtype, copy=False), shape, direction="from")

    def _create_empty_keypoints_array(self) -> np.ndarray:
        return np.array([], dtype=np.float32).reshape(0, len(self.params.coord_format))

    def preprocess(self, data: dict[str, Any]) -> None:
        """Convert data to Albumentations format and add label fields. Mutates data in place.
        Use the same coordinate frame as the filters after each transform.

        Args:
            data (dict[str, Any]): Data dictionary to preprocess.

        """
        shape = self.get_coordinate_shape(data)

        active_fields = self._present_data_fields(data)
        for data_name in active_fields:
            coordinates = self.prepare_coordinates(data_name, data[data_name])
            self._validate_finite_coordinates(data_name, coordinates)
            # Mixing transforms preprocess donor rows later: the first (primary) input sets the dtype.
            dtype = self.coordinate_dtypes.setdefault(data_name, coordinate_dtype(coordinates.dtype))
            data[data_name] = coordinates.astype(dtype, copy=False)

        data = self.add_label_fields_to_data(data)
        for data_name in active_fields:
            data[data_name] = self.check_and_convert(data[data_name], shape, direction="to")

    def prepare_coordinates(self, name: str, value: Any) -> np.ndarray:
        """Validate annotation row structure before adding labels or frame IDs."""
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"{name} must be a np.ndarray of shape (rows, columns), got {type(value).__name__}. "
                "Wrap rows with np.asarray(..., dtype=np.float32); "
                f"pass np.empty((0, {self._coordinate_count}), dtype=np.float32) for no rows.",
            )
        if value.ndim != 2:
            raise TypeError(
                f"{name} must have shape (rows, columns), got {value.shape}. "
                f"Use shape (0, {self._coordinate_count}) for no rows.",
            )
        required = self._coordinate_count
        if value.shape[1] < required:
            raise ValueError(f"{name} needs at least {required} coordinate columns, got shape {value.shape}")
        if value.dtype.kind not in "uif":
            raise TypeError(f"{name} must have a real numeric dtype, got {value.dtype}")
        return value

    def _validate_finite_coordinates(self, name: str, value: np.ndarray) -> None:
        if not len(value):
            return
        coordinates = value[:, : self._coordinate_count]
        finite = np.isfinite(coordinates)
        if not finite.all():
            row, column = np.unravel_index(finite.argmin(), finite.shape)
            raise ValueError(
                f"{name} must have finite coordinates. Got {coordinates[row, column]} at {name}[{row}, {column}]. "
                "Replace that coordinate or remove its row.",
            )

    def check_and_convert(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
        direction: Literal["to", "from"] = "to",
    ) -> np.ndarray:
        """Validate and convert data to/from Albumentations format. direction 'to' for input, 'from'
        for output. Uses coord_format.

        Args:
            data (np.ndarray): Input data array.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information containing dimensions.
            direction (Literal['to', 'from']): Conversion direction.
                "to" converts to Albumentations format, "from" converts from it.
                Defaults to "to".

        Returns:
            np.ndarray: Converted data array.

        """
        if self.params.coord_format == "albumentations":
            self.check(data, shape)
            return data

        process_func = self.convert_to_albumentations if direction == "to" else self.convert_from_albumentations
        return process_func(data, shape)

    def _create_empty_array(self) -> np.ndarray:
        """Create an empty array with shape (0, num_coords+) for this processor. Call when the
        user passes an empty list for bboxes/keypoints. Default: (0,) float32.

        Returns:
            np.ndarray: Empty array with correct shape.

        """
        # Default implementation - subclasses can override
        return np.array([], dtype=np.float32)

    @abstractmethod
    def filter(self, data: np.ndarray, shape: tuple[int, int] | tuple[int, int, int]) -> np.ndarray:
        """Remove rows outside image/volume bounds. shape is (H, W) or (D, H, W). Abstract;
        BboxProcessor/KeypointsProcessor implement. Call during pipeline postprocess.

        Args:
            data (np.ndarray): Data to filter.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information containing dimensions.

        Returns:
            np.ndarray: Filtered data.

        """

    @abstractmethod
    def check(self, data: np.ndarray, shape: tuple[int, int] | tuple[int, int, int]) -> None:
        """Validate data array shape and value ranges for given image/volume shape.
        Raises on invalid. Abstract; call during check_and_convert.

        Args:
            data (np.ndarray): Data to validate.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information containing dimensions.

        """

    @abstractmethod
    def convert_to_albumentations(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> np.ndarray:
        """Convert from user coord format to internal normalized format. shape (H, W) or (D, H, W).
        Abstract. Called during pipeline preprocess.

        Args:
            data (np.ndarray): Data in external format.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information containing dimensions.

        Returns:
            np.ndarray: Data in Albumentations format.

        """

    @abstractmethod
    def convert_from_albumentations(
        self,
        data: np.ndarray,
        shape: tuple[int, int] | tuple[int, int, int],
    ) -> np.ndarray:
        """Convert from internal format back to user coord format. shape (H, W) or (D, H, W).
        Abstract. Called during pipeline postprocess.

        Args:
            data (np.ndarray): Data in Albumentations format.
            shape (tuple[int, int] | tuple[int, int, int]): Shape information containing dimensions.

        Returns:
            np.ndarray: Data in external format.

        """

    def add_label_fields_to_data(self, data: dict[str, Any]) -> dict[str, Any]:
        """Append encoded label columns to bbox/keypoint arrays and remove separate label keys. Uses
        params.label_fields. Called during pipeline preprocess.

        This method processes label fields and joins them with the corresponding data arrays.

        Args:
            data (dict[str, Any]): Input data dictionary.

        Returns:
            dict[str, Any]: Data with label fields added.

        """
        if not self.params.label_fields:
            return data

        data_names = self._present_data_fields(data)
        if self.label_data is not None:
            self._share_label_encodings(data_names, self.label_data)
        processed = False
        for data_name in data_names:
            data[data_name] = self._process_label_fields(data, data_name)
            processed |= len(data[data_name]) > 0
        if processed and self.label_data is None:
            for label_field in self.params.label_fields:
                del data[label_field]
        return data

    def _share_label_encodings(self, data_names: list[str], label_data: dict[str, dict[str, Any]]) -> None:
        """With frame binding, a donor row is pasted into every target, so all of them must decode its label."""
        for label_field in self.params.label_fields or []:
            labels = [label for data_name in data_names for label in label_data[data_name][label_field]]
            if labels:
                self.label_manager.share_field({self.default_data_name, *data_names}, label_field, labels)

    def restore_replay_labels(self, data: dict[str, Any], recorded: LabelReplayState) -> None:
        """Move this call's encoded labels to the encoding of a replay record. Call after preprocess.

        Args:
            data (dict[str, Any]): Preprocessed data, whose label columns are rewritten in place.
            recorded (LabelReplayState): Recorded encoding per target and label field.

        """
        label_fields = self.params.label_fields or []
        if self.label_data is not None:
            # With frame binding all targets share one encoding, so a target that the record lacks takes it too.
            shared = recorded.get(self.default_data_name) or next(iter(recorded.values()))
            recorded = {**dict.fromkeys(self._present_data_fields(data), shared), **recorded}
        for data_name, fields in recorded.items():
            rows = data.get(data_name)
            for label_field, saved in fields.items():
                column = None
                if rows is not None and len(rows):
                    column = rows[:, rows.shape[1] - len(label_fields) + label_fields.index(label_field)]
                self.label_manager.restore_replay_field(data_name, label_field, saved, column)

    def _process_label_fields(self, data: dict[str, Any], data_name: str) -> np.ndarray:
        data_array = data[data_name]
        label_fields = self.params.label_fields
        if not label_fields:
            return data_array

        labels = data if self.label_data is None else self.label_data[data_name]
        num_rows = len(data_array)
        encoded_columns: list[np.ndarray] = []
        for label_field in label_fields:
            if self.label_data is None:
                self.validate_label_field_length(num_rows, len(labels[label_field]), data_name, label_field)
            if num_rows:
                encoded_columns.append(self.label_manager.process_field(data_name, label_field, labels[label_field]))
            else:
                self.label_manager.record_empty_field(data_name, label_field, labels[label_field])

        if not num_rows:
            return data_array
        result = np.empty(
            (data_array.shape[0], data_array.shape[1] + len(encoded_columns)),
            dtype=np.result_type(data_array.dtype, np.float32),
        )
        result[:, : data_array.shape[1]] = data_array
        for index, encoded_column in enumerate(encoded_columns, start=data_array.shape[1]):
            result[:, index] = encoded_column[:, 0]
        return result

    def validate_label_field_length(
        self,
        data_length: int,
        label_length: int,
        data_name: str,
        label_field: str,
    ) -> None:
        """Validate the label count for one coordinate target at the input boundary."""
        if data_length != label_length:
            raise ValueError(
                f"The lengths of {data_name} and {label_field} do not match. "
                f"Got {data_length} and {label_length} respectively. Supply one label per annotation row.",
            )

    def remove_label_fields_from_data(self, data: dict[str, Any]) -> dict[str, Any]:
        """Split encoded label columns off data arrays and restore as separate dict keys.
        Inverse of add_label_fields_to_data. Call during postprocess. Mutates data.
        Targets share one set of label fields, which describes the canonical target, or the first alias without it.
        With frame binding each target has its own labels.

        Args:
            data (dict[str, Any]): Input data dictionary with combined label fields.

        Returns:
            dict[str, Any]: Data with label fields extracted as separate entries.

        """
        if not self.params.label_fields:
            return data

        shared_labels: dict[str, Any] | None = data
        for data_name in self._present_data_fields(data):
            labels = shared_labels if self.label_data is None else self.label_data[data_name]
            shared_labels = None
            if not data[data_name].size:
                if labels is not None:
                    self._handle_empty_data_array(data_name, labels)
                if self.default_data_name == "bboxes" and data_name in self.label_manager.metadata:
                    data[data_name] = data[data_name][:, : -len(self.params.label_fields)]
                continue
            self._remove_label_fields(data, data_name, labels)

        return data

    def _handle_empty_data_array(self, data_name: str, data: dict[str, Any]) -> None:
        if self.params.label_fields is not None:
            for label_field in self.params.label_fields:
                data[label_field] = self.label_manager.handle_empty_data(data_name, label_field)

    def _remove_label_fields(self, data: dict[str, Any], data_name: str, labels: dict[str, Any] | None) -> None:
        if self.params.label_fields is None:
            return

        data_array = data[data_name]
        num_label_fields = len(self.params.label_fields)
        non_label_columns = data_array.shape[1] - num_label_fields

        if labels is not None:
            for idx, label_field in enumerate(self.params.label_fields):
                encoded_labels = data_array[:, non_label_columns + idx]
                labels[label_field] = self.label_manager.restore_field(data_name, label_field, encoded_labels)

        data[data_name] = data_array[:, :non_label_columns]
