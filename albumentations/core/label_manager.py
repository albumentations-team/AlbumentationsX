"""Module for managing and transforming label data during augmentation.

This module provides utilities for encoding, decoding, and tracking metadata for labels
during the augmentation process. It includes classes for managing label transformations,
preserving data types, and ensuring consistent handling of categorical, numerical, and
mixed label types. The module supports automatic encoding of string labels to numerical
values and restoration of original data types after processing.
"""

import math
import warnings
from array import array
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import compress
from numbers import Real
from operator import is_not
from typing import Any, TypedDict

import numpy as np

# float32 represents every integer up to 2**24 exactly; larger ids need an index table.
MAX_FLOAT32_EXACT_INT = 2**24
# An arbitrary float32 bit pattern near -3e38, which no round decimal gives. It and the values after it stand for donor
# labels that float32 cannot hold in a numeric label column: strings, large ids.
_FIRST_OTHER_LABEL_BITS = 0xFF6A5C3B
_COLUMN_NUMBER_TYPES = frozenset((int, float, bool))
# A float32 column returns floats, so fields of these types are converted back.
_RESTORED_ELEMENT_TYPES: dict[str | None, type] = {"int": int, "bool": bool}


def _sequence_has_integers_beyond_float32(labels: Sequence[Any]) -> bool:
    if not labels:
        return False
    try:
        lowest, highest = min(labels), max(labels)
        # NumPy scalars compare against Python ints at their own precision, so only trust plain Python extrema.
        if (
            type(lowest) in {int, float}
            and type(highest) in {int, float}
            and lowest >= -MAX_FLOAT32_EXACT_INT
            and highest <= MAX_FLOAT32_EXACT_INT
        ):
            return False
    except TypeError:
        pass  # Mixed or non-numeric items: fall through to the exact per-item check.
    return any(isinstance(label, (int, np.integer)) and abs(int(label)) > MAX_FLOAT32_EXACT_INT for label in labels)


def has_values_beyond_float32(field_data: Any) -> bool:
    """Return True when numeric labels include a value that float32 cannot hold exactly."""
    return _has_integers_beyond_float32(field_data) or _has_floats_beyond_float32(field_data)


def _has_floats_beyond_float32(field_data: Any) -> bool:
    if isinstance(field_data, Sequence) and not isinstance(field_data, str):
        if {int}.issuperset(map(type, field_data)):
            return False
        try:
            # Faster than NumPy for lists. NaN never compares equal, so a field with NaN takes the check below.
            if array("f", field_data).tolist() == list(field_data):
                return False
        except TypeError:
            return False  # label_mapping of a numerical field can hold strings.
    values = np.asarray(field_data)
    if values.dtype.kind != "f" or values.dtype.itemsize <= 4:
        return False
    with np.errstate(over="ignore"):
        return not np.array_equal(values.astype(np.float32), values, equal_nan=True)


def _has_integers_beyond_float32(field_data: Any) -> bool:
    if isinstance(field_data, np.ndarray):
        if field_data.dtype.kind not in "iu" or not field_data.size:
            return False
        return int(field_data.max()) > MAX_FLOAT32_EXACT_INT or int(field_data.min()) < -MAX_FLOAT32_EXACT_INT
    if isinstance(field_data, (int, np.integer)):
        return abs(int(field_data)) > MAX_FLOAT32_EXACT_INT
    if isinstance(field_data, Sequence) and not isinstance(field_data, str):
        return _sequence_has_integers_beyond_float32(field_data)
    return False


def _is_nan(label: Any) -> bool:
    return isinstance(label, (float, np.floating)) and math.isnan(label)


def _array_labels(labels: np.ndarray) -> list[Any]:
    """Return array items as a flat list, with one NaN object so that NaN labels can be looked up."""
    items = labels.flatten().tolist()
    if labels.dtype.kind != "f":
        return items
    return [np.nan if math.isnan(item) else item for item in items]


def _restore_numbers(values: np.ndarray, element_type: type) -> list[Any]:
    """Convert float column values to `element_type`. A donor or label_mapping number that the type cannot hold keeps
    its value.
    """
    with np.errstate(invalid="ignore"):
        converted: np.ndarray = values.astype(element_type)
    if (converted == values).all():
        return converted.tolist()
    return [_restore_number(value, element_type) for value in values.tolist()]


def _restore_number(value: float, element_type: type) -> bool | int | float:
    if not value.is_integer():
        return value
    if element_type is bool and value in {0, 1}:
        return bool(value)
    return int(value)


def _python_scalars(labels: np.ndarray) -> list[Any]:
    """Return an object array as Python scalars. A NumPy scalar rounds the other operand of a comparison to float."""
    return [label.item() if isinstance(label, np.generic) else label for label in labels.tolist()]


def _dtype_holds(dtype: np.dtype, labels: np.ndarray) -> bool:
    """Return True when each label is a number in the range of a numeric or bool `dtype`. A float dtype may round."""
    values = labels.tolist()  # a list is faster to scan than an object array
    label_types = set(map(type, values))
    if any(issubclass(label_type, np.generic) for label_type in label_types):
        values = _python_scalars(labels)
        label_types = set(map(type, values))
    if not all(issubclass(label_type, (Real, np.bool_)) for label_type in label_types):
        return False
    if dtype.kind == "f" or not values:
        return True
    lowest, highest = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
    if not (lowest <= min(values) and max(values) <= highest):
        return False
    # NaN passes the range test when it is not first, and then has a remainder. Plain integers need no such check.
    return label_types == {int} or not any(label % 1 for label in values)


def _other_label_code(index: int) -> np.float32:
    return np.uint32(_FIRST_OTHER_LABEL_BITS + index).view(np.float32)


def restore_label_array(labels: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Cast an object array of labels to the input `dtype`, or return it as is when `dtype` cannot hold one of them."""
    if dtype.kind in "SU" and labels.size:
        scalar_type = str if dtype.kind == "U" else bytes
        if not all(isinstance(label, scalar_type) for label in labels):
            return labels
        restored = np.asarray(labels.tolist())
        return restored.astype(np.result_type(dtype, restored.dtype), copy=False)
    if dtype.kind not in "biuf" or (dtype.kind != "f" and _dtype_holds(dtype, labels)):
        return labels.astype(dtype)
    # float64 holds every float; only other labels need the check below.
    if dtype == np.float64 and {float}.issuperset(map(type, labels.tolist())):
        return labels.astype(dtype)
    # A bool array does not turn into numbers.
    if dtype.kind != "b" and _dtype_holds(np.dtype(np.float64), labels):
        originals = _python_scalars(labels)
        for candidate in (dtype, np.dtype(np.float64)) if dtype.kind == "f" else (np.dtype(np.float64),):
            with np.errstate(over="ignore"):
                converted = labels.astype(candidate)
            # NaN equals nothing, itself included. float32 and float16 keep their own precision for fractions.
            if all(
                new == old or _is_nan(old) or (candidate.itemsize <= 4 and old % 1 and math.isfinite(new))
                for new, old in zip(converted.tolist(), originals, strict=True)
            ):
                return converted
    return labels


def custom_sort(item: Any) -> tuple[int, Real | str]:
    """Return a sort key (priority, value) so labels sort consistently: numbers first (priority 0),
    then strings (priority 1). Used for ordering.

    This function is used to sort labels in a consistent order, prioritizing numerical
    values before string values. All numerical values are given priority 0, while
    string values are given priority 1, ensuring numerical values are sorted first.

    Args:
        item (Any): Item to be sorted, can be either a numeric value or any other type.

    Returns:
        tuple[int, Real | str]: A tuple with sort priority (0 for numbers, 1 for others)
            and the value itself (or string representation for non-numeric values).

    """
    return (0, item) if isinstance(item, Real) else (1, str(item))


def _categorize_labels(labels: Iterable[Any]) -> tuple[list[Any], list[str]]:
    """Split labels into sorted numbers, with NaN last, and unsorted strings."""
    numeric_labels: list[Any] = []
    nan_labels: list[Any] = []
    string_labels: list[str] = []

    for label in labels:
        # float and int come first: they skip the slow abstract base class check.
        if not isinstance(label, (float, int, Real)):
            string_labels.append(label)
        elif _is_nan(label):
            # NaN compares false with every number, so sorting it with them gives no deterministic order.
            nan_labels.append(label)
        else:
            numeric_labels.append(label)
    numeric_labels.sort()
    return numeric_labels + nan_labels, string_labels


def _can_hold_equal_labels(label_types: set[type]) -> bool:
    """Return True when labels of two of these types can be equal. A str equals no label that is not a str."""
    string_types = sum(issubclass(label_type, str) for label_type in label_types)
    return string_types > 1 or len(label_types) - string_types > 1


class LabelEncoder:
    """Encode original label values (numeric or categorical) to integer indices and back. Keeps
    classes_ and inverse_classes_ mapping.

    This class handles the conversion between original label values and their
    numerical representations. It supports both numerical and categorical labels.

    Args:
        classes_ (dict[str | Real, int]): Mapping from original labels to encoded indices.
        inverse_classes_ (dict[int, str | Real]): Mapping from encoded indices to original labels.
        num_classes (int): Number of unique classes.
        is_numerical (bool): Whether the original labels are numerical.

    """

    def __init__(self) -> None:
        self.classes_: dict[str | Real, int] = {}
        self.inverse_classes_: dict[int, str | Real] = {}
        self.num_classes: int = 0
        self.is_numerical: bool = True
        self._types: set[type] = set()
        # `classes_` has one code per value, and 1, 1.0 and True are one value. Further types of it get codes here.
        self._other_type_codes: dict[tuple[type, Any], int] = {}

    @classmethod
    def from_labels(cls, labels: Sequence[Any]) -> "LabelEncoder":
        """Rebuild a categorical encoder from its labels in code order."""
        encoder = cls()
        encoder.is_numerical = False
        encoder._types = set(map(type, labels))
        for label in labels:
            if label in encoder.classes_:
                encoder._other_type_codes[type(label), label] = encoder._append(label)
            else:
                encoder.classes_[label] = encoder._append(label)
        return encoder

    def fit(self, y: Sequence[Any] | np.ndarray) -> "LabelEncoder":
        """Fit the encoder to the input labels (sequence or array). Builds the label-to-index
        mapping and returns self for chaining.

        Args:
            y (Sequence[Any] | np.ndarray): Input labels to fit the encoder.

        Returns:
            LabelEncoder: The fitted encoder instance.

        """
        if isinstance(y, np.ndarray):
            y = y.flatten().tolist()

        # If input is empty, default to non-numerical to allow potential updates later
        if not y:
            self.is_numerical = False
            return self

        self.is_numerical = all(isinstance(label, Real) for label in y)

        return self.update(y)

    def transform(self, y: Sequence[Any] | np.ndarray) -> np.ndarray:
        """Transform labels to encoded integer indices using the fitted encoder. Input: sequence
        or array; returns 1D ndarray of indices.

        Args:
            y (Sequence[Any] | np.ndarray): Input labels to transform.

        Returns:
            np.ndarray: Encoded integer indices.

        """
        if isinstance(y, np.ndarray):
            y = _array_labels(y)

        if self.is_numerical:
            return np.array(y)

        if self._other_type_codes:
            codes = self._other_type_codes
            return np.array([codes.get((type(label), label), self.classes_[label]) for label in y])
        return np.array([self.classes_[label] for label in y])

    def fit_transform(self, y: Sequence[Any] | np.ndarray) -> np.ndarray:
        """Fit the encoder to the input labels and return their encoded integer indices in one
        step. Convenience method for fit+transform.

        Args:
            y (Sequence[Any] | np.ndarray): Input labels to fit and transform.

        Returns:
            np.ndarray: Encoded integer indices.

        """
        self.fit(y)
        return self.transform(y)

    def inverse_transform(self, y: Sequence[Any] | np.ndarray) -> np.ndarray:
        """Transform encoded integer indices back to original label values. Input: sequence or
        array of indices; returns ndarray of labels.

        Args:
            y (Sequence[Any] | np.ndarray): Encoded integer indices.

        Returns:
            np.ndarray: Original labels.

        """
        if isinstance(y, np.ndarray):
            y = y.flatten().tolist()

        if self.is_numerical:
            return np.array(y)

        # np.array() would spread tuple labels of one length over a second axis.
        return np.fromiter((self.inverse_classes_[label] for label in y), dtype=object, count=len(y))

    def update(self, y: Sequence[Any] | np.ndarray, *, types: set[type] | None = None) -> "LabelEncoder":
        """Update the encoder with new labels not seen during fit. Adds new mappings only; does
        not change existing encodings. Idempotent for existing labels.

        This method identifies labels in the input sequence that are not already
        known to the encoder and adds them to the internal mapping. It does not
        change the encoding of previously seen labels.

        Args:
            y (Sequence[Any] | np.ndarray): A sequence or array of potentially new labels.
            types (set[type] | None): The types of the items of `y`, if the caller already has them.

        Returns:
            LabelEncoder: The updated encoder instance.

        """
        if self.is_numerical:
            # Do not update if the original data was purely numerical
            return self

        # Standardize input type to list for easier processing
        if isinstance(y, np.ndarray):
            input_labels = _array_labels(y)
            if y.dtype != object:
                types = set(map(type, input_labels[:1]))
        elif isinstance(y, Sequence) and not isinstance(y, str):
            input_labels = list(y)
        elif y is None:
            # Handle cases where a label field might be None or empty
            return self
        else:
            # Handle single item case or string (treat string as single label)
            input_labels = [y]

        self.add_missing_values(input_labels)
        self._types.update(map(type, input_labels) if types is None else types)
        if len(self._types) > 1 and _can_hold_equal_labels(self._types):
            self._add_other_types(input_labels)
        return self

    def add_missing_values(self, labels: Sequence[Any]) -> None:
        """Add the labels that equal no known one, as `label_mapping` needs: its 1 means every label equal to 1."""
        # Find labels not already in the encoder efficiently using sets
        new_unique_labels = set(labels) - set(self.classes_.keys())
        if not new_unique_labels:
            return

        # Separate and sort new labels for deterministic encoding order
        numeric_labels, string_labels = _categorize_labels(new_unique_labels)
        new_labels = numeric_labels + sorted(string_labels, key=str)
        codes = range(self.num_classes, self.num_classes + len(new_labels))
        self.classes_.update(zip(new_labels, codes, strict=True))
        self.inverse_classes_.update(zip(codes, new_labels, strict=True))
        self.num_classes = codes.stop
        self._types.update(map(type, new_labels))

    def _add_other_types(self, labels: Sequence[Any]) -> None:
        """Give a label its own code when an equal label of another type holds the code of its value."""
        holders = map(self.inverse_classes_.__getitem__, map(self.classes_.__getitem__, labels))
        for label in compress(labels, map(is_not, map(type, labels), map(type, holders))):
            if (type(label), label) not in self._other_type_codes:
                self._other_type_codes[type(label), label] = self._append(label)

    def _append(self, label: Any) -> int:
        code = self.num_classes
        self.inverse_classes_[code] = label
        self.num_classes += 1
        return code

    def first_codes_of_equal_labels(self) -> dict[int, int]:
        """Map the code of each further type of a value to the first code of that value."""
        return {code: self.classes_[label] for (_, label), code in self._other_type_codes.items()}

    def codes_equal_to(self, labels: Iterable[Any]) -> np.ndarray:
        """Return the codes of all known labels that equal one of `labels`."""
        wanted = set(labels)
        return np.array([code for code, label in self.inverse_classes_.items() if label in wanted])

    def encode_mapping(self, mapping: dict[Any, Any]) -> dict[int, int]:
        """Encode a label mapping whose labels are all known. A source applies to every label equal to it, and a target
        is the label of its own type when there is one.
        """
        encoded = dict(zip(self.transform(list(mapping.keys())), self.transform(list(mapping.values())), strict=True))
        for (_, label), code in self._other_type_codes.items():
            if label in mapping:
                encoded[code] = encoded[self.classes_[label]] = self.transform([mapping[label]])[0]
        return encoded


@dataclass
class LabelMetadata:
    """Stores metadata for a label field: input_type, is_numerical, dtype, the element type of an int or bool
    sequence, and optional LabelEncoder for encoding and decoding. A numeric field also lists the donor and
    label_mapping labels that its float32 column cannot hold, in the order of their reserved codes.
    """

    input_type: type
    is_numerical: bool
    dtype: np.dtype | None = None
    encoder: LabelEncoder | None = None
    element_type: type | None = None
    other_labels: list[Any] = field(default_factory=list)
    # A numeric recording replayed on other labels: label_mapping then matches those too.
    maps_other_labels: bool = False

    def column_values(self, labels: Iterable[Any], *, register: bool) -> list[Any]:
        """Return the values that labels have in the numeric column. A label that float32 cannot hold has a reserved
        code. With `register`, a new such label gets one; without it, a label without a code is left out.
        """
        # Fractions of a float32 or float16 array have the precision that the user chose.
        rounds_fractions = self.dtype is not None and self.dtype.kind == "f" and self.dtype.itemsize <= 4
        # Equal numbers share a code; other labels also differ by type.
        indices = {
            (Real if isinstance(label, Real) else type(label), label): index
            for index, label in enumerate(self.other_labels)
        }
        values = []
        # A number beyond the float32 range becomes inf and so gets a code.
        with np.errstate(over="ignore"):
            for label in labels:
                kind, value = type(label), label
                if isinstance(label, (Real, np.bool_)):
                    number = label.item() if isinstance(label, np.generic) else label
                    stored = np.float32(number)
                    # NaN equals nothing, itself included.
                    if float(stored) == number or _is_nan(number) or (rounds_fractions and number % 1):
                        values.append(stored)
                        continue
                    kind, value = Real, number
                index = indices.get((kind, value))
                if index is None:
                    if not register:
                        continue
                    index = indices[kind, value] = len(self.other_labels)
                    self.other_labels.append(value)
                values.append(_other_label_code(index))
        return values


def numeric_selection(labels: Sequence[Any], metadata: LabelMetadata | None) -> np.ndarray:
    """Return the column values that a label selection matches in a numeric label column. Whether a field is numeric
    depends on the sample, so requested labels that are not numbers select nothing instead of raising.
    """
    numbers = [label for label in labels if isinstance(label, (Real, np.bool_))]
    if len(numbers) < len(labels):
        warnings.warn(
            f"Selected labels {list(labels)} include labels that are not numbers, but the boxes have numeric labels. "
            "Only the numbers select boxes.",
            UserWarning,
            stacklevel=3,
        )
    if metadata is not None and metadata.other_labels:
        return np.array(metadata.column_values(numbers, register=False))
    return np.array(numbers)


class LabelReplayMetadata(TypedDict):
    """Recorded interpretation of one encoded annotation field."""

    is_numerical: bool
    is_array: bool
    dtype: str | None
    element_type: str | None
    labels: list[Any] | None
    other_labels: list[Any]


LabelReplayState = dict[str, dict[str, LabelReplayMetadata]]


class LabelManager:
    """Manages encoding, decoding, and type handling for label fields across data types.
    Maintains per-field metadata and encoders.

    This class handles the encoding, decoding, and type management for label fields.
    It maintains metadata about each field to ensure proper conversion between
    original and encoded representations.

    Args:
        metadata (dict[str, dict[str, LabelMetadata]]): Dictionary mapping data types
            and label fields to their metadata.

    """

    def __init__(self) -> None:
        self.metadata: dict[str, dict[str, LabelMetadata]] = defaultdict(dict)
        # Per (data_name, label_field) that came without rows: the dtype of an array, or None for another container.
        self._empty_input_dtypes: dict[tuple[str, str], np.dtype | None] = {}
        # Fields whose encoded rows a replay record reuses.
        self._extended_fields: set[tuple[str, str]] = set()

    def record_empty_field(self, data_name: str, label_field: str, field_data: Any) -> None:
        """Remember the container of a label field without rows. The primary input comes first and is the one kept."""
        dtype = field_data.dtype if isinstance(field_data, np.ndarray) else None
        self._empty_input_dtypes.setdefault((data_name, label_field), dtype)

    def record_fields_in_replay(self) -> None:
        """Record every field for replay: a transform keeps encoded rows of this call in its parameters."""
        self._extended_fields.update(
            (data_name, label_field) for data_name, fields in self.metadata.items() for label_field in fields
        )

    def process_field(self, data_name: str, label_field: str, field_data: Any) -> np.ndarray:
        """Process a label field: analyze or update metadata, fit or update encoder, return
        encoded data as ndarray. Used internally by Compose.

        If the field has been processed before (metadata exists), this will update
        the existing LabelEncoder with any new labels found in `field_data` before encoding.
        Otherwise, it analyzes the input, creates metadata, and fits the encoder.

        Args:
            data_name (str): The name of the main data type (e.g., 'bboxes', 'keypoints').
            label_field (str): The specific label field being processed (e.g., 'class_labels').
            field_data (Any): The actual label data for this field.

        Returns:
            np.ndarray: The encoded label data as a numpy array.

        """
        first_seen = False
        if data_name in self.metadata and label_field in self.metadata[data_name]:
            # Metadata exists, potentially update encoder
            metadata = self.metadata[data_name][label_field]
            self._extended_fields.add((data_name, label_field))
            if not metadata.is_numerical and metadata.encoder:
                metadata.encoder.update(field_data)
        else:
            # First time seeing this field, analyze and create metadata
            key = (data_name, label_field)
            metadata = (
                self._analyze_donor_of_empty_primary(field_data, self._empty_input_dtypes[key])
                if key in self._empty_input_dtypes
                else self._analyze_input(field_data)
            )
            self._share_codes(label_field, metadata, field_data)
            self.metadata[data_name][label_field] = metadata
            first_seen = True

        # Encode data using the (potentially updated) metadata/encoder
        return self._encode_data(field_data, metadata, from_donor=not first_seen)

    def _share_codes(self, label_field: str, metadata: LabelMetadata, field_data: Any) -> None:
        """Give all targets one code table per label field: with frame binding, a donor row encoded for the canonical
        target is also restored by its aliases.
        """
        for fields in self.metadata.values():
            sibling = fields.get(label_field)
            if sibling is not None and sibling.is_numerical == metadata.is_numerical:
                metadata.other_labels = sibling.other_labels
                if sibling.encoder is not None:
                    metadata.encoder = sibling.encoder.update(field_data)
                return

    def restore_field(self, data_name: str, label_field: str, encoded_data: np.ndarray) -> Any:
        """Restore a label field from encoded array to its original format and type using stored
        metadata and encoder. Inverse of process_field.
        """
        # A target given no rows has no metadata of its own; rows that donors add to it use a sibling's codes.
        metadata = self.metadata[data_name].get(label_field) or next(
            fields[label_field] for fields in self.metadata.values() if label_field in fields
        )
        if metadata.other_labels and (restored := self._restore_other_labels(encoded_data, metadata)) is not None:
            return restored
        decoded_data = self._decode_data(encoded_data, metadata)
        # A table of exact labels already holds the original objects. Only sequences set element_type.
        if metadata.is_numerical and metadata.element_type is not None:
            return _restore_numbers(decoded_data, metadata.element_type)
        return self._restore_type(decoded_data, metadata)

    def _analyze_donor_of_empty_primary(self, field_data: Any, primary_dtype: np.dtype | None) -> LabelMetadata:
        """Describe a field that the primary input left without rows: the primary container and dtype (None for a
        list), with the encoding that the donor labels need.
        """
        if primary_dtype is None:
            if isinstance(field_data, np.ndarray):
                field_data = _array_labels(field_data)
            return self._analyze_input(field_data)
        return self._analyze_input(field_data, primary_dtype)

    def _analyze_input(self, field_data: Any, primary_dtype: np.dtype | None = None) -> LabelMetadata:
        """Analyze input label data and create LabelMetadata (input_type, is_numerical, dtype,
        optional LabelEncoder). Used when processing a field.

        `primary_dtype` is the dtype of an empty primary array whose donor labels `field_data` holds.
        """
        input_type = type(field_data)
        dtype = field_data.dtype if isinstance(field_data, np.ndarray) else None

        element_type = None
        element_types = None

        # Determine if input is numerical. Handle empty case explicitly.
        if isinstance(field_data, np.ndarray) and field_data.size > 0:
            is_numerical = np.issubdtype(field_data.dtype, np.number)
        elif isinstance(field_data, Sequence) and not isinstance(field_data, str) and field_data:
            # A float32 column keeps values only, so it serves sequences of one plain number type. Other sequences,
            # such as ints mixed with floats or IntEnum members, keep their own objects in the encoder table.
            element_types = set(map(type, field_data))
            is_numerical = len(element_types) == 1 and element_types <= _COLUMN_NUMBER_TYPES
            if is_numerical:
                element_type = _RESTORED_ELEMENT_TYPES.get(next(iter(element_types)).__name__)
        elif isinstance(field_data, (int, float)):
            is_numerical = True  # Handle single numeric item
        else:
            # Default to non-numerical for empty sequences, single strings, or other types
            is_numerical = False

        if primary_dtype is not None:
            input_type, dtype, element_type = np.ndarray, primary_dtype, None
            is_numerical = is_numerical and np.issubdtype(primary_dtype, np.number)

        # Annotation columns are float32, so values it cannot hold travel as indices into an encoder table.
        if is_numerical and has_values_beyond_float32(field_data):
            is_numerical = False

        metadata = LabelMetadata(
            input_type=input_type,
            is_numerical=is_numerical,
            dtype=dtype,
            element_type=element_type,
        )

        if not is_numerical:
            # A categorical field keeps one index space even when another source contains only numbers.
            metadata.encoder = LabelEncoder().fit([])
            metadata.encoder.update(field_data, types=element_types)

        return metadata

    def _encode_data(
        self,
        field_data: Any,
        metadata: LabelMetadata,
        *,
        from_donor: bool = False,
    ) -> np.ndarray:
        """Encode field data for processing: numeric to float32, categorical labels and numbers that float32 cannot hold
        via LabelEncoder. Returns ndarray. Used before applying transforms.
        """
        if metadata.is_numerical:
            if from_donor and (
                has_values_beyond_float32(field_data) or np.asarray(field_data).dtype.kind not in "biuf"
            ):
                labels = field_data.reshape(-1).tolist() if isinstance(field_data, np.ndarray) else field_data
                return np.array(metadata.column_values(labels, register=True), dtype=np.float32).reshape(-1, 1)
            # For numerical values, convert to float32 for processing
            if isinstance(field_data, np.ndarray):
                return field_data.reshape(-1, 1).astype(np.float32)
            return np.array(field_data, dtype=np.float32).reshape(-1, 1)

        # For non-numerical values, use LabelEncoder
        if metadata.encoder is None:
            raise ValueError("Encoder not initialized for non-numerical data")
        return metadata.encoder.transform(field_data).reshape(-1, 1)

    @staticmethod
    def _restore_other_labels(encoded_data: np.ndarray, metadata: LabelMetadata) -> list[Any] | np.ndarray | None:
        """Restore a numeric column that has reserved codes among its rows; None when no such row is left."""
        others = {float(_other_label_code(index)): label for index, label in enumerate(metadata.other_labels)}
        values = encoded_data.tolist()
        if others.keys().isdisjoint(values):
            return None
        element_type = metadata.element_type
        if metadata.dtype is not None and metadata.dtype.kind in "iu":
            element_type = int
        labels = [
            others[value]
            if value in others
            else value
            if element_type is None
            else _restore_number(value, element_type)
            for value in values
        ]
        return labels if metadata.dtype is None else restore_label_array(np.array(labels, dtype=object), metadata.dtype)

    def _decode_data(self, encoded_data: np.ndarray, metadata: LabelMetadata) -> np.ndarray:
        """Decode encoded array back to labels using metadata (dtype or encoder inverse_transform).
        Returns ndarray. Used when restoring fields.
        """
        if metadata.is_numerical:
            if metadata.dtype is None:
                return encoded_data.flatten()  # Flatten for list conversion
            # A float32 column converts to float32 and wider floats without loss.
            if metadata.dtype.kind not in "iu" and metadata.dtype.itemsize >= 4:
                return encoded_data.astype(metadata.dtype)
            with np.errstate(invalid="ignore", over="ignore"):
                converted = encoded_data.astype(metadata.dtype)
                kept = converted == encoded_data
                if metadata.dtype.kind == "f":
                    # float16 keeps its own precision for fractions in its range.
                    kept |= np.isnan(encoded_data) | (np.isfinite(converted) & (encoded_data % 1 != 0))
            # A donor or label_mapping number that an integer or float16 dtype cannot hold widens the array.
            return converted if kept.all() else encoded_data.astype(np.float64)

        if metadata.encoder is None:
            raise ValueError("Encoder not found for non-numerical data")

        decoded = metadata.encoder.inverse_transform(encoded_data.astype(int))
        return decoded.reshape(-1)  # Ensure 1D array

    def _restore_type(self, decoded_data: np.ndarray, metadata: LabelMetadata) -> Any:
        """Restore the label container without truncating categorical values."""
        if isinstance(metadata.input_type, type) and issubclass(metadata.input_type, (list, Sequence)):
            return decoded_data.tolist()

        if isinstance(metadata.input_type, type) and issubclass(metadata.input_type, np.ndarray):
            # _decode_data has already given a numeric column its dtype.
            if metadata.is_numerical or metadata.dtype is None:
                return decoded_data
            return restore_label_array(decoded_data, metadata.dtype)

        return decoded_data.tolist()

    def handle_empty_data(self, data_name: str, label_field: str) -> list[Any] | np.ndarray:
        """Return a label field without rows: an empty array of the input dtype for array input, else an empty list."""
        key = (data_name, label_field)
        if key in self._empty_input_dtypes:
            dtype = self._empty_input_dtypes[key]
        else:
            metadata = self.metadata.get(data_name, {}).get(label_field)
            dtype = None if metadata is None else metadata.dtype
        return [] if dtype is None else np.empty(0, dtype)

    def get_replay_state(self) -> LabelReplayState:
        """Snapshot label interpretation without retaining live processors or encoders."""
        return {
            data_name: {
                label_field: {
                    "is_numerical": metadata.is_numerical,
                    "is_array": issubclass(metadata.input_type, np.ndarray),
                    "dtype": None if metadata.dtype is None else metadata.dtype.str,
                    "element_type": None if metadata.element_type is None else metadata.element_type.__name__,
                    "labels": None if metadata.encoder is None else list(metadata.encoder.inverse_classes_.values()),
                    "other_labels": list(metadata.other_labels),
                }
                for label_field, metadata in fields.items()
            }
            for data_name, fields in self.metadata.items()
        }

    def get_replay_changes(self, initial: LabelReplayState) -> LabelReplayState:
        """Return the encoding of the fields that gained rows or changed interpretation after preprocessing."""
        changed: LabelReplayState = {}
        for data_name, fields in self.get_replay_state().items():
            for label_field, metadata in fields.items():
                extended = (data_name, label_field) in self._extended_fields
                if extended or metadata != initial.get(data_name, {}).get(label_field):
                    changed.setdefault(data_name, {})[label_field] = metadata
        return changed

    def restore_replay_field(
        self,
        data_name: str,
        label_field: str,
        saved: LabelReplayMetadata,
        column: np.ndarray | None,
    ) -> None:
        """Switch a field to its recorded encoding and encode this call's primary labels into it. Recorded donor rows
        keep their column values, and so their labels.

        Args:
            data_name (str): Name of the annotation target.
            label_field (str): Name of the label field.
            saved (LabelReplayMetadata): Encoding at the end of the recorded call.
            column (np.ndarray | None): This call's encoded primary labels, rewritten in place; None without rows.

        """
        current = self.metadata[data_name].get(label_field)
        labels: list[Any] = []
        if column is not None:
            restored = self.restore_field(data_name, label_field, column)
            labels = restored.tolist() if isinstance(restored, np.ndarray) else restored
        metadata = self._replay_metadata((data_name, label_field), current, saved)
        self.metadata[data_name][label_field] = metadata
        if column is None:
            return
        if metadata.encoder is None:
            column[:] = metadata.column_values(labels, register=True)
        else:
            metadata.encoder.update(labels)
            column[:] = metadata.encoder.transform(labels)

    def _replay_metadata(
        self,
        key: tuple[str, str],
        current: LabelMetadata | None,
        saved: LabelReplayMetadata,
    ) -> LabelMetadata:
        """Combine the recorded encoding with the container of this call's primary labels."""
        element_type = _RESTORED_ELEMENT_TYPES.get(saved["element_type"])
        recorded_dtype = None if saved["dtype"] is None else np.dtype(saved["dtype"])
        if current is not None:
            input_type, dtype = current.input_type, current.dtype
            if current.is_numerical:
                element_type = current.element_type
        elif key in self._empty_input_dtypes:
            dtype = self._empty_input_dtypes[key]
            input_type = list if dtype is None else np.ndarray
        else:
            input_type, dtype = np.ndarray if saved["is_array"] else list, recorded_dtype
        # Recorded donor numbers keep a number type when this call's labels are not numbers.
        if saved["is_numerical"] and dtype is not None and dtype.kind not in "biuf":
            if recorded_dtype is not None and recorded_dtype.kind in "biuf":
                dtype = recorded_dtype
            else:
                dtype = np.dtype(np.float64 if element_type is None else element_type)
        # Only a list restores its numbers to an element type; an array has its dtype.
        if dtype is not None:
            element_type = None
        encoder = None if saved["labels"] is None else LabelEncoder.from_labels(saved["labels"])
        return LabelMetadata(
            input_type=input_type,
            is_numerical=saved["is_numerical"],
            dtype=dtype,
            encoder=encoder,
            element_type=element_type,
            other_labels=list(saved["other_labels"]),
            maps_other_labels=saved["is_numerical"] and current is not None and not current.is_numerical,
        )

    def get_encoder(self, data_name: str, label_field: str) -> LabelEncoder | None:
        """Return the fitted LabelEncoder for the given data name and label field, or None if not
        processed yet. Use to inspect encodings.
        """
        if data_name in self.metadata and label_field in self.metadata[data_name]:
            encoder = self.metadata[data_name][label_field].encoder
            if isinstance(encoder, LabelEncoder):
                return encoder
        return None
