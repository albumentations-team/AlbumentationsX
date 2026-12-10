"""Module for serialization and deserialization of Albumentations transforms.

This module provides functionality to serialize transforms to JSON or YAML format and
deserialize them back. It implements the Serializable interface that allows transforms
to be converted to and from dictionaries, which can then be saved to disk or transmitted
over a network. This is particularly useful for saving augmentation pipelines and
restoring them later with the exact same configuration.
"""

import base64
import copy
import importlib.util
import json
import warnings
from abc import ABC, ABCMeta, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np

try:
    import yaml

    yaml_available = True
except ImportError:
    yaml_available = False


from albumentations._version import __version__

__all__ = ["from_dict", "load", "save", "to_dict"]


SERIALIZABLE_REGISTRY: dict[str, "SerializableMeta"] = {}
NON_SERIALIZABLE_REGISTRY: dict[str, "SerializableMeta"] = {}

_MAPPING_TYPE_KEY = "__albumentations_serialized_type__"
_MAPPING_ITEMS_KEY = "items"
_MAPPING_TYPE_VALUE = "mapping"
_MAPPING_VERSION_KEY = "__albumentations_serialized_mapping_version__"
_MAPPING_VERSION = 1
_MAPPING_KEY_ESCAPE_PREFIX = "__albumentations_escaped_mapping_key__"
_ESCAPED_MAPPING_TYPE_KEY = _MAPPING_KEY_ESCAPE_PREFIX + _MAPPING_TYPE_KEY
_REPLAY_TYPE_KEY = "__replay_type__"
_JSON_SCALAR_TYPES = frozenset({bool, float, int, str, type(None)})


def shorten_class_name(class_fullname: str) -> str:
    # Split the class_fullname once at the last '.' to separate the class name
    split_index = class_fullname.rfind(".")

    # If there's no '.' or the top module is not 'albumentations', return the full name
    if split_index == -1 or not class_fullname.startswith("albumentations."):
        return class_fullname

    return class_fullname[split_index + 1 :]


class SerializableMeta(ABCMeta):
    """Metaclass that registers transform classes for lookup by full name during deserialization.
    Uses SERIALIZABLE_REGISTRY / NON_SERIALIZABLE_REGISTRY.
    """

    def __new__(cls, name: str, bases: tuple[type, ...], *args: Any, **kwargs: Any) -> "SerializableMeta":
        cls_obj = super().__new__(cls, name, bases, *args, **kwargs)
        if name != "Serializable" and ABC not in bases:
            if cls_obj.is_serializable():
                SERIALIZABLE_REGISTRY[cls_obj.get_class_fullname()] = cls_obj
            else:
                NON_SERIALIZABLE_REGISTRY[cls_obj.get_class_fullname()] = cls_obj
        return cls_obj

    @classmethod
    def is_serializable(cls) -> bool:
        """Return whether the class is registered for serialization. Subclasses override to True;
        default is False. Check this when saving or loading pipelines.

        Returns:
            bool: False by default. Subclasses override this to return True if they
                support serialization.

        """
        return False

    @classmethod
    def get_class_fullname(cls) -> str:
        """Return shortest full class name used in serialization registry (e.g.
        module.ClassName or alias). Uniquely identifies the class.

        Returns:
            str: The shortened class name that uniquely identifies this class
                in the serialization registry.

        """
        return get_shortest_class_fullname(cls)


class Serializable(metaclass=SerializableMeta):
    @classmethod
    @abstractmethod
    def is_serializable(cls) -> bool:
        """Return True if the class supports serialization (used for registry). Subclasses must
        implement this method. Check when saving or loading pipelines.

        Subclasses must implement this method to indicate whether they support
        serialization. Classes that return True will be registered in SERIALIZABLE_REGISTRY.

        Returns:
            bool: True if the class supports serialization, False otherwise.

        Raises:
            NotImplementedError: This is an abstract method that must be implemented
                by subclasses.

        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_class_fullname(cls) -> str:
        """Return unique class name for serialization (e.g. module.ClassName). Required when
        saving or loading pipelines. Subclasses must implement.

        This method returns a unique identifier for the class that is used when
        serializing and deserializing. The name must be unique across all
        serializable classes.

        Returns:
            str: The full class name (typically module.ClassName format).

        Raises:
            NotImplementedError: This is an abstract method that must be implemented
                by subclasses.

        """
        raise NotImplementedError

    @abstractmethod
    def to_dict_private(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_dict(self, on_not_implemented_error: str = "raise") -> dict[str, Any]:
        """Convert this transform to a serializable dict (dict, list, str, int, float).
        Use on_not_implemented_error to raise or warn.

        Args:
            self (Serializable): A transform that should be serialized. If the transform doesn't implement the `to_dict`
                method and `on_not_implemented_error` equals to 'raise' then `NotImplementedError` is raised.
                If `on_not_implemented_error` equals to 'warn' then `NotImplementedError` will be ignored
                but no transform parameters will be serialized.
            on_not_implemented_error (str): `raise` or `warn`.

        """
        if on_not_implemented_error not in {"raise", "warn"}:
            msg = f"Unknown on_not_implemented_error value: {on_not_implemented_error}. Supported values are: 'raise' "
            "and 'warn'"
            raise ValueError(msg)
        try:
            transform_dict = self.to_dict_private()
        except NotImplementedError:
            if on_not_implemented_error == "raise":
                raise

            transform_dict = {}
            warnings.warn(
                f"Got NotImplementedError while trying to serialize {self}. Object arguments are not preserved. "
                f"The transform class '{self.__class__.__name__}' needs to implement 'to_dict_private' or inherit from "
                f"BasicTransform to be properly serialized.",
                stacklevel=2,
            )
        return {"__version__": __version__, "transform": serialize_enum(transform_dict)}


def to_dict(transform: Serializable, on_not_implemented_error: str = "raise") -> dict[str, Any]:
    """Convert a transform to a serializable dict of standard Python types.
    Delegates to transform.to_dict; on_not_implemented_error: raise or warn.

    Args:
        transform (Serializable): A transform that should be serialized. If the transform doesn't implement
            the `to_dict` method and `on_not_implemented_error` equals to 'raise' then `NotImplementedError` is raised.
            If `on_not_implemented_error` equals to 'warn' then `NotImplementedError` will be ignored
            but no transform parameters will be serialized.
        on_not_implemented_error (str): `raise` or `warn`.

    """
    return transform.to_dict(on_not_implemented_error)


def require_serialized_fields(payload: Any, name: str, *fields: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(payload).__name__}")
    missing = [field for field in fields if field not in payload]
    if missing:
        raise ValueError(
            f"{name} is missing required fields {missing!r}. Use a complete serialized pipeline or replay.",
        )


def resolve_serialized_class(name: Any, payload: str) -> SerializableMeta:
    if not isinstance(name, str):
        raise TypeError(f"{payload}.__class_fullname__ must be a string, got {type(name).__name__}")
    cls = SERIALIZABLE_REGISTRY.get(shorten_class_name(name))
    if cls is None:
        raise ValueError(
            f"{payload} references unknown transform {name!r}. "
            "Import the custom transform or use a compatible version.",
        )
    return cls


def instantiate_nonserializable(
    transform: Mapping[str, Any],
    nonserializable: dict[str, Any] | None = None,
) -> Serializable | None:
    name = transform.get("__class_fullname__")
    if isinstance(name, str) and shorten_class_name(name) in NON_SERIALIZABLE_REGISTRY:
        require_serialized_fields(transform, "non-serializable transform", "__name__")
        name = transform["__name__"]
        if not isinstance(name, str):
            raise TypeError(f"non-serializable transform __name__ must be a string, got {type(name).__name__}")
        result_transform = None if nonserializable is None else nonserializable.get(name)
        if result_transform is None:
            raise ValueError(f"Pass the non-serializable transform {name!r} in the nonserializable mapping.")
        if not isinstance(result_transform, Serializable):
            raise TypeError(
                f"nonserializable[{name!r}] must be a transform, got {type(result_transform).__name__}",
            )
        return result_transform
    return None


def from_dict(
    transform_dict: dict[str, Any],
    nonserializable: dict[str, Any] | None = None,
) -> Serializable:
    """Restore a transform (or pipeline) from a serialized dict. Pass nonserializable
    for Lambda/custom transforms keyed by name.

    Args:
        transform_dict (dict[str, Any]): Serialized transform pipeline.
        nonserializable (dict[str, Any] | None): Optional dict of non-serializable transforms keyed by name.

    """
    require_serialized_fields(transform_dict, "transform_dict", "transform")
    transform_dict = deserialize_mapping_keys(transform_dict)
    register_additional_transforms()
    transform = transform_dict["transform"]
    require_serialized_fields(transform, "transform_dict.transform", "__class_fullname__")
    lmbd = instantiate_nonserializable(transform, nonserializable)
    if lmbd is not None:
        return lmbd
    name = transform["__class_fullname__"]
    args = {k: v for k, v in transform.items() if k != "__class_fullname__"}

    cls = resolve_serialized_class(name, "transform_dict.transform")

    # Handle nested transforms
    if "transforms" in args:
        if not isinstance(args["transforms"], (list, tuple)):
            raise TypeError("transform_dict.transform.transforms must be a list or tuple of serialized transforms")
        args["transforms"] = [from_dict({"transform": t}, nonserializable=nonserializable) for t in args["transforms"]]

    return cls(**args)


def check_data_format(data_format: Literal["json", "yaml"]) -> None:
    if data_format not in {"json", "yaml"}:
        raise ValueError(f"Unknown data_format {data_format}. Supported formats are: 'json' and 'yaml'")


def serialize_enum(obj: Any) -> Any:
    """Convert a portable pipeline value into JSON/YAML-safe data while retaining non-string mapping key types that
    transport formats would otherwise coerce.

    JSON only permits string mapping keys. Canonical pipeline payloads encode a mapping
    with another key type as an ordered list of key-value pairs, so class-label mappings
    survive both JSON and YAML transport without relying on format-specific coercion.
    """
    if isinstance(obj, Mapping):
        serialized_items = [(serialize_enum(key), serialize_enum(value)) for key, value in obj.items()]
        if all(isinstance(key, str) for key in obj):
            serialized_mapping = {_escape_mapping_key(key): value for key, value in serialized_items}
            if _is_encoded_mapping(serialized_mapping):
                serialized_mapping[_ESCAPED_MAPPING_TYPE_KEY] = serialized_mapping.pop(_MAPPING_TYPE_KEY)
            return serialized_mapping
        return {
            _MAPPING_TYPE_KEY: _MAPPING_TYPE_VALUE,
            _MAPPING_ITEMS_KEY: serialized_items,
            _MAPPING_VERSION_KEY: _MAPPING_VERSION,
        }
    if isinstance(obj, Sequence) and not isinstance(obj, str):  # exclude strings since they're also sequences
        return [serialize_enum(v) for v in obj]
    return obj.value if isinstance(obj, Enum) else obj


def deserialize_mapping_keys(obj: Any) -> Any:
    """Restore mapping keys from canonical portable data before construction, recovering policy key types while
    recursively preserving normal mapping values.

    """
    if isinstance(obj, Mapping):
        if _is_encoded_mapping(obj):
            return {
                _restore_mapping_key(deserialize_mapping_keys(key)): deserialize_mapping_keys(value)
                for key, value in obj[_MAPPING_ITEMS_KEY]
            }
        if _is_escaped_encoded_mapping(obj):
            return {
                _MAPPING_TYPE_KEY: deserialize_mapping_keys(obj[_ESCAPED_MAPPING_TYPE_KEY]),
                _MAPPING_ITEMS_KEY: deserialize_mapping_keys(obj[_MAPPING_ITEMS_KEY]),
                _MAPPING_VERSION_KEY: deserialize_mapping_keys(obj[_MAPPING_VERSION_KEY]),
            }
        return {_unescape_mapping_key(key): deserialize_mapping_keys(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [deserialize_mapping_keys(value) for value in obj]
    return obj


def encode_replay_value(value: Any, copy_other: Callable[[Any], Any] = copy.deepcopy) -> Any:
    """Copy a replay value, spelling out what JSON cannot hold: NumPy arrays and scalars with their dtype and shape,
    bytes, and non-string mapping keys. Anything else goes through `copy_other`, so recording never raises.
    """
    if type(value) in _JSON_SCALAR_TYPES:
        return value
    if isinstance(value, dict):
        return _encode_replay_dict(value, copy_other)
    if isinstance(value, list) or type(value) is tuple:
        encoded = [encode_replay_value(item, copy_other) for item in value]
        return tuple(encoded) if type(value) is tuple else encoded
    if isinstance(value, (np.ndarray, np.generic)):
        array = np.asarray(value)
        if not array.dtype.hasobject and array.dtype.names is None:
            return {
                _REPLAY_TYPE_KEY: "ndarray" if isinstance(value, np.ndarray) else "scalar",
                "dtype": array.dtype.str,
                "shape": list(array.shape),
                "data": base64.b64encode(array.tobytes()).decode("ascii"),
            }
    if type(value) is bytes:
        return {_REPLAY_TYPE_KEY: "bytes", "data": base64.b64encode(value).decode("ascii")}
    return copy_other(value)


def _encode_replay_dict(value: dict[Any, Any], copy_other: Callable[[Any], Any]) -> dict[Any, Any]:
    items = {key: encode_replay_value(item, copy_other) for key, item in value.items()}
    if _REPLAY_TYPE_KEY not in value and all(isinstance(key, str) for key in value):
        return items
    pairs = [[encode_replay_value(key, copy_other), item] for key, item in items.items()]
    return {_REPLAY_TYPE_KEY: "mapping", "items": pairs}


def decode_replay_value(value: Any, copy_other: Callable[[Any], Any] = copy.deepcopy) -> Any:
    """Return a fresh copy of a recorded replay value with the NumPy values and mapping keys that
    `encode_replay_value` spelled out restored. Values that were never encoded are copied through `copy_other`.
    """
    if type(value) in _JSON_SCALAR_TYPES:
        return value
    if isinstance(value, dict):
        return _decode_replay_dict(value, copy_other)
    if isinstance(value, list) or type(value) is tuple:
        decoded = [decode_replay_value(item, copy_other) for item in value]
        return tuple(decoded) if type(value) is tuple else decoded
    return copy_other(value)


def _decode_replay_dict(value: dict[Any, Any], copy_other: Callable[[Any], Any]) -> Any:
    kind = value.get(_REPLAY_TYPE_KEY)
    if kind is None:
        return {key: decode_replay_value(item, copy_other) for key, item in value.items()}
    if kind == "mapping":
        return {
            as_hashable(decode_replay_value(key, copy_other)): decode_replay_value(item, copy_other)
            for key, item in value["items"]
        }
    if kind == "bytes":
        return base64.b64decode(value["data"])
    dtype = np.dtype(value["dtype"])
    if dtype.itemsize:
        array = np.frombuffer(bytearray(base64.b64decode(value["data"])), dtype=dtype).reshape(value["shape"])
    else:  # np.frombuffer cannot size items of zero bytes
        array = np.zeros(value["shape"], dtype)
    return array if kind == "ndarray" else array[()]


def as_hashable(value: Any) -> Any:
    """Turn the lists that JSON makes of tuples back into tuples, for values that must be hashable."""
    return tuple(as_hashable(item) for item in value) if isinstance(value, list) else value


def _is_encoded_mapping(mapping: Mapping[str, Any]) -> bool:
    return (
        set(mapping) == {_MAPPING_TYPE_KEY, _MAPPING_ITEMS_KEY, _MAPPING_VERSION_KEY}
        and mapping[_MAPPING_TYPE_KEY] == _MAPPING_TYPE_VALUE
        and mapping[_MAPPING_VERSION_KEY] == _MAPPING_VERSION
    )


def _is_escaped_encoded_mapping(mapping: Mapping[str, Any]) -> bool:
    return (
        set(mapping) == {_ESCAPED_MAPPING_TYPE_KEY, _MAPPING_ITEMS_KEY, _MAPPING_VERSION_KEY}
        and mapping[_ESCAPED_MAPPING_TYPE_KEY] == _MAPPING_TYPE_VALUE
        and mapping[_MAPPING_VERSION_KEY] == _MAPPING_VERSION
    )


def _escape_mapping_key(key: str) -> str:
    return _MAPPING_KEY_ESCAPE_PREFIX + key if key.startswith(_MAPPING_KEY_ESCAPE_PREFIX) else key


def _unescape_mapping_key(key: Any) -> Any:
    escaped_prefix = _MAPPING_KEY_ESCAPE_PREFIX + _MAPPING_KEY_ESCAPE_PREFIX
    if isinstance(key, str) and key.startswith(escaped_prefix):
        return key.removeprefix(_MAPPING_KEY_ESCAPE_PREFIX)
    return key


def _restore_mapping_key(key: Any) -> Any:
    """Restore decoded compound mapping keys to hashable canonical values while preserving scalar labels, allowing
    policy dictionaries to retain key identity.

    """
    if isinstance(key, list):
        return tuple(_restore_mapping_key(value) for value in key)
    if isinstance(key, dict):
        return frozenset((nested_key, _restore_mapping_key(value)) for nested_key, value in key.items())
    return key


def save(
    transform: Serializable,
    filepath_or_buffer: str | Path | TextIO,
    data_format: Literal["json", "yaml"] = "json",
    on_not_implemented_error: Literal["raise", "warn"] = "raise",
) -> None:
    """Serialize a transform pipeline to a file or file-like object in JSON or YAML.
    Use on_not_implemented_error to raise or warn if a transform lacks to_dict.

    Args:
        transform (Serializable): The transform pipeline to serialize.
        filepath_or_buffer (str | Path | TextIO): The file path or file-like object to write the serialized
            data to. String is interpreted as a path; file-like object is written to directly.
        data_format (Literal['json', 'yaml']): The format to serialize the data in. Defaults to 'json'.
        on_not_implemented_error (Literal['raise', 'warn']): If a transform does not implement to_dict:
            'raise' raises NotImplementedError; 'warn' ignores and omits transform arguments. Defaults to 'raise'.

    Raises:
        ValueError: If `data_format` is 'yaml' but PyYAML is not installed.

    """
    check_data_format(data_format)
    transform_dict = transform.to_dict(on_not_implemented_error=on_not_implemented_error)

    # Determine whether to write to a file or a file-like object
    if isinstance(filepath_or_buffer, (str, Path)):  # It's a filepath
        with Path(filepath_or_buffer).open("w") as f:
            if data_format == "yaml":
                if not yaml_available:
                    msg = "You need to install PyYAML to save a pipeline in YAML format"
                    raise ValueError(msg)
                yaml.safe_dump(transform_dict, f, default_flow_style=False)
            elif data_format == "json":
                json.dump(transform_dict, f)
    elif data_format == "yaml":
        if not yaml_available:
            msg = "You need to install PyYAML to save a pipeline in YAML format"
            raise ValueError(msg)
        yaml.safe_dump(transform_dict, filepath_or_buffer, default_flow_style=False)
    elif data_format == "json":
        json.dump(transform_dict, filepath_or_buffer, indent=2)


def load(
    filepath_or_buffer: str | Path | TextIO,
    data_format: Literal["json", "yaml"] = "json",
    nonserializable: dict[str, Any] | None = None,
) -> object:
    """Load a serialized transform pipeline from file or file-like object (JSON or YAML).
    Pass nonserializable for Lambda/custom.

    Args:
        filepath_or_buffer (str | Path | TextIO): The file path or file-like object to read the serialized
            data from. String is interpreted as a path; file-like object is read from directly.
        data_format (Literal['json', 'yaml']): The format of the serialized data.
            Defaults to 'json'.
        nonserializable (dict[str, Any] | None): A dictionary that contains non-serializable transforms.
            This dictionary is required when restoring a pipeline that contains non-serializable transforms.
            Keys in the dictionary should be named the same as the `name` arguments in respective transforms
            from the serialized pipeline. Defaults to None.

    Returns:
        object: The deserialized transform pipeline.

    Raises:
        ValueError: If `data_format` is 'yaml' but PyYAML is not installed.

    """
    check_data_format(data_format)

    if isinstance(filepath_or_buffer, (str, Path)):  # Assume it's a filepath
        with Path(filepath_or_buffer).open() as f:
            if data_format == "json":
                transform_dict = json.load(f)
            else:
                if not yaml_available:
                    msg = "You need to install PyYAML to load a pipeline in yaml format"
                    raise ValueError(msg)
                transform_dict = yaml.safe_load(f)
    elif data_format == "json":
        transform_dict = json.load(filepath_or_buffer)
    else:
        if not yaml_available:
            msg = "You need to install PyYAML to load a pipeline in yaml format"
            raise ValueError(msg)
        transform_dict = yaml.safe_load(filepath_or_buffer)

    return from_dict(transform_dict, nonserializable=nonserializable)


def register_additional_transforms() -> None:
    """Register transforms that are not imported directly into the `albumentations` module by checking
    the availability of optional dependencies.
    """
    if importlib.util.find_spec("torch") is not None:
        try:
            import albumentations.pytorch

            # Use a dummy operation to acknowledge the use of the imported module and avoid linting errors.
            _ = albumentations.pytorch.ToTensorV2
        except ImportError:
            pass


def get_shortest_class_fullname(cls: type[Any]) -> str:
    """Return the shortest full class name for a class (e.g. module.ClassName or alias).
    Used for serialization registry lookup.

    Args:
        cls (type[Any]): Class (e.g. a transform or Compose subclass).

    Returns:
        str: Shortened full class name.

    """
    class_fullname = f"{cls.__module__}.{cls.__name__}"
    return shorten_class_name(class_fullname)
