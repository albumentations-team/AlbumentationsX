"""Module for composing multiple transforms into augmentation pipelines.
This module provides classes for combining multiple transformations into cohesive
augmentation pipelines. It includes various composition strategies such as sequential
application, random selection, and conditional application of transforms. These
composition classes handle the coordination between different transforms, ensuring
proper data flow and maintaining consistent behavior across the augmentation pipeline.
"""

import contextlib
import copy
import inspect
import itertools
import types
import warnings
from collections import defaultdict
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from time import perf_counter_ns
from typing import Any, Protocol, Union, cast

import cv2
import numpy as np
import torch
from albucore.tensor_bridge import tensor_to_numpy_storage
from numpy.typing import NDArray
from pydantic import PydanticSchemaGenerationError, PydanticUserError, TypeAdapter, ValidationError

from .analytics.collectors import collect_pipeline_info, get_environment_info

# Telemetry imports
from .analytics.settings import settings
from .analytics.telemetry import get_telemetry_client
from .bbox_utils import BboxParams, BboxProcessor
from .binding import FrameBinding, RowIds
from .hub_mixin import HubMixin
from .invocation import (
    ChannelRestorationState,
    ComposeInvocationState,
    InvocationContext,
    InvocationRngOwner,
    ObservationKey,
    _LambdaCallbackScope,
    bind_invocation,
    bind_lambda_call,
    clear_completed_observation,
    get_current_invocation,
    helper_scope,
    lambda_callback_scope,
    register_returned_helpers,
    unbind_invocation,
    wrap_observer,
)
from .keypoints_utils import KeypointParams, KeypointsProcessor
from .label_manager import LabelReplayState, restore_label_array
from .serialization import (
    Serializable,
    decode_replay_value,
    encode_replay_value,
    get_shortest_class_fullname,
    instantiate_nonserializable,
    register_additional_transforms,
    require_serialized_fields,
    resolve_serialized_class,
)
from .tensor import (
    TENSOR_ANNOTATION_TARGETS,
    TENSOR_CHANNEL_AXIS,
    TENSOR_TARGETS,
    numpy_to_tensor_annotation,
    numpy_to_tensor_spatial,
    tensor_to_numpy_spatial,
    validate_tensor_input,
    validate_tensor_metadata_input,
    validate_vector_field_input,
)
from .tracing import TraceOptions, TraceResult, _ExecutionTrace
from .transforms_interface import BasicTransform, DualTransform, _check_target_conflicts
from .type_definitions import (
    VECTOR_FIELD_TARGET_INFO_BY_NAME,
    VECTOR_FIELD_TARGET_NAMES,
    Targets,
)
from .utils import DataProcessor, coordinate_dtype, format_args, get_shape, split_channels

__all__ = [
    "BaseCompose",
    "BboxParams",
    "Compose",
    "ComposeTransformNotFoundError",
    "KeypointParams",
    "OneOf",
    "OneOrOther",
    "RandomOrder",
    "ReplayCompose",
    "SelectiveChannelTransform",
    "Sequential",
    "SomeOf",
]

NUM_ONEOF_TRANSFORMS = 2

_TRACE_NODE_KIND_COMPOSITION = "composition"
_TRACE_NODE_KIND_LEAF = "leaf"
_TRACE_STATUS_APPLIED = "applied"
_TRACE_STATUS_SKIPPED_PROBABILITY = "skipped_probability"
_TRACE_STATUS_SKIPPED_REPLAY = "skipped_replay"
_TRACE_STATUS_SKIPPED_SELECTION = "skipped_selection"
_TRACE_STATUS_SKIPPED_UNSUPPORTED_TARGET = "skipped_unsupported_target"

_REPLAY_PARAM_ANNOTATIONS_CACHE: dict[type, dict[str, Any]] = {}


@dataclass(frozen=True, slots=True)
class _TensorBoundaryState:
    """Keep top-level Tensor routing and annotation restoration local to one Compose invocation."""

    has_tensor_inputs: bool = False
    annotation_targets: tuple[tuple[str, str], ...] = ()
    needs_numpy_channel_axis: bool = False


_EMPTY_TENSOR_BOUNDARY_STATE = _TensorBoundaryState()
_NUMPY_CHANNEL_AXIS_BOUNDARY_STATE = _TensorBoundaryState(needs_numpy_channel_axis=True)


def _normalize_semantic_mask_label(label: Any, label_kind: str) -> int:
    if isinstance(label, str):
        try:
            normalized_label = int(label)
        except ValueError as exc:
            raise TypeError(f"semantic mask {label_kind} labels must be integers") from exc
        if label == str(normalized_label):
            return normalized_label
    elif isinstance(label, (int, np.integer)) and not isinstance(label, (bool, np.bool_)):
        return int(label)
    raise TypeError(f"semantic mask {label_kind} labels must be integers")


def _normalize_semantic_mask_label_mappings(mappings: Any) -> dict[str, dict[int, int]] | None:
    """Normalize integer semantic-mask label keys after JSON transport and reject invalid, ambiguous,
    or duplicate mappings before use.
    """
    if mappings is None:
        return None
    if not isinstance(mappings, dict):
        raise TypeError("semantic_mask_label_mappings must be a dictionary")

    normalized: dict[str, dict[int, int]] = {}
    for transform_name, mapping in mappings.items():
        if not isinstance(transform_name, str):
            raise TypeError("semantic_mask_label_mappings transform names must be strings")
        if not isinstance(mapping, dict):
            raise TypeError(f"semantic_mask_label_mappings['{transform_name}'] must be a dictionary")

        normalized_mapping: dict[int, int] = {}
        for source_label, target_label in mapping.items():
            normalized_source = _normalize_semantic_mask_label(source_label, "source")
            normalized_target = _normalize_semantic_mask_label(target_label, "target")
            if normalized_source in normalized_mapping:
                raise ValueError(f"Duplicate semantic mask source label after normalization: {normalized_source}")
            normalized_mapping[normalized_source] = normalized_target

        normalized[transform_name] = normalized_mapping
    return normalized


# Marks a record that `ReplayCompose.to_json_ready` encoded.
_JSON_RECORD_KEY = "__replay_json__"


def _plain_replay_record(record: Any) -> Any:
    if not isinstance(record, Mapping) or _JSON_RECORD_KEY not in record:
        return record
    return decode_replay_value({key: value for key, value in record.items() if key != _JSON_RECORD_KEY})


def _get_replay_param_annotations(cls: type) -> dict[str, Any]:
    """Inspect the selected replay constructor once and cache its annotated public parameters for transport-shape
    normalization during reconstruction.
    """
    if cls not in _REPLAY_PARAM_ANNOTATIONS_CACHE:
        signature = inspect.signature(cls)
        _REPLAY_PARAM_ANNOTATIONS_CACHE[cls] = {
            name: parameter.annotation
            for name, parameter in signature.parameters.items()
            if name != "self" and parameter.annotation is not inspect.Parameter.empty
        }
    return _REPLAY_PARAM_ANNOTATIONS_CACHE[cls]


def _normalize_replay_value(annotation: Any, value: Any) -> Any:
    """Normalize one JSON-transported value into a constructor-valid shape without changing values that already
    satisfy the public annotation.

    Applied records intentionally store resolved scalars. JSON transport also changes tuples
    to lists. The constructor may require a two-value tuple, a mapping of axis names to
    tuples, or a pair of compound values. Try those lossless shapes in that order while
    leaving values that already satisfy the annotation untouched.
    """
    try:
        adapter = TypeAdapter(annotation)
    except (PydanticSchemaGenerationError, PydanticUserError):
        return value
    try:
        adapter.validate_python(value)
    except ValidationError:
        pass
    except (PydanticSchemaGenerationError, PydanticUserError):
        return value
    else:
        return value

    candidates: list[Any] = []
    if isinstance(value, dict):
        candidates.append({key: (item, item) for key, item in value.items()})
    if value is not None:
        candidates.append((value, value))

    for candidate in candidates:
        try:
            adapter.validate_python(candidate)
        except ValidationError:
            continue
        except (PydanticSchemaGenerationError, PydanticUserError):
            return value
        return candidate
    return value


def _normalize_config_for_replay(cls: type, config: dict[str, Any]) -> dict[str, Any]:
    """Normalize every transported configuration field against the replay constructor, restoring tuple and range
    shapes lost across JSON.
    """
    annotations = _get_replay_param_annotations(cls)
    return {
        key: _normalize_replay_value(annotations[key], value) if key in annotations else value
        for key, value in config.items()
    }


REPR_INDENT_STEP = 2

TransformType = Union[BasicTransform, "BaseCompose"]
TransformsSeqType = Sequence[TransformType]


class _UnactivatedNodeHandler(Protocol):
    """Describe one compiled ordinary-node executor that receives all call-local state explicitly, keeping selector
    dispatch type-safe without runtime inspection.

    The protocol keeps the selector dispatch table type-safe while each handler
    specializes behavior for one immutable configured container kind.
    """

    def __call__(
        self,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext,
        *,
        force_apply: bool,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class _CompiledChild:
    """Store one immutable configured edge and its annotation effects, so repeated dispatch schedules required filters
    without recursively scanning the graph.
    """

    transform: TransformType
    may_change_bboxes: bool
    may_change_keypoints: bool
    parent_finalizes_bboxes: bool
    parent_finalizes_keypoints: bool

    def requires_filter(self, processor: DataProcessor[Any]) -> bool:
        """Check the target effect without inspecting the sample or traversing the graph."""
        return self.parent_finalizes_bboxes if isinstance(processor, BboxProcessor) else self.parent_finalizes_keypoints


class ComposeTransformNotFoundError(ArithmeticError, ValueError):
    """Raised when compose subtraction cannot find a requested transform class."""


AVAILABLE_KEYS = (
    "image",
    "mask",
    "masks",
    "bboxes",
    "keypoints",
    "volume",
    "volumes",
    "mask3d",
    "masks3d",
    *sorted(VECTOR_FIELD_TARGET_NAMES),
    "user_data",
)

_VALID_FRAME_BINDINGS = frozenset({("images", "masks"), ("images", "frame_annotations")})

MASK_KEYS = (
    "mask",  # 2D mask
    "masks",  # Multiple 2D masks
    "mask3d",  # 3D mask
    "masks3d",  # Multiple 3D masks
)

# Keys related to image data
IMAGE_KEYS = {"image", "images"}
_SPATIAL_AXES = {
    "image": ("H", "W"),
    "mask": ("H", "W"),
    "images": ("N", "H", "W"),
    "masks": ("N", "H", "W"),
    "volume": ("D", "H", "W"),
    "mask3d": ("D", "H", "W"),
    "volumes": ("N", "D", "H", "W"),
    "masks3d": ("N", "D", "H", "W"),
    **{
        target: (("H", "W") if spatial_rank == 2 else ("D", "H", "W"))
        for target, (spatial_rank, _) in VECTOR_FIELD_TARGET_INFO_BY_NAME.items()
    },
}
_VECTOR_FIELD_TARGETS = VECTOR_FIELD_TARGET_NAMES
_OPTIONAL_CHANNEL_RANKS = {
    target: len(axes) for target, axes in _SPATIAL_AXES.items() if target not in _VECTOR_FIELD_TARGETS
}
_VOLUMETRIC_TARGETS = frozenset(target for target, axes in _SPATIAL_AXES.items() if "D" in axes)
_CANONICAL_TARGETS = frozenset((*AVAILABLE_KEYS, *_SPATIAL_AXES))

_VALID_INSTANCE_BINDING_TARGETS = frozenset({"mask", "masks", "bboxes", "keypoints"})
# Distinct ferry-key constants used to shuttle per-row instance ids through `data`
# between unpack and per-processor preprocess. They MUST remain different dict-key
# strings because the bbox per-row id list and the kp per-row id list can have
# different lengths and both need to coexist in `data` simultaneously. Conceptually
# they encode the same logical instance-id namespace (last column of `bboxes` / last
# column of `keypoints`); resync logic re-establishes that pairing each step.
_BBOX_INSTANCE_ID = "_bbox_instance_id"
_KP_INSTANCE_ID = "_kp_instance_id"
_INSTANCE_ID_FERRY_KEYS = frozenset({_BBOX_INSTANCE_ID, _KP_INSTANCE_ID})


def _describe_annotation(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"array of shape {value.shape}"
    return type(value).__name__


class BaseCompose(InvocationRngOwner, Serializable):
    """Base class for composing multiple transforms. Supports +, __radd__, - for pipeline
    modification; serialization; add_targets, set_deterministic.

    This class serves as a foundation for creating compositions of transforms
    in the Albumentations library. It provides basic functionality for
    managing a sequence of transforms and applying them to data.

    The class supports dynamic pipeline modification after initialization using
    mathematical operators:
    - Addition (`+`): Add transforms to the end of the pipeline
    - Right addition (`__radd__`): Add transforms to the beginning of the pipeline
    - Subtraction (`-`): Remove transforms by class from the pipeline

    Attributes:
        transforms (List[TransformType]): A list of transforms to be applied.
        p (float): Probability of applying the compose. Should be in the range [0, 1].
        replay_mode (bool): If True, the compose is in replay mode.
        _additional_targets (Dict[str, str]): Additional targets for transforms.
        _available_keys (Set[str]): Set of available keys for data.
        processors (Dict[str, Union[BboxProcessor, KeypointsProcessor]]): Processors for specific data types.

    Args:
        transforms (TransformsSeqType): A sequence of transforms to compose.
        p (float): Probability of applying the compose.

    Raises:
        ValueError: If an invalid additional target is specified.

    Note:
        - Subclasses should implement the __call__ method to define how
          the composition is applied to data.
        - The class supports serialization and deserialization of transforms.
        - It provides methods for adding targets, setting deterministic behavior,
          and checking data validity post-transform.
        - All compose classes support pipeline modification operators:
          - `compose + transform` adds individual transform(s) to the end
          - `transform + compose` adds individual transform(s) to the beginning
          - `compose - TransformClass` removes transforms by class type
          - Only BasicTransform instances (not BaseCompose) can be added
        - All operator operations return new instances without modifying the original.

    Examples:
        >>> import albumentations as A
        >>> # Create base pipeline
        >>> compose = A.Compose([A.HorizontalFlip(p=1.0)])
        >>>
        >>> # Add transforms using operators
        >>> extended = compose + A.VerticalFlip(p=1.0)  # Append
        >>> extended = compose + [A.Blur(), A.Rotate()]  # Append multiple
        >>> extended = A.RandomCrop(256, 256) + compose  # Prepend
        >>>
        >>> # Remove transforms by class
        >>> compose = A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=1.0)])
        >>> reduced = compose - A.HorizontalFlip  # Remove by class

    """

    _transforms_dict: dict[int, BasicTransform] | None = None
    check_each_transform: tuple[DataProcessor[Any], ...] | None = None
    main_compose: bool = True
    applied_in_replay: bool = False
    _filters_annotations_during_dispatch: bool = False

    @property
    def filters_annotations_during_dispatch(self) -> bool:
        """Report whether this container filters annotations in its selected branch so its parent
        avoids duplicate geometry work after the container returns.
        """
        return self._filters_annotations_during_dispatch

    def __init__(
        self,
        transforms: TransformsSeqType,
        p: float,
        mask_interpolation: int | None = None,
        seed: int | None = None,
        save_applied_params: bool = False,
        **kwargs: Any,
    ):
        if isinstance(transforms, (BaseCompose, BasicTransform)):
            warnings.warn(
                "transforms is single transform, but a sequence is expected! Transform will be wrapped into list.",
                stacklevel=2,
            )
            transforms = [transforms]

        if not isinstance(p, (int, float, Real)):
            raise TypeError(f"p must be a real number in [0, 1], got {type(p).__name__}")
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.transforms = tuple(transforms)
        self._compile_execution_plan()
        self.p = p
        self.invocation_key = object()

        self.replay_mode = False
        self._record_replay = False
        self._replay_visits: tuple[tuple[int, dict[str, Any]], ...] | None = None
        self._additional_targets: dict[str, str] = {}
        self._available_keys: set[str] = set()
        self._configured_processors: dict[str, BboxProcessor | KeypointsProcessor] = {}
        self._set_keys()
        self.set_mask_interpolation(mask_interpolation)
        self._initialize_invocation_rng(seed)
        self._ensure_configured_random_sources()
        self.save_applied_params = save_applied_params

    def _compile_execution_plan(self) -> None:
        """Rebuild immutable edge metadata after construction or unpickling, so repeated calls reuse target effects
        and executor selection without graph scans.

        The configured sequence is already frozen; this method derives only runtime
        dispatch metadata, never call-local state or serialized random streams.
        """
        self._compiled_children = tuple(self._compile_child(transform) for transform in self.transforms)
        self._graph_keys = self._configured_graph_keys()
        self._lambda_graph_keys = self._configured_keys_for_lambda()
        self._runs_user_code: bool = any(
            transform._runs_user_code  # noqa: SLF001 - compiled container metadata
            if isinstance(transform, BaseCompose)
            else not type(transform).__module__.startswith("albumentations.")
            for transform in self.transforms
        )
        self._adds_instances: bool = any(
            transform._adds_instances  # noqa: SLF001 - compiled graph metadata
            for transform in self.transforms
        )
        self._requires_frame_binding_params: bool = any(
            bool(transform._runtime_binding_params)  # noqa: SLF001 - compiled leaf metadata
            if isinstance(transform, BasicTransform)
            else transform._requires_frame_binding_params  # noqa: SLF001 - compiled container metadata
            for transform in self.transforms
        )
        basic_children: tuple[BasicTransform, ...] | None = (
            cast("tuple[BasicTransform, ...]", self.transforms)
            if all(isinstance(transform, BasicTransform) for transform in self.transforms)
            else None
        )
        self._unactivated_basic_children: tuple[BasicTransform, ...] | None = (
            basic_children
            if basic_children is not None
            and all(
                type(transform).apply_in_invocation is BasicTransform.apply_in_invocation
                for transform in self.transforms
            )
            else None
        )
        self._unactivated_compiled_graph = getattr(self, "_frame_binding", None) is None and all(
            self._node_supports_unactivated_invocation(transform) for transform in self.transforms
        )

    def _configured_graph_keys(self) -> frozenset[object]:
        """Collect the identities of everything below this node."""
        keys: set[object] = set()
        for node in self.transforms:
            keys.add(node.invocation_key)
            if isinstance(node, BaseCompose):
                keys.update(node._graph_keys)  # noqa: SLF001 - compiled graph metadata
        return frozenset(keys)

    def _configured_keys_for_lambda(self) -> frozenset[object] | None:
        """Protect configured occurrences of any leaf that a callback might also call directly."""
        if not any(
            node._lambda_graph_keys is not None if isinstance(node, BaseCompose) else node._is_lambda  # noqa: SLF001 - compiled graph metadata
            for node in self.transforms
        ):
            return None
        leaves: set[object] = set()
        stack = list(self.transforms)
        while stack:
            node = stack.pop()
            if isinstance(node, BaseCompose):
                stack.extend(node.transforms)
            else:
                leaves.add(node.invocation_key)
        return frozenset(leaves)

    @classmethod
    def _compile_child(cls, transform: TransformType) -> _CompiledChild:
        """Derive one child's static target effects once, so parent dispatch schedules required annotation work
        without recursively reclassifying the graph.
        """
        may_change_bboxes = cls._transform_may_change_target(transform, Targets.BBOXES)
        may_change_keypoints = cls._transform_may_change_target(transform, Targets.KEYPOINTS)
        child_finalizes_annotations = (
            isinstance(transform, BaseCompose) and transform.filters_annotations_during_dispatch
        )
        return _CompiledChild(
            transform=transform,
            may_change_bboxes=may_change_bboxes,
            may_change_keypoints=may_change_keypoints,
            parent_finalizes_bboxes=may_change_bboxes and not child_finalizes_annotations,
            parent_finalizes_keypoints=may_change_keypoints and not child_finalizes_annotations,
        )

    @classmethod
    def _node_supports_unactivated_invocation(cls, transform: TransformType) -> bool:
        """Identify graph nodes that use the explicit invocation contract so ordinary training can skip ContextVar
        activation without losing call-local state.

        A node is eligible when it inherits the standard explicit-invocation leaf
        dispatcher or is one of the configured container kinds with eligible children.
        """
        if isinstance(transform, BasicTransform):
            return type(transform).apply_in_invocation is BasicTransform.apply_in_invocation
        if not isinstance(transform, BaseCompose) or transform.replay_mode:
            return False
        return type(transform) in {
            Compose,
            OneOf,
            SomeOf,
            RandomOrder,
            OneOrOther,
            SelectiveChannelTransform,
            Sequential,
        } and all(cls._node_supports_unactivated_invocation(child) for child in transform.transforms)

    def _track_transform_params(self, transform: TransformType, data: dict[str, Any]) -> None:
        """Append a (class_fullname, applied_config) tuple to applied_transforms when
        save_applied_params=True. Skipped transforms (empty applied_config) are not recorded.
        """
        if "applied_transforms" in data and isinstance(transform, BasicTransform) and transform.applied_config:
            data["applied_transforms"].append(
                (transform.get_applied_replay_class().get_class_fullname(), transform.applied_config.copy()),
            )

    def _apply_child(
        self,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext | None,
        *,
        force_apply: bool = False,
    ) -> dict[str, Any]:
        """Run a configured child through active invocation so public Compose boundaries stay
        independent while internal edges share one executor and call-local state.

        A public :class:`Compose` call always creates its own root boundary, even if it is
        made from a custom transform while another pipeline is running. Configured child
        nodes therefore bypass that public entry point explicitly. This small dispatcher is
        the only place where graph execution crosses from a container to one of its nodes.
        """
        if invocation is not None and invocation.replay_params is not None:
            if isinstance(transform, BaseCompose):
                state = invocation.compose_state(transform)
                state.replay_visits = []
                state.replay_applied = False
            else:
                invocation.replay_params.pop(transform.invocation_key, None)
        if isinstance(transform, BasicTransform):
            if invocation is None:
                if not force_apply and transform.p <= 0.0:
                    return data
                if transform.can_apply_without_invocation(force_apply=force_apply):
                    return transform.apply_without_invocation(
                        force_apply=force_apply,
                        publish_observation=False,
                        **data,
                    )
                msg = "configured transform requires an invocation"
                raise RuntimeError(msg)
            return transform.apply_in_invocation(invocation, force_apply=force_apply, **data)
        if isinstance(transform, BaseCompose):
            if invocation is None:
                msg = "configured container requires an invocation"
                raise RuntimeError(msg)
            return transform.apply_in_invocation(invocation, force_apply=force_apply, **data)
        # Extension nodes are invoked only on the generic route. The ordinary
        # executor admits BasicTransform and BaseCompose nodes with explicit
        # invocation contracts.
        return transform(force_apply=True, **data) if force_apply else transform(**data)

    @classmethod
    def _apply_unactivated_node(
        cls,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext,
        *,
        force_apply: bool = False,
    ) -> dict[str, Any]:
        """Run an explicit-invocation node through the compiled ordinary executor, omitting trace and annotation
        branches after construction selected this route.

        The root admits this executor only after construction proved that every node
        is a native explicit-invocation node and the call has no processors,
        observation, trace, Tensor bridge, or grayscale repair. Keeping this loop
        separate removes per-node tracing and annotation branches.
        """
        if isinstance(transform, BasicTransform):
            return transform.apply_in_invocation(invocation, force_apply=force_apply, **data)
        handlers: dict[type[BaseCompose], _UnactivatedNodeHandler] = {
            Compose: cls._apply_unactivated_compose,
            OneOf: cls._apply_unactivated_one_of,
            SomeOf: cls._apply_unactivated_some_of,
            RandomOrder: cls._apply_unactivated_some_of,
            OneOrOther: cls._apply_unactivated_one_or_other,
            SelectiveChannelTransform: cls._apply_unactivated_selective_channels,
            Sequential: cls._apply_unactivated_sequential,
        }
        handler = handlers.get(type(transform))
        if handler is None:
            msg = f"Unsupported unactivated node type: {type(transform).__name__}"
            raise RuntimeError(msg)
        return handler(transform, data, invocation, force_apply=force_apply)

    @staticmethod
    def _should_apply_unactivated_node(
        transform: TransformType,
        invocation: InvocationContext,
        *,
        force_apply: bool,
    ) -> bool:
        """Evaluate a composition probability from the supplied call-local stream, preserving deterministic endpoints
        without reading configured-object random state.
        """
        if force_apply or transform.p >= 1.0:
            return True
        return transform.p > 0.0 and invocation.py_random.random() < transform.p

    @classmethod
    def _apply_unactivated_compose(
        cls,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext,
        *,
        force_apply: bool,
    ) -> dict[str, Any]:
        compose = cast("Compose", transform)
        compose.validate_nested_boundary(data, invocation)
        if not cls._should_apply_unactivated_node(compose, invocation, force_apply=force_apply):
            return data
        return cls._apply_unactivated_children(compose, data, invocation)

    @classmethod
    def _apply_unactivated_one_of(
        cls,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext,
        *,
        force_apply: bool,
    ) -> dict[str, Any]:
        one_of = cast("OneOf", transform)
        if not one_of.transforms_ps or not cls._should_apply_unactivated_node(
            one_of, invocation, force_apply=force_apply
        ):
            return data
        index = one_of.select_index(invocation.random_generator)
        return cls._apply_unactivated_node(one_of.transforms[index], data, invocation, force_apply=True)

    @classmethod
    def _apply_unactivated_some_of(
        cls,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext,
        *,
        force_apply: bool,
    ) -> dict[str, Any]:
        some_of = cast("SomeOf", transform)
        if not cls._should_apply_unactivated_node(some_of, invocation, force_apply=force_apply):
            return data
        for index in some_of.sample_indices(invocation):
            data = cls._apply_unactivated_node(some_of.transforms[int(index)], data, invocation)
        return data

    @classmethod
    def _apply_unactivated_one_or_other(
        cls,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext,
        *,
        force_apply: bool,
    ) -> dict[str, Any]:
        del force_apply
        one_or_other = cast("OneOrOther", transform)
        index = one_or_other.sample_branch_index(invocation)
        return cls._apply_unactivated_node(one_or_other.transforms[index], data, invocation, force_apply=True)

    @classmethod
    def _apply_unactivated_selective_channels(
        cls,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext,
        *,
        force_apply: bool,
    ) -> dict[str, Any]:
        selective = cast("SelectiveChannelTransform", transform)
        if not cls._should_apply_unactivated_node(selective, invocation, force_apply=force_apply):
            return data
        image = data["image"]
        sub_image = np.ascontiguousarray(image[:, :, selective.channels])
        for child in selective.transforms:
            sub_image = cls._apply_unactivated_node(child, {"image": sub_image}, invocation)["image"]
        output_image = image.copy()
        for channel_index, channel in zip(selective.channels, split_channels(sub_image), strict=True):
            output_image[:, :, channel_index] = channel
        data["image"] = np.ascontiguousarray(output_image)
        return data

    @classmethod
    def _apply_unactivated_sequential(
        cls,
        transform: TransformType,
        data: dict[str, Any],
        invocation: InvocationContext,
        *,
        force_apply: bool,
    ) -> dict[str, Any]:
        sequential = cast("Sequential", transform)
        if not cls._should_apply_unactivated_node(sequential, invocation, force_apply=force_apply):
            return data
        return cls._apply_unactivated_children(sequential, data, invocation)

    @classmethod
    def _apply_unactivated_children(
        cls,
        container: "BaseCompose",
        data: dict[str, Any],
        invocation: InvocationContext,
    ) -> dict[str, Any]:
        """Run an immutable configured child sequence through the ordinary executor, preserving order and selectors
        while skipping generic observed-mode wrappers.
        """
        for transform in container.transforms:
            data = cls._apply_unactivated_node(transform, data, invocation)
        return data

    def _execute_child(
        self,
        index: int,
        data: dict[str, Any],
        invocation: InvocationContext | None,
        *,
        force_apply: bool = False,
        track_applied: bool = False,
        tracking_data: dict[str, Any] | None = None,
        finalize_annotations: bool = True,
        replay_child: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a configured edge through normal dispatch, then perform annotation, trace, and
        instance-binding work in observable order at this graph boundary.

        The trace path wraps this exact route; it never resamples a probability or
        reimplements a composition selection.  Annotation finalization occurs before
        a leaf record so snapshots observe the same public intermediate state that
        the following node receives.
        """
        compiled_child = self._compiled_children[index]
        transform = compiled_child.transform
        if invocation is not None and (invocation.replay_plans is not None or replay_child is not None):
            self._set_replay_visit(index, transform, invocation, replay_child)
        trace = None if invocation is None else invocation.trace_session

        if trace is None:
            data = self._apply_child(transform, data, invocation, force_apply=force_apply)
            self._record_replay_visit(index, transform, invocation)
            if track_applied:
                self._track_transform_params(transform, data if tracking_data is None else tracking_data)
            if finalize_annotations:
                data = self._finalize_annotations_after(data, transform, compiled_child, invocation)
            return data

        with trace.node_scope(trace.child_path(index)):
            start_ns = perf_counter_ns() if trace.context.options.include_timing else None
            data = self._apply_child(transform, data, invocation, force_apply=force_apply)
            self._record_replay_visit(index, transform, invocation)
            if track_applied:
                self._track_transform_params(transform, data if tracking_data is None else tracking_data)
            if finalize_annotations:
                data = self._finalize_annotations_after(data, transform, compiled_child, invocation)
            if isinstance(transform, BasicTransform):
                applied = bool(transform.params)
                trace.emit_leaf(
                    class_fullname=transform.get_applied_replay_class().get_class_fullname(),
                    status=_TRACE_STATUS_APPLIED if applied else self._leaf_skip_status(transform, invocation),
                    params=transform.applied_config if applied else None,
                    data=data if applied else None,
                    elapsed_ns=None if start_ns is None else perf_counter_ns() - start_ns,
                )
        return data

    def _set_replay_visit(
        self, index: int, transform: TransformType, invocation: InvocationContext, execution: dict[str, Any] | None
    ) -> None:
        if execution is None and invocation.replay_plans is not None:
            plan = invocation.replay_plans.get(self.invocation_key)
            if plan is None:
                invocation.replay_plans.pop(transform.invocation_key, None)
                return
            execution = next(
                (child for child_index, child in plan.get("children", []) if child_index == index),
                {"applied": False, "params": None},
            )
        if execution is not None:
            if invocation.replay_plans is None:
                invocation.replay_plans = {}
            invocation.replay_plans[transform.invocation_key] = execution

    @staticmethod
    def _replay_snapshot(transform: TransformType, invocation: InvocationContext) -> dict[str, Any]:
        if isinstance(transform, BaseCompose):
            state = invocation.compose_state(transform)
            return {
                "applied": state.replay_applied,
                "children": state.replay_visits or [],
                "ordered": isinstance(transform, (OneOf, SomeOf, OneOrOther)),
            }
        params = (
            None if invocation.replay_params is None else invocation.replay_params.pop(transform.invocation_key, None)
        )
        return {"applied": params is not None, "params": params}

    def _record_replay_visit(self, index: int, transform: TransformType, invocation: InvocationContext | None) -> None:
        if invocation is None or invocation.replay_params is None:
            return
        state = invocation.compose_state(self)
        if state.replay_visits is None:
            state.replay_visits = []
        state.replay_visits.append((index, self._replay_snapshot(transform, invocation)))

    def _should_apply_in_context(self, context: InvocationContext, *, force_apply: bool) -> bool:
        """Evaluate container probability from the active call-local stream, keeping concurrent calls isolated and
        avoiding configured generator access during dispatch.
        """
        if self.replay_mode:
            return self._replay_applied(context)
        if force_apply or self.p >= 1.0:
            return True
        return self.p > 0.0 and context.py_random.random() < self.p

    def _replay_applied(self, invocation: InvocationContext) -> bool:
        plan = None if invocation.replay_plans is None else invocation.replay_plans.get(self.invocation_key)
        return self.applied_in_replay if plan is None else bool(plan["applied"])

    def _replay_selected_indices(self, invocation: InvocationContext) -> list[int]:
        plan = None if invocation.replay_plans is None else invocation.replay_plans.get(self.invocation_key)
        if plan is not None:
            return [index for index, _ in plan.get("children", [])]
        return [
            index for index, transform in enumerate(self.transforms) if getattr(transform, "applied_in_replay", False)
        ]

    def _recorded_replay_visits(self, invocation: InvocationContext) -> Sequence[tuple[int, dict[str, Any]]] | None:
        plan = None if invocation.replay_plans is None else invocation.replay_plans.get(self.invocation_key)
        return self._replay_visits if plan is None else plan.get("children", [])

    def _apply_recorded_visits(
        self, data: dict[str, Any], invocation: InvocationContext, visits: Sequence[tuple[int, dict[str, Any]]]
    ) -> dict[str, Any]:
        trace = invocation.trace_session
        if trace is not None:
            self._emit_unselected_trace_children(trace, self, {index for index, _ in visits})
        for index, child in visits:
            data = self._execute_child(
                index, data, invocation, replay_child=child, track_applied="applied_transforms" in data
            )
        self._emit_trace_composition(trace)
        return data

    @property
    def processors(self) -> dict[str, BboxProcessor | KeypointsProcessor]:
        """Returns configured processors outside execution and call-local sessions during a call, isolating label
        encoders and temporary metadata between samples.
        """
        if not self._configured_processors:
            return self._configured_processors
        invocation = get_current_invocation()
        if invocation is None:
            return self._configured_processors
        return invocation.processors(self._configured_processors)

    @processors.setter
    def processors(self, value: dict[str, BboxProcessor | KeypointsProcessor]) -> None:
        self._configured_processors = value

    def _new_invocation_context(
        self,
        *,
        collect_applied: bool | None = None,
        invocation_seed: int | None = None,
        prime_py_random: bool = False,
    ) -> "InvocationContext":
        """Creates one call-local context whose worker stream is reserved only when needed, while explicit invocation
        seeds remain isolated from the default worker stream.
        """
        context = super()._create_invocation_context(
            collect_applied=self.save_applied_params if collect_applied is None else collect_applied,
            root_key=self.invocation_key,
            invocation_seed=invocation_seed,
            prime_py_random=prime_py_random,
        )
        context.graph_keys = self._graph_keys

        if context.collect_applied:
            context.lambda_protected_keys = self._graph_keys
        return context

    def _call_direct_container(
        self, args: tuple[Any, ...], data: dict[str, Any], *, force_apply: bool
    ) -> dict[str, Any]:
        """Open a standalone selector call from user code or reuse a live non-callback owner."""
        parent = get_current_invocation()
        if parent is None:
            child = self._new_invocation_context()
            with child:
                self._validate_vector_fields_for_invocation(data, child)
                return self.apply_in_invocation(child, *args, force_apply=force_apply, **data)
        scope = lambda_callback_scope(parent) if parent.lambda_callback_active else None
        if scope is None and not parent.observing and parent.owns(self):
            self._validate_vector_fields_for_invocation(data, parent)
            return self.apply_in_invocation(parent, *args, force_apply=force_apply, **data)
        with helper_scope(parent, scope) as collecting:
            # A helper container records its leaves for a custom transform or observer, which reads them the same way on
            # every route. A plain Lambda call runs without an invocation, so Lambda records none on any route.
            child = self._new_invocation_context(collect_applied=not parent.lambda_callback_active)
            child.prepare_lambda_call(parent)
            completed = False
            try:
                with child:
                    self._validate_vector_fields_for_invocation(data, child)
                    result = self.apply_in_invocation(child, *args, force_apply=force_apply, **data)
                completed = True
                return result
            finally:
                child.finish_lambda_call()
                owner = collecting.read_owner(parent)
                for key in self._graph_keys:
                    owner.register_lambda_helper(ObservationKey(key))
                owner.record_lambda_result(self, completed=completed)
                register_returned_helpers(collecting, child)

    def _validate_vector_fields_for_invocation(
        self,
        data: Mapping[str, Any],
        invocation: InvocationContext,
    ) -> None:
        """Validate fields once at a standalone selector's root before it dispatches a child directly."""
        if invocation.vector_fields_validated:
            return
        for name, value in data.items():
            canonical = self._additional_targets.get(name, name)
            if value is not None and canonical in VECTOR_FIELD_TARGET_INFO_BY_NAME:
                validate_vector_field_input(value, name, canonical)
        invocation.vector_fields_validated = True

    def set_mask_interpolation(self, mask_interpolation: int | None) -> None:
        """Set interpolation mode for mask resizing operations. Propagates recursively to all
        transforms; overrides mask_interpolation on each. Use OpenCV flags.

        Args:
            mask_interpolation (int | None): OpenCV interpolation flag to use for mask transforms.
                If None, default interpolation for masks will be used.

        """
        self.mask_interpolation = mask_interpolation
        self._set_mask_interpolation_recursive(self.transforms)

    def _set_mask_interpolation_recursive(self, transforms: TransformsSeqType) -> None:
        for transform in transforms:
            if isinstance(transform, BasicTransform):
                if hasattr(transform, "mask_interpolation") and self.mask_interpolation is not None:
                    cast("Any", transform).mask_interpolation = self.mask_interpolation
            elif isinstance(transform, BaseCompose):
                transform.set_mask_interpolation(self.mask_interpolation)

    def __iter__(self) -> Iterator[TransformType]:
        return iter(self.transforms)

    def __len__(self) -> int:
        return len(self.transforms)

    def __call__(self, *args: Any, **data: Any) -> dict[str, Any]:
        """Apply transforms. Abstract; subclasses (Compose, OneOf, etc.) implement the actual
        application logic. Accepts named data (image, mask, bboxes, etc.).

        Args:
            *args (Any): Positional arguments are not supported.
            **data (Any): Named parameters with data to transform.

        Returns:
            dict[str, Any]: Transformed data.

        Raises:
            NotImplementedError: This method must be implemented by subclasses.

        """
        raise NotImplementedError

    def apply_in_invocation(
        self,
        invocation: InvocationContext,
        /,
        *args: Any,
        force_apply: bool,
        **data: Any,
    ) -> dict[str, Any]:
        """Execute a configured container inside its parent invocation, keeping nested graph work in one scope without
        reopening public boundaries or random state.

        Concrete containers implement this separate internal entry point so graph
        dispatch does not re-enter their public call boundary.
        """
        raise NotImplementedError

    def __getitem__(self, item: int) -> TransformType:
        return self.transforms[item]

    def __repr__(self) -> str:
        return self.indented_repr()

    @property
    def additional_targets(self) -> dict[str, str]:
        """Get additional targets dictionary. Maps custom target names to built-in types
        (e.g. {'image2': 'image'}). Used when adding targets via add_targets.

        Returns:
            dict[str, str]: Dictionary containing additional targets mapping.

        """
        return self._additional_targets

    @property
    def available_keys(self) -> set[str]:
        """Get set of available keys. Union of all transform keys plus additional_targets and
        processor data_fields. Used to validate input data keys.

        Returns:
            set[str]: Set of string keys available for transforms.

        """
        return self._available_keys

    def indented_repr(self, indent: int = REPR_INDENT_STEP) -> str:
        """Get an indented string representation of the composition. Includes
        to_dict_private args; each transform shown with indent. For __repr__.

        Args:
            indent (int): Indentation level. Default: REPR_INDENT_STEP.

        Returns:
            str: Formatted string representation with proper indentation.

        """
        args = {k: v for k, v in self.to_dict_private().items() if not (k.startswith("__") or k == "transforms")}
        repr_string = self.__class__.__name__ + "(["
        for t in self.transforms:
            repr_string += "\n"
            t_repr = t.indented_repr(indent + REPR_INDENT_STEP) if hasattr(t, "indented_repr") else repr(t)
            repr_string += " " * indent + t_repr + ","
        repr_string += "\n" + " " * (indent - REPR_INDENT_STEP) + f"], {format_args(args)})"
        return repr_string

    @classmethod
    def get_class_fullname(cls) -> str:
        """Get the full qualified name of the class. Returns shortest fullname for
        serialization (e.g. albumentations.Compose). For to_dict and replay.

        Returns:
            str: The shortest class fullname.

        """
        return get_shortest_class_fullname(cls)

    @classmethod
    def is_serializable(cls) -> bool:
        """Check if the class is serializable. True for all compose classes; for
        serialization to skip non-serializable types. Always True here.

        Returns:
            bool: True if the class is serializable, False otherwise.

        """
        return True

    def to_dict_private(self) -> dict[str, Any]:
        """Build a detached constructor representation that preserves child order and policy, so serialization and
        graph edits can recreate an equivalent composition.

        Returns:
            dict[str, Any]: Dictionary representation of the composition.

        """
        return {
            "__class_fullname__": self.get_class_fullname(),
            "transforms": [t.to_dict_private() for t in self.transforms],
            **self._get_reconstruction_kwargs(),
        }

    def get_dict_with_id(self) -> dict[str, Any]:
        """Get a dictionary representation with object IDs for replay mode. Includes
        id(self) and per-transform get_dict_with_id. For ReplayCompose.

        Returns:
            dict[str, Any]: Dictionary with composition data and object IDs.

        """
        return {
            "__class_fullname__": self.get_class_fullname(),
            "id": id(self),
            "params": None,
            "transforms": [t.get_dict_with_id() for t in self.transforms],
            **self._get_reconstruction_kwargs(),
        }

    def add_targets(self, additional_targets: dict[str, str] | None) -> None:
        """Register aliases across the pipeline so additional inputs use the same handlers as their corresponding
        target types.

        Args:
            additional_targets (dict[str, str] | None): Names mapped to target types, such as
                `{"right": "image"}`. Repeating a mapping is allowed. Pass None to add no names.

        Raises:
            TypeError: If the input is not a mapping of strings to strings.
            ValueError: If a target type is unknown or an alias already names a different type.
                Existing registrations are preserved when a conflict is detected.

        """
        if additional_targets is not None and not isinstance(additional_targets, Mapping):
            raise TypeError(f"additional_targets must be a mapping, got {type(additional_targets).__name__}")
        if additional_targets:
            for alias, target in additional_targets.items():
                if not isinstance(alias, str) or not isinstance(target, str):
                    raise TypeError(
                        f"additional_targets must map string names to string target kinds, got {alias!r}: {target!r}",
                    )
                if target not in _CANONICAL_TARGETS and not self._has_target_handler(self.transforms, target):
                    raise ValueError(
                        f"additional_targets[{alias!r}] refers to unknown target {target!r}. "
                        "Use a supported target such as 'image' or 'mask'.",
                    )
            self._check_target_conflicts(additional_targets)
        self._add_targets(additional_targets)

    @staticmethod
    def _has_target_handler(transforms: TransformsSeqType, target: str) -> bool:
        return any(
            BaseCompose._has_target_handler(transform.transforms, target)
            if isinstance(transform, BaseCompose)
            else target in transform.available_keys
            for transform in transforms
        )

    def _check_target_conflicts(self, additional_targets: dict[str, str]) -> None:
        if self._additional_targets:
            _check_target_conflicts(self._additional_targets, additional_targets)
        for transform in self.transforms:
            if isinstance(transform, BaseCompose):
                BaseCompose._check_target_conflicts(transform, additional_targets)
            elif registered := getattr(transform, "_additional_targets", None):
                _check_target_conflicts(registered, additional_targets)
        for processor in self.processors.values():
            if registered := getattr(processor, "_additional_targets", None):
                _check_target_conflicts(registered, additional_targets)

    def _add_targets(self, additional_targets: dict[str, str] | None) -> None:
        if additional_targets:
            if self._additional_targets:
                _check_target_conflicts(self._additional_targets, additional_targets)
            self._additional_targets.update(additional_targets)
            for transform in self.transforms:
                if isinstance(transform, BaseCompose) and type(transform).add_targets is BaseCompose.add_targets:
                    BaseCompose._add_targets(transform, additional_targets)
                else:
                    transform.add_targets(additional_targets)
            for processor in self.processors.values():
                processor.add_targets(additional_targets)
        self._set_keys()

    def _set_keys(self) -> None:
        """Set _available_keys from additional_targets and child transforms and targets_as_params.
        Updates processor data_fields; warns if processor has no transform.
        """
        self._available_keys.update(VECTOR_FIELD_TARGET_NAMES, self._additional_targets)
        for transform in self.transforms:
            self._available_keys.update(transform.available_keys, getattr(transform, "targets_as_params", ()))
        if processors := self.processors:
            self._available_keys.update(["labels"])
            for proc in processors.values():
                if proc.default_data_name not in self._available_keys:  # if no transform to process this data
                    warnings.warn(
                        f"Got processor for {proc.default_data_name}, but no transform to process it.",
                        stacklevel=2,
                    )
                self._available_keys.update(proc.data_fields)
                if proc.params.label_fields:
                    self._available_keys.update(proc.params.label_fields)

    def set_deterministic(self, flag: bool, save_key: str = "replay") -> None:
        """Set deterministic mode for all transforms. Propagates to every child; when True,
        params are saved under save_key for replay (e.g. TTA).

        Args:
            flag (bool): Whether to enable deterministic mode.
            save_key (str): Key to save replay parameters. Default: "replay".

        """
        self._record_replay = flag
        for t in self.transforms:
            t.set_deterministic(flag, save_key)

    @staticmethod
    def _transform_may_change_target(transform: TransformType, target: Targets) -> bool:
        """Determine whether a node can change an annotation target, allowing image-only nodes to
        bypass shape construction, clipping, and annotation work.

        This is deliberately structural rather than parameter-dependent: filter
        scheduling must remain correct for custom transforms and stochastic nodes,
        while image-only nodes avoid shape construction, clipping, and boolean-mask
        allocations altogether.
        """
        if isinstance(transform, BasicTransform):
            return target.value.lower() in transform.available_keys
        if isinstance(transform, SelectiveChannelTransform):
            return False
        if isinstance(transform, BaseCompose):
            return any(BaseCompose._transform_may_change_target(child, target) for child in transform.transforms)
        return True

    def _needs_annotation_filter(self, transform: TransformType | None, processor: DataProcessor[Any]) -> bool:
        """Decide whether this container must filter after a node, avoiding redundant geometry passes
        while selectors defer branch cleanup to their parent.

        Containers that filter their own selected children (`Compose`, `SomeOf`,
        and `Sequential`) publish an already-current annotation state to their
        parent. Branch selectors do not, so their parent performs exactly one filter
        after the selected branch.
        """
        if transform is None:
            return True
        target = Targets.BBOXES if isinstance(processor, BboxProcessor) else Targets.KEYPOINTS
        if not self._transform_may_change_target(transform, target):
            return False
        return not isinstance(transform, BaseCompose) or not transform.filters_annotations_during_dispatch

    @staticmethod
    def _leaf_skip_status(transform: BasicTransform, invocation: InvocationContext | None = None) -> str:
        """Choose trace skip status from leaf policy, distinguishing replay suppression from probability
        non-selection for consumers reconstructing the graph run.
        """
        state = None if invocation is None else invocation.get_transform_state(transform)
        if state is not None and state.skip_reason == "unsupported_vector_field":
            return _TRACE_STATUS_SKIPPED_UNSUPPORTED_TARGET
        return _TRACE_STATUS_SKIPPED_REPLAY if transform.replay_mode else _TRACE_STATUS_SKIPPED_PROBABILITY

    @staticmethod
    def _emit_skipped_trace_subtree(
        trace: _ExecutionTrace,
        transform: TransformType,
        path: tuple[int, ...],
        status: str,
    ) -> None:
        """Publish a complete skipped subtree without invoking nodes, preserving configured paths for
        metadata, debugging, and replay inspection.
        """
        if isinstance(transform, BasicTransform):
            trace.context.emit(
                node_path=path,
                class_fullname=transform.get_applied_replay_class().get_class_fullname(),
                node_kind=_TRACE_NODE_KIND_LEAF,
                status=status,
            )
            return
        trace.context.emit(
            node_path=path,
            class_fullname=transform.get_class_fullname(),
            node_kind=_TRACE_NODE_KIND_COMPOSITION,
            status=status,
        )
        for index, child in enumerate(transform.transforms):
            BaseCompose._emit_skipped_trace_subtree(trace, child, (*path, index), status)

    @staticmethod
    def _emit_unselected_trace_children(
        trace: _ExecutionTrace,
        transform: "BaseCompose",
        selected_indices: set[int],
    ) -> None:
        """Publish skipped-selection records for unchosen selector branches so trace consumers see
        configured nodes as well as the work that executed.
        """
        for index, child in enumerate(transform.transforms):
            if index not in selected_indices:
                BaseCompose._emit_skipped_trace_subtree(
                    trace,
                    child,
                    trace.child_path(index),
                    _TRACE_STATUS_SKIPPED_SELECTION,
                )

    def _emit_trace_composition(
        self,
        trace: _ExecutionTrace | None,
        *,
        status: str = _TRACE_STATUS_APPLIED,
    ) -> None:
        """Publish a completed composition only after normal dispatch commits annotation and instance
        state, matching the result its parent node sees.
        """
        if self._record_replay:
            invocation = get_current_invocation()
            if invocation is not None and invocation.replay_params is not None:
                invocation.compose_state(self).replay_applied = status == _TRACE_STATUS_APPLIED
        if trace is not None:
            trace.emit_composition(class_fullname=self.get_class_fullname(), status=status)

    def _emit_trace_skip(self, trace: _ExecutionTrace | None, status: str) -> None:
        """Publish every configured node in a skipped composition subtree, recording its reason and
        structural extent without executing it.
        """
        if trace is not None:
            self._emit_skipped_trace_subtree(trace, self, trace.node_path, status)

    def _post_transform_filters(
        self,
        data: dict[str, Any],
        transform: TransformType | None,
        compiled_child: _CompiledChild | None,
        invocation: InvocationContext | None,
        check_all: bool,
    ) -> tuple[InvocationContext | None, tuple[DataProcessor[Any], ...]]:
        """Use the current edge for a delegated check, plus any targets edited by the override."""
        if invocation is None:
            active = get_current_invocation()
            hook = None if active is None else active.post_transform_hook
            if active is not None and hook is not None and hook.owner_key is self.invocation_key:
                invocation = active
                if transform is None and compiled_child is None and not check_all:
                    checks = active.check_each_transform or ()
                    return active, tuple(proc for proc in checks if hook.requires_filter(proc, data))
        checks = (self.check_each_transform if invocation is None else invocation.check_each_transform) or ()
        if check_all:
            return invocation, checks
        if compiled_child is not None:
            return invocation, tuple(proc for proc in checks if compiled_child.requires_filter(proc))
        return invocation, tuple(proc for proc in checks if self._needs_annotation_filter(transform, proc))

    def check_data_post_transform(
        self,
        data: dict[str, Any],
        transform: TransformType | None = None,
        compiled_child: _CompiledChild | None = None,
        invocation: InvocationContext | None = None,
        *,
        check_all: bool = False,
    ) -> dict[str, Any]:
        """Filter annotations affected by a transform or edited before a delegated check.

        An override calling `super().check_data_post_transform(data)` keeps the active root's
        filtering schedule. If the override changes the coordinate frame without editing the
        rows, use `super().check_data_post_transform(data, check_all=True)`.

        With instance binding, use the bbox processor's keep mask to align bound masks.
        The subsequent ID resync aligns grouped keypoints before the next transform.

        Args:
            data (dict[str, Any]): Dictionary containing transformed data
            transform (TransformType | None): Node that just ran. When provided, processors whose target cannot
                change are skipped.
            compiled_child (_CompiledChild | None): Precomputed target effects for a configured graph edge.
            invocation (InvocationContext | None): Active call-local processor state for a configured edge.
            check_all (bool): Run all processors with `check_each_transform=True` for this step.

        Returns:
            dict[str, Any]: Filtered data dictionary

        """
        active, filter_processors = self._post_transform_filters(data, transform, compiled_child, invocation, check_all)
        if not filter_processors:
            return data

        # An unbound root must not inherit a nested container's mask-to-box binding.
        binding = getattr(self if active is None else active.annotation_policy, "_instance_binding", None)
        for configured_proc in filter_processors:
            proc = None if active is None else active.get_processor_session(configured_proc)
            proc = configured_proc if proc is None else proc
            shape = proc.get_coordinate_shape(data)
            if binding is not None and "bboxes" in binding and isinstance(proc, BboxProcessor):
                self._bbox_filter_with_mirror(proc, data, shape, binding)
                if active is not None and active.post_transform_hook is not None:
                    active.post_transform_hook.filtered_bound_boxes = True
            else:
                for data_name, data_value in data.items():
                    if data_name in proc.data_fields or (
                        data_name in self._additional_targets
                        and self._additional_targets[data_name] in proc.data_fields
                    ):
                        data[data_name] = proc.filter(data_value, shape)
            if invocation is not None:
                invocation.mark_processor_filtered(configured_proc)
        return data

    def _finalize_annotations_after(
        self,
        data: dict[str, Any],
        transform: TransformType,
        compiled_child: _CompiledChild,
        invocation: InvocationContext | None,
    ) -> dict[str, Any]:
        """Schedule target-aware filters while preserving the single-argument custom hook."""
        root_policy = None if invocation is None else invocation.annotation_policy
        policy = self if root_policy is None else root_policy
        resync_boxes = compiled_child.parent_finalizes_bboxes
        if type(policy).check_data_post_transform is BaseCompose.check_data_post_transform:
            if invocation is None or invocation.check_each_transform:
                data = policy.check_data_post_transform(data, transform, compiled_child, invocation)
        elif invocation is None:
            data = policy.check_data_post_transform(data)
        else:
            data, filtered_bound_boxes = invocation.run_post_transform_hook(policy, compiled_child, data)
            resync_boxes |= filtered_bound_boxes
        if root_policy is not None and (
            resync_boxes
            or (
                policy is not self
                and compiled_child.may_change_bboxes
                and invocation is not None
                and invocation.frame_state is not None
            )
        ):
            root_policy._resync_instance_ids(data)  # noqa: SLF001 - root binding policy
        return data

    def _bbox_filter_with_mirror(
        self,
        proc: "BboxProcessor",
        data: dict[str, Any],
        shape: tuple[int, ...],
        binding: frozenset[str],
    ) -> bool:
        """Filter bboxes and select bound masks, reporting an instance count change."""
        bboxes_before = data.get("bboxes")
        has_masks = "masks" in data or "mask" in data
        if (
            not has_masks
            and not self._additional_targets
            and isinstance(bboxes_before, np.ndarray)
            and bboxes_before.ndim == 2
            and not len(bboxes_before)
            and bboxes_before.dtype == np.float32
            and bboxes_before.shape[1] >= proc._coordinate_count  # noqa: SLF001 - processor's empty shape contract
        ):
            return False
        keep_mask = self._run_bbox_filter(proc, data, shape)
        if not isinstance(bboxes_before, np.ndarray) or keep_mask is None:
            return False
        bboxes = data["bboxes"]
        count = len(bboxes_before)
        if has_masks and self._align_bound_masks(data, binding, bboxes, count, keep_mask):
            return True
        return len(bboxes) != count

    def _align_bound_masks(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
        bboxes: np.ndarray,
        boxes_before_filter: int,
        keep_mask: np.ndarray | None = None,
    ) -> bool:
        """Select masks once after transform and processor filtering, if any rows were removed."""
        bound_mask = self._bound_mask_with_instance_axis(data, binding)
        if bound_mask is None:
            return False
        masks, axis = bound_mask
        mask_count = masks.shape[axis]
        if mask_count > boxes_before_filter:
            # A transform dropped boxes before the processor. Their IDs still index the original masks.
            indices = bboxes[:, -1].astype(np.intp)
            indices = indices[(indices >= 0) & (indices < mask_count)]
        elif mask_count == boxes_before_filter and len(bboxes) < boxes_before_filter and keep_mask is not None:
            indices = keep_mask
        else:
            return False
        key = "masks" if "masks" in binding else "mask"
        data[key] = self._index_axis(masks, indices, axis)
        return True

    def _run_bbox_filter(
        self,
        proc: "BboxProcessor",
        data: dict[str, Any],
        shape: tuple[int, ...],
    ) -> np.ndarray | None:
        """Run `BboxProcessor.filter_with_keep_mask` on every matching field in `data`,
        write back the filtered bboxes, return the canonical `"bboxes"` keep-mask only.

        Only the canonical `"bboxes"` field's keep-mask is returned: instance binding lives
        on the primary instances, and `additional_targets`-aliased bbox arrays describe a
        SEPARATE coordinate space whose survival decision must not drive masks/keypoints
        belonging to the primary `"bboxes"` row order.
        """
        keep_mask: np.ndarray | None = None
        for data_name, data_value in data.items():
            if data_name in proc.data_fields or (
                data_name in self._additional_targets and self._additional_targets[data_name] in proc.data_fields
            ):
                filtered, current_keep_mask = proc.filter_with_keep_mask(
                    data_value,
                    cast("tuple[int, int, int]", shape),
                )
                data[data_name] = filtered
                if data_name == "bboxes":
                    keep_mask = current_keep_mask
        return keep_mask

    def _drop_instances_with_empty_bound_masks(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
    ) -> bool:
        """Remove bbox-bound instances whose transformed masks contain no non-zero pixels, including their bboxes,
        labels, and keypoints.
        """
        bboxes = data.get("bboxes")
        if not isinstance(bboxes, np.ndarray) or bboxes.shape[0] == 0:
            return False

        keep_mask = self._nonempty_bound_mask_rows(data, binding, bboxes.shape[0])
        if keep_mask is None or keep_mask.all():
            return False

        instance_axis = 0 if "masks" in binding else self._mask_instance_axis(data, data.get("mask"))
        if instance_axis is None:
            return False

        data["bboxes"] = bboxes[keep_mask]
        if "masks" in binding:
            data["masks"] = self._index_axis(data["masks"], keep_mask, instance_axis)
        else:
            data["mask"] = self._index_axis(data["mask"], keep_mask, instance_axis)

        return True

    def _nonempty_bound_mask_rows(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
        instance_count: int,
    ) -> np.ndarray | None:
        """Return one boolean per bound instance indicating whether its transformed mask contains at least one non-zero
        pixel after augmentation.
        """
        if "masks" in binding:
            masks = data.get("masks")
            if isinstance(masks, np.ndarray) and len(masks) == instance_count:
                axes = tuple(range(1, masks.ndim))
                # For uint8, `max` is vectorized and `any` is not.
                if masks.dtype == np.uint8 and masks.size:
                    return masks.max(axis=axes) != 0
                return np.any(masks, axis=axes)
        elif "mask" in binding:
            mask = data.get("mask")
            if isinstance(mask, np.ndarray) and mask.ndim >= 3 and mask.shape[-1] == instance_count:
                # Reducing a few interleaved channels is slow in NumPy; splitting stops paying off with many.
                if mask.dtype == np.uint8 and mask.ndim == 3 and 1 < instance_count <= 16 and mask.size:
                    return np.array([cv2.hasNonZero(plane) for plane in cv2.split(mask)])
                return np.any(mask, axis=tuple(range(mask.ndim - 1)))

        mask_with_axis = self._bound_mask_with_instance_axis(data, binding, instance_count)
        if mask_with_axis is None:
            return None

        mask, instance_axis = mask_with_axis
        mask_array = tensor_to_numpy_storage(mask)
        reduction_axes = tuple(axis for axis in range(mask_array.ndim) if axis != instance_axis % mask_array.ndim)
        return np.any(mask_array, axis=reduction_axes)

    def _bound_mask_with_instance_axis(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
        instance_count: int | None = None,
    ) -> tuple[Any, int] | None:
        """Locate the bound mask container and identify its instance axis across NumPy layouts and terminal CPU
        tensors produced by `ToTensorV2` for aligned filtering.
        """
        if "masks" in binding:
            masks = data.get("masks")
            if (
                masks is not None
                and isinstance(masks, (np.ndarray, torch.Tensor))
                and (instance_count is None or len(masks) == instance_count)
            ):
                return masks, 0
        elif "mask" in binding and (mask := data.get("mask")) is not None:
            instance_axis = self._mask_instance_axis(data, mask)
            if instance_axis is not None and (instance_count is None or mask.shape[instance_axis] == instance_count):
                return mask, instance_axis
        return None

    def _mask_instance_axis(self, data: dict[str, Any], mask: Any) -> int | None:
        """Identify whether a packed instance mask stores instances on the trailing NumPy axis or the leading axis
        produced by transposed tensor output.
        """
        if not isinstance(mask, (np.ndarray, torch.Tensor)) or mask.ndim < 3:
            return None
        if isinstance(mask, np.ndarray):
            return -1

        shape = get_shape(data)
        spatial_shape = tuple(shape[:2])
        trailing_layout = tuple(mask.shape[:2]) == spatial_shape
        leading_layout = tuple(mask.shape[-2:]) == spatial_shape
        if trailing_layout and not leading_layout:
            return -1
        if leading_layout and not trailing_layout:
            return 0
        if trailing_layout and leading_layout:
            configured_axis = self._configured_tensor_mask_instance_axis(self.transforms)
            return -1 if configured_axis is None else configured_axis
        return None

    @staticmethod
    def _configured_tensor_mask_instance_axis(transforms: Sequence[Any]) -> int | None:
        """Inspect nested transforms to disambiguate whether terminal ToTensorV2 places packed mask instances on the
        leading or trailing axis.
        """
        for transform in reversed(transforms):
            transform_type = type(transform)
            is_to_tensor_v2 = any(
                base_type.__name__ == "ToTensorV2" and base_type.__module__ == "albumentations.pytorch.transforms"
                for base_type in transform_type.__mro__
            )
            if is_to_tensor_v2:
                return 0 if transform.transpose_mask else -1
            nested_transforms = getattr(transform, "transforms", None)
            if isinstance(nested_transforms, Sequence):
                nested_axis = BaseCompose._configured_tensor_mask_instance_axis(nested_transforms)
                if nested_axis is not None:
                    return nested_axis
        return None

    @staticmethod
    def _index_axis(array: Any, index: Any, axis: int) -> Any:
        """Select instance rows or channels along one axis while preserving the input array type and using safe index
        tensors for PyTorch values.
        """
        if isinstance(array, torch.Tensor) and isinstance(index, np.ndarray):
            if np.issubdtype(index.dtype, np.bool_):
                index = np.flatnonzero(index)
            if any(stride < 0 for stride in index.strides):
                index = np.ascontiguousarray(index)
            index_tensor = torch.as_tensor(index, dtype=torch.long, device=array.device)
            return array.index_select(axis % array.ndim, index_tensor)
        selection = [slice(None)] * array.ndim
        selection[axis] = index
        return array[tuple(selection)]

    def _validate_transforms(self, transforms: Sequence[Any]) -> None:
        """Validate that composition operators receive only transform leaves, preserving graph-edit semantics and
        preventing invalid children during composition.

        Args:
            transforms (Sequence[Any]): Objects to validate in configured order.

        Raises:
            TypeError: If any element is not a BasicTransform instance.

        """
        for t in transforms:
            if not isinstance(t, BasicTransform):
                raise TypeError(
                    f"All elements must be instances of BasicTransform, got {type(t).__name__}",
                )

    def _combine_transforms(self, other: TransformType | TransformsSeqType, *, prepend: bool = False) -> "BaseCompose":
        """Combine transforms with the current compose. Prepends or appends other; returns new
        instance via _create_new_instance. Validates with _validate_transforms.

        Args:
            other (TransformType | TransformsSeqType): Transform or sequence of transforms to combine
            prepend (bool): If True, prepend other to the beginning; if False, append to the end

        Returns:
            BaseCompose: New compose instance with combined transforms

        Raises:
            TypeError: If other is not a valid transform or sequence of transforms

        """
        if isinstance(other, Sequence) and not isinstance(other, (str, bytes)):
            self._validate_transforms(other)
            other_list = list(other)
        else:
            other_list = [other]
            self._validate_transforms(other_list)

        new_transforms = [*other_list, *list(self.transforms)] if prepend else [*list(self.transforms), *other_list]

        return self._create_new_instance(new_transforms)

    def __add__(self, other: TransformType | TransformsSeqType) -> "BaseCompose":
        """Add transform(s) to the end of this compose. Returns new instance. Use +
        (e.g. compose + A.HorizontalFlip() or compose + [A.Blur(), A.Rotate()]).

        Args:
            other (TransformType | TransformsSeqType): Transform or sequence of transforms to append

        Returns:
            BaseCompose: New compose instance with transforms appended

        Raises:
            TypeError: If other is not a valid transform or sequence of transforms

        Examples:
            >>> import albumentations as A
            >>> compose = A.Compose([A.RandomBrightnessContrast()])
            >>> new_compose = compose + A.HorizontalFlip()
            >>> new_compose = compose + [A.HorizontalFlip(), A.VerticalFlip()]

        """
        return self._combine_transforms(other, prepend=False)

    def __radd__(self, other: TransformType | TransformsSeqType) -> "BaseCompose":
        """Add transform(s) to the beginning of this compose. Returns new instance. Use +
        with transform on left (e.g. A.RandomCrop(256,256) + compose).

        Args:
            other (TransformType | TransformsSeqType): Transform or sequence of transforms to prepend

        Returns:
            BaseCompose: New compose instance with transforms prepended

        Raises:
            TypeError: If other is not a valid transform or sequence of transforms

        Examples:
            >>> import albumentations as A
            >>> compose = A.Compose([A.RandomBrightnessContrast()])
            >>> new_compose = A.HorizontalFlip() + compose
            >>> new_compose = [A.HorizontalFlip(), A.VerticalFlip()] + compose

        """
        return self._combine_transforms(other, prepend=True)

    def __sub__(self, other: type[BasicTransform]) -> "BaseCompose | types.NotImplementedType":
        """Remove transform by class type. Removes first matching; returns new instance.
        Use - (e.g. compose - A.HorizontalFlip). Returns NotImplemented for other types.

        Removes the first transform in the compose that matches the provided transform class.

        Args:
            other (type[BasicTransform]): Transform class to remove (e.g., A.HorizontalFlip)

        Returns:
            BaseCompose | types.NotImplementedType: New compose instance with transform removed, or NotImplemented.

        Raises:
            ComposeTransformNotFoundError: If no transform of that type is found in the compose

        Note:
            If multiple transforms of the same type exist in the compose,
            only the first occurrence will be removed.

        Examples:
            >>> import albumentations as A
            >>> # Remove by transform class
            >>> compose = A.Compose([A.HorizontalFlip(), A.VerticalFlip()])
            >>> new_compose = compose - A.HorizontalFlip
            >>>
            >>> # With duplicates - only first occurrence removed
            >>> compose = A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(), A.HorizontalFlip(p=1.0)])
            >>> result = compose - A.HorizontalFlip  # Removes first HorizontalFlip (p=0.5)
            >>> len(result.transforms)  # VerticalFlip and the second HorizontalFlip remain
            2

        """
        # Return NotImplemented for unsupported operand types (Python data model convention)
        if not (isinstance(other, type) and issubclass(other, BasicTransform)):
            return NotImplemented

        # Find first transform of matching class
        new_transforms = list(self.transforms)
        for i, transform in enumerate(new_transforms):
            if type(transform) is other:
                new_transforms.pop(i)
                return self._create_new_instance(new_transforms)

        # No matching transform found
        class_name = other.__name__
        raise ComposeTransformNotFoundError(f"No transform of type {class_name} found in the compose pipeline")

    def _create_new_instance(self, new_transforms: TransformsSeqType) -> "BaseCompose":
        """Create new instance of same class with new transforms. Copies init params
        and random state from self. Called by __add__, __radd__, __sub__.

        Args:
            new_transforms (TransformsSeqType): List of transforms for the new instance

        Returns:
            BaseCompose: New instance of the same class

        """
        reconstruction_kwargs = self._get_reconstruction_kwargs()
        reconstruction_kwargs["transforms"] = new_transforms

        new_instance = self.__class__(**reconstruction_kwargs)

        # An unused unseeded instance has no stream to hand over; the new instance takes its own on first use.
        if self._rng_process_id is not None:
            new_instance.set_random_state(
                self.random_generator,
                self.py_random,
                runtime_context=self._rng_context,
                manual=self._manual_random_state,
            )
            # The handed-over sources are as final as this instance's, which a child process may not confirm yet.
            new_instance._rng_process_id = self._rng_process_id  # noqa: SLF001 - same configured-graph class

        return new_instance

    def _get_reconstruction_kwargs(self) -> dict[str, Any]:
        """Expose the constructor policy shared by serialization and graph edits, letting subclasses add behavior
        fields through one reconstruction contract.

        Subclasses extend this method with their class-specific policy. Both serialization
        and composition operators use this one projection.

        Returns:
            dict[str, Any]: Dictionary of initialization parameters

        """
        return {
            "p": self.p,
        }

    def __getstate__(self) -> dict[str, Any]:
        """Return portable configuration without locks or derived dispatch metadata, so workers rebuild their immutable
        plan rather than inherit runtime artifacts.

        The receiving process reconstructs immutable edge descriptors once instead
        of transporting call-time dispatch artifacts between workers.
        """
        state = self._get_invocation_pickle_state()
        state.pop("_compiled_children", None)
        state.pop("_lambda_graph_keys", None)
        state.pop("_graph_keys", None)
        state.pop("_runs_user_code", None)
        state.pop("_unactivated_basic_children", None)
        state.pop("_unactivated_compiled_graph", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore pickled compose objects and clear runtime worker context so the first worker
        call can resynchronize against the active DataLoader seed.
        """
        self._restore_invocation_pickle_state(state)
        self.transforms = tuple(self.transforms)
        self._compile_execution_plan()


class Compose(BaseCompose, HubMixin):
    """Compose multiple transforms sequentially. Supports bbox_params, keypoint_params,
    additional_targets, strict, seed; supports +, -, __radd__.

    This class allows you to chain multiple image augmentation transforms and apply them
    in a specified order. It also handles bounding box and keypoint transformations if
    the appropriate parameters are provided.

    The configured child order is frozen after construction. Mathematical operators create
    a new Compose with the requested child sequence while preserving bbox, keypoint, and
    additional-target policy.

    Args:
        transforms (Sequence[BasicTransform | BaseCompose]): Ordered transforms to apply. Compose stores an immutable
            tuple of this configuration.
        bbox_params (dict[str, Any] | BboxParams | None): Parameters for bounding box transforms.
            Can be a dict of params or a BboxParams object. Default is None.
        keypoint_params (dict[str, Any] | KeypointParams | None): Parameters for keypoint transforms.
            Can be a dict of params or a KeypointParams object. Default is None.
        additional_targets (dict[str, str] | None): A dictionary mapping additional target names
            to their types. For example, {'image2': 'image'}. Passing a spatial alias also
            requires passing its canonical target (`image` in this example). Default is None.
        semantic_mask_label_mappings (dict[str, dict[int, int]] | None): Label replacements applied to spatial mask
            targets when a realized transform emits a label-mapping event. The outer key is the emitted event name;
            `D4` and `SquareSymmetry` emit the corresponding base reflection event (`HorizontalFlip`, `VerticalFlip`,
            or `Transpose`) rather than their class name. Other transforms may emit their own events, such as
            `Flip3D`. The inner dictionary maps source class IDs to target class IDs. `Flip3D` emits its event for a
            realized reflection across an odd number of axes and remaps `mask3d`, `masks3d`, and their aliases, not 2D
            `mask` or `masks` targets. Default: None.
        p (float): Probability of applying all transforms. Should be in range [0, 1]. Default is 1.0.
        is_check_shapes (bool): If True, require matching spatial dimensions across raster targets and aliases.
            Set to False when the pipeline supports targets at different resolutions. Individual transforms
            can still require a shared spatial shape for their geometry. Bounding boxes and keypoints use
            the coordinate frame of the primary image or volume. Default is True.
        strict (bool): If True, enables strict mode which:
            1. Validates that all input keys are known/expected
            2. Validates that no transforms have invalid arguments
            3. Raises ValueError if any validation fails
            If False, these validations are skipped. Default is False.
        mask_interpolation (int | None): Interpolation method for mask transforms. When defined,
            it overrides the interpolation method specified in individual transforms. Default is None.
        seed (int | None): Controls reproducibility of random augmentations. Compose uses
            its own internal random state, completely independent from global random seeds.

            When seed is set (int):
            - Creates a fixed internal random state
            - Two Compose instances with the same seed and transforms will produce identical
              sequences of augmentations
            - Each call to the same Compose instance still produces random augmentations,
              but these sequences are reproducible between different Compose instances
            - Example: transform1 = A.Compose([...], seed=137) and
                      transform2 = A.Compose([...], seed=137) will produce identical sequences

            When seed is None (default):
            - Generates a new internal random state on each Compose creation
            - Different Compose instances will produce different sequences of augmentations
            - Example: transform = A.Compose([...])  # random results

            Important: Setting random seeds outside of Compose (like np.random.seed() or
            random.seed()) has no effect on augmentations as Compose uses its own internal
            random state.
        save_applied_params (bool): If True, saves the applied parameters of each transform. Default is False.
            You will need to use the `applied_transforms` key in the output dictionary to access the parameters.
        telemetry (bool): Enables usage statistics for product development. Set False to disable for this pipeline.
            Default is True. For collected data and global opt-out controls, see
            https://github.com/albumentations-team/AlbumentationsX/blob/main/docs/privacy.md.
        instance_binding (Sequence[str] | None): Targets that describe the same object in each
            `instances` item. Supported targets are `mask` or `masks`, `bboxes`, and `keypoints`.
            Compose transforms these targets together and removes all fields for an instance when
            its bbox fails bbox filtering. When masks and bboxes are bound, Compose also removes
            the instance if its transformed mask contains no non-zero pixels. Default is None.
        frame_binding (Sequence[str] | None): Declares how annotations are associated with the
            frames in `images`. Use `['images', 'masks']` when each frame has one mask, or
            `['images', 'frame_annotations']` when each frame has a dictionary of masks, bboxes,
            keypoints, labels, or bound `instances`. Frame counts must match. Default is None.

    Examples:
        >>> # Basic usage:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.zeros((300, 300, 3), dtype=np.uint8)
        >>> mask = np.zeros((300, 300), dtype=np.uint8)
        >>> transform = A.Compose([
        ...     A.RandomCrop(width=256, height=256),
        ...     A.HorizontalFlip(p=0.5),
        ...     A.RandomBrightnessContrast(p=0.2),
        ... ], seed=137)
        >>> transformed = transform(image=image)

        >>> # Swap left/right semantic-mask class IDs after a realized horizontal flip:
        >>> transform = A.Compose(
        ...     [A.HorizontalFlip(p=1.0)],
        ...     semantic_mask_label_mappings={"HorizontalFlip": {2: 3, 3: 2}},
        ... )
        >>> transformed = transform(image=image, mask=mask)

        >>> # Pipeline modification after initialization:
        >>> # Create initial pipeline with bbox support
        >>> base_transform = A.Compose([
        ...     A.HorizontalFlip(p=0.5),
        ...     A.RandomCrop(width=512, height=512)
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['labels']))
        >>>
        >>> # Add transforms using operators (bbox_params preserved)
        >>> extended = base_transform + A.RandomBrightnessContrast(p=0.3)
        >>> extended = base_transform + [A.Blur(), A.GaussNoise()]
        >>> extended = A.Resize(height=1024, width=1024) + base_transform
        >>>
        >>> # Remove transforms by class
        >>> pipeline = A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(), A.Rotate()])
        >>> without_flip = pipeline - A.HorizontalFlip  # Remove by class

    Note:
        - Input containers and ranks are checked on every call. is_check_shapes controls cross-target alignment.
        - When bbox_params or keypoint_params are provided, it sets up the corresponding processors.
        - The transform can handle additional targets specified in the additional_targets dictionary.
        - Semantic-mask mappings replace class IDs simultaneously, so paired swaps do not overwrite one another.
          Unmapped labels stay unchanged. For D4/SquareSymmetry, configure the realized reflection name:
          `HorizontalFlip`, `VerticalFlip`, or `Transpose`; identity and rotations do not remap labels.
          `Flip3D` emits its mapping event only when the realized reflection includes an odd number of axes.
        - Configure semantic-mask mappings only when the transformed and relabeled sample remains valid for your
          domain. Compose applies the declared mapping but cannot verify its semantic truth.
        - When strict mode is enabled, it performs additional validation to ensure data and transform
          configuration correctness.
        - Pipeline modification operators (+, -, __radd__) preserve all Compose parameters including
          bbox_params, keypoint_params, additional_targets, and other configuration settings.
        - All operators return new Compose instances without modifying the original pipeline.
        - Concurrent calls to one Compose instance, including `run_with_trace()`, keep all mutable execution
          state in separate invocations. A short root-only seed reservation establishes each caller's private
          random streams; pass `invocation_seed` when a sample must be independent of reservation order.
        - Seeding, worker, concurrency, failure, and replay guarantees are defined in
          https://github.com/albumentations-team/AlbumentationsX/blob/main/docs/determinism.md.

    """

    _filters_annotations_during_dispatch = True

    def __init__(
        self,
        transforms: TransformsSeqType,
        bbox_params: dict[str, Any] | BboxParams | None = None,
        keypoint_params: dict[str, Any] | KeypointParams | None = None,
        additional_targets: dict[str, str] | None = None,
        p: float = 1.0,
        is_check_shapes: bool = True,
        strict: bool = False,
        mask_interpolation: int | None = None,
        seed: int | None = None,
        save_applied_params: bool = False,
        telemetry: bool = True,
        instance_binding: Sequence[str] | None = None,
        frame_binding: Sequence[str] | None = None,
        semantic_mask_label_mappings: dict[str, dict[int, int]] | None = None,
    ):
        self._frame_binding = self._setup_frame_binding(frame_binding)
        super().__init__(
            transforms=transforms,
            p=p,
            mask_interpolation=mask_interpolation,
            seed=seed,
            save_applied_params=save_applied_params,
        )

        self.telemetry = telemetry
        self._resolve_processors(bbox_params, keypoint_params)

        for proc in self.processors.values():
            proc.ensure_transforms_valid(self.transforms)

        # Frame annotations and added instances need one stacked mask per instance, not packed channels.
        requested_binding = instance_binding
        stacks_masks = self._frame_binding == ("images", "frame_annotations") or self._adds_instances
        # With both names present the list stays as given, and validation rejects it.
        rewrite = stacks_masks and instance_binding is not None and "masks" not in instance_binding
        if rewrite:
            instance_binding = ["masks" if name == "mask" else name for name in cast("Sequence[str]", instance_binding)]
        self._unpacks_instance_masks = (
            self._adds_instances and self._frame_binding is None and "mask" in (requested_binding or ())
        )
        self._instance_binding = self._setup_instance_binding(instance_binding)
        self._requested_instance_binding = None if requested_binding is None else tuple(sorted(set(requested_binding)))
        if self._frame_binding == ("images", "masks") and self._instance_binding is not None:
            raise ValueError("instance_binding with frame_binding requires per-frame `frame_annotations`")

        self._shared_label_fields = self._find_shared_label_fields()
        self.add_targets(additional_targets)
        normalized_mask_mappings = _normalize_semantic_mask_label_mappings(semantic_mask_label_mappings)
        self.semantic_mask_label_mappings = normalized_mask_mappings
        self._set_semantic_mask_label_mappings_for_transforms(self.transforms, normalized_mask_mappings)
        if not self.transforms:  # if no transforms -> do nothing, all keys will be available
            self._available_keys.update(AVAILABLE_KEYS)
        self._available_keys.add("user_data")
        if self._instance_binding:
            self._available_keys.add("instances")
        if self._frame_binding == ("images", "frame_annotations"):
            self._available_keys.add("frame_annotations")

        self.strict = strict
        self.is_check_shapes = is_check_shapes
        self.check_each_transform = tuple(  # processors that check after each transform
            proc for proc in self.processors.values() if getattr(proc.params, "check_each_transform", False)
        )
        self._mark_nested_composes(self.transforms)
        self._tensor_metadata_keys = self._declared_tensor_metadata_keys(self.transforms)
        self._has_tensor_terminal = self._contains_tensor_terminal(self.transforms)

        self.save_applied_params = save_applied_params

        self._maybe_send_telemetry(telemetry)

    def _find_shared_label_fields(self) -> tuple[str, ...]:
        """Return the label fields that both `bbox_params` and `keypoint_params` read."""
        if len(self.processors) < 2:
            return ()
        bbox_fields, keypoint_fields = (processor.params.label_fields or () for processor in self.processors.values())
        return tuple(field for field in bbox_fields if field in keypoint_fields)

    @staticmethod
    def _setup_frame_binding(frame_binding: Sequence[str] | None) -> tuple[str, str] | None:
        if frame_binding is None:
            return None
        binding = tuple(frame_binding)
        if binding not in _VALID_FRAME_BINDINGS:
            allowed = [list(pair) for pair in sorted(_VALID_FRAME_BINDINGS)]
            raise ValueError(f"frame_binding must be one of {allowed}, got {list(binding)}")
        return binding

    def _set_semantic_mask_label_mappings_for_transforms(
        self,
        transforms: TransformsSeqType,
        mappings: dict[str, dict[int, int]] | None,
    ) -> None:
        effective_mappings = mappings or {}
        for transform in transforms:
            if isinstance(transform, DualTransform):
                transform.set_semantic_mask_label_mappings(effective_mappings)
            elif isinstance(transform, Compose):
                if transform.semantic_mask_label_mappings is None:
                    self._set_semantic_mask_label_mappings_for_transforms(transform.transforms, mappings)
            elif isinstance(transform, BaseCompose):
                self._set_semantic_mask_label_mappings_for_transforms(transform.transforms, mappings)

    def _resolve_processors(
        self,
        bbox_params: dict[str, Any] | BboxParams | None,
        keypoint_params: dict[str, Any] | KeypointParams | None,
    ) -> None:
        if bbox_params is not None:
            if isinstance(bbox_params, dict):
                if "coord_format" not in bbox_params:
                    raise ValueError("bbox_params must include coord_format, for example 'pascal_voc'")
                b_params = BboxParams(**bbox_params)
            elif isinstance(bbox_params, BboxParams):
                b_params = bbox_params
            else:
                raise TypeError(f"bbox_params must be a dict or BboxParams, got {type(bbox_params).__name__}")
            self.processors["bboxes"] = BboxProcessor(b_params)

        if keypoint_params is not None:
            if isinstance(keypoint_params, dict):
                if "coord_format" not in keypoint_params:
                    raise ValueError("keypoint_params must include coord_format, for example 'xy'")
                k_params = KeypointParams(**keypoint_params)
            elif isinstance(keypoint_params, KeypointParams):
                k_params = keypoint_params
            else:
                raise TypeError(
                    f"keypoint_params must be a dict or KeypointParams, got {type(keypoint_params).__name__}",
                )
            self.processors["keypoints"] = KeypointsProcessor(k_params)

    def _maybe_send_telemetry(self, telemetry: bool) -> None:
        if not (self.main_compose and settings.telemetry_enabled):
            return
        with contextlib.suppress(Exception):
            client = get_telemetry_client()
            # An opted-out pipeline reaches the client, which drops it, without paying for collection.
            telemetry_data = {**get_environment_info(), **collect_pipeline_info(self)} if telemetry else {}
            client.track_compose_init(telemetry_data, telemetry=telemetry)

    @property
    def strict(self) -> bool:
        """Get the current strict mode setting. When True, validates input keys and transform
        arguments; raises ValueError on invalid args. Read-only.

        Returns:
            bool: True if strict mode is enabled, False otherwise.

        """
        return self._strict

    @strict.setter
    def strict(self, value: bool) -> None:
        if value:
            # Only validate when enabling strict mode
            self._validate_strict()
        self._strict = value

    def _validate_strict(self) -> None:
        """Validate no transforms have invalid arguments when strict is enabled. Recursively
        checks invalid_args; raises ValueError if any non-empty.
        """

        def check_transform(transform: TransformType) -> None:
            if isinstance(transform, BasicTransform) and transform.invalid_args:
                message = (
                    f"Argument(s) '{', '.join(transform.invalid_args)}' "
                    f"are not valid for transform {transform.__class__.__name__}"
                )
                if transform.invalid_args_hints:
                    message += f". {transform.invalid_args_hints.rstrip()}"
                raise ValueError(message)
            if isinstance(transform, BaseCompose):
                for t in transform.transforms:
                    check_transform(t)

        for transform in self.transforms:
            check_transform(transform)

    def _setup_instance_binding(self, instance_binding: Sequence[str] | None) -> frozenset[str] | None:
        self._bbox_label_map: dict[str, str] = {}
        self._kp_label_map: dict[str, str] = {}
        if instance_binding is None:
            return None
        targets = frozenset(instance_binding)
        self._validate_instance_binding_targets(targets)
        self._apply_bbox_instance_binding(targets)
        self._apply_keypoints_instance_binding(targets)
        return targets

    def _validate_instance_binding_targets(self, targets: frozenset[str]) -> None:
        if len(targets) < 2:
            raise ValueError("instance_binding must contain at least 2 targets")
        invalid = targets - _VALID_INSTANCE_BINDING_TARGETS
        if invalid:
            raise ValueError(
                f"Invalid instance_binding targets: {invalid}. "
                f"Valid targets: {sorted(_VALID_INSTANCE_BINDING_TARGETS)}",
            )
        if "mask" in targets and "masks" in targets:
            raise ValueError("instance_binding cannot contain both 'mask' and 'masks'")
        if "bboxes" in targets and "bboxes" not in self.processors:
            raise ValueError("bbox_params must be set when 'bboxes' is in instance_binding")
        if "keypoints" in targets and "keypoints" not in self.processors:
            raise ValueError("keypoint_params must be set when 'keypoints' is in instance_binding")

    def _apply_bbox_instance_binding(self, targets: frozenset[str]) -> None:
        if "bboxes" not in targets:
            return
        bbox_proc = self.processors["bboxes"]
        if not isinstance(bbox_proc, BboxProcessor):
            msg = "expected bbox processor"
            raise TypeError(msg)
        bbox_proc.binds_instance_masks = "masks" in targets
        bbox_proc.params = copy.deepcopy(bbox_proc.params)
        bbox_params = bbox_proc.params
        user_fields = list(bbox_params.label_fields or [])
        internal_fields = [f"_ibl_bbox_{f}" for f in user_fields]
        self._bbox_label_map = dict(zip(internal_fields, user_fields, strict=True))
        internal_fields.append(_BBOX_INSTANCE_ID)
        bbox_params.label_fields = internal_fields

    def _apply_keypoints_instance_binding(self, targets: frozenset[str]) -> None:
        if "keypoints" not in targets:
            return
        kp_proc = self.processors["keypoints"]
        if not isinstance(kp_proc, KeypointsProcessor):
            msg = "expected keypoints processor"
            raise TypeError(msg)
        kp_proc.params = copy.deepcopy(kp_proc.params)
        kp_params = kp_proc.params
        user_fields = list(kp_params.label_fields or [])
        internal_fields = [f"_ibl_kp_{f}" for f in user_fields]
        self._kp_label_map = dict(zip(internal_fields, user_fields, strict=True))
        user_to_internal = {user_name: internal_name for internal_name, user_name in self._kp_label_map.items()}
        kp_params.label_mapping = self._remap_label_mapping_fields(kp_params.label_mapping, user_to_internal)
        internal_fields.append(_KP_INSTANCE_ID)
        kp_params.label_fields = internal_fields
        kp_params.remove_invisible = False
        kp_params.check_each_transform = False

    @staticmethod
    def _remap_label_mapping_fields(
        label_mapping: dict[str, dict[str, dict[Any, Any]]] | None,
        field_map: dict[str, str],
    ) -> dict[str, dict[str, dict[Any, Any]]]:
        """Return a label_mapping copy with label-field keys renamed through field_map while preserving
        transform-specific mappings for each configured transform.

        Instance binding temporarily rewrites user keypoint label fields such as "name" to
        internal fields such as "_ibl_kp_name". The public label_mapping should still use the
        user field names, so Compose translates them when entering and leaving the bound path.
        """
        if not label_mapping:
            return {}
        return {
            transform_name: {field_map.get(field_name, field_name): mapping for field_name, mapping in fields.items()}
            for transform_name, fields in label_mapping.items()
        }

    def _mark_nested_composes(self, transforms: TransformsSeqType) -> None:
        """Keep the nesting marker for telemetry. Only the call entry point determines the execution boundary."""
        for transform in transforms:
            if isinstance(transform, Compose):
                transform.main_compose = False
            elif isinstance(transform, BaseCompose):
                self._mark_nested_composes(transform.transforms)

    def __call__(
        self,
        *args: Any,
        force_apply: bool = False,
        invocation_seed: int | None = None,
        **data: Any,
    ) -> dict[str, Any]:
        """Apply transformations with worker seed sync. Runs preprocess, each transform in
        order, check_data_post_transform, postprocess.

        Args:
            *args (Any): Positional arguments are not supported.
            force_apply (bool): Whether to apply transforms regardless of probability. Default: False.
            invocation_seed (int | None): Optional sample-keyed seed for this root invocation.
            **data (Any): Dict with data to transform.

        Returns:
            dict[str, Any]: Dictionary with transformed data.

        Raises:
            TypeError: If positional arguments are provided.

        """
        if args:
            msg = "You have to pass data to augmentations as named arguments, for example: aug(image=image)"
            raise TypeError(msg)
        return self._execute_root(
            data,
            force_apply=force_apply,
            invocation_seed=invocation_seed,
        )

    def _execute_root(
        self,
        data: dict[str, Any],
        *,
        force_apply: bool,
        invocation_seed: int | None,
        trace: _ExecutionTrace | None = None,
    ) -> dict[str, Any]:
        """Run the shared root boundary for ordinary and traced calls."""
        # Public calls never expose a completed observation from an earlier sample,
        # including when input validation fails before an invocation can open.
        clear_completed_observation()
        tensor_boundary_state = self._prepare_root_input(data)
        if self.save_applied_params:
            data["applied_transforms"] = []
        may_skip = not force_apply and self.p < 1.0
        preprocess_before_draw = may_skip and (
            bool(self._configured_processors)
            or self._instance_binding is not None
            or self._frame_binding == ("images", "frame_annotations")
        )
        if may_skip and self.p == 0.0 and not preprocess_before_draw:
            if trace is not None:
                self._emit_skipped_trace_subtree(trace, self, (), _TRACE_STATUS_SKIPPED_PROBABILITY)
            return data if type(self) is Compose else self._finish_root(data, applied=False)
        if (
            not self.transforms
            and not may_skip
            and trace is None
            and type(self) is Compose
            and not self._configured_processors
            and self._instance_binding is None
            and self._frame_binding is None
        ):
            return data
        ambient = get_current_invocation()
        standalone_fast = (
            trace is None
            and type(self) is Compose
            and self._unactivated_compiled_graph
            and not self.replay_mode
            and not self.save_applied_params
            and "applied_transforms" not in data
            and not self._configured_processors
            and not self._instance_binding
            and not tensor_boundary_state.has_tensor_inputs
            and not tensor_boundary_state.needs_numpy_channel_axis
        )
        if standalone_fast and ambient is None:
            context = self._new_invocation_context(
                collect_applied=False,
                invocation_seed=invocation_seed,
                prime_py_random=may_skip,
            )
            context.has_tensor_inputs = False
            context.vector_fields_validated = True
            if not self._should_apply_in_context(context, force_apply=force_apply):
                return data
            run = (
                self._apply_unactivated_user_code
                if self._runs_user_code
                else self._apply_unactivated_compiled_transforms
            )
            return run(data, context)

        context = self._new_invocation_context(
            collect_applied=True if trace is not None else None,
            invocation_seed=invocation_seed,
            # Replay reads the recorded decision without claiming a DataLoader worker stream.
            prime_py_random=may_skip and not preprocess_before_draw and not self.replay_mode,
        )
        context.has_tensor_inputs = tensor_boundary_state.has_tensor_inputs
        context.vector_fields_validated = True
        context.trace_session = trace
        if trace is not None and trace.context.observer is not None:
            trace.context.observer = wrap_observer(trace.context.observer)
        if self._instance_binding and "bboxes" in self._instance_binding:
            context.compose_state(self).annotation_policy = self
        elif self._instance_binding and "keypoints" in self._instance_binding:
            context.keypoints_bound_to_masks = True
        scope = lambda_callback_scope(ambient) if ambient is not None and ambient.lambda_callback_active else None
        with context if scope is None else self._independent_lambda_call(context, scope, standalone_fast):
            return self._execute_with_preprocessing(
                data,
                tensor_boundary_state,
                context,
                force_apply=force_apply,
                preprocess_before_draw=preprocess_before_draw,
            )

    @contextlib.contextmanager
    def _independent_lambda_call(
        self, context: InvocationContext, scope: _LambdaCallbackScope, standalone_fast: bool
    ) -> Generator[None, None, None]:
        """Restore the caller's binding and propagate identities without forwarding configured observations."""
        # An eligible ordinary pipeline would leave its last direct result in the completed slot.
        try:
            with (
                bind_lambda_call(context, None) if standalone_fast and self._lambda_graph_keys is not None else context
            ):
                yield
        finally:
            register_returned_helpers(scope, context)

    def _execute_with_preprocessing(
        self,
        data: dict[str, Any],
        tensor_boundary_state: _TensorBoundaryState,
        invocation: InvocationContext,
        *,
        force_apply: bool,
        preprocess_before_draw: bool,
    ) -> dict[str, Any]:
        prepared_data = data
        if preprocess_before_draw:
            # A skipped call returns the original targets, including unconverted annotations.
            prepared_data = data.copy()
            self.preprocess(prepared_data, tensor_boundary_state)
        if not self._should_apply_in_context(invocation, force_apply=force_apply):
            self._emit_trace_skip(invocation.trace_session, _TRACE_STATUS_SKIPPED_PROBABILITY)
            return self._finish_root(data, applied=False)
        if not preprocess_before_draw:
            self.preprocess(prepared_data, tensor_boundary_state)
        result = self._finish_root(self._apply_children(prepared_data, invocation), applied=True)
        if tensor_boundary_state.annotation_targets:
            self._restore_tensor_annotations(result, tensor_boundary_state)
        self._emit_trace_composition(invocation.trace_session)
        return result

    def _finish_root(self, data: dict[str, Any], *, applied: bool) -> dict[str, Any]:
        """Keep the root's probability decision independent of the public postprocess hook."""
        return self.postprocess(data) if applied else data

    def apply_in_invocation(
        self,
        invocation: InvocationContext,
        /,
        *args: Any,
        force_apply: bool,
        **data: Any,
    ) -> dict[str, Any]:
        """Execute a child Compose inside its parent root boundary, sharing invocation state without a
        second public preprocessing, validation, or postprocessing phase.

        This is intentionally separate from :meth:`__call__`: it does focused nested
        validation and graph dispatch only. It never opens processors, representation
        bridges, grayscale normalization, or a second finalization boundary.
        """
        if args:
            msg = "You have to pass data to augmentations as named arguments, for example: aug(image=image)"
            raise TypeError(msg)
        self.validate_nested_boundary(data, invocation)
        trace = invocation.trace_session
        if not self._should_apply_in_context(invocation, force_apply=force_apply):
            self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_PROBABILITY)
            return data
        result = self._apply_children(data, invocation)
        self._emit_trace_composition(trace)
        return result

    def _apply_unactivated_compiled_transforms(
        self,
        data: dict[str, Any],
        invocation: InvocationContext,
    ) -> dict[str, Any]:
        """Run a compiled native graph without ContextVar activation when each node already receives all call-local
        sampling and execution state explicitly.

        Eligibility proves that the call has no Tensor bridge, grayscale repair,
        processors, instance binding, observation, or trace state. Built-in leaves
        and containers receive `invocation` directly, so activating it would only
        add two `ContextVar` operations and make repeated training slower.
        """
        if self._unactivated_basic_children is not None:
            for transform in self._unactivated_basic_children:
                data = transform.apply_in_invocation(invocation, force_apply=False, **data)
            return data
        return self._apply_unactivated_children(self, data, invocation)

    def _apply_unactivated_user_code(
        self,
        data: dict[str, Any],
        context: InvocationContext,
    ) -> dict[str, Any]:
        """Bind the invocation so that user code reads the pipeline's stream through `self.py_random`. Like `with
        context` on a call that observes nothing, it leaves no completed helper result behind, on success or failure.
        """
        token = bind_invocation(context)
        try:
            return self._apply_unactivated_compiled_transforms(data, context)
        finally:
            clear_completed_observation()
            unbind_invocation(context, token)

    def _should_apply_in_context(self, context: InvocationContext, *, force_apply: bool) -> bool:
        """Evaluates root probability against the call-local Python stream, so concurrent calls never read a configured
        shared generator before the context becomes active.
        """
        if force_apply:
            return True
        if self.replay_mode:
            return self._replay_applied(context)
        if self.p >= 1.0:
            return True
        return self.p > 0.0 and context.py_random.random() < self.p

    def validate_nested_boundary(self, data: dict[str, Any], invocation: InvocationContext | None = None) -> None:
        """Runs nested policy validation without a second boundary, preserving root Tensor conversion and preprocessing
        while checking aliases and shape consistency.
        """
        if self._additional_targets:
            self._validate_additional_target_sources(data)
        if self.is_check_shapes:
            self._validate_spatial_inputs(data, invocation, nested=True)

    def run_with_trace(
        self,
        *,
        options: TraceOptions | None = None,
        force_apply: bool = False,
        invocation_seed: int | None = None,
        **data: Any,
    ) -> TraceResult:
        """Apply this pipeline once and return normal output plus per-node records, keeping tracing local so ordinary
        execution retains its existing behavior.

        Args:
            options (TraceOptions | None): Per-call trace configuration that is never serialized with the pipeline.
            force_apply (bool): Apply this compose regardless of its probability.
            invocation_seed (int | None): Optional sample-keyed seed for this root invocation.
            **data (Any): Named targets accepted by :meth:`__call__`.

        Returns:
            TraceResult: Final targets and, unless observer-only mode was selected, trace records.

        """
        options = TraceOptions() if options is None else options
        self._validate_trace_options(options, data)
        trace = _ExecutionTrace(options)
        result = self._execute_root(
            data,
            force_apply=force_apply,
            invocation_seed=invocation_seed,
            trace=trace,
        )
        return trace.finish(result)

    def _validate_trace_options(self, options: TraceOptions, data: dict[str, Any]) -> None:
        known_targets = set(data) | self._available_keys | set(AVAILABLE_KEYS)
        unknown_targets = set(options.snapshot_targets).difference(known_targets)
        if unknown_targets:
            # This rejection happens before _execute_root clears completed observations.
            clear_completed_observation()
            unknown = ", ".join(sorted(unknown_targets))
            raise ValueError(f"Unknown trace snapshot targets: {unknown}")

    def _invocation_state(self) -> ComposeInvocationState:
        """Returns mutable normalization and instance-binding state for this Compose, keeping temporary target
        restoration details out of configuration.
        """
        invocation = get_current_invocation()
        if invocation is None:
            msg = "Compose execution state requires an active invocation"
            raise RuntimeError(msg)
        return invocation.compose_state(self)

    def _prepare_root_input(self, data: dict[str, Any]) -> _TensorBoundaryState:
        """Validate inputs and identify required conversions before drawing randomness."""
        if (
            len(data) == 1
            and self._frame_binding is None
            and not self._additional_targets
            and isinstance(image := data.get("image"), np.ndarray)
        ):
            if image.ndim == 3:
                return _EMPTY_TENSOR_BOUNDARY_STATE
            if image.ndim == 2:
                return _NUMPY_CHANNEL_AXIS_BOUNDARY_STATE

        if self._additional_targets:
            self._validate_additional_target_sources(data)
        has_frame_tensors = (
            self._validate_frame_binding_data(data)
            if self._frame_binding is not None or "frame_annotations" in data
            else False
        )
        tensor_boundary_state = self._validate_tensor_inputs(data, has_frame_tensors)
        self._validate_data_keys(data)
        needs_channel_axis = self._validate_spatial_inputs(data)
        if needs_channel_axis and not tensor_boundary_state.has_tensor_inputs:
            return _NUMPY_CHANNEL_AXIS_BOUNDARY_STATE
        return tensor_boundary_state

    def _validate_frame_binding_data(
        self,
        data: Mapping[str, Any],
    ) -> bool:
        if self._frame_binding is None:
            if "frame_annotations" in data:
                raise ValueError("`frame_annotations` requires Compose(frame_binding=['images', 'frame_annotations'])")
            return False

        image_name, annotation_name = self._frame_binding
        self._validate_frame_binding_target_keys(data, annotation_name, (image_name, annotation_name))
        self._validate_frame_binding_alias_lengths(data, (image_name, annotation_name))
        annotations = data.get(annotation_name)
        if annotations is None:
            return False

        has_frame_tensors = self._validate_frame_binding_annotation_type(annotation_name, annotations)
        images = data.get(image_name)
        if images is None:
            raise ValueError(f"`{annotation_name}` requires `{image_name}`")
        if not isinstance(images, (np.ndarray, torch.Tensor)):
            raise TypeError("`images` must be a NumPy array or torch.Tensor")
        if len(images) != len(annotations):
            raise ValueError(
                f"frame binding requires `{image_name}` and `{annotation_name}` to have the same length; "
                f"got {len(images)} and {len(annotations)}",
            )
        return has_frame_tensors

    def _validate_frame_binding_alias_lengths(
        self,
        data: Mapping[str, Any],
        frame_binding: tuple[str, str],
    ) -> None:
        for alias, target in self._additional_targets.items():
            if target not in frame_binding or alias not in data:
                continue
            value = data[alias]
            if not isinstance(value, (np.ndarray, torch.Tensor)):
                raise TypeError(f"frame-bound alias `{alias}` must be a NumPy array or torch.Tensor")
            canonical_value = data.get(target)
            if canonical_value is not None and len(value) != len(canonical_value):
                raise ValueError(
                    f"frame binding alias `{alias}` for `{target}` must have the same length; "
                    f"got {len(value)} and {len(canonical_value)}",
                )

    def _validate_frame_binding_target_keys(
        self,
        data: Mapping[str, Any],
        annotation_name: str,
        frame_binding: tuple[str, str],
    ) -> None:
        other_annotation_name = "frame_annotations" if annotation_name == "masks" else "masks"
        if other_annotation_name in data:
            raise ValueError(
                f"`{other_annotation_name}` is not part of frame_binding {list(frame_binding)}; "
                "put per-frame annotations inside `frame_annotations`",
            )
        unbound_target_names = {"mask", "bboxes", "keypoints", "instances"}
        if annotation_name == "frame_annotations":
            unbound_target_names.add("masks")
        for processor in self.processors.values():
            unbound_target_names.update(processor.data_fields)
        unbound = unbound_target_names.intersection(data)
        unbound.update(
            alias
            for alias, target in self._additional_targets.items()
            if target in unbound_target_names and alias in data
        )
        if unbound:
            raise ValueError(
                f"put frame-aligned targets inside `{annotation_name}`; unbound top-level targets: {sorted(unbound)}",
            )

    def _validate_frame_binding_annotation_type(
        self,
        annotation_name: str,
        annotations: Any,
    ) -> bool:
        if annotation_name != "frame_annotations":
            if not isinstance(annotations, (np.ndarray, torch.Tensor)):
                raise TypeError("`masks` must be a NumPy array or torch.Tensor")
            return False
        has_frame_tensors = False
        if not isinstance(annotations, Sequence) or isinstance(annotations, (str, bytes, np.ndarray)):
            raise TypeError("`frame_annotations` must be a sequence of per-frame mappings")
        for index, frame in enumerate(annotations):
            if not isinstance(frame, Mapping):
                raise TypeError(f"frame_annotations[{index}] must be a mapping")
            if "image" in frame or "images" in frame:
                raise ValueError(f"frame_annotations[{index}] cannot contain `image` or `images`")
            if self._validate_frame_targets(frame, index):
                has_frame_tensors = True
        return has_frame_tensors

    def _validate_frame_targets(self, frame: Mapping[str, Any], index: int) -> bool:
        if "instances" in frame and self._instance_binding is None:
            raise ValueError("frame `instances` requires Compose(instance_binding=...)")
        has_tensor_inputs = False
        for name, value in frame.items():
            canonical = self._additional_targets.get(name, name)
            if self._instance_binding and canonical in {"mask", "masks", "bboxes", "keypoints"}:
                raise ValueError("Put bound frame objects in an `instances` list")
            if isinstance(value, torch.Tensor) and canonical in TENSOR_TARGETS:
                validate_tensor_input(value, f"frame_annotations[{index}].{name}", canonical)
                has_tensor_inputs = True
        return has_tensor_inputs

    def _apply_children(self, data: dict[str, Any], invocation: InvocationContext | None) -> dict[str, Any]:
        """Runs child nodes and root policy in order, reusing the active invocation and resynchronizing bound instances
        only when the configured graph requires it.
        """
        track_applied = "applied_transforms" in data
        for index in range(len(self.transforms)):
            if not track_applied and "applied_transforms" in data:
                track_applied = True
            data = self._execute_child(
                index,
                data,
                invocation,
                track_applied=track_applied,
            )
        return data

    def _validate_additional_target_sources(self, data: dict[str, Any]) -> None:
        """Validate that every supplied spatial alias has a populated canonical source at the public Compose
        input boundary for each invocation.
        """
        for alias, target in self._additional_targets.items():
            if target in _SPATIAL_AXES and data.get(alias) is not None and data.get(target) is None:
                msg = f"Additional target '{alias}' requires canonical target '{target}' to be present."
                raise ValueError(msg)

    def _validate_tensor_inputs(
        self,
        data: dict[str, Any],
        has_frame_tensors: bool,
    ) -> _TensorBoundaryState:
        """Validate every supplied Tensor target before Compose samples probability or parameters."""
        has_direct_tensor = any(isinstance(value, torch.Tensor) for value in data.values())
        has_metadata = self._tensor_metadata_keys and any(key in data for key in self._tensor_metadata_keys)
        if not has_frame_tensors and not has_direct_tensor and not has_metadata:
            return _EMPTY_TENSOR_BOUNDARY_STATE

        annotation_targets: list[tuple[str, str]] = []
        has_tensor_target = has_frame_tensors
        has_top_level_tensor = False
        if has_direct_tensor:
            for data_name, value in data.items():
                canonical_name = self._additional_targets.get(data_name, data_name)
                if not isinstance(value, torch.Tensor) or canonical_name not in TENSOR_TARGETS:
                    continue
                has_tensor_target = True
                has_top_level_tensor = True
                validate_tensor_input(value, data_name, canonical_name)
                if canonical_name in TENSOR_ANNOTATION_TARGETS:
                    annotation_targets.append((data_name, canonical_name))

        if has_metadata:
            for path, metadata_target, value in self._iter_declared_tensor_metadata_inputs(self.transforms, data):
                has_tensor_target = True
                has_top_level_tensor = True
                validate_tensor_metadata_input(value, path, metadata_target)

        if not has_tensor_target:
            return _EMPTY_TENSOR_BOUNDARY_STATE
        if self._has_tensor_terminal:
            raise TypeError(
                "ToTensorV2 and ToTensor3D accept NumPy input only; remove them from this Tensor Compose pipeline",
            )
        return _TensorBoundaryState(
            has_tensor_inputs=has_top_level_tensor,
            annotation_targets=tuple(annotation_targets),
        )

    @staticmethod
    def _declared_tensor_metadata_keys(transforms: TransformsSeqType) -> frozenset[str]:
        """Cache metadata keys that may contain declared Tensor targets at the public boundary."""
        keys: set[str] = set()
        for transform in transforms:
            if isinstance(transform, BaseCompose):
                keys.update(Compose._declared_tensor_metadata_keys(transform.transforms))
            elif isinstance(transform, BasicTransform):
                keys.update(transform.get_tensor_metadata_keys())
        return frozenset(keys)

    @staticmethod
    def _iter_declared_tensor_metadata_inputs(
        transforms: TransformsSeqType,
        data: Mapping[str, Any],
    ) -> Iterator[tuple[str, str | None, torch.Tensor]]:
        """Walk only declared target-bearing metadata before the root samples randomness."""
        for transform in transforms:
            if isinstance(transform, BaseCompose):
                yield from Compose._iter_declared_tensor_metadata_inputs(transform.transforms, data)
            elif isinstance(transform, BasicTransform) and not transform.should_skip_for_vector_fields(data):
                yield from transform.iter_tensor_metadata_inputs(data)

    @staticmethod
    def _contains_tensor_terminal(transforms: TransformsSeqType) -> bool:
        for transform in transforms:
            if isinstance(transform, BaseCompose):
                if Compose._contains_tensor_terminal(transform.transforms):
                    return True
            elif getattr(transform, "_is_tensor_terminal", False):
                return True
        return False

    @staticmethod
    def from_applied_transforms(
        applied_transforms: list[tuple[str, dict[str, Any]]],
        **compose_kwargs: Any,
    ) -> "Compose":
        """Reconstruct a Compose pipeline from the applied_transforms list
        captured in a previous run; each entry is instantiated with p=1.0 for replay.

        Each (class_fullname, applied_config) pair is instantiated with p=1.0. Range params
        resolved to scalars during the original run are wrapped as (v, v) degenerate tuples so
        the constructor's InitSchema validator accepts them without symmetric expansion.
        This fixes constructor-level randomness only — transforms with internal randomness
        (random crop positions, dropout masks, etc.) may still vary between runs.

        Args:
            applied_transforms (list[tuple[str, dict[str, Any]]]): List of (class_fullname, applied_config)
                tuples as produced by Compose when save_applied_params=True.
            **compose_kwargs (Any): Keyword arguments forwarded to the reconstructed `Compose`, such as
                `bbox_params`, `keypoint_params`, or `additional_targets`. The pipeline probability is always 1.0.

        Returns:
            Compose: A pipeline with p=1.0 for all transforms and constructor params
                fixed to the values sampled in the original run.

        """
        register_additional_transforms()
        transforms = []
        for class_name, config in applied_transforms:
            cls = resolve_serialized_class(class_name, "applied_transforms")

            replay_config = _normalize_config_for_replay(cls, config)
            replay_config["p"] = 1.0

            transforms.append(cls(**replay_config))

        if "p" in compose_kwargs:
            msg = "from_applied_transforms() fixes the reconstructed Compose probability at 1.0; do not pass p"
            raise ValueError(msg)
        return Compose(transforms, p=1.0, **compose_kwargs)

    def preprocess(self, data: Any, tensor_boundary_state: _TensorBoundaryState | None = None) -> None:
        """Prepare validated targets for dispatch and expose any bound annotations."""
        invocation = get_current_invocation()
        if self._frame_binding == ("images", "frame_annotations"):
            if data.get("frame_annotations") is not None:
                self._flatten_frame_annotations(data)
                self._validate_spatial_inputs(data, invocation)
        elif self._instance_binding and "instances" in data:
            self._unpack_instances(data)
            self._validate_spatial_inputs(data, invocation)
        elif self._instance_binding and isinstance(data, dict):
            self._require_instance_binding_data_present(data)

        # Add channel dimensions first, before processors run
        tensor_boundary_state = tensor_boundary_state or _EMPTY_TENSOR_BOUNDARY_STATE
        self._add_grayscale_channels(data)
        if self._frame_binding == ("images", "masks") and self._requires_frame_binding_params and "images" in data:
            self._prepare_collection_binding(data)
        if tensor_boundary_state.annotation_targets:
            self._bridge_tensor_annotations_to_numpy(data, tensor_boundary_state)
        self._preprocess_processors(data)

    def _prepare_collection_binding(self, data: dict[str, Any]) -> None:
        invocation = cast("InvocationContext", get_current_invocation())
        state = FrameBinding(frames=[], sources=np.arange(len(data["images"])))
        for name, value in data.items():
            canonical = self._additional_targets.get(name, name)
            if canonical == "masks" and value is not None:
                state.rows[name] = RowIds(np.arange(len(value)))
            elif canonical == "images":
                state.routes[name] = canonical
        invocation.frame_state = state
        invocation.compose_state(self).annotation_policy = self

    def _flatten_frame_annotations(self, data: dict[str, Any]) -> None:
        frames = data.pop("frame_annotations", [])
        invocation = cast("InvocationContext", get_current_invocation())
        state = FrameBinding(frames=frames, sources=np.arange(len(data["images"])))
        invocation.frame_state = state
        invocation.compose_state(self).annotation_policy = self
        if self._instance_binding:
            counts = np.array([len(frame.get("instances", [])) for frame in frames], dtype=np.intp)
            data["instances"] = [instance for frame in frames for instance in frame.get("instances", [])]
            self._unpack_instances(data)
            owners = np.repeat(np.arange(len(frames)), counts)
            state.instance_frames = owners
            if "masks" in data:
                state.rows["masks"] = RowIds(owners, np.arange(len(owners)))
            for name in ("bboxes", "keypoints"):
                if name in data:
                    id_name = _BBOX_INSTANCE_ID if name == "bboxes" else _KP_INSTANCE_ID
                    row_owners = owners[np.asarray(data[id_name], dtype=np.intp)]
                    data[name] = self._attach_frame_ids(data[name], row_owners)
                    state.frame_columns[name] = -len(self.processors[name].params.label_fields or []) - 1
        else:
            self._flatten_frame_targets(data, state)
        for name, canonical in self._additional_targets.items():
            if canonical == "images":
                state.routes[name] = canonical
        invocation.has_tensor_inputs = any(isinstance(value, torch.Tensor) for value in data.values())

    @staticmethod
    def _attach_frame_ids(values: np.ndarray, owners: np.ndarray) -> np.ndarray:
        result = np.empty((len(values), values.shape[1] + 1), dtype=values.dtype)
        result[:, :-1] = values
        result[:, -1] = owners
        return result

    def _flatten_frame_targets(self, data: dict[str, Any], state: FrameBinding) -> None:
        frames = state.frames
        names = dict.fromkeys(name for frame in frames for name in frame)
        for name in names:
            canonical = self._additional_targets.get(name, name)
            entries = [(index, frame[name]) for index, frame in enumerate(frames) if name in frame]
            if canonical in {"mask", "masks"}:
                self._flatten_frame_masks(data, state, name, canonical, entries)
            elif canonical in {"bboxes", "keypoints"}:
                processor = self.processors[canonical]
                arrays = [
                    processor.prepare_coordinates(
                        f"frame_annotations[{index}].{name}",
                        tensor_to_numpy_storage(value) if isinstance(value, torch.Tensor) else value,
                    ).astype(np.float32, copy=False)
                    for index, value in entries
                ]
                nonempty = [array for array in arrays if len(array)]
                data[name] = (
                    np.concatenate(nonempty)
                    if nonempty
                    else (
                        processor.params.make_empty_bboxes_array()
                        if isinstance(processor, BboxProcessor)
                        else processor.params.make_empty_keypoints_array()
                    )
                )
                frame_indices = np.array([index for index, _ in entries], dtype=np.intp)
                row_owners = np.repeat(frame_indices, [len(array) for array in arrays])
                data[name] = self._attach_frame_ids(data[name], row_owners)
                state.frame_columns[name] = -len(processor.params.label_fields or []) - 1
                if processor.params.label_fields:
                    self._flatten_frame_labels(state, processor, name, entries)

    @staticmethod
    def _flatten_frame_labels(
        state: FrameBinding,
        processor: BboxProcessor | KeypointsProcessor,
        name: str,
        entries: list[tuple[int, Any]],
    ) -> None:
        if state.labels is None:
            state.labels = {}
        labels = state.labels[name] = {}
        for field in processor.params.label_fields or []:
            values = labels[field] = []
            for index, coordinates in entries:
                frame_labels = state.frames[index].get(field, [])
                processor.validate_label_field_length(len(coordinates), len(frame_labels), name, field)
                values.extend(frame_labels)

    def _flatten_frame_masks(
        self,
        data: dict[str, Any],
        state: FrameBinding,
        name: str,
        canonical: str,
        entries: list[tuple[int, Any]],
    ) -> None:
        arrays = []
        ids = []
        all_tensor = all(isinstance(value, torch.Tensor) for _, value in entries)
        for index, original in entries:
            value = original
            if not all_tensor and isinstance(value, torch.Tensor):
                value = tensor_to_numpy_spatial(value, canonical)
            if canonical == "mask":
                if value.ndim == 2:
                    value = value.unsqueeze(0) if all_tensor else value[..., None]
                value = value[None]
            elif value.ndim == 3:
                value = value.unsqueeze(1) if all_tensor else value[..., None]
            arrays.append(value)
            ids.extend([index] * len(value))
        data[name] = torch.cat(arrays) if all_tensor else np.concatenate(arrays)
        state.routes[name] = "masks"
        state.rows[name] = RowIds(np.asarray(ids, dtype=np.intp))

    def _bridge_tensor_annotations_to_numpy(
        self,
        data: dict[str, Any],
        tensor_boundary_state: _TensorBoundaryState,
    ) -> None:
        """Convert accepted Tensor bbox and keypoint matrices once for existing NumPy-only
        processors, keeping all public annotations Tensor at Compose entry and exit.
        """
        for data_name, _ in tensor_boundary_state.annotation_targets:
            value = data.get(data_name)
            if isinstance(value, torch.Tensor):
                data[data_name] = tensor_to_numpy_storage(value)

    def _validate_spatial_inputs(
        self,
        data: dict[str, Any],
        invocation: InvocationContext | None = None,
        *,
        nested: bool = False,
    ) -> bool:
        """Check target containers and ranks, then compare spatial metadata when enabled."""
        shapes: list[tuple[str, tuple[int, ...]]] = []
        volume_shapes: list[tuple[str, tuple[int, ...]]] = []
        routes = {} if invocation is None or invocation.frame_state is None else invocation.frame_state.routes
        needs_channel_axis = False
        for name, value in data.items():
            canonical = routes.get(name, self._additional_targets.get(name, name))
            optional_rank = _OPTIONAL_CHANNEL_RANKS.get(canonical)
            if optional_rank is not None:
                if value is None and (nested or not self.strict) and canonical in MASK_KEYS:
                    continue
                if isinstance(value, np.ndarray):
                    needs_channel_axis |= value.ndim == optional_rank
                    shape = self._numpy_spatial_shape(name, canonical, value, optional_rank)
                elif isinstance(value, torch.Tensor):
                    shape = tuple(value.shape[-3:]) if self.is_check_shapes and value.numel() else ()
                else:
                    raise TypeError(f"{name} must be a NumPy array or torch.Tensor, got {type(value).__name__}")
                if shape:
                    shapes.append((name, shape[-2:]))
                    if canonical in _VOLUMETRIC_TARGETS:
                        volume_shapes.append((name, shape[-3:]))
                continue
            vector_field_info = VECTOR_FIELD_TARGET_INFO_BY_NAME.get(canonical)
            if vector_field_info is not None:
                if value is None and (nested or not self.strict):
                    continue
                spatial_rank, _ = vector_field_info
                self._append_vector_field_shapes(name, canonical, value, spatial_rank, shapes, volume_shapes)

        self._check_shape_consistency(shapes, volume_shapes)
        return needs_channel_axis

    def _append_vector_field_shapes(
        self,
        name: str,
        canonical: str,
        value: Any,
        spatial_rank: int,
        shapes: list[tuple[str, tuple[int, ...]]],
        volume_shapes: list[tuple[str, tuple[int, ...]]],
    ) -> None:
        shape = self._vector_field_spatial_shape(name, canonical, value, spatial_rank)
        if not shape:
            return
        shapes.append((name, shape[-2:]))
        if spatial_rank == 3:
            volume_shapes.append((name, shape))

    def _vector_field_spatial_shape(
        self,
        name: str,
        canonical: str,
        value: Any,
        spatial_rank: int,
    ) -> tuple[int, ...]:
        validate_vector_field_input(value, name, canonical)
        if not self.is_check_shapes or (value.size if isinstance(value, np.ndarray) else value.numel()) == 0:
            return ()
        spatial_axes = value.shape[:spatial_rank] if isinstance(value, np.ndarray) else value.shape[-spatial_rank:]
        return tuple(spatial_axes)

    def _numpy_spatial_shape(
        self,
        name: str,
        canonical: str,
        value: np.ndarray,
        optional_rank: int,
    ) -> tuple[int, ...]:
        if not optional_rank <= value.ndim <= optional_rank + 1:
            if canonical in {"masks", "masks3d"} and value.shape == (0,):
                return ()
            dims = ", ".join(_SPATIAL_AXES[canonical])
            raise TypeError(f"{name} must have shape ({dims}) or ({dims}, C), got {value.shape}")
        return value.shape[:optional_rank] if self.is_check_shapes and value.size else ()

    def _validate_data_keys(self, data: dict[str, Any]) -> None:
        if not self.strict:
            return
        for name in data:
            if not self._is_valid_key(name):
                raise ValueError(f"Key {name} is not in available keys.")
            canonical = self._additional_targets.get(name, name)
            if canonical == "bboxes" and canonical not in self._configured_processors:
                raise ValueError("bbox_params must be specified for bbox transformations")
            if canonical == "keypoints" and canonical not in self._configured_processors:
                raise ValueError("keypoint_params must be specified for keypoint transformations")

    def _is_valid_key(self, key: str) -> bool:
        """Check if the key is valid for processing. True if key is in _available_keys,
        MASK_KEYS, IMAGE_KEYS, or 'applied_transforms'.
        """
        return key in self._available_keys or key in MASK_KEYS or key in IMAGE_KEYS or key == "applied_transforms"

    def _preprocess_processors(self, data: dict[str, Any]) -> None:
        """Prepare the public caller's annotation processors for every edge of this invocation."""
        if not self._configured_processors:
            return

        invocation = get_current_invocation()
        processors = self._configured_processors
        if invocation is not None:
            invocation.check_each_transform = self.check_each_transform
            processors = invocation.activate_processors(self._configured_processors)
        active = (
            [processor for processor in processors.values() if any(name in data for name in processor.data_fields)]
            if self._frame_binding == ("images", "frame_annotations")
            else processors.values()
        )
        labels = None if invocation is None or invocation.frame_state is None else invocation.frame_state.labels
        for processor in active:
            if labels is None:
                processor.ensure_data_valid(data)
            else:
                processor.label_data = labels
        binding = self._instance_binding
        bbox_processor = processors.get("bboxes") if binding and "bboxes" in binding else None
        bboxes_before = (
            data.get("bboxes")
            if isinstance(bbox_processor, BboxProcessor) and bbox_processor.params.filter_invalid_bboxes
            else None
        )
        # A processor removes the label fields it encodes, so the next one gets the shared inputs back.
        shared_labels = {field: data[field] for field in self._shared_label_fields if field in data}
        for processor in active:
            data.update(shared_labels)
            processor.preprocess(data)
        if (
            bboxes_before is not None
            and binding is not None
            and len(data["bboxes"]) < len(bboxes_before)
            and isinstance(bbox_processor, BboxProcessor)
        ):
            bboxes = data["bboxes"]
            if bbox_processor.params.check_each_transform:
                self._align_bound_masks(data, binding, bboxes, len(bboxes))
            self._resync_instance_ids(data)

    def _add_grayscale_channels(
        self,
        data: dict[str, Any],
        restorations: dict[str, ChannelRestorationState] | None = None,
    ) -> None:
        """Normalize optional-channel public targets before transform dispatch."""
        for key, value in data.items():
            canonical = self._additional_targets.get(key, key)
            expected_ndim = _OPTIONAL_CHANNEL_RANKS.get(canonical)
            if expected_ndim is None:
                continue
            if not isinstance(value, (np.ndarray, torch.Tensor)) or value.ndim != expected_ndim:
                continue

            if isinstance(value, torch.Tensor) and canonical not in TENSOR_CHANNEL_AXIS:
                continue
            if restorations is None:
                restorations = self._invocation_state().channel_restorations
            original_value = value
            if isinstance(value, np.ndarray):
                data[key] = np.expand_dims(value, axis=-1)
            else:
                data[key] = value.unsqueeze(TENSOR_CHANNEL_AXIS[canonical])
            restorations[key] = ChannelRestorationState(
                canonical_target=canonical,
                original_value=original_value,
                normalized_value=data[key],
            )

    def postprocess(self, data: dict[str, Any]) -> dict[str, Any]:
        """Restore annotations and optional channel axes after the last transform so the caller receives
        targets in their original representation.

        Args:
            data (dict[str, Any]): Data after transformation.

        Returns:
            dict[str, Any]: Post-processed data.

        """
        if self._instance_binding:
            self._filter_bound_bboxes_before_postprocess(data)

        if self._configured_processors:
            invocation = get_current_invocation()
            processors = self.processors
            if invocation is not None and invocation.frame_state is not None and invocation.frame_state.frame_columns:
                self._finish_frame_filters(data, invocation)
                self._detach_frame_columns(data, invocation.frame_state)
            # Bboxes run last, so a label field shared with keypoints returns their labels.
            for name, configured_processor in reversed(self._configured_processors.items()):
                processors[name].postprocess(
                    data,
                    filter_already_applied=(
                        invocation is not None and invocation.was_processor_filtered(configured_processor)
                    ),
                )

        if self._frame_binding == ("images", "frame_annotations"):
            invocation = get_current_invocation()
            if invocation is not None and invocation.frame_state is not None:
                self._restore_frame_annotations(data)
        elif self._instance_binding:
            invocation_state = self._invocation_state()
            if invocation_state.repack_after_processors:
                self._repack_instances(data)

        # Remove channel dimensions that were added during preprocessing
        self._remove_grayscale_channels(data)

        return data

    def _restore_tensor_annotations(
        self,
        data: dict[str, Any],
        tensor_boundary_state: _TensorBoundaryState,
    ) -> None:
        """Restore Tensor bbox and keypoint matrices after NumPy processing so all spatial
        targets in the public Compose result remain Tensors.
        """
        for data_name, canonical_name in tensor_boundary_state.annotation_targets:
            value = data.get(data_name)
            if isinstance(value, np.ndarray):
                data[data_name] = numpy_to_tensor_annotation(value, canonical_name)

    def _filter_bound_bboxes_before_postprocess(self, data: dict[str, Any]) -> None:
        """Filter bound bboxes at the final boundary and mirror their keep mask before postprocessing removes internal
        instance ids required to align masks and keypoints.
        """
        binding = self._instance_binding
        if binding is None or "bboxes" not in binding:
            return

        configured_processor = self._configured_processors.get("bboxes")
        if not isinstance(configured_processor, BboxProcessor):
            return

        invocation = get_current_invocation()
        rows_changed = False
        if invocation is None or not invocation.was_processor_filtered(configured_processor):
            session = None if invocation is None else invocation.get_processor_session(configured_processor)
            bbox_processor = configured_processor if session is None else session
            rows_changed = self._bbox_filter_with_mirror(bbox_processor, data, get_shape(data), binding)
            if invocation is not None:
                invocation.mark_processor_filtered(configured_processor)
        if self._drop_instances_with_empty_bound_masks(data, binding) or rows_changed:
            self._resync_instance_ids(data)

    def _remove_grayscale_channels(
        self,
        data: dict[str, Any],
        restorations: Mapping[str, ChannelRestorationState] | None = None,
    ) -> None:
        """Restore optional public channel axes after transform dispatch."""
        if restorations is None:
            invocation = get_current_invocation()
            if invocation is None:
                return
            invocation_state = invocation.get_compose_state(self)
            if invocation_state is None:
                return
            restorations = invocation_state.channel_restorations

        for key, restoration in restorations.items():
            if key not in data:
                continue
            value = data[key]
            canonical = restoration.canonical_target

            if value is restoration.normalized_value:
                data[key] = restoration.original_value
            elif isinstance(value, np.ndarray) and value.shape[-1] == 1:
                data[key] = np.squeeze(value, axis=-1)
            elif (
                isinstance(value, torch.Tensor)
                and isinstance(restoration.original_value, np.ndarray)
                and canonical in {"mask", "masks"}
                and value.shape[-1] == 1
            ):
                data[key] = torch.squeeze(value, dim=-1)
            elif (
                isinstance(value, torch.Tensor)
                and not isinstance(restoration.original_value, np.ndarray)
                and value.shape[TENSOR_CHANNEL_AXIS[canonical]] == 1
            ):
                data[key] = torch.squeeze(value, dim=TENSOR_CHANNEL_AXIS[canonical])

    def _finish_frame_filters(self, data: dict[str, Any], invocation: InvocationContext) -> None:
        """Filter pending coordinate rows while their frame IDs and encoded labels still travel with them."""
        for name, processor in self.processors.items():
            configured = self._configured_processors[name]
            if invocation.was_processor_filtered(configured):
                continue
            shape = processor.get_coordinate_shape(data)
            for field in processor.data_fields:
                if field in data:
                    data[field] = processor.filter(data[field], shape)
            invocation.mark_processor_filtered(configured)

    @staticmethod
    def _detach_frame_columns(data: dict[str, Any], state: FrameBinding) -> None:
        for name, column in state.frame_columns.items():
            values = data[name]
            state.rows[name] = RowIds(values[:, column].astype(np.intp))
            data[name] = np.delete(values, column, axis=1)

    def _restore_frame_annotations(self, data: dict[str, Any]) -> None:
        state = cast("FrameBinding", cast("InvocationContext", get_current_invocation()).frame_state)
        target_names = set(state.rows) | set(state.frame_columns)
        label_names = {
            label
            for name in state.frame_columns
            for label in self.processors[self._additional_targets.get(name, name)].params.label_fields or []
        }
        frames = [
            {
                name: copy.deepcopy(value)
                for name, value in state.frames[source].items()
                if name not in target_names and name not in label_names and name != "instances"
            }
            for source in state.sources
        ]
        if self._instance_binding:
            owners = (
                state.rows["bboxes"].frame_ids if "bboxes" in state.rows else cast("np.ndarray", state.instance_frames)
            )
            self._repack_instances(data, instance_count=len(owners))
            instances = data.pop("instances")
            for index, frame in enumerate(frames):
                frame["instances"] = [
                    instance for instance, owner in zip(instances, owners, strict=True) if owner == index
                ]
        else:
            self._restore_frame_coordinates(data, state, frames)
            self._restore_frame_masks(data, state, frames)
        data["frame_annotations"] = frames

    def _restore_frame_coordinates(
        self,
        data: dict[str, Any],
        state: FrameBinding,
        frames: list[dict[str, Any]],
    ) -> None:
        # A shared label field takes the labels of the first target present in the frame: `bboxes`, their aliases,
        # `keypoints`, their aliases.
        names = [
            name
            for processor in self.processors.values()
            for name in processor.data_fields
            if name in state.frame_columns
        ]
        for name in names:
            owners = state.rows[name].frame_ids
            values = data.pop(name)
            canonical = self._additional_targets.get(name, name)
            labels = None if state.labels is None else state.labels.get(name)
            for index, source in enumerate(state.sources):
                original = state.frames[source]
                if name not in original:
                    continue
                selected = owners == index
                frames[index][name] = self._restore_frame_coordinate_layout(values[selected], original[name], canonical)
                for field, label_values in () if labels is None else labels.items():
                    if field in frames[index]:
                        continue
                    selected_labels = [value for value, keep in zip(label_values, selected, strict=True) if keep]
                    original_labels = original.get(field)
                    if not isinstance(original_labels, np.ndarray):
                        frames[index][field] = selected_labels
                        continue
                    frames[index][field] = restore_label_array(
                        np.array(selected_labels, dtype=object),
                        original_labels.dtype,
                    )

    @staticmethod
    def _restore_frame_coordinate_layout(
        value: np.ndarray,
        original: Any,
        canonical: str,
    ) -> np.ndarray | torch.Tensor:
        # Frames are flattened as float32, so each one gets the dtype of its own input back here.
        if isinstance(original, np.ndarray):
            value = value.astype(coordinate_dtype(original.dtype), copy=False)
        if not len(value):
            if isinstance(original, (np.ndarray, torch.Tensor)) and original.ndim == 2:
                width = original.shape[1]
            elif len(original):
                width = len(original[0])
            else:
                width = value.shape[1]
            if value.shape[1] != width:
                value = np.empty((0, width), dtype=value.dtype)
        return numpy_to_tensor_annotation(value, canonical) if isinstance(original, torch.Tensor) else value

    def _restore_frame_masks(
        self,
        data: dict[str, Any],
        state: FrameBinding,
        frames: list[dict[str, Any]],
    ) -> None:
        for name, rows in state.rows.items():
            if name in state.frame_columns or name not in data:
                continue
            values = data.pop(name)
            canonical = self._additional_targets.get(name, name)
            for index, source in enumerate(state.sources):
                original = state.frames[source]
                if name not in original:
                    continue
                value = self._index_axis(values, rows.frame_ids == index, 0)
                if canonical == "mask":
                    value = value[0]
                frames[index][name] = self._restore_frame_mask_layout(value, original[name], canonical)

    @staticmethod
    def _restore_frame_mask_layout(value: Any, original: Any, canonical: str) -> Any:
        if isinstance(original, torch.Tensor) and isinstance(value, np.ndarray):
            value = numpy_to_tensor_spatial(value, canonical)
        elif isinstance(original, np.ndarray) and isinstance(value, torch.Tensor):
            value = tensor_to_numpy_spatial(value, canonical)
        if original.ndim == value.ndim - 1:
            axis = (0 if canonical == "mask" else 1) if isinstance(value, torch.Tensor) else -1
            value = value.squeeze(axis)
        return value

    def _get_user_bbox_label_fields(self) -> list[str]:
        return list(self._bbox_label_map.values())

    def _get_user_kp_label_fields(self) -> list[str]:
        return list(self._kp_label_map.values())

    def _require_instance_binding_data_present(self, data: dict[str, Any]) -> None:
        """Ensure instance_binding calls pass `instances` for unpack or already-unpacked data with mask tensors
        and internal instance-id columns for nested preprocess.
        """
        binding = self._instance_binding
        if binding is None:
            return
        if "masks" in binding and "masks" not in data:
            msg = "`instances` must be provided when using instance_binding with `masks`."
            raise ValueError(msg)
        if "mask" in binding and "mask" not in data:
            msg = "`instances` must be provided when using instance_binding with `mask`."
            raise ValueError(msg)
        if "bboxes" in binding and _BBOX_INSTANCE_ID not in data:
            msg = "`instances` must be provided when using instance_binding with `bboxes`."
            raise ValueError(msg)
        if "keypoints" in binding and _KP_INSTANCE_ID not in data:
            msg = "`instances` must be provided when using instance_binding with `keypoints`."
            raise ValueError(msg)

    def _reserved_keys_for_instance_unpack(self, binding: frozenset[str]) -> frozenset[str]:
        """Return keys instance unpack assigns to pipeline data: mask targets, bboxes, keypoints, and
        internal label columns used when repacking instances.
        """
        keys: set[str] = set()
        if "masks" in binding:
            keys.add("masks")
        elif "mask" in binding:
            keys.add("mask")
        if "bboxes" in binding:
            keys.update({_BBOX_INSTANCE_ID, "bboxes"})
        if "keypoints" in binding:
            keys.update({_KP_INSTANCE_ID, "keypoints"})
        keys.update(self._bbox_label_map)
        keys.update(self._kp_label_map)
        return frozenset(keys)

    def _reject_instance_unpack_key_collisions(self, data: dict[str, Any], binding: frozenset[str]) -> None:
        reserved = self._reserved_keys_for_instance_unpack(binding)
        collisions = sorted(reserved & data.keys())
        if not collisions:
            return
        joined = ", ".join(collisions)
        msg = (
            f"Passing `instances` would overwrite existing data keys: {joined}. "
            "Omit those keys from the input when using instance_binding."
        )
        raise ValueError(msg)

    def _resync_instance_ids(self, data: dict[str, Any]) -> None:
        """Align bound rows and rebase instance IDs before the next transform.

        With deferred bbox filtering, align masks to boxes kept by the transform.
        Use the surviving box IDs to align keypoints and rebase both targets.
        """
        binding = self._instance_binding
        if binding is None or "bboxes" not in binding:
            return
        bboxes_arr = data.get("bboxes")
        if not isinstance(bboxes_arr, np.ndarray):
            return

        n = len(bboxes_arr)
        if not n and self._frame_binding is None and self._clear_keypoints_for_empty_binding(data, binding):
            return
        invocation = get_current_invocation()
        frame_state = None if invocation is None else invocation.frame_state
        if not self._configured_processors["bboxes"].params.check_each_transform:
            self._align_bound_masks(data, binding, bboxes_arr, n)
        if frame_state is not None and "bboxes" in frame_state.frame_columns:
            owners = bboxes_arr[:, frame_state.frame_columns["bboxes"]].astype(np.intp)
            frame_state.instance_frames = owners
            if "masks" in data:
                frame_state.rows["masks"] = RowIds(owners, np.arange(len(owners)))
        if n:
            self._raise_if_bound_mask_alignment_is_invalid(data, binding, n)

        bbox_ids = bboxes_arr[:, -1].tolist()
        positions = range(n)
        rebase = bbox_ids != list(positions)
        if "keypoints" in binding:
            self._rebase_bound_keypoint_ids(data, bbox_ids, rebase=rebase)
        if rebase:
            bboxes_arr[:, -1] = positions

    @staticmethod
    def _clear_keypoints_for_empty_binding(data: dict[str, Any], binding: frozenset[str]) -> bool:
        """Handle an empty box set without resolving mask layout when no mask rows remain."""
        mask = data.get("masks" if "masks" in binding else "mask")
        if mask is not None and (not isinstance(mask, np.ndarray) or mask.size):
            return False
        if "keypoints" in binding:
            keypoints = data.get("keypoints")
            if isinstance(keypoints, np.ndarray) and len(keypoints):
                data["keypoints"] = keypoints[:0]
        return True

    @staticmethod
    def _rebase_bound_keypoint_ids(data: dict[str, Any], bbox_ids: list[int], *, rebase: bool) -> None:
        """Keep keypoints with surviving boxes and translate their IDs to the new positions."""
        keypoints = data.get("keypoints")
        if not isinstance(keypoints, np.ndarray) or not len(keypoints):
            return

        id_column = keypoints[:, -1]
        n = len(bbox_ids)
        if not rebase and id_column.min() >= 0 and id_column.max() < n:
            return
        keypoint_ids = id_column.tolist()
        if rebase:
            positions = {bbox_id: index for index, bbox_id in enumerate(bbox_ids)}
            ids = [positions.get(keypoint_id, -1) for keypoint_id in keypoint_ids]
        else:
            ids = [keypoint_id if 0 <= keypoint_id < n else -1 for keypoint_id in keypoint_ids]
        keep = [keypoint_id >= 0 for keypoint_id in ids]
        if not all(keep):
            keypoints = keypoints[keep]
            data["keypoints"] = keypoints
            ids = [keypoint_id for keypoint_id in ids if keypoint_id >= 0]
        if rebase:
            keypoints[:, -1] = ids

    def _raise_if_bound_mask_alignment_is_invalid(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
        bboxes_len: int,
    ) -> None:
        """Validate that stacked mask rows or packed mask channels remain aligned with bbox rows after each transform
        and before instance IDs are rebased.
        """
        if "masks" in binding:
            masks = data.get("masks")
            if masks is not None and isinstance(masks, (np.ndarray, torch.Tensor)) and len(masks) != bboxes_len:
                self._raise_for_invariant_violation(len(masks), bboxes_len)
        elif "mask" in binding:
            mask = data.get("mask")
            instance_axis = self._mask_instance_axis(data, mask)
            mask_count = None if mask is None or instance_axis is None else int(mask.shape[instance_axis])
            if mask_count != bboxes_len:
                self._raise_for_invariant_violation(mask_count, bboxes_len, target_name="mask")

    def _raise_for_invariant_violation(
        self,
        mask_count: int | None,
        bboxes_len: int,
        *,
        target_name: str = "masks",
    ) -> None:
        if target_name == "masks":
            mismatch = f"len(masks)={mask_count} != len(bboxes)={bboxes_len}"
            guidance = (
                "The last transform's `apply_to_masks` must keep masks positionally aligned with bboxes "
                "(one mask row per bbox row, in order). If this is custom transform code, share the per-row "
                "keep-mask across `apply_to_{bboxes,masks,keypoints}` instead of filtering each independently."
            )
        else:
            actual = "unresolved" if mask_count is None else str(mask_count)
            mismatch = f"packed mask instance count={actual} != len(bboxes)={bboxes_len}"
            guidance = (
                "The last transform's `apply_to_mask` must keep one packed mask channel per bbox row, in order. "
                "If this is custom transform code, share the instance keep-mask between `apply_to_bboxes` and "
                "`apply_to_mask` instead of filtering them independently."
            )
        msg = f"Instance-binding invariant violated: {mismatch}. {guidance}"
        raise RuntimeError(msg)

    def _unpack_instances(self, data: dict[str, Any]) -> None:
        binding = self._instance_binding
        if binding is None:
            msg = "_unpack_instances requires instance_binding"
            raise RuntimeError(msg)

        instances = data.pop("instances")
        if not isinstance(instances, (list, tuple)):
            raise TypeError("instances must be a list of dicts")

        self._reject_instance_unpack_key_collisions(data, binding)

        num_instances = len(instances)
        invocation_state = self._invocation_state()
        invocation_state.instance_count = num_instances

        if num_instances == 0:
            self._init_empty_instance_data(data, binding)
            invocation_state.repack_after_processors = True
            return

        instance_dicts = self._validate_instances(instances)
        self._unpack_masks(data, binding, instance_dicts)
        self._unpack_bboxes(data, binding, instance_dicts, num_instances)
        self._unpack_keypoints(data, binding, instance_dicts)
        self._unpack_bbox_labels(data, instance_dicts)
        self._unpack_kp_labels(data, instance_dicts)
        invocation_state.repack_after_processors = True

    def _init_empty_instance_data(self, data: dict[str, Any], binding: frozenset[str]) -> None:
        if "masks" in binding:
            # (N, H, W) like a non-empty stack, so preprocessing records the channel axis to remove from pasted masks.
            data["masks"] = np.empty((0, 0, 0), dtype=np.uint8)
        if "bboxes" in binding:
            bbox_proc = self.processors["bboxes"]
            if isinstance(bbox_proc, BboxProcessor):
                data["bboxes"] = bbox_proc.params.make_empty_bboxes_array()
            else:
                data["bboxes"] = np.zeros((0, 4), dtype=np.float32)
            data[_BBOX_INSTANCE_ID] = []
        if "keypoints" in binding:
            kp_proc_init = self.processors["keypoints"]
            if not isinstance(kp_proc_init, KeypointsProcessor):
                msg = "expected keypoints processor"
                raise TypeError(msg)
            data["keypoints"] = kp_proc_init.params.make_empty_keypoints_array()
            data[_KP_INSTANCE_ID] = []
        for internal_name in self._bbox_label_map:
            data[internal_name] = []
        for internal_name in self._kp_label_map:
            data[internal_name] = []

    def _unpack_masks(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
        instance_dicts: list[dict[str, Any]],
    ) -> None:
        if "masks" in binding:
            # Stack as (N, H, W); preprocessing expands it to canonical (N, H, W, 1) and records the added
            # trailing singleton in this invocation so the repack path restores the public mask shape.
            data["masks"] = np.stack([inst["mask"] for inst in instance_dicts])
        elif "mask" in binding:
            data["mask"] = np.stack([inst["mask"] for inst in instance_dicts], axis=-1)

    def _unpack_bboxes(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
        instance_dicts: list[dict[str, Any]],
        num_instances: int,
    ) -> None:
        if "bboxes" not in binding:
            return
        data["bboxes"] = np.array([inst["bbox"] for inst in instance_dicts], dtype=np.float32)
        data[_BBOX_INSTANCE_ID] = list(range(num_instances))

    def _unpack_keypoints(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
        instance_dicts: list[dict[str, Any]],
    ) -> None:
        if "keypoints" not in binding:
            return
        kp_proc_unpack = self.processors["keypoints"]
        if not isinstance(kp_proc_unpack, KeypointsProcessor):
            msg = "expected keypoints processor"
            raise TypeError(msg)
        kp_params = kp_proc_unpack.params
        all_kps: list[np.ndarray] = []
        all_ids: list[int] = []
        for idx, inst in enumerate(instance_dicts):
            kps = inst["keypoints"]
            count = kps.shape[0]
            if count > 0:
                all_kps.append(kps.astype(np.float32, copy=False))
                all_ids.extend([idx] * count)
        data["keypoints"] = np.concatenate(all_kps) if all_kps else kp_params.make_empty_keypoints_array()
        data[_KP_INSTANCE_ID] = all_ids

    def _unpack_bbox_labels(self, data: dict[str, Any], instance_dicts: list[dict[str, Any]]) -> None:
        for internal_name, user_name in self._bbox_label_map.items():
            data[internal_name] = [inst.get("bbox_labels", {})[user_name] for inst in instance_dicts]

    def _unpack_kp_labels(self, data: dict[str, Any], instance_dicts: list[dict[str, Any]]) -> None:
        for internal_name, user_name in self._kp_label_map.items():
            flat: list[Any] = []
            for inst in instance_dicts:
                flat.extend(inst.get("keypoint_labels", {}).get(user_name, []))
            data[internal_name] = flat

    def _validate_instances(self, instances: Sequence[Any]) -> list[dict[str, Any]]:
        binding = self._instance_binding
        if binding is None:
            msg = "_validate_instances requires instance_binding"
            raise RuntimeError(msg)

        bbox_label_fields = self._get_user_bbox_label_fields()
        kp_label_fields = self._get_user_kp_label_fields()
        normalized: list[dict[str, Any]] = []

        for idx, inst in enumerate(instances):
            if not isinstance(inst, dict):
                raise TypeError(f"instances[{idx}] must be a dict, got {type(inst).__name__}")
            self._validate_instance_mask(inst, idx, binding)
            self._validate_instance_bbox(inst, idx, binding, bbox_label_fields)
            self._validate_instance_keypoints(inst, idx, binding, kp_label_fields)
            normalized.append(inst)

        return normalized

    def _validate_instance_mask(self, inst: dict[str, Any], idx: int, binding: frozenset[str]) -> None:
        has_mask_binding = "masks" in binding or "mask" in binding
        if has_mask_binding and "mask" not in inst:
            raise ValueError(f"instances[{idx}] missing required key 'mask'")

    def _validate_instance_bbox(
        self,
        inst: dict[str, Any],
        idx: int,
        binding: frozenset[str],
        bbox_label_fields: list[str],
    ) -> None:
        if "bboxes" not in binding:
            return
        if "bbox" not in inst:
            raise ValueError(f"instances[{idx}] missing required key 'bbox'")
        bbox = inst["bbox"]
        if not isinstance(bbox, np.ndarray) or bbox.ndim != 1:
            raise TypeError(
                f"instances[{idx}]['bbox'] must be a one-dimensional np.ndarray of coordinates, "
                f"got {_describe_annotation(bbox)}.",
            )
        if not bbox_label_fields:
            return
        inst_labels = inst.get("bbox_labels")
        if inst_labels is None:
            raise ValueError(f"instances[{idx}] missing 'bbox_labels'")
        missing = set(bbox_label_fields) - set(inst_labels)
        if missing:
            raise ValueError(
                f"instances[{idx}]['bbox_labels'] missing keys: {missing}. Expected: {bbox_label_fields}",
            )

    def _validate_instance_keypoints(
        self,
        inst: dict[str, Any],
        idx: int,
        binding: frozenset[str],
        kp_label_fields: list[str],
    ) -> None:
        if "keypoints" not in binding:
            return
        if "keypoints" not in inst:
            raise ValueError(f"instances[{idx}] missing required key 'keypoints'")
        kps = inst["keypoints"]
        if not isinstance(kps, np.ndarray) or kps.ndim != 2:
            raise TypeError(
                f"instances[{idx}]['keypoints'] must be a np.ndarray of shape (rows, columns), "
                f"got {_describe_annotation(kps)}. Use shape (0, columns) for an instance without keypoints.",
            )
        num_kps = kps.shape[0]
        if not (kp_label_fields and num_kps > 0):
            return
        kp_labels = inst.get("keypoint_labels")
        if kp_labels is None:
            raise ValueError(f"instances[{idx}] missing 'keypoint_labels'")
        missing = set(kp_label_fields) - set(kp_labels)
        if missing:
            raise ValueError(
                f"instances[{idx}]['keypoint_labels'] missing keys: {missing}. Expected: {kp_label_fields}",
            )
        for field in kp_label_fields:
            if len(kp_labels[field]) != num_kps:
                raise ValueError(
                    f"instances[{idx}]['keypoint_labels']['{field}'] has "
                    f"{len(kp_labels[field])} values but keypoints has {num_kps} rows",
                )

    def _repack_instances(
        self,
        data: dict[str, Any],
        *,
        instance_count: int | None = None,
        channel_restorations: Mapping[str, ChannelRestorationState] | None = None,
    ) -> None:
        """Reconstitute per-instance dicts from flat arrays via a single row-aligned pass; relies
        on the post-transform `_resync_instance_ids` invariant being in place.

        `_resync_instance_ids` runs every iteration of the run loop, so the row-alignment
        invariant holds here: when `bboxes` is bound, `_bbox_instance_id == range(N)` and (when
        `masks` is also bound) `len(data["masks"]) == N`. So bbox/mask/kp row indices all coincide
        and a single linear `for row_idx in range(n)` rebuilds the instance dicts. The invocation retains the original
        count for mask- or keypoint-only bindings where no bbox-driven filtering can reduce the instance set.
        """
        binding = self._instance_binding
        if binding is None:
            msg = "_repack_instances requires instance_binding"
            raise RuntimeError(msg)

        kp_ids = np.array(data.pop(_KP_INSTANCE_ID, []))
        bbox_ids = data.pop(_BBOX_INSTANCE_ID, [])

        # When bboxes is bound, `bbox_ids` length is the surviving instance count (already rebased
        # to range(N) by the resync hook). Without bboxes the mask stack holds one row per instance, pasted
        # ones included; a packed `mask` keeps the unpack-time count.
        invocation_state = self._invocation_state()
        n: int | None
        if "bboxes" in binding:
            n = len(bbox_ids)
        elif instance_count is not None:
            n = instance_count
        elif "masks" in binding:
            n = len(data["masks"])
        else:
            n = invocation_state.instance_count
        if n is None:
            msg = "Instance binding must record its input count before repacking"
            raise RuntimeError(msg)
        bound_mask = self._bound_mask_with_instance_axis(data, binding, n)
        mask_instance_axis = bound_mask[1] if bound_mask is not None else None
        if channel_restorations is None:
            channel_restorations = invocation_state.channel_restorations

        # Group keypoint rows by instance once instead of scanning every row for every instance.
        keypoint_rows: list[np.ndarray] | None = None
        if kp_ids.size:
            order = np.argsort(kp_ids, kind="stable")
            bounds = np.searchsorted(kp_ids[order], np.arange(n + 1)).tolist()
            keypoint_rows = [order[start:stop] for start, stop in itertools.pairwise(bounds)]

        data["instances"] = [
            self._repack_one_instance(
                data,
                binding,
                row_idx,
                None if keypoint_rows is None else keypoint_rows[row_idx],
                mask_instance_axis,
                channel_restorations,
            )
            for row_idx in range(n)
        ]

        self._cleanup_instance_data(data, binding)

    def _repack_one_instance(
        self,
        data: dict[str, Any],
        binding: frozenset[str],
        row_idx: int,
        keypoint_rows: np.ndarray | None,
        mask_instance_axis: int | None,
        channel_restorations: Mapping[str, ChannelRestorationState],
    ) -> dict[str, Any]:
        inst: dict[str, Any] = {}
        self._repack_mask_into(inst, data, binding, row_idx, mask_instance_axis, channel_restorations)
        self._repack_bbox_into(inst, data, binding, row_idx)
        self._repack_keypoints_into(inst, data, binding, keypoint_rows)
        self._repack_bbox_labels_into(inst, data, row_idx)
        self._repack_kp_labels_into(inst, data, binding, keypoint_rows)
        return inst

    def _repack_mask_into(
        self,
        inst: dict[str, Any],
        data: dict[str, Any],
        binding: frozenset[str],
        original_instance_idx: int,
        mask_instance_axis: int | None,
        channel_restorations: Mapping[str, ChannelRestorationState],
    ) -> None:
        if "masks" in binding and "masks" in data:
            mask = data["masks"][original_instance_idx]
            added = "masks" in channel_restorations
            # (1, H, W) from `ToTensorV2(transpose_mask=True)`, told from (H, W, 1) by the output image size. Only a
            # 1x1 image leaves both possible, and then the configured value decides.
            image = data.get("image", data.get("images"))
            channel_first = (
                isinstance(mask, torch.Tensor)
                and isinstance(image, torch.Tensor)
                and mask.shape == (1, *image.shape[-2:])
                and (image.shape[-2:] != (1, 1) or self._configured_tensor_mask_instance_axis(self.transforms) == 0)
            )
            if channel_first:
                if self._unpacks_instance_masks:  # packed `mask` gives (H, W) instances
                    mask = mask[0]
            elif added and mask.shape[-1] == 1:
                mask = mask.squeeze(-1)
            inst["mask"] = mask
        elif "mask" in binding and "mask" in data and mask_instance_axis is not None:
            inst["mask"] = self._index_axis(data["mask"], original_instance_idx, mask_instance_axis)

    def _repack_bbox_into(
        self,
        inst: dict[str, Any],
        data: dict[str, Any],
        binding: frozenset[str],
        new_idx: int,
    ) -> None:
        if "bboxes" in binding and "bboxes" in data:
            inst["bbox"] = data["bboxes"][new_idx]

    def _repack_keypoints_into(
        self,
        inst: dict[str, Any],
        data: dict[str, Any],
        binding: frozenset[str],
        keypoint_rows: np.ndarray | None,
    ) -> None:
        if "keypoints" not in binding or "keypoints" not in data:
            return
        if keypoint_rows is not None:
            inst["keypoints"] = data["keypoints"][keypoint_rows]
        else:
            kp_proc = self.processors.get("keypoints")
            if isinstance(kp_proc, KeypointsProcessor):
                inst["keypoints"] = kp_proc.params.make_empty_keypoints_array()
            else:
                inst["keypoints"] = np.zeros((0, 2), dtype=np.float32)

    def _repack_bbox_labels_into(self, inst: dict[str, Any], data: dict[str, Any], new_idx: int) -> None:
        if not self._bbox_label_map:
            return
        inst["bbox_labels"] = {
            user_name: data[internal_name][new_idx]
            for internal_name, user_name in self._bbox_label_map.items()
            if internal_name in data
        }

    def _repack_kp_labels_into(
        self,
        inst: dict[str, Any],
        data: dict[str, Any],
        binding: frozenset[str],
        keypoint_rows: np.ndarray | None,
    ) -> None:
        if not (self._kp_label_map and "keypoints" in binding):
            return
        rows = [] if keypoint_rows is None else keypoint_rows.tolist()
        inst["keypoint_labels"] = {
            user_name: [data[internal_name][row] for row in rows]
            for internal_name, user_name in self._kp_label_map.items()
            if internal_name in data
        }

    def _cleanup_instance_data(self, data: dict[str, Any], binding: frozenset[str]) -> None:
        for key in ("mask", "masks", "bboxes", "keypoints"):
            if key in binding:
                data.pop(key, None)
        for internal_name in self._bbox_label_map:
            data.pop(internal_name, None)
        for internal_name in self._kp_label_map:
            data.pop(internal_name, None)

    def _clean_params_dict(
        self,
        params_dict: dict[str, Any] | None,
        label_map: dict[str, str],
    ) -> dict[str, Any] | None:
        if params_dict is None or not self._instance_binding:
            return params_dict
        label_fields = params_dict.get("label_fields")
        if label_fields:
            user_fields = [label_map.get(f, f) for f in label_fields if f not in _INSTANCE_ID_FERRY_KEYS]
            params_dict = {**params_dict, "label_fields": user_fields}
        if params_dict.get("label_mapping"):
            params_dict = {
                **params_dict,
                "label_mapping": self._remap_label_mapping_fields(params_dict["label_mapping"], label_map),
            }
        return params_dict

    def _get_reconstruction_kwargs(self) -> dict[str, Any]:
        """Return a complete detached Compose policy, including defaults, so construction routes recreate equivalent
        validation, random, processor, and telemetry behavior.

        """
        bbox_processor = self._configured_processors.get("bboxes")
        keypoints_processor = self._configured_processors.get("keypoints")

        bbox_params = self._clean_params_dict(
            bbox_processor.params.to_dict_private() if bbox_processor else None,
            self._bbox_label_map,
        )
        keypoint_params = self._clean_params_dict(
            keypoints_processor.params.to_dict_private() if keypoints_processor else None,
            self._kp_label_map,
        )

        return {
            "bbox_params": copy.deepcopy(bbox_params),
            "keypoint_params": copy.deepcopy(keypoint_params),
            "additional_targets": self.additional_targets.copy(),
            "semantic_mask_label_mappings": copy.deepcopy(self.semantic_mask_label_mappings),
            "p": self.p,
            "is_check_shapes": self.is_check_shapes,
            "strict": self.strict,
            "mask_interpolation": self.mask_interpolation,
            "seed": self._base_seed,
            "save_applied_params": self.save_applied_params,
            "telemetry": self.telemetry,
            "instance_binding": list(self._requested_instance_binding) if self._requested_instance_binding else None,
            "frame_binding": None if self._frame_binding is None else list(self._frame_binding),
        }

    def get_dict_with_id(self) -> dict[str, Any]:
        """Get dict with object IDs for replay. Extends super with bbox_params,
        keypoint_params, additional_targets, params, is_check_shapes.

        Returns:
            dict[str, Any]: Dictionary with composition data and object IDs.

        """
        serialized = super().get_dict_with_id()
        keypoint_params = serialized["keypoint_params"]
        if keypoint_params and keypoint_params.get("label_mapping"):
            # label_mapping keeps its key and tuple types even through a plain json.dumps of the record.
            keypoint_params["label_mapping"] = encode_replay_value(keypoint_params["label_mapping"])
        return serialized

    @staticmethod
    def _check_shape_consistency(
        shapes: list[tuple[str, tuple[int, ...]]],
        volume_shapes: list[tuple[str, tuple[int, ...]]],
    ) -> None:
        for targets, dimensions in ((shapes, "Height and Width"), (volume_shapes, "Depth, Height and Width")):
            if len(targets) < 2:
                continue
            first_name, first_shape = targets[0]
            for name, shape in targets[1:]:
                if shape != first_shape:
                    raise ValueError(
                        f"{dimensions} of {first_name} {first_shape} and {name} {shape} must match. "
                        "Align the input targets or set is_check_shapes=False for intentionally different shapes.",
                    )


class OneOf(BaseCompose):
    """Apply one of the child transforms at random; probabilities normalized as weights.
    Selected transform runs with force_apply=True.

    Args:
        transforms (Sequence[BasicTransform | BaseCompose]): Ordered transforms to choose from; stored immutably.
        p (float): probability of applying selected transform. Default: 0.5.

    """

    _filters_annotations_during_dispatch = True

    def __init__(self, transforms: TransformsSeqType, p: float = 0.5):
        super().__init__(transforms=transforms, p=p)
        transforms_ps = [t.p for t in self.transforms]
        s = sum(transforms_ps)
        if transforms_ps and s == 0:
            raise ValueError("OneOf requires at least one transform with p > 0, got all zero weights")
        self.transforms_ps = [t / s for t in transforms_ps]
        # The cumulative distribution NumPy's `Generator.choice(p=...)` rebuilds on every call.
        selection_cdf = np.cumsum(self.transforms_ps, dtype=np.float64)
        if len(selection_cdf):
            selection_cdf /= selection_cdf[-1]
        self._selection_cdf = selection_cdf

    def select_index(self, random_generator: np.random.Generator) -> int:
        """Draw one child index by weight, with the same selection and generator stream as `choice(p=...)`."""
        return int(self._selection_cdf.searchsorted(random_generator.random(), side="right"))

    def __call__(self, *args: Any, force_apply: bool = False, **data: Any) -> dict[str, Any]:
        """Apply the OneOf composition to the input data. Selects one transform by weight,
        runs it with force_apply=True. In replay mode runs all in order.

        Args:
            *args (Any): Positional arguments are not supported.
            force_apply (bool): Whether to apply transforms regardless of probability. Default: False.
            **data (Any): Dict with data to transform.

        Returns:
            dict[str, Any]: Dictionary with transformed data.

        Raises:
            TypeError: If positional arguments are provided.

        """
        return self._call_direct_container(args, data, force_apply=force_apply)

    def apply_in_invocation(
        self,
        invocation: InvocationContext,
        /,
        *args: Any,
        force_apply: bool,
        **data: Any,
    ) -> dict[str, Any]:
        """Select and execute one child through parent state, preserving weighted branch choice without reopening a
        boundary or dynamically resolving invocation state.
        """
        trace = invocation.trace_session

        if self.replay_mode:
            if not self._replay_applied(invocation):
                self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_REPLAY)
                return data
            visits = self._recorded_replay_visits(invocation)
            if visits is not None:
                return self._apply_recorded_visits(data, invocation, visits)
            selected_indices = self._replay_selected_indices(invocation)
            if trace is not None:
                self._emit_unselected_trace_children(trace, self, set(selected_indices))
            for index in selected_indices:
                data = self._execute_child(index, data, invocation, track_applied="applied_transforms" in data)
            self._emit_trace_composition(trace)
            return data

        if not self.transforms_ps or not self._should_apply_in_context(invocation, force_apply=force_apply):
            self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_PROBABILITY)
            return data

        idx = self.select_index(invocation.random_generator)
        if trace is not None:
            self._emit_unselected_trace_children(trace, self, {idx})
        data = self._execute_child(
            idx,
            data,
            invocation,
            force_apply=True,
            track_applied="applied_transforms" in data,
        )
        self._emit_trace_composition(trace)
        return data


class SomeOf(BaseCompose):
    """Select exactly n transforms from the list and apply them. Selection uniform; each
    runs with its own p. Use replace=True for sampling with replacement.

    The selection of which `n` transforms to apply is done **uniformly at random**
    from the provided list. Each transform in the list has an equal chance of being selected.

    Once the `n` transforms are selected, each one is applied **based on its
    individual probability** `p`.

    Args:
        transforms (Sequence[BasicTransform | BaseCompose]): Ordered transforms to choose from; stored immutably.
        n (int): The exact number of transforms to select and potentially apply.
                 If `replace=False` and `n` is greater than the number of available transforms,
                 `n` will be capped at the number of transforms.
        replace (bool): Whether to sample transforms with replacement. If True, the same
                        transform can be selected multiple times (up to `n` times).
                        Default is False.
        p (float): The probability that this `SomeOf` composition will be applied.
                   If applied, it will select `n` transforms and attempt to apply them.
                   Default is 1.0.

    Note:
        - The overall probability `p` of the `SomeOf` block determines if *any* selection
          and application occurs.
        - The individual probability `p` of each transform inside the list determines if
          that specific transform runs *if it is selected*.
        - If `replace` is True, the same transform might be selected multiple times, and
          its individual probability `p` will be checked each time it's encountered.
        - When using pipeline modification operators (+, -, __radd__), the `n` parameter
          is preserved while the pool of available transforms changes:
          - `SomeOf([A, B], n=2) + C` → `SomeOf([A, B, C], n=2)` (selects 2 from 3 transforms)
          - This allows for dynamic adjustment of the transform pool without changing selection count.

    Examples:
        >>> import albumentations as A
        >>> transform = A.SomeOf([
        ...     A.HorizontalFlip(p=0.5),  # 50% chance to apply if selected
        ...     A.VerticalFlip(p=0.8),    # 80% chance to apply if selected
        ...     A.RandomRotate90(p=1.0), # 100% chance to apply if selected
        ... ], n=2, replace=False, p=1.0) # Always select 2 transforms uniformly

        # In each call, 2 transforms out of 3 are chosen uniformly.
        # For example, if HFlip and VFlip are chosen:
        # - HFlip runs if random() < 0.5
        # - VFlip runs if random() < 0.8
        # If VFlip and Rotate90 are chosen:
        # - VFlip runs if random() < 0.8
        # - Rotate90 runs if random() < 1.0 (always)

        >>> # Pipeline modification example:
        >>> # Add more transforms to the pool while keeping n=2
        >>> extended = transform + [A.Blur(p=1.0), A.RandomBrightnessContrast(p=0.7)]
        >>> # Now selects 2 transforms from 5 available transforms uniformly

    """

    _filters_annotations_during_dispatch = True

    def __init__(self, transforms: TransformsSeqType, n: int = 1, replace: bool = False, p: float = 1):
        super().__init__(transforms, p)
        self.n = n
        if not replace and n > len(self.transforms):
            self.n = len(self.transforms)
            warnings.warn(
                f"`n` is greater than number of transforms. `n` will be set to {self.n}.",
                UserWarning,
                stacklevel=2,
            )
        self.replace = replace

    def __call__(self, *arg: Any, force_apply: bool = False, **data: Any) -> dict[str, Any]:
        """Apply n randomly selected transforms from the list of transforms. Selection
        uniform; order fixed (sorted indices). Each transform applied with its own p.

        Args:
            *arg (Any): Positional arguments are not supported.
            force_apply (bool): Whether to apply transforms regardless of probability. Default: False.
            **data (Any): Dict with data to transform.

        Returns:
            dict[str, Any]: Dictionary with transformed data.

        """
        return self._call_direct_container(arg, data, force_apply=force_apply)

    def apply_in_invocation(
        self,
        invocation: InvocationContext,
        /,
        *args: Any,
        force_apply: bool,
        **data: Any,
    ) -> dict[str, Any]:
        """Select and execute children through parent state, preserving sampled order and replacement without reopening
        a boundary or resolving invocation per edge.
        """
        trace = invocation.trace_session

        if self.replay_mode:
            if not self._replay_applied(invocation):
                self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_REPLAY)
                return data
            visits = self._recorded_replay_visits(invocation)
            if visits is not None:
                return self._apply_recorded_visits(data, invocation, visits)
            selected_indices = self._replay_selected_indices(invocation)
            if trace is not None:
                self._emit_unselected_trace_children(trace, self, set(selected_indices))
            for index in selected_indices:
                data = self._execute_child(index, data, invocation, track_applied="applied_transforms" in data)
            self._emit_trace_composition(trace)
            return data

        if not self._should_apply_in_context(invocation, force_apply=force_apply):
            self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_PROBABILITY)
            return data

        indices_to_consider = self.sample_indices(invocation)
        if trace is not None:
            self._emit_unselected_trace_children(trace, self, set(indices_to_consider))
        for index in indices_to_consider:
            data = self._execute_child(int(index), data, invocation, track_applied="applied_transforms" in data)
        self._emit_trace_composition(trace)
        return data

    def sample_indices(self, invocation: InvocationContext) -> NDArray[np.int_]:
        """Sample SomeOf child indices and sort them into stable execution order, while retaining replacement
        behavior when a selection repeats the same child.

        Returns:
            NDArray[np.int_]: Selected child indices in execution order.

        """
        # Use uniform probability for selection, ignoring individual p values here.
        indices = invocation.random_generator.choice(
            len(self.transforms),
            size=self.n,
            replace=self.replace,
        )
        indices.sort()
        return indices

    def _get_reconstruction_kwargs(self) -> dict[str, Any]:
        base_params = super()._get_reconstruction_kwargs()
        base_params.update(
            {
                "n": self.n,
                "replace": self.replace,
            },
        )
        return base_params


class RandomOrder(SomeOf):
    """Apply a random subset of transforms in random order. Subclass of SomeOf; selection
    uniform, order random. Use n, replace, p.

    Selects exactly `n` transforms uniformly at random from the list, and then applies
    the selected transforms in a random order. Each selected transform is applied
    based on its individual probability `p`.

    Attributes:
        transforms (TransformsSeqType): Ordered transformations to choose from; stored immutably.
        n (int): The number of transforms to apply. If `n` is greater than the number of available transforms
                 and `replace` is False, `n` will be set to the number of available transforms.
        replace (bool): Whether to sample transforms with replacement. If True, the same transform can be
                        selected multiple times. Default is False.
        p (float): Probability of applying the selected transforms. Should be in the range [0, 1]. Default is 1.0.

    Examples:
        >>> import albumentations as A
        >>> transform = A.RandomOrder([
        ...     A.HorizontalFlip(p=0.5),
        ...     A.VerticalFlip(p=1.0),
        ...     A.RandomBrightnessContrast(p=0.8),
        ... ], n=2, replace=False, p=1.0)
        >>> # This will uniformly select 2 transforms and apply them in a random order,
        >>> # respecting their individual probabilities (0.5, 1.0, 0.8).

    Note:
        - Inherits from SomeOf, but overrides `sample_indices` to ensure random order without sorting.
        - Selection is uniform; application depends on individual transform probabilities.

    """

    def __init__(self, transforms: TransformsSeqType, n: int = 1, replace: bool = False, p: float = 1):
        super().__init__(transforms=transforms, n=n, replace=replace, p=p)

    def sample_indices(self, invocation: InvocationContext) -> NDArray[np.int_]:
        """Sample RandomOrder child indices without sorting, preserving the chosen random order when selected
        transforms may not commute or may repeat.

        Returns:
            NDArray[np.int_]: Selected child indices in their sampled execution order.

        """
        # Preserve random order because selected transforms may not commute or may repeat.
        return invocation.random_generator.choice(
            len(self.transforms),
            size=self.n,
            replace=self.replace,
        )


class OneOrOther(BaseCompose):
    """Select one or the other transform. Selected runs with force_apply=True. Exactly two
    transforms; p chooses first vs second. Like OneOf n=2 but binary choice.
    """

    _filters_annotations_during_dispatch = True

    def __init__(
        self,
        first: TransformType | None = None,
        second: TransformType | None = None,
        transforms: TransformsSeqType | None = None,
        p: float = 0.5,
    ):
        if transforms is None:
            if first is None or second is None:
                msg = "You must set both first and second or set transforms argument."
                raise ValueError(msg)
            transforms = [first, second]
        super().__init__(transforms=transforms, p=p)
        if len(self.transforms) == 1:
            warnings.warn(
                "OneOrOther received one transform, so it always selects that transform. "
                "Supply two branches or use Compose with a single transform.",
                stacklevel=2,
            )
        elif len(self.transforms) != NUM_ONEOF_TRANSFORMS:
            raise ValueError(f"OneOrOther requires exactly two transforms, got {len(self.transforms)}")

    def __call__(self, *args: Any, force_apply: bool = False, **data: Any) -> dict[str, Any]:
        """Apply one or another transform to the input data. With probability p applies
        first transform, else second; both called with force_apply=True.

        Args:
            *args (Any): Positional arguments are not supported.
            force_apply (bool): Whether to apply transforms regardless of probability. Default: False.
            **data (Any): Dict with data to transform.

        Returns:
            dict[str, Any]: Dictionary with transformed data.

        """
        return self._call_direct_container(args, data, force_apply=force_apply)

    def apply_in_invocation(
        self,
        invocation: InvocationContext,
        /,
        *args: Any,
        force_apply: bool,
        **data: Any,
    ) -> dict[str, Any]:
        """Choose and execute one branch from parent random state, retaining binary selector semantics without a second
        boundary or configured-generator lookup.
        """
        trace = invocation.trace_session

        if self.replay_mode:
            if not self._replay_applied(invocation):
                self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_REPLAY)
                return data
            visits = self._recorded_replay_visits(invocation)
            if visits is not None:
                return self._apply_recorded_visits(data, invocation, visits)
            for index in range(len(self.transforms)):
                data = self._execute_child(index, data, invocation, track_applied="applied_transforms" in data)
            self._emit_trace_composition(trace)
            return data

        index = self.sample_branch_index(invocation)
        if trace is not None:
            self._emit_unselected_trace_children(trace, self, {index})
        data = self._execute_child(
            index,
            data,
            invocation,
            force_apply=True,
            track_applied="applied_transforms" in data,
        )
        self._emit_trace_composition(trace)
        return data

    def sample_branch_index(self, invocation: InvocationContext) -> int:
        """Chooses the first branch with probability `p` without deterministic draws, keeping selection reproducible and
        preserving stream positions for later sampling.
        """
        apply_first = self.p >= 1.0 or (self.p > 0.0 and invocation.py_random.random() < self.p)
        return 0 if apply_first else len(self.transforms) - 1


class SelectiveChannelTransform(BaseCompose):
    """Apply transforms to selected image channels. Extracts channels, runs compose,
    writes back. Use channels=(0,1,2) for RGB. Supports +, -, __radd__.

    This class extends BaseCompose to allow selective application of transformations to
    specified image channels. It extracts the selected channels, applies the transformations,
    and then reinserts the transformed channels back into their original positions in the image.

    Args:
        transforms (TransformsSeqType):
            A sequence of transformations (from Albumentations) to be applied to the specified channels.
        channels (Sequence[int]):
            A sequence of integers specifying the indices of the channels to which the transforms should be applied.
        p (float): Probability that the transform will be applied; the default is 1.0 (always apply).

    Returns:
        dict[str, Any]: The transformed data dictionary, which includes the transformed 'image' key.

    Note:
        - When using pipeline modification operators (+, -, __radd__), the `channels` parameter
          is preserved in the resulting SelectiveChannelTransform instance.
        - Only the transform list is modified while maintaining the same channel selection behavior.

    """

    def __init__(
        self,
        transforms: TransformsSeqType,
        channels: Sequence[int] = (0, 1, 2),
        p: float = 1.0,
    ) -> None:
        super().__init__(transforms=transforms, p=p)
        self.channels = channels

    def __call__(self, *args: Any, force_apply: bool = False, **data: Any) -> dict[str, Any]:
        """Apply transforms to specific channels of the image. Extracts self.channels,
        runs child transforms on sub-image, merges back. Other keys in data pass through.

        Args:
            *args (Any): Positional arguments are not supported.
            force_apply (bool): Whether to apply transforms regardless of probability. Default: False.
            **data (Any): Dict with data to transform.

        Returns:
            dict[str, Any]: Dictionary with transformed data.

        """
        return self._call_direct_container(args, data, force_apply=force_apply)

    def apply_in_invocation(
        self,
        invocation: InvocationContext,
        /,
        *args: Any,
        force_apply: bool,
        **data: Any,
    ) -> dict[str, Any]:
        """Apply channel-local children through parent state, extracting and reinserting channels without reopening
        preprocessing or resolving invocation per edge.
        """
        trace = invocation.trace_session

        if not self._should_apply_in_context(invocation, force_apply=force_apply):
            self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_PROBABILITY)
            return data

        image = data["image"]
        tensor_image = isinstance(image, torch.Tensor)
        if tensor_image:
            data = data.copy()
            data["image"] = tensor_to_numpy_spatial(image, "image")
            image = data["image"]
        sub_image = np.ascontiguousarray(image[:, :, self.channels])

        def build_snapshot(sub_data: Mapping[str, Any]) -> Mapping[str, Any]:
            snapshot = data.copy()
            output_image = image.copy()
            for channel_index, channel in zip(self.channels, split_channels(sub_data["image"]), strict=True):
                output_image[:, :, channel_index] = channel
            snapshot_image = np.ascontiguousarray(output_image)
            snapshot["image"] = numpy_to_tensor_spatial(snapshot_image, "image") if tensor_image else snapshot_image
            return snapshot

        if trace is None:
            for index in range(len(self.transforms)):
                sub_image = self._execute_child(
                    index,
                    {"image": sub_image},
                    invocation,
                    track_applied="applied_transforms" in data,
                    tracking_data=data,
                    finalize_annotations=False,
                )["image"]
        else:
            with trace.snapshot_scope(build_snapshot):
                for index in range(len(self.transforms)):
                    sub_image = self._execute_child(
                        index,
                        {"image": sub_image},
                        invocation,
                        track_applied="applied_transforms" in data,
                        tracking_data=data,
                        finalize_annotations=False,
                    )["image"]

        output_image = image.copy()
        for channel_index, channel in zip(self.channels, split_channels(sub_image), strict=True):
            output_image[:, :, channel_index] = channel
        output_image = np.ascontiguousarray(output_image)
        data["image"] = numpy_to_tensor_spatial(output_image, "image") if tensor_image else output_image
        self._emit_trace_composition(trace)
        return data

    def _get_reconstruction_kwargs(self) -> dict[str, Any]:
        """Extend the portable policy with channel selection, so serialization and graph edits retain channel-local
        augmentation without runtime image or trace data.

        """
        base_params = super()._get_reconstruction_kwargs()
        base_params.update(
            {
                "channels": self.channels,
            },
        )
        return base_params


class ReplayCompose(Compose):
    """Compose with replay: records params per call in save_key; use replay() to reapply
    same augmentations. Set save_key, deterministic=True.

    This class extends the Compose class with the ability to record and replay
    transformations. This is useful for applying the same sequence of random
    transformations to different data.

    Args:
        transforms (TransformsSeqType):
            Ordered transformations to compose; stored immutably.
        bbox_params (dict[str, Any] | BboxParams | None):
            Parameters for bounding box transforms.
        keypoint_params (dict[str, Any] | KeypointParams | None):
            Parameters for keypoint transforms.
        additional_targets (dict[str, str] | None):
            Dictionary of additional targets.
        frame_binding (Sequence[str] | None): Declares the per-frame annotation format. See
            `Compose` for supported bindings.
        semantic_mask_label_mappings (dict[str, dict[int, int]] | None):
            Transform-aware semantic-mask class-ID replacements.
        p (float):
            Probability of applying the compose.
        is_check_shapes (bool):
            Whether to require matching spatial dimensions across raster targets and aliases, as in `Compose`.
        save_key (str):
            Key for storing the applied transformations.
        seed (int | None):
            Controls reproducibility of random augmentations.
            See superclass documentation for further information.

    Note:
        Parameter replay, constructor serialization, and applied-configuration replay have distinct guarantees.
        See https://github.com/albumentations-team/AlbumentationsX/blob/main/docs/determinism.md.

        A record holds sampled values as they are, NumPy arrays included. To store it as JSON, pass it through
        `ReplayCompose.to_json_ready` first; `ReplayCompose.replay` takes either form.

    Examples:
        >>> import json
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        >>> transform = A.ReplayCompose([A.GaussNoise(p=1.0)], seed=137)
        >>> result = transform(image=image)
        >>> replayed = A.ReplayCompose.replay(result["replay"], image=image)
        >>> bool(np.array_equal(result["image"], replayed["image"]))
        True
        >>> text = json.dumps(A.ReplayCompose.to_json_ready(result["replay"]))
        >>> restored = A.ReplayCompose.replay(json.loads(text), image=image)
        >>> bool(np.array_equal(result["image"], restored["image"]))
        True

    """

    def __init__(
        self,
        transforms: TransformsSeqType,
        bbox_params: dict[str, Any] | BboxParams | None = None,
        keypoint_params: dict[str, Any] | KeypointParams | None = None,
        additional_targets: dict[str, str] | None = None,
        p: float = 1.0,
        is_check_shapes: bool = True,
        save_key: str = "replay",
        seed: int | None = None,
        instance_binding: Sequence[str] | None = None,
        frame_binding: Sequence[str] | None = None,
        semantic_mask_label_mappings: dict[str, dict[int, int]] | None = None,
        strict: bool = False,
        mask_interpolation: int | None = None,
        save_applied_params: bool = False,
        telemetry: bool = True,
    ):
        super().__init__(
            transforms,
            bbox_params,
            keypoint_params,
            additional_targets,
            p,
            is_check_shapes,
            strict=strict,
            mask_interpolation=mask_interpolation,
            seed=seed,
            save_applied_params=save_applied_params,
            telemetry=telemetry,
            instance_binding=instance_binding,
            frame_binding=frame_binding,
            semantic_mask_label_mappings=semantic_mask_label_mappings,
        )
        self.set_deterministic(True, save_key=save_key)
        self.save_key = save_key
        self._available_keys.add(save_key)
        self._replay_label_state: dict[str, LabelReplayState] | None = None
        self._capture_replay_visits = self._requires_replay_visits()
        self._record_replay = self._capture_replay_visits

    def _requires_replay_visits(self) -> bool:
        seen: set[int] = set()
        for transform in self.transforms:
            if isinstance(transform, BaseCompose) or transform.replay_mode or id(transform) in seen:
                return True
            seen.add(id(transform))
        return False

    def _preprocess_processors(self, data: dict[str, Any]) -> None:
        if self._replay_label_state is not None:
            missing = self._replay_label_state.keys() - self._configured_processors.keys()
            if missing:
                raise ValueError(
                    f"Replay label metadata requires missing annotation processors: {', '.join(sorted(missing))}"
                )
        super()._preprocess_processors(data)
        if not self._configured_processors:
            return
        invocation = get_current_invocation()
        if invocation is None:
            return
        processors = self.processors
        invocation.compose_state(self).replay_label_metadata = {
            name: processor.label_manager.get_replay_state() for name, processor in processors.items()
        }
        if self._replay_label_state is not None:
            for name, recorded in self._replay_label_state.items():
                processor = processors[name]
                processor.restore_replay_labels(data, recorded)
                if isinstance(processor, KeypointsProcessor):
                    processor.convert_label_mappings_to_encoded()

    def _capture_root_params(self, data: dict[str, Any]) -> None:
        invocation = get_current_invocation()
        state = None if invocation is None else invocation.get_compose_state(self)
        if invocation is not None and invocation.replay_params is not None:
            state = invocation.compose_state(self)
            state.replay_applied = True
            data[self.save_key].setdefault(id(self), {})["_execution"] = self._replay_snapshot(self, invocation)
        if state is not None and state.replay_label_metadata is not None:
            recorded: dict[str, LabelReplayState] = {}
            for name, processor in self.processors.items():
                initial = state.replay_label_metadata[name]
                changed = processor.label_manager.get_replay_changes(initial)
                if changed:
                    recorded[name] = changed
            if recorded:
                data[self.save_key].setdefault(id(self), {})["label_metadata"] = recorded

    def _new_invocation_context(
        self,
        *,
        collect_applied: bool | None = None,
        invocation_seed: int | None = None,
        prime_py_random: bool = False,
    ) -> "InvocationContext":
        """Creates an observing ReplayCompose context, retaining leaf parameters for replay while keeping sampled values
        out of configured transform instances.
        """
        context = super()._new_invocation_context(
            collect_applied=True,
            invocation_seed=invocation_seed,
            prime_py_random=prime_py_random,
        )
        if self._capture_replay_visits and not self.replay_mode:
            context.replay_params = {}
        return context

    def __call__(
        self,
        *args: Any,
        force_apply: bool = False,
        invocation_seed: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Record the root decision and sampled parameters so replay can reproduce this call even when
        every child skips its transformation.

        Args:
            *args (Any): Positional arguments are not supported.
            force_apply (bool): Whether to apply transforms regardless of probability. Default: False.
            invocation_seed (int | None): Optional sample-keyed seed for this root invocation.
            **kwargs (Any): Dict with data to transform.

        Returns:
            dict[str, Any]: Dictionary with transformed data and replay information.

        """
        kwargs[self.save_key] = defaultdict(dict)
        return super().__call__(
            *args,
            force_apply=force_apply,
            invocation_seed=invocation_seed,
            **kwargs,
        )

    def _finish_root(self, data: dict[str, Any], *, applied: bool) -> dict[str, Any]:
        if self.replay_mode:
            return super()._finish_root(data, applied=applied)
        params = data[self.save_key]
        if applied:
            self._capture_root_params(data)
            data = self.postprocess(data)
        serialized = self.get_dict_with_id()
        if not applied:
            # Older flat records also said applied=False when the root ran but every child skipped.
            self._fill_with_execution(serialized, None)
            serialized["params"] = {"root_skipped": True}
        else:
            self.fill_with_params(serialized, params)
            if "applied" not in serialized:
                # Flat records need leaf flags. Visit snapshots already contain the complete tree.
                for child in serialized["transforms"]:
                    self.fill_applied(child)
                serialized["applied"] = True
        data[self.save_key] = serialized
        return data

    def apply_in_invocation(
        self,
        invocation: InvocationContext,
        /,
        *args: Any,
        force_apply: bool,
        **data: Any,
    ) -> dict[str, Any]:
        """Execute a replay container through parent invocation, retaining serialization without creating
        another public root or duplicating preprocessing work.
        """
        if invocation.replay_params is None and self._capture_replay_visits and not self.replay_mode:
            invocation.replay_params = {}
        data[self.save_key] = defaultdict(dict)
        result = super().apply_in_invocation(invocation, *args, force_apply=force_apply, **data)
        if self.replay_mode:
            return result
        if invocation.replay_params is not None:
            result[self.save_key].setdefault(id(self), {})["_execution"] = self._replay_snapshot(self, invocation)
        serialized = self.get_dict_with_id()
        self.fill_with_params(serialized, result[self.save_key])
        self.fill_applied(serialized)
        result[self.save_key] = serialized
        return result

    def run_with_trace(
        self,
        *,
        options: TraceOptions | None = None,
        force_apply: bool = False,
        invocation_seed: int | None = None,
        **data: Any,
    ) -> TraceResult:
        """Apply this replayable pipeline and return replay data plus a trace, without making observation
        configuration part of the saved augmentation payload.

        """
        data[self.save_key] = defaultdict(dict)
        return super().run_with_trace(
            options=options,
            force_apply=force_apply,
            invocation_seed=invocation_seed,
            **data,
        )

    @staticmethod
    def to_json_ready(replay: dict[str, Any]) -> dict[str, Any]:
        """Convert a replay record into a copy that `json.dumps` accepts. `replay` and `replay_with_trace` take
        either form.

        NumPy arrays and scalars keep their dtype and shape, and tuples, `bytes` and non-string mapping keys keep
        their types. A value of any other type, such as a tensor or a custom object, is kept as is, and such a record
        needs `pickle`.

        Args:
            replay (dict[str, Any]): The record a `ReplayCompose` call returned under its `save_key`.

        Returns:
            dict[str, Any]: The JSON-ready record. The given record is not changed.

        """
        return {**encode_replay_value(_plain_replay_record(replay)), _JSON_RECORD_KEY: True}

    @staticmethod
    def _force_replay_root(augs: TransformType, record: dict[str, Any]) -> bool:
        """Keep the historical forced execution unless the record explicitly identifies a skipped root."""
        if not isinstance(augs, ReplayCompose):
            return True
        params = record["params"]
        if params is not None and "root_skipped" in params:
            if params["root_skipped"] is not True or augs.applied_in_replay or augs.p >= 1.0:
                raise ValueError("A skipped replay root requires root_skipped=True, applied=False and p < 1.")
            return False
        if not augs.applied_in_replay and augs.p < 1.0:
            warnings.warn(
                "This older ReplayCompose record cannot distinguish a skipped root from skipped children. "
                "Replay will run the root and may filter annotations. Capture a new record for exact replay.",
                UserWarning,
                stacklevel=3,
            )
        return True

    @staticmethod
    def replay(saved_augmentations: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Apply the recorded decisions to a compatible sample without resampling. A skipped root
        preserves the new sample's original targets.

        Args:
            saved_augmentations (dict[str, Any]): A replay record, plain or from `to_json_ready`.
            **kwargs (Any): Dict with data to transform.

        Returns:
            dict[str, Any]: Dictionary with transformed data using saved parameters.

        Warns:
            UserWarning: An older record leaves the root decision ambiguous. Replay runs the root,
                which can filter annotations.

        """
        saved_augmentations = _plain_replay_record(saved_augmentations)
        augs = ReplayCompose._restore_for_replay(saved_augmentations)
        force_apply = ReplayCompose._force_replay_root(augs, saved_augmentations)
        result = augs(force_apply=force_apply, **kwargs)
        if isinstance(augs, ReplayCompose):
            result[augs.save_key] = copy.deepcopy(saved_augmentations)
        return result

    @staticmethod
    def replay_with_trace(
        saved_augmentations: dict[str, Any],
        *,
        options: TraceOptions | None = None,
        **data: Any,
    ) -> TraceResult:
        """Replay saved augmentations with a structural trace, exposing recorded decisions without resampling
        probabilities or storing observation configuration.

        Warns:
            UserWarning: An older record leaves the root decision ambiguous. Replay runs the root,
                which can filter annotations.

        """
        saved_augmentations = _plain_replay_record(saved_augmentations)
        augs = ReplayCompose._restore_for_replay(saved_augmentations)
        if not isinstance(augs, Compose):
            msg = "A replay trace requires a serialized Compose or ReplayCompose pipeline"
            raise TypeError(msg)
        force_apply = ReplayCompose._force_replay_root(augs, saved_augmentations)
        result = augs.run_with_trace(options=options, force_apply=force_apply, **data)
        if isinstance(augs, ReplayCompose):
            result.data[augs.save_key] = copy.deepcopy(saved_augmentations)
        return result

    @staticmethod
    def _restore_for_replay(
        transform_dict: dict[str, Any],
        lambda_transforms: dict[str, Any] | None = None,
        under_visits: bool = False,
    ) -> TransformType:
        """Restore transform from replay dict; pass lambda_transforms for Lambda in pipeline.
        Recursively restores nested composes; sets replay_mode, params.

        Args:
            transform_dict (dict[str, Any]): A dictionary that contains transform data.
            lambda_transforms (dict[str, Any] | None): Optional dict of Lambda instances keyed by transform name.
            under_visits (bool): The node sits below a selector with recorded visits, which hold its parameters.

        """
        require_serialized_fields(transform_dict, "replay", "__class_fullname__", "applied", "params")
        applied = transform_dict["applied"]
        params = transform_dict["params"]
        if not isinstance(applied, bool):
            raise TypeError(f"replay.applied must be a bool, got {type(applied).__name__}")
        if params is not None and not isinstance(params, dict):
            raise TypeError(f"replay.params must be a dict or None, got {type(params).__name__}")
        lmbd = instantiate_nonserializable(transform_dict, lambda_transforms)
        if lmbd is not None:
            transform = lmbd
        else:
            name = transform_dict["__class_fullname__"]
            args = {
                k: decode_replay_value(v) if k == "keypoint_params" else v
                for k, v in transform_dict.items()
                if k not in ["__class_fullname__", "applied", "params"]
            }
            cls = resolve_serialized_class(name, "replay")
            if "transforms" in args:
                if not isinstance(args["transforms"], (list, tuple)):
                    raise TypeError("replay.transforms must be a list or tuple of serialized transforms")
                child_under_visits = under_visits or (params is not None and "visits" in params)
                args["transforms"] = [
                    ReplayCompose._restore_for_replay(t, lambda_transforms, child_under_visits)
                    for t in args["transforms"]
                ]
            transform = cls(**args)

        if isinstance(transform, ReplayCompose) and params is not None:
            transform._replay_label_state = params.get("label_metadata")
        if isinstance(transform, (OneOf, SomeOf, OneOrOther)) and params is not None and "visits" in params:
            transform._replay_visits = ReplayCompose._restore_replay_visits(transform, params["visits"])
        transform = cast("BasicTransform", transform)
        if isinstance(transform, BasicTransform) and params is not None:
            transform.params = params
        elif isinstance(transform, BasicTransform) and applied and not under_visits:
            raise ValueError("replay.params is required for an applied transform. Use the original replay record.")
        transform.replay_mode = True
        transform.applied_in_replay = applied
        return transform

    @staticmethod
    def _restore_replay_visits(transform: BaseCompose, visits: Any) -> tuple[tuple[int, dict[str, Any]], ...]:
        if not isinstance(visits, list):
            raise TypeError("replay.params.visits must be a list")
        restored = []
        for visit in visits:
            if not isinstance(visit, dict) or type(visit.get("index")) is not int:
                raise TypeError("replay visits must contain an integer index and execution record")
            require_serialized_fields(visit, "replay.params.visits", "index", "execution")
            index = visit["index"]
            if not 0 <= index < len(transform.transforms):
                raise ValueError("replay visit index is outside the configured child pool")
            execution = visit["execution"]
            ReplayCompose._validate_execution(transform.transforms[index], execution)
            restored.append((index, execution))
        return tuple(restored)

    @staticmethod
    def _validate_execution(transform: TransformType, execution: Any) -> None:
        if not isinstance(execution, dict) or not isinstance(execution.get("applied"), bool):
            raise TypeError("replay visit execution requires a boolean applied flag")
        if isinstance(transform, BasicTransform):
            if "params" not in execution:
                raise ValueError("replay visit execution is missing params")
            params = execution["params"]
            if params is not None and not isinstance(params, dict):
                raise TypeError("replay visit params must be a dict or None")
            if execution["applied"] and not isinstance(params, dict):
                raise TypeError("an applied replay visit requires sampled parameters")
            return
        children = execution.get("children")
        if not isinstance(children, list):
            raise TypeError("replay composition visits require a child list")
        for child in children:
            if not isinstance(child, (list, tuple)) or len(child) != 2 or type(child[0]) is not int:
                raise TypeError("replay child visits require an integer index and execution record")
            index, record = child
            if not 0 <= index < len(transform.transforms):
                raise ValueError("replay child visit index is outside the configured pool")
            ReplayCompose._validate_execution(transform.transforms[index], record)

    @staticmethod
    def _fill_with_execution(serialized: dict[str, Any], execution: dict[str, Any] | None) -> None:
        serialized.pop("id", None)
        serialized["applied"] = execution is not None and execution["applied"]
        serialized["params"] = None if execution is None else execution.get("params")
        if "transforms" not in serialized:
            return
        templates = serialized["transforms"]
        snapshots = [] if execution is None else execution.get("children", [])
        ordered = execution is not None and execution.get("ordered", False)
        by_index = {} if ordered else dict(snapshots)
        for index, child in enumerate(templates):
            ReplayCompose._fill_with_execution(child, by_index.get(index))
        if ordered:
            for index, snapshot in snapshots:
                ReplayCompose._mark_applied(templates[index], snapshot)
            serialized["params"] = {
                "visits": [{"index": index, "execution": snapshot} for index, snapshot in snapshots]
            }

    @staticmethod
    def _mark_applied(serialized: dict[str, Any], execution: dict[str, Any]) -> None:
        """Flag the configured nodes that a selector's visit ran. Their parameters stay in the visit alone."""
        if execution["applied"]:
            serialized["applied"] = True
        for index, child in execution.get("children", ()):
            ReplayCompose._mark_applied(serialized["transforms"][index], child)

    def fill_with_params(
        self,
        serialized: dict[str, Any],
        all_params: Any,
        occurrence_indices: dict[int, int] | None = None,
    ) -> None:
        """Populate a replay tree from invocation data, preserving ordered child visits and accepting
        legacy per-object parameter lists. Mutates serialized.

        Args:
            serialized (dict[str, Any]): Serialized transform data.
            all_params (Any): Parameters to fill in.
            occurrence_indices (dict[int, int] | None): Number of consumed parameter payloads per configured object.

        """
        occurrence_indices = {} if occurrence_indices is None else occurrence_indices
        transform_id = serialized.get("id")
        if not isinstance(transform_id, int):
            msg = "serialized replay node has no integer id"
            raise TypeError(msg)
        params = all_params.get(transform_id)
        if isinstance(params, dict) and "_execution" in params:
            self._fill_with_execution(serialized, params["_execution"])
            if "label_metadata" in params:
                serialized["params"] = {"label_metadata": params["label_metadata"]}
            return
        if isinstance(params, list):
            occurrence_index = occurrence_indices.get(transform_id, 0)
            params = params[occurrence_index] if occurrence_index < len(params) else None
            occurrence_indices[transform_id] = occurrence_index + 1
        serialized["params"] = params
        del serialized["id"]
        for transform in serialized.get("transforms", []):
            self.fill_with_params(transform, all_params, occurrence_indices)

    def fill_applied(self, serialized: dict[str, Any]) -> bool:
        """Complete applied flags for legacy records while preserving explicit visit-based decisions.
        Returns True if the recorded composition or transform was applied.

        Args:
            serialized (dict[str, Any]): Serialized transform data.

        Returns:
            bool: True if any transform was applied, False otherwise.

        """
        if "transforms" in serialized:
            if "applied" in serialized:
                return bool(serialized["applied"])
            applied = [self.fill_applied(t) for t in serialized["transforms"]]
            serialized["applied"] = any(applied)
        else:
            serialized["applied"] = serialized.get("params") is not None
        return serialized["applied"]

    def _get_reconstruction_kwargs(self) -> dict[str, Any]:
        base_params = super()._get_reconstruction_kwargs()
        base_params.update(
            {
                "save_key": self.save_key,
            },
        )
        return base_params


class Sequential(BaseCompose):
    """Apply all transforms to targets in order. Use inside Compose with OneOf (e.g.
    OneOf([Sequential([A,B]), Sequential([C,D])])). Each runs with its own p.

    Note:
        This transform is not intended to be a replacement for `Compose`. Instead, it should be used inside `Compose`
        the same way `OneOf` or `OneOrOther` are used. For instance, you can combine `OneOf` with `Sequential` to
        create an augmentation pipeline that contains multiple sequences of augmentations and applies one randomly
        chose sequence to input data (see the `Example` section for an example definition of such pipeline).

    Examples:
        >>> import albumentations as A
        >>> transform = A.Compose([
        ...    A.OneOf([
        ...        A.Sequential([
        ...            A.HorizontalFlip(p=0.5),
        ...            A.ShiftScaleRotate(p=0.5),
        ...        ]),
        ...        A.Sequential([
        ...            A.VerticalFlip(p=0.5),
        ...            A.RandomBrightnessContrast(p=0.5),
        ...        ]),
        ...    ], p=1)
        ... ])

    """

    _filters_annotations_during_dispatch = True

    def __init__(self, transforms: TransformsSeqType, p: float = 0.5):
        super().__init__(transforms=transforms, p=p)

    def __call__(self, *args: Any, force_apply: bool = False, **data: Any) -> dict[str, Any]:
        """Apply every transform in order to the data. No random choice between branches;
        all transforms in the list run one after another with their own p.

        Args:
            *args (Any): Positional arguments are not supported.
            force_apply (bool): Whether to apply transforms regardless of probability. Default: False.
            **data (Any): Dict with data to transform.

        Returns:
            dict[str, Any]: Dictionary with transformed data.

        """
        return self._call_direct_container(args, data, force_apply=force_apply)

    def apply_in_invocation(
        self,
        invocation: InvocationContext,
        /,
        *args: Any,
        force_apply: bool,
        **data: Any,
    ) -> dict[str, Any]:
        """Execute sequential children through parent state, preserving ordered probabilities without reopening
        preprocessing or resolving invocation per edge.
        """
        trace = invocation.trace_session

        if self.replay_mode:
            if not self._replay_applied(invocation):
                self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_REPLAY)
                return data
            visits = self._recorded_replay_visits(invocation)
            if visits is not None:
                return self._apply_recorded_visits(data, invocation, visits)
        elif not self._should_apply_in_context(invocation, force_apply=force_apply):
            self._emit_trace_skip(trace, _TRACE_STATUS_SKIPPED_PROBABILITY)
            return data

        for index in range(len(self.transforms)):
            data = self._execute_child(index, data, invocation, track_applied="applied_transforms" in data)
        self._emit_trace_composition(trace)
        return data
