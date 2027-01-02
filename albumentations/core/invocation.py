"""Call-local execution state for transforms and composition containers."""

from __future__ import annotations

import copy
import os
import random
import threading
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from albumentations.core.label_manager import LabelManager, LabelReplayState
from albumentations.core.random_utils import (
    _derive_invocation_seed,
    _get_runtime_rng_context,
    _restore_runtime_rng_state,
    _RuntimeRngContext,
    _should_sync_runtime_rng,
    _synced_process_id,
)

if TYPE_CHECKING:
    from albumentations.core.binding import FrameBinding
    from albumentations.core.composition import BaseCompose, Compose, _CompiledChild
    from albumentations.core.tracing import TraceRecord
    from albumentations.core.utils import DataProcessor


class InvocationOwner(Protocol):
    """Defines an identity for call-local sampling and processor state. It keeps transient execution values off
    the reusable configured graph node that owns this key.
    """

    invocation_key: object


@dataclass(slots=True)
class _ReservedRandomStreams:
    """Holds Python and NumPy streams for an invocation or execution thread. It creates generators lazily so
    deterministic pipeline routes allocate no random state.
    """

    random_generator: np.random.Generator | None = None
    py_random: random.Random | None = None
    random_generator_factory: Callable[[], np.random.Generator] | None = None
    py_random_factory: Callable[[], random.Random] | None = None
    epoch: int | None = None

    def get_random_generator(self) -> np.random.Generator:
        """Returns the NumPy generator, creating it only when a sampler needs direct array-valued randomness rather than
        scalar choices.
        """
        if self.random_generator is None:
            if self.random_generator_factory is None:
                msg = "random-stream lease has no NumPy generator"
                raise RuntimeError(msg)
            self.random_generator = self.random_generator_factory()
        return self.random_generator

    def get_py_random(self) -> random.Random:
        """Returns the invocation's Python generator, constructing it from the reserved factory only when probability
        or scalar parameter sampling needs a random choice.
        """
        if self.py_random is None:
            if self.py_random_factory is None:
                msg = "random-stream lease has no Python generator"
                raise RuntimeError(msg)
            self.py_random = self.py_random_factory()
        return self.py_random


@dataclass(slots=True)
class _InvocationRandomState:
    """Share lazy RNG streams with sampling views without retaining an invocation."""

    seed: int | None = None
    random_stream_reserver: Callable[[], _ReservedRandomStreams] | None = None
    _py_random: random.Random | None = None
    _random_generator: np.random.Generator | None = None
    _reserved_random_streams: _ReservedRandomStreams | None = None

    def random_streams(self) -> _ReservedRandomStreams:
        if self._reserved_random_streams is None:
            seed = self.seed
            self._reserved_random_streams = (
                _ReservedRandomStreams(
                    random_generator_factory=lambda: np.random.default_rng(seed),
                    py_random_factory=lambda: random.Random(seed),
                )
                if self.random_stream_reserver is None
                else self.random_stream_reserver()
            )
        return self._reserved_random_streams

    @property
    def random_generator(self) -> np.random.Generator:
        if self._random_generator is None:
            self._random_generator = self.random_streams().get_random_generator()
        return self._random_generator

    @property
    def py_random(self) -> random.Random:
        if self._py_random is None:
            self._py_random = self.random_streams().get_py_random()
        return self._py_random


class InvocationRngOwner:
    """Owns configured seed sources for transforms and Compose nodes. It resolves thread-local streams without
    retaining generators that belong to active calls.

    A configured object owns the source pair for its configuring thread and derives one private pair for every other
    execution thread. An :class:`InvocationContext` only resolves the source for the active call; it never stores an
    active generator on the configured object.
    """

    invocation_key: object  # set by every concrete owner

    def _initialize_invocation_rng(self, seed: int | None) -> None:
        """Initialize an owner's seed fields and lock during construction so concurrent first calls cannot race and
        sampling state stays outside the configured graph.

        A pipeline is constructed once and called many times during training. Creating
        the lock in the constructor keeps first-call initialization race-free without
        putting lock installation on the execution path. Generators and thread-local
        streams remain deferred until this object becomes a sampling root.
        """
        self.seed = seed
        self._base_seed = seed
        self._manual_random_state = False
        self._rng_context: _RuntimeRngContext | None = None
        self._rng_initialized = False
        self._seed_lock = threading.Lock()

    def _ensure_configured_random_sources(self) -> None:
        """Create locks and sources only when this object supplies root randomness, leaving configured
        graph children lightweight until they are invoked directly.

        Child graph nodes resolve randomness through the active
        :class:`InvocationContext` before reaching this method, so their dormant
        owner stays allocation-free for the lifetime of an ordinary Compose graph.
        """
        if self._rng_initialized:
            return

        with self._seed_lock:
            if self._rng_initialized:
                return
            runtime_context = None if self._base_seed is None else _get_runtime_rng_context(self._base_seed)
            effective_seed = runtime_context.effective_seed if runtime_context else self._base_seed
            self._configured_random_generator = np.random.default_rng(effective_seed)
            self._configured_py_random = random.Random(effective_seed)
            self._rng_context = runtime_context
            self._invocation_index = 1
            self._rng_epoch = 0
            self._concurrent_random_generator = copy.deepcopy(self._configured_random_generator)
            self._concurrent_py_random = copy.copy(self._configured_py_random)
            # None defers an unseeded owner's worker stream to its first use, so construction takes no stream number.
            self._rng_process_id = None if self._base_seed is None else _synced_process_id(runtime_context)
            self._rng_source_thread_id = threading.get_ident()
            self._thread_rng_streams = threading.local()
            self._rng_initialized = True

    def _use_configured_random_sources(self) -> None:
        """Create configured sources and bind them to the current process before a caller draws from them."""
        self._ensure_configured_random_sources()
        self._sync_runtime_random_state()

    def _ensure_rng_lock(self) -> None:
        """Recreate a process-local seed lock after deserialization so future generator replacement and stream
        reservation stay synchronized across callers.
        """
        if not hasattr(self, "_seed_lock"):
            self._seed_lock = threading.Lock()

    @property
    def random_generator(self) -> np.random.Generator:
        """Returns the active invocation NumPy generator or configured source, preserving the familiar interface
        without sharing active call state.
        """
        invocation = get_current_invocation()
        if invocation is not None and invocation.owns(self):
            return invocation.random_generator
        self._use_configured_random_sources()
        return self._configured_random_generator

    @random_generator.setter
    def random_generator(self, value: np.random.Generator) -> None:
        self._use_configured_random_sources()
        with self._seed_lock:
            self._configured_random_generator = value
            self._invalidate_thread_random_sources()

    @property
    def py_random(self) -> random.Random:
        """Returns the active invocation Python generator or configured source, preserving the familiar interface
        without sharing active call state.
        """
        invocation = get_current_invocation()
        if invocation is not None and invocation.owns(self):
            return invocation.py_random
        self._use_configured_random_sources()
        return self._configured_py_random

    @py_random.setter
    def py_random(self, value: random.Random) -> None:
        self._use_configured_random_sources()
        with self._seed_lock:
            self._configured_py_random = value
            self._invalidate_thread_random_sources()

    def _invalidate_thread_random_sources(self) -> None:
        """Invalidates cached thread streams after a generator replacement, so the next call uses supplied manual
        state rather than an earlier reservation.
        """
        self._ensure_rng_lock()
        self._manual_random_state = True
        self._invocation_index = 1
        self._rng_epoch += 1
        configured_random_generator = self._configured_random_generator
        if configured_random_generator is not None:
            self._concurrent_random_generator = copy.deepcopy(configured_random_generator)
        configured_py_random = self._configured_py_random
        if configured_py_random is not None:
            self._concurrent_py_random = copy.copy(configured_py_random)
        self._rng_process_id = os.getpid()
        self._rng_source_thread_id = threading.get_ident()
        self._thread_rng_streams = threading.local()

    def _create_invocation_context(
        self,
        *,
        collect_applied: bool,
        root_key: object | None = None,
        invocation_seed: int | None = None,
        prime_py_random: bool = False,
    ) -> InvocationContext:
        """Creates a call-local context with lazy streams and primes Python randomness only for a root probability
        decision that runs before activation.
        """
        reserve = None if invocation_seed is not None else self._reserve_invocation_streams
        if not prime_py_random:
            # The common path needs only the four leading fields, even with a Lambda in the graph.
            return InvocationContext(invocation_seed, reserve, collect_applied, root_key)
        streams = (
            _ReservedRandomStreams(
                random_generator_factory=lambda: np.random.default_rng(invocation_seed),
                py_random=random.Random(invocation_seed),
            )
            if invocation_seed is not None
            else self._reserve_invocation_streams()
        )
        return InvocationContext(
            invocation_seed,
            reserve,
            collect_applied,
            root_key,
            _py_random=streams.get_py_random(),
            _reserved_random_streams=streams,
        )

    def create_sampling_context(self, applied_overrides: Any | None = None) -> SamplingContext:
        """Create a direct sampler view backed by an owner's configured stream so tests and utilities can exercise
        sampling without a full transform call.

        This is for tests and internal utilities that intentionally sample without
        invoking a transform. Normal transform execution receives its context from
        `apply_in_invocation`.
        """
        return SamplingContext(
            _random_state=_InvocationRandomState(random_stream_reserver=self._reserve_invocation_streams),
            applied_overrides={} if applied_overrides is None else applied_overrides,
        )

    def _reserve_invocation_streams(self) -> _ReservedRandomStreams:
        """Returns this execution thread's random-stream pair without steady-state locks, ensuring concurrent threads
        never share mutable generators.

        The thread that configured this owner advances its original stream, preserving serial seeded behavior. Other
        threads initialize a private derived stream once. Compose calls are synchronous, so one thread cannot overlap
        two root invocations; concurrent threads therefore never share a mutable generator.
        """
        self._use_configured_random_sources()
        local = self._thread_rng_streams
        streams = getattr(local, "streams", None)
        if streams is not None and streams.epoch == self._rng_epoch:
            return streams

        with self._seed_lock:
            streams = getattr(local, "streams", None)
            if streams is not None and streams.epoch == self._rng_epoch:
                return streams

            if threading.get_ident() == self._rng_source_thread_id:
                configured_random_generator = self._configured_random_generator
                configured_py_random = self._configured_py_random
                if configured_random_generator is None or configured_py_random is None:
                    msg = "configured random-stream pair is missing"
                    raise RuntimeError(msg)
                streams = _ReservedRandomStreams(
                    random_generator=configured_random_generator,
                    py_random=configured_py_random,
                    epoch=self._rng_epoch,
                )
            else:
                if self._manual_random_state or self._base_seed is None:
                    numpy_seed = int(
                        self._concurrent_random_generator.integers(
                            np.iinfo(np.uint64).max,
                            dtype=np.uint64,
                        ),
                    )
                    python_seed = self._concurrent_py_random.getrandbits(64)
                else:
                    seed = _derive_invocation_seed(
                        base_seed=self._base_seed,
                        runtime_context=self._rng_context,
                        invocation_index=self._invocation_index,
                        random_generator=None,
                        py_random=None,
                        manual=False,
                    )
                    numpy_seed = seed
                    python_seed = seed
                streams = _ReservedRandomStreams(
                    random_generator_factory=lambda: np.random.default_rng(numpy_seed),
                    py_random_factory=lambda: random.Random(python_seed),
                    epoch=self._rng_epoch,
                )
            self._invocation_index += 1
            local.streams = streams
        return streams

    def set_random_state(
        self,
        random_generator: np.random.Generator,
        py_random: random.Random,
        *,
        runtime_context: _RuntimeRngContext | None = None,
        manual: bool = True,
    ) -> None:
        """Sets explicit Python and NumPy generators for future call-local streams, using caller-provided state rather
        than automatic DataLoader worker seeding.
        """
        self._set_random_state(
            random_generator,
            py_random,
            runtime_context=runtime_context,
            manual=manual,
        )

    def _set_random_state(
        self,
        random_generator: np.random.Generator,
        py_random: random.Random,
        *,
        runtime_context: _RuntimeRngContext | None,
        manual: bool,
    ) -> None:
        self._ensure_rng_lock()
        with self._seed_lock:
            self._install_random_state(random_generator, py_random, runtime_context=runtime_context, manual=manual)

    def _install_random_state(
        self,
        random_generator: np.random.Generator,
        py_random: random.Random,
        *,
        runtime_context: _RuntimeRngContext | None,
        manual: bool,
    ) -> None:
        """Replace the configured sources. The caller holds `_seed_lock`."""
        if not self._rng_initialized:
            self._rng_epoch = 0
        self._configured_random_generator = random_generator
        self._configured_py_random = py_random
        self._rng_context = runtime_context
        self._manual_random_state = manual
        # The configured thread owns stream zero; derived thread sources start at a distinct index.
        self._invocation_index = 1
        self._rng_epoch += 1
        self._concurrent_random_generator = copy.deepcopy(random_generator)
        self._concurrent_py_random = copy.copy(py_random)
        self._rng_source_thread_id = threading.get_ident()
        self._thread_rng_streams = threading.local()
        self._rng_initialized = True
        # Written last: other threads read it without the lock to skip synchronization.
        self._rng_process_id = os.getpid() if manual else _synced_process_id(runtime_context)

    def set_random_seed(self, seed: int | None) -> None:
        """Sets the configured seed for reproducible call-local streams. A DataLoader worker seed is combined when
        execution crosses into a worker process.
        """
        self.seed = seed
        self._base_seed = seed
        runtime_context = None if seed is None else _get_runtime_rng_context(seed)
        effective_seed = runtime_context.effective_seed if runtime_context else seed
        self._set_random_state(
            np.random.default_rng(effective_seed),
            random.Random(effective_seed),
            runtime_context=runtime_context,
            manual=False,
        )
        if seed is None:
            self._rng_process_id = None

    def _sync_runtime_random_state(self) -> None:
        """Refreshes automatic sources at a DataLoader process boundary, or on an unseeded owner's first use, while
        leaving manual generators unchanged for caller control.
        """
        if not self._rng_initialized:
            return

        current_process_id = os.getpid()
        if getattr(self, "_rng_process_id", None) == current_process_id:
            return
        with self._seed_lock:
            if getattr(self, "_rng_process_id", None) == current_process_id:
                return
            runtime_context = None if self._manual_random_state else _get_runtime_rng_context(self._base_seed)
            if runtime_context is not None and _should_sync_runtime_rng(
                current_context=self._rng_context,
                runtime_context=runtime_context,
            ):
                self._install_random_state(
                    np.random.default_rng(runtime_context.effective_seed),
                    random.Random(runtime_context.effective_seed),
                    runtime_context=runtime_context,
                    manual=False,
                )
            self._rng_process_id = current_process_id

    def _get_invocation_pickle_state(self) -> dict[str, Any]:
        """Returns serializable configured state without process-local locks or thread reservations, which cannot
        safely cross a pickle or DataLoader worker boundary.
        """
        state = self.__dict__.copy()
        state.pop("_seed_lock", None)
        state.pop("_thread_rng_streams", None)
        state.pop("_concurrent_random_generator", None)
        return state

    def _restore_invocation_pickle_state(self, state: dict[str, Any]) -> None:
        """Restores configured state from pickle and recreates locks and thread reservations so receiving workers have
        no inherited active state.
        """
        self.__dict__.update(state)
        self._seed_lock = threading.Lock()
        if self._rng_initialized:
            self._invocation_index = 1
            self._rng_epoch = 0
            self._thread_rng_streams = threading.local()
            configured_py_random = self._configured_py_random
            if configured_py_random is None:
                msg = "pickled invocation owner has no configured Python random stream"
                raise RuntimeError(msg)
            configured_random_generator = self._configured_random_generator
            if configured_random_generator is None:
                msg = "pickled invocation owner has no configured NumPy random stream"
                raise RuntimeError(msg)
            self._concurrent_random_generator = copy.deepcopy(configured_random_generator)
            self._concurrent_py_random = copy.copy(configured_py_random)
        _restore_runtime_rng_state(self)


@dataclass(slots=True)
class TransformInvocationState:
    """Stores parameters and realized configuration from one transform call. It keeps replay and observation data off
    the configured transform object.
    """

    params: dict[Any, Any] | None = None
    applied_config: dict[str, Any] | None = None
    skip_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ChannelRestorationState:
    """Keep original object identity with the normalized optional-channel value."""

    canonical_target: str
    original_value: Any
    normalized_value: Any


def _annotation_snapshot(rows: np.ndarray) -> tuple[tuple[int, ...], np.dtype[Any], bytes]:
    """Capture numeric annotation rows, including strided views, before an override can edit them in place."""
    return rows.shape, rows.dtype, rows.tobytes()


@dataclass(slots=True)
class _PostTransformHook:
    """Track rows a custom override can edit without a filter scheduled by the child."""

    owner_key: object
    child: _CompiledChild
    before: dict[str, tuple[tuple[int, ...], np.dtype[Any], bytes]]
    filtered_bound_boxes: bool = False

    def requires_filter(self, processor: DataProcessor[Any], data: dict[str, Any]) -> bool:
        if self.child.requires_filter(processor):
            return True
        for name in processor.data_fields:
            if name in data and _annotation_snapshot(data[name]) != self.before.get(name):
                return True
        return False


@dataclass(slots=True)
class ComposeInvocationState:
    """Stores grayscale normalization and instance-binding details for one Compose call. It prevents temporary target
    metadata from leaking into another sample.
    """

    channel_restorations: dict[str, ChannelRestorationState] = field(default_factory=dict)
    instance_count: int | None = None
    repack_after_processors: bool = False
    replay_label_metadata: dict[str, LabelReplayState] | None = None
    replay_visits: list[tuple[int, dict[str, Any]]] | None = None
    replay_applied: bool = False
    annotation_policy: Compose | None = None


@dataclass(slots=True)
class InvocationObservation:
    """Keeps caller-local snapshots from an observing call, exposing detached parameters without retaining configured
    transforms or shared state.
    """

    first_transform_key: object | None = None
    first_transform_state: TransformInvocationState | None = None
    transforms: dict[object, TransformInvocationState] | None = None

    def get_transform_state(self, transform: InvocationOwner) -> TransformInvocationState | None:
        """Returns observation state for `transform` through its stable identity. It retains no configured owner and
        later execution cannot mutate the published snapshot.
        """
        if self.first_transform_key is transform.invocation_key:
            return self.first_transform_state
        return None if self.transforms is None else self.transforms.get(transform.invocation_key)


@dataclass(slots=True, eq=False)
class _InvocationBinding:
    """Context copies share this binding, so exiting the call releases its invocation in every copy."""

    invocation: InvocationContext | None


@dataclass(slots=True)
class InvocationContext:
    """Owns mutable state for one augmentation call, including streams, parameters, target sessions, and normalization
    decisions. Configured graphs remain reusable.

    The context contains the root random streams, per-transform sampled values, cloned target processors, and
    normalization state. Configured Compose and BasicTransform objects remain reusable across calls.
    """

    seed: int | None = None
    random_stream_reserver: Callable[[], _ReservedRandomStreams] | None = None
    collect_applied: bool = False
    root_key: object | None = None
    graph_keys: frozenset[object] | None = None  # every node below a container root
    has_tensor_inputs: bool | None = None
    vector_fields_validated: bool = False
    frame_state: FrameBinding | None = None
    copy_id_strides: tuple[int, int] = (0, 0)  # (boxes, keypoints) while a border copies bound instances
    keypoints_bound_to_masks: bool = False  # instance binding without boxes
    handling_mask_keypoints: bool = False  # only the canonical target, never an independent alias
    _py_random: random.Random | None = None
    _random_generator: np.random.Generator | None = None
    _reserved_random_streams: _ReservedRandomStreams | None = None
    _random_state: _InvocationRandomState | None = None
    _first_transform_key: object | None = None
    _first_transform_state: TransformInvocationState | None = None
    _transform_states: dict[object, TransformInvocationState] | None = None
    _first_compose_key: object | None = None
    _first_compose_state: ComposeInvocationState | None = None
    _compose_states: dict[object, ComposeInvocationState] | None = None
    _processor_sessions: dict[int, dict[str, Any]] | None = None
    active_processors: dict[str, Any] | None = None
    check_each_transform: tuple[DataProcessor[Any], ...] | None = None
    post_transform_hook: _PostTransformHook | None = None
    _active_processors_by_id: dict[int, Any] | None = None
    _filtered_processor_ids: set[int] | None = None
    _sampling_context: SamplingContext | None = None
    trace_session: Any | None = None
    replay_params: dict[object, dict[str, Any]] | None = None
    replay_plans: dict[object, dict[str, Any]] | None = None
    lambda_callback_active: bool = False
    lambda_protected_keys: frozenset[object] | None = None
    lambda_direct_keys: set[object] | None = None
    lambda_read_origin: _LambdaCallbackScope | None = None
    observing: bool = False  # a trace observer is running, so its calls are helper calls
    _activation_token: Token[_InvocationBinding | None] | None = None

    def owns(self, node: InvocationOwner) -> bool:
        """Tell configured nodes of this call from helpers that user code holds. Only nodes use the call's streams."""
        key = node.invocation_key
        return key is self.root_key or (self.graph_keys is not None and key in self.graph_keys)

    def prepare_lambda_call(self, parent: InvocationContext) -> None:
        """Borrow the row schema even for an image-only intermediary that can forward captured rows."""
        self.active_processors = parent.active_processors
        self._active_processors_by_id = parent._active_processors_by_id
        self._processor_sessions = parent._processor_sessions
        self.check_each_transform = parent.check_each_transform
        self.frame_state = parent.frame_state
        self.keypoints_bound_to_masks = parent.keypoints_bound_to_masks
        self.handling_mask_keypoints = parent.handling_mask_keypoints
        self.copy_id_strides = parent.copy_id_strides
        policy = parent.annotation_policy
        if policy is not None:
            self.compose_state(policy).annotation_policy = policy
        if parent.replay_params is not None:
            self.replay_params = {}

    def finish_lambda_call(self) -> None:
        """Release borrowed processor and binding state on every exit, including sampler errors."""
        self.active_processors = None
        self._active_processors_by_id = None
        self._processor_sessions = None
        self.check_each_transform = None
        self.frame_state = None
        self.replay_params = None
        if self._first_compose_state is not None:
            self._first_compose_state.annotation_policy = None

    def register_lambda_helper(self, helper: InvocationOwner) -> None:
        """Record entry separately from publication. Even a first skip can hide a configured result."""
        if self.lambda_direct_keys is None:
            self.lambda_direct_keys = {helper.invocation_key}
        else:
            self.lambda_direct_keys.add(helper.invocation_key)

    def callback_transform_state(self, helper: InvocationOwner) -> TransformInvocationState | None:
        """Look up a direct call in the current completed observation and other keys on the read owner."""
        scope = lambda_callback_scope(self)
        owner = self if scope is None else scope.read_owner(self)
        entered = owner.lambda_direct_keys is not None and helper.invocation_key in owner.lambda_direct_keys
        # Code reads the latest completed result on every route. Only a trace observer reads the retained records.
        if entered and not self.observing:
            return get_completed_transform_state(helper)
        return owner.get_transform_state(helper) if owner.collect_applied else None

    def record_lambda_result(self, helper: InvocationOwner, *, completed: bool) -> None:
        """Retain successful external states for observers without replacing any configured graph result."""
        if not self.collect_applied:
            return
        observation = _LAST_COMPLETED_OBSERVATION.get() if completed else None
        if observation is None or observation.first_transform_key is helper.invocation_key:
            self._retain_external_state(helper, None if observation is None else observation.first_transform_state)
            if observation is None or observation.transforms is None:
                return
        else:
            self._retain_external_state(helper, observation.get_transform_state(helper))
        if observation.transforms is not None:
            for key, state in observation.transforms.items():
                if key is not helper.invocation_key:
                    self._retain_external_state(ObservationKey(key), state)
        elif (
            observation.first_transform_key is not None and observation.first_transform_key is not helper.invocation_key
        ):
            self._retain_external_state(
                ObservationKey(observation.first_transform_key), observation.first_transform_state
            )

    def _retain_external_state(self, helper: InvocationOwner, source: TransformInvocationState | None) -> None:
        if self.lambda_protected_keys is not None and helper.invocation_key in self.lambda_protected_keys:
            return
        target = self.transform_state(helper)
        target.params = None if source is None else source.params
        target.applied_config = None if source is None else source.applied_config
        target.skip_reason = None if source is None else source.skip_reason

    def apply_mask_bound_target(
        self, key: str, handler: Callable[..., Any], value: Any, params: Mapping[str, Any]
    ) -> Any:
        """Distinguish the canonical keypoints from aliases even when a handler copies or delegates."""
        outer = self.handling_mask_keypoints
        self.handling_mask_keypoints = key == "keypoints"
        try:
            return handler(value, **params)
        finally:
            self.handling_mask_keypoints = outer

    def _random_streams(self) -> _ReservedRandomStreams:
        """Keep root-only probability checks free of sampling-state allocation."""
        if self._reserved_random_streams is None:
            if self._random_state is not None:
                self._reserved_random_streams = self._random_state.random_streams()
            else:
                seed = self.seed
                self._reserved_random_streams = (
                    _ReservedRandomStreams(
                        random_generator_factory=lambda: np.random.default_rng(seed),
                        py_random_factory=lambda: random.Random(seed),
                    )
                    if self.random_stream_reserver is None
                    else self.random_stream_reserver()
                )
        return self._reserved_random_streams

    def _get_random_state(self) -> _InvocationRandomState:
        """Share streams already used by the root probability check."""
        if self._random_state is None:
            self._random_state = _InvocationRandomState(
                seed=self.seed,
                random_stream_reserver=self.random_stream_reserver,
                _py_random=self._py_random,
                _random_generator=self._random_generator,
                _reserved_random_streams=self._reserved_random_streams,
            )
        return self._random_state

    @property
    def random_generator(self) -> np.random.Generator:
        """Returns this invocation's NumPy stream and creates it only for array-valued random sampling, so deterministic
        routes retain a zero-allocation fast path.
        """
        if self._random_generator is None:
            self._random_generator = self._random_streams().get_random_generator()
        return self._random_generator

    @property
    def py_random(self) -> random.Random:
        """Returns this invocation's Python stream and creates it only for probability or scalar sampling, so
        deterministic routes retain a zero-allocation fast path.
        """
        if self._py_random is None:
            self._py_random = self._random_streams().get_py_random()
        return self._py_random

    def transform_state(self, transform: InvocationOwner) -> TransformInvocationState:
        """Returns mutable call-local state for `transform` using a compact first slot. It grows into a mapping only
        when one invocation observes multiple transform nodes.
        """
        key = transform.invocation_key
        if self._first_transform_key is key:
            if self._first_transform_state is None:
                msg = "first transform key requires a state"
                raise RuntimeError(msg)
            return self._first_transform_state
        if self._first_transform_key is None:
            state = TransformInvocationState()
            self._first_transform_key = key
            self._first_transform_state = state
            return state
        if self._transform_states is None:
            first_state = self._first_transform_state
            if first_state is None:
                msg = "first transform key requires a state"
                raise RuntimeError(msg)
            self._transform_states = {self._first_transform_key: first_state}
        cached_state = self._transform_states.get(key)
        if cached_state is None:
            cached_state = TransformInvocationState()
            self._transform_states[key] = cached_state
        return cached_state

    def get_transform_state(self, transform: InvocationOwner) -> TransformInvocationState | None:
        """Returns state without allocating a record for skipped leaves, keeping observing invocations cheap when
        callers only inspect the active transform.
        """
        key = transform.invocation_key
        if self._first_transform_key is key:
            return self._first_transform_state
        return None if self._transform_states is None else self._transform_states.get(key)

    def compose_state(self, compose: InvocationOwner) -> ComposeInvocationState:
        """Returns normalization and instance-binding state for `compose` using one compact slot, adding a mapping only
        when nested composition nodes need state.
        """
        key = compose.invocation_key
        if self._first_compose_key is key:
            if self._first_compose_state is None:
                msg = "first compose key requires a state"
                raise RuntimeError(msg)
            return self._first_compose_state
        if self._first_compose_key is None:
            state = ComposeInvocationState()
            self._first_compose_key = key
            self._first_compose_state = state
            return state
        if self._compose_states is None:
            first_state = self._first_compose_state
            if first_state is None:
                msg = "first compose key requires a state"
                raise RuntimeError(msg)
            self._compose_states = {self._first_compose_key: first_state}
        cached_state = self._compose_states.get(key)
        if cached_state is None:
            cached_state = ComposeInvocationState()
            self._compose_states[key] = cached_state
        return cached_state

    def get_compose_state(self, compose: InvocationOwner) -> ComposeInvocationState | None:
        """Returns existing state for `compose` without allocating on no-op paths, so postprocessing can distinguish
        real grayscale normalization from an untouched input.
        """
        key = compose.invocation_key
        if self._first_compose_key is key:
            return self._first_compose_state
        return None if self._compose_states is None else self._compose_states.get(key)

    @property
    def annotation_policy(self) -> Compose | None:
        """Return the root binding policy from the first Compose state."""
        state = self._first_compose_state
        return None if state is None else state.annotation_policy

    def processors(self, configured_processors: dict[str, Any]) -> dict[str, Any]:
        """Returns per-call processor sessions cloned from the configured mapping. This isolates mutable label encoders
        and metadata from other calls sharing the pipeline.

        Processor policy and target aliases are immutable during execution. Label encoders and metadata are not: each
        session gets a fresh LabelManager so categorical labels from one sample cannot affect another sample.
        """
        configured_id = id(configured_processors)
        if self._processor_sessions is None:
            self._processor_sessions = {}
        sessions = self._processor_sessions.get(configured_id)
        if sessions is not None:
            return sessions

        sessions = {}
        for name, processor in configured_processors.items():
            if hasattr(processor, "__slots__"):  # slot values are not in __dict__
                session = copy.copy(processor)
            else:
                # A shallow clone without the copy protocol, which costs three times as much on every call.
                session = object.__new__(type(processor))
                session.__dict__.update(processor.__dict__)
            session.label_manager = LabelManager()
            session.coordinate_dtypes = {}
            sessions[name] = session
        self._processor_sessions[configured_id] = sessions
        return sessions

    def activate_processors(self, configured_processors: dict[str, Any]) -> dict[str, Any]:
        """Create and activate per-call annotation sessions at the root so leaves share mutable labels
        without persistent processor injection through the configured graph.

        Configured processors remain policy owned by the root Compose. Leaves retrieve
        only these call-local sessions, so building a graph never injects mutable
        annotation state into every transform node.
        """
        sessions = self.processors(configured_processors)
        self.active_processors = sessions
        self._active_processors_by_id = {
            id(configured_processor): sessions[name] for name, configured_processor in configured_processors.items()
        }
        return sessions

    def get_processor(self, name: str) -> Any | None:
        """Return the active annotation processor for this invocation, keeping each leaf detached
        from root configuration and sessions owned by other callers.
        """
        processors = self.active_processors
        return None if processors is None else processors.get(name)

    def get_processor_session(self, configured_processor: DataProcessor[Any]) -> Any | None:
        """Return a call-local session for this policy identity, letting nested containers filter
        annotations without mutating persistent root configuration.
        """
        if self._active_processors_by_id is None:
            return None
        return self._active_processors_by_id.get(id(configured_processor))

    def sampling_context(self, applied_overrides: Any) -> SamplingContext:
        """Reuse an explicit sampling view while replacing its policy sink, so samplers see call-local streams without
        allocating a new context per leaf.

        The view exposes call-local RNG streams without requiring transform samplers
        to read a ContextVar. Its policy sink is replaced before each sampler so
        observation remains isolated while ordinary calls keep discarding policy.
        """
        context = self._sampling_context
        if context is None:
            context = SamplingContext(_random_state=self._get_random_state(), applied_overrides=applied_overrides)
            self._sampling_context = context
        else:
            context.applied_overrides = applied_overrides
        return context

    def run_post_transform_hook(
        self, owner: BaseCompose, child: _CompiledChild, data: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """Expose the current edge and detect edits made in place before super() runs."""
        previous = self.post_transform_hook
        before = {
            name: _annotation_snapshot(data[name])
            for processor in self.check_each_transform or ()
            if not child.requires_filter(processor)
            for name in processor.data_fields
            if name in data
        }
        hook = _PostTransformHook(owner.invocation_key, child, before)
        self.post_transform_hook = hook
        try:
            result = owner.check_data_post_transform(data)
            return result, hook.filtered_bound_boxes
        finally:
            self.post_transform_hook = previous
            # The hook may have changed rows after delegating, invalidating even earlier checks.
            self._filtered_processor_ids = None

    def mark_processor_filtered(self, configured_processor: object) -> None:
        """Remember that this policy filtered after a node so root finalization avoids scanning,
        clipping, and relabeling the same target data a second time in one call.

        The configured processor identity is stable policy; the call-local session is
        intentionally not. Recording the policy key lets the root reuse its last
        per-node filtering decision instead of scanning the same annotations again.
        """
        if self._filtered_processor_ids is None:
            self._filtered_processor_ids = set()
        self._filtered_processor_ids.add(id(configured_processor))

    def was_processor_filtered(self, configured_processor: object) -> bool:
        """Report whether this invocation already filtered one policy so root finalization skips
        duplicate clipping, label encoding, and target traversal work.
        """
        return self._filtered_processor_ids is not None and id(configured_processor) in self._filtered_processor_ids

    def observation(self) -> InvocationObservation:
        """Builds a detached observation from transform state without retaining configured transforms or processor
        sessions after the completed invocation.
        """
        return InvocationObservation(
            first_transform_key=self._first_transform_key,
            first_transform_state=self._first_transform_state,
            transforms=self._transform_states,
        )

    def __enter__(self) -> None:
        """Publishes this call-local context for dynamic transform access and saves its reset token, keeping configured
        graph nodes free of active execution data.
        """
        self._activation_token = bind_invocation(self)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Publishes completed observations or clears stale caller data, then resets this context even when transform
        execution raises before normal postprocessing.
        """
        try:
            if exc_type is None and self.collect_applied:
                _LAST_COMPLETED_OBSERVATION.set(self.observation())
            elif _LAST_COMPLETED_OBSERVATION.get() is not None:
                _LAST_COMPLETED_OBSERVATION.set(None)
        finally:
            token = self._activation_token
            if token is None:
                msg = "invocation context manager exited before entering"
                raise RuntimeError(msg)
            unbind_invocation(self, token)
            self._activation_token = None


@dataclass(slots=True)
class SamplingContext:
    """Carry one invocation's random streams and realized-policy sink, so samplers receive call-local state explicitly
    instead of reading a reusable configured object.
    """

    _random_state: _InvocationRandomState
    applied_overrides: Any

    @classmethod
    def from_seed(cls, seed: int | None, applied_overrides: Any | None = None) -> SamplingContext:
        """Build an isolated sampling view from a fixed seed, making direct sampler tests and small utilities
        deterministic without configuring an owner.
        """
        return cls(
            _random_state=_InvocationRandomState(seed=seed),
            applied_overrides={} if applied_overrides is None else applied_overrides,
        )

    @classmethod
    def from_owner(cls, owner: InvocationRngOwner, applied_overrides: Any | None = None) -> SamplingContext:
        """Build a direct sampler view that advances an owner's configured stream, preserving its seeded sequence
        without a full transform application.
        """
        return owner.create_sampling_context(applied_overrides)

    @property
    def random_generator(self) -> np.random.Generator:
        """Expose the invocation-local NumPy generator for array-valued sampling, creating its reserved stream only
        when a sampler needs it.
        """
        return self._random_state.random_generator

    @property
    def py_random(self) -> random.Random:
        """Expose the invocation-local Python generator for probabilities and scalar choices, creating its reserved
        stream only when a sampler needs it.
        """
        return self._random_state.py_random


_CURRENT_INVOCATION: ContextVar[_InvocationBinding | None] = ContextVar("albumentations_invocation", default=None)
_LAST_COMPLETED_OBSERVATION: ContextVar[InvocationObservation | None] = ContextVar(
    "albumentations_completed_observation",
    default=None,
)


def bind_invocation(owner: InvocationContext) -> Token[_InvocationBinding | None]:
    """Give each active call a binding shared with copies of its Python context."""
    return _CURRENT_INVOCATION.set(_InvocationBinding(owner))


def unbind_invocation(owner: InvocationContext, token: Token[_InvocationBinding | None]) -> None:
    """Restore the caller and expire the binding independently of observation publication."""
    binding = _CURRENT_INVOCATION.get()
    _CURRENT_INVOCATION.reset(token)
    if binding is not None and binding.invocation is owner:
        binding.invocation = None


@dataclass(slots=True)
class ObservationKey:
    """Stand for a transform by its identity alone, without retaining it."""

    invocation_key: object


@dataclass(slots=True)
class _LambdaCallbackScope:
    """Identify calls made by the current target function, expiring even in copies of its context."""

    owner: InvocationContext | None
    origin: _LambdaCallbackScope | None = None

    def read_owner(self, current: InvocationContext) -> InvocationContext:
        """Resolve a deterministic call's read origin only after matching the live routing owner."""
        if self.origin is None or self.origin.owner is None:
            return current
        return self.origin.owner


_LAMBDA_CALLBACK: ContextVar[_LambdaCallbackScope | None] = ContextVar("albumentations_lambda_callback", default=None)


def lambda_callback_scope(invocation: InvocationContext) -> _LambdaCallbackScope | None:
    """Select a live target callback only on its own invocation."""
    scope = _LAMBDA_CALLBACK.get()
    return scope if scope is not None and scope.owner is invocation else None


@contextmanager
def helper_scope(invocation: InvocationContext, live: _LambdaCallbackScope | None) -> Generator[_LambdaCallbackScope]:
    """Yield the scope that collects the helpers of one call: the live Lambda scope, or one lasting for this call."""
    if live is not None:
        yield live
        return
    scope = _LambdaCallbackScope(invocation, invocation.lambda_read_origin)
    token = _LAMBDA_CALLBACK.set(scope)
    try:
        yield scope
    finally:
        scope.owner = None
        scope.origin = None
        _LAMBDA_CALLBACK.reset(token)


def call_lambda_callback(owner: InvocationContext, fn: Callable[..., Any], value: Any, /, **params: Any) -> Any:
    """Keep the active parent visible to callback code while distinguishing direct calls from graph edges."""
    scope = _LambdaCallbackScope(owner, owner.lambda_read_origin)
    token = _LAMBDA_CALLBACK.set(scope)
    previous = owner.lambda_callback_active
    owner.lambda_callback_active = True
    try:
        return fn(value, **params)
    finally:
        scope.owner = None
        scope.origin = None
        owner.lambda_callback_active = previous
        _LAMBDA_CALLBACK.reset(token)


@dataclass(slots=True)
class _LambdaBinding:
    """Bind a helper without publishing or clearing the body's latest result on exit."""

    child: InvocationContext
    origin: _LambdaCallbackScope | None
    token: Token[_InvocationBinding | None] = field(init=False)

    def __enter__(self) -> None:
        self.token = bind_invocation(self.child)
        self.child.lambda_read_origin = self.origin

    def __exit__(self, *exc_info: object) -> None:
        self.child.lambda_read_origin = None
        unbind_invocation(self.child, self.token)


def bind_lambda_call(child: InvocationContext, origin: _LambdaCallbackScope | None) -> _LambdaBinding:
    """Use a standalone deterministic publication boundary under a live parent."""
    return _LambdaBinding(child, origin)


def register_returned_helpers(scope: _LambdaCallbackScope, child: InvocationContext) -> None:
    """Propagate direct identities across independent owners, including skipped or displaced results."""
    keys = child.lambda_direct_keys
    if (
        not keys
        or scope.owner is None
        or get_current_invocation() is not scope.owner
        or _LAMBDA_CALLBACK.get() is not scope
    ):
        return
    owner = scope.read_owner(scope.owner)
    if owner.lambda_direct_keys is None:
        owner.lambda_direct_keys = keys.copy()
    else:
        owner.lambda_direct_keys.update(keys)


def wrap_observer(observer: Callable[[TraceRecord], None]) -> Callable[[TraceRecord], None]:
    """Run calls made during notification as helper calls that keep the next callback's completed result."""

    # The active invocation is read at notification time: a closure over it would be a cycle through the trace.
    def notify(record: TraceRecord) -> None:
        invocation = cast("InvocationContext", get_current_invocation())
        token = _LAST_COMPLETED_OBSERVATION.set(None)
        outer = invocation.observing
        invocation.observing = True
        entered = invocation.lambda_direct_keys
        invocation.lambda_direct_keys = None if entered is None else entered.copy()
        try:
            observer(record)
        finally:
            invocation.observing = outer
            invocation.lambda_direct_keys = entered
            _LAST_COMPLETED_OBSERVATION.reset(token)

    return notify


def get_current_invocation() -> InvocationContext | None:
    """Returns the invocation active in this thread or task, letting transform RNG and state access resolve call-local
    values without configured-object mutation.
    """
    binding = _CURRENT_INVOCATION.get()
    return None if binding is None else binding.invocation


def get_completed_transform_state(transform: InvocationOwner) -> TransformInvocationState | None:
    """Returns detached state from the caller's recent observing root call. Ordinary Compose execution intentionally
    discards observation data and returns no state.
    """
    observation = _LAST_COMPLETED_OBSERVATION.get()
    return None if observation is None else observation.get_transform_state(transform)


def publish_completed_transform_state(transform: InvocationOwner, state: TransformInvocationState) -> None:
    """Publishes a direct deterministic leaf's caller-local result after application without activating a full
    execution context when no state is read during dispatch.

    The fast path has no sampler, configured processors, or dynamic random access, so the state is already isolated in
    the synchronous direct call and can be published only after it returns.
    """
    _LAST_COMPLETED_OBSERVATION.set(
        InvocationObservation(
            first_transform_key=transform.invocation_key,
            first_transform_state=state,
        ),
    )


def clear_completed_observation() -> None:
    """Clears this caller's observation after a non-observing root call, so child parameter access never describes an
    earlier sample instead of the latest result.
    """
    if _LAST_COMPLETED_OBSERVATION.get() is not None:
        _LAST_COMPLETED_OBSERVATION.set(None)
