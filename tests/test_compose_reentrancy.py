"""Regression coverage for reentrant Compose execution on one configured pipeline."""

from __future__ import annotations

import copy
import pickle
import random
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import Context, ContextVar, copy_context
from threading import Event, Lock
from typing import Any, TypeVar

import numpy as np
import pytest
import torch

import albumentations as A
import albumentations.core.composition as composition_module
import albumentations.core.invocation as invocation_module
from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import SampledParams, TargetSet
from albumentations.core.transforms_interface import ImageOnlyTransform
from tests.helpers.contract_assertions import assert_contract_values_equal

T = TypeVar("T")
_caller_marker: ContextVar[int] = ContextVar("caller_marker")


class _BlockingNumpyOnlyProbe(ImageOnlyTransform):
    """Hold one fallback call inside transform dispatch until the test releases it."""

    def __init__(self, marker_range: tuple[int, int] = (0, 0)) -> None:
        super().__init__(p=1.0)
        self.marker_range = marker_range
        self.first_entered = Event()
        self.release_first = Event()
        self.second_entered = Event()

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        marker = int(data["image"][0, 0, 0])
        sampling.applied_overrides["marker_range"] = (marker, marker)
        return SampledParams(params={"marker": marker})

    def apply(self, image: np.ndarray, marker: int, **params: Any) -> np.ndarray:
        if marker == 1:
            self.first_entered.set()
            assert self.release_first.wait(timeout=5)
        else:
            self.second_entered.set()
        return image


class _BlockingRandomProbe(_BlockingNumpyOnlyProbe):
    """Record the active Python stream while two calls overlap."""

    def __init__(self) -> None:
        super().__init__()
        self.py_random_ids: list[int] = []
        self._ids_lock = Lock()

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        with self._ids_lock:
            self.py_random_ids.append(id(sampling.py_random))
        return super().sample_parameters(params, data, targets, sampling)


class _NumpyRandomMarker(ImageOnlyTransform):
    """Expose one NumPy-sampled value through the image for worker-stream tests."""

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        del params, data, targets
        return SampledParams(
            params={"marker": int(sampling.random_generator.integers(np.iinfo(np.int64).max, dtype=np.int64))},
        )

    def apply(self, image: np.ndarray, marker: int, **params: Any) -> np.ndarray:
        del params
        return np.full_like(image, marker)


class _BlockingDeterministicFlip(A.HorizontalFlip):
    """Force two context-free deterministic direct calls to overlap."""

    def __init__(self) -> None:
        super().__init__(p=1.0)
        self.first_entered = Event()
        self.release_first = Event()
        self.second_entered = Event()

    def apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
        if image.shape[0] == 5:
            self.first_entered.set()
            assert self.release_first.wait(timeout=5)
        else:
            self.second_entered.set()
        return super().apply(image, **params)


class _BlockingFrameBatchProbe(A.NoOp):
    def __init__(self) -> None:
        super().__init__(p=1.0)
        self.first_entered = Event()
        self.release_first = Event()
        self.second_entered = Event()

    def apply_to_images(self, images: np.ndarray, **params: Any) -> np.ndarray:
        del params
        marker = int(images[0, 0, 0, 0])
        if marker == 1:
            self.first_entered.set()
            assert self.release_first.wait(timeout=5)
        else:
            self.second_entered.set()
        return images


class _ExplicitExternalSampler(ImageOnlyTransform):
    """Use the supported sampling contract from outside the built-in augmentation package."""

    def __init__(self) -> None:
        super().__init__(p=1.0)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        del params, data, targets
        return SampledParams(params={"offset": sampling.py_random.randint(1, 7)})

    def apply(self, image: np.ndarray, offset: int, **params: Any) -> np.ndarray:
        del params
        return image + np.uint8(offset)


class _ContextOnlyRootProbabilityCompose(A.Compose):
    """Fail if a root probability decision reads the configured object directly."""

    def should_apply(self, force_apply: bool = False) -> bool:
        msg = "root probability must use its invocation context"
        raise AssertionError(msg)


class _CallIndependentCompose(ImageOnlyTransform):
    """Call a separately configured public Compose from an outer transform."""

    def __init__(self, inner: A.Compose) -> None:
        super().__init__(p=1.0)
        self.inner = inner

    def apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
        return self.inner(image=image)["image"]


class _CallIndependentTraceCompose(_CallIndependentCompose):
    """Exercise the traced public entry point from an outer transform."""

    def apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
        return self.inner.run_with_trace(image=image).data["image"]


class _FailAfterSampling(ImageOnlyTransform):
    """Raise after sampling so a failed invocation cannot publish partial state."""

    def __init__(self, marker: int = 137) -> None:
        super().__init__(p=1.0)
        self.marker = marker

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        del params, data, targets
        sampling.applied_overrides["marker"] = self.marker
        return SampledParams(params={"marker": self.marker})

    def apply(self, image: np.ndarray, marker: int, **params: Any) -> np.ndarray:
        del image, marker, params
        raise RuntimeError("intentional execution failure")


def _wait(event: Event) -> None:
    assert event.wait(timeout=5)


def _submit(
    executor: ThreadPoolExecutor,
    function: Callable[[], T],
) -> Future[T]:
    return executor.submit(function)


def test_compose_overlaps_tensor_fallback_calls_and_keeps_applied_params_isolated() -> None:
    probe = _BlockingNumpyOnlyProbe()
    compose = A.Compose([probe], save_applied_params=True, strict=True)

    first_image = torch.full((3, 5, 7), 1, dtype=torch.uint8)
    first_mask = torch.full((5, 7), 11, dtype=torch.uint8)
    second_image = torch.full((3, 5, 7), 2, dtype=torch.uint8)

    def run_first() -> tuple[dict[str, Any], dict[str, Any]]:
        result = compose(image=first_image, mask=first_mask)
        return result, probe.applied_config

    def run_second() -> tuple[dict[str, Any], dict[str, Any]]:
        result = compose(image=second_image)
        return result, probe.applied_config

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = _submit(executor, run_first)
        _wait(probe.first_entered)
        second_future = _submit(executor, run_second)
        _wait(probe.second_entered)

        probe.release_first.set()
        (first_result, first_observation) = first_future.result(timeout=5)
        (second_result, second_observation) = second_future.result(timeout=5)

    assert isinstance(first_result["image"], torch.Tensor)
    assert isinstance(first_result["mask"], torch.Tensor)
    assert isinstance(second_result["image"], torch.Tensor)
    torch.testing.assert_close(first_result["image"], first_image)
    torch.testing.assert_close(first_result["mask"], first_mask)
    torch.testing.assert_close(second_result["image"], second_image)
    assert first_result["applied_transforms"][0][1] == {"marker_range": (1, 1)}
    assert second_result["applied_transforms"][0][1] == {"marker_range": (2, 2)}
    assert first_observation == {"marker_range": (1, 1)}
    assert second_observation == {"marker_range": (2, 2)}


def test_plain_compose_discards_child_observations() -> None:
    transform = A.HorizontalFlip(p=1.0)
    transform(image=np.zeros((5, 7, 3), dtype=np.uint8))
    assert transform.get_applied_params()

    A.Compose([transform])(image=np.zeros((5, 7, 3), dtype=np.uint8))

    assert transform.get_applied_params() == {}
    assert transform.get_applied_config() == {}


def test_rejected_trace_preserves_other_thread_observation() -> None:
    leaf = A.RandomBrightnessContrast(p=1.0)
    pipeline = A.Compose([leaf], seed=137, save_applied_params=True)
    image = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    rejecting_ready = Event()
    preserving_ready = Event()
    rejection_finished = Event()

    def reject_trace() -> None:
        pipeline(image=image, invocation_seed=137)
        prior_params = copy.deepcopy(leaf.get_applied_params())
        prior_config = copy.deepcopy(leaf.get_applied_config())
        assert prior_params
        assert prior_config
        rejecting_ready.set()
        try:
            _wait(preserving_ready)
            with pytest.raises(ValueError, match=r"^Unknown trace snapshot targets: missing$"):
                pipeline.run_with_trace(image=image, options=A.TraceOptions(snapshot_targets=("missing",)))
            assert leaf.get_applied_params() == {}
            assert leaf.get_applied_config() == {}
        finally:
            rejection_finished.set()

    def preserve_observation() -> None:
        pipeline(image=image, invocation_seed=271)
        prior_params = copy.deepcopy(leaf.get_applied_params())
        prior_config = copy.deepcopy(leaf.get_applied_config())
        assert prior_params
        assert prior_config
        preserving_ready.set()
        _wait(rejecting_ready)
        _wait(rejection_finished)
        assert_contract_values_equal(leaf.get_applied_params(), prior_params)
        assert_contract_values_equal(leaf.get_applied_config(), prior_config)

    with ThreadPoolExecutor(max_workers=2) as executor:
        rejecting_future = _submit(executor, reject_trace)
        preserving_future = _submit(executor, preserve_observation)
        try:
            rejecting_future.result(timeout=5)
            preserving_future.result(timeout=5)
        finally:
            rejecting_ready.set()
            preserving_ready.set()
            rejection_finished.set()


def test_rejected_trace_preserves_active_outer_invocation() -> None:
    leaf = A.RandomBrightnessContrast(p=1.0)
    pipeline = A.Compose([leaf], seed=137)
    image = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    observed: list[A.TraceRecord] = []
    rejected_callbacks: list[A.TraceRecord] = []

    def reject_during_leaf(record: A.TraceRecord) -> None:
        if record.node_kind != "leaf" or observed:
            return
        observed.append(record)
        outer_invocation = invocation_module.get_current_invocation()
        prior_params = copy.deepcopy(leaf.get_applied_params())
        prior_config = copy.deepcopy(leaf.get_applied_config())
        assert outer_invocation is not None
        assert prior_params
        assert prior_config

        with pytest.raises(ValueError, match=r"^Unknown trace snapshot targets: missing$"):
            pipeline.run_with_trace(
                image=image,
                options=A.TraceOptions(snapshot_targets=("missing",), observer=rejected_callbacks.append),
            )

        assert invocation_module.get_current_invocation() is outer_invocation
        assert_contract_values_equal(leaf.get_applied_params(), prior_params)
        assert_contract_values_equal(leaf.get_applied_config(), prior_config)
        assert rejected_callbacks == []

    result = pipeline.run_with_trace(image=image, options=A.TraceOptions(observer=reject_during_leaf))
    result_params = leaf.get_applied_params()
    result_config = leaf.get_applied_config()
    assert result_params
    assert result_config
    assert len(observed) == 1
    assert invocation_module.get_current_invocation() is None
    reference_leaf = A.RandomBrightnessContrast(p=1.0)
    reference = A.Compose([reference_leaf], seed=137).run_with_trace(image=image)

    assert_contract_values_equal(result.data, reference.data)
    assert_contract_values_equal(result_params, reference_leaf.get_applied_params())
    assert_contract_values_equal(result_config, reference_leaf.get_applied_config())


def _copy_active_context() -> Context:
    assert invocation_module.get_current_invocation() is not None
    token = _caller_marker.set(137)
    try:
        return copy_context()
    finally:
        _caller_marker.reset(token)


def _streams(owner: A.BasicTransform | A.BaseCompose) -> tuple[object, dict[str, Any]]:
    return owner.py_random.getstate(), copy.deepcopy(owner.random_generator.bit_generator.state)


def _random_pair(strict: bool = False) -> A.Compose:
    return A.Compose([A.RandomBrightnessContrast(p=1) for _ in range(2)], seed=137, strict=strict)


def _random_flip() -> A.OneOf:
    return A.OneOf([A.HorizontalFlip(p=1), A.VerticalFlip(p=1)], p=1)


def _deferred_helper(helper_type: str) -> A.BasicTransform | A.BaseCompose:
    helper: A.BasicTransform | A.BaseCompose
    if helper_type == "one_of":
        helper = _random_flip()
    else:
        leaf = A.RandomBrightnessContrast(p=1)
        helper = leaf if helper_type == "leaf" else A.Sequential([leaf], p=1)
    helper.set_random_seed(271)
    return helper


@pytest.mark.parametrize("helper_type", ["leaf", "sequential", "one_of"])
@pytest.mark.parametrize("stop", ["success", "first", "second", "root"])
def test_expired_invocation_streams(helper_type: str, stop: str) -> None:
    _check_deferred_streams(helper_type, stop, invocation_seed=None)


def test_expired_invocation_streams_explicit_seed() -> None:
    _check_deferred_streams("one_of", "success", invocation_seed=137)


def _check_deferred_streams(helper_type: str, stop: str, invocation_seed: int | None) -> None:
    image = np.arange(768, dtype=np.uint8).reshape(16, 16, 3)
    pipeline, peer = _random_pair(), _random_pair()
    copies: list[Context] = []
    paths: list[tuple[int, ...]] = []
    expected_paths = [(0,), (1,), ()]
    stop_at = {"first": 1, "second": 2, "root": 3, "success": None}[stop]
    oracle = random.Random(137)
    for _ in range(2 if stop == "first" else 4):
        oracle.random()

    def run_prefix(parent: A.Compose, events: list[tuple[int, ...]]) -> None:
        def observe(record: A.TraceRecord) -> None:
            events.append(record.node_path)
            if parent is pipeline and len(events) == 1:
                copies.append(_copy_active_context())
            if invocation_seed is not None and not record.node_path:
                active = invocation_module.get_current_invocation()
                assert active is not None
                assert active.py_random.getstate() == oracle.getstate()
            if len(events) == stop_at:
                raise RuntimeError("prefix stopped")

        with pytest.raises(RuntimeError, match=r"^prefix stopped$") if stop_at else nullcontext():
            parent.run_with_trace(
                image=image, invocation_seed=invocation_seed, options=A.TraceOptions(observer=observe)
            )
        assert events == expected_paths[:stop_at]
        for leaf in parent.transforms:
            assert isinstance(leaf, A.RandomBrightnessContrast)
            assert bool(leaf.get_applied_params()) == (stop_at is None)
            assert bool(leaf.get_applied_config()) == (stop_at is None)

    run_prefix(pipeline, paths)
    run_prefix(peer, [])
    configured = random.Random(137) if invocation_seed is not None else oracle
    expected = configured.getstate(), np.random.default_rng(137).bit_generator.state
    assert _streams(pipeline) == _streams(peer) == expected

    helper, twin = _deferred_helper(helper_type), _deferred_helper(helper_type)
    (captured,) = copies
    clean = Context()
    for _ in range(2):
        previous_python, previous_numpy = _streams(helper)
        actual = captured.run(helper, image=image.copy())
        assert_contract_values_equal(actual, clean.run(twin, image=image.copy()))
        python_state, numpy_state = _streams(helper)
        assert (python_state, numpy_state) == _streams(twin)
        if helper_type == "one_of":
            assert numpy_state != previous_numpy
        else:
            assert python_state != previous_python
        assert paths == expected_paths[:stop_at]
        assert _streams(pipeline) == expected
        assert captured[_caller_marker] == 137
    assert_contract_values_equal(pipeline(image=image), peer(image=image))
    assert _streams(pipeline) == _streams(peer)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("traced", [False, True], ids=["plain", "traced"])
def test_expired_invocation_validation(strict: bool, fail: bool, traced: bool) -> None:
    image = np.arange(768, dtype=np.uint8).reshape(16, 16, 3)
    copies: list[Context] = []

    def capture(value: Any, **kwargs: Any) -> Any:
        if not copies:
            copies.append(_copy_active_context())
            if fail:
                raise RuntimeError("capture stopped")
        return value

    with pytest.raises(RuntimeError, match=r"^capture stopped$") if fail else nullcontext():
        if traced:
            _random_pair(strict).run_with_trace(image=image, options=A.TraceOptions(observer=capture))
        else:
            pipeline = A.Compose(
                [A.Lambda(image=capture, name="capture", p=1)], strict=strict, save_applied_params=False
            )
            pipeline(image=image[..., 0].copy())
    (captured,) = copies
    assert captured[_caller_marker] == 137
    gradient = np.zeros((16, 16, 2), dtype=np.uint8)

    def reject_and_retry(context: Context, selector: A.BaseCompose) -> dict[str, Any]:
        selector.set_random_seed(271)
        before = _streams(selector)
        with pytest.raises(TypeError, match=r"^gradient must have dtype float16 or float32, got uint8$"):
            context.run(selector, image=image, gradient=gradient)
        assert _streams(selector) == before
        field = gradient.astype(np.float32)
        result = context.run(selector, image=image, gradient=field)
        if isinstance(selector, A.Sequential):
            assert result["image"] is image
            assert result["gradient"] is field
        return result

    original = {"image": image.copy(), "gradient": gradient.astype(np.float32)}
    expected = reject_and_retry(Context(), A.Sequential([A.NoOp(p=1)], p=1))
    assert_contract_values_equal(expected, original)
    assert_contract_values_equal(reject_and_retry(captured, A.Sequential([A.NoOp(p=1)], p=1)), expected)
    assert_contract_values_equal(expected, original)
    selector, twin = _random_flip(), _random_flip()
    twin.set_random_seed(271)
    retried = reject_and_retry(captured, selector)
    assert_contract_values_equal(retried, Context().run(twin, image=image, gradient=gradient.astype(np.float32)))
    assert _streams(selector) == _streams(twin)
    if not traced:

        def call_direct() -> tuple[dict[str, Any], dict[str, Any]]:
            leaf = A.RandomBrightnessContrast(p=1)
            leaf.set_random_seed(271)
            leaf(image=image)
            return leaf.get_applied_params(), leaf.get_applied_config()

        params, config = captured.run(call_direct)
        assert params and config
        assert_contract_values_equal((params, config), Context().run(call_direct))


@pytest.mark.parametrize("inner_error", [False, True])
def test_expired_invocation_nested_root(inner_error: bool) -> None:
    image = np.arange(9, dtype=np.uint8).reshape(1, 3, 3)
    graph = A.Compose([A.NoOp(p=1), A.HorizontalFlip(p=0.5)])
    inner = A.Compose([A.NoOp(p=1)])
    helper = A.HorizontalFlip(p=0.5)
    helper.set_random_seed(271)
    helper_expected = image[:, ::-1] if random.Random(271).random() < 0.5 else image
    oracle = random.Random(137)
    before_graph_draw = oracle.getstate()
    graph_expected = image[:, ::-1] if oracle.random() < 0.5 else image
    outer_copies: list[Context] = []
    inner_copies: list[Context] = []
    observed: list[tuple[int, ...]] = []

    def observe(record: A.TraceRecord) -> None:
        observed.append(record.node_path)
        outer = invocation_module.get_current_invocation()
        assert outer is not None
        if record.node_kind == "composition" and not record.node_path:
            assert outer.py_random.getstate() == oracle.getstate()
        if record.node_path != (0,) or outer_copies:
            return
        outer_copies.append(_copy_active_context())

        def capture_inner(event: A.TraceRecord) -> None:
            if event.node_kind == "leaf":
                assert invocation_module.get_current_invocation() is not outer
                inner_copies.append(_copy_active_context())
                if inner_error:
                    raise RuntimeError("inner stopped")

        with pytest.raises(RuntimeError, match=r"^inner stopped$") if inner_error else nullcontext():
            inner.run_with_trace(image=image, options=A.TraceOptions(observer=capture_inner))
        assert invocation_module.get_current_invocation() is outer
        assert outer_copies[0].run(invocation_module.get_current_invocation) is outer
        assert inner_copies[0].run(invocation_module.get_current_invocation) is None
        assert_contract_values_equal(helper(image=image)["image"], helper_expected)
        assert outer.py_random.getstate() == before_graph_draw

    result = graph.run_with_trace(image=image, invocation_seed=137, options=A.TraceOptions(observer=observe))
    assert_contract_values_equal(result.data["image"], graph_expected)
    for context in [*outer_copies, *inner_copies]:
        assert context.run(invocation_module.get_current_invocation) is None
        assert context[_caller_marker] == 137
    prior = observed.copy()
    own: list[A.TraceRecord] = []
    inner_copies[0].run(inner.run_with_trace, image=image, options=A.TraceOptions(observer=own.append))
    assert [event.node_path for event in own] == [(0,), ()]
    assert observed == prior and len(inner_copies) == 1
    assert inner_copies[0].run(invocation_module.get_current_invocation) is None


def test_all_skipped_compose_discards_child_observations_without_a_context() -> None:
    transform = A.HorizontalFlip(p=1.0)
    transform(image=np.zeros((5, 7, 3), dtype=np.uint8))
    assert transform.get_applied_params()
    transform.p = 0.0

    A.Compose([transform])(image=np.zeros((5, 7, 3), dtype=np.uint8))

    assert transform.get_applied_params() == {}
    assert transform.get_applied_config() == {}


def test_deterministic_direct_transform_keeps_caller_local_observation() -> None:
    transform = _BlockingDeterministicFlip()
    first_image = np.full((5, 7, 3), 1, dtype=np.uint8)
    second_image = np.full((6, 7, 3), 2, dtype=np.uint8)

    def run(image: np.ndarray) -> tuple[tuple[int, ...], np.ndarray]:
        result = transform(image=image)
        return transform.get_applied_params()["params"]["shape"], result["image"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = _submit(executor, lambda: run(first_image))
        _wait(transform.first_entered)
        second_future = _submit(executor, lambda: run(second_image))
        _wait(transform.second_entered)
        transform.release_first.set()
        first_params, first_result = first_future.result(timeout=5)
        second_params, second_result = second_future.result(timeout=5)

    assert first_params == first_image.shape
    assert second_params == second_image.shape
    np.testing.assert_array_equal(first_result, np.flip(first_image, axis=1))
    np.testing.assert_array_equal(second_result, np.flip(second_image, axis=1))


def test_compose_concurrent_threads_have_private_random_streams() -> None:
    probe = _BlockingRandomProbe()
    compose = A.Compose([probe], seed=137)
    first_image = np.full((5, 7, 3), 1, dtype=np.uint8)
    second_image = np.full((5, 7, 3), 2, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = _submit(executor, lambda: compose(image=first_image))
        _wait(probe.first_entered)
        second_future = _submit(executor, lambda: compose(image=second_image))
        _wait(probe.second_entered)

        probe.release_first.set()
        first_future.result(timeout=5)
        second_future.result(timeout=5)

    assert len(probe.py_random_ids) == 2
    assert len(set(probe.py_random_ids)) == 2


def test_manual_numpy_random_state_seeds_worker_streams() -> None:
    """A worker must preserve the manual NumPy source instead of deriving both streams from Python RNG state."""
    image = np.zeros((1, 1, 1), dtype=np.int64)

    def make_compose(numpy_seed: int) -> A.Compose:
        compose = A.Compose([_NumpyRandomMarker(p=1.0)])
        compose.set_random_state(np.random.default_rng(numpy_seed), random.Random(137))
        return compose

    first = make_compose(11)
    second = make_compose(29)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first_marker = int(executor.submit(lambda: first(image=image)["image"][0, 0, 0]).result(timeout=5))
        second_marker = int(executor.submit(lambda: second(image=image)["image"][0, 0, 0]).result(timeout=5))

    assert first_marker != second_marker


def test_root_probability_uses_the_invocation_random_stream() -> None:
    compose = _ContextOnlyRootProbabilityCompose([A.NoOp(p=1.0)], p=0.5, seed=137)

    result = compose(image=np.zeros((5, 7, 3), dtype=np.uint8))

    assert result["image"].shape == (5, 7, 3)


def test_unactivated_compose_preserves_shape_validation_for_explicit_channel_targets() -> None:
    """Mismatched explicit-channel targets must not bypass the root shape contract."""
    compose = A.Compose([A.NoOp(p=1.0)])

    with pytest.raises(ValueError, match=r"image \(5, 7\).*mask \(4, 7\)"):
        compose(
            image=np.zeros((5, 7, 3), dtype=np.uint8),
            mask=np.zeros((4, 7, 1), dtype=np.uint8),
        )


def test_public_compose_called_inside_a_transform_opens_an_independent_root() -> None:
    image = np.full((7, 9, 3), 127, dtype=np.uint8)
    inner = A.Compose([A.RandomBrightnessContrast(brightness_limit=(0.2, 0.2), contrast_limit=(0, 0), p=1.0)], seed=137)
    outer = A.Compose([A.NoOp(p=0.5), _CallIndependentCompose(inner)], seed=271)

    expected = A.Compose(
        [A.RandomBrightnessContrast(brightness_limit=(0.2, 0.2), contrast_limit=(0, 0), p=1.0)],
        seed=137,
    )(image=image)["image"]
    actual = outer(image=image)["image"]

    np.testing.assert_array_equal(actual, expected)


def test_deterministic_public_compose_called_inside_a_traced_transform_is_independent() -> None:
    """A public inner root must not inherit the outer trace through the ordinary executor."""
    image = np.full((7, 9, 3), 127, dtype=np.uint8)
    inner = A.Compose([A.HorizontalFlip(p=1.0)])
    outer = A.Compose([_CallIndependentCompose(inner)])

    traced = outer.run_with_trace(image=image)

    assert [record.node_path for record in traced.records if record.node_kind == "leaf"] == [(0,)]


def test_compose_initializes_its_root_random_source_at_construction() -> None:
    """A configured root has no first-call RNG initialization work to race."""
    compose = A.Compose([A.NoOp(p=1.0)], seed=137)
    assert hasattr(compose, "_seed_lock")
    assert compose._rng_initialized

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            invocation_module,
            "_get_runtime_rng_context",
            lambda _seed: pytest.fail("Compose must not initialize root RNG during a call"),
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = _submit(executor, compose._ensure_configured_random_sources)
            second = _submit(executor, compose._ensure_configured_random_sources)
            first.result(timeout=5)
            second.result(timeout=5)


@pytest.mark.parametrize(
    "container",
    [
        A.Compose([A.NoOp(p=1.0)]),
        A.OneOf([A.NoOp(p=1.0)], p=1.0),
        A.SomeOf([A.NoOp(p=1.0)], n=1, p=1.0),
        A.RandomOrder([A.NoOp(p=1.0)], n=1, p=1.0),
        A.OneOrOther(A.NoOp(p=1.0), A.NoOp(p=1.0), p=1.0),
        A.SelectiveChannelTransform([A.NoOp(p=1.0)], channels=(0, 1, 2), p=1.0),
        A.Sequential([A.NoOp(p=1.0)], p=1.0),
    ],
)
def test_configured_containers_receive_invocation_without_contextvar_lookup(
    container: A.BaseCompose,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured edges use their explicit invocation rather than rediscovering it."""
    invocation = container._new_invocation_context()
    image = np.zeros((5, 7, 3), dtype=np.uint8)

    with invocation:
        monkeypatch.setattr(
            composition_module,
            "get_current_invocation",
            lambda: pytest.fail("configured container performed a ContextVar lookup"),
        )
        result = container.apply_in_invocation(invocation, force_apply=False, image=image)

    np.testing.assert_array_equal(result["image"], image)


def test_unactivated_compiled_graph_matches_observed_container_execution() -> None:
    """The ordinary recursive loop preserves selector and leaf decisions exactly."""

    def make_compose(*, save_applied_params: bool) -> A.Compose:
        return A.Compose(
            [
                A.OneOf([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)], p=1.0),
                A.SomeOf([A.NoOp(p=0.5), A.RandomRotate90(p=1.0)], n=1, p=1.0),
                A.RandomOrder([A.NoOp(p=0.5), A.NoOp(p=1.0)], n=1, p=1.0),
                A.OneOrOther(A.NoOp(p=1.0), A.Transpose(p=1.0), p=0.5),
                A.Sequential([A.RandomBrightnessContrast(p=0.5), A.NoOp(p=1.0)], p=1.0),
            ],
            p=0.75,
            seed=137,
            save_applied_params=save_applied_params,
            strict=True,
        )

    image = np.arange(17 * 19 * 3, dtype=np.uint8).reshape(17, 19, 3)
    ordinary = make_compose(save_applied_params=False)
    observed = make_compose(save_applied_params=True)

    assert ordinary._unactivated_compiled_graph
    ordinary_result = ordinary(image=image.copy())
    observed_result = observed(image=image.copy())

    np.testing.assert_array_equal(ordinary_result["image"], observed_result["image"])


def test_external_transform_using_sampling_context_uses_the_ordinary_executor() -> None:
    """A current custom transform receives the same fast route as built-in transforms."""
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    ordinary = A.Compose([_ExplicitExternalSampler()], seed=137, strict=True)
    observed = A.Compose([_ExplicitExternalSampler()], seed=137, save_applied_params=True, strict=True)

    assert ordinary._unactivated_compiled_graph
    ordinary_result = ordinary(image=image.copy())
    observed_result = observed(image=image.copy())

    np.testing.assert_array_equal(ordinary_result["image"], observed_result["image"])


def test_public_trace_called_inside_a_transform_opens_an_independent_root() -> None:
    image = np.full((7, 9, 3), 127, dtype=np.uint8)
    inner = A.Compose([A.RandomBrightnessContrast(brightness_limit=(0.2, 0.2), contrast_limit=(0, 0), p=1.0)], seed=137)
    outer = A.Compose([A.NoOp(p=0.5), _CallIndependentTraceCompose(inner)], seed=271)

    expected = A.Compose(
        [A.RandomBrightnessContrast(brightness_limit=(0.2, 0.2), contrast_limit=(0, 0), p=1.0)],
        seed=137,
    )(image=image)["image"]
    actual = outer(image=image)["image"]

    np.testing.assert_array_equal(actual, expected)


def test_failed_compose_invocation_does_not_publish_partial_observation() -> None:
    transform = _FailAfterSampling()

    with pytest.raises(RuntimeError, match="intentional execution failure"):
        A.Compose([transform], save_applied_params=True)(image=np.zeros((5, 7, 3), dtype=np.uint8))

    assert transform.get_applied_params() == {}
    assert transform.get_applied_config() == {}


def test_input_validation_failure_clears_previous_observation() -> None:
    transform = A.RandomBrightnessContrast(p=1.0)
    compose = A.Compose(
        [transform],
        additional_targets={"image2": "image"},
        save_applied_params=True,
    )
    image = np.zeros((5, 7, 3), dtype=np.uint8)

    compose(image=image)
    assert transform.get_applied_config()

    with pytest.raises(ValueError, match="requires canonical target"):
        compose(image2=image)

    assert transform.get_applied_params() == {}
    assert transform.get_applied_config() == {}


def test_root_probability_skip_clears_previous_observation() -> None:
    transform = A.HorizontalFlip(p=1.0)
    transform(image=np.zeros((5, 7, 3), dtype=np.uint8))
    assert transform.get_applied_params()

    A.Compose([transform], p=0.0)(image=np.zeros((5, 7, 3), dtype=np.uint8))

    assert transform.get_applied_params() == {}


def test_unactivated_compose_does_not_publish_leaf_observation() -> None:
    """An unactivated ordinary root keeps Compose calls from exposing child-local state."""
    transform = A.NoOp(p=1.0)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    transform(image=image)
    assert transform.get_applied_params()

    A.Compose([transform], p=1.0)(image=image)

    assert transform.get_applied_params() == {}


def test_traced_compose_overlaps_tensor_fallback_calls() -> None:
    probe = _BlockingNumpyOnlyProbe()
    compose = A.Compose([probe], strict=True)

    first_image = torch.full((3, 5, 7), 1, dtype=torch.uint8)
    first_mask = torch.full((5, 7), 11, dtype=torch.uint8)
    second_image = torch.full((3, 5, 7), 2, dtype=torch.uint8)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = _submit(executor, lambda: compose.run_with_trace(image=first_image, mask=first_mask).data)
        _wait(probe.first_entered)
        second_future = _submit(executor, lambda: compose.run_with_trace(image=second_image).data)
        _wait(probe.second_entered)

        probe.release_first.set()
        first_result = first_future.result(timeout=5)
        second_result = second_future.result(timeout=5)

    assert isinstance(first_result["image"], torch.Tensor)
    assert isinstance(first_result["mask"], torch.Tensor)
    assert isinstance(second_result["image"], torch.Tensor)
    torch.testing.assert_close(first_result["image"], first_image)
    torch.testing.assert_close(first_result["mask"], first_mask)
    torch.testing.assert_close(second_result["image"], second_image)


def test_traced_parent_and_direct_nested_compose_calls_overlap() -> None:
    probe = _BlockingNumpyOnlyProbe()
    nested = A.Compose([probe], strict=True, save_applied_params=True)
    compose = A.Compose([nested], strict=True)
    first_image = np.full((5, 7, 3), 1, dtype=np.uint8)
    second_image = np.full((5, 7), 2, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = _submit(executor, lambda: compose.run_with_trace(image=first_image).data)
        _wait(probe.first_entered)
        second_future = _submit(executor, lambda: nested.run_with_trace(image=second_image).data)
        _wait(probe.second_entered)

        probe.release_first.set()
        first_result = first_future.result(timeout=5)
        second_result = second_future.result(timeout=5)

    np.testing.assert_array_equal(first_result["image"], first_image)
    np.testing.assert_array_equal(second_result["image"], second_image)
    assert "applied_transforms" not in first_result
    assert len(second_result["applied_transforms"]) == 1


def test_compose_overlaps_grayscale_and_instance_binding_bookkeeping() -> None:
    probe = _BlockingNumpyOnlyProbe()
    compose = A.Compose(
        [probe],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        instance_binding=("masks", "bboxes"),
        strict=True,
    )

    first_image = np.full((5, 7), 1, dtype=np.uint8)
    second_image = np.full((5, 7), 2, dtype=np.uint8)
    first_instances = [
        {
            "mask": np.full((5, 7), 3, dtype=np.uint8),
            "bbox": np.array([0, 0, 7, 5], dtype=np.float32),
        },
        {
            "mask": np.full((5, 7), 4, dtype=np.uint8),
            "bbox": np.array([0, 0, 7, 5], dtype=np.float32),
        },
    ]
    second_instances = [
        {
            "mask": np.full((5, 7), 5, dtype=np.uint8),
            "bbox": np.array([0, 0, 7, 5], dtype=np.float32),
        },
    ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = _submit(executor, lambda: compose(image=first_image, instances=first_instances))
        _wait(probe.first_entered)
        second_future = _submit(executor, lambda: compose(image=second_image, instances=second_instances))
        _wait(probe.second_entered)

        probe.release_first.set()
        first_result = first_future.result(timeout=5)
        second_result = second_future.result(timeout=5)

    assert first_result["image"].shape == first_image.shape
    assert second_result["image"].shape == second_image.shape
    assert len(first_result["instances"]) == 2
    assert len(second_result["instances"]) == 1
    for actual, expected in zip(first_result["instances"], first_instances, strict=True):
        np.testing.assert_array_equal(actual["mask"], expected["mask"])
        np.testing.assert_array_equal(actual["bbox"], expected["bbox"])
    np.testing.assert_array_equal(second_result["instances"][0]["mask"], second_instances[0]["mask"])
    np.testing.assert_array_equal(second_result["instances"][0]["bbox"], second_instances[0]["bbox"])


def test_compose_overlaps_frame_instance_binding_calls_without_sharing_state() -> None:
    probe = _BlockingFrameBatchProbe()
    compose = A.Compose(
        [probe],
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        instance_binding=("masks", "bboxes"),
        frame_binding=("images", "frame_annotations"),
        strict=True,
    )

    def make_instances(counts: tuple[int, int], marker: int) -> list[dict[str, Any]]:
        return [
            {
                "instances": [
                    {
                        "mask": np.full((5, 7), marker + index, dtype=np.uint8),
                        "bbox": np.array([0, 0, 7, 5], dtype=np.float32),
                    }
                    for index in range(count)
                ],
            }
            for count in counts
        ]

    first_images = np.full((2, 5, 7, 3), 1, dtype=np.uint8)
    second_images = np.full((2, 5, 7, 3), 2, dtype=np.uint8)
    first_annotations = make_instances((1, 2), 10)
    second_annotations = make_instances((3, 1), 20)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = _submit(
            executor,
            lambda: compose(images=first_images, frame_annotations=first_annotations),
        )
        _wait(probe.first_entered)
        second_future = _submit(
            executor,
            lambda: compose(images=second_images, frame_annotations=second_annotations),
        )
        _wait(probe.second_entered)

        probe.release_first.set()
        first_result = first_future.result(timeout=5)
        second_result = second_future.result(timeout=5)

    assert [len(frame["instances"]) for frame in first_result["frame_annotations"]] == [1, 2]
    assert [len(frame["instances"]) for frame in second_result["frame_annotations"]] == [3, 1]
    assert first_result["frame_annotations"][0]["instances"][0]["mask"][0, 0] == 10
    assert second_result["frame_annotations"][0]["instances"][0]["mask"][0, 0] == 20


def test_compose_uses_a_fresh_label_processor_session_per_call() -> None:
    probe = _BlockingNumpyOnlyProbe()
    compose = A.Compose(
        [probe],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        strict=True,
    )
    image = np.full((5, 7, 3), 1, dtype=np.uint8)
    bboxes = np.array([[0, 0, 7, 5]], dtype=np.float32)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = _submit(executor, lambda: compose(image=image, bboxes=bboxes, labels=["cat"]))
        _wait(probe.first_entered)
        second_future = _submit(
            executor,
            lambda: compose(image=np.full_like(image, 2), bboxes=bboxes, labels=["dog"]),
        )
        _wait(probe.second_entered)

        probe.release_first.set()
        first_result = first_future.result(timeout=5)
        second_result = second_future.result(timeout=5)

    assert first_result["labels"] == ["cat"]
    assert second_result["labels"] == ["dog"]
    assert compose._configured_processors["bboxes"].label_manager.metadata == {}


def _flip_shape(flip: A.BasicTransform) -> tuple[int, ...] | None:
    params = flip.get_applied_params()
    config = flip.get_applied_config()
    assert params == flip.params and config == flip.applied_config
    assert bool(params) == bool(config)
    if params:
        assert config["p"] == flip.p
        return params["params"]["shape"]
    return None


def _lambda_result(root: A.Compose, mode: int, image: np.ndarray) -> dict[str, Any]:
    if mode % 2:
        return root.run_with_trace(image=image).data
    return root(image=image)


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("caught", [False, True])
def test_lambda_callback_public_trace_ownership(mode: int, caught: bool) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    outside, inside, probe = (A.HorizontalFlip(p=0.25) for _ in range(3))
    outside.set_random_seed(271)
    inside.set_random_seed(313)
    probe.set_random_seed(911)
    sentinel = ArithmeticError("inner")
    decisions = []
    owners = []

    def inner(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        owners.append(invocation_module.get_current_invocation())
        decisions.append(inside(image=value)["image"])
        return value

    child = A.Compose([A.Lambda(image=inner, p=1)], seed=137)

    def observer(rec: A.TraceRecord) -> None:
        if rec.node_path == (0,):
            assert invocation_module.get_current_invocation() is owners[-1]
            decisions.append(probe(image=image)["image"])
            if caught:
                raise sentinel

    def outer(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        before = invocation_module.get_current_invocation()
        assert (before is None) == (mode == 0)
        decisions.append(outside(image=value)["image"])
        assert invocation_module.get_current_invocation() is before
        options = A.TraceOptions(observer=observer)
        if caught:
            with pytest.raises(ArithmeticError) as error:
                child.run_with_trace(image=value, options=options)
            assert error.value is sentinel
        else:
            child.run_with_trace(image=value, options=options)
        assert owners[-1] is not None and owners[-1] is not before
        assert invocation_module.get_current_invocation() is before
        decisions.append(outside(image=value)["image"])
        return value

    root = A.Compose([A.Lambda(image=outer, p=1)], seed=137, save_applied_params=mode >= 2)
    first, second, third = random.Random(271), random.Random(313), random.Random(911)
    for _ in range(2):
        _lambda_result(root, mode, image)
        for stream, decision in zip((first, second, third, first), decisions, strict=True):
            np.testing.assert_array_equal(decision, image[:, ::-1] if stream.random() < 0.25 else image)
        decisions.clear()
        assert invocation_module.get_current_invocation() is None
        assert outside.py_random.getstate() == first.getstate()
        assert inside.py_random.getstate() == second.getstate()
        assert child.py_random.getstate() == random.Random(137).getstate()
        assert probe.py_random.getstate() == third.getstate()
        assert root.py_random.getstate() == random.Random(137).getstate()


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("container", [False, True])
def test_lambda_callback_live_observer_after_exit(copied: bool, container: bool) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    helper = A.Sequential([A.HorizontalFlip(p=1)], p=0.25) if container else A.HorizontalFlip(p=0.25)
    helper.set_random_seed(271)
    stream = random.Random(271)
    expected = image[:, ::-1] if stream.random() < 0.25 else image
    seen = []
    contexts = []

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        contexts.append(copy_context())
        return value

    def observe(event: A.TraceRecord) -> None:
        if event.node_path == (0,) and not seen:
            seen.append(True)
            result = contexts[0].run(helper, image=image) if copied else helper(image=image)
            np.testing.assert_array_equal(result["image"], expected)

    root = A.Compose([A.Lambda(image=callback, p=1)], seed=137)
    root.run_with_trace(image=image, options=A.TraceOptions(observer=observe))
    assert seen == [True]
    assert root.py_random.getstate() == random.Random(137).getstate()
    assert helper.py_random.getstate() == stream.getstate()


def test_lambda_callback_overlapping_callers() -> None:
    local = threading.local()
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    barrier = threading.Barrier(2)

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        owner = invocation_module.get_current_invocation()
        assert owner is not None
        barrier.wait(timeout=5)
        result = local.helper(image=value)
        barrier.wait(timeout=5)
        assert invocation_module.get_current_invocation() is owner
        return result["image"]

    root = A.Compose([A.Lambda(image=callback, p=1)], seed=137, save_applied_params=True)

    def run(seed: int, invocation_seed: int) -> None:
        local.helper = A.HorizontalFlip(p=0.25)
        peer = A.HorizontalFlip(p=0.25)
        local.helper.set_random_seed(seed)
        peer.set_random_seed(seed)
        reference = A.Compose([A.Lambda(p=1)], seed=137, save_applied_params=True)
        try:
            for _ in range(2):
                actual = root.run_with_trace(image=image, invocation_seed=invocation_seed).data
                assert invocation_module.get_current_invocation() is None
                shape = _flip_shape(local.helper)
                expected = peer(image=image)["image"]
                np.testing.assert_array_equal(actual["image"], expected)
                assert shape == _flip_shape(peer)
                assert (
                    actual["applied_transforms"]
                    == reference(image=image, invocation_seed=invocation_seed)["applied_transforms"]
                )
            np.testing.assert_array_equal(local.helper(image=image)["image"], peer(image=image)["image"])
        except BaseException:
            barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=2) as pool:
        one = _submit(pool, lambda: run(271, 137))
        two = _submit(pool, lambda: run(313, 911))
        one.result(timeout=5)
        two.result(timeout=5)


_NESTED_FAILURES = {"before", "after", "fast_failure", "repair_failure", "saved_failure"}


def _independent_callback(
    route: str, prior: bool, image: np.ndarray, small: np.ndarray, flip: A.HorizontalFlip, logged: list[Any]
) -> tuple[Callable[..., np.ndarray], A.Compose]:
    other = A.NoOp(p=1)
    sentinel = ValueError("independent call")
    fail = route in _NESTED_FAILURES
    direct = route in ("direct", "fast_failure")

    def inner(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        preceding = small.shape if route == "fast_failure" and not fail else image.shape if direct and prior else None
        assert _flip_shape(flip) == preceding
        if fail and route == "before":
            raise sentinel
        if route == "identity":
            return value
        result = flip(image=value)
        if fail:
            raise sentinel
        if route == "replace":
            other(image=value)
        return result["image"]

    nested = A.Lambda(image=inner, p=1)
    child = A.Compose(
        [nested], p=0 if route == "skip" else 1, seed=313, save_applied_params=route in ("saved", "saved_failure")
    )

    def middle(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return child(image=value)["image"]

    parent = A.Compose([A.Lambda(image=middle, p=1)], seed=911)
    sample = image if route.startswith("same") else small[..., 0] if route.startswith("repair") else small

    def invoke() -> np.ndarray:
        if direct:
            return nested(image=sample)["image"]
        if route == "traced":
            trace = child.run_with_trace(image=sample)
            assert [r.node_path for r in trace.records] == [(0,), ()]
            return trace.data["image"]
        return (parent if route == "double" else child)(image=sample)["image"]

    def first(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        nonlocal fail
        owner = invocation_module.get_current_invocation()
        if prior:
            flip(image=value)
        if fail:
            with pytest.raises(ValueError) as error:
                invoke()
            assert error.value is sentinel
            pixels = value
        else:
            pixels = invoke()
            np.testing.assert_array_equal(pixels, sample if route in ("skip", "identity") else sample[:, ::-1])
        assert invocation_module.get_current_invocation() is owner
        logged.append(_flip_shape(flip))
        decision = pixels if route.startswith("same") and logged[-1] else value[:, ::-1].copy() if logged[-1] else value
        if fail:
            fail = False
            invoke()
        return decision

    return first, child


def _assert_pixel_control(actual: dict[str, Any], control: dict[str, Any], mode: int) -> None:
    np.testing.assert_array_equal(actual["image"], control["image"])
    assert ("applied_transforms" in actual) == (mode >= 2)
    assert actual.get("applied_transforms") == control.get("applied_transforms")


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize(
    "route",
    [
        "same",
        "same_single",
        "small",
        "skip",
        "identity",
        "replace",
        "repair",
        "saved",
        "traced",
        "before",
        "after",
        "double",
        "direct",
        "fast_failure",
        "repair_failure",
        "saved_failure",
    ],
)
@pytest.mark.parametrize("prior", [True, False])
def test_lambda_callback_readback_nested_public_root(mode: int, route: str, prior: bool) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    small = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    flip = A.HorizontalFlip(p=1)
    flip.set_random_seed(271)
    direct = route in ("direct", "fast_failure")
    expected = image.shape if route.startswith("same") else small.shape
    if route in {"skip", "identity", "replace", "repair", "before", "repair_failure", "saved_failure"}:
        expected = None
    logged = []

    first, child = _independent_callback(route, prior, image, small, flip, logged)

    def second(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        if route not in _NESTED_FAILURES:
            logged.append(_flip_shape(flip))
        return value

    def observe(event: A.TraceRecord) -> None:
        if event.node_path and not direct:
            assert _flip_shape(flip) == (image.shape if prior else None)

    nodes = [A.Lambda(image=first, p=1)]
    if route != "same_single":
        nodes.append(A.Lambda(image=second, p=1))
    root = A.Compose(nodes, seed=137, save_applied_params=mode >= 2)
    if mode % 2:
        result = root.run_with_trace(image=image, options=A.TraceOptions(observer=observe))
        assert [r.node_path for r in result.records] == ([(0,), ()] if route == "same_single" else [(0,), (1,), ()])
        out = result.data
    else:
        out = root(image=image)
    assert logged == [None if route == "direct" else expected] * (1 if route in _NESTED_FAILURES else len(nodes))
    np.testing.assert_array_equal(out["image"], image[:, ::-1] if expected and route != "direct" else image)
    if mode and not direct:
        assert _flip_shape(flip) == (image.shape if prior else None)
    for obj, seed in [(root, 137), (child, 313), (flip, 271)]:
        assert obj.py_random.getstate() == random.Random(seed).getstate()
        assert obj.random_generator.bit_generator.state == np.random.default_rng(seed).bit_generator.state
    if route == "same_single":

        def reverse(value: np.ndarray, **kwargs: Any) -> np.ndarray:
            return value[:, ::-1].copy()

        reference = A.Compose([A.Lambda(image=reverse, p=1)], seed=137, save_applied_params=mode >= 2)
        _assert_pixel_control(out, reference(image=image), mode)


def _first_skip_callback(
    case: str, flip: A.HorizontalFlip, reads: list[Any], inner_images: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[A.Lambda, A.Compose]:
    other = A.NoOp(p=1)

    def inner_fn(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        if case == "untouched":
            other(image=value)
            return value
        out = flip(image=value, force_apply=case == "replace")
        if case == "error":
            raise ArithmeticError("after skip")
        if case == "replace":
            other(image=value)
            return value
        return out["image"]

    nested = A.Lambda(image=inner_fn, p=1)
    sequence = A.Sequential([nested], p=1)

    def wrapper(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return sequence(image=value)["image"]

    inner_nodes = [A.Lambda(image=wrapper, p=1)] if case == "sequence" else [nested]
    if case == "streams":
        inner_nodes.insert(0, A.NoOp(p=0.5))
    inner = A.Compose(inner_nodes, seed=313)

    def intermediary(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return inner(image=value)["image"]

    child = A.Compose([A.Lambda(image=intermediary, p=1)], seed=313) if case == "double" else inner

    def outer_fn(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        before = _flip_shape(flip)
        if case == "streams":
            flip(image=value)
        owner = invocation_module.get_current_invocation()
        if case == "error":
            with pytest.raises(ArithmeticError, match="after skip"):
                child(image=value)
        else:
            incoming = value.copy()
            returned = child(image=value)["image"]
            inner_images.append((incoming, returned.copy()))
        assert invocation_module.get_current_invocation() is owner
        after = _flip_shape(flip)
        reads.append(after)
        if case == "untouched":
            assert after == before
            return value
        if case == "replace":
            assert other.params
        return value[:, ::-1].copy() if after is not None else value

    outer = A.Lambda(image=outer_fn, p=1)
    return outer, inner


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("case", ["skip", "replace", "untouched", "error", "double", "sequence", "streams"])
def test_lambda_callback_readback_nested_public_root_first_skip(mode: int, case: str) -> None:
    original = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    image = original.copy()
    flip = A.HorizontalFlip(p=0.25)
    reads, observed, inner_images = [], [], []
    outer, inner = _first_skip_callback(case, flip, reads, inner_images)
    nodes = [outer, A.NoOp(p=0.5)] if case == "streams" else [flip, outer]
    root = A.Compose(nodes, seed=137, save_applied_params=mode >= 2)
    flip.set_random_seed(271)
    py_root, py_flip, py_inner = random.Random(137), random.Random(271), random.Random(313)

    def pixels(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return value[:, ::-1].copy() if applied else value

    pixel_only = A.Lambda(image=pixels, p=1)
    controls = [pixel_only, A.NoOp(p=0.5)] if case == "streams" else [A.HorizontalFlip(p=0.25), pixel_only]
    reference = A.Compose(controls, seed=137, save_applied_params=mode >= 2)

    def observer(event: A.TraceRecord) -> None:
        if event.node_path == (1,) and case != "streams":
            observed.append(_flip_shape(flip))

    for step in range(8 if case in ("skip", "streams") else 1):
        if case == "streams":
            py_root.random()
            py_inner.random()
            py_flip.random()
            configured = False
        else:
            configured = py_root.random() < 0.25
        applied = case not in ("replace", "untouched") and py_flip.random() < 0.25
        if mode % 2:
            traced = root.run_with_trace(image=image, options=A.TraceOptions(observer=observer))
            assert [rec.node_path for rec in traced.records] == [(0,), (1,), ()]
            data = traced.data
        else:
            data = root(image=image)
        if case != "untouched":
            assert reads[-1] == (image.shape if applied else None), (configured, applied, data["image"].tolist())
        np.testing.assert_array_equal(image, original)
        if case != "error":
            assert len(inner_images) == step + 1
            incoming, returned = inner_images[step]
            expected_input = original[:, ::-1] if configured else original
            np.testing.assert_array_equal(incoming, expected_input)
            np.testing.assert_array_equal(returned, expected_input[:, ::-1] if applied else expected_input)
        np.testing.assert_array_equal(data["image"], original[:, ::-1] if configured != applied else original)
        if mode and case != "streams":
            expected = image.shape if configured else None
            assert _flip_shape(flip) == expected
            if mode % 2:
                assert observed[-1] == expected
        for obj, py, seed in [(root, py_root, 137), (flip, py_flip, 271), (inner, py_inner, 313)]:
            assert obj.py_random.getstate() == py.getstate()
            assert obj.random_generator.bit_generator.state == np.random.default_rng(seed).bit_generator.state
        _assert_pixel_control(data, reference(image=original.copy()), mode)
    np.testing.assert_array_equal(flip(image=image)["image"], image[:, ::-1] if py_flip.random() < 0.25 else image)


class _NestedSharedFlip:
    def __init__(self, route: str, small: np.ndarray) -> None:
        self.route = route
        self.small = small
        self.flip = A.HorizontalFlip(p=1)
        self.sentinel = ArithmeticError("after small flip")
        self.visits: list[tuple[Any, Any]] = []
        self.reads: list[tuple[Any, Any]] = []
        self.nested = A.Lambda(image=self.inner, p=0.5 if route == "full" else 1)
        self.independent = A.Compose([self.nested], seed=313)
        self.nested.set_random_seed(137)

    def inner(self, value: np.ndarray, **kwargs: Any) -> np.ndarray:
        self.visits.append((_flip_shape(self.flip), value.shape))
        np.testing.assert_array_equal(self.flip(image=self.small)["image"], self.small[:, ::-1])
        assert _flip_shape(self.flip) == self.small.shape
        if self.route == "fast_error":
            raise self.sentinel
        return value

    def read(self) -> tuple[Any, Any]:
        return _flip_shape(self.flip), _flip_shape(self.nested)

    def first(self, value: np.ndarray, **kwargs: Any) -> np.ndarray:
        owner = invocation_module.get_current_invocation()
        if self.route == "full":
            self.nested(image=value)
        elif self.route == "public":
            self.independent(image=self.small)
        else:
            self.flip(image=value)
            with pytest.raises(ArithmeticError) as caught:
                self.nested(image=value)
            assert caught.value is self.sentinel
        assert invocation_module.get_current_invocation() is owner
        self.reads.append(self.read())
        return value

    def second(self, value: np.ndarray, **kwargs: Any) -> np.ndarray:
        self.reads.append(self.read())
        return value[:, ::-1].copy() if self.reads[-1][0] == self.small.shape else value


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("hw", [False, True])
@pytest.mark.parametrize("route", ["full", "fast_error", "public"])
def test_lambda_callback_readback_shared_nested(mode: int, hw: bool, route: str) -> None:
    """A secondary result can be external to the inner Lambda but configured on its receiver."""
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    public = image[..., 0] if hw else image
    small = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    probe = _NestedSharedFlip(route, small)
    seen = []
    intervention = A.Compose([A.NoOp(p=1)], seed=911)
    nested_shape = image.shape if route == "full" else None

    def observer(record: A.TraceRecord) -> None:
        if record.node_path in ((1,), (2,)):
            seen.append(probe.read())
            if record.node_path == (1,):
                intervention(image=small)
                assert probe.read() == (image.shape, nested_shape)

    def build(shared: A.HorizontalFlip, start: Callable[..., np.ndarray], end: Callable[..., np.ndarray]) -> A.Compose:
        return A.Compose(
            [A.Sequential([shared], p=1), A.Lambda(image=start, p=1), A.Lambda(image=end, p=1)],
            seed=137,
            save_applied_params=mode >= 2,
        )

    def identity(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return value

    def reverse(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return value[:, ::-1].copy()

    root = build(probe.flip, probe.first, probe.second)
    probe.flip.set_random_seed(271)
    if mode % 2:
        trace = root.run_with_trace(image=public, options=A.TraceOptions(observer=observer))
        assert [entry.node_path for entry in trace.records] == [(0, 0), (0,), (1,), (2,), ()]
        assert seen == [(image.shape, nested_shape)] * 2
        result = trace.data
    else:
        result = root(image=public)
    assert probe.visits == [
        (image.shape if route == "fast_error" else None, small.shape if route == "public" else image.shape)
    ]
    assert probe.reads == [(small.shape, nested_shape)] * 2
    if mode:
        assert probe.read() == (image.shape, nested_shape)
    np.testing.assert_array_equal(result["image"], public)
    control = _lambda_result(build(A.HorizontalFlip(p=1), identity, reverse), mode, public)
    assert result.get("applied_transforms") == control.get("applied_transforms")
    for node, seed in [
        (root, 137),
        (probe.flip, 271),
        (probe.nested, 137),
        (probe.independent, 313),
        (intervention, 911),
    ]:
        stream = random.Random(seed)
        if node is probe.nested and route == "full":
            assert stream.random() < 0.5
        assert node.py_random.getstate() == stream.getstate()
        assert node.random_generator.bit_generator.state == np.random.default_rng(seed).bit_generator.state


class _ReadSharedFlip:
    def __init__(self, flip: A.HorizontalFlip):
        self.flip = flip

    def __call__(self, value: np.ndarray, **kwargs: Any) -> np.ndarray:
        small = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
        self.flip(image=small)
        assert _flip_shape(self.flip) == small.shape
        return value


@pytest.mark.parametrize("position", ["before", "after", "skipped", "external"])
@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("mode", range(4))
def test_lambda_callback_readback_shared_identity(position: str, restore: bool, mode: int) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    flip = A.HorizontalFlip(p=1)
    configured = A.Sequential([flip], p=0 if position == "skipped" else 1)
    callback = _ReadSharedFlip(A.HorizontalFlip(p=1) if position == "external" else flip)
    node = A.Lambda(image=callback, p=1)
    nodes = [node, configured] if position == "after" else [configured, node]
    root = A.Compose(nodes, seed=137, save_applied_params=mode >= 2)
    if restore:
        root = pickle.loads(pickle.dumps(root))  # noqa: S301 - round-trip of a locally created Compose
        configured, node = root.transforms[:: -1 if position == "after" else 1]
        flip = configured.transforms[0]
        callback = node.custom_apply_fns["image"]
    assert (callback.flip is flip) == (position != "external")

    def observer(rec: A.TraceRecord) -> None:
        if rec.node_path == ((0,) if position == "after" else (1,)):
            assert _flip_shape(flip) == (None if position in ("after", "skipped") else image.shape)

    if mode % 2:
        result = root.run_with_trace(image=image, options=A.TraceOptions(observer=observer))
        data = result.data
        assert len(result.records) == 4
    else:
        data = root(image=image)
    np.testing.assert_array_equal(data["image"], image if position == "skipped" else image[:, ::-1])
    if mode:
        assert _flip_shape(flip) == (None if position == "skipped" else image.shape)
        if position == "external":
            assert _flip_shape(callback.flip) == (2, 3, 1)


class _CallsHelper(A.ImageOnlyTransform):
    def __init__(self, helper: Any, p: float = 1.0) -> None:
        super().__init__(p=p)
        self.helper = helper
        self.seen_params: list[dict[str, Any]] = []

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        result = self.helper(image=img)["image"]
        self.seen_params.append(getattr(self.helper, "params", {}))
        return result


class _DrawsFromOwnStream(A.ImageOnlyTransform):
    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        return img[:, ::-1].copy() if self.py_random.random() < 0.5 else img


def _helper_leaf() -> Any:
    return A.HorizontalFlip(p=0.25)


def _helper_selector() -> Any:
    return A.OneOf([A.HorizontalFlip(p=1)], p=0.25)


def _lambda_reading_helper_stream() -> Any:
    helper = A.NoOp()
    helper.set_random_seed(271)

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return value[:, ::-1].copy() if helper.py_random.random() < 0.25 else value

    return A.Lambda(image=callback, p=1)


def _custom_with_helper(factory: Callable[[], Any]) -> Any:
    helper = factory()
    helper.set_random_seed(271)
    return _CallsHelper(helper)


def _route_decisions(node: Any, route: str) -> list[bool]:
    image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    pipeline = A.Compose([node], seed=137, save_applied_params=route == "save")
    decisions = []
    for _ in range(8):
        data = pipeline.run_with_trace(image=image).data if route == "trace" else pipeline(image=image)
        decisions.append(not np.array_equal(data["image"], image))
    return decisions


@pytest.mark.parametrize("route", ["plain", "save", "trace"])
@pytest.mark.parametrize(
    ("build", "seed", "probability"),
    [
        (lambda: _custom_with_helper(_helper_leaf), 271, 0.25),
        (lambda: _custom_with_helper(_helper_selector), 271, 0.25),
        (_lambda_reading_helper_stream, 271, 0.25),
        (lambda: _DrawsFromOwnStream(p=1), 137, 0.5),
        (lambda: A.OneOf([_DrawsFromOwnStream(p=1)], p=1), None, 0.5),
    ],
    ids=["helper-leaf", "helper-selector", "lambda-helper-stream", "own-stream", "nested-own-stream"],
)
def test_user_code_draws_do_not_depend_on_the_route(
    build: Callable[[], Any], seed: int | None, probability: float, route: str
) -> None:
    """A node draws from the pipeline's stream and any other object from its own, traced or not."""
    if seed is None:
        expected = _route_decisions(build(), "plain")
    else:
        stream = random.Random(seed)
        expected = [stream.random() < probability for _ in range(8)]

    assert _route_decisions(build(), route) == expected


class _ReadsNestedLeaf(A.ImageOnlyTransform):
    def __init__(self, helper: Any, leaf: Any) -> None:
        super().__init__(p=1)
        self.helper = helper
        self.leaf = leaf
        self.seen: list[float | None] = []

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        result = self.helper(image=img)["image"]
        self.seen.append(self.leaf.params.get("params", {}).get("alpha"))
        return result


def _sampled_alphas(wrap: Callable[[Any], Any], route: str) -> list[float | None]:
    leaf = A.RandomBrightnessContrast(p=1)
    leaf.set_random_seed(313)
    helper = wrap(leaf)
    if helper is not leaf:
        helper.set_random_seed(271)
    node = _ReadsNestedLeaf(helper, leaf)
    _route_decisions(node, route)
    return node.seen


@pytest.mark.parametrize("route", ["plain", "save", "trace"])
@pytest.mark.parametrize(
    "wrap",
    [
        lambda leaf: leaf,
        lambda leaf: A.OneOf([leaf], p=1),
        lambda leaf: A.Sequential([leaf], p=1),
        _CallsHelper,
    ],
    ids=["leaf", "one-of", "sequential", "nested-custom"],
)
def test_custom_apply_reads_current_helper_params_on_every_route(wrap: Callable[[Any], Any], route: str) -> None:
    alphas = _sampled_alphas(wrap, route)

    assert None not in alphas
    assert len(set(alphas)) == 8
    assert alphas == _sampled_alphas(wrap, "plain")


def test_helper_call_keeps_the_record_of_a_shared_graph_node() -> None:
    image = np.zeros((5, 7, 1), dtype=np.uint8)
    shared = A.HorizontalFlip(p=1)

    class _CallsShared(A.ImageOnlyTransform):
        def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
            A.Compose([A.NoOp(p=1)])(image=img)
            helper(image=img[:2, :3])
            return img

    helper = A.Sequential([shared], p=1)
    A.Compose([shared, _CallsShared(p=1)], seed=137).run_with_trace(image=image)

    assert shared.invocation_key is not helper.invocation_key
    assert shared.params["params"]["shape"] == image.shape


def test_observer_calling_a_graph_node_does_not_change_the_output() -> None:
    image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    flip = A.HorizontalFlip(p=0.25)
    pipeline = A.Compose([A.NoOp(p=1), flip], seed=137)
    reference = A.Compose([A.NoOp(p=1), A.HorizontalFlip(p=0.25)], seed=137)

    def observe(record: A.TraceRecord) -> None:
        if record.node_path == (0,):
            flip(image=image)

    for _ in range(8):
        traced = pipeline.run_with_trace(image=image, options=A.TraceOptions(observer=observe)).data["image"]
        np.testing.assert_array_equal(traced, reference(image=image)["image"])


class _CallsTwice(A.ImageOnlyTransform):
    def __init__(self) -> None:
        super().__init__(p=1)
        self.leaves = [A.RandomBrightnessContrast(p=1), A.RandomGamma(p=1)]
        self.helper = A.OneOf(self.leaves, p=1)
        self.helper.set_random_seed(271)
        self.seen: list[tuple[bool, ...]] = []

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        for _ in range(2):
            self.helper(image=img)
            self.seen.append(tuple(bool(leaf.params) for leaf in self.leaves))
        return img


def test_custom_apply_reads_only_the_latest_helper_call_on_every_route() -> None:
    seen = {}
    for route in ("plain", "save", "trace"):
        node = _CallsTwice()
        _route_decisions(node, route)
        seen[route] = node.seen

    assert all(sum(visited) == 1 for visited in seen["plain"])
    assert seen["save"] == seen["trace"] == seen["plain"]


@pytest.mark.parametrize("route", ["plain", "save", "trace"])
def test_lambda_callback_reads_no_helper_container_leaf_params_on_any_route(route: str) -> None:
    leaf = A.RandomBrightnessContrast(p=1)
    helper = A.Sequential([leaf], p=1)
    seen = []

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        helper(image=value)
        seen.append(bool(leaf.params))
        return value

    _route_decisions(A.Lambda(image=callback, p=1), route)

    assert seen == [False] * 8


def test_observer_helper_calls_do_not_change_what_a_later_callback_reads() -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    flip = A.HorizontalFlip(p=1)
    seen = []

    def read(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        seen.append(bool(flip.params))
        return value

    def observe(record: A.TraceRecord) -> None:
        if record.node_path == (0,):
            flip(image=image)

    pipeline = A.Compose([flip, A.Lambda(image=read, p=1)], seed=137)
    pipeline.run_with_trace(image=image)
    pipeline.run_with_trace(image=image, options=A.TraceOptions(observer=observe))

    assert seen == [True, True]


@pytest.mark.parametrize("route", ["plain", "save", "trace"])
def test_failed_call_leaves_no_helper_result(route: str) -> None:
    leaf = A.RandomBrightnessContrast(p=1)
    helper = A.Sequential([leaf], p=1)

    class _Raises(A.ImageOnlyTransform):
        def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
            helper(image=img)
            raise RuntimeError("after helper")

    with pytest.raises(RuntimeError, match=r"^after helper$"):
        _route_decisions(_Raises(p=1), route)

    assert leaf.params == {}
