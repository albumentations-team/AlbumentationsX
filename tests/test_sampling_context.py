"""Contract tests for explicit transform sampling state."""

from __future__ import annotations

import ast
import random
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import albumentations as A
import albumentations.core.invocation as invocation_module
from albumentations.core.invocation import SamplingContext
from albumentations.core.random_utils import _derive_invocation_seed
from albumentations.core.transform_params import SampledParams, TargetSet


def _core_modules() -> tuple[Path, ...]:
    core_root = Path(__file__).parents[1] / "albumentations" / "core"
    return core_root / "composition.py", core_root / "transforms_interface.py"


def test_execution_entry_points_require_explicit_invocations() -> None:
    """Keep configured graph dispatch explicit instead of falling back to dynamic execution state."""
    violations: list[str] = []
    removed_helpers = {"should_apply", "get_indices", "select_branch_index"}

    for source_path in _core_modules():
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name in removed_helpers:
                violations.append(f"{source_path.name}:{node.lineno}:{node.name} is obsolete")
            if node.name != "apply_in_invocation":
                continue

            invocation_arg = next(
                (argument for argument in (*node.args.posonlyargs, *node.args.args) if argument.arg == "invocation"),
                None,
            )
            if invocation_arg is None or ast.unparse(invocation_arg.annotation) != "InvocationContext":
                violations.append(f"{source_path.name}:{node.lineno}: invocation must be required")
            if any(
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "get_current_invocation"
                for child in ast.walk(node)
            ):
                violations.append(f"{source_path.name}:{node.lineno}: dynamic invocation fallback")

    assert violations == [], "Configured dispatch must stay explicit:\n" + "\n".join(violations)


@pytest.mark.parametrize("hook_name", ("get_params", "get_params_dependent_on_data"))
def test_declaring_an_unsupported_sampling_hook_fails_without_an_invocation(hook_name: str) -> None:
    """Reject transform subclasses that declare unsupported sampling hooks."""
    with pytest.raises(TypeError, match=rf"UnsupportedTransform defines removed sampling hook\(s\): {hook_name}"):
        type("UnsupportedTransform", (A.ImageOnlyTransform,), {hook_name: lambda self: {}})


def test_declaring_the_old_sampled_dispatch_hook_fails() -> None:
    with pytest.raises(TypeError, match=r"overrides apply_with_params\. Use sample_parameters and target handlers"):
        type("CustomFlip", (A.HorizontalFlip,), {"apply_with_params": lambda self, params: {}})


class _DrawProbe(A.ImageOnlyTransform):
    def __init__(self) -> None:
        super().__init__(p=1)
        self.draws: list[tuple[float, float]] = []
        self.fail = False

    def sample_parameters(
        self, params: dict, data: dict, targets: TargetSet, sampling: SamplingContext
    ) -> SampledParams:
        python_value = sampling.py_random.random()
        numpy_value = float(sampling.random_generator.random())
        self.draws.append((python_value, numpy_value))
        if self.fail:
            raise RuntimeError("after sampler draws")
        return SampledParams(params={})

    def apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
        return image


@pytest.mark.parametrize("invocation_seed", [None, 137])
@pytest.mark.parametrize(("probability", "force_apply"), [(1, False), (0.5, False), (0.5, True)])
def test_root_and_sampler_draws_match_independent_generators(
    invocation_seed: int | None,
    probability: float,
    force_apply: bool,
) -> None:
    probe = _DrawProbe()
    pipeline = A.Compose([probe], p=probability, seed=137)
    python_oracle, numpy_oracle = random.Random(137), np.random.default_rng(137)
    expected = []
    for _ in range(8):
        if invocation_seed is not None:
            python_oracle, numpy_oracle = random.Random(137), np.random.default_rng(137)
        applies = force_apply or probability == 1 or python_oracle.random() < probability
        if applies:
            expected.append((python_oracle.random(), float(numpy_oracle.random())))
        pipeline(image=np.ones((17, 19), np.float32), force_apply=force_apply, invocation_seed=invocation_seed)
    assert probe.draws == expected
    if invocation_seed is None:
        assert pipeline.py_random.getstate() == python_oracle.getstate()
        assert pipeline.random_generator.bit_generator.state == numpy_oracle.bit_generator.state
    else:
        assert pipeline.py_random.getstate() == random.Random(137).getstate()
        assert pipeline.random_generator.bit_generator.state == np.random.default_rng(137).bit_generator.state


@pytest.mark.parametrize("manual", [False, True])
def test_explicit_call_does_not_advance_configured_stream(manual: bool) -> None:
    probe = _DrawProbe()
    pipeline = A.Compose([probe], seed=137)
    if manual:
        pipeline.set_random_state(np.random.default_rng(137), random.Random(137))
    image = np.ones((17, 19), np.float32)
    pipeline(image=image)
    pipeline(image=image, invocation_seed=271)
    pipeline(image=image)
    python_oracle, numpy_oracle = random.Random(137), np.random.default_rng(137)
    expected = [(python_oracle.random(), float(numpy_oracle.random())) for _ in range(2)]
    assert [probe.draws[0], probe.draws[2]] == expected
    assert probe.draws[1] == (random.Random(271).random(), np.random.default_rng(271).random())


@pytest.mark.parametrize("failure", ["before_draw", "mismatched_shape", "after_sampler"])
def test_errors_preserve_exact_draw_consumption_and_retry(failure: str) -> None:
    probe = _DrawProbe()
    probability = 0.5 if failure == "mismatched_shape" else 1
    pipeline = A.Compose([probe], p=probability, seed=137, save_applied_params=True)
    image = np.ones((17, 19), np.float32)
    python_oracle, numpy_oracle = random.Random(137), np.random.default_rng(137)
    if failure == "before_draw":
        data = {"image": image, "frame_annotations": [{}]}
    elif failure == "mismatched_shape":
        data = {"image": image, "mask": np.ones((2, 3), np.uint8)}
    else:
        data = {"image": image}
        probe.fail = True
        python_oracle.random()
        numpy_oracle.random()
    with pytest.raises((ValueError, RuntimeError)):
        pipeline(**data)
    assert invocation_module.get_current_invocation() is None
    assert probe.get_applied_params() == {}
    assert pipeline.py_random.getstate() == python_oracle.getstate()
    assert pipeline.random_generator.bit_generator.state == numpy_oracle.bit_generator.state
    probe.fail = False
    applies = probability == 1 or python_oracle.random() < probability
    expected = (python_oracle.random(), float(numpy_oracle.random())) if applies else None
    before_retry = len(probe.draws)
    pipeline(image=image)
    assert probe.draws[before_retry:] == ([] if expected is None else [expected])
    assert pipeline.py_random.getstate() == python_oracle.getstate()
    assert pipeline.random_generator.bit_generator.state == numpy_oracle.bit_generator.state


@pytest.fixture
def generator_allocations(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {"python": 0, "numpy": 0}
    original_numpy = np.random.default_rng
    original_python = random.Random

    def numpy_factory(*args: Any, **kwargs: Any) -> np.random.Generator:
        counts["numpy"] += 1
        return original_numpy(*args, **kwargs)

    class CountedRandom(original_python):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            counts["python"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(np.random, "default_rng", numpy_factory)
    monkeypatch.setattr(random, "Random", CountedRandom)
    return counts


@pytest.mark.parametrize("access_order", [("python",), ("numpy",), ("python", "numpy"), ("numpy", "python")])
@pytest.mark.parametrize("factory", ["seed", "owner_cold", "owner_warm"])
def test_standalone_generators_keep_initialization_boundaries(
    factory: str,
    access_order: tuple[str, ...],
    generator_allocations: dict,
) -> None:
    owner = A.Blur(p=1)
    if factory == "owner_warm":
        owner.set_random_seed(137)
    before = generator_allocations.copy()
    sampling = SamplingContext.from_seed(137) if factory == "seed" else SamplingContext.from_owner(owner)
    assert generator_allocations == before
    expected_deltas = {"python": 2, "numpy": 1} if factory == "owner_cold" else {"python": 0, "numpy": 0}
    for access in access_order:
        generator = sampling.py_random if access == "python" else sampling.random_generator
        assert generator is (sampling.py_random if access == "python" else sampling.random_generator)
        if factory == "seed":
            expected_deltas[access] += 1
        assert generator_allocations == {key: before[key] + expected_deltas[key] for key in before}
    if factory != "seed":
        again = SamplingContext.from_owner(owner)
        after = generator_allocations.copy()
        assert again.py_random is sampling.py_random
        assert again.random_generator is sampling.random_generator
        assert generator_allocations == after


@pytest.mark.parametrize("first_access", ["python", "numpy"])
def test_thread_stream_materialization_and_reuse(first_access: str, generator_allocations: dict) -> None:
    owner = A.Compose([], seed=137)
    before = generator_allocations.copy()

    def in_worker() -> None:
        sampling = SamplingContext.from_owner(owner)
        assert generator_allocations == before
        derived_seed = _derive_invocation_seed(
            base_seed=137,
            runtime_context=None,
            invocation_index=1,
            random_generator=None,
            py_random=None,
            manual=False,
        )
        # Construct the oracle before recording constructor deltas.
        python_oracle, numpy_oracle = random.Random(derived_seed), np.random.default_rng(derived_seed)
        initial = generator_allocations.copy()
        if first_access == "python":
            assert sampling.py_random.random() == python_oracle.random()
        else:
            assert sampling.random_generator.random() == numpy_oracle.random()
        assert generator_allocations == {key: initial[key] + int(key == first_access) for key in initial}
        assert sampling.py_random.random() == python_oracle.random()
        assert sampling.random_generator.random() == numpy_oracle.random()
        assert generator_allocations == {key: initial[key] + 1 for key in initial}
        again = SamplingContext.from_owner(owner)
        after = generator_allocations.copy()
        assert again.py_random is sampling.py_random
        assert again.random_generator is sampling.random_generator
        assert generator_allocations == after

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(in_worker).result(timeout=10)


@pytest.mark.parametrize("invocation_seed", [None, 137])
@pytest.mark.parametrize("prime", [False, True])
def test_invocation_and_sampling_share_generators_without_reallocation(
    invocation_seed: int | None,
    prime: bool,
    generator_allocations: dict,
) -> None:
    owner = A.Compose([], seed=137)
    before = generator_allocations.copy()
    context = owner._create_invocation_context(
        collect_applied=False,
        invocation_seed=invocation_seed,
        prime_py_random=prime,
    )
    sampling = context.sampling_context({})
    assert generator_allocations == {
        "python": before["python"] + int(invocation_seed is not None and prime),
        "numpy": before["numpy"],
    }
    assert sampling.py_random is context.py_random
    assert generator_allocations["numpy"] == before["numpy"]
    assert sampling.random_generator is context.random_generator
    assert generator_allocations == {key: before[key] + int(invocation_seed is not None) for key in before}
    assert context.sampling_context({}) is sampling


@pytest.mark.parametrize("route", ["root_zero", "leaf_zero", "noop"])
def test_deterministic_calls_do_not_materialize_rng(route: str, generator_allocations: dict) -> None:
    pipeline = A.Compose(
        [A.Blur(p=0) if route == "leaf_zero" else A.NoOp(p=1)],
        p=0 if route == "root_zero" else 1,
        seed=137,
    )
    before = generator_allocations.copy()
    for invocation_seed in (None, 137):
        pipeline(image=np.ones((17, 19), np.float32), invocation_seed=invocation_seed)
    assert generator_allocations == before


@pytest.mark.parametrize("invocation_seed", [None, 137])
@pytest.mark.parametrize("probability", [0.5, 1])
def test_probability_only_calls_do_not_allocate_sampler_state(
    invocation_seed: int | None, probability: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_state(*args: Any, **kwargs: Any) -> None:
        pytest.fail("probability-only execution allocated sampler state")

    monkeypatch.setattr(invocation_module, "_InvocationRandomState", unexpected_state)
    pipeline = A.Compose([A.NoOp(p=0.5)], p=probability, seed=137)
    image = np.ones((17, 19), np.float32)
    for _ in range(100):
        assert pipeline(image=image, invocation_seed=invocation_seed)["image"] is image


@pytest.mark.parametrize("invocation_seed", [None, 137])
def test_root_streams_created_before_sampling_are_shared(
    invocation_seed: int | None, generator_allocations: dict
) -> None:
    context = A.Compose([], seed=137)._create_invocation_context(collect_applied=False, invocation_seed=invocation_seed)
    python_stream, numpy_stream = context.py_random, context.random_generator
    before = generator_allocations.copy()
    sampling = context.sampling_context({})
    assert sampling.py_random is python_stream
    assert sampling.random_generator is numpy_stream
    assert generator_allocations == before


@pytest.mark.parametrize("invocation_seed", [None, 137])
def test_numpy_only_sampler_does_not_create_isolated_python_rng(
    invocation_seed: int | None,
    generator_allocations: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def sample(
        transform: _DrawProbe, params: dict, data: dict, targets: TargetSet, sampling: SamplingContext
    ) -> SampledParams:
        sampling.random_generator.random()
        return SampledParams(params={})

    monkeypatch.setattr(_DrawProbe, "sample_parameters", sample)
    pipeline = A.Compose([_DrawProbe()], seed=137)
    before = generator_allocations.copy()
    pipeline(image=np.ones((17, 19), np.float32), invocation_seed=invocation_seed)
    assert generator_allocations == {
        "python": before["python"],
        "numpy": before["numpy"] + int(invocation_seed is not None),
    }


def test_direct_call_initializes_owner_pair_once(generator_allocations: dict) -> None:
    transform = A.Blur(p=1)
    assert generator_allocations == {"python": 0, "numpy": 0}
    transform(image=np.ones((17, 19, 1), np.float32))
    assert generator_allocations == {"python": 2, "numpy": 1}
    transform(image=np.ones((17, 19, 1), np.float32))
    assert generator_allocations == {"python": 2, "numpy": 1}


@pytest.mark.parametrize("observed", [False, True])
def test_sampling_view_reuse_and_override_isolation(observed: bool) -> None:
    visits: list[tuple[SamplingContext, Any]] = []
    original = A.Blur.sample_parameters

    def sample(
        transform: A.Blur, params: dict, data: dict, targets: TargetSet, sampling: SamplingContext
    ) -> SampledParams:
        if observed:
            assert sampling.applied_overrides == {}
        else:
            value = np.ones((2, 3))
            reference = weakref.ref(value)
            sampling.applied_overrides["discard_probe"] = value
            sampling.applied_overrides.update(discard_probe=value)
            del value
            assert reference() is None
        visits.append((sampling, sampling.applied_overrides))
        return original(transform, params, data, targets, sampling)

    pipeline = A.Compose([A.Blur(p=1), A.Blur(p=1)], seed=137, save_applied_params=observed)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(A.Blur, "sample_parameters", sample)
        first = pipeline(image=np.ones((17, 19), np.float32))
        if observed:
            records = first["applied_transforms"].copy()
        pipeline(image=np.ones((17, 19), np.float32))
    assert len(visits) == 4
    assert visits[0][0] is visits[1][0]
    assert visits[2][0] is visits[3][0]
    assert visits[0][0] is not visits[2][0]
    if observed:
        assert all(sink is not other for index, (_, sink) in enumerate(visits) for _, other in visits[index + 1 :])
        assert first["applied_transforms"] == records
        pipeline.p = 0
        pipeline(image=np.ones((17, 19), np.float32))
        assert all(transform.get_applied_config() == {} for transform in pipeline.transforms)
    else:
        assert all(sink is visits[0][1] for _, sink in visits)


def test_direct_sampler_from_seed_preserves_draws_and_overrides() -> None:
    transform = A.Blur(blur_range=(3, 7), p=1)
    image = np.ones((17, 19, 1), np.float32)
    sink = {}
    sampling = SamplingContext.from_seed(137, sink)
    sampled = transform.sample_parameters({}, {"image": image}, transform._build_target_set({"image": image}), sampling)
    oracle = random.Random(137)
    kernel = oracle.randrange(3, 8, 2)
    assert sampled.params == {"kernel": kernel}
    assert sampling.applied_overrides is sink
    assert sink


def _draw_pair(streams: tuple[random.Random, np.random.Generator]) -> tuple[float, float]:
    return streams[0].random(), float(streams[1].random())


def _streams(seed: int) -> tuple[random.Random, np.random.Generator]:
    return random.Random(seed), np.random.default_rng(seed)


def _check_streams(owner: Any, streams: tuple[random.Random, np.random.Generator]) -> None:
    assert owner.py_random.getstate() == streams[0].getstate()
    assert owner.random_generator.bit_generator.state == streams[1].bit_generator.state


def _execute_callback(pipeline: A.Compose, mode: int, image: np.ndarray, seed: int | None = None) -> dict[str, Any]:
    if mode % 2:
        return pipeline.run_with_trace(image=image, invocation_seed=seed).data
    return pipeline(image=image, invocation_seed=seed)


class _CallbackProbe(_DrawProbe):
    def __init__(self) -> None:
        super().__init__()
        self.owner: Any = None

    def sample_parameters(
        self, params: dict, data: dict, targets: TargetSet, sampling: SamplingContext
    ) -> SampledParams:
        self.owner = invocation_module.get_current_invocation()
        return super().sample_parameters(params, data, targets, sampling)


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("route", ["direct", "manual", "public", "configured"])
def test_lambda_callback_independent_streams(mode: int, route: str) -> None:
    image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    helper, following, control = _CallbackProbe(), _DrawProbe(), _DrawProbe()
    if route == "manual":
        helper.set_random_state(np.random.default_rng(271), random.Random(271))
    else:
        helper.set_random_seed(271)
    owner = A.Compose([helper], seed=271) if route == "public" else helper

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        before = invocation_module.get_current_invocation()
        data = owner(image=value)
        assert invocation_module.get_current_invocation() is before
        if route != "public" or before is not None:
            assert helper.owner is not None and helper.owner is not before
        return data["image"]

    first = A.Sequential([helper], p=1) if route == "configured" else A.Lambda(image=callback, p=1)
    root = A.Compose([first, following], seed=137, save_applied_params=mode >= 2)
    peer = A.Compose([A.Lambda(p=1), control], seed=137, save_applied_params=mode >= 2)
    outer, inner = _streams(137), _streams(271)
    for index, seed in enumerate((None, 911, 911, None), 1):
        reference = outer if seed is None else _streams(seed)
        expected = _draw_pair(reference if route == "configured" else inner)
        _execute_callback(root, mode, image, seed)
        assert len(helper.draws) == len(following.draws) == index
        assert helper.draws[-1] == expected
        assert following.draws[-1] == _draw_pair(reference)
        _check_streams(root, outer)
        if route != "configured":
            _execute_callback(peer, mode, image, seed)
            assert following.draws == control.draws
            _check_streams(owner, inner)


def _invoke_failing_helper(
    helper: _DrawProbe, value: np.ndarray, failure: str, retry: bool, ambient: ContextVar[int]
) -> None:
    parent = invocation_module.get_current_invocation()
    helper.fail = not retry and failure != "after"
    try:
        if failure == "caught" and helper.fail:
            with pytest.raises(RuntimeError, match="after sampler draws"):
                helper(image=value)
            assert invocation_module.get_current_invocation() is parent
            helper.fail = False
        helper(image=value)
    finally:
        assert invocation_module.get_current_invocation() is parent
        assert ambient.get() == 313


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("failure", ["sampler", "after", "caught"])
def test_lambda_callback_failures_and_retry(mode: int, failure: str) -> None:
    helper, following = _DrawProbe(), _DrawProbe()
    helper.set_random_seed(271)
    sentinel = ValueError("outside sampler")
    ambient = ContextVar("ambient", default=137)
    first = True
    retry = False

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        if first:
            raise sentinel
        _invoke_failing_helper(helper, value, failure, retry, ambient)
        if failure == "after" and not retry:
            raise sentinel
        return value

    image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    root = A.Compose([A.Lambda(image=callback, p=1), following], seed=137, save_applied_params=mode >= 2)
    inner, outer = _streams(271), _streams(137)
    token = ambient.set(313)
    try:
        with pytest.raises(ValueError, match="outside sampler") as raised:
            _execute_callback(root, mode, image)
        assert raised.value is sentinel
        assert not helper.draws and not following.draws
        first = False
        if failure != "caught":
            with pytest.raises((RuntimeError, ValueError)) as caught:
                _execute_callback(root, mode, image)
            if failure == "after":
                assert caught.value is sentinel
            else:
                assert str(caught.value) == "after sampler draws"
            assert not following.draws
            assert invocation_module.get_current_invocation() is None
            assert not following.params
            assert not root.transforms[0].params and not root.transforms[0].applied_config
            if mode:
                assert not helper.params and not helper.applied_config
            assert ambient.get() == 313
            retry = True
        result = _execute_callback(root, mode, image)
        assert helper.draws == [_draw_pair(inner), _draw_pair(inner)]
        assert following.draws == [_draw_pair(outer)]
        _check_streams(helper, inner)
        _check_streams(root, outer)
        assert invocation_module.get_current_invocation() is None
        assert ambient.get() == 313
        np.testing.assert_array_equal(result["image"], image)
        np.testing.assert_array_equal(image.ravel(), np.arange(6))
    finally:
        ambient.reset(token)


class _ObservedDrawProbe(_DrawProbe):
    """Expose a constructor field so stale configuration is visible as well as stale parameters."""

    def __init__(self, label: str) -> None:
        super().__init__()
        self.label = label


class _SamplerReadback:
    def __init__(
        self, helper: _ObservedDrawProbe, other: A.NoOp, small: np.ndarray, ambient: ContextVar[int], retry_inside: bool
    ) -> None:
        self.helper = helper
        self.other = other
        self.small = small
        self.ambient = ambient
        self.retry_inside = retry_inside

    def read(self) -> tuple[int, ...] | None:
        params, config = self.helper.get_applied_params(), self.helper.get_applied_config()
        assert self.helper.params == params and self.helper.applied_config == config
        assert config == ({"label": "direct"} if params else {})
        return params["params"]["shape"] if params else None

    def callback(self, value: np.ndarray, **kwargs: Any) -> np.ndarray:
        owner = invocation_module.get_current_invocation()
        self.other(image=value)
        if self.helper.draws:
            self.helper(image=self.small)
            assert self.read() == self.small.shape
            return value
        self.helper(image=value)
        assert self.read() == value.shape
        self.helper.fail = True
        with pytest.raises(RuntimeError, match=r"^after sampler draws$"):
            self.helper(image=self.small)
        assert invocation_module.get_current_invocation() is owner
        assert self.ambient.get() == 313
        cleared = self.read() is None
        self.helper.fail = False
        if self.retry_inside:
            self.helper(image=self.small)
            assert self.read() == self.small.shape
        return value[:, ::-1].copy() if cleared else value


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("retry_inside", [False, True])
def test_lambda_callback_failed_sampler_readback(mode: int, retry_inside: bool) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    small = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    helper = _ObservedDrawProbe("direct")
    helper.set_random_seed(271)
    configured, other = A.NoOp(p=1), A.NoOp(p=1)
    ambient = ContextVar("sampler_caller", default=137)
    probe = _SamplerReadback(helper, other, small, ambient, retry_inside)
    observed = []
    streams = _streams(271)

    def check_retained() -> None:
        assert configured.params["params"]["shape"] == image.shape
        assert other.params["params"]["shape"] == image.shape
        assert probe.read() == (small.shape if retry_inside else None)

    def observer(event: A.TraceRecord) -> None:
        if event.node_path == (1,):
            check_retained()
            observed.append(event.node_path)

    root = A.Compose([configured, A.Lambda(image=probe.callback, p=1)], seed=137, save_applied_params=mode >= 2)
    token = ambient.set(313)
    try:
        if mode % 2:
            result = root.run_with_trace(image=image, options=A.TraceOptions(observer=observer)).data
            assert observed == [(1,)]
        else:
            result = root(image=image)
        np.testing.assert_array_equal(result["image"], image[:, ::-1])
        if mode:
            check_retained()
        expected = [_draw_pair(streams) for _ in range(3 if retry_inside else 2)]
        assert helper.draws == expected
        _check_streams(helper, streams)
        if not retry_inside:
            np.testing.assert_array_equal(_execute_callback(root, mode, image)["image"], image)
            assert probe.read() == small.shape
            assert helper.draws == [*expected, _draw_pair(streams)]
            _check_streams(helper, streams)
        _check_streams(root, _streams(137))
        assert invocation_module.get_current_invocation() is None and ambient.get() == 313
    finally:
        ambient.reset(token)


def _callback_selector(kind: str) -> A.BaseCompose:
    flip, noop = A.HorizontalFlip(p=1), A.NoOp(p=1)
    if kind == "pair":
        return A.OneOrOther(first=flip, second=noop, p=0.25)
    if kind == "weighted":
        return A.OneOf([flip, noop], p=1)
    if kind == "some":
        return A.SomeOf([flip, noop], n=1, replace=False, p=1)
    if kind == "order":
        return A.RandomOrder([flip, noop], n=1, replace=False, p=1)
    if kind == "sequence":
        return A.Sequential([flip], p=0.25)
    return A.SelectiveChannelTransform([flip], channels=(0,), p=0.25)


def _selector_flips(kind: str, streams: tuple[random.Random, np.random.Generator]) -> bool:
    if kind == "weighted":
        return bool(streams[1].choice(2, p=[0.5, 0.5]) == 0)
    if kind in {"some", "order"}:
        return bool(streams[1].choice(2, size=1, replace=False)[0] == 0)
    return streams[0].random() < 0.25


@pytest.mark.parametrize("kind", ["pair", "weighted", "some", "order", "sequence", "channel"])
@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("configured", [False, True])
def test_lambda_callback_direct_container(kind: str, mode: int, configured: bool) -> None:
    selector, peer = _callback_selector(kind), _callback_selector(kind)
    selector.set_random_seed(271)
    peer.set_random_seed(271)
    following = _DrawProbe()

    def apply_selector(image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return selector(image=image)["image"]

    first = selector if configured else A.Lambda(image=apply_selector, p=1)
    root = A.Compose([first, following], seed=137, save_applied_params=mode >= 2)
    control = A.Compose([A.Lambda(p=1), _DrawProbe()], seed=137, save_applied_params=mode >= 2)
    image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    outer, inner = _streams(137), _streams(271)
    for step, seed in enumerate((None, 911, 911, None) * 2, 1):
        reference = outer if seed is None else _streams(seed)
        expected = image[:, ::-1] if _selector_flips(kind, reference if configured else inner) else image
        if mode % 2:
            traced = root.run_with_trace(image=image, invocation_seed=seed)
            paths = [event.node_path for event in traced.records]
            if configured:
                assert paths[-2:] == [(1,), ()]
                assert sorted(paths[:-2]) == [(0,), *((0, i) for i in range(len(selector.transforms)))]
            else:
                assert paths == [(0,), (1,), ()]
            data = traced.data
        else:
            data = root(image=image, invocation_seed=seed)
        np.testing.assert_array_equal(data["image"], expected)
        assert len(following.draws) == step
        assert following.draws[-1] == _draw_pair(reference)
        _check_streams(root, outer)
        if not configured:
            np.testing.assert_array_equal(peer(image=image)["image"], expected)
            _check_streams(selector, inner)
            ref = _execute_callback(control, mode, image, seed)
            assert data.get("applied_transforms") == ref.get("applied_transforms")
    if not configured:
        expected = image[:, ::-1] if _selector_flips(kind, inner) else image
        np.testing.assert_array_equal(selector(image=image)["image"], expected)
        np.testing.assert_array_equal(peer(image=image)["image"], expected)
        _check_streams(selector, inner)


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("container", [True, False])
def test_lambda_callback_validation_force_and_retry(mode: int, container: bool) -> None:
    image = np.arange(35, dtype=np.float32).reshape(5, 7, 1)
    flip = A.HorizontalFlip(p=1 if container else 0.25)
    helper = A.Sequential([flip], p=0) if container else flip
    helper.set_random_seed(271)
    probe = _DrawProbe()
    failing = A.Sequential([probe], p=1)
    failing.set_random_seed(313)

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        with pytest.raises(TypeError, match="float16 or float32"):
            helper(image=value, gradient=np.zeros((5, 7, 2), dtype=np.float64))
        if container:
            probe.fail = True
            with pytest.raises(RuntimeError, match="after sampler draws"):
                failing(image=value)
            probe.fail = False
            failing(image=value)
        return helper(image=value, force_apply=True)["image"]

    root = A.Compose([A.Lambda(image=callback, p=1)], seed=137, save_applied_params=mode >= 2)
    np.testing.assert_array_equal(_execute_callback(root, mode, image)["image"], image[:, ::-1])
    _check_streams(helper, _streams(271))
    _check_streams(root, _streams(137))
    if container:
        inner = _streams(313)
        assert probe.draws == [_draw_pair(inner), _draw_pair(inner)]
        _check_streams(failing, inner)
