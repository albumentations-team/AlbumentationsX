"""Completed calls release temporary buffers and contexts without cyclic collection."""

from __future__ import annotations

import gc
import random
import tracemalloc
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context, copy_context
from threading import Barrier
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

import albumentations as A
import albumentations.core.composition as composition_module
import albumentations.core.invocation as invocation_module
from albumentations.core import transforms_interface
from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import SampledParams, TargetSet
from tests.helpers.lifetime import watch_array_references


def _assert_released(references: list[weakref.ReferenceType[Any]]) -> None:
    assert references
    assert not gc.isenabled()
    assert all(reference() is None for reference in references)
    assert invocation_module.get_current_invocation() is None


@pytest.fixture
def temporary_references(monkeypatch: pytest.MonkeyPatch) -> list[weakref.ReferenceType[Any]]:
    """Observe contexts, restoration values, sampler inputs and array parameters without owning them."""
    references: list[weakref.ReferenceType[Any]] = []
    original_context = invocation_module.InvocationContext
    original_restoration = composition_module.ChannelRestorationState
    original_sample = A.BasicTransform._sample_parameters

    class WatchedInvocation(original_context):
        __slots__ = ("__weakref__",)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            references.append(weakref.ref(self))

    def restoration(*args: Any, **kwargs: Any) -> Any:
        state = original_restoration(*args, **kwargs)
        watch_array_references(state.original_value, references)
        watch_array_references(state.normalized_value, references)
        return state

    def sample(transform: A.BasicTransform, *args: Any, **kwargs: Any) -> tuple[Any, SampledParams]:
        watch_array_references(args, references)
        watch_array_references(kwargs, references)
        sink, sampled = original_sample(transform, *args, **kwargs)
        watch_array_references(sampled.params, references)
        for target_params in sampled.target_params:
            watch_array_references(target_params.params, references)
        return sink, sampled

    monkeypatch.setattr(invocation_module, "InvocationContext", WatchedInvocation)

    class WatchedRandomState(invocation_module._InvocationRandomState):
        __slots__ = ("__weakref__",)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            references.append(weakref.ref(self))

    monkeypatch.setattr(invocation_module, "_InvocationRandomState", WatchedRandomState)
    monkeypatch.setattr(composition_module, "ChannelRestorationState", restoration)
    monkeypatch.setattr(A.BasicTransform, "_sample_parameters", sample)
    return references


def _call_target(
    pipeline: Any,
    target: str = "image",
    shape: tuple[int, ...] = (17, 19),
    *,
    tensor: bool = False,
    support_tensor: bool = False,
    invocation_seed: int | None = None,
    dtype: Any = np.float32,
) -> list[weakref.ReferenceType[Any]]:
    data: dict[str, Any] = {target: np.full(shape, 1, dtype=dtype)}
    if tensor:
        data[target] = torch.from_numpy(data[target])
    if target in {"mask", "masks"}:
        data["image"] = torch.ones((1, 17, 19)) if support_tensor else np.ones((17, 19, 1), np.float32)
    elif target in {"mask3d", "masks3d"}:
        data["volume"] = np.ones((3, 17, 19, 1), np.float32)
    references: list[weakref.ReferenceType[Any]] = []
    watch_array_references(data, references)
    result = pipeline(
        **data, **({} if isinstance(pipeline, A.BasicTransform) else {"invocation_seed": invocation_seed})
    )
    output = result[target]
    assert type(output) is type(data[target])
    assert output.shape == shape
    assert output.dtype == data[target].dtype
    if tensor:
        assert torch.equal(output, torch.ones_like(output))
        assert torch.equal(data[target], torch.ones_like(data[target]))
    else:
        np.testing.assert_array_equal(output, np.ones(shape, dtype=dtype))
        np.testing.assert_array_equal(data[target], np.ones(shape, dtype=dtype))
    return references


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("invocation_seed", [None, 137])
@pytest.mark.parametrize(
    ("target", "shape"),
    [
        ("image", (17, 19)),
        ("images", (2, 17, 19)),
        ("mask", (17, 19)),
        ("masks", (2, 17, 19)),
        ("volume", (3, 17, 19)),
        ("volumes", (2, 3, 17, 19)),
        ("mask3d", (3, 17, 19)),
        ("masks3d", (2, 3, 17, 19)),
    ],
)
def test_numpy_optional_channels_release_buffers(
    target: str,
    shape: tuple[int, ...],
    invocation_seed: int | None,
    temporary_references: list,
) -> None:
    pipeline = A.Compose([A.Blur(p=1)], seed=137)
    references = _call_target(pipeline, target, shape, invocation_seed=invocation_seed)
    _assert_released(references + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("invocation_seed", [None, 137])
@pytest.mark.parametrize(
    ("target", "shape", "tensor", "support_tensor"),
    [
        ("image", (17, 19), True, False),
        ("mask", (17, 19), True, False),
        ("mask", (17, 19), False, True),
        ("masks", (2, 17, 19), True, True),
        ("mask3d", (3, 17, 19), True, False),
        ("masks3d", (2, 3, 17, 19), True, False),
    ],
)
def test_tensor_optional_channels_release_buffers(
    target: str,
    shape: tuple[int, ...],
    tensor: bool,
    support_tensor: bool,
    invocation_seed: int | None,
    temporary_references: list,
) -> None:
    pipeline = A.Compose([A.Blur(p=1)], seed=137)
    references = _call_target(
        pipeline,
        target,
        shape,
        tensor=tensor,
        support_tensor=support_tensor,
        invocation_seed=invocation_seed,
    )
    _assert_released(references + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("invocation_seed", [None, 137])
@pytest.mark.parametrize(
    ("direct", "tensor", "shape"),
    [
        (False, False, (17, 19, 1)),
        (False, False, (17, 19, 3)),
        (False, True, (1, 17, 19)),
        (True, False, (17, 19)),
        (True, False, (17, 19, 1)),
    ],
)
def test_explicit_channel_and_direct_routes_release_contexts(
    direct: bool,
    tensor: bool,
    shape: tuple[int, ...],
    invocation_seed: int | None,
    temporary_references: list,
) -> None:
    pipeline = A.Blur(p=1) if direct else A.Compose([A.Blur(p=1)], seed=137)
    references = _call_target(pipeline, shape=shape, tensor=tensor, invocation_seed=invocation_seed)
    invocation_module.clear_completed_observation()
    assert temporary_references
    _assert_released(references + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("invocation_seed", [None, 137])
def test_primed_probability_releases_buffers(invocation_seed: int | None, temporary_references: list) -> None:
    pipeline = A.Compose([A.Blur(p=1)], p=0.5, seed=137)
    _assert_released(_call_target(pipeline, invocation_seed=invocation_seed) + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("shape", [(1, 19), (17, 1), (17, 19, 1), (17, 19, 3)])
def test_degenerate_and_explicit_shapes_preserve_values(dtype: Any, shape: tuple[int, ...]) -> None:
    _assert_released(_call_target(A.Compose([A.Blur(p=1)], seed=137), shape=shape, dtype=dtype))


@pytest.mark.usefixtures("refcount_only")
def test_int16_mask_and_additional_target_release(temporary_references: list) -> None:
    def call() -> list:
        image = np.ones((17, 19), np.float32)
        alias = np.full((17, 19), 0.5, np.float32)
        mask = np.full((17, 19), 137, np.int16)
        result = A.Compose([A.Blur(p=1)], additional_targets={"other": "image"}, seed=137)(
            image=image,
            other=alias,
            mask=mask,
        )
        np.testing.assert_array_equal(result["image"], image)
        np.testing.assert_array_equal(result["other"], alias)
        assert result["mask"] is mask
        return [weakref.ref(image), weakref.ref(alias), weakref.ref(mask)]

    _assert_released(call() + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("layout", ["readonly", "strided"])
@pytest.mark.parametrize("transform", ["blur", "noop"])
def test_storage_owners_and_internal_copies_release(layout: str, transform: str, temporary_references: list) -> None:
    def call() -> list:
        owner = np.ones((34, 38), np.float32) if layout == "strided" else np.ones((17, 19), np.float32)
        image = owner[::2, ::2] if layout == "strided" else owner
        if layout == "readonly":
            image.flags.writeable = False
        pipeline = A.Compose([A.Blur(p=1) if transform == "blur" else A.NoOp(p=1)], seed=137)
        result = pipeline(image=image)
        np.testing.assert_array_equal(result["image"], np.ones((17, 19), np.float32))
        np.testing.assert_array_equal(owner, np.ones_like(owner))
        if transform == "noop":
            assert result["image"] is image
        if layout == "strided" and transform == "blur":
            assert not np.shares_memory(result["image"], owner)
        return [weakref.ref(owner), weakref.ref(image)]

    _assert_released(call() + temporary_references)


class _NumpyOnlySampler(A.ImageOnlyTransform):
    def sample_parameters(
        self, params: dict, data: dict, targets: TargetSet, sampling: SamplingContext
    ) -> SampledParams:
        return SampledParams(params={"sample": sampling.random_generator.random((2, 3))})

    def apply(self, image: np.ndarray, sample: np.ndarray, **params: Any) -> np.ndarray:
        assert sample.shape == (2, 3)
        return image


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("kind", ["blur", "noise", "crop", "numpy"])
@pytest.mark.parametrize("invocation_seed", [None, 137])
def test_scalar_array_and_geometry_samplers_release(
    kind: str,
    invocation_seed: int | None,
    temporary_references: list,
) -> None:
    def call() -> list:
        transforms = {
            "blur": lambda: A.Blur(p=1),
            "noise": lambda: A.GaussNoise(p=1),
            "crop": lambda: A.RandomCrop(height=11, width=13, p=1),
            "numpy": lambda: _NumpyOnlySampler(p=1),
        }
        image = np.full((17, 19), 0.5, np.float32)
        result = A.Compose([transforms[kind]()], seed=137)(image=image, invocation_seed=invocation_seed)
        assert result["image"].shape == ((11, 13) if kind == "crop" else (17, 19))
        assert result["image"].dtype == image.dtype
        assert np.isfinite(result["image"]).all()
        np.testing.assert_array_equal(image, np.full((17, 19), 0.5, np.float32))
        return [weakref.ref(image)]

    _assert_released(call() + temporary_references)


class _Fail(A.ImageOnlyTransform):
    def apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
        raise RuntimeError("lifetime probe failure")


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("failure", ["apply", "postprocess", "before_sampling"])
@pytest.mark.parametrize("invocation_seed", [None, 137])
def test_exception_frames_do_not_retain_buffers(
    failure: str,
    invocation_seed: int | None,
    temporary_references: list,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = A.Compose([A.Blur(p=1), *([_Fail(p=1)] if failure == "apply" else [])], seed=137)
    if failure == "postprocess":

        def fail_postprocess(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lifetime probe failure")

        monkeypatch.setattr(pipeline, "postprocess", fail_postprocess)

    def call() -> list:
        image = np.ones((17, 19), np.float32)
        try:
            pipeline(
                image=image,
                invocation_seed=invocation_seed,
                **({"frame_annotations": [{}]} if failure == "before_sampling" else {}),
            )
        except (ValueError, RuntimeError) as error:
            message = str(error)
        else:
            pytest.fail("expected an execution failure")
        assert "frame_annotations" in message or message == "lifetime probe failure"
        return [weakref.ref(image)]

    _assert_released(call() + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("route", ["empty", "root_zero", "leaf_zero", "noop", "root_skip"])
def test_unchanged_routes_keep_exact_identity(route: str, temporary_references: list) -> None:
    def call() -> list:
        image = np.ones((17, 19), np.float32)
        transforms = (
            [] if route == "empty" else [A.NoOp(p=1) if route == "noop" else A.Blur(p=0 if route == "leaf_zero" else 1)]
        )
        probability = {"root_zero": 0, "root_skip": 0.01}.get(route, 1)
        result = A.Compose(transforms, p=probability, seed=137)(image=image)
        assert result["image"] is image
        return [weakref.ref(image)]

    _assert_released(call() + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("invocation_seed", [None, 137])
@pytest.mark.parametrize("probability", [0.5, 1])
def test_probability_only_calls_release_contexts(
    invocation_seed: int | None, probability: float, temporary_references: list
) -> None:
    pipeline = A.Compose([A.NoOp(p=0.5)], p=probability, seed=137)
    references = _call_target(pipeline, invocation_seed=invocation_seed)
    _assert_released(references + temporary_references)


@pytest.mark.usefixtures("refcount_only")
def test_live_unchanged_output_is_a_legitimate_owner() -> None:
    def call() -> tuple[list, dict]:
        image = np.ones((17, 19), np.float32)
        return [weakref.ref(image)], A.Compose([A.NoOp(p=1)])(image=image)

    references, result = call()
    assert references[0]() is result["image"]
    np.testing.assert_array_equal(result["image"], np.ones((17, 19), np.float32))
    del result
    _assert_released(references)


@pytest.mark.usefixtures("refcount_only")
def test_configured_nested_graph_has_one_boundary(temporary_references: list, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = A.Compose.preprocess

    def preprocess(pipeline: A.Compose, *args: Any, **kwargs: Any) -> None:
        calls.append(pipeline.invocation_key)
        original(pipeline, *args, **kwargs)

    monkeypatch.setattr(A.Compose, "preprocess", preprocess)
    pipeline = A.Compose([A.Compose([A.OneOf([A.Blur(p=1)], p=1)])], seed=137)
    _assert_released(_call_target(pipeline) + temporary_references)
    assert calls == [pipeline.invocation_key]


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("fail", [False, True])
def test_expired_invocation_releases_owner(fail: bool, temporary_references: list[weakref.ReferenceType[Any]]) -> None:
    """Keeping a copied context alive must not keep the completed invocation or its observer alive."""

    class Observer:
        captured: Context | None = None

        def __call__(self, record: A.TraceRecord) -> None:
            if self.captured is None:
                self.captured = copy_context()
                if fail:
                    raise RuntimeError("observer stopped")

    def capture() -> tuple[Context, weakref.ReferenceType[Observer]]:
        observer = Observer()
        pipeline = A.Compose([A.Blur(p=1)], seed=137)
        image = np.ones((17, 19), dtype=np.uint8)
        message = None
        try:
            pipeline.run_with_trace(image=image, options=A.TraceOptions(observer=observer))
        except RuntimeError as error:
            message = str(error)
        assert message == ("observer stopped" if fail else None)
        assert observer.captured is not None
        invocation_module.clear_completed_observation()
        return observer.captured, weakref.ref(observer)

    captured, observer_ref = capture()
    assert observer_ref() is None
    _assert_released(temporary_references)
    assert captured.run(invocation_module.get_current_invocation) is None


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "compose"])
@pytest.mark.parametrize("fail", [False, True])
def test_lambda_callback_expired_invocation(
    nested: bool, fail: bool, temporary_references: list[weakref.ReferenceType[Any]]
) -> None:
    """A helper's copied context expires on its own exit, even while the calling Lambda is active."""
    copies: list[Context] = []

    def capture(image: np.ndarray, **params: Any) -> np.ndarray:
        assert invocation_module.get_current_invocation() is not None
        copies.append(copy_context())
        if fail:
            raise RuntimeError("helper stopped")
        return image

    leaf = A.Lambda(image=capture, p=1)
    helper = A.Compose([leaf], seed=137) if nested else leaf

    def outer(image: np.ndarray, **params: Any) -> np.ndarray:
        parent = invocation_module.get_current_invocation()
        assert parent is not None
        message = None
        try:
            helper(image=image)
        except RuntimeError as error:
            message = str(error)
        assert message == ("helper stopped" if fail else None)
        assert invocation_module.get_current_invocation() is parent
        (captured,) = copies
        assert captured.run(invocation_module.get_current_invocation) is None
        return image

    root = A.Compose([A.Lambda(image=outer, p=1)], seed=137)
    root.run_with_trace(image=np.arange(35, dtype=np.uint8).reshape(5, 7, 1))
    invocation_module.clear_completed_observation()
    _assert_released(temporary_references)
    (captured,) = copies
    flip = A.HorizontalFlip(p=0.25)
    flip.set_random_seed(271)
    image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    np.testing.assert_array_equal(captured.run(flip, image=image)["image"], image)
    expected = random.Random(271)
    expected.random()
    assert flip.py_random.getstate() == expected.getstate()
    assert root.py_random.getstate() == random.Random(137).getstate()


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("inner_error", [False, True])
def test_public_reentry_releases_inner_buffers_before_outer_finishes(
    inner_error: bool, temporary_references: list
) -> None:
    inner = A.Compose([A.Blur(p=1), *([_Fail(p=1)] if inner_error else [])], seed=137)

    class Reenter(A.ImageOnlyTransform):
        def apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
            outer = invocation_module.get_current_invocation()

            def call_inner() -> list:
                inner_image = np.ones((17, 19), np.float32)
                message = None
                try:
                    inner(image=inner_image)
                except RuntimeError as error:
                    message = str(error)
                assert message == ("lifetime probe failure" if inner_error else None)
                return [weakref.ref(inner_image)]

            references = call_inner()
            assert all(reference() is None for reference in references)
            assert invocation_module.get_current_invocation() is outer
            return image

    pipeline = A.Compose([A.Blur(p=1), Reenter(p=1)], seed=137)
    _assert_released(_call_target(pipeline) + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("mode", ["applied", "metadata", "snapshot", "timing", "replay"])
def test_observed_artifacts_survive_later_calls_and_release_after_discard(
    mode: str, temporary_references: list
) -> None:
    def call() -> list:
        image = np.arange(17 * 19, dtype=np.float32).reshape(17, 19) / (17 * 19)
        pipeline_cls = A.ReplayCompose if mode == "replay" else A.Compose
        pipeline = pipeline_cls([A.Blur(p=1)], seed=137, **({"save_applied_params": True} if mode == "applied" else {}))
        if mode in {"metadata", "snapshot", "timing"}:
            options = (
                A.TraceOptions(snapshot_targets=("image",))
                if mode == "snapshot"
                else A.TraceOptions(include_timing=mode == "timing")
            )
            trace = pipeline.run_with_trace(image=image, options=options)
            result = trace.data
            assert trace.records[-1].status == "applied"
        else:
            result = pipeline(image=image)
        expected = result["image"].copy()
        pipeline(image=np.ones((17, 19), np.float32))
        try:
            pipeline(image=image, frame_annotations=[{}])
        except ValueError:
            pass
        else:
            pytest.fail("expected invalid frame annotations")
        np.testing.assert_array_equal(result["image"], expected)
        if mode == "replay":
            np.testing.assert_array_equal(A.ReplayCompose.replay(result["replay"], image=image)["image"], expected)
        elif mode == "applied":
            replay = A.Compose.from_applied_transforms(result["applied_transforms"])
            np.testing.assert_array_equal(replay(image=image)["image"], expected)
        elif mode == "snapshot":
            snapshots = [record.snapshot for record in trace.records if record.snapshot is not None]
            assert snapshots
            np.testing.assert_array_equal(snapshots[-1]["image"], expected[..., None])
        references = []
        watch_array_references(image, references)
        invocation_module.clear_completed_observation()
        return references

    _assert_released(call() + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("binding", ["processors", "instances", "frames"])
def test_processor_and_binding_states_release(binding: str, temporary_references: list) -> None:
    def call() -> list:
        image = np.ones((17, 19), np.float32)
        mask = np.ones((17, 19), np.uint8)
        options: dict[str, Any] = {"bbox_params": A.BboxParams(coord_format="pascal_voc", label_fields=["label"])}
        if binding == "instances":
            options["instance_binding"] = ["masks", "bboxes"]
            data = {
                "image": image,
                "instances": [
                    {"mask": mask, "bbox": np.array([2, 3, 10, 12], dtype=np.float32), "bbox_labels": {"label": "cat"}}
                ],
            }
        elif binding == "frames":
            options["frame_binding"] = ["images", "frame_annotations"]
            data = {
                "images": np.stack([image, image]),
                "frame_annotations": [
                    {"mask": mask, "bboxes": np.array([[2, 3, 10, 12]], dtype=np.float32), "label": ["cat"]},
                    {},
                ],
            }
        else:
            options["keypoint_params"] = A.KeypointParams(coord_format="xy")
            data = {
                "image": image,
                "mask": mask,
                "bboxes": np.array([[2, 3, 10, 12]], dtype=np.float32),
                "label": ["cat"],
                "keypoints": np.array([[4, 5]], dtype=np.float32),
            }
        references = []
        watch_array_references(data, references)
        result = A.Compose([A.Blur(p=1)], seed=137, **options)(**data)
        if binding == "instances":
            assert result["instances"][0]["bbox_labels"]["label"] == "cat"
            np.testing.assert_array_equal(result["instances"][0]["mask"], mask)
        elif binding == "frames":
            assert result["frame_annotations"][0]["label"] == ["cat"]
            np.testing.assert_array_equal(result["frame_annotations"][0]["mask"], mask)
            assert result["frame_annotations"][1] == {}
        else:
            np.testing.assert_allclose(result["bboxes"], [[2, 3, 10, 12]])
            np.testing.assert_array_equal(result["keypoints"], [[4, 5]])
            assert result["label"] == ["cat"]
        return references

    _assert_released(call() + temporary_references)


class _LifetimeDataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        self.pipeline = A.Compose([A.Blur(p=1)], seed=137)

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> int:
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            _assert_released(_call_target(self.pipeline))
        finally:
            if was_enabled:
                gc.enable()
        return index


@pytest.mark.parametrize("persistent_workers", [False, True])
def test_dataloader_workers_release_inputs_across_epochs(persistent_workers: bool) -> None:
    loader = torch.utils.data.DataLoader(
        _LifetimeDataset(),
        num_workers=1,
        multiprocessing_context="spawn",
        timeout=120,
        persistent_workers=persistent_workers,
        generator=torch.Generator().manual_seed(137),
    )
    for _ in range(2):
        assert [batch.item() for batch in loader] == [0, 1]


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("invocation_seed", [None, 137])
def test_overlapping_calls_release_independent_inputs(invocation_seed: int | None, temporary_references: list) -> None:
    barrier = Barrier(2)

    class Overlap(A.Blur):
        def sample_parameters(
            self, params: dict, data: dict, targets: TargetSet, sampling: SamplingContext
        ) -> SampledParams:
            barrier.wait(timeout=10)
            return super().sample_parameters(params, data, targets, sampling)

    pipeline = A.Compose([Overlap(p=1)], seed=137)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(_call_target, pipeline, invocation_seed=invocation_seed) for _ in range(2)]
        references = [reference for future in futures for reference in future.result(timeout=15)]
    del futures
    _assert_released(references + temporary_references)


@pytest.mark.usefixtures("refcount_only")
@pytest.mark.parametrize("factory", ["seed", "owner"])
@pytest.mark.parametrize("access", ["python", "numpy", "both"])
def test_standalone_sampling_avoids_invocations_and_releases_state(
    factory: str,
    access: str,
    temporary_references: list,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbid_invocation(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Standalone sampling must not allocate an InvocationContext")

    monkeypatch.setattr(invocation_module.InvocationContext, "__init__", forbid_invocation)

    def call() -> list:
        sampling = (
            invocation_module.SamplingContext.from_seed(137)
            if factory == "seed"
            else invocation_module.SamplingContext.from_owner(A.Blur(p=1))
        )
        if access in {"python", "both"}:
            sampling.py_random.random()
        if access in {"numpy", "both"}:
            sampling.random_generator.random()
        return temporary_references.copy()

    references = call()
    _assert_released(references)


@pytest.mark.usefixtures("refcount_only")
def test_retained_sampling_view_does_not_own_execution_state(temporary_references: list) -> None:
    handles = []

    class KeepSampling(A.Blur):
        def sample_parameters(
            self, params: dict, data: dict, targets: TargetSet, sampling: SamplingContext
        ) -> SampledParams:
            handles.append(sampling)
            return super().sample_parameters(params, data, targets, sampling)

    pipeline = A.Compose([KeepSampling(p=1)], seed=137)
    references = _call_target(pipeline)
    # The retained view legitimately owns its RNG state, but not its invocation or buffers.
    assert all(
        not isinstance(reference(), (np.ndarray, torch.Tensor, invocation_module.InvocationContext))
        for reference in temporary_references
    )
    _assert_released(references)
    assert handles[0].py_random is pipeline.py_random
    assert handles[0].random_generator is pipeline.random_generator
    handles.clear()
    _assert_released(temporary_references)


def test_skipped_flip_preserves_image_identity() -> None:
    image = np.arange(72, dtype=np.uint8).reshape((4, 6, 3), order="F")
    result = A.Compose([A.HorizontalFlip(p=0.5)], seed=0, save_applied_params=True)(image=image)

    assert result["applied_transforms"] == []
    assert result["image"] is image


@pytest.mark.parametrize("mask_ndim", [2, 3])
def test_image_only_transform_returns_original_fortran_mask(mask_ndim: int) -> None:
    image = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)[:, 1:-1, :]
    mask = np.zeros((4, 6) if mask_ndim == 2 else (4, 6, 1), dtype=np.uint8, order="F")
    mask[1:3, 2:5] = 1
    expected = mask.copy()

    result = A.Compose([A.InvertImg(p=1)])(image=image, mask=mask)

    np.testing.assert_array_equal(result["image"], 255 - image)
    assert result["mask"] is mask
    assert result["mask"].flags.f_contiguous
    np.testing.assert_array_equal(mask, expected)


def test_in_place_change_to_a_strided_target_is_not_discarded() -> None:
    class _ZeroMaskInPlace(A.DualTransform):
        def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
            return img

        def apply_to_mask(self, mask: np.ndarray, **params: Any) -> np.ndarray:
            mask[...] = 0
            return mask

    mask = np.ones((4, 6), dtype=np.uint8, order="F")

    result = A.Compose([_ZeroMaskInPlace(p=1)])(image=np.zeros((4, 6, 3), np.uint8), mask=mask)

    assert not result["mask"].any()


def test_untouched_strided_float_target_with_nan_is_restored_and_changed_nan_is_not() -> None:
    gradient = np.arange(48, dtype=np.float32).reshape((4, 6, 2), order="F")
    gradient[1, 2, 0] = np.nan

    untouched = A.Compose([A.HorizontalFlip(p=0)])(image=np.zeros((4, 6, 3), np.uint8), gradient=gradient)
    assert untouched["gradient"] is gradient

    class _MoveNan(A.DualTransform):
        def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
            return img

        def apply_to_mask(self, mask: np.ndarray, **params: Any) -> np.ndarray:
            mask[1, 2, 0] = 0.0
            mask[0, 0, 0] = np.nan
            return mask

    mask = np.arange(48, dtype=np.float32).reshape((4, 6, 2), order="F")
    mask[1, 2, 0] = np.nan
    result = A.Compose([_MoveNan(p=1)])(image=np.zeros((4, 6, 3), np.uint8), mask=mask)

    assert result["mask"] is not mask
    assert np.isnan(result["mask"][0, 0, 0])
    assert result["mask"][1, 2, 0] == 0.0


def test_object_dtype_user_data_with_array_elements_does_not_raise_when_skipped() -> None:
    elements = np.empty(4, dtype=object)
    for index in range(4):
        elements[index] = np.array([1, 2])
    user_data = elements[::2]

    result = A.Compose([A.HorizontalFlip(p=0)])(image=np.zeros((4, 4, 3), dtype=np.uint8), user_data=user_data)

    assert result["user_data"].shape == user_data.shape
    assert all(np.array_equal(a, b) for a, b in zip(result["user_data"], user_data, strict=True))


def _fortran_mask(shape: tuple[int, int]) -> NDArray[np.uint8]:
    mask = np.zeros(shape, dtype=np.uint8, order="F")
    mask[1:3, 2:5] = 1
    return mask


def test_untouched_non_contiguous_targets_keep_identity_and_layout() -> None:
    image = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)[:, 1:-1, :]
    mask = _fortran_mask(image.shape[:2])
    expected_mask = mask.copy()

    empty = A.Compose([])(image=image, mask=mask)
    inverted = A.Compose([A.InvertImg(p=1)])(image=image, mask=mask)

    assert empty["image"] is image
    assert empty["mask"] is mask
    np.testing.assert_array_equal(inverted["image"], 255 - image)
    assert inverted["mask"] is mask
    assert mask.flags.f_contiguous
    np.testing.assert_array_equal(mask, expected_mask)


@pytest.mark.parametrize("order", ["F", "strided"])
def test_applied_transform_still_receives_c_contiguous_inputs(order: str) -> None:
    base = np.random.default_rng(0).integers(0, 256, (16, 20, 3), dtype=np.uint8)
    image = (
        np.asfortranarray(base)
        if order == "F"
        else np.random.default_rng(0).integers(0, 256, (16, 40, 3), dtype=np.uint8)[:, ::2]
    )
    seen: list[bool] = []

    class Probe(A.ImageOnlyTransform):
        def apply(self, img: NDArray[np.uint8], **params: object) -> NDArray[np.uint8]:
            seen.append(bool(img.flags.c_contiguous))
            return img

    A.Compose([Probe(p=1)])(image=image)

    assert seen == [True]


def test_unused_fortran_mask_is_not_copied_by_an_applied_image_transform() -> None:
    image = np.zeros((1080, 1920, 1), dtype=np.uint8)
    mask = np.zeros((1080, 1920), dtype=np.uint8, order="F")
    pipeline = A.Compose([A.InvertImg(p=1)])
    pipeline(image=image, mask=mask)
    tracemalloc.start()
    live_before = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    result = pipeline(image=image, mask=mask)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert result["mask"] is mask
    # The inverted image output is the only array-sized allocation.
    assert peak - live_before < image.nbytes + mask.nbytes


def test_replay_reuses_parameters_and_passes_the_untouched_mask_through() -> None:
    image = np.random.default_rng(1).integers(0, 256, (8, 10, 3), dtype=np.uint8)
    capture_mask = _fortran_mask((8, 10))
    replay_mask = np.ones((8, 10), dtype=np.uint8, order="F")

    captured = A.ReplayCompose([A.InvertImg(p=1)])(image=image, mask=capture_mask)
    replayed = A.ReplayCompose.replay(captured["replay"], image=image, mask=replay_mask)

    assert captured["mask"] is capture_mask
    assert replayed["mask"] is replay_mask
    np.testing.assert_array_equal(replayed["image"], captured["image"])


def test_replay_does_not_convert_a_sampling_only_foreign_byte_order_mask() -> None:
    class ReadsMask(A.ImageOnlyTransform):
        @property
        def targets_as_params(self) -> list[str]:
            return ["mask"]

        def apply(self, img: NDArray[np.uint8], **params: object) -> NDArray[np.uint8]:
            return img

    transform = ReadsMask(p=1)
    mask = np.zeros((6, 6), dtype=">f4")
    data = {"image": np.zeros((6, 6, 3), dtype=np.uint8), "mask": mask}

    capture, capture_orders, _ = transforms_interface._prepare_foreign_float_inputs(transform, data)
    replay, replay_orders, _ = transforms_interface._prepare_foreign_float_inputs(
        transform, data, include_sampling_inputs=False
    )

    assert capture_orders is not None
    assert capture["mask"] is not mask
    assert replay_orders is None
    assert replay["mask"] is mask


def test_replay_compose_keeps_the_sampled_parameter_and_skips_byte_order_conversion(monkeypatch) -> None:
    class MaskOffset(A.ImageOnlyTransform):
        @property
        def targets_as_params(self) -> list[str]:
            return ["mask"]

        def sample_parameters(
            self, params: dict[str, Any], data: dict[str, Any], targets: TargetSet, sampling: SamplingContext
        ) -> SampledParams:
            return SampledParams(params={"offset": int(data["mask"].sum())})

        def apply(self, img: NDArray[np.uint8], offset: int, **params: object) -> NDArray[np.uint8]:
            return img + np.uint8(offset)

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    capture_mask = np.ones((4, 4), dtype=">f4")
    replay_mask = np.full((4, 4), 5, dtype=">f4")
    conversions: list[tuple[str, bool]] = []
    original = transforms_interface._prepare_foreign_float_inputs

    def spy(transform, data, **kwargs):
        prepared, byte_orders, passthrough = original(transform, data, **kwargs)
        conversions.append(("mask", byte_orders is not None and "mask" in byte_orders))
        return prepared, byte_orders, passthrough

    monkeypatch.setattr(transforms_interface, "_prepare_foreign_float_inputs", spy)
    captured = A.ReplayCompose([MaskOffset(p=1)])(image=image, mask=capture_mask)
    conversions.clear()

    replayed = A.ReplayCompose.replay(captured["replay"], image=image, mask=replay_mask)

    assert captured["mask"] is capture_mask
    assert int(captured["image"][0, 0, 0]) == 16
    np.testing.assert_array_equal(replayed["image"], captured["image"])
    assert replayed["mask"] is replay_mask
    assert conversions
    assert not any(converted for _, converted in conversions)
