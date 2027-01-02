import asyncio
import copy
import json
import random
from collections.abc import Callable
from contextvars import Context, ContextVar, Token
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

import albumentations as A
from albumentations.core.invocation import get_current_invocation
from tests.helpers.contract_assertions import assert_contract_values_equal


def _trace_record_values(records: tuple[A.TraceRecord, ...]) -> list[dict[str, Any]]:
    return [
        {
            "node_path": record.node_path,
            "event_index": record.event_index,
            "occurrence_index": record.occurrence_index,
            "class_fullname": record.class_fullname,
            "node_kind": record.node_kind,
            "status": record.status,
            "params": None if record.params is None else dict(record.params),
            "snapshot": None if record.snapshot is None else dict(record.snapshot),
            "elapsed_ns": record.elapsed_ns,
        }
        for record in records
    ]


@pytest.mark.parametrize("root_type", [A.Compose, A.ReplayCompose])
@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
@pytest.mark.parametrize("prior_traced", [False, True], ids=["ordinary-prior", "traced-prior"])
def test_trace_unknown_target_clears_previous_observation(
    root_type: type[A.Compose],
    nested: bool,
    prior_traced: bool,
) -> None:
    """Clear a primed observation without changing retained artifacts or the next random result."""

    def make_pipeline() -> tuple[A.Compose, A.RandomBrightnessContrast]:
        leaf = A.RandomBrightnessContrast(p=1.0)
        child = A.Compose([leaf]) if nested else leaf
        return root_type([child], seed=137, save_applied_params=not prior_traced), leaf

    def run_prior(pipeline: A.Compose) -> tuple[dict[str, Any], tuple[A.TraceRecord, ...]]:
        if prior_traced:
            traced = pipeline.run_with_trace(image=image, options=A.TraceOptions(snapshot_targets=("image",)))
            return traced.data, traced.records
        return pipeline(image=image), ()

    image = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    expected_image = image.copy()
    pipeline, leaf = make_pipeline()
    prior_data, prior_records = run_prior(pipeline)
    prior_params = leaf.get_applied_params()
    prior_config = leaf.get_applied_config()
    assert prior_params
    assert prior_config
    prior_artifacts = {"data": prior_data, "params": prior_params, "config": prior_config}
    expected_artifacts = copy.deepcopy(prior_artifacts)
    expected_records = copy.deepcopy(_trace_record_values(prior_records))
    callbacks: list[A.TraceRecord] = []

    with pytest.raises(ValueError, match=r"^Unknown trace snapshot targets: missing$"):
        pipeline.run_with_trace(
            image=image,
            options=A.TraceOptions(snapshot_targets=("missing",), observer=callbacks.append),
        )

    assert leaf.get_applied_params() == {}
    assert leaf.get_applied_config() == {}
    assert callbacks == []
    assert_contract_values_equal(image, expected_image)
    assert_contract_values_equal(prior_artifacts, expected_artifacts)
    assert_contract_values_equal(_trace_record_values(prior_records), expected_records)

    retry = pipeline.run_with_trace(image=image)
    retry_params = leaf.get_applied_params()
    retry_config = leaf.get_applied_config()
    assert retry_params
    assert retry_config
    reference, reference_leaf = make_pipeline()
    run_prior(reference)
    expected_retry = reference.run_with_trace(image=image)

    assert_contract_values_equal(retry.data["image"], expected_retry.data["image"])
    assert_contract_values_equal(retry_params, reference_leaf.get_applied_params())
    assert_contract_values_equal(retry_config, reference_leaf.get_applied_config())
    assert_contract_values_equal(image, expected_image)
    assert_contract_values_equal(prior_artifacts, expected_artifacts)
    assert_contract_values_equal(_trace_record_values(prior_records), expected_records)


def test_run_with_trace_reports_the_executed_leaf_at_its_structural_path() -> None:
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    pipeline = A.Compose([A.HorizontalFlip(p=1.0)], seed=137)

    trace_result = pipeline.run_with_trace(image=image)

    np.testing.assert_array_equal(trace_result.data["image"], image[:, ::-1])
    leaf_records = [record for record in trace_result.records if record.node_kind == "leaf"]
    assert len(leaf_records) == 1
    assert leaf_records[0].node_path == (0,)
    assert leaf_records[0].class_fullname == "HorizontalFlip"
    assert leaf_records[0].status == "applied"
    assert leaf_records[0].snapshot is None


def test_run_with_trace_matches_normal_execution_for_nested_stochastic_compositions() -> None:
    def make_pipeline() -> A.Compose:
        return A.Compose(
            [
                A.OneOf([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)], p=1.0),
                A.SomeOf([A.RandomRotate90(p=1.0), A.Transpose(p=0.0)], n=2, replace=True, p=1.0),
                A.Sequential([A.InvertImg(p=1.0)], p=1.0),
                A.SelectiveChannelTransform([A.InvertImg(p=1.0)], channels=(1,), p=1.0),
            ],
            seed=137,
        )

    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)

    expected = make_pipeline()(image=image)
    traced = make_pipeline().run_with_trace(image=image)

    np.testing.assert_array_equal(traced.data["image"], expected["image"])
    leaf_records = [record for record in traced.records if record.node_kind == "leaf"]
    assert {record.node_path for record in leaf_records} <= {(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 0)}
    assert any(record.status == "skipped_selection" for record in leaf_records)
    assert all(record.event_index == index for index, record in enumerate(traced.records))


def test_replay_with_trace_replays_output_and_trace_tree() -> None:
    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    pipeline = A.ReplayCompose(
        [A.OneOf([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)], p=1.0)],
        seed=137,
    )

    original = pipeline.run_with_trace(image=image)
    replayed = A.ReplayCompose.replay_with_trace(original.data["replay"], image=image)

    np.testing.assert_array_equal(replayed.data["image"], original.data["image"])
    assert [(record.node_path, record.node_kind, record.status) for record in replayed.records] == [
        (record.node_path, record.node_kind, record.status) for record in original.records
    ]


def test_replay_preserves_each_occurrence_of_one_reused_transform() -> None:
    """Repeated visits record separate parameter samples instead of overwriting by object id."""
    transform = A.RandomBrightnessContrast(p=1.0)
    pipeline = A.ReplayCompose([transform, transform], seed=137)
    image = np.full((3, 3, 3), 128, dtype=np.uint8)

    original = pipeline(image=image)
    replayed = A.ReplayCompose.replay(original["replay"], image=image)

    np.testing.assert_array_equal(replayed["image"], original["image"])
    first, second = original["replay"]["transforms"]
    assert first["params"] != second["params"]


@pytest.mark.parametrize("container", [A.SomeOf, A.RandomOrder])
@pytest.mark.parametrize("replace", [False, True])
def test_replay_preserves_selected_child_visits_and_their_parameters(container, replace) -> None:
    image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    for seed in range(137, 145):
        pipeline = A.ReplayCompose(
            [
                container(
                    [A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=1.0)],
                    n=4 if replace else 2,
                    replace=replace,
                    p=1.0,
                )
            ],
            seed=seed,
        )
        original = pipeline.run_with_trace(image=image)
        saved = json.loads(json.dumps(original.data["replay"]))
        replayed = A.ReplayCompose.replay_with_trace(saved, image=image)
        np.testing.assert_array_equal(replayed.data["image"], original.data["image"])
        second_replay = A.ReplayCompose.replay(replayed.data["replay"], image=image)
        np.testing.assert_array_equal(second_replay["image"], original.data["image"])
        expected_paths = [record.node_path for record in original.records if record.node_kind == "leaf"]
        assert [record.node_path for record in replayed.records if record.node_kind == "leaf"] == expected_paths


def test_replay_preserves_repeated_nested_selections_and_channel_scopes() -> None:
    image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    mask = np.arange(5 * 7, dtype=np.uint8).reshape(5, 7)
    for seed in range(137, 145):
        pipeline = A.ReplayCompose(
            [
                A.SomeOf(
                    [
                        A.OneOf([A.HorizontalFlip(p=1), A.VerticalFlip(p=1)], p=0.7),
                        A.SelectiveChannelTransform([A.RandomBrightnessContrast(p=1)], channels=(0,), p=1),
                        A.OneOrOther(A.HorizontalFlip(p=1), A.VerticalFlip(p=1), p=0.5),
                        A.Compose([A.HorizontalFlip(p=1)], p=0.3),
                    ],
                    n=5,
                    replace=True,
                    p=1,
                )
            ],
            seed=seed,
        )
        original = pipeline(image=image, mask=mask)
        saved = json.loads(json.dumps(original["replay"]))
        replayed = A.ReplayCompose.replay(saved, image=image, mask=mask)
        for target in ("image", "mask"):
            np.testing.assert_array_equal(replayed[target], original[target])


@pytest.mark.parametrize("alias", ["other", "replay_params"])
def test_replay_visit_parameters_use_root_additional_target_policy(alias: str) -> None:
    image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    pipeline = A.ReplayCompose(
        [A.SomeOf([A.HorizontalFlip(p=1)], n=3, replace=True)],
        additional_targets={alias: "image"},
        seed=137,
    )
    data = {"image": image, alias: image.copy()}
    original = pipeline(**data)
    replayed = A.ReplayCompose.replay(original["replay"], **data)
    np.testing.assert_array_equal(replayed[alias], original[alias])


def test_nested_replay_containers_preserve_outer_visits() -> None:
    image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    pipeline = A.ReplayCompose(
        [A.HorizontalFlip(p=1), A.ReplayCompose([A.VerticalFlip(p=1)]), A.RandomBrightnessContrast(p=1)], seed=137
    )
    original = pipeline(image=image)
    replayed = A.ReplayCompose.replay(original["replay"], image=image)
    np.testing.assert_array_equal(replayed["image"], original["image"])


def test_repeated_replay_stores_each_sampled_noise_field_once() -> None:
    def arrays(value):
        if isinstance(value, np.ndarray):
            return [value]
        if isinstance(value, dict):
            return [array for child in value.values() for array in arrays(child)]
        if isinstance(value, (list, tuple)):
            return [array for child in value for array in arrays(child)]
        return []

    image = np.full((12, 14, 3), 137, dtype=np.uint8)
    pipeline = A.ReplayCompose([A.SomeOf([A.GaussNoise(p=1)], n=3, replace=True)], seed=137)
    original = pipeline(image=image)
    assert len(arrays(original["replay"])) == 3
    replayed = A.ReplayCompose.replay(original["replay"], image=image)
    np.testing.assert_array_equal(replayed["image"], original["image"])


@pytest.mark.parametrize(
    ("visits", "error", "message"),
    [
        ("invalid", TypeError, "visits must be a list"),
        ([{"index": True, "execution": {}}], TypeError, "integer index"),
        ([{"index": 137, "execution": {}}], ValueError, "outside the configured child pool"),
        ([{"index": 0, "execution": {"applied": "yes"}}], TypeError, "boolean applied flag"),
        ([{"index": 0, "execution": {"applied": True, "params": None}}], TypeError, "sampled parameters"),
        ([{"index": 0, "execution": {"applied": False}}], ValueError, "params"),
        ([{"index": 0, "execution": {"applied": False, "params": 137}}], TypeError, "dict or None"),
    ],
)
def test_replay_rejects_malformed_child_visit_metadata(visits, error, message) -> None:
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    pipeline = A.ReplayCompose([A.SomeOf([A.HorizontalFlip(p=1)], n=2, replace=True)], seed=137)
    saved = pipeline(image=image)["replay"]
    saved["transforms"][0]["params"]["visits"] = visits
    with pytest.raises(error, match=message):
        A.ReplayCompose.replay(saved, image=image)


@pytest.mark.parametrize("container_name", ["OneOf", "OneOrOther", "SomeOf"])
def test_replay_preserves_selected_containers_when_their_leaves_skip(container_name: str) -> None:
    selected = A.Sequential([A.HorizontalFlip(p=0)], p=1)
    if container_name == "OneOrOther":
        container = A.OneOrOther(selected, A.VerticalFlip(p=1), p=1)
    elif container_name == "SomeOf":
        container = A.SomeOf([selected], n=1, p=1)
    else:
        container = A.OneOf([selected], p=1)
    pipeline = A.ReplayCompose([container], seed=137)
    image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    original = pipeline.run_with_trace(image=image)
    replayed = A.ReplayCompose.replay_with_trace(original.data["replay"], image=image)
    assert [(record.node_path, record.node_kind, record.status == "applied") for record in replayed.records] == [
        (record.node_path, record.node_kind, record.status == "applied") for record in original.records
    ]
    np.testing.assert_array_equal(replayed.data["image"], original.data["image"])


def test_reused_forced_leaf_clears_observation_when_its_next_visit_skips() -> None:
    flip = A.HorizontalFlip(p=0)
    pipeline = A.ReplayCompose([A.OneOrOther(flip, A.NoOp(p=1), p=1), flip], seed=137, save_applied_params=True)
    image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    original = pipeline.run_with_trace(image=image)
    leaves = [record for record in original.records if record.node_kind == "leaf"]
    assert leaves[-1].status == "skipped_probability"
    assert len(original.data["applied_transforms"]) == 1
    replayed = A.ReplayCompose.replay_with_trace(original.data["replay"], image=image)
    np.testing.assert_array_equal(replayed.data["image"], original.data["image"])


@pytest.mark.parametrize("container_name", ["SomeOf", "RandomOrder"])
def test_replay_accepts_legacy_records_without_child_visit_metadata(container_name: str) -> None:
    path = Path(__file__).parent / "files" / "replay-someof-without-visits.json"
    saved = json.loads(path.read_text())
    saved["transforms"][0]["__class_fullname__"] = container_name
    image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    replayed = A.ReplayCompose.replay(saved, image=image)
    np.testing.assert_array_equal(replayed["image"], image[:, ::-1])


def test_replay_keeps_annotations_aligned_through_reordered_repeated_geometry() -> None:
    data = {
        "image": np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3),
        "mask": np.arange(5 * 7, dtype=np.uint8).reshape(5, 7),
        "bboxes": np.array([[1, 1, 6, 4]], dtype=np.float32),
        "labels": ["object"],
        "keypoints": np.array([[2, 3]], dtype=np.float32),
    }
    pipeline = A.ReplayCompose(
        [
            A.RandomOrder(
                [A.Crop(x_min=0, y_min=0, x_max=5, y_max=4, p=1), A.HorizontalFlip(p=1)], n=4, replace=True, p=1
            )
        ],
        bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams("xy", remove_invisible=False),
        seed=137,
    )
    original = pipeline(**data)
    replayed = A.ReplayCompose.replay(original["replay"], **data)
    for target in data:
        np.testing.assert_array_equal(replayed[target], original[target])


def test_trace_matches_nested_replay_compose_execution() -> None:
    def make_pipeline() -> A.Compose:
        return A.Compose(
            [A.ReplayCompose([A.HorizontalFlip(p=1.0)], p=1.0)],
            seed=137,
        )

    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)

    expected = make_pipeline()(image=image)
    traced = make_pipeline().run_with_trace(image=image)

    np.testing.assert_array_equal(traced.data["image"], expected["image"])
    assert traced.data["replay"] == expected["replay"]


@pytest.mark.parametrize("traced", [False, True], ids=["ordinary", "traced"])
def test_trace_validates_nested_additional_target_sources(traced: bool) -> None:
    leaf = A.RandomBrightnessContrast(p=1.0)
    pipeline = A.Compose(
        [A.Compose([leaf], additional_targets={"image2": "image"}, p=1.0)],
        seed=137,
        save_applied_params=True,
    )
    image = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    pipeline(image=image, image2=image.copy())
    assert leaf.get_applied_params()
    assert leaf.get_applied_config()

    call = pipeline.run_with_trace if traced else pipeline
    with pytest.raises(ValueError, match="Additional target 'image2' requires canonical target 'image'"):
        call(image2=image)

    assert leaf.get_applied_params() == {}
    assert leaf.get_applied_config() == {}


def test_trace_snapshots_are_post_step_owned_copies() -> None:
    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    pipeline = A.Compose([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)], seed=137)

    traced = pipeline.run_with_trace(image=image, options=A.TraceOptions(snapshot_targets=("image",)))

    leaf_records = [record for record in traced.records if record.node_kind == "leaf"]
    assert len(leaf_records) == 2
    np.testing.assert_array_equal(leaf_records[0].snapshot["image"], image[:, ::-1])
    np.testing.assert_array_equal(leaf_records[1].snapshot["image"], image[::-1, ::-1])
    assert not np.shares_memory(leaf_records[0].snapshot["image"], traced.data["image"])
    assert not np.shares_memory(leaf_records[0].snapshot["image"], leaf_records[1].snapshot["image"])


def test_trace_records_repeated_structural_nodes_by_occurrence() -> None:
    pipeline = A.Compose(
        [A.SomeOf([A.InvertImg(p=1.0)], n=2, replace=True, p=1.0)],
        seed=137,
    )

    traced = pipeline.run_with_trace(image=np.arange(12, dtype=np.uint8).reshape(2, 2, 3))

    leaf_records = [record for record in traced.records if record.node_kind == "leaf"]
    assert [record.node_path for record in leaf_records] == [(0, 0), (0, 0)]
    assert [record.occurrence_index for record in leaf_records] == [0, 1]


def test_trace_consumes_the_same_rng_stream_as_normal_execution() -> None:
    def make_pipeline() -> A.Compose:
        return A.Compose(
            [
                A.OneOf([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)], p=1.0),
                A.RandomBrightnessContrast(p=1.0),
            ],
            seed=137,
        )

    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    normal = make_pipeline()
    traced = make_pipeline()

    expected_first = normal(image=image)
    actual_first = traced.run_with_trace(image=image)
    expected_second = normal(image=image)
    actual_second = traced(image=image)

    np.testing.assert_array_equal(actual_first.data["image"], expected_first["image"])
    np.testing.assert_array_equal(actual_second["image"], expected_second["image"])


@pytest.mark.parametrize("inherit", [True, False], ids=["inherited", "empty"])
def test_expired_invocation_call_soon(inherit: bool) -> None:
    """A helper queued by a trace observer starts after the traced call has returned."""
    image = np.arange(768, dtype=np.uint8).reshape(16, 16, 3)

    def build() -> A.Compose:
        return A.Compose([A.RandomBrightnessContrast(p=1) for _ in range(2)], seed=137)

    async def check() -> None:
        pipeline, peer = build(), build()
        helper = A.Sequential([A.RandomBrightnessContrast(p=1)], p=1)
        paths: list[tuple[int, ...]] = []
        completed: list[dict[str, Any]] = []
        errors: list[Exception] = []

        def run_helper() -> None:
            try:
                completed.append(helper(image=image.copy()))
            except Exception as error:
                errors.append(error)

        def observe(record: A.TraceRecord) -> None:
            paths.append(record.node_path)
            if len(paths) == 1:
                asyncio.get_running_loop().call_soon(run_helper, context=None if inherit else Context())

        result = pipeline.run_with_trace(image=image, options=A.TraceOptions(observer=observe))
        assert paths == [(0,), (1,), ()]
        np.testing.assert_array_equal(result.data["image"], peer(image=image)["image"])
        records = copy.deepcopy(_trace_record_values(result.records))
        assert not completed
        await asyncio.sleep(0)
        if errors:
            raise errors[0]
        assert len(completed) == 1
        assert_contract_values_equal(_trace_record_values(result.records), records)
        differences = np.count_nonzero(pipeline(image=image)["image"] != peer(image=image)["image"])
        assert_contract_values_equal(_trace_record_values(result.records), records)
        assert (paths[3:], differences) == ([], 0)

    asyncio.run(check())


def test_trace_snapshots_include_all_synchronized_public_targets() -> None:
    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    mask = np.arange(3 * 5, dtype=np.uint8).reshape(3, 5)
    volume = np.arange(2 * 3 * 5, dtype=np.uint8).reshape(2, 3, 5)
    mask3d = np.arange(2 * 3 * 5, dtype=np.uint8).reshape(2, 3, 5)
    snapshot_targets = ("image", "image2", "mask", "bboxes", "keypoints", "volume", "mask3d")
    pipeline = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        bbox_params=A.BboxParams("pascal_voc"),
        keypoint_params=A.KeypointParams("xy"),
        additional_targets={"image2": "image"},
        seed=137,
    )

    traced = pipeline.run_with_trace(
        image=image,
        image2=image.copy(),
        mask=mask,
        bboxes=np.array([[1.0, 0.0, 3.0, 2.0]], dtype=np.float32),
        keypoints=np.array([[1.0, 1.0]], dtype=np.float32),
        volume=volume,
        mask3d=mask3d,
        options=A.TraceOptions(snapshot_targets=snapshot_targets),
    )

    leaf_record = next(record for record in traced.records if record.node_kind == "leaf")
    assert set(leaf_record.snapshot) == set(snapshot_targets)
    np.testing.assert_array_equal(leaf_record.snapshot["image"], image[:, ::-1])
    np.testing.assert_array_equal(leaf_record.snapshot["image2"], image[:, ::-1])
    np.testing.assert_array_equal(leaf_record.snapshot["mask"].squeeze(-1), mask[:, ::-1])
    np.testing.assert_array_equal(leaf_record.snapshot["volume"].squeeze(-1), volume[:, :, ::-1])
    np.testing.assert_array_equal(leaf_record.snapshot["mask3d"].squeeze(-1), mask3d[:, :, ::-1])
    assert leaf_record.snapshot["bboxes"].shape == (1, 4)
    assert leaf_record.snapshot["keypoints"].shape == (1, 5)
    assert not np.shares_memory(leaf_record.snapshot["image"], traced.data["image"])


@pytest.mark.parametrize("root_type", [A.Compose, A.ReplayCompose])
def test_trace_options_reject_invalid_snapshot_configuration(root_type: type[A.Compose]) -> None:
    """Check that a rejected call on a fresh pipeline exposes no observations."""
    with pytest.raises(TypeError, match="not a string"):
        A.TraceOptions(snapshot_targets="image")

    leaf = A.NoOp(p=1.0)
    pipeline = root_type([leaf], seed=137)
    with pytest.raises(ValueError, match="Unknown trace snapshot targets: missing"):
        pipeline.run_with_trace(
            image=np.zeros((2, 2, 3), dtype=np.uint8),
            options=A.TraceOptions(snapshot_targets=("missing",)),
        )

    assert leaf.get_applied_params() == {}
    assert leaf.get_applied_config() == {}


@pytest.mark.parametrize("root_type", [A.Compose, A.ReplayCompose])
def test_trace_options_constructor_failure_preserves_previous_observation(root_type: type[A.Compose]) -> None:
    leaf = A.RandomBrightnessContrast(p=1.0)
    pipeline = root_type([leaf], seed=137, save_applied_params=True)
    pipeline(image=np.arange(45, dtype=np.uint8).reshape(3, 5, 3))
    prior_params = copy.deepcopy(leaf.get_applied_params())
    prior_config = copy.deepcopy(leaf.get_applied_config())
    assert prior_params
    assert prior_config

    with pytest.raises(TypeError, match="not a string"):
        A.TraceOptions(snapshot_targets="image")

    assert_contract_values_equal(leaf.get_applied_params(), prior_params)
    assert_contract_values_equal(leaf.get_applied_config(), prior_config)


def test_trace_reports_every_node_when_the_root_is_skipped() -> None:
    pipeline = A.Compose(
        [A.OneOf([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)], p=1.0)],
        p=0.0,
        seed=137,
    )

    traced = pipeline.run_with_trace(image=np.zeros((2, 2, 3), dtype=np.uint8))

    assert [(record.node_path, record.status) for record in traced.records] == [
        ((), "skipped_probability"),
        ((0,), "skipped_probability"),
        ((0, 0), "skipped_probability"),
        ((0, 1), "skipped_probability"),
    ]


def test_trace_and_normal_execution_preserve_applied_transform_records_in_every_composition() -> None:
    def make_pipeline() -> A.Compose:
        return A.Compose(
            [
                A.OneOrOther(A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0), p=1.0),
                A.SelectiveChannelTransform([A.InvertImg(p=1.0)], channels=(1,), p=1.0),
            ],
            save_applied_params=True,
            seed=137,
        )

    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    expected = make_pipeline()(image=image)
    traced = make_pipeline().run_with_trace(image=image)

    np.testing.assert_array_equal(traced.data["image"], expected["image"])
    assert traced.data["applied_transforms"] == expected["applied_transforms"]


def test_trace_paths_cover_nested_compose_and_random_order() -> None:
    pipeline = A.Compose(
        [
            A.Compose(
                [A.RandomOrder([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)], n=2, p=1.0)],
                p=1.0,
            ),
        ],
        seed=137,
    )

    traced = pipeline.run_with_trace(image=np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3))

    leaf_records = [record for record in traced.records if record.node_kind == "leaf"]
    assert {record.node_path for record in leaf_records} == {(0, 0, 0), (0, 0, 1)}
    assert all(record.status == "applied" for record in leaf_records)


def test_trace_paths_and_output_survive_portable_serialization() -> None:
    pipeline = A.Compose(
        [
            A.OneOf([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)], p=1.0),
            A.SomeOf([A.RandomRotate90(p=1.0)], n=2, replace=True, p=1.0),
            A.SelectiveChannelTransform([A.InvertImg(p=1.0)], channels=[1], p=1.0),
        ],
        seed=137,
    )
    restored = A.from_dict(A.to_dict(pipeline))
    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)

    original_trace = pipeline.run_with_trace(image=image)
    restored_trace = restored.run_with_trace(image=image)

    np.testing.assert_array_equal(restored_trace.data["image"], original_trace.data["image"])
    assert [
        (record.node_path, record.occurrence_index, record.node_kind, record.status)
        for record in restored_trace.records
    ] == [
        (record.node_path, record.occurrence_index, record.node_kind, record.status)
        for record in original_trace.records
    ]


def test_trace_snapshot_observes_bbox_filtering_at_the_leaf_boundary() -> None:
    pipeline = A.Compose(
        [A.Crop(x_min=0, y_min=0, x_max=2, y_max=2, p=1.0)],
        bbox_params=A.BboxParams("pascal_voc"),
        seed=137,
    )

    traced = pipeline.run_with_trace(
        image=np.zeros((5, 5, 3), dtype=np.uint8),
        bboxes=np.array([[3.0, 3.0, 4.0, 4.0]], dtype=np.float32),
        options=A.TraceOptions(snapshot_targets=("bboxes",)),
    )

    leaf_record = next(record for record in traced.records if record.node_kind == "leaf")
    assert leaf_record.snapshot["bboxes"].shape == (0, 4)
    assert traced.data["bboxes"].shape == (0, 4)


def test_timed_trace_preserves_output_and_reports_leaf_duration() -> None:
    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    expected = A.Compose([A.HorizontalFlip(p=1.0)], seed=137)(image=image)
    traced = A.Compose([A.HorizontalFlip(p=1.0)], seed=137).run_with_trace(
        image=image,
        options=A.TraceOptions(include_timing=True),
    )

    np.testing.assert_array_equal(traced.data["image"], expected["image"])
    leaf_record = next(record for record in traced.records if record.node_kind == "leaf")
    assert leaf_record.elapsed_ns is not None
    assert leaf_record.elapsed_ns >= 0


def test_observer_only_trace_emits_records_without_retaining_them() -> None:
    observed = []
    pipeline = A.Compose([A.HorizontalFlip(p=1.0)], seed=137)

    traced = pipeline.run_with_trace(
        image=np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
        options=A.TraceOptions(observer=observed.append, collect_records=False),
    )

    assert traced.records == ()
    assert [(record.node_path, record.node_kind) for record in observed] == [((0,), "leaf"), ((), "composition")]


def test_trace_preserves_instance_binding_output_and_snapshots() -> None:
    def make_pipeline() -> A.Compose:
        return A.Compose(
            [A.HorizontalFlip(p=1.0)],
            bbox_params=A.BboxParams("pascal_voc"),
            instance_binding=("masks", "bboxes"),
            seed=137,
        )

    image = np.zeros((6, 8, 3), dtype=np.uint8)
    first_mask = np.zeros((6, 8), dtype=np.uint8)
    first_mask[:, :3] = 1
    second_mask = np.zeros((6, 8), dtype=np.uint8)
    second_mask[:, 4:] = 1
    instances = [
        {"mask": first_mask, "bbox": np.array([0.0, 0.0, 3.0, 6.0], dtype=np.float32)},
        {"mask": second_mask, "bbox": np.array([4.0, 0.0, 8.0, 6.0], dtype=np.float32)},
    ]

    expected = make_pipeline()(image=image, instances=copy.deepcopy(instances))
    traced = make_pipeline().run_with_trace(
        image=image,
        instances=copy.deepcopy(instances),
        options=A.TraceOptions(snapshot_targets=("masks", "bboxes")),
    )

    assert len(traced.data["instances"]) == len(expected["instances"])
    for actual_instance, expected_instance in zip(traced.data["instances"], expected["instances"], strict=True):
        np.testing.assert_array_equal(actual_instance["mask"], expected_instance["mask"])
        np.testing.assert_array_equal(actual_instance["bbox"], expected_instance["bbox"])

    leaf_record = next(record for record in traced.records if record.node_kind == "leaf")
    assert leaf_record.snapshot["masks"].shape[0] == 2
    assert leaf_record.snapshot["bboxes"].shape[0] == 2


def test_trace_forces_nested_one_of_selected_by_one_or_other() -> None:
    def make_pipeline() -> A.Compose:
        return A.Compose(
            [
                A.OneOrOther(
                    A.OneOf([A.HorizontalFlip(p=1.0)], p=0.0),
                    A.NoOp(p=1.0),
                    p=1.0,
                ),
            ],
            seed=137,
        )

    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    expected = make_pipeline()(image=image)
    traced = make_pipeline().run_with_trace(image=image)

    np.testing.assert_array_equal(traced.data["image"], expected["image"])


def test_trace_runs_nested_compose_preprocess() -> None:
    pipeline = A.Compose(
        [A.Compose([A.NoOp(p=1.0)], is_check_shapes=True, p=1.0)],
        is_check_shapes=False,
        seed=137,
    )
    data = {
        "image": np.zeros((3, 5, 3), dtype=np.uint8),
        "mask": np.zeros((2, 5), dtype=np.uint8),
    }

    with pytest.raises(ValueError, match="Height and Width"):
        pipeline(**data)

    with pytest.raises(ValueError, match="Height and Width"):
        pipeline.run_with_trace(**data)


def test_trace_reuses_the_root_prepare_and_finalize_boundary_for_nested_compose() -> None:
    nested = A.Compose([A.NoOp(p=1.0)], seed=137)
    pipeline = A.Compose([nested], seed=137)
    image = np.zeros((3, 5, 3), dtype=np.uint8)

    with mock.patch.object(nested, "preprocess", wraps=nested.preprocess) as preprocess:
        with mock.patch.object(nested, "postprocess", wraps=nested.postprocess) as postprocess:
            traced = pipeline.run_with_trace(image=image)

    np.testing.assert_array_equal(traced.data["image"], image)
    preprocess.assert_not_called()
    postprocess.assert_not_called()


def test_replay_trace_marks_skipped_some_of_as_skipped_replay() -> None:
    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    original = A.ReplayCompose(
        [A.SomeOf([A.HorizontalFlip(p=1.0)], n=1, p=0.0)],
        seed=137,
    ).run_with_trace(image=image)

    replayed = A.ReplayCompose.replay_with_trace(original.data["replay"], image=image)

    np.testing.assert_array_equal(replayed.data["image"], original.data["image"])
    assert [(record.node_path, record.status) for record in replayed.records] == [
        ((0,), "skipped_replay"),
        ((0, 0), "skipped_replay"),
        ((), "applied"),
    ]


def test_trace_keeps_selective_channel_post_transform_replacement() -> None:
    class ReplacingPostTransformCompose(A.Compose):
        def check_data_post_transform(self, data: dict[str, object]) -> dict[str, object]:
            return {**data, "post_transform_marker": "preserved"}

    pipeline = ReplacingPostTransformCompose(
        [A.SelectiveChannelTransform([A.InvertImg(p=1.0)], channels=(1,), p=1.0)],
        seed=137,
    )

    traced = pipeline.run_with_trace(image=np.arange(12, dtype=np.uint8).reshape(2, 2, 3))

    assert traced.data["post_transform_marker"] == "preserved"


def test_trace_reconstructs_selective_snapshots_through_nested_compositions() -> None:
    def make_pipeline() -> A.Compose:
        return A.Compose(
            [
                A.SelectiveChannelTransform(
                    [A.Compose([A.InvertImg(p=1.0)], p=1.0)],
                    channels=(1,),
                    p=1.0,
                ),
            ],
            seed=137,
        )

    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    expected = make_pipeline()(image=image)
    traced = make_pipeline().run_with_trace(image=image, options=A.TraceOptions(snapshot_targets=("image",)))

    np.testing.assert_array_equal(traced.data["image"], expected["image"])
    leaf_record = next(record for record in traced.records if record.node_kind == "leaf")
    assert leaf_record.node_path == (0, 0, 0)
    np.testing.assert_array_equal(leaf_record.snapshot["image"], expected["image"])


def test_replay_trace_marks_skipped_sequential_as_skipped_replay() -> None:
    image = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    original = A.ReplayCompose(
        [A.Sequential([A.HorizontalFlip(p=1.0)], p=0.0)],
        seed=137,
    ).run_with_trace(image=image)

    replayed = A.ReplayCompose.replay_with_trace(original.data["replay"], image=image)

    np.testing.assert_array_equal(replayed.data["image"], original.data["image"])
    assert [(record.node_path, record.status) for record in replayed.records] == [
        ((0,), "skipped_replay"),
        ((0, 0), "skipped_replay"),
        ((), "applied"),
    ]


def _callback_output(root: A.Compose, mode: int, **inputs: Any) -> dict[str, Any]:
    if mode % 2:
        return root.run_with_trace(**inputs).data
    return root(**inputs)


def _assert_stream(owner: Any, stream: random.Random, seed: int) -> None:
    assert owner.py_random.getstate() == stream.getstate()
    assert owner.random_generator.bit_generator.state == np.random.default_rng(seed).bit_generator.state


@pytest.mark.parametrize("mode", range(5))
def test_lambda_callback_external_flip_continuation(mode: int) -> None:
    """AX #1315. An observation must not redirect a public call's probability draw."""
    image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    helper = A.HorizontalFlip(p=0.25)
    peer = A.HorizontalFlip(p=0.25)
    helper.set_random_seed(271)
    peer.set_random_seed(271)
    oracle = random.Random(271)

    def apply_flip(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return helper(image=value)["image"]

    saved = mode in (2, 3)
    root = A.Compose([A.Lambda(image=apply_flip, p=1)], seed=137, save_applied_params=saved)
    control = A.Compose([A.Lambda(p=1)], seed=137, save_applied_params=saved)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    for index in range(8):
        traced = mode in (1, 3) or (mode == 4 and index == 0)
        if traced:
            result = root.run_with_trace(image=image.copy())
            reference = control.run_with_trace(image=image.copy())
            assert [r.node_path for r in result.records] == [(0,), ()]
            assert _trace_record_values(result.records) == _trace_record_values(reference.records)
            data, ref = result.data, reference.data
        else:
            data, ref = root(image=image.copy()), control(image=image.copy())
        if index == 0:
            assert data["image"][0, :, 0].tolist() == [0, 1, 2]
        expected = image[:, ::-1] if oracle.random() < 0.25 else image
        np.testing.assert_array_equal(data["image"], expected)
        np.testing.assert_array_equal(data["image"], peer(image=image.copy())["image"])
        assert ("applied_transforms" in data) == saved
        assert data.get("applied_transforms") == ref.get("applied_transforms")
        _assert_stream(helper, oracle, 271)
        _assert_stream(root, random.Random(137), 137)
    expected = image[:, ::-1] if oracle.random() < 0.25 else image
    np.testing.assert_array_equal(helper(image=image)["image"], expected)
    np.testing.assert_array_equal(peer(image=image)["image"], expected)
    _assert_stream(helper, oracle, 271)
    assert random.getstate() == python_state
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch_state, torch.get_rng_state())


@pytest.mark.parametrize("name", [None, "passthrough"])
def test_lambda_callback_saved_config(name: str | None) -> None:
    """Saving a Lambda records its constructor values and keeps the callback private."""

    def passthrough(image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return image

    leaf = A.Lambda(image=passthrough, name=name, p=1)
    root = A.Compose([leaf], seed=137, save_applied_params=True)
    result = root.run_with_trace(image=np.zeros((2, 3, 1), dtype=np.uint8))
    expected = {"p": 1.0, "name": name}
    assert result.data["applied_transforms"] == [("Lambda", expected)]
    assert result.records[0].params == expected
    assert leaf.get_applied_config() == expected
    result.data["applied_transforms"][0][1]["name"] = "changed"
    assert result.records[0].params == expected
    assert leaf.get_applied_config() == expected


@pytest.mark.parametrize("kind", ["direct", "default", "skipped"])
def test_lambda_callback_snapshot(kind: str) -> None:
    image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    helper = A.HorizontalFlip(p=0.25)
    helper.set_random_seed(271)

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return helper(image=value)["image"]

    leaf = A.Lambda(image=None if kind == "default" else callback, p=int(kind != "skipped"))
    result = A.Compose([leaf], seed=137).run_with_trace(
        image=image, options=A.TraceOptions(snapshot_targets=("image",))
    )
    expected = random.Random(271)
    if kind == "direct":
        expected.random()
    _assert_stream(helper, expected, 271)
    leaf_record, root_record = result.records
    assert leaf_record.node_path == (0,) and root_record.node_path == ()
    assert root_record.snapshot is None
    if kind == "skipped":
        assert leaf_record.snapshot is None
    else:
        assert leaf_record.snapshot is not None
        snapshot = leaf_record.snapshot["image"]
        np.testing.assert_array_equal(snapshot, result.data["image"])
        assert not np.shares_memory(snapshot, result.data["image"])


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("target", ["image", "alias", "hw", "tensor", "mask", "bboxes", "keypoints"])
def test_lambda_callback_target_order_and_ownership(mode: int, target: str) -> None:
    helper = A.HorizontalFlip(p=0.25)
    helper.set_random_seed(271)
    ramp = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    image = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)
    inputs: dict[str, Any] = {"image": image}
    options: dict[str, Any] = {}
    slot = target if target in {"mask", "bboxes", "keypoints"} else "image"
    if target == "alias":
        options["additional_targets"] = {"other": "image"}
        inputs["other"] = 255 - image
    elif target == "hw":
        inputs["image"] = image[:, :, 0].copy()
    elif target == "tensor":
        inputs["image"] = torch.from_numpy(image.transpose(2, 0, 1).copy())
    elif target == "mask":
        inputs["mask"] = image[:, :, :1].copy() % 2
    elif target == "bboxes":
        inputs["bboxes"] = np.array([[0.1, 0.1, 0.4, 0.5]], np.float32)
        options["bbox_params"] = A.BboxParams(coord_format="albumentations")
    elif target == "keypoints":
        inputs["keypoints"] = np.array([[2, 3]], np.float32)
        options["keypoint_params"] = A.KeypointParams(coord_format="xy")

    records: list[Any] = []
    reference: list[Any] = []
    decisions: list[np.ndarray] = []

    def observe(value: np.ndarray, **params: Any) -> np.ndarray:
        assert isinstance(value, np.ndarray)
        reference.append((value.copy(), params.copy()))
        return value

    def callback(value: np.ndarray, **params: Any) -> np.ndarray:
        assert isinstance(value, np.ndarray)
        records.append((value.copy(), params.copy()))
        decisions.append(helper(image=ramp)["image"])
        return value

    def build(fn: Any) -> A.Compose:
        return A.Compose([A.Lambda(**{slot: fn}, p=1)], seed=137, save_applied_params=mode >= 2, **options)

    root, peer = build(callback), build(observe)
    original = copy.deepcopy(inputs)
    for _ in range(2):
        out = _callback_output(root, mode, **inputs)
        ref = _callback_output(peer, mode, **inputs)
        assert_contract_values_equal(out, ref)
        assert_contract_values_equal(inputs, original)
        assert_contract_values_equal(records, reference)
    assert len(records) == (4 if target == "alias" else 2)
    oracle = random.Random(271)
    for value in decisions:
        np.testing.assert_array_equal(value, ramp[:, ::-1] if oracle.random() < 0.25 else ramp)
    _assert_stream(helper, oracle, 271)
    _assert_stream(root, random.Random(137), 137)


def _point_policy(mapped: bool = True) -> A.KeypointParams:
    mapping = {"HorizontalFlip": {"keypoint_labels": {"left": "right", "right": "left"}}}
    return A.KeypointParams(
        coord_format="xy", label_fields=["keypoint_labels"], label_mapping=mapping if mapped else {}
    )


def _annotation_case(kind: str, count: int) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, list[Any]]:
    if kind == "bboxes":
        xy = [(0.2 + (i % 20) / 100, 0.3 + (i // 20) / 200) for i in range(count)]
        boxes = np.asarray([[x, y, x + 0.2, y + 0.2, 25] for x, y in xy], np.float32).reshape(-1, 5)
        expected = np.asarray([[0.8 - x, y, 1 - x, y + 0.2, -25] for x, y in xy], np.float32).reshape(-1, 5)
        labels = list(range(137, 137 + count))
        params = A.BboxParams(coord_format="albumentations", bbox_type="obb", label_fields=["box_labels"])
        return {"bboxes": boxes, "box_labels": labels}, {"bbox_params": params}, expected, labels.copy()

    pairs = [(i % 20, i // 20) for i in range((count + 1) // 2)]
    points = [[20 + a, 25 + b] if left else [75 - a, 30 + b] for a, b in pairs for left in (True, False)]
    output = [[24 + a, 30 + b] if left else [79 - a, 25 + b] for a, b in pairs for left in (True, False)]
    names = ["left", "right"] * (count // 2) if count != 1 else ["left"]
    if count == 1:
        output = [[79, 25]]
    source = {"keypoints": np.asarray(points[:count], np.float32).reshape(-1, 2), "keypoint_labels": names}
    return (
        source,
        {"keypoint_params": _point_policy()},
        np.asarray(output, np.float32).reshape(-1, 2),
        (["right"] if count == 1 else names.copy()),
    )


def _encoded_callback(
    image: np.ndarray,
    helper: A.BasicTransform | A.Sequential,
    route: str,
    target: str,
    calls: list[int],
    nested_visits: list[tuple[int, ...]],
) -> Callable[..., np.ndarray]:
    def callback(rows: np.ndarray, **kwargs: Any) -> np.ndarray:
        invocation = get_current_invocation()
        processor = invocation.get_processor(target) if invocation is not None else None
        mappings = copy.deepcopy(getattr(processor, "encoded_label_mappings", None))
        results: list[np.ndarray] = []

        def apply(actual: np.ndarray, **params: Any) -> np.ndarray:
            if target == "bboxes":
                assert params["bbox_type"] == "obb"
            elif target == "image":
                assert "bbox_type" not in params
            assert params["shape"] == image.shape
            calls.append(len(rows))
            inputs = {} if target == "image" else {target: rows}
            result = helper(image=actual, **inputs)
            np.testing.assert_array_equal(result["image"], image[:, ::-1])
            results.append(rows if target == "image" else result[target])
            assert len(results[-1]) == len(rows)
            return actual

        if route.startswith("inner"):

            def inner(value: np.ndarray, **params: Any) -> np.ndarray:
                nested_visits.append(value.shape)
                return apply(value, **params)

            node = A.Lambda(image=inner, p=1)
            middle = A.Sequential([node], p=1) if route == "inner_sequence" else node
            middle(image=image)
        else:
            apply(image, **kwargs)
        assert get_current_invocation() is invocation
        if invocation is not None:
            assert invocation.get_processor(target) is processor
            assert getattr(processor, "encoded_label_mappings", None) == mappings
        assert len(results) == 1
        return results[0]

    return callback


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("route", ["leaf", "sequence", "inner", "inner_sequence"])
@pytest.mark.parametrize(
    ("target", "count"),
    [
        ("image", 0),
        ("bboxes", 0),
        ("bboxes", 1),
        ("bboxes", 1000),
        ("keypoints", 0),
        ("keypoints", 1),
        ("keypoints", 2),
        ("keypoints", 1000),
    ],
)
def test_lambda_callback_encoded_rows_counts_and_labels(mode: int, route: str, target: str, count: int) -> None:
    image = np.arange(30000, dtype=np.uint8).reshape(100, 100, 3)
    sample, options, expected, names = (
        ({}, {}, image.copy(), []) if target == "image" else _annotation_case(target, count)
    )
    sample["image"] = image
    original = copy.deepcopy(sample)
    flip = A.HorizontalFlip(p=1)
    helper = A.Sequential([flip], p=1) if route == "sequence" else flip
    helper.set_random_seed(271)
    calls: list[int] = []
    nested_visits: list[tuple[int, ...]] = []

    callback = _encoded_callback(image, helper, route, target, calls, nested_visits)

    def build(fn: Any) -> A.Compose:
        return A.Compose([A.Lambda(**{target: fn}, p=1)], seed=137, save_applied_params=mode >= 2, **options)

    def reference(rows: np.ndarray, **kwargs: Any) -> np.ndarray:
        if not count:
            return rows
        reflected = rows.copy()
        if target == "bboxes":
            reflected[:, :5] = expected
        elif count != 1:
            reflected[:, :2] = expected
        return reflected

    root = build(callback)
    data = _callback_output(root, mode, **sample)
    assert calls == [count if target != "image" else len(image)]
    assert nested_visits == ([image.shape] if route.startswith("inner") else [])
    np.testing.assert_array_equal(data["image"], original["image"])
    assert_contract_values_equal(sample, original)
    np.testing.assert_allclose(data[target], expected, atol=1e-6 if target == "bboxes" else 0, rtol=0)
    assert data[target].dtype == expected.dtype
    if target != "image":
        ref = A.Compose([A.HorizontalFlip(p=1)], seed=137, **options)(**sample)
        np.testing.assert_allclose(data[target], ref[target], atol=1e-6, rtol=0)
        field = "box_labels" if target == "bboxes" else "keypoint_labels"
        assert data[field] == ref[field] == names
    assert data.get("applied_transforms") == _callback_output(build(reference), mode, **sample).get(
        "applied_transforms"
    )
    _assert_stream(helper, random.Random(271), 271)
    _assert_stream(root, random.Random(137), 137)


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("kind", ["copy", "hbb", "alias", "unmapped", "frame"])
def test_lambda_callback_encoded_rows_policy(mode: int, kind: str) -> None:
    image = np.arange(30000, dtype=np.uint8).reshape(100, 100, 3)
    flip = A.HorizontalFlip(p=1)
    fields = ["bboxes", "other_boxes"] if kind == "alias" else ["bboxes"]
    visits: list[str] = []
    if kind == "alias":
        flip.add_targets({"other_boxes": "bboxes"})

    def transform(rows: np.ndarray, **params: Any) -> np.ndarray:
        target = "keypoints" if kind in ("frame", "unmapped") else fields[len(visits)]
        visits.append(target)
        return flip(image=image, **{target: rows.copy()})[target]

    def execute(**options: Any) -> A.Compose:
        leaf = A.Lambda(keypoints=transform, p=1) if kind in ("frame", "unmapped") else A.Lambda(bboxes=transform, p=1)
        return A.Compose([leaf], seed=137, save_applied_params=mode >= 2, **options)

    if kind == "frame":
        image = np.arange(96, dtype=np.uint8).reshape(8, 12, 1)
        root = execute(keypoint_params=_point_policy(), frame_binding=["images", "frame_annotations"])
        frames = [
            {"keypoints": np.array([pt], np.float32), "keypoint_labels": [name]}
            for pt, name in [([1, 2], "left"), ([5, 6], "right")]
        ]
        result = _callback_output(root, mode, images=np.stack([image, image]), frame_annotations=frames)
        first, second = result["frame_annotations"]
        np.testing.assert_array_equal(first["keypoints"], [[10, 2]])
        np.testing.assert_array_equal(second["keypoints"], [[6, 6]])
        assert first["keypoint_labels"] == ["right"] and second["keypoint_labels"] == ["left"]
    elif kind == "unmapped":
        root = execute(keypoint_params=_point_policy(False))
        result = _callback_output(
            root,
            mode,
            image=image,
            keypoints=np.array([[20, 25], [75, 30]], np.float32),
            keypoint_labels=["left", "right"],
        )
        np.testing.assert_array_equal(result["keypoints"], [[79, 25], [24, 30]])
        assert result["keypoint_labels"] == ["left", "right"]
    else:
        params = A.BboxParams(
            coord_format="albumentations",
            bbox_type="hbb" if kind == "hbb" else "obb",
            label_fields=None if kind == "alias" else ["box_labels"],
        )
        root = execute(bbox_params=params, additional_targets={"other_boxes": "bboxes"} if kind == "alias" else {})
        box = np.array([[0.2, 0.3, 0.4, 0.5, 25]], np.float32)
        inputs = (
            {"other_boxes": np.array([[0.1, 0.2, 0.3, 0.4, 15]], np.float32)}
            if kind == "alias"
            else {"box_labels": [137]}
        )
        result = _callback_output(root, mode, image=image, bboxes=box[:, :4] if kind == "hbb" else box, **inputs)
        expected = [[0.6, 0.3, 0.8, 0.5]] if kind == "hbb" else [[0.6, 0.3, 0.8, 0.5, -25]]
        np.testing.assert_allclose(result["bboxes"], expected, atol=1e-6)
        if kind == "alias":
            np.testing.assert_allclose(result["other_boxes"], [[0.7, 0.2, 0.9, 0.4, -15]], atol=1e-6)
        else:
            assert result["box_labels"] == [137]


def _read_applied(leaf: A.BasicTransform) -> tuple[tuple[int, ...], float] | None:
    params, config = leaf.get_applied_params(), leaf.get_applied_config()
    assert params == leaf.params and config == leaf.applied_config
    if not params:
        assert not config
        return None
    return params["params"]["shape"], config["p"]


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("hw", [False, True])
@pytest.mark.parametrize("probability", [0, 0.25, 1])
def test_lambda_callback_readback(mode: int, hw: bool, probability: float) -> None:
    flip = A.HorizontalFlip(p=probability)
    flip.set_random_seed(271)
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    public = image[..., 0] if hw else image
    reads = []

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        if not probability:
            flip(image=value, force_apply=True)
            assert _read_applied(flip) == (image.shape, 0)
        result = flip(image=value)
        reads.append(_read_applied(flip))
        return result["image"] if reads[-1] else value

    oracle = random.Random(271)
    root = A.Compose([A.Lambda(image=callback, p=1)], seed=137, save_applied_params=mode >= 2)
    for _ in range(8):
        applied = probability == 1 or (probability > 0 and oracle.random() < probability)
        result = _callback_output(root, mode, image=public)
        assert reads[-1] == ((image.shape, probability) if applied else None)
        np.testing.assert_array_equal(result["image"], public[:, ::-1] if applied else public)
        if mode:
            assert _read_applied(flip) == reads[-1]
        _assert_stream(flip, oracle, 271)


class _FailingCallbackFlip(A.HorizontalFlip):
    fail = False

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        if self.fail:
            raise ArithmeticError("callback target")
        return super().apply(img, **params)


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("failure", ["validation", "handler"])
def test_lambda_callback_readback_validation_and_failure(mode: int, failure: str) -> None:
    image = np.arange(35, dtype=np.float32).reshape(5, 7, 1)
    small = np.arange(6, dtype=np.float32).reshape(2, 3, 1)
    helper = _FailingCallbackFlip(p=1)
    helper.set_random_seed(271)
    configured = A.NoOp(p=1)
    other = A.NoOp(p=1)
    reads = []

    def callback(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        before = configured.get_applied_params()
        flipped = helper(image=value)["image"]
        first = _read_applied(helper)
        if failure == "validation":
            with pytest.raises(TypeError, match="float16 or float32"):
                helper(image=value, gradient=np.zeros((5, 7, 2), dtype=np.float64))
        else:
            helper.fail = True
            with pytest.raises(ArithmeticError, match="callback target"):
                helper(image=small)
            helper.fail = False
        caught = _read_applied(helper)
        result = flipped if caught else value
        helper(image=small)
        reads.append((first, caught, _read_applied(helper)))
        assert configured.get_applied_params() == before
        other(image=value)
        assert _read_applied(helper) is None
        assert other.get_applied_params()
        return result

    root = A.Compose([configured, A.Lambda(image=callback, p=1)], seed=137, save_applied_params=mode >= 2)
    result = _callback_output(root, mode, image=image)
    assert reads == [((image.shape, 1), (image.shape, 1), (small.shape, 1))]
    np.testing.assert_array_equal(result["image"], image[:, ::-1])
    _assert_stream(helper, random.Random(271), 271)
    _assert_stream(root, random.Random(137), 137)


def _nested_lambdas(
    route: str,
    probability: float,
    flip: A.HorizontalFlip,
    small: np.ndarray,
    descent: list[Any],
    failure: ArithmeticError | None,
) -> tuple[A.Lambda, A.Lambda]:
    def body(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        descent.append(_read_applied(flip))
        flip(image=small)
        if failure is not None:
            raise failure
        return value

    inner = A.Lambda(image=body, p=probability)
    inner.set_random_seed(137)

    def again(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return inner(image=value)["image"]

    nested = A.Lambda(image=again, p=probability) if route in ("double", "full_twice") else inner
    nested.set_random_seed(137)

    return inner, nested


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("route", ["fast", "forced", "double", "full", "full_twice"])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("prior", [False, True])
def test_lambda_callback_readback_nested_following(mode: int, route: str, fail: bool, prior: bool) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    small = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    flip = A.HorizontalFlip(p=1)
    flip.set_random_seed(271)
    sentinel = ArithmeticError("nested")
    full = route.startswith("full")
    probability = 0.5 if full else 0.25 if route == "forced" else 1
    descent, after, observers = [], [], []

    inner, nested = _nested_lambdas(route, probability, flip, small, descent, sentinel if fail else None)

    def observe() -> tuple[Any, Any]:
        return _read_applied(flip), _read_applied(nested)

    def first(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        if prior:
            flip(image=value)
        if fail:
            with pytest.raises(ArithmeticError) as error:
                nested(image=value, force_apply=route == "forced")
            assert error.value is sentinel
        else:
            nested(image=value, force_apply=route == "forced")
        after.append(observe())
        return value

    def second(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        after.append(observe())
        return value[:, ::-1].copy() if after[-1][0] == (small.shape, 1) else value

    def observer(record: A.TraceRecord) -> None:
        if record.node_path:
            observers.append(observe())

    root = A.Compose([A.Lambda(image=first, p=1), A.Lambda(image=second, p=1)], seed=137, save_applied_params=mode >= 2)
    if mode % 2:
        trace = root.run_with_trace(image=image, options=A.TraceOptions(observer=observer))
        assert [r.node_path for r in trace.records] == [(0,), (1,), ()]
        result = trace.data
    else:
        result = root(image=image)
    direct = (small.shape, 1) if fail != full else None
    own = None if fail else (image.shape, probability)
    assert descent == [(image.shape, 1) if prior and not full else None]
    assert after == [(direct, own)] * 2
    np.testing.assert_array_equal(result["image"], image[:, ::-1] if direct else image)
    retained = ((image.shape, 1) if prior else None) if full and fail else (small.shape, 1)
    if mode % 2:
        assert observers == [(retained, own)] * 2
    assert observe() == (retained if mode else direct, own)
    oracle = random.Random(137)
    if full:
        oracle.random()
    for node in (inner, nested):
        _assert_stream(node, oracle, 137)
    _assert_stream(root, random.Random(137), 137)
    _assert_stream(flip, random.Random(271), 271)


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("ending", ["read", "skip", "replace", "retry"])
def test_lambda_callback_readback_nested_precedence(mode: int, ending: str) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    small = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    flip = A.HorizontalFlip(p=0 if ending == "skip" else 1)
    other = A.NoOp(p=1)
    reads = []

    def inner(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        reads.append(_read_applied(flip))
        if ending == "read":
            return value[:, ::-1].copy() if reads[-1] else value
        flip(image=small)
        if ending == "retry" and len(reads) == 1:
            raise ArithmeticError("retry")
        return value

    nested = A.Lambda(image=inner, p=0.5 if ending in ("skip", "replace") else 1)
    nested.set_random_seed(137)

    def first(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        flip(image=value, force_apply=True)
        try:
            result = nested(image=value)["image"]
        except ArithmeticError:
            assert _read_applied(flip) == (small.shape, 1)
            nested(image=value)
            result = value[:, ::-1].copy()
        if ending == "replace":
            other(image=value)
        return result

    def second(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        assert _read_applied(flip) is None
        return value

    root = A.Compose([A.Lambda(image=first, p=1), A.Lambda(image=second, p=1)], seed=137, save_applied_params=mode >= 2)
    out = _callback_output(root, mode, image=image)
    if mode and ending in ("skip", "replace"):
        assert _read_applied(flip) == (None if ending == "skip" else (small.shape, 1))
    if ending in ("read", "retry"):
        assert reads == ([(image.shape, 1)] if ending == "read" else [(image.shape, 1), (small.shape, 1)])
        np.testing.assert_array_equal(out["image"], image[:, ::-1])
    else:
        np.testing.assert_array_equal(out["image"], image)


class _ObserverProbe:
    def __init__(self, action: str, saved: bool, image: np.ndarray) -> None:
        self.action = action
        self.image = image
        self.small = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
        self.flip = A.HorizontalFlip(p=1)
        self.independent = A.Compose([A.NoOp(p=1)], seed=313)
        self.publisher = A.Compose([self.flip], seed=313, save_applied_params=True)
        self.flip.set_random_seed(271)
        self.marker = ContextVar("observer_marker", default=0)
        self.sentinel = ArithmeticError("observer")
        self.cleared = action in {"inside", "inside_reject", "replace"}
        self.reads: list[Any] = []
        self.paths: list[tuple[int, ...]] = []
        self.tokens: list[Token[int]] = []
        self.first_leaf = A.Lambda(image=self.first, p=1)
        self.second_leaf = A.Lambda(image=self.second, p=1)
        self.root = A.Compose([self.first_leaf, self.second_leaf], seed=137, save_applied_params=saved)

    def reject(self) -> None:
        with pytest.raises(ValueError, match=r"^Unknown trace snapshot targets: missing$"):
            self.independent.run_with_trace(image=self.small, options=A.TraceOptions(snapshot_targets=("missing",)))

    def first(self, value: np.ndarray, **kwargs: Any) -> np.ndarray:
        self.flip(image=value)
        assert _read_applied(self.flip) == (self.image.shape, 1)
        if self.action == "inside_reject":
            self.reject()
        elif self.cleared:
            self.independent(image=self.small)
        return value

    def second(self, value: np.ndarray, **kwargs: Any) -> np.ndarray:
        self.reads.append((_read_applied(self.flip), self.marker.get()))
        return value[:, ::-1].copy() if self.reads[-1][0] else value

    def observer(self, record: A.TraceRecord) -> None:
        self.paths.append(record.node_path)
        if record.node_path != (0,):
            return
        self.tokens.append(self.marker.set(313))
        owner = get_current_invocation()
        before = self.first_leaf.get_applied_params()
        assert before and owner is not None and _read_applied(self.flip) == (self.image.shape, 1)
        if self.action == "reject":
            self.reject()
        elif self.action == "trace":
            nested_paths = []

            def observe_nested(event: A.TraceRecord) -> None:
                nested_paths.append(event.node_path)

            self.independent.run_with_trace(image=self.small, options=A.TraceOptions(observer=observe_nested))
            assert nested_paths == [(0,), ()]
        elif self.action == "replace":
            self.publisher(image=self.small)
        elif self.action != "read":
            self.independent(image=self.small)
        assert get_current_invocation() is owner
        assert self.first_leaf.get_applied_params() == before
        assert _read_applied(self.flip) == (self.image.shape, 1)
        if self.action == "error":
            raise self.sentinel


@pytest.mark.parametrize("action", ["read", "call", "reject", "trace", "inside", "inside_reject", "replace", "error"])
@pytest.mark.parametrize("collect", [True, False])
@pytest.mark.parametrize("saved", [False, True])
def test_lambda_callback_readback_observer_between_callbacks(action: str, collect: bool, saved: bool) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    probe = _ObserverProbe(action, saved, image)
    root = probe.root
    options = A.TraceOptions(observer=probe.observer, collect_records=collect)
    expected = image if probe.cleared else image[:, ::-1]
    try:
        if action == "error":
            with pytest.raises(ArithmeticError) as caught:
                root.run_with_trace(image=image, options=options)
            assert caught.value is probe.sentinel and not probe.reads
            assert get_current_invocation() is None
            assert not probe.flip.params and not probe.first_leaf.params
        else:
            result = root.run_with_trace(image=image, options=options)
            assert probe.paths == [(0,), (1,), ()]
            assert [record.node_path for record in result.records] == (probe.paths if collect else [])
            assert probe.marker.get() == 313
            assert probe.reads == [(None if probe.cleared else (image.shape, 1), 313)]
            assert _read_applied(probe.flip) == (image.shape, 1)
            assert probe.first_leaf.params and probe.second_leaf.params
            np.testing.assert_array_equal(result.data["image"], expected)
        no_observer = root.run_with_trace(image=image)
        np.testing.assert_array_equal(no_observer.data["image"], expected)
        ordinary = root(image=image)
        np.testing.assert_array_equal(ordinary["image"], expected)
        assert ordinary.get("applied_transforms") == no_observer.data.get("applied_transforms")
        np.testing.assert_array_equal(probe.flip(image=image)["image"], image[:, ::-1])
        _assert_stream(root, random.Random(137), 137)
        _assert_stream(probe.independent, random.Random(313), 313)
        _assert_stream(probe.flip, random.Random(271), 271)
        np.testing.assert_array_equal(image.ravel(), np.arange(35))
    finally:
        for token in reversed(probe.tokens):
            probe.marker.reset(token)


class _RecordingCallback:
    def __init__(self, route: str, small: np.ndarray) -> None:
        self.route = route
        self.small = small
        self.flip = A.HorizontalFlip(p=1)
        self.helper = A.Sequential([self.flip], p=1) if route == "container" else self.flip
        self.records: dict[int, list[dict[str, Any]]] = {}
        self.snapshots: list[tuple[Any, Any]] = []
        self.private: list[dict[str, Any]] = []

    def check_policy(self) -> None:
        assert (self.flip.deterministic, self.flip.save_key, self.flip.replay_mode) == (
            self.route != "external",
            "replay",
            False,
        )

    def callback(self, value: np.ndarray, **kwargs: Any) -> np.ndarray:
        owner = get_current_invocation()
        assert owner is not None
        before = None if owner.replay_params is None else {k: copy.deepcopy(v) for k, v in owner.replay_params.items()}
        if self.route == "flat":
            self.check_policy()
            with pytest.raises(KeyError) as caught:
                self.flip(image=value)
            assert caught.value.args == ("replay",)
            self.check_policy()
        sample = self.small if self.route in ("small", "flat") else value
        out = self.helper(image=sample, **({"replay": self.records} if self.route == "flat" else {}))["image"]
        self.check_policy()
        if self.route != "container":
            assert _read_applied(self.flip) == (sample.shape, 1)
        if self.route == "flat":
            self.private.append(copy.deepcopy(self.flip.get_applied_params()))
        self.snapshots.append((before, owner.replay_params.copy() if owner.replay_params is not None else None))
        np.testing.assert_array_equal(out, sample[:, ::-1])
        return value if sample is self.small else out


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("route", ["same", "small", "container", "flat", "external"])
def test_lambda_callback_recording_shared_flip(mode: int, route: str) -> None:
    image = np.arange(35, dtype=np.uint8).reshape(5, 7, 1)
    small = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    probe = _RecordingCallback(route, small)

    def control(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        return value if route in ("small", "flat") else value[:, ::-1].copy()

    def build(leaf: A.HorizontalFlip, fn: Callable[..., np.ndarray]) -> A.ReplayCompose:
        named = A.Lambda(image=fn, p=1, name="flip_again")
        nodes = [named] if route == "external" else [leaf if route == "flat" else A.Sequential([leaf], p=1), named]
        return A.ReplayCompose(nodes, seed=137, save_applied_params=mode >= 2)

    root = build(probe.flip, probe.callback)
    probe.check_policy()
    probe.helper.set_random_seed(271)
    if mode % 2:
        trace = root.run_with_trace(image=image)
        expected = (
            [(0,), ()] if route == "external" else [(0,), (1,), ()] if route == "flat" else [(0, 0), (0,), (1,), ()]
        )
        assert [r.node_path for r in trace.records] == expected
        data = trace.data
    else:
        data = root(image=image)
    probe.check_policy()
    np.testing.assert_array_equal(data["image"], image[:, ::-1] if route in ("small", "flat", "external") else image)
    tree = data["replay"]["transforms"]
    assert len(tree) == (1 if route == "external" else 2)
    assert all(node["applied"] for node in tree)
    assert tree[-1]["__name__"] == "flip_again"
    if route == "flat":
        assert len(probe.private) == 1 and probe.private[0]["params"]["shape"] == small.shape
        assert probe.records == {id(probe.flip): probe.private}
        assert tree[0]["params"]["params"]["shape"] == image.shape
        probe.records[id(probe.flip)][0]["params"]["shape"] = ()
        assert tree[0]["params"]["params"]["shape"] == image.shape
    elif route != "external":
        assert len(tree[0]["transforms"]) == 1 and "visits" not in tree[0]
        assert tree[0]["transforms"][0]["applied"]
        assert tree[0]["transforms"][0]["params"]["params"]["shape"] == image.shape
        before, after = probe.snapshots[0]
        assert before is not None and before == after
        if mode:
            assert _read_applied(probe.flip) == (image.shape, 1)
    _assert_stream(root, random.Random(137), 137)
    _assert_stream(probe.helper, random.Random(271), 271)
    reference = _callback_output(build(A.HorizontalFlip(p=1), control), mode, image=image)
    assert_contract_values_equal(data["replay"], reference["replay"])
    assert ("applied_transforms" in data) == (mode >= 2)
    assert_contract_values_equal(data.get("applied_transforms"), reference.get("applied_transforms"))


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("target", ["bboxes", "keypoints"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_lambda_callback_encoded_rows_nested_retry(mode: int, target: str, wrapped: bool) -> None:
    image = np.arange(30000, dtype=np.uint8).reshape(100, 100, 3)
    sample, options, _, _ = _annotation_case(target, 1 if target == "bboxes" else 2)
    original = copy.deepcopy(sample)
    flip = A.HorizontalFlip(p=1)
    flip.set_random_seed(271)
    seen = []
    intermediaries = []

    def hbb(rows: np.ndarray, **params: Any) -> np.ndarray:
        assert params["bbox_type"] == "hbb"
        return rows

    independent = A.Compose(
        [A.Lambda(bboxes=hbb, p=1)],
        seed=313,
        bbox_params=A.BboxParams(coord_format="albumentations", label_fields=["names"]),
    )

    def callback(rows: np.ndarray, **kwargs: Any) -> np.ndarray:
        parent = get_current_invocation()
        assert parent is not None
        processor = parent.get_processor(target)
        results = []

        def inner(value: np.ndarray, **params: Any) -> np.ndarray:
            if target == "bboxes":
                assert params["bbox_type"] == "obb"
            results.append(flip(image=value, **{target: rows})[target])
            seen.append(len(rows))
            if len(seen) == 1:
                raise ArithmeticError("after rows")
            return value

        leaf = A.Lambda(image=inner, p=1)
        middle = A.Sequential([leaf], p=1) if wrapped else leaf
        middle.set_random_seed(271)
        with pytest.raises(ArithmeticError, match="after rows"):
            middle(image=image)
        results.clear()
        assert get_current_invocation() is parent and parent.get_processor(target) is processor
        np.testing.assert_array_equal(flip(image=image)["image"], image[:, ::-1])
        boxes = np.array([[0.2, 0.3, 0.4, 0.5]], np.float32)
        control = independent(image=image, bboxes=boxes, names=[911])
        np.testing.assert_allclose(control["bboxes"], boxes, atol=1e-6)
        assert control["names"] == [911]
        middle(image=image)
        assert get_current_invocation() is parent and parent.get_processor(target) is processor
        assert len(results) == 1
        intermediaries.append(middle)
        return results[0]

    root = A.Compose(
        [A.Lambda(**{target: callback}, p=1), A.HorizontalFlip(p=1)], seed=137, save_applied_params=mode >= 2, **options
    )
    result = _callback_output(root, mode, image=image, **sample)
    assert seen == [len(original[target])] * 2
    np.testing.assert_allclose(result[target], original[target], atol=1e-6)
    field = "box_labels" if target == "bboxes" else "keypoint_labels"
    assert result[field] == original[field]
    (middle,) = intermediaries
    _assert_stream(middle, random.Random(271), 271)
    _assert_stream(flip, random.Random(271), 271)
