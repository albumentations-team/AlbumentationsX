"""ReplayCompose root decisions, selector flags (#857) and JSON transport (#857, #892)."""

import json
import random
import warnings
from typing import Any

import numpy as np
import pytest

import albumentations as A
from albumentations.core.serialization import decode_replay_value, encode_replay_value


def _image() -> np.ndarray:
    return np.random.default_rng(137).integers(0, 256, (48, 64, 3), np.uint8)


def _through_json(record: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(A.ReplayCompose.to_json_ready(record)))


def _box_sample() -> dict[str, Any]:
    return {
        "image": np.zeros((8, 8, 3), np.uint8),
        "bboxes": np.array([[0, 0, 1, 1], [0, 0, 3, 3]], np.float32),
        "labels": [1, 2],
    }


def _check_root_decision(result: dict[str, Any], *, applied: bool, min_area: int) -> None:
    # Only an executed root filters the area-one box, even when every leaf skipped.
    expected = _box_sample()
    if applied and min_area == 4:
        expected["bboxes"] = expected["bboxes"][1:]
        expected["labels"] = [2]
    saved = result["replay"]
    assert saved["applied"] is applied
    for record in (saved, _through_json(saved)):
        sample = _box_sample()
        replayed = A.ReplayCompose.replay(record, **sample)
        traced = A.ReplayCompose.replay_with_trace(record, **_box_sample())
        root = [event.status for event in traced.records if event.node_path == ()]
        assert root == ["applied" if applied else "skipped_probability"]
        if not applied:
            assert replayed["bboxes"] is sample["bboxes"]
            assert replayed["labels"] is sample["labels"]
        for output in (result, replayed, traced.data):
            np.testing.assert_array_equal(output["bboxes"], expected["bboxes"])
            assert output["labels"] == expected["labels"]
            assert output["replay"] == saved


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("min_area", [0, 4])
@pytest.mark.parametrize("trace", [False, True])
def test_replay_distinguishes_skipped_and_forced_roots(nested: bool, min_area: int, trace: bool) -> None:
    leaf = A.HorizontalFlip(p=0)
    pipeline = A.ReplayCompose(
        [A.Sequential([leaf], p=1) if nested else leaf],
        bbox_params=A.BboxParams("pascal_voc", min_area=min_area, label_fields=["labels"]),
        p=0,
        seed=137,
    )
    for force in (False, True):
        if trace:
            result = pipeline.run_with_trace(force_apply=force, **_box_sample()).data
        else:
            result = pipeline(force_apply=force, **_box_sample())
        _check_root_decision(result, applied=force, min_area=min_area)


@pytest.mark.filterwarnings("error::UserWarning")
def test_replay_preserves_each_sampled_root_decision() -> None:
    pipeline = A.ReplayCompose(
        [A.HorizontalFlip(p=0)],
        bbox_params=A.BboxParams("pascal_voc", min_area=4, label_fields=["labels"]),
        p=0.5,
        seed=137,
    )
    draws = random.Random(137)
    results = [pipeline(**_box_sample()) for _ in range(32)]
    for result in results:
        _check_root_decision(result, applied=draws.random() < 0.5, min_area=4)


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("empty", [False, True])
def test_replay_root_without_processors_respects_early_skip_and_forcing(empty: bool) -> None:
    pipeline = A.ReplayCompose([] if empty else [A.HorizontalFlip(p=1)], p=0, save_key="saved")
    image = _image()
    for force in (False, True):
        result = pipeline(image=image.copy(), force_apply=force)
        assert result["saved"]["applied"] is force
        traced = A.ReplayCompose.replay_with_trace(_through_json(result["saved"]), image=image.copy())
        expected = image[:, ::-1] if force and not empty else image
        np.testing.assert_array_equal(traced.data["image"], expected)
        assert traced.data["saved"]["applied"] is force
        assert [event.status for event in traced.records if event.node_path == ()] == [
            "applied" if force else "skipped_probability"
        ]


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("probability", "seed", "force", "applied"), [(0.5, 1, False, True), (0.5, 0, False, False), (0, 0, True, True)]
)
def test_replay_root_decision_survives_custom_postprocess(
    trace: bool, nested: bool, probability: float, seed: int, force: bool, applied: bool
) -> None:
    class CustomReplay(A.ReplayCompose):
        def postprocess(self, data: dict[str, Any]) -> dict[str, Any]:
            return data

    flip = A.HorizontalFlip(p=1)
    pipeline = CustomReplay([A.Compose([flip]) if nested else flip], p=probability)
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    expected = image[:, ::-1] if applied else image
    sample: dict[str, Any] = {"image": image.copy(), "force_apply": force, "invocation_seed": seed}
    result = pipeline.run_with_trace(**sample).data if trace else pipeline(**sample)
    np.testing.assert_array_equal(result["image"], expected)
    assert result["replay"]["applied"] is applied
    for record in (result["replay"], _through_json(result["replay"])):
        replayed = A.ReplayCompose.replay(record, image=image.copy())
        traced = A.ReplayCompose.replay_with_trace(record, image=image.copy())
        np.testing.assert_array_equal(replayed["image"], expected)
        np.testing.assert_array_equal(traced.data["image"], expected)
        assert [event.status for event in traced.records if event.node_path == ()] == [
            "applied" if applied else "skipped_probability"
        ]


@pytest.mark.parametrize("strict", [False, True])
def test_replay_skipped_root_still_validates_annotations(strict: bool) -> None:
    def pipeline() -> A.ReplayCompose:
        return A.ReplayCompose(
            [A.HorizontalFlip(p=0)],
            bbox_params=A.BboxParams("pascal_voc", label_fields=["labels"]),
            p=0.5,
            seed=137,
            strict=strict,
        )

    recorder = pipeline()
    invalid = {**_box_sample(), "labels": [1]}
    with pytest.raises(ValueError, match="lengths of bboxes and labels"):
        recorder(**invalid)
    reference = pipeline()
    for _ in range(32):
        saved = recorder(**_box_sample())["replay"]
        assert saved == reference(**_box_sample())["replay"]
        if not saved["applied"]:
            break
    assert not saved["applied"]
    for replay in (A.ReplayCompose.replay, A.ReplayCompose.replay_with_trace):
        with pytest.raises(ValueError, match="lengths of bboxes and labels"):
            replay(saved, **invalid)


@pytest.mark.parametrize(
    ("probability", "applied", "ambiguous"),
    [(0, False, True), (0.5, False, True), (1, False, False), (0.5, True, False)],
)
def test_replay_warns_only_for_ambiguous_legacy_roots(probability: float, applied: bool, ambiguous: bool) -> None:
    legacy = {
        "__class_fullname__": "ReplayCompose",
        "p": probability,
        "applied": applied,
        "params": None,
        "bbox_params": {"coord_format": "pascal_voc", "min_area": 4, "label_fields": ["labels"]},
        "transforms": [{"__class_fullname__": "HorizontalFlip", "p": 0, "applied": False, "params": None}],
    }
    for record in (legacy, _through_json(legacy)):
        for replay in (A.ReplayCompose.replay, A.ReplayCompose.replay_with_trace):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                result = replay(record, **_box_sample())
            assert len(caught) == (1 if ambiguous else 0)
            if ambiguous:
                assert caught[0].category is UserWarning
                assert "root" in str(caught[0].message)
                assert "filter" in str(caught[0].message)
            output = result.data if isinstance(result, A.TraceResult) else result
            assert output["labels"] == [2]
            np.testing.assert_array_equal(output["bboxes"], [[0, 0, 3, 3]])
            assert output["replay"] == legacy


@pytest.mark.parametrize("change", [{"applied": True}, {"params": {"root_skipped": 1}}, {"p": 1}])
def test_replay_rejects_inconsistent_skipped_root(change: dict[str, Any]) -> None:
    record = A.ReplayCompose([A.NoOp(p=1)], p=0)(image=_image())["replay"]
    with pytest.raises(ValueError, match="root_skipped"):
        A.ReplayCompose.replay({**record, **change}, image=_image())


def _applied_tree(record: dict[str, Any]) -> list[Any]:
    return [
        (child["applied"], _applied_tree(child)) if "transforms" in child else child["applied"]
        for child in record["transforms"]
    ]


@pytest.mark.parametrize(
    "selector",
    [
        A.OneOf([A.HorizontalFlip(p=1), A.VerticalFlip(p=1)], p=1),
        A.OneOrOther(A.HorizontalFlip(p=1), A.VerticalFlip(p=1)),
        A.SomeOf([A.HorizontalFlip(p=1), A.VerticalFlip(p=1)], n=1, p=1),
        A.RandomOrder([A.HorizontalFlip(p=1), A.VerticalFlip(p=1)], n=1, p=1),
    ],
    ids=lambda selector: type(selector).__name__,
)
def test_replay_record_marks_the_child_a_selector_ran(selector: A.BaseCompose) -> None:
    pipeline = A.ReplayCompose([selector], seed=137)
    image = _image()

    for _ in range(4):
        result = pipeline(image=image)
        record = result["replay"]["transforms"][0]
        ran = {visit["index"] for visit in record["params"]["visits"]}
        assert [child["applied"] for child in record["transforms"]] == [index in ran for index in range(2)]
        for form in (result["replay"], _through_json(result["replay"])):
            np.testing.assert_array_equal(A.ReplayCompose.replay(form, image=image)["image"], result["image"])


def test_replay_record_marks_nested_children_that_ran() -> None:
    pipeline = A.ReplayCompose(
        [
            A.OneOf(
                [
                    A.Sequential([A.HorizontalFlip(p=1), A.VerticalFlip(p=0)], p=1),
                    A.OneOf([A.Transpose(p=1)], p=0),
                ],
                p=1,
            ),
            A.SomeOf([A.OneOf([A.Rotate(p=1)], p=1)], n=2, replace=True, p=1),
        ],
        seed=137,
    )
    image = _image()

    result = pipeline(image=image)

    assert _applied_tree(result["replay"]) == [
        (True, [(True, [True, False]), (False, [False])]),
        (True, [(True, [True])]),
    ]
    replayed = A.ReplayCompose.replay(_through_json(result["replay"]), image=image)
    np.testing.assert_array_equal(replayed["image"], result["image"])


@pytest.mark.parametrize(
    "value",
    [
        np.arange(6, dtype=np.float32).reshape(2, 3),
        np.asfortranarray(np.arange(6, dtype=">i2").reshape(2, 3)),
        np.zeros((0, 4), np.float64),
        np.zeros((2, 3), "V0"),
        np.array([True, False]),
        np.array([np.nan, np.inf], np.float16),
        np.int64(2**62 + 1),
        np.float32(0.1),
        np.str_("r90"),
        (1, [(2.5,), ()]),
        b"\x00left",
        [1, [2.5, None], []],
        {(0, 0, 4, 4): {"mask": np.ones((2, 2), np.uint8)}, 3: "three"},
        {"__replay_type__": "ndarray"},
    ],
    ids=repr,
)
def test_replay_values_survive_json(value: Any) -> None:
    restored = decode_replay_value(json.loads(json.dumps(encode_replay_value(value))))

    assert type(restored) is type(value)
    np.testing.assert_equal(restored, value)
    if isinstance(value, (np.ndarray, np.generic)):
        assert restored.dtype == value.dtype


def test_replay_record_holds_plain_values_and_to_json_ready_leaves_it_unchanged() -> None:
    record = A.ReplayCompose([A.Affine(rotate=(30, 30), p=1)], seed=137)(image=_image())["replay"]
    matrix = record["transforms"][0]["params"]["params"]["matrix"]

    ready = A.ReplayCompose.to_json_ready(record)

    assert isinstance(matrix, np.ndarray)
    assert record["transforms"][0]["params"]["params"]["matrix"] is matrix
    assert ready["transforms"][0]["params"]["params"]["matrix"]["shape"] == [3, 3]
    assert A.ReplayCompose.to_json_ready(ready) == ready


def test_replay_of_a_json_ready_record_returns_the_plain_record() -> None:
    image = _image()
    result = A.ReplayCompose([A.GaussNoise(p=1)], seed=137)(image=image)
    ready = _through_json(result["replay"])

    replayed = A.ReplayCompose.replay(ready, image=image)
    traced = A.ReplayCompose.replay_with_trace(ready, image=image)

    np.testing.assert_array_equal(replayed["image"], result["image"])
    np.testing.assert_array_equal(traced.data["image"], result["image"])
    np.testing.assert_equal(replayed["replay"], result["replay"])
    np.testing.assert_equal(traced.data["replay"], result["replay"])


def test_replay_accepts_a_record_with_unmarked_selector_children() -> None:
    pipeline = A.ReplayCompose([A.OneOf([A.Affine(rotate=(10, 30), p=1)], p=1)], seed=137)
    image = _image()
    result = pipeline(image=image)
    result["replay"]["transforms"][0]["transforms"][0]["applied"] = False

    np.testing.assert_array_equal(A.ReplayCompose.replay(result["replay"], image=image)["image"], result["image"])


def test_replay_record_encodes_numpy_constructor_values_and_label_metadata() -> None:
    pipeline = A.ReplayCompose(
        [A.Affine(rotate=(30, 30), fill=np.uint8(7), p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    data = {"image": _image(), "bboxes": np.array([[1, 1, 30, 30]], np.float32), "labels": ["cat"]}
    result = pipeline(**data)

    replayed = A.ReplayCompose.replay(_through_json(result["replay"]), **data)

    np.testing.assert_array_equal(replayed["image"], result["image"])
    assert replayed["labels"] == result["labels"]


@pytest.mark.parametrize(
    ("mapping", "labels"),
    [
        ({"left": 7, 1: (2, 3)}, ["left", 1]),
        ({"left": ("eye", 1)}, ["left", "nose"]),
        ({(0, "a"): "b"}, [(0, "a"), "c"]),
        ({"__albumentations_escaped_mapping_key____albumentations_escaped_mapping_key__x": "y"}, None),
        ({np.int64(3): np.int64(4)}, [np.int64(3), np.int64(4)]),
        ({b"left": b"right"}, [b"left", b"nose"]),
    ],
    ids=[
        "tuple-destination",
        "tuple-destination-string-keys",
        "tuple-key",
        "escape-prefix-key",
        "numpy-labels",
        "bytes-labels",
    ],
)
def test_replay_keeps_label_mapping_labels_through_json(mapping: dict[Any, Any], labels: list[Any] | None) -> None:
    labels = [next(iter(mapping)), "other"] if labels is None else labels
    pipeline = A.ReplayCompose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy",
            label_fields=["labels"],
            label_mapping={"HorizontalFlip": {"labels": mapping}},
        ),
    )
    data = {
        "image": np.zeros((9, 9, 3), np.uint8),
        "keypoints": np.array([[1, 1], [7, 1]], np.float32),
        "labels": labels,
    }
    recorded = pipeline(**data)

    replayed = A.ReplayCompose.replay(_through_json(recorded["replay"]), **data)

    assert recorded["labels"] != labels
    assert replayed["labels"] == recorded["labels"]


@pytest.mark.parametrize("primary", [(0, 1), "cat"], ids=["tuple", "string"])
def test_replay_keeps_tuple_donor_labels_through_json(primary: Any) -> None:
    pipeline = A.ReplayCompose(
        [A.CopyAndPaste(p=1)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["labels"]),
        seed=137,
    )
    donor = {"image": np.full((20, 20, 3), 9, np.uint8), "mask": np.ones((20, 20), np.uint8)}
    data = {
        "image": np.zeros((60, 60, 3), np.uint8),
        "bboxes": np.array([[1, 1, 5, 5]], np.float32),
        "labels": [primary],
        "copy_paste_metadata": [{**donor, "bbox_labels": {"labels": (2, 3)}}],
    }
    result = pipeline(**data)

    replayed = A.ReplayCompose.replay(_through_json(result["replay"]), **data)

    assert replayed["labels"] == result["labels"] == [primary, (2, 3)]
