"""Tests for keypoint label swapping functionality."""

import warnings

import numpy as np
import pytest

import albumentations as A
from albumentations.core.type_definitions import Targets


class TestKeypointLabelSwapping:
    """Test keypoint label swapping functionality."""

    @pytest.mark.parametrize(
        "transform_class,expected_swaps",
        [
            (A.HorizontalFlip, {"left_eye": "right_eye", "right_eye": "left_eye"}),
            (A.VerticalFlip, {"top_lip": "bottom_lip", "bottom_lip": "top_lip"}),
            (A.Transpose, {"left_eye": "right_eye", "right_eye": "left_eye"}),
        ],
    )
    def test_basic_label_mapping_string_labels(self, transform_class, expected_swaps):
        """Test basic label mapping with string labels."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)
        labels = list(expected_swaps.keys())

        transform = A.Compose(
            [
                transform_class(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping={
                    transform_class.__name__: {
                        "keypoint_labels": expected_swaps,
                    },
                },
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        # Names are mapped and rows trade places, so the labels read the same by row index
        assert result["keypoint_labels"] == labels
        assert not np.array_equal(result["keypoints"], keypoints)

    @pytest.mark.parametrize(
        "transform_class,expected_swaps",
        [
            (A.HorizontalFlip, {0: 1, 1: 0}),  # left_eye <-> right_eye
            (A.VerticalFlip, {0: 1, 1: 0}),  # top_lip <-> bottom_lip
            (A.Transpose, {0: 1, 1: 0}),  # left_eye <-> right_eye
        ],
    )
    def test_basic_label_mapping_integer_labels(self, transform_class, expected_swaps):
        """Test basic label mapping with integer labels."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)
        labels = list(expected_swaps.keys())

        transform = A.Compose(
            [
                transform_class(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping={
                    transform_class.__name__: {
                        "keypoint_labels": expected_swaps,
                    },
                },
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        assert result["keypoint_labels"] == labels
        np.testing.assert_array_equal(
            result["keypoints"],
            A.Compose([transform_class(p=1.0)], keypoint_params=A.KeypointParams(coord_format="xy"))(
                image=np.ones((100, 100, 3), dtype=np.uint8),
                keypoints=keypoints,
            )["keypoints"][::-1],
        )

    def test_no_label_mapping_preserves_labels(self):
        """Test that labels are preserved when no mapping is defined."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)
        labels = ["left_eye", "right_eye"]

        transform = A.Compose(
            [
                A.HorizontalFlip(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                # No label_mapping defined
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        # Labels should remain unchanged
        assert result["keypoint_labels"] == labels

    def test_partial_label_mapping(self):
        """Test that only mapped labels are swapped, others remain unchanged."""
        keypoints = np.array([[50, 25], [75, 30], [60, 35]], dtype=np.float32)
        labels = ["left_eye", "right_eye", "nose"]

        transform = A.Compose(
            [
                A.HorizontalFlip(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping={
                    "HorizontalFlip": {
                        "keypoint_labels": {
                            "left_eye": "right_eye",
                            "right_eye": "left_eye",
                            # 'nose' not mapped, should remain unchanged
                        },
                    },
                },
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        assert result["keypoint_labels"] == labels
        np.testing.assert_array_equal(result["keypoints"], [[24, 30], [49, 25], [39, 35]])

    def test_multiple_label_fields(self):
        """Test handling multiple label fields with selective mapping."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)
        labels1 = ["left_eye", "right_eye"]
        labels2 = ["visible", "visible"]

        transform = A.Compose(
            [
                A.HorizontalFlip(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels", "visibility"],
                label_mapping={
                    "HorizontalFlip": {
                        "keypoint_labels": {
                            "left_eye": "right_eye",
                            "right_eye": "left_eye",
                        },
                        # 'visibility' field not included - won't be transformed
                    },
                },
            ),
        )

        result = transform(
            image=np.ones((100, 100, 3), dtype=np.uint8),
            keypoints=keypoints,
            keypoint_labels=labels1,
            visibility=labels2,
        )

        assert result["keypoint_labels"] == labels1
        assert result["visibility"] == labels2  # 'visibility' is not mapped
        np.testing.assert_array_equal(result["keypoints"], [[24, 30], [49, 25]])

    def test_empty_keypoints_and_labels(self):
        """Test handling empty keypoints and labels."""
        keypoints = np.array([], dtype=np.float32).reshape(0, 2)
        labels = []

        transform = A.Compose(
            [
                A.HorizontalFlip(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping={
                    "HorizontalFlip": {
                        "keypoint_labels": {"left_eye": "right_eye"},
                    },
                },
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        assert result["keypoints"].shape == (0, 2)
        assert result["keypoint_labels"] == []

    def test_no_label_fields_no_error(self):
        """Test that transforms work normally when no label fields are specified."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)

        transform = A.Compose(
            [
                A.HorizontalFlip(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                # No label_fields specified
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints)

        # Should work without error
        assert result["keypoints"].shape == (2, 2)

    def test_double_horizontal_flip_returns_original_labels(self):
        """Test that applying horizontal flip twice returns original labels."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)
        labels = ["left_eye", "right_eye"]

        transform = A.Compose(
            [
                A.HorizontalFlip(p=1.0),
                A.HorizontalFlip(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping={
                    "HorizontalFlip": {
                        "keypoint_labels": {
                            "left_eye": "right_eye",
                            "right_eye": "left_eye",
                        },
                    },
                },
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        # Labels should return to original after double flip
        assert result["keypoint_labels"] == labels
        # Keypoints should also return to original (approximately)
        np.testing.assert_allclose(result["keypoints"], keypoints, atol=1e-6)

    def test_transform_without_label_mapping_support(self):
        """Test that transforms without label mapping support don't affect labels."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)
        labels = ["left_eye", "right_eye"]

        transform = A.Compose(
            [
                A.Rotate(angle_range=(-45, 45), p=1.0),  # Rotation shouldn't affect semantic labels
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping={
                    "Rotate": {
                        "keypoint_labels": {"left_eye": "right_eye"},  # This mapping should be ignored
                    },
                },
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        # Labels should remain unchanged for non-parity-changing transforms
        assert result["keypoint_labels"] == labels

    @pytest.mark.parametrize(
        "transform_class",
        [
            A.HorizontalFlip,
            A.VerticalFlip,
            A.Transpose,
        ],
    )
    def test_parity_changing_transforms_support_label_swapping(self, transform_class):
        """Test that all parity-changing transforms support label swapping."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)
        labels = ["left_eye", "right_eye"]

        # This should not raise an error
        transform = A.Compose(
            [
                transform_class(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping={
                    transform_class.__name__: {
                        "keypoint_labels": {"left_eye": "right_eye", "right_eye": "left_eye"},
                    },
                },
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        assert result["keypoint_labels"] == labels

    @pytest.mark.parametrize(
        "group_element,expected_transform",
        [
            ("h", "HorizontalFlip"),
            ("v", "VerticalFlip"),
            ("t", "Transpose"),
            ("hvt", "Transpose"),
            ("e", None),  # Identity - no swapping
            ("r90", None),  # Rotation - no swapping
            ("r180", None),  # Rotation - no swapping
            ("r270", None),  # Rotation - no swapping
        ],
    )
    def test_d4_label_mapping(self, group_element, expected_transform):
        """Test D4 transform label mapping for different group elements."""
        keypoints = np.array([[50, 25]], dtype=np.float32)
        labels = ["left_eye"]

        transform = A.Compose(
            [
                A.D4(p=1.0, group_element=group_element),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping={
                    "HorizontalFlip": {
                        "keypoint_labels": {"left_eye": "right_eye"},
                    },
                    "VerticalFlip": {
                        "keypoint_labels": {"left_eye": "top_eye"},
                    },
                    "Transpose": {
                        "keypoint_labels": {"left_eye": "transposed_eye"},
                    },
                },
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        if expected_transform == "HorizontalFlip":
            expected_labels = ["right_eye"]
        elif expected_transform == "VerticalFlip":
            expected_labels = ["top_eye"]
        elif expected_transform == "Transpose":
            expected_labels = ["transposed_eye"]
        else:
            # No swapping for identity and rotations
            expected_labels = ["left_eye"]

        assert result["keypoint_labels"] == expected_labels

    def test_user_defined_mapping_example(self):
        """Test example of user-defined mapping for their specific use case."""
        # User has their own keypoint format
        keypoints = np.array([[50, 25], [75, 30], [60, 35], [45, 40]], dtype=np.float32)
        labels = ["L_eye", "R_eye", "nose_tip", "L_ear"]  # User's custom labels

        # User defines their own mapping
        user_mapping = {
            "HorizontalFlip": {
                "keypoint_labels": {
                    "L_eye": "R_eye",
                    "R_eye": "L_eye",
                    "L_ear": "R_ear",
                    "R_ear": "L_ear",  # Add reverse mapping
                    "nose_tip": "nose_tip",  # unchanged
                },
            },
        }

        transform = A.Compose(
            [
                A.HorizontalFlip(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels"],
                label_mapping=user_mapping,
            ),
        )

        result = transform(image=np.ones((100, 100, 3), dtype=np.uint8), keypoints=keypoints, keypoint_labels=labels)

        expected_labels = ["L_eye", "R_eye", "nose_tip", "R_ear"]  # the eyes trade rows; the lone ear is renamed
        assert result["keypoint_labels"] == expected_labels

    def test_multiple_label_fields_selective_mapping(self):
        """Test that only specified label fields get mapped."""
        keypoints = np.array([[50, 25], [75, 30]], dtype=np.float32)
        labels1 = [0, 1]  # keypoint_labels
        labels2 = [2, 3]  # keypoint_types
        labels3 = ["visible", "visible"]  # visibility

        transform = A.Compose(
            [
                A.HorizontalFlip(p=1.0),
            ],
            keypoint_params=A.KeypointParams(
                coord_format="xy",
                label_fields=["keypoint_labels", "keypoint_types", "visibility"],
                label_mapping={
                    "HorizontalFlip": {
                        "keypoint_labels": {0: 1, 1: 0},  # Swap labels 0<->1
                        "keypoint_types": {2: 3, 3: 2},  # Swap types 2<->3
                        # 'visibility' not included - won't be transformed
                    },
                },
            ),
        )

        result = transform(
            image=np.ones((100, 100, 3), dtype=np.uint8),
            keypoints=keypoints,
            keypoint_labels=labels1,
            keypoint_types=labels2,
            visibility=labels3,
        )

        assert result["keypoint_labels"] == labels1
        assert result["keypoint_types"] == labels2
        assert result["visibility"] == labels3
        np.testing.assert_array_equal(result["keypoints"], [[24, 30], [49, 25]])


def test_label_fields_without_label_mapping_keep_labels_without_warning() -> None:
    """label_mapping is optional: label_fields alone keep labels aligned with keypoints."""
    keypoints = np.array([[10, 20], [80, 40]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        transform = A.Compose(
            [A.Crop(x_min=0, y_min=0, x_max=50, y_max=50, p=1.0)],
            keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["kp_kind"]),
            seed=137,
        )
        result = transform(image=np.zeros((100, 100, 3), dtype=np.uint8), keypoints=keypoints, kp_kind=["center", "tl"])

    np.testing.assert_allclose(result["keypoints"], [[10, 20]])
    assert result["kp_kind"] == ["center"]


@pytest.mark.parametrize(
    ("labels", "mapping", "expected_labels", "expected_rows"),
    [
        pytest.param(["l", "l", "r"], {"l": "r", "r": "l"}, ["l", "r", "r"], [2, 1, 0], id="extra-from"),
        pytest.param(["l", "r", "r"], {"l": "r", "r": "l"}, ["l", "r", "l"], [1, 0, 2], id="extra-to"),
        pytest.param(["r", "n", "l", "l"], {"l": "r", "r": "l"}, ["r", "n", "l", "r"], [2, 1, 0, 3], id="mixed"),
        pytest.param(["l", "r", "r"], {"l": "r"}, ["r", "r", "r"], [0, 1, 2], id="one-way"),
    ],
)
def test_unequal_swap_label_counts_rename_unpaired_rows_in_place(
    labels: list[str],
    mapping: dict[str, str],
    expected_labels: list[str],
    expected_rows: list[int],
) -> None:
    keypoints = np.array([[10 + 10 * row, 5] for row in range(len(labels))], dtype=np.float32)
    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=["names"],
            label_mapping={"HorizontalFlip": {"names": mapping}},
        ),
        seed=137,
    )

    result = transform(image=np.zeros((20, 100, 3), dtype=np.uint8), keypoints=keypoints, names=labels)

    assert result["names"] == expected_labels
    np.testing.assert_array_equal(result["keypoints"][:, 0], 99 - keypoints[expected_rows, 0])


def test_label_mapping_matches_decimal_labels_in_float32() -> None:
    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=["scores"],
            label_mapping={"HorizontalFlip": {"scores": {0.1: 0.2, 0.2: 0.1}}},
        ),
        seed=137,
    )

    result = transform(
        image=np.zeros((20, 100, 3), dtype=np.uint8),
        keypoints=np.array([[10, 5], [20, 5], [30, 5]], dtype=np.float32),
        scores=[0.1, 0.1, 0.2],
    )

    np.testing.assert_allclose(result["scores"], [0.1, 0.2, 0.2])
    np.testing.assert_array_equal(result["keypoints"][:, 0], [69, 79, 89])


def test_label_mapping_does_not_truncate_float_labels() -> None:
    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=["scores"],
            label_mapping={"HorizontalFlip": {"scores": {0: 1, 1: 0}}},
        ),
        seed=137,
    )

    result = transform(
        image=np.zeros((20, 100, 3), dtype=np.uint8),
        keypoints=np.array([[10, 5]], dtype=np.float32),
        scores=[0.5],
    )

    assert result["scores"] == [0.5]


def _flip_with_mapping(
    mapping: dict[str, dict[str, str]],
    **labels: list[str],
) -> tuple[list[float], dict[str, list[str]]]:
    """Flip points placed at x = 10, 20, ...; return the input row each output point came from and the labels."""
    keypoints = np.array([[10 + 10 * row, 5] for row in range(len(next(iter(labels.values()))))], dtype=np.float32)
    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=list(labels),
            label_mapping={"HorizontalFlip": mapping},
        ),
        seed=137,
    )

    result = transform(image=np.zeros((20, 100, 3), dtype=np.uint8), keypoints=keypoints, **labels)

    source_rows = ((99 - result["keypoints"][:, 0]) / 10 - 1).tolist()
    return source_rows, {name: result[name] for name in labels}


SIDES = {"left": "right", "right": "left"}
LEVELS = {"upper": "lower", "lower": "upper"}


def test_paired_points_change_names_and_rows() -> None:
    source_rows, labels = _flip_with_mapping({"names": SIDES}, names=["left", "right"])

    assert source_rows == [1, 0]
    assert labels == {"names": ["left", "right"]}


def test_unmapped_label_fields_travel_with_their_point() -> None:
    source_rows, labels = _flip_with_mapping({"names": SIDES}, names=["left", "right"], quality=["good", "bad"])

    assert source_rows == [1, 0]
    assert labels == {"names": ["left", "right"], "quality": ["bad", "good"]}


@pytest.mark.parametrize(
    ("names", "levels", "expected_rows", "expected_names", "expected_levels"),
    [
        pytest.param(
            ["left", "right", "left", "right"],
            ["upper", "upper", "lower", "lower"],
            [3, 2, 1, 0],
            ["left", "right", "left", "right"],
            ["upper", "upper", "lower", "lower"],
            id="pairs-by-all-fields",
        ),
        pytest.param(
            ["left", "right"],
            ["upper", "upper"],
            [0, 1],
            ["right", "left"],
            ["lower", "lower"],
            id="no-point-has-both-mapped-names",
        ),
    ],
)
def test_every_mapped_label_field_is_applied(
    names: list[str],
    levels: list[str],
    expected_rows: list[int],
    expected_names: list[str],
    expected_levels: list[str],
) -> None:
    source_rows, labels = _flip_with_mapping({"names": SIDES, "levels": LEVELS}, names=names, levels=levels)

    assert source_rows == expected_rows
    assert labels == {"names": expected_names, "levels": expected_levels}


@pytest.mark.parametrize(
    ("names", "expected_rows", "expected_names"),
    [
        pytest.param(["a", "b", "c"], [2, 0, 1], ["a", "b", "c"], id="balanced"),
        pytest.param(["a", "b"], [0, 1], ["b", "c"], id="open"),
        pytest.param(["a", "a", "b", "c"], [3, 1, 0, 2], ["a", "b", "b", "c"], id="extra"),
    ],
)
def test_three_way_label_rotation_moves_only_complete_sets(
    names: list[str],
    expected_rows: list[int],
    expected_names: list[str],
) -> None:
    source_rows, labels = _flip_with_mapping({"names": {"a": "b", "b": "c", "c": "a"}}, names=names)

    assert source_rows == expected_rows
    assert labels == {"names": expected_names}


def test_label_mapping_contract_on_random_samples() -> None:
    """Every point is renamed in both fields, and balanced samples keep both label sequences by row index."""
    rng = np.random.default_rng(137)
    transform = A.Compose(
        [A.HorizontalFlip(p=1.0)],
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=["names", "levels", "point_id"],
            label_mapping={"HorizontalFlip": {"names": SIDES, "levels": LEVELS}},
        ),
        seed=137,
    )
    image = np.zeros((20, 100, 3), dtype=np.uint8)
    balanced_samples = 0
    for _ in range(300):
        count = int(rng.integers(1, 9))
        names = rng.choice(["left", "right", "nose"], count).tolist()
        levels = rng.choice(["upper", "lower"], count).tolist()
        keypoints = np.stack([np.arange(count), np.full(count, 5)], axis=1).astype(np.float32)

        result = transform(image=image, keypoints=keypoints, names=names, levels=levels, point_id=list(range(count)))

        sources = [int(row) for row in result["point_id"]]
        assert sorted(sources) == list(range(count))
        np.testing.assert_array_equal(result["keypoints"][:, 0], 99 - keypoints[sources, 0])
        assert result["names"] == [SIDES.get(names[row], names[row]) for row in sources]
        assert result["levels"] == [LEVELS[levels[row]] for row in sources]
        mapped = [(SIDES.get(name, name), LEVELS[level]) for name, level in zip(names, levels, strict=True)]
        if sorted(mapped) == sorted(zip(names, levels, strict=True)):
            balanced_samples += 1
            assert (result["names"], result["levels"]) == (names, levels)
    assert balanced_samples > 10


def _compose_with_alias_targets(aliases: list[str], transform: A.BasicTransform, **compose_kwargs) -> A.Compose:
    return A.Compose(
        [transform],
        keypoint_params=A.KeypointParams(
            coord_format="xy",
            label_fields=["names"],
            label_mapping={"HorizontalFlip": {"names": SIDES}},
        ),
        additional_targets=dict.fromkeys(aliases, "keypoints"),
        **compose_kwargs,
    )


@pytest.mark.parametrize("targets", [["keypoints", "other"], ["other"]])
def test_label_mapping_applies_to_additional_keypoint_targets(targets: list[str]) -> None:
    transform = _compose_with_alias_targets(["other"], A.HorizontalFlip(p=1.0))
    points = np.array([[10, 5], [80, 5]], dtype=np.float32)

    result = transform(
        image=np.zeros((20, 100, 3), dtype=np.uint8),
        names=["left", "right"],
        **{target: points.copy() for target in targets},
    )

    for target in targets:
        np.testing.assert_array_equal(result[target], [[19, 5], [89, 5]])
    assert result["names"] == ["left", "right"]


@pytest.mark.parametrize("targets", [["keypoints", "other"], ["other"]])
def test_label_mapping_applies_to_additional_3d_keypoint_targets(targets: list[str]) -> None:
    transform = A.Compose(
        [A.CubicSymmetry(p=1.0)],
        keypoint_params=A.KeypointParams(
            coord_format="xyz",
            label_fields=["names"],
            label_mapping={"CubicSymmetry": {"names": SIDES}},
        ),
        additional_targets={"other": "keypoints"},
        seed=137,
    )
    volume = np.zeros((8, 8, 8, 1), dtype=np.uint8)
    points = np.array([[1, 2, 3]], dtype=np.float32)

    renamed = 0
    for _ in range(40):
        result = transform(volume=volume, names=["left"], **{target: points.copy() for target in targets})

        np.testing.assert_array_equal(result["other"], result[targets[0]])
        renamed += result["names"] == ["right"]
    assert renamed > 0


@pytest.mark.parametrize(
    ("canonical_x", "alias_x", "expected_names"),
    [([10, 20], [10, 80], ["left", "right"]), ([10, 80], [10, 20], ["left"]), ([80, 90], [10, 20], [])],
)
def test_shared_label_fields_come_from_keypoints(
    canonical_x: list[int],
    alias_x: list[int],
    expected_names: list[str],
) -> None:
    """Aliases filtered differently from `keypoints` never decide the labels, whatever the hash seed is."""
    aliases = [f"other{index}" for index in range(8)]
    transform = _compose_with_alias_targets(aliases, A.Crop(x_min=0, y_min=0, x_max=50, y_max=20, p=1.0))
    canonical, other = (np.array([[x, 5] for x in xs], dtype=np.float32) for xs in (canonical_x, alias_x))

    result = transform(
        image=np.zeros((20, 100, 3), dtype=np.uint8),
        keypoints=canonical,
        names=["left", "right"],
        **dict.fromkeys(aliases, other),
    )

    assert result["names"] == expected_names
    assert len(result["keypoints"]) == len(expected_names)


def test_shared_bbox_label_fields_come_from_bboxes() -> None:
    aliases = [f"other{index}" for index in range(8)]
    transform = A.Compose(
        [A.Crop(x_min=0, y_min=0, x_max=50, y_max=20, p=1.0)],
        bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["names"]),
        additional_targets=dict.fromkeys(aliases, "bboxes"),
    )
    inside = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], dtype=np.float32)
    one_outside = np.array([[0, 0, 10, 10], [70, 0, 80, 10]], dtype=np.float32)

    result = transform(
        image=np.zeros((20, 100, 3), dtype=np.uint8),
        bboxes=inside,
        names=["first", "second"],
        **dict.fromkeys(aliases, one_outside),
    )

    assert result["names"] == ["first", "second"]


def test_label_mapping_with_instance_binding_applies_to_additional_keypoint_targets() -> None:
    transform = _compose_with_alias_targets(
        ["other"],
        A.HorizontalFlip(p=1.0),
        bbox_params=A.BboxParams(coord_format="pascal_voc"),
        instance_binding=["bboxes", "keypoints"],
    )
    points = np.array([[10, 5], [80, 5]], dtype=np.float32)
    instances = [
        {"bbox": np.array([0, 0, 99, 19]), "keypoints": points, "keypoint_labels": {"names": names}}
        for names in (["left", "right"], ["right", "left"])
    ]

    result = transform(image=np.zeros((20, 100, 3), dtype=np.uint8), instances=instances, other=np.tile(points, (2, 1)))

    np.testing.assert_array_equal(result["other"], np.concatenate([item["keypoints"] for item in result["instances"]]))
    assert [item["keypoint_labels"]["names"] for item in result["instances"]] == [["left", "right"], ["right", "left"]]


def test_label_mapping_with_frame_binding_encodes_each_target_separately() -> None:
    """Frames give each target its own labels, so one code means different names in different targets."""
    transform = _compose_with_alias_targets(
        ["other"],
        A.HorizontalFlip(p=1.0),
        frame_binding=["images", "frame_annotations"],
    )
    points = np.array([[10, 5], [80, 5]], dtype=np.float32)

    result = transform(
        images=np.zeros((2, 20, 100, 3), dtype=np.uint8),
        frame_annotations=[
            {"keypoints": points, "names": ["nose", "right"]},
            {"other": points, "names": ["left", "right"]},
        ],
    )

    first, second = result["frame_annotations"]
    np.testing.assert_array_equal(first["keypoints"], [[89, 5], [19, 5]])
    assert first["names"] == ["nose", "left"]
    np.testing.assert_array_equal(second["other"], [[19, 5], [89, 5]])
    assert second["names"] == ["left", "right"]


class _ImageOnlyHorizontalFlip(A.HorizontalFlip):
    _targets = (Targets.IMAGE,)


def test_label_mapping_skips_keypoint_targets_the_transform_does_not_handle() -> None:
    transform = _compose_with_alias_targets(["other"], _ImageOnlyHorizontalFlip(p=1.0))
    points = np.array([[10, 5], [80, 5]], dtype=np.float32)

    result = transform(
        image=np.zeros((20, 100, 3), dtype=np.uint8),
        keypoints=points,
        other=points.copy(),
        names=["left", "right"],
    )

    np.testing.assert_array_equal(result["keypoints"], points)
    np.testing.assert_array_equal(result["other"], points)
    assert result["names"] == ["left", "right"]


@pytest.mark.parametrize(
    ("mapping", "expected"),
    [
        ({"a": "b"}, [1.0, 3.0]),
        ({"a": "b", 1: 2}, [2.0, 3.0]),
        ({1: "b", 3: 4}, [1.0, 4.0]),
        ({1: None}, [1.0, 3.0]),
        ({(1,): 2}, [1.0, 3.0]),
        ({10**400: 2}, [1.0, 3.0]),
    ],
)
@pytest.mark.parametrize("as_labels", [list, np.array])
def test_non_numeric_pairs_are_ignored_on_numeric_label_fields(mapping, expected, as_labels) -> None:
    transform = A.Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy", label_fields=["ids"], label_mapping={"HorizontalFlip": {"ids": mapping}}
        ),
    )

    with pytest.warns(UserWarning, match="will be ignored"):
        result = transform(
            image=np.zeros((20, 100, 3), dtype=np.uint8),
            keypoints=np.array([[10, 5], [80, 5]], dtype=np.float32),
            ids=as_labels([1.0, 3.0]),
        )

    assert sorted(result["ids"]) == expected


def test_numeric_strings_still_map_numeric_labels_without_warning() -> None:
    transform = A.Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy", label_fields=["ids"], label_mapping={"HorizontalFlip": {"ids": {"1": "2"}}}
        ),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = transform(
            image=np.zeros((20, 100, 3), dtype=np.uint8),
            keypoints=np.array([[10, 5]], dtype=np.float32),
            ids=[1.0],
        )

    assert result["ids"] == [2.0]


def test_string_mapping_labels_that_the_sample_lacks_are_silent() -> None:
    transform = A.Compose(
        [A.HorizontalFlip(p=1)],
        keypoint_params=A.KeypointParams(
            "xy", label_fields=["l"], label_mapping={"HorizontalFlip": {"l": {"absent": "unused", "a": "new"}}}
        ),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = transform(image=np.zeros((20, 100, 3), np.uint8), keypoints=np.zeros((1, 2), np.float32), l=["a"])

    assert result["l"] == ["new"]
