"""Tests for keypoint label swapping functionality."""

import warnings

import numpy as np
import pytest

import albumentations as A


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

        # Check that labels were swapped correctly
        expected_labels = [expected_swaps[label] for label in labels]
        assert result["keypoint_labels"] == expected_labels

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

        # Check that labels were swapped correctly
        expected_labels = [expected_swaps[label] for label in labels]
        assert result["keypoint_labels"] == expected_labels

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

        expected_labels = ["right_eye", "left_eye", "nose"]
        assert result["keypoint_labels"] == expected_labels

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

        expected_labels1 = ["right_eye", "left_eye"]
        expected_labels2 = ["visible", "visible"]  # Should remain unchanged

        assert result["keypoint_labels"] == expected_labels1
        assert result["visibility"] == expected_labels2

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

        expected_labels = ["right_eye", "left_eye"]
        assert result["keypoint_labels"] == expected_labels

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

        expected_labels = ["R_eye", "L_eye", "nose_tip", "R_ear"]  # L_ear -> R_ear per mapping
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

        expected_labels1 = [1, 0]  # Swapped
        expected_labels2 = [3, 2]  # Swapped
        expected_labels3 = ["visible", "visible"]  # Unchanged

        assert result["keypoint_labels"] == expected_labels1
        assert result["keypoint_types"] == expected_labels2
        assert result["visibility"] == expected_labels3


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
        pytest.param(["l", "l", "r"], {"l": "r", "r": "l"}, ["r", "r", "l"], [2, 1, 0], id="extra-from"),
        pytest.param(["l", "r", "r"], {"l": "r", "r": "l"}, ["r", "l", "l"], [1, 0, 2], id="extra-to"),
        pytest.param(["r", "n", "l", "l"], {"l": "r", "r": "l"}, ["l", "n", "r", "r"], [2, 1, 0, 3], id="mixed"),
        pytest.param(["l", "r", "r"], {"l": "r"}, ["r", "l", "r"], [1, 0, 2], id="one-way-extra-to"),
        pytest.param(["l", "l", "r"], {"l": "r"}, ["r", "r", "l"], [2, 1, 0], id="one-way-extra-from"),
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

    np.testing.assert_allclose(result["scores"], [0.2, 0.2, 0.1])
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
