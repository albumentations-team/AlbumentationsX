import hashlib

import numpy as np
import pytest

from albumentations.augmentations.transforms3d import functional as f3d
from albumentations.augmentations.transforms3d import transforms as transforms3d_module
from albumentations.augmentations.transforms3d.functional import _filter_keypoints_in_holes3d


@pytest.mark.parametrize(
    "input_shape",
    [
        (3, 3, 3),
        (3, 3, 3, 2),
    ],
)
def test_uniqueness(input_shape: tuple):
    n_elements = np.prod(input_shape)
    test_cube = np.arange(n_elements).reshape(input_shape)

    transformations = [f3d.transform_cube(test_cube, i) for i in range(48)]

    unique_transforms = {str(transformation) for transformation in transformations}
    assert len(unique_transforms) == 48, "Not all transformations are unique!"

    expected_shape = input_shape
    for transformation in transformations:
        assert transformation.shape == expected_shape, (
            f"Wrong shape: got {transformation.shape}, expected {expected_shape}"
        )


@pytest.mark.parametrize(
    ["keypoints", "holes", "expected"],
    [
        # Basic case: single hole, some points inside/outside
        (
            np.array([[1, 1, 1], [5, 5, 5], [8, 8, 8]], dtype=np.float32),  # keypoints (XYZ)
            np.array([[4, 4, 4, 6, 6, 6]], dtype=np.float32),  # holes (Z1,Y1,X1,Z2,Y2,X2)
            np.array([[1, 1, 1], [8, 8, 8]], dtype=np.float32),  # expected (points outside hole)
        ),
        # Multiple holes
        (
            np.array([[1, 1, 1], [5, 5, 5], [8, 8, 8]], dtype=np.float32),
            np.array(
                [
                    [0, 0, 0, 2, 2, 2],  # hole covering [1,1,1]
                    [4, 4, 4, 6, 6, 6],  # hole covering [5,5,5]
                ],
                dtype=np.float32,
            ),
            np.array([[8, 8, 8]], dtype=np.float32),  # only last point survives
        ),
        # Edge cases: points exactly on boundaries
        (
            np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=np.float32),
            np.array([[1, 1, 1, 2, 2, 2]], dtype=np.float32),  # hole with points on boundaries
            np.array([[2, 2, 2], [3, 3, 3]], dtype=np.float32),  # points on/outside boundaries remain
        ),
        # Empty arrays
        (
            np.array([], dtype=np.float32).reshape(0, 3),  # no keypoints
            np.array([[1, 1, 1, 2, 2, 2]], dtype=np.float32),
            np.array([], dtype=np.float32).reshape(0, 3),
        ),
        (
            np.array([[1, 1, 1], [2, 2, 2]], dtype=np.float32),
            np.array([], dtype=np.float32).reshape(0, 6),  # no holes
            np.array([[1, 1, 1], [2, 2, 2]], dtype=np.float32),
        ),
        # Extra keypoint dimensions
        (
            np.array([[1, 1, 1, 0.9], [5, 5, 5, 0.8]], dtype=np.float32),
            np.array([[4, 4, 4, 6, 6, 6]], dtype=np.float32),
            np.array([[1, 1, 1, 0.9]], dtype=np.float32),
        ),
        # Overlapping holes
        (
            np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5]], dtype=np.float32),
            np.array(
                [
                    [0, 0, 0, 4, 4, 4],
                    [2, 2, 2, 6, 6, 6],
                ],
                dtype=np.float32,
            ),
            np.array([], dtype=np.float32).reshape(0, 3),  # all points inside holes
        ),
    ],
)
def test_filter_keypoints_in_holes3d(keypoints, holes, expected):
    result = f3d.filter_keypoints_in_holes3d(keypoints, holes)
    np.testing.assert_array_equal(
        result,
        expected,
        err_msg=f"Failed with keypoints {keypoints} and holes {holes}",
    )


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
@pytest.mark.parametrize("bounds_dtype", [np.int64, np.float32])
def test_filter_keypoints_in_holes3d_cells(axis: int, bounds_dtype: type[np.generic]) -> None:
    holes = np.array([[1, 2, 3, 2, 3, 4]], dtype=bounds_dtype)
    points = np.tile(np.array([3, 2, 1, 0], dtype=np.float32), (8, 1))
    points[:, axis] = np.arange(2.25, 4.25, 0.25) - axis
    points[:, 3] = np.arange(8)
    points.setflags(write=False)
    holes.setflags(write=False)
    for rows in (points, points[::-1]):
        result = f3d.filter_keypoints_in_holes3d(rows, holes)
        expected = points[[0, 5, 6, 7]]
        np.testing.assert_array_equal(result, expected if rows is points else expected[::-1], strict=True)
        assert not np.shares_memory(result, rows)


def test_filter_keypoints_in_holes3d_union() -> None:
    holes = np.array(
        [
            [0, 0, 0, 2, 2, 2],
            [1, 1, 1, 3, 3, 3],
            [1, 1, 3, 3, 3, 4],
            [0, 0, 4, 4, 5, 4],
            [3, 4, 5, 4, 5, 6],
        ]
    )
    visible = np.ones((4, 5, 6), dtype=bool)
    for z1, y1, x1, z2, y2, x2 in holes:
        visible[z1:z2, y1:y2, x1:x2] = False
    z, y, x = np.indices(visible.shape)
    points = np.stack((x - 0.25, y + 0.25, z - 0.25, np.arange(visible.size).reshape(visible.shape)), axis=-1)
    result = f3d.filter_keypoints_in_holes3d(points.reshape(-1, 4), holes)
    np.testing.assert_array_equal(result, points[visible], strict=True)
    # A hit in the last hole and a miss with each axis covered by a different hole.
    for voxel in ((3, 4, 5), (0, 4, 3)):
        row = points[voxel][None, :]
        row.setflags(write=False)
        selected = f3d.filter_keypoints_in_holes3d(row, holes)
        np.testing.assert_array_equal(selected, row if visible[voxel] else row[:0], strict=True)
        assert not np.shares_memory(selected, row)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.longdouble])
def test_filter_keypoints_in_holes3d_half_step(dtype: type[np.floating]) -> None:
    half = dtype(0.5)
    points = np.zeros((3, 3), dtype=dtype)
    points[:, 0] = [np.nextafter(half, dtype(0)), half, np.nextafter(half, dtype(1))]
    holes = np.array([[0, 0, 1, 1, 1, 2]])
    np.testing.assert_array_equal(f3d.filter_keypoints_in_holes3d(points, holes), points[:1], strict=True)
    for index in range(len(points)):
        row = points[index : index + 1]
        expected = row if index == 0 else row[:0]
        np.testing.assert_array_equal(f3d.filter_keypoints_in_holes3d(row, holes), expected, strict=True)


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
def test_filter_keypoints_in_holes3d_wide_bounds(axis: int) -> None:
    points = np.zeros((3, 4), dtype=np.float64)
    points[:, axis] = [-0.75, 0.25, -0.5]
    points[:, 3] = [137, 138, 139]
    points.setflags(write=False)
    # Use a finite integral bound beyond float64 on platforms with extended precision.
    for stop in (1, np.finfo(np.longdouble).max):
        holes = np.array([[0, 0, 0, 1, 1, 1]], dtype=np.longdouble)
        holes[0, 5 - axis] = stop
        holes.setflags(write=False)
        with np.errstate(over="raise"):
            for rows in (points, points[:1], points[1:2]):
                result = f3d.filter_keypoints_in_holes3d(rows, holes)
                np.testing.assert_array_equal(result, rows[rows[:, 3] == 137], strict=True)
                assert not np.shares_memory(result, rows)


@pytest.mark.parametrize(
    ("dtype", "start"),
    [(np.int64, 2**53), (np.uint64, 2**53), (np.float64, 2**52), (np.float64, 2**53)],
)
def test_filter_keypoints_in_holes3d_large_centers(dtype: type[np.generic], start: int) -> None:
    neighbor = np.nextafter(float(start), np.inf) if dtype == np.float64 else start + 1
    points = np.array([[start, 0, 0, 137], [neighbor, 0, 0, 138]], dtype=dtype)
    holes = np.array([[0, 0, start, 1, 1, start + 1], [2, 2, 2, 3, 3, 3]], dtype=np.int64)
    for cuts in (holes[:1], holes):
        np.testing.assert_array_equal(f3d.filter_keypoints_in_holes3d(points, cuts), points[1:], strict=True)
        np.testing.assert_array_equal(f3d.filter_keypoints_in_holes3d(points[:1], cuts), points[:0], strict=True)
        np.testing.assert_array_equal(f3d.filter_keypoints_in_holes3d(points[1:], cuts), points[1:], strict=True)


def test_filter_keypoints_in_holes3d_no_holes() -> None:
    points = np.array([[1.25, 2.25, 3.25, 137]], dtype=np.float32)
    assert f3d.filter_keypoints_in_holes3d(points, np.empty((0, 6), dtype=np.int64)) is points


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
def test_filter_keypoints_in_holes3d_outer_face(axis: int) -> None:
    holes = np.array([[1, 2, 3, 2, 3, 4]])
    points = np.array([[3, 2, 1, 137]], dtype=np.float64)
    points[0, axis] += 0.5
    shape = [3, 5, 7]
    shape[2 - axis] = holes[0, 5 - axis]
    frame = (shape[0], shape[1], shape[2])
    np.testing.assert_array_equal(_filter_keypoints_in_holes3d(points, holes, volume_shape=frame), points[:0])
    shape[2 - axis] += 1
    larger = (shape[0], shape[1], shape[2])
    np.testing.assert_array_equal(_filter_keypoints_in_holes3d(points, holes, volume_shape=larger), points)
    np.testing.assert_array_equal(f3d.filter_keypoints_in_holes3d(points, holes), points)
    holes[0, 2 - axis] = holes[0, 5 - axis]
    np.testing.assert_array_equal(_filter_keypoints_in_holes3d(points, holes, volume_shape=frame), points)


@pytest.mark.parametrize("width", [2**52, 2**52 + 1, 2**52 + 2])
def test_filter_keypoints_in_holes3d_large_frame(width: int) -> None:
    holes = np.array([[0, 0, width - 1, 1, 1, width]], dtype=np.int64)
    points = np.array([[width - 2, 0, 0], [width - 1, 0, 0], [width, 0, 0]], dtype=np.float64)
    visible = _filter_keypoints_in_holes3d(points, holes, volume_shape=(1, 1, width))
    np.testing.assert_array_equal(visible, points[[0, 2]], strict=True)


def test_filter_keypoints_in_holes3d_slice_bounds() -> None:
    holes = np.array([[0, 0, -2, 3, 5, 9], [0, 0, 1, 3, 5, -4], [0, 0, 8, 3, 5, 10]])
    shape = (3, 5, 7)
    visible = np.ones(shape, dtype=bool)
    for z1, y1, x1, z2, y2, x2 in holes:
        visible[z1:z2, y1:y2, x1:x2] = False
    points = np.array([[x, 2, 1] for x in [-0.5, 0.75, 1.5, 2.5, 4, 4.5, 6.5, 7]])
    keep = [*visible[1, 2, [0, 1, 2, 3, 4, 5, 6]], True]
    filtered = _filter_keypoints_in_holes3d(points, holes, volume_shape=shape)
    np.testing.assert_array_equal(filtered, points[keep], strict=True)


def test_filter_keypoints_in_holes3d_invalid_input():
    """Test error handling for invalid input shapes."""
    # Invalid keypoint dimensions
    with pytest.raises(IndexError):
        f3d.filter_keypoints_in_holes3d(
            np.array([[1, 1]]),  # only 2D points
            np.array([[0, 0, 0, 1, 1, 1]]),
        )

    # Invalid hole dimensions
    with pytest.raises(IndexError):
        f3d.filter_keypoints_in_holes3d(
            np.array([[1, 1, 1]]),
            np.array([[0, 0, 0, 1]]),  # incomplete hole specification
        )


def test_filter_keypoints_in_holes3d_random():
    """Test with random data to ensure robustness."""
    rng = np.random.default_rng(42)

    num_keypoints = 100
    num_holes = 10
    volume_size = 100

    keypoints = rng.integers(0, volume_size, (num_keypoints, 3))
    holes = np.array(
        [
            [
                rng.integers(0, volume_size - 10),  # z1
                rng.integers(0, volume_size - 10),  # y1
                rng.integers(0, volume_size - 10),  # x1
                rng.integers(10, volume_size),  # z2
                rng.integers(10, volume_size),  # y2
                rng.integers(10, volume_size),  # x2
            ]
            for _ in range(num_holes)
        ],
    )

    # Ensure z2>z1, y2>y1, x2>x1 for each hole
    holes[:, 3:] = holes[:, :3] + holes[:, 3:]

    result = f3d.filter_keypoints_in_holes3d(keypoints, holes)

    # Verify each surviving point is actually outside all holes
    for point in result:
        x, y, z = point
        for z1, y1, x1, z2, y2, x2 in holes:
            assert not (z1 <= z < z2 and y1 <= y < y2 and x1 <= x < x2), (
                f"Point {point} should be outside hole {[z1, y1, x1, z2, y2, x2]}"
            )


@pytest.mark.parametrize(
    "factor",  # Remove the brackets - it's just the parameter name
    [
        1,
        2,
        3,
        -1,
        5,
    ],
)
@pytest.mark.parametrize(
    "axes",  # Remove the brackets - it's just the parameter name
    [
        (0, 1),  # rotate in HW plane
        (0, 2),  # rotate in HD plane
        (1, 2),  # rotate in WD plane
    ],
)
def test_keypoints_rot90_matches_numpy(factor, axes):
    """Test that keypoints_rot90 matches np.rot90 behavior."""
    # Create volume with different dimensions to catch edge cases
    volume = np.zeros((5, 6, 7), dtype=np.uint8)  # (H, W, D)

    # Create test points (avoiding edges for clear results)
    keypoints = np.array(
        [
            [1, 1, 1],  # XYZ coordinates
            [1, 3, 1],
            [3, 1, 3],
            [2, 2, 2],
        ],
        dtype=np.float32,
    )

    # Convert keypoints from XYZ to HWD ordering
    keypoints_hwd = keypoints[:, [2, 1, 0]]  # XYZ -> HWD

    # Mark points in volume
    for h, w, d in keypoints_hwd:
        volume[int(h), int(w), int(d)] = 1

    # Rotate volume
    rotated_volume = np.rot90(volume.copy(), factor, axes=axes)

    # Rotate keypoints
    rotated_keypoints_hwd = f3d.keypoints_rot90(keypoints_hwd, factor, axes, volume_shape=volume.shape)

    # Convert back to XYZ for verification
    rotated_keypoints = rotated_keypoints_hwd[:, [2, 1, 0]]  # HWD -> XYZ

    # Verify each rotated keypoint matches a marked point in rotated volume
    for x, y, z in rotated_keypoints:
        assert rotated_volume[int(z), int(y), int(x)] == 1, (
            f"Keypoint at ({x}, {y}, {z}) should match marked point in volume "
            f"after rotation with factor={factor}, axes={axes}"
        )


@pytest.mark.parametrize("index", range(48))
def test_transform_cube_keypoints_matches_transform_cube(index):
    """Test that transform_cube_keypoints matches transform_cube behavior and preserves extra columns."""
    # Create volume with different dimensions to catch edge cases
    volume = np.zeros((5, 6, 7), dtype=np.uint8)  # (D, H, W)

    # Create test points with additional columns
    keypoints = np.array(
        [
            [1, 1, 1, 0.5, 0.6, 0.7],  # XYZ coordinates + 3 extra values
            [1, 3, 1, 0.2, 0.3, 0.4],
            [3, 1, 3, 0.8, 0.9, 1.0],
            [2, 2, 2, 0.1, 0.2, 0.3],
        ],
        dtype=np.float32,
    )

    # Store original extra columns for comparison
    original_extra_cols = keypoints[:, 3:].copy()

    # Mark points in volume (converting from XYZ to DHW)
    for x, y, z in keypoints[:, :3]:
        volume[int(z), int(y), int(x)] = 1

    # Transform volume
    transformed_volume = f3d.transform_cube(volume.copy(), index)

    # Transform keypoints
    transformed_keypoints = f3d.transform_cube_keypoints(keypoints.copy(), index, volume_shape=volume.shape)

    # Verify each transformed keypoint matches a marked point in transformed volume
    for x, y, z in transformed_keypoints[:, :3]:
        assert transformed_volume[int(z), int(y), int(x)] == 1, (
            f"Keypoint at ({x}, {y}, {z}) should match marked point in volume after transformation with index={index}"
        )

    # Verify extra columns remain unchanged
    np.testing.assert_array_equal(
        transformed_keypoints[:, 3:],
        original_extra_cols,
        err_msg=f"Extra columns should remain unchanged after transformation with index={index}",
    )


@pytest.mark.parametrize("axis_pair", [(0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("rotation_count", [0, 1, 2, 3])
def test_rotate90_3d_matches_numpy(axis_pair, rotation_count):
    volume = np.arange(3 * 4 * 5 * 2, dtype=np.uint8).reshape(3, 4, 5, 2)

    result = f3d.rotate90_3d(
        volume,
        rot90_count=rotation_count,
        axis_pair=axis_pair,
    )

    np.testing.assert_array_equal(result, np.rot90(volume, k=rotation_count, axes=axis_pair))
    assert result.dtype == volume.dtype


@pytest.mark.parametrize("flip_axes", [(0,), (1,), (2,), (0, 2), (0, 1, 2)])
def test_keypoints_flip3d_matches_reflected_volume(flip_axes):
    volume = np.zeros((3, 4, 5), dtype=np.uint8)
    keypoints = np.array([[1, 1, 0, 7], [3, 2, 1, 9], [4, 3, 2, 11]], dtype=np.float32)

    for value, (x_coordinate, y_coordinate, z_coordinate) in enumerate(keypoints[:, :3], start=1):
        volume[int(z_coordinate), int(y_coordinate), int(x_coordinate)] = value

    transformed_volume = np.flip(volume, axis=flip_axes)
    transformed_keypoints = f3d.keypoints_flip_3d(keypoints, flip_axes, volume.shape)

    for value, (x_coordinate, y_coordinate, z_coordinate) in enumerate(transformed_keypoints[:, :3], start=1):
        assert transformed_volume[int(z_coordinate), int(y_coordinate), int(x_coordinate)] == value
    np.testing.assert_array_equal(transformed_keypoints[:, 3:], keypoints[:, 3:])


@pytest.mark.parametrize("axis_pair", [(0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("rotation_count", [1, 2, 3])
def test_keypoints_rotate90_3d_matches_rotated_volume(axis_pair, rotation_count):
    volume = np.zeros((3, 4, 5), dtype=np.uint8)
    keypoints = np.array([[1, 1, 0, 7], [3, 2, 1, 9], [4, 3, 2, 11]], dtype=np.float32)

    for value, (x_coordinate, y_coordinate, z_coordinate) in enumerate(keypoints[:, :3], start=1):
        volume[int(z_coordinate), int(y_coordinate), int(x_coordinate)] = value

    transformed_volume = f3d.rotate90_3d(
        volume,
        rot90_count=rotation_count,
        axis_pair=axis_pair,
    )
    transformed_keypoints = f3d.keypoints_rotate90_3d(
        keypoints,
        rot90_count=rotation_count,
        axis_pair=axis_pair,
        volume_shape=volume.shape,
    )

    for value, (x_coordinate, y_coordinate, z_coordinate) in enumerate(transformed_keypoints[:, :3], start=1):
        assert transformed_volume[int(z_coordinate), int(y_coordinate), int(x_coordinate)] == value
    np.testing.assert_array_equal(transformed_keypoints[:, 3:], keypoints[:, 3:])


@pytest.mark.parametrize("shape", [(4, 4, 4), (4, 4, 4, 3)])
def test_transform_cube_yields_48_distinct_independent_orientations(shape: tuple[int, ...]) -> None:
    cube = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    before = cube.copy()

    results = [f3d.transform_cube(cube, index) for index in range(48)]

    np.testing.assert_array_equal(cube, before, strict=True)
    assert len({result.tobytes() for result in results}) == 48
    assert all(result.shape == cube.shape and not np.shares_memory(result, cube) for result in results)
    np.testing.assert_array_equal(results[0], cube, strict=True)


@pytest.mark.parametrize("index", [-1, 48])
def test_transform_cube_rejects_out_of_range_index(index: int) -> None:
    with pytest.raises(ValueError, match="between 0 and 47"):
        f3d.transform_cube(np.zeros((2, 2, 2), dtype=np.uint8), index)


def test_shuffled_displacement_tiles_match_the_recorded_reference() -> None:
    digest = hashlib.sha256()
    for seed in range(4):
        rng = np.random.default_rng(seed)
        field = (rng.random((12, 12, 12, 3), dtype=np.float32) - 0.5) * 4
        field[2, 2, 2, 0] = np.nan
        tiles = np.array(
            [[z, y, x, z + 6, y + 6, x + 6] for z in (0, 6) for y in (0, 6) for x in (0, 6)],
            dtype=np.int64,
        )
        mapping = [int(i) for i in rng.permutation(len(tiles))]
        result = transforms3d_module._shuffle_vector_field_3d(field.copy(), tiles, mapping, displacement=True)
        digest.update(np.ascontiguousarray(result).tobytes())

    assert digest.hexdigest()[:12] == "cb082e4000f5"
