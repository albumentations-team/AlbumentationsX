import numpy as np
import pytest

import albumentations as A
from albumentations.core.bbox_utils import filter_bboxes

TRANSFORMS = {
    "noop": lambda: A.NoOp(p=1),
    "hflip": lambda: A.HorizontalFlip(p=1),
    "pad": lambda: A.PadIfNeeded(min_height=677, min_width=731, p=1),
    **{
        f"d4_{element}": lambda element=element: A.D4(p=1, group_element=element)
        for element in ("e", "r90", "r180", "r270", "v", "hvt", "h", "t")
    },
}


@pytest.mark.parametrize("limits", [{"min_width": 64}, {"min_height": 64}, {"min_area": 4096}], ids=str)
@pytest.mark.parametrize("shape", [(640, 640), (480, 640), (333, 517), (2000, 100), (100, 2000)])
@pytest.mark.parametrize("transform_name", TRANSFORMS)
def test_obb_size_limits_are_inclusive(transform_name: str, shape: tuple[int, int], limits: dict[str, int]) -> None:
    height, width = shape
    x_mins, y_mins = np.meshgrid(np.arange(0, width - 64, 23), np.arange(0, height - 64, 23))
    corners = np.stack((x_mins.ravel(), y_mins.ravel()), axis=1).astype(np.float32)
    exact = np.column_stack((corners, corners + 64, np.zeros(len(corners), np.float32)))
    # Both sides are undersized because a quarter turn swaps the stored width and height.
    undersized = exact.copy()
    undersized[:, 2:4] -= 0.001
    boxes = np.concatenate((exact, undersized))

    transform = A.Compose(
        [TRANSFORMS[transform_name]()],
        bbox_params=A.BboxParams(coord_format="pascal_voc", bbox_type="obb", label_fields=["ids"], **limits),
        seed=137,
    )
    result = transform(image=np.zeros((height, width, 3), np.uint8), bboxes=boxes, ids=np.arange(len(boxes)))

    np.testing.assert_array_equal(result["ids"], np.arange(len(exact)))


def test_obb_with_two_reversed_sides_is_removed() -> None:
    boxes = np.array([[0.5, 0.5, 0.5 - 2**-23, 0.5 - 2**-23, 0]], np.float32)

    assert len(filter_bboxes(boxes, (4096, 4096), "obb", min_width=0, min_height=0)) == 0


@pytest.mark.parametrize("limits", [{"min_width": 64}, {"min_height": 64}, {"min_area": 4096}], ids=str)
@pytest.mark.parametrize("offset", [-8, -4, 4, 8])
def test_obb_size_limits_are_inclusive_outside_the_image(offset: int, limits: dict[str, int]) -> None:
    corners = np.arange(0, 500, 7, dtype=np.float64) + 640 * offset
    pixels = np.column_stack((corners, corners, corners + 64, corners + 64, np.zeros_like(corners)))
    exact = (pixels / (640, 640, 640, 640, 1)).astype(np.float32)

    filtered = filter_bboxes(exact, (640, 640), "obb", clip_after_transform=False, **limits)

    np.testing.assert_array_equal(filtered, exact)


@pytest.mark.parametrize("axis", [0, 1], ids=["width", "height"])
def test_obb_size_allowance_ignores_the_other_axis(axis: int) -> None:
    boxes = np.array([[0.1, 0.1, 0.2, 100, 0]], np.float32)
    boxes[0, 2] = 0.1 + (64 - 0.001) / 640
    if axis:
        boxes = boxes[:, [1, 0, 3, 2, 4]]
    limit = {("min_width", "min_height")[axis]: 64}

    assert len(filter_bboxes(boxes, (640, 640), "obb", clip_after_transform=False, **limit)) == 0


REFITTING_TRANSFORMS = {
    "shift": lambda: A.Affine(translate_px=(3, 3), p=1),
    "rot90": lambda: A.Affine(rotate=(90, 90), p=1),
    "rot180": lambda: A.Affine(rotate=(180, 180), p=1),
    "perspective": lambda: A.Perspective(scale=(0, 0), p=1),
}


@pytest.mark.parametrize("clip", [True, False])
@pytest.mark.parametrize("angle", [0, 30, 45, 90])
@pytest.mark.parametrize("shape", [(640, 640), (2000, 100), (100, 2000)])
@pytest.mark.parametrize("transform_name", REFITTING_TRANSFORMS)
def test_refitted_obb_at_the_size_limit_is_kept(
    transform_name: str, shape: tuple[int, int], angle: int, clip: bool
) -> None:
    height, width = shape
    rng = np.random.default_rng(137)
    centers = rng.integers(20, (width - 20, height - 20), (500, 2)).astype(np.float32)
    boxes = np.column_stack((centers - 8, centers + 8, np.full(len(centers), angle))).astype(np.float32)
    image = np.zeros((height, width, 3), np.uint8)

    def survivors(**limits: float) -> np.ndarray:
        params = A.BboxParams(
            coord_format="pascal_voc", bbox_type="obb", label_fields=["ids"], clip_after_transform=clip, **limits
        )
        transform = A.Compose([REFITTING_TRANSFORMS[transform_name]()], bbox_params=params, seed=137)
        return transform(image=image, bboxes=boxes, ids=np.arange(len(boxes)))["ids"]

    unlimited = survivors(min_width=1, min_height=1)
    # A box that the transform moved across the edge is clipped to a smaller one, so compare with a lower limit too.
    whole = survivors(min_width=15.99, min_height=15.99)

    assert len(unlimited) > 0
    np.testing.assert_array_equal(survivors(min_width=16, min_height=16, min_area=256), whole)
