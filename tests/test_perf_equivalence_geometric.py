import numpy as np
import pytest

from albumentations.augmentations.geometric import functional as fgeometric


@pytest.mark.parametrize("bbox_type", ["hbb", "obb"])
@pytest.mark.parametrize("num_boxes", [1, 2, 3])
def test_remap_bboxes_does_not_depend_on_box_count(bbox_type: str, num_boxes: int) -> None:
    height, width = 32, 48
    map_x, map_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x += 0.5
    map_y -= 0.5
    box = [5.0, 6.0, 21.0, 17.0] if bbox_type == "hbb" else [5.0, 6.0, 21.0, 17.0, 20.0]
    many = np.tile(np.array(box, dtype=np.float32), (3, 1))
    expected = fgeometric.remap_bboxes(many, map_x, map_y, (height, width), bbox_type)[:num_boxes]

    result = fgeometric.remap_bboxes(many[:num_boxes], map_x, map_y, (height, width), bbox_type)

    np.testing.assert_array_equal(result, expected)
