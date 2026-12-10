import numpy as np
import pytest

import albumentations as A
from albumentations.augmentations.dropout import functional as fdropout
from albumentations.augmentations.pixel import functional as fpixel
from albumentations.core.bbox_utils import BboxProcessor


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_inpainting_a_one_column_float_image(dtype: type[np.floating]) -> None:
    image = np.linspace(0, 1, 7, dtype=dtype).reshape(7, 1)
    mask = np.zeros((7, 1), bool)
    mask[3] = True

    result = fdropout.apply_inpainting_to_mask(image, mask, "inpaint_telea")

    np.testing.assert_array_equal(result.reshape(7, 1)[~mask], image[~mask])


@pytest.mark.parametrize("two_dimensional_first", [True, False])
def test_copy_and_paste_semantic_donors_in_any_order(two_dimensional_first: bool) -> None:
    image = np.zeros((40, 60, 3), np.uint8)
    footprint = np.zeros((40, 60), np.uint8)
    footprint[:10, :10] = 1
    donors = [
        {"image": image, "mask": footprint, "semantic_mask": np.full((40, 60), 7, np.uint8)},
        {"image": image, "mask": footprint, "semantic_mask": np.full((40, 60, 3), 5, np.uint8)},
    ]
    donors = donors if two_dimensional_first else donors[::-1]

    result = A.Compose([A.CopyAndPaste(p=1)], seed=1)(
        image=image,
        mask=np.zeros((40, 60, 3), np.uint8),
        copy_paste_metadata=donors,
    )["mask"]

    assert result.shape == (40, 60, 3)
    assert set(np.unique(result)) <= {0, 5, 7}


def test_shadow_on_a_grayscale_batch_without_channel_axis_reaches_the_right_edge() -> None:
    images = np.full((2, 4, 8), 200, np.uint8)
    polygon = np.array([[5, 0], [7, 0], [7, 3], [5, 3]], np.int32)

    result = fpixel.add_shadow_batch(images, [polygon], np.array([0.5]))

    assert (result[:, :, 5:] < 200).all()


def test_processor_with_slots_keeps_them_in_its_call_session() -> None:
    class SlottedProcessor(BboxProcessor):
        __slots__ = ("flag",)

        def preprocess(self, data: dict) -> None:
            assert self.flag == "kept"
            super().preprocess(data)

    params = A.BboxParams(coord_format="pascal_voc")
    pipeline = A.Compose([A.NoOp()], bbox_params=params)
    processor = SlottedProcessor(params)
    processor.flag = "kept"
    pipeline.processors["bboxes"] = processor

    pipeline(image=np.zeros((8, 8, 3), np.uint8), bboxes=np.array([[1, 1, 4, 4]], np.float32))


def _semantic_donor(channels: int, value: int) -> dict:
    footprint = np.zeros((40, 60), np.uint8)
    footprint[:10, :10] = 1
    return {
        "image": np.zeros((40, 60, 3), np.uint8),
        "mask": footprint,
        "semantic_mask": np.full((40, 60, channels), value, np.uint8),
    }


def test_image_only_copy_and_paste_ignores_donor_semantic_masks() -> None:
    pipeline = A.Compose([A.CopyAndPaste(p=1)], seed=1)

    pipeline(image=np.zeros((40, 60, 3), np.uint8), copy_paste_metadata=[_semantic_donor(2, 1), _semantic_donor(3, 2)])


def test_copy_and_paste_skips_a_donor_with_incompatible_semantic_channels() -> None:
    image = np.zeros((40, 60, 3), np.uint8)
    pipeline = A.Compose([A.CopyAndPaste(p=1)], seed=1)

    with pytest.warns(UserWarning, match=r"2 channels, mask targets have \[3\]"):
        result = pipeline(
            image=image,
            mask=np.zeros((40, 60, 3), np.uint8),
            copy_paste_metadata=[_semantic_donor(2, 1)],
        )

    np.testing.assert_array_equal(result["image"], image)
    assert not result["mask"].any()


def test_one_channel_donor_reaches_mask_targets_of_different_channel_counts() -> None:
    pipeline = A.Compose([A.CopyAndPaste(p=1)], additional_targets={"other_mask": "mask"}, seed=1)

    result = pipeline(
        image=np.zeros((40, 60, 3), np.uint8),
        mask=np.zeros((40, 60, 3), np.uint8),
        other_mask=np.zeros((40, 60, 2), np.uint8),
        copy_paste_metadata=[_semantic_donor(1, 4)],
    )

    assert (result["mask"] == 4).sum() == 300
    assert (result["other_mask"] == 4).sum() == 200
