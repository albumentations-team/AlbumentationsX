from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

import albumentations as A
from albumentations.core.memory_layout import c_order_copy

_IMAGE_VIEWS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "hflip": lambda x: x[:, ::-1],
    "vflip": lambda x: x[::-1],
    "rot180": lambda x: x[::-1, ::-1],
    "transpose": lambda x: x.swapaxes(0, 1),
    "rot90": lambda x: np.rot90(x, 1),
    "rot270": lambda x: np.rot90(x, 3),
    "anti_transpose": lambda x: np.rot90(x, 2).swapaxes(0, 1),
    "crop": lambda x: x[1:-1, 1:-1],
    "channel_reversed": lambda x: x[:, ::-1, ::-1],
    "strided_hflip": lambda x: x[:, ::-2],
}
_BATCH_VIEWS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "hflip": lambda x: x[:, :, ::-1],
    "vflip": lambda x: x[:, ::-1],
    "rot180": lambda x: np.rot90(x, 2, axes=(1, 2)),
    "transpose": lambda x: x.swapaxes(1, 2),
    "rot90": lambda x: np.rot90(x, 1, axes=(1, 2)),
    "every_other_hflip": lambda x: x[::2, :, ::-1],
}
_DTYPES = [np.bool_, np.uint8, np.int8, np.uint16, np.int16, np.int32, np.int64, np.float16, np.float32, np.float64]


def _random_array(shape: tuple[int, ...], dtype: Any) -> NDArray[Any]:
    return np.random.default_rng(137).integers(0, 100, shape).astype(dtype)


@pytest.mark.parametrize("dtype", [np.dtype(">f4"), np.dtype("U3")])
def test_c_order_copy_keeps_dtypes_without_a_kernel(dtype: np.dtype) -> None:
    _assert_c_order_copy(_random_array((9, 13, 3), np.int64).astype(dtype)[:, ::-1])


def _assert_c_order_copy(view: NDArray[Any]) -> None:
    result = c_order_copy(view)

    assert result.flags.c_contiguous
    assert result.flags.writeable
    assert result.dtype == view.dtype
    assert result.shape == view.shape
    assert not np.shares_memory(result, view)
    np.testing.assert_array_equal(result, view)


@pytest.mark.parametrize("view", _IMAGE_VIEWS)
@pytest.mark.parametrize("shape", [(9, 13, 1), (9, 13, 3), (9, 13, 5), (9, 13, 17), (9, 13, 40), (9, 13), (1, 13, 3)])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_c_order_copy_of_image_views(view: str, shape: tuple[int, ...], dtype: Any) -> None:
    if view == "channel_reversed" and len(shape) == 2:
        pytest.skip("a 2D array has no channel axis")
    array = _IMAGE_VIEWS[view](_random_array(shape, dtype))
    if not array.size or array.flags.c_contiguous:
        pytest.skip("the view of this shape needs no copy")

    _assert_c_order_copy(array)


@pytest.mark.parametrize("view", _BATCH_VIEWS)
@pytest.mark.parametrize("shape", [(3, 9, 13, 1), (3, 9, 13, 3), (3, 9, 13, 5), (2, 3, 9, 13, 3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_c_order_copy_of_batch_views(view: str, shape: tuple[int, ...], dtype: Any) -> None:
    _assert_c_order_copy(_BATCH_VIEWS[view](_random_array(shape, dtype)))


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_flip_followed_by_transform_copies_through_opencv(
    monkeypatch: pytest.MonkeyPatch, dtype: Any, channels: int
) -> None:
    """Issue 1035: NumPy's element-by-element copy of the flipped view dominated a crop and flip pipeline."""
    mirrored: list[tuple[int, ...]] = []
    original_flip = cv2.flip

    def spy(src: np.ndarray, flip_code: int, dst: np.ndarray | None = None) -> np.ndarray:
        mirrored.append(src.shape)
        return original_flip(src, flip_code, dst=dst)

    image = _random_array((16, 20, channels), dtype)
    pipeline = A.Compose([A.HorizontalFlip(p=1), A.NoOp(p=1), A.InvertImg(p=1)])
    monkeypatch.setattr(cv2, "flip", spy)

    result = pipeline(image=image)["image"]

    assert mirrored == [(16, 20, channels)]
    np.testing.assert_array_equal(result, A.InvertImg(p=1)(image=np.ascontiguousarray(image[:, ::-1]))["image"])
