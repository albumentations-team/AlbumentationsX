from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from albucore import tensor_bridge
from numpy.typing import NDArray

import albumentations as A
from albumentations.pytorch import transforms as tensor_transforms

_VIEWS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "crop": lambda x: x[..., 2:-2, 3:-3, :],
    "hflip": lambda x: x[..., ::-1, :],
    "vflip": lambda x: x[..., ::-1, :, :],
    "rot180": lambda x: x[..., ::-1, ::-1, :],
    "cropped_hflip": lambda x: x[..., 2:-2, -4:2:-1, :],
    "transpose": lambda x: x.swapaxes(-3, -2),
    "every_other_column": lambda x: x[..., ::2, :],
    "channel_reversed": lambda x: x[..., ::-1],
}


@pytest.fixture(params=["macos_arm64", "linux_x86_64", "other"])
def split_platform(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Select albucore's channel-split routing table, which differs between platforms."""
    monkeypatch.setattr(tensor_bridge, "_MACOS_ARM64", request.param == "macos_arm64")
    monkeypatch.setattr(tensor_bridge, "_LINUX_X86_64", request.param == "linux_x86_64")
    return request.param


def _random_array(shape: tuple[int, ...], dtype: Any) -> NDArray[Any]:
    return np.random.default_rng(137).integers(0, 256, shape).astype(dtype)


def _channels_first(array: NDArray[Any]) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(array, -1, -3)))


@pytest.mark.parametrize("view", _VIEWS)
@pytest.mark.parametrize("size", [(12, 16), (120, 160), (200, 220)])
@pytest.mark.parametrize("channels", [1, 3, 5, 7])
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_image_view_gives_the_same_tensor(
    split_platform: str, view: str, size: tuple[int, int], channels: int, dtype: Any
) -> None:
    array = _VIEWS[view](_random_array((*size, channels), dtype))
    original = array.copy()

    result = A.Compose([A.ToTensorV2()])(image=array)["image"]

    assert result.is_contiguous()
    assert torch.equal(result, _channels_first(original))
    assert result.dtype == _channels_first(original).dtype
    assert not np.shares_memory(result.numpy(), array)


@pytest.mark.parametrize("view", ["crop", "hflip", "vflip"])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_batch_view_gives_the_same_tensor(split_platform: str, view: str, dtype: Any) -> None:
    images = _VIEWS[view](_random_array((2, 200, 220, 3), dtype))

    result = A.Compose([A.ToTensorV2()])(images=images)["images"]

    assert result.is_contiguous()
    assert torch.equal(result, _channels_first(images))
    assert not np.shares_memory(result.numpy(), images)


def test_planar_view_does_not_share_storage_with_the_tensor() -> None:
    """A (C, H, W) array viewed as (H, W, C) is dense once transposed back."""
    planar = _random_array((3, 200, 220), np.uint8)

    result = A.Compose([A.ToTensorV2()])(image=planar.transpose(1, 2, 0))["image"]

    assert torch.equal(result, torch.from_numpy(planar))
    assert not np.shares_memory(result.numpy(), planar)


@pytest.fixture
def kernel_inputs(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record whether each array reaching the tensor kernel is C-contiguous, with albucore on macOS arm64 routes."""
    monkeypatch.setattr(tensor_bridge, "_MACOS_ARM64", True)
    monkeypatch.setattr(tensor_bridge, "_LINUX_X86_64", False)
    contiguous: list[bool] = []
    original = tensor_transforms.numpy_to_tensor_layout

    def spy(array: np.ndarray, *args: Any, **kwargs: Any) -> torch.Tensor:
        contiguous.append(array.flags.c_contiguous)
        return original(array, *args, **kwargs)

    monkeypatch.setattr(tensor_transforms, "numpy_to_tensor_layout", spy)
    return contiguous


@pytest.mark.parametrize("key", ["image", "other"])
@pytest.mark.parametrize("channels", [2, 3, 4, 5])
def test_crop_reaches_tensor_conversion_without_an_intermediate_copy(
    kernel_inputs: list[bool], key: str, channels: int
) -> None:
    """Issue 1036: ToTensorV2 copied a crop view to C order and then copied it again into channel planes."""
    pipeline = A.Compose([A.CenterCrop(192, 192), A.ToTensorV2()], additional_targets={"other": "image"})
    image = _random_array((200, 220, channels), np.uint8)
    data = {"image": image} if key == "image" else {"image": image, key: image.copy()}

    pipeline(**data)

    assert kernel_inputs == [False] * len(data)


def test_transposed_image_reaches_tensor_conversion_without_an_intermediate_copy(kernel_inputs: list[bool]) -> None:
    """Albucore writes the planes of a transposed view itself, so ToTensorV2 no longer copies it first."""
    image = _VIEWS["transpose"](_random_array((200, 220, 3), np.uint8))

    result = A.Compose([A.ToTensorV2()])(image=image)["image"]

    assert kernel_inputs == [False]
    assert torch.equal(result, _channels_first(image))


@pytest.mark.parametrize(
    ("view", "key"),
    [("vflip", "image"), ("hflip", "images"), ("hflip", "mask"), ("crop", "mask")],
)
def test_other_views_are_still_copied_first(kernel_inputs: list[bool], view: str, key: str) -> None:
    array = _VIEWS[view](_random_array((2, 200, 220, 3) if key == "images" else (200, 220, 3), np.uint8))
    data = {key: array} if key != "mask" else {"image": np.ascontiguousarray(array), "mask": array}

    A.Compose([A.ToTensorV2(transpose_mask=True)])(**data)

    assert kernel_inputs == [True] * len(data)


def test_subclass_still_receives_c_contiguous_image() -> None:
    seen: list[bool] = []

    class Probe(A.ToTensorV2):
        def apply(self, img: NDArray[np.uint8], *args: Any, **params: Any) -> torch.Tensor:
            seen.append(bool(img.flags.c_contiguous))
            return super().apply(img, *args, **params)

    A.Compose([Probe()])(image=_random_array((200, 220, 3), np.uint8)[2:-2, 3:-3])

    assert seen == [True]
