"""Horizontal and vertical flips of individual samples in a collated raster batch."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import compress
from typing import Literal

import torch
from albucore.tensor_bridge import tensor_to_numpy_storage

from ._capture import is_captured, is_transformed
from ._flip_cuda import try_flip
from ._sampling import _cuda_sampling

FlipDirection = Literal["horizontal", "vertical"]
_FLIP_DTYPES = {
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


def _flip_dim(direction: FlipDirection) -> int:
    if direction == "horizontal":
        return -1
    if direction == "vertical":
        return -2
    raise ValueError("Flip direction must be 'horizontal' or 'vertical'.")


def _cuda_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


@dataclass(slots=True, eq=False)
class FlipPlan:
    """Share one flip direction and one editable boolean decision per sample across images and masks."""

    direction: FlipDirection
    selected: torch.Tensor

    def __post_init__(self) -> None:
        _flip_dim(self.direction)
        if self.selected.ndim != 1 or self.selected.dtype != torch.bool:
            raise ValueError("Flip selection must be a one-dimensional boolean tensor.")


def sample_flip(
    *, batch_size: int, direction: FlipDirection, device: torch.device | str, generator: torch.Generator, p: float = 0.5
) -> FlipPlan:
    """Draw independent flip decisions for a collated batch so that each image and its paired targets can share a flip.

    Args:
        batch_size (int): Number of samples in the batch.
        direction (FlipDirection): Horizontal flips reverse width and vertical flips reverse height.
        device (torch.device | str): CPU or CUDA device of the batch and generator.
        generator (torch.Generator): Draws one uniform value per sample, including at zero and unit probability.
        p (float): Probability of flipping each sample, in [0, 1].

    Returns:
        FlipPlan: One boolean flag per sample on the batch device.

    """
    _flip_dim(direction)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 0 or not 0 <= p <= 1:
        raise ValueError("Flip requires a nonnegative batch size and a probability between zero and one.")
    if not isinstance(generator, torch.Generator):
        raise TypeError("Flip sampling requires an explicit torch.Generator.")
    source = generator.device
    target = device if isinstance(device, torch.device) else torch.device(device)
    if target.type not in {"cpu", "cuda"} or source.type != target.type:
        raise ValueError("Flip requires a generator on the batch's CPU or CUDA device.")
    if target.type == "cuda":
        index = _cuda_index(source)
        if _cuda_index(target) != index or (isinstance(device, str) and ":" in device and device != f"cuda:{index}"):
            raise ValueError("Flip generator and batch must use the same CUDA device.")
        draws = _draw_cuda_flip(batch_size, target, generator)
    else:
        draws = torch.rand(batch_size, device=target, generator=generator)
    return FlipPlan(direction, draws < p)


@_cuda_sampling
def _draw_cuda_flip(batch_size: int, device: torch.device, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(batch_size, device=device, generator=generator)


def apply_flip_(values: torch.Tensor, plan: FlipPlan) -> torch.Tensor:
    """Flip selected images or volumes in place after collation and reuse their decisions for masks at any resolution.

    In eager mode the CUDA kernel swaps selected pixel pairs in place. The PyTorch fallback
    uses at most one sample of temporary pixels and keeps CUDA flags on the device.
    If an in-place operation fails after writing, retry with a fresh batch.
    Under tracing, `vmap` or `torch.compile` the flip is recorded as tensor operations with one batch
    of temporary pixels.

    Args:
        values (torch.Tensor): Writable CPU or CUDA raster with non-overlapping elements and shape
            `[B, ..., H, W]`, used outside autograd before the model reads the batch.
            Supports bool, uint8, signed integers and float16, bfloat16, float32, float64.
        plan (FlipPlan): One flag per sample on the same device. Construction and assignment use
            ordinary tensor references. If a raster is a view of the flags' storage, the plan takes
            a copy of the flags before flipping so that paired targets see the same decisions.
            `vmap` and `torch.compile` cannot tell, so they always take the copy.

    Returns:
        torch.Tensor: The original tensor. Channels and depth slices move together.

    Examples:
        >>> import torch
        >>> from albumentations.batch import apply_flip_, sample_flip
        >>> images = torch.arange(120).reshape(4, 2, 3, 5)
        >>> masks = images[:, 0].clone()
        >>> plan = sample_flip(batch_size=4, direction="horizontal", device="cpu", generator=torch.Generator())
        >>> _ = apply_flip_(images, plan)
        >>> _ = apply_flip_(masks, plan)
        >>> torch.equal(images[:, 0], masks)
        True

    """
    selected = plan.selected
    if values.dtype not in _FLIP_DTYPES or values.ndim < 3 or values.device.type not in {"cpu", "cuda"}:
        raise ValueError("Flip requires a CPU or CUDA raster with a supported dtype and shape [B, ..., H, W].")
    if selected.dtype != torch.bool or selected.shape != (values.shape[0],) or selected.device != values.device:
        raise ValueError("Flip selection must be a boolean vector on the batch device with one flag per sample.")
    dim = _flip_dim(plan.direction)
    if values.numel() == 0 or values.size(dim) == 1:
        return values

    # vmap and torch.compile cannot read storage addresses, so they always keep the flags apart from the raster.
    captured = is_captured()
    if (captured and (is_transformed() or torch.compiler.is_compiling())) or (
        values.untyped_storage().data_ptr() == selected.untyped_storage().data_ptr()
    ):
        plan.selected = selected = selected.clone()
    if captured:
        flags = selected.view((-1,) + (1,) * (values.ndim - 1))
        return values.copy_(torch.where(flags, values.flip((dim,)), values))
    if values.is_cuda:
        if try_flip(values, selected, dim):
            return values
        for index in range(values.size(0)):
            sample = values[index]
            torch.where(selected[index], sample.flip((dim,)), sample, out=sample)
    else:
        for index in compress(range(values.size(0)), tensor_to_numpy_storage(selected).data):
            sample = values[index]
            sample.copy_(sample.flip((dim,)))
    return values
