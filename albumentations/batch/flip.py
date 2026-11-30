"""Horizontal and vertical flips of individual samples in a collated raster batch."""

from __future__ import annotations

from functools import cache
from importlib import import_module
from itertools import compress
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import torch
from torch._C._functorch import is_functorch_wrapped_tensor
from torch.compiler import is_compiling

if TYPE_CHECKING:
    from types import ModuleType

FlipDirection = Literal["horizontal", "vertical"]
_FLIP_DTYPES: Final = frozenset(
    {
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
)
_MAX_CUDA_SAMPLE_DIMS: Final = 25


def _flip_dim(direction: FlipDirection) -> int:
    if direction == "horizontal":
        return -1
    if direction == "vertical":
        return -2
    raise ValueError("Flip direction must be 'horizontal' or 'vertical'.")


class FlipPlan:
    """Share one flip decision per sample across images and masks, including targets that use different resolutions.

    Args:
        direction (FlipDirection): `"horizontal"` reflects width and `"vertical"` reflects height.
        selected (torch.Tensor): One-dimensional boolean selection on the batch device. The plan copies
            supplied flags on construction and on assignment to `plan.selected`. The returned view shares
            element edits with the plan. Rebinding the view with `set_` only changes that view.
            To replace the plan's flags or change their shape, assign to `plan.selected`.

    """

    __slots__ = ("_editable", "_selected", "direction")

    _editable: torch.Tensor | None
    _selected: torch.Tensor

    def __init__(self, direction: FlipDirection, selected: torch.Tensor) -> None:
        _flip_dim(direction)
        if selected.dtype != torch.bool or selected.ndim != 1:
            raise ValueError("Flip selection must be a one-dimensional boolean tensor.")
        self.direction = direction
        self.selected = selected

    @property
    def selected(self) -> torch.Tensor:
        """An editable view of the plan's owned selection."""
        if is_compiling():
            return self._selected.detach()
        view = self._editable
        if view is not None and view.is_set_to(self._selected):
            return view
        view = self._selected.detach()
        # vmap has no batching rule for is_set_to, so only cache views of ordinary tensors.
        if not is_functorch_wrapped_tensor(view):
            self._editable = view
        return view

    @selected.setter
    def selected(self, flags: torch.Tensor) -> None:
        self._selected = flags.clone(memory_format=torch.contiguous_format)
        self._editable = None

    @classmethod
    def _from_owned_selection(cls, direction: FlipDirection, selected: torch.Tensor) -> FlipPlan:
        self = cls.__new__(cls)
        self.direction = direction
        self._selected = selected
        self._editable = None
        return self


def _cuda_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


def _sampling_device(device: torch.device | str, source: torch.device) -> torch.device:
    if isinstance(device, str) and device.startswith("cuda:"):
        # torch.device("cuda:256") can wrap to cuda:0. Compare the original ordinal before parsing it.
        if source.type != "cuda" or device != f"cuda:{_cuda_index(source)}":
            raise ValueError("Flip generator and batch must use the same CUDA device.")
        return source
    target = device if isinstance(device, torch.device) else torch.device(device)
    if target.type not in {"cpu", "cuda"} or source.type != target.type:
        raise ValueError("Flip requires a generator on the batch's CPU or CUDA device.")
    if target.type == "cuda" and target != source and _cuda_index(target) != _cuda_index(source):
        raise ValueError("Flip generator and batch must use the same CUDA device.")
    return target


def sample_flip(
    *, batch_size: int, direction: FlipDirection, device: torch.device | str, generator: torch.Generator, p: float = 0.5
) -> FlipPlan:
    """Draw one horizontal or vertical flip decision per sample in a collated batch and reuse the plan across images
    and masks at different resolutions.

    Args:
        batch_size (int): Number of samples, including zero.
        direction (FlipDirection): `"horizontal"` or `"vertical"`.
        device (torch.device | str): CPU or CUDA device of the batch.
        generator (torch.Generator): Generator on the batch device. Each nonempty call draws one uniform
            value per sample, including at probabilities zero and one.
        p (float): Probability of flipping each sample, in [0, 1]. Defaults to 0.5.

    Returns:
        FlipPlan: Sampled decisions for reuse with any compatible raster target.

    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 0:
        raise ValueError("Flip batch size must be a nonnegative integer.")
    _flip_dim(direction)
    if not 0 <= p <= 1:
        raise ValueError("Flip probability must be between zero and one.")
    if not isinstance(generator, torch.Generator):
        raise TypeError("Flip sampling requires an explicit torch.Generator.")
    target = _sampling_device(device, generator.device)
    selected = torch.rand(batch_size, device=target, generator=generator) < p
    return FlipPlan._from_owned_selection(direction, selected)  # noqa: SLF001 -- the sampler owns this fresh mask


@cache
def _cuda_flip_backend(device: torch.device) -> ModuleType | None:
    try:
        if torch.version.cuda is None or torch.cuda.get_device_capability(device) < (8, 0):
            return None
        return import_module("albumentations.batch._flip_cuda")
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError):
        return None


def _flip_pytorch_cuda(values: torch.Tensor, selected: torch.Tensor, dim: int) -> None:
    # CUDA flip and where accept at most 25 uncoalesced sample axes. Slice a middle axis to preserve B and H/W.
    if values.ndim > _MAX_CUDA_SAMPLE_DIMS + 1:
        for index in range(values.size(1)):
            _flip_pytorch_cuda(values.select(1, index), selected, dim)
        return
    for index in range(values.size(0)):
        sample = values[index]
        torch.where(selected[index], sample.flip((dim,)), sample, out=sample)


def _flip_selected(values: torch.Tensor, selected: torch.Tensor, dim: int) -> None:
    if (
        values.is_cuda
        and values.is_contiguous()
        and selected.is_contiguous()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()  # noqa: SLF001 - transforms may lack addressable storage.
    ):
        backend = _cuda_flip_backend(values.device)
        if backend is not None and backend.try_flip(values, selected, dim):
            return

    if values.ndim > _MAX_CUDA_SAMPLE_DIMS + 1:
        # Drop singleton middle axes before splitting CUDA samples or exceeding the CPU flip rank limit.
        middle = (size for size in values.shape[1:-2] if size != 1)
        values = values.view(values.size(0), *middle, *values.shape[-2:])

    if values.is_cuda:
        _flip_pytorch_cuda(values, selected, dim)
    else:
        indices = range(values.size(0))
        # Eager CPU flags can share a buffer with NumPy. Compiled tensors may lack a data pointer.
        flags = (
            (selected[index] for index in indices)
            if torch.compiler.is_compiling()
            else np.from_dlpack(selected, copy=False).data
        )
        for index in compress(indices, flags):
            sample = values[index]
            sample.copy_(sample.flip((dim,)))


def apply_flip_(values: torch.Tensor, plan: FlipPlan) -> torch.Tensor:
    """Flip selected samples in place across the last axis (horizontal) or penultimate axis (vertical).

    Contiguous CUDA inputs can use Triton to swap selected pixels in place. The PyTorch CUDA path
    uses at most one sample of temporary pixel storage and tests the selection on the device. On CPU only selected
    samples are flipped.
    If execution fails after writes begin, the tensor may be partially flipped. Discard the affected
    batch and retry with fresh inputs.

    Args:
        values (torch.Tensor): Writable strided CPU or CUDA raster of shape `[B, ..., H, W]` with
            non-overlapping elements, used before the model reads the batch and outside autograd.
            Supports bool, uint8, signed integers and float16, bfloat16, float32, float64.
        plan (FlipPlan): Reusable selection on the same device with one decision per sample.

    Returns:
        torch.Tensor: The original object. All channels and slices of a selected sample move together.

    Examples:
        >>> import torch
        >>> from albumentations.batch import apply_flip_, sample_flip
        >>> images = torch.arange(120).reshape(4, 2, 3, 5)
        >>> masks = images[:, 0].clone()
        >>> generator = torch.Generator(device=images.device).manual_seed(137)
        >>> for direction, p in (("horizontal", 0.5), ("vertical", 0.2)):
        ...     plan = sample_flip(batch_size=4, direction=direction, device=images.device, generator=generator, p=p)
        ...     _ = apply_flip_(images, plan)
        ...     _ = apply_flip_(masks, plan)
        >>> torch.equal(images[:, 0], masks)
        True

    """
    if not isinstance(plan, FlipPlan):
        raise ValueError("In-place flips require a FlipPlan.")  # noqa: TRY004
    selected = plan._selected  # noqa: SLF001 -- use the owned flags without exposing a public view.
    shape, device = values.shape, values.device
    if values.dtype not in _FLIP_DTYPES or len(shape) < 3 or device.type not in {"cpu", "cuda"}:
        raise ValueError("Flip values must be a CPU or CUDA raster with a supported dtype and shape [B, ..., H, W].")
    if selected.dtype != torch.bool or selected.shape != (shape[0],) or selected.device != device:
        raise ValueError("Flip selection must be a boolean vector on the batch device with one flag per sample.")
    dim = _flip_dim(plan.direction)
    if values.numel() and shape[dim] > 1:
        _flip_selected(values, selected, dim)
    return values
