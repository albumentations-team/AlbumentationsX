"""Sample and replay gamma correction for collated PyTorch images and volumes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch
from albucore import apply_uint8_lut
from albucore.tensor_bridge import numpy_to_tensor_storage, tensor_to_numpy_storage
from torch.autograd.forward_ad import unpack_dual
from torch.utils.dlpack import from_dlpack

if TYPE_CHECKING:
    from types import ModuleType

_IMAGE_RANK = 4
_BATCH_RANKS = (_IMAGE_RANK, 5)
_IMAGE_DTYPES = (torch.uint8, torch.float16, torch.float32)
_FLOAT32_MAX = torch.finfo(torch.float32).max


def _cuda_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


@dataclass(frozen=True, slots=True, eq=False)
class GammaPlan:
    """One finite positive float32 exponent per image or volume in a vector of shape (B,). An exponent of 1 skips it."""

    exponents: torch.Tensor


def sample_gamma(
    *,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator,
    gamma_range: tuple[float, float] = (80, 120),
    p: float = 0.5,
) -> GammaPlan:
    """Vary exposure independently across a batch of images or volumes. Each selected item uses the same power curve
    for all channels and depth slices.

    Args:
        batch_size (int): Number of images or volumes in the batch.
        device (torch.device | str): CPU or CUDA device of the batch and generator.
        generator (torch.Generator): Generator used for both selection and exponents.
        gamma_range (tuple[float, float]): Ordered bounds in the same units as RandomGamma. Divide by 100 for
            the uniform exponent range. Both bounds must be at least 1 and fit in float32. Defaults to (80, 120).
        p (float): Scalar probability of adjusting each item, in [0, 1]. Defaults to 0.5.

    Returns:
        GammaPlan: Exponents on the requested device, with 1 for unselected items.

    Raises:
        ValueError: If the batch size, range, probability or generator device is invalid.
        TypeError: If the generator is missing or has the wrong type.

    Examples:
        >>> import torch
        >>> from albumentations.batch import sample_gamma
        >>> rng = torch.Generator().manual_seed(137)
        >>> plan = sample_gamma(batch_size=4, device="cpu", generator=rng, gamma_range=(50, 150))
        >>> plan.exponents.shape
        torch.Size([4])

    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("Gamma requires a positive batch size.")
    low, high = gamma_range
    # A one-element tensor can pass a truth check and later broadcast the selection mask.
    if not 1 <= low <= high <= _FLOAT32_MAX or getattr(p, "ndim", 0) != 0 or not 0 <= p <= 1:
        raise ValueError("Gamma requires 1 <= low <= high within float32 range and scalar 0 <= p <= 1.")
    if not isinstance(generator, torch.Generator):
        raise TypeError("Gamma sampling requires an explicit torch.Generator.")
    target = torch.device(device)
    if target.type not in {"cpu", "cuda"} or generator.device.type != target.type:
        raise ValueError("Gamma requires a generator on the batch's CPU or CUDA device.")
    if target.type == "cuda":
        index = _cuda_index(generator.device)
        # torch.device can narrow an explicit ordinal, e.g. cuda:256 becomes cuda:0.
        if _cuda_index(target) != index or (isinstance(device, str) and ":" in device and device != f"cuda:{index}"):
            raise ValueError("Gamma generator and batch must use the same CUDA device.")

    exponents = torch.empty(batch_size, device=target, dtype=torch.float32)
    if p == 0:
        return GammaPlan(exponents.fill_(1))
    exponents.uniform_(low / 100, high / 100, generator=generator)
    if p < 1:
        draws = torch.rand(batch_size, device=target, dtype=torch.float32, generator=generator)
        exponents.masked_fill_(draws >= p, 1)
    return GammaPlan(exponents)


def _primal(tensor: torch.Tensor) -> torch.Tensor:
    # A forward derivative can exist without reverse gradients. Outside a dual level, reuse the tensor.
    return tensor.detach() if tensor.requires_grad else unpack_dual(tensor).primal


def apply_gamma(values: torch.Tensor, plan: GammaPlan) -> torch.Tensor:
    """Brighten or darken midtones with one power curve per image or volume. Reuse the plan on another batch to match
    exposure across paired views.

    The curve is `x ** exponent` on [0, 1]. For uint8, divide by 255 first, then multiply by 255 and truncate.
    An exponent below 1 brightens midtones and an exponent above 1 darkens them.

    Args:
        values (torch.Tensor): CPU or CUDA images [B, C, H, W] or volumes [B, C, D, H, W].
            Use uint8 in [0, 255] or float16/float32 in [0, 1].
        plan (GammaPlan): One positive float32 exponent per batch item on the same device.
            All channels and depth slices of an item share its exponent.

    Returns:
        torch.Tensor: A new tensor outside autograd with the input shape, dtype and device.

    Raises:
        ValueError: If the batch rank, dtype, device or plan metadata is incompatible.

    Examples:
        >>> import torch
        >>> from albumentations.batch import GammaPlan, apply_gamma
        >>> images = torch.full((2, 3, 8, 8), 0.5)
        >>> plan = GammaPlan(torch.tensor([1.0, 2.0]))
        >>> apply_gamma(images, plan)[:, 0, 0, 0].tolist()
        [0.5, 0.25]
        >>> volumes = torch.full((2, 3, 2, 8, 8), 0.5)
        >>> apply_gamma(volumes, plan)[:, 0, :, 0, 0].tolist()
        [[0.5, 0.5], [0.25, 0.25]]

    """
    dtype = values.dtype
    device = values.device
    rank = values.ndim
    if rank not in _BATCH_RANKS or dtype not in _IMAGE_DTYPES or device.type not in {"cpu", "cuda"}:
        raise ValueError("Gamma requires a uint8, float16 or float32 BCHW or BCDHW batch on CPU or CUDA.")
    exponents = plan.exponents
    if exponents.shape != (values.size(0),) or exponents.dtype != torch.float32 or exponents.device != device:
        raise ValueError("Gamma requires one float32 exponent per batch item on the batch device.")
    if dtype != torch.uint8:
        values = _primal(values)
    exponents = _primal(exponents)
    if values.numel() == 0:
        return values.clone()
    if dtype == torch.uint8:
        return _apply_uint8(values, exponents)
    if dtype == torch.float16 and device.type == "cpu":
        return _apply_cpu_half(values, exponents)
    powers = exponents.view(-1, 1, 1, 1) if rank == _IMAGE_RANK else exponents.view(-1, 1, 1, 1, 1)
    if dtype == torch.float32:
        return values.pow(powers)
    # Let CUDA promote each element for pow without materializing an FP32 image batch.
    return torch.pow(values, powers, out=torch.empty_like(values))


def _apply_cpu_half(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    # Mixed-dtype CPU pow promotes both input and output to FP32. Widen only one image at a time.
    output = torch.empty_like(values)
    for image, exponent, result in zip(values, exponents.tolist(), output, strict=True):
        result.copy_(image if exponent == 1 else image.float().pow_(exponent))
    return output


@cache
def _cuda_module(device: torch.device) -> ModuleType | None:
    if torch.version.cuda is None:
        return None
    from . import _gamma_cuda

    return _gamma_cuda if _gamma_cuda.get_runtime(device) is not None else None


def _apply_uint8(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    if values.is_cuda and values.is_contiguous():
        module = _cuda_module(values.device)
        if module is not None and (output := module.apply_tables(values, exponents)) is not None:
            return output
    return _apply_uint8_portable(values, exponents)


def _apply_uint8_portable(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    codes = torch.arange(256, device=values.device, dtype=torch.float64)
    powers = exponents.view(-1, 1)
    # Even a double-precision power can land just below an integer at exponent 1.
    tables = torch.where(powers == 1, codes, (codes / 255).pow(powers).mul_(255)).byte()
    # The CPU NumPy bridge cannot expose a view with a lazy negative bit.
    if not values.is_cuda and not values.is_neg():
        # The CPU capsule shares bytes without a device lookup. Only its storage wrapper loses resizability.
        pixels = tensor_to_numpy_storage(from_dlpack(values.__dlpack__()))
        return numpy_to_tensor_storage(apply_uint8_lut(pixels, tensor_to_numpy_storage(tables)))

    # PyTorch requires wide indices. Keep only one image's indices live at a time.
    output = torch.empty_like(values, memory_format=torch.contiguous_format)
    for image, table, result in zip(values, tables, output, strict=True):
        torch.index_select(table, 0, image.reshape(-1).int(), out=result.view(-1))
    return output


__all__ = ["GammaPlan", "apply_gamma", "sample_gamma"]
