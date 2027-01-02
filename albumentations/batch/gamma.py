"""Sample and replay gamma correction for collated PyTorch images and volumes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import torch
from albucore import apply_uint8_lut
from albucore.tensor_bridge import numpy_to_tensor_storage, tensor_to_numpy_storage
from torch.autograd import forward_ad
from torch.utils.dlpack import from_dlpack

from ._capture import is_captured
from ._sampling import _cuda_sampling

if TYPE_CHECKING:
    from types import ModuleType

_IMAGE_RANK = 4
_BATCH_RANKS = (_IMAGE_RANK, 5)
_FLOAT32_MAX = torch.finfo(torch.float32).max
_PLAIN_NUMBERS = (float, int)
_DEFAULT_GAMMA_RANGE = (80, 120)
# 256 entries per table: more tables than this put the last entry past int32.
_MAX_INT32_TABLES = (torch.iinfo(torch.int32).max + 1) // 256
_CUDA_DEVICES: dict[int, torch.device] = {}
# Below 2 MiB of input elements, direct broadcast pow is competitive with launching the custom half kernel.
_HALF_MIN_ELEMENTS = 2 * 1024 * 1024 // 2


def _cuda_device(index: int) -> torch.device:
    device = _CUDA_DEVICES.get(index)
    if device is None:
        device = torch.device("cuda", index)
        _CUDA_DEVICES[index] = device
    return device


def _cuda_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


@dataclass(frozen=True, slots=True, eq=False)
class GammaPlan:
    """One finite positive float32 exponent per image or volume in a vector of shape (B,). An exponent of 1 skips it."""

    exponents: torch.Tensor


def _sampling_default(device: torch.device | str, generator: torch.Generator) -> torch.Generator:
    if not isinstance(generator, torch.Generator):
        raise TypeError("Gamma sampling requires an explicit torch.Generator.")
    actual = generator.device
    if actual.type != "cuda":
        if actual.type != "cpu" or torch.device(device).type != "cpu":
            raise ValueError("Gamma requires a generator on the batch's CPU or CUDA device.")
        return torch.default_generator
    index = _cuda_index(actual)
    if device != actual:
        target = torch.device(device)
        # torch.device can narrow an explicit ordinal, e.g. cuda:256 becomes cuda:0.
        if (
            target.type != "cuda"
            or _cuda_index(target) != index
            or (isinstance(device, str) and ":" in device and device != f"cuda:{index}")
        ):
            raise ValueError("Gamma generator and batch must use the same CUDA device.")
    if not torch.cuda.default_generators:
        # Creating a generator with an explicit ordinal need not initialize the Python defaults.
        torch.cuda.init()
    return torch.cuda.default_generators[index]


def _scalar_probability(value: object, device: torch.device) -> float | np.longdouble:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" and (
            value.device.type != device.type or _cuda_index(value.device) != _cuda_index(device)
        ):
            raise ValueError("Gamma requires a scalar probability on the CPU or the batch device.")
        if value.ndim == 0 and not value.is_complex():
            return float(value.item())
    elif isinstance(value, (np.ndarray, np.generic)) and value.ndim == 0 and value.dtype.kind in "biuf":
        # NumPy preserves longdouble here. Narrowing can turn an interior probability into an endpoint.
        return value.item()
    raise ValueError("Gamma requires a real scalar probability.")


def _bound_value(value: object) -> float | np.longdouble:
    if isinstance(value, (float, int)):
        return value
    if isinstance(value, torch.Tensor):
        if value.ndim == 0 and not value.is_complex() and not value.requires_grad:
            scalar = value.item()
            if isinstance(scalar, (int, float)):
                return scalar
    elif isinstance(value, (np.ndarray, np.generic)) and value.ndim == 0 and value.dtype.kind in "biuf":
        return value.item()
    raise ValueError("Gamma requires real scalar bounds without gradients.")


def _scaled_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = bounds
    if type(low) in _PLAIN_NUMBERS and type(high) in _PLAIN_NUMBERS and 1 <= low <= high <= _FLOAT32_MAX:
        return low / 100, high / 100
    low_value = _bound_value(low)
    high_value = _bound_value(high)
    if not 1 <= low_value <= high_value <= _FLOAT32_MAX:
        raise ValueError("Gamma requires 1 <= low <= high within float32 range.")
    # Scale validated scalar values in binary64 so mixed-dtype bounds cannot invert or re-launch device ops.
    return float(low_value) / 100, float(high_value) / 100


_DEFAULT_EXPONENT_RANGE = _scaled_bounds(_DEFAULT_GAMMA_RANGE)


def _mask_exponents(
    exponents: torch.Tensor, draws: torch.Tensor, threshold: float, device: torch.device | str, is_cuda: bool
) -> None:
    if is_cuda:
        if type(device) is torch.device and device.index is not None:
            cuda_index, cuda_dev = device.index, device
        else:
            cuda_index = exponents.get_device()
            cuda_dev = _cuda_device(cuda_index)
        module = _cuda_module(cuda_dev)
        if module is not None and module.select_exponents(
            exponents, draws, threshold, device=cuda_dev, index=cuda_index
        ):
            return
    exponents.masked_fill_(draws >= threshold, 1)


@_cuda_sampling
def _sample_cuda_draws(
    exponents: torch.Tensor,
    low: float,
    high: float,
    probability: float | np.longdouble,
    generator: torch.Generator,
) -> torch.Tensor | None:
    generator.graphsafe_set_state(generator.clone_state())
    exponents.uniform_(low, high, generator=generator)
    if probability < 1:
        return torch.rand(exponents.size(0), device=exponents.device, dtype=torch.float32, generator=generator)
    return None


def sample_gamma(
    *,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator,
    gamma_range: tuple[float, float] = _DEFAULT_GAMMA_RANGE,
    p: float = 0.5,
) -> GammaPlan:
    """Vary exposure independently across a batch of images or volumes. Each selected item uses the same power curve
    for all channels and depth slices.

    Args:
        batch_size (int): Number of images or volumes in the batch.
        device (torch.device | str): CPU or CUDA device of the batch and generator.
        generator (torch.Generator): Private generator for exponents and selection. The default generators,
            including the one returned by torch.manual_seed, are rejected. Before drawing on CUDA, the
            supplied generator takes a private copy of its current state. Other generators that shared
            the state stop following it. Validation errors and p=0 leave these links intact.
            If CUDA sampling fails after a draw, that draw remains consumed.
            Serialize other uses of the same CUDA generator outside the RGB shift, gain and gamma samplers.
        gamma_range (tuple[float, float]): Ordered bounds in the same units as RandomGamma. Divide by 100 for
            the uniform exponent range. Both must be real scalars without gradients, at least 1
            and within float32 range. Defaults to (80, 120).
        p (float): Scalar probability of adjusting each item, in [0, 1]. Scalar tensors must be on the CPU
            or the batch device. Zero consumes no random numbers. Defaults to 0.5.

    Returns:
        GammaPlan: Exponents on the requested device, with 1 for unselected items.

    Raises:
        ValueError: If the batch size, range, probability or generator device is invalid or the generator is global.
        TypeError: If the generator is missing or has the wrong type.
        RuntimeError: If a callback during a CUDA draw for RGB shifts, gains or gamma requests another
            such draw on the same thread, even with a different generator.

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
    # A matching explicit device needs neither parsing nor a current-device query.
    if (
        type(device) is torch.device
        and device.type == "cuda"
        and device.index is not None
        and type(generator) is torch.Generator
        and generator.device == device
        and torch.cuda.default_generators
    ):
        default = torch.cuda.default_generators[device.index]
    else:
        default = _sampling_default(device, generator)
    if generator is default:
        raise ValueError("Gamma sampling requires a private torch.Generator.")
    probability = p if isinstance(p, (float, int)) else _scalar_probability(p, generator.device)
    if not 0 <= probability <= 1:
        raise ValueError("Gamma requires a scalar probability in [0, 1].")
    # Only the immutable default can skip scalar validation without inspecting user values.
    low, high = _DEFAULT_EXPONENT_RANGE if gamma_range is _DEFAULT_GAMMA_RANGE else _scaled_bounds(gamma_range)

    exponents = torch.empty(batch_size, device=device, dtype=torch.float32)
    if probability == 0:
        return GammaPlan(exponents.fill_(1))
    if default is not torch.default_generator:
        draws = _sample_cuda_draws(exponents, low, high, probability, generator)
        if draws is not None:
            _mask_exponents(exponents, draws, float(probability), device, True)
        return GammaPlan(exponents)
    exponents.uniform_(low, high, generator=generator)
    if probability < 1:
        draws = torch.rand(batch_size, device=device, dtype=torch.float32, generator=generator)
        exponents.masked_fill_(draws >= float(probability), 1)
    return GammaPlan(exponents)


def _primal(tensor: torch.Tensor) -> torch.Tensor:
    # A forward derivative can exist without reverse gradients. Outside a dual level, reuse the tensor.
    return tensor.detach() if tensor.requires_grad else forward_ad.unpack_dual(tensor).primal


def apply_gamma(values: torch.Tensor, plan: GammaPlan) -> torch.Tensor:
    """Brighten or darken midtones with one power curve per image or volume. Reuse the plan on another batch to match
    exposure across paired views.

    The curve is `x ** exponent` on [0, 1]. For uint8, divide by 255 first, then multiply by 255 and truncate.
    An exponent below 1 brightens midtones and an exponent above 1 darkens them.

    Args:
        values (torch.Tensor): CPU or CUDA images [B, C, H, W] or volumes [B, C, D, H, W].
            Use uint8 in [0, 255] or float16/float32 in [0, 1].
        plan (GammaPlan): One positive float32 exponent per batch item on the same device.
            All channels and depth slices of an item share its exponent. Manually constructed plans
            must supply finite, strictly positive exponents; apply_gamma validates only metadata
            to avoid CUDA host-device synchronization.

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
    rank = values.ndim
    is_cuda = values.is_cuda
    if (
        rank not in _BATCH_RANKS
        or (dtype is not torch.float32 and dtype is not torch.float16 and dtype is not torch.uint8)
        or not (is_cuda or values.device.type == "cpu")
    ):
        raise ValueError("Gamma requires a uint8, float16 or float32 BCHW or BCDHW batch on CPU or CUDA.")
    exponents = plan.exponents
    device_index = values.get_device() if is_cuda else -1
    compatible_device = (
        exponents.is_cuda and exponents.get_device() == device_index if is_cuda else exponents.device == values.device
    )
    if (
        exponents.ndim != 1
        or exponents.size(0) != values.size(0)
        or exponents.dtype is not torch.float32
        or not compatible_device
    ):
        raise ValueError("Gamma requires one float32 exponent per batch item on the batch device.")
    # Follow unpack_dual's default level. Fall back to the public API if Torch changes this signal.
    if values.requires_grad or exponents.requires_grad or getattr(forward_ad, "_current_level", None) != -1:
        values = _primal(values)
        exponents = _primal(exponents)
    elements = values.numel()
    if not elements:
        return values.clone()
    if dtype is torch.uint8:
        return _apply_uint8(values, exponents, device_index if is_cuda else None)
    if dtype is torch.float16:
        return _apply_half(values, exponents, rank, is_cuda, device_index, elements)
    return values.pow(_broadcast_exponents(exponents, rank))


def _broadcast_exponents(exponents: torch.Tensor, rank: int) -> torch.Tensor:
    return exponents.view(-1, 1, 1, 1) if rank == _IMAGE_RANK else exponents.view(-1, 1, 1, 1, 1)


def _apply_half(
    values: torch.Tensor, exponents: torch.Tensor, rank: int, is_cuda: bool, device_index: int, elements: int
) -> torch.Tensor:
    if is_captured():
        return values.pow(_broadcast_exponents(exponents, rank)).to(values.dtype)
    if not is_cuda:
        return _apply_cpu_half(values, exponents)
    if (
        elements >= _HALF_MIN_ELEMENTS
        and values.is_contiguous()
        and exponents.is_contiguous()
        and not values.is_neg()
        and not exponents.is_neg()
    ):
        cuda_dev = _cuda_device(device_index)
        module = _cuda_module(cuda_dev)
        if (
            module is not None
            and (output := module.apply_half(values, exponents, device=cuda_dev, index=device_index, elements=elements))
            is not None
        ):
            return output
    return torch.pow(values, _broadcast_exponents(exponents, rank), out=torch.empty_like(values))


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


def _apply_uint8(values: torch.Tensor, exponents: torch.Tensor, device_index: int | None = None) -> torch.Tensor:
    if is_captured():
        # One int32 index per pixel into all tables at once: half the memory of gather, and any batch size.
        index_dtype = torch.int32 if values.size(0) <= _MAX_INT32_TABLES else torch.int64
        offsets = torch.arange(values.size(0), device=values.device, dtype=index_dtype).mul_(256)
        indices = values.reshape(values.size(0), -1).to(index_dtype, copy=True).add_(offsets.view(-1, 1))
        return _uint8_tables(values, exponents).reshape(-1).index_select(0, indices.view(-1)).view(values.shape)
    if values.is_cuda and values.is_contiguous():
        idx = values.get_device() if device_index is None else device_index
        cuda_dev = _cuda_device(idx)
        module = _cuda_module(cuda_dev)
        if (
            module is not None
            and (output := module.apply_tables(values, exponents, device=cuda_dev, index=idx)) is not None
        ):
            return output
    return _apply_uint8_portable(values, exponents)


def _uint8_tables(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    codes = torch.arange(256, device=values.device, dtype=torch.float64)
    powers = exponents.view(-1, 1)
    # Even a double-precision power can land just below an integer at exponent 1.
    return torch.where(powers == 1, codes, (codes / 255).pow(powers).mul_(255)).byte()


def _apply_uint8_portable(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    tables = _uint8_tables(values, exponents)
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
