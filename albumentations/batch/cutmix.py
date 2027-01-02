"""Sample and apply CutMix plans for tensors with a leading batch axis."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch

from ._boxes import box_mask
from ._capture import is_captured
from ._sampling import _cuda_sampling, _is_cuda_generator
from .mixup import MixingMode, MixUpPlan, _sample_mixup_unlocked, _validate_mixing

if TYPE_CHECKING:
    from types import ModuleType

_CUDA_DTYPES = frozenset(
    {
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
_MIN_SPATIAL_DIMENSIONS = 3
_MAX_CUDA_BATCH_SIZE = 2**16 - 1


@dataclass(frozen=True)
class CutMixPlan(MixUpPlan):
    """MixUp donors and weights plus one pasted box per sample.

    `lambdas` already holds the share of each recipient that remains after its box is replaced, so the plan mixes
    labels with `apply_mixup`. `boxes` holds int32 rows of (top, bottom, left, right) with exclusive bottom and right;
    applying a plan pastes the intersection of each box with the image, so coordinates outside the image are clipped.
    """

    boxes: torch.Tensor


def _draw_cutmix(
    batch_size: int, alpha: float, device: torch.device, generator: torch.Generator, mode: MixingMode
) -> tuple[MixUpPlan, torch.Tensor]:
    plan = _sample_mixup_unlocked(batch_size, alpha, device, generator, mode)
    centers = torch.rand((1 if mode == "batch" else batch_size, 2), generator=generator, device=device)
    return plan, centers


_draw_cuda_cutmix = _cuda_sampling(_draw_cutmix)


def sample_cutmix(
    *,
    batch_size: int,
    alpha: float,
    height: int,
    width: int,
    device: torch.device,
    generator: torch.Generator,
    mode: MixingMode = "pair",
) -> CutMixPlan:
    """Draw donors and one box per sample whose area follows a Beta(alpha, alpha) draw.

    Args:
        batch_size (int): Number of samples in the batch.
        alpha (float): Finite positive concentration for the symmetric Beta distribution.
        height (int): Height of the images the plan will be applied to.
        width (int): Width of the images the plan will be applied to.
        device (torch.device): Device of the input batch and generator.
        generator (torch.Generator): Random generator used for pairing, weights and box centers.
        mode (MixingMode): "pair" swaps randomly paired samples with independent boxes,
            "element" permutes samples with independent boxes, and "batch" swaps randomly paired
            samples with one shared box. An unpaired sample keeps itself and an empty box.

    Returns:
        CutMixPlan: Donors, the surviving share of each recipient, and the clipped boxes.

    Raises:
        ValueError: If the image size is nonpositive or the mixing arguments are invalid.

    Examples:
        >>> import torch
        >>> from albumentations.batch import apply_cutmix, sample_cutmix
        >>> images = torch.arange(32.0).reshape(2, 1, 4, 4)
        >>> plan = sample_cutmix(
        ...     batch_size=2, alpha=1.0, height=4, width=4, device=torch.device("cpu"), generator=torch.Generator()
        ... )
        >>> apply_cutmix(images, plan).shape
        torch.Size([2, 1, 4, 4])

    """
    if height < 1 or width < 1:
        raise ValueError("CutMix requires a positive image height and width.")
    _validate_mixing(batch_size, alpha, mode)
    draw = _draw_cuda_cutmix if _is_cuda_generator(generator) else _draw_cutmix
    plan, centers = draw(batch_size, alpha, device, generator, mode)
    side = (1 - plan.lambdas).sqrt()
    centers = centers.expand(batch_size, 2)
    extent = torch.tensor([height, width], dtype=torch.float32, device=device)
    half = (side.unsqueeze(1) * extent / 2).floor()
    middle = (centers * extent).floor()
    low = (middle - half).clamp_min(0)
    high = torch.minimum(middle + half, extent)
    boxes = torch.stack((low[:, 0], high[:, 0], low[:, 1], high[:, 1]), dim=1).to(torch.int32)
    kept = 1 - ((high - low).prod(dim=1) / (height * width))
    return CutMixPlan(plan.permutation, kept, boxes)


@torch.no_grad()
def apply_cutmix(values: torch.Tensor, plan: CutMixPlan) -> torch.Tensor:
    """Replace each sample's box with the same box of its donor.

    CutMix runs outside autograd and leaves the input untouched.

    Args:
        values (torch.Tensor): Tensor shaped [B, ..., H, W] with at least three dimensions, such as BHW, BCHW or BCDHW.
        plan (CutMixPlan): Donor indices and boxes for every sample on the input device.

    Returns:
        torch.Tensor: A tensor with the input shape and dtype.

    Raises:
        ValueError: If the input has fewer than three dimensions or the plan lengths differ from the batch size.

    Examples:
        >>> import torch
        >>> from albumentations.batch import CutMixPlan, apply_cutmix
        >>> images = torch.tensor([[[0, 0, 0], [0, 0, 0]], [[1, 1, 1], [1, 1, 1]]])
        >>> boxes = torch.tensor([[0, 2, 0, 1], [0, 1, 1, 3]])
        >>> plan = CutMixPlan(torch.tensor([1, 0]), torch.tensor([0.5, 0.5]), boxes)
        >>> apply_cutmix(images, plan).tolist()
        [[[1, 0, 0], [1, 0, 0]], [[1, 0, 0], [1, 1, 1]]]

    """
    if values.ndim < _MIN_SPATIAL_DIMENSIONS or not (
        values.shape[0] == plan.permutation.shape[0] == plan.lambdas.shape[0] == plan.boxes.shape[0]
    ):
        raise ValueError("CutMix needs a [B, ..., H, W] batch and a plan with one donor and box per sample.")
    values = values.detach()
    if is_captured():
        # Indexing reads uint8 as a mask and rejects int8 and int16. int64 donors are not copied.
        return torch.where(box_mask(plan.boxes.unsqueeze(1), values), values[plan.permutation.long()], values)
    if (fused := _cutmix_with_cuda(values, plan)) is not None:
        return fused
    result = values.clone()
    boxes = plan.boxes.tolist()
    height, width = values.shape[-2:]
    for row, (donor, (top, bottom, left, right)) in enumerate(zip(plan.permutation.tolist(), boxes, strict=True)):
        rows, columns = slice(max(top, 0), min(bottom, height)), slice(max(left, 0), min(right, width))
        if rows.stop > rows.start and columns.stop > columns.start:
            result[row, ..., rows, columns] = values[donor, ..., rows, columns]
    return result


@cache
def _cuda_cutmix_module(device: torch.device) -> ModuleType | None:
    if sys.platform != "linux" or torch.version.cuda is None or torch.cuda.get_device_capability(device) < (8, 0):
        return None
    try:
        from . import _cutmix_cuda
    except ImportError:
        return None
    else:
        return _cutmix_cuda


def _cutmix_with_cuda(values: torch.Tensor, plan: CutMixPlan) -> torch.Tensor | None:
    """Paste every box in one fused kernel when the layout allows, else return None."""
    permutation, boxes = plan.permutation, plan.boxes
    if not (
        values.is_cuda
        and values.dtype in _CUDA_DTYPES
        and 0 < values.shape[0] <= _MAX_CUDA_BATCH_SIZE
        and values.numel() > 0
        and values.is_contiguous()
        and permutation.device == values.device
        and boxes.device == values.device
        and permutation.ndim == 1
        and permutation.dtype in (torch.int32, torch.int64)
        and permutation.is_contiguous()
        and boxes.shape == (values.shape[0], 4)
        and boxes.dtype is torch.int32
        and boxes.is_contiguous()
    ):
        return None
    module = _cuda_cutmix_module(values.device)
    if module is None:
        return None
    try:
        return module.cutmix(values, permutation, boxes)
    except module.COMPILATION_ERRORS:
        return None


__all__ = ["CutMixPlan", "apply_cutmix", "sample_cutmix"]
