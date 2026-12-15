"""Operations on collated PyTorch batches."""

from .cutmix import CutMixPlan, apply_cutmix, sample_cutmix
from .d4 import D4_ELEMENTS, D4Element, D4Plan, apply_d4, sample_d4
from .erasing import ErasingPlan, apply_erasing, sample_coarse_dropout, sample_erasing
from .flip import FlipPlan, apply_flip_, sample_flip
from .mixup import MixUpPlan, apply_mixup, sample_mixup
from .normalization import InputNormalizer

__all__ = [
    "D4_ELEMENTS",
    "CutMixPlan",
    "D4Element",
    "D4Plan",
    "ErasingPlan",
    "FlipPlan",
    "InputNormalizer",
    "MixUpPlan",
    "apply_cutmix",
    "apply_d4",
    "apply_erasing",
    "apply_flip_",
    "apply_mixup",
    "sample_coarse_dropout",
    "sample_cutmix",
    "sample_d4",
    "sample_erasing",
    "sample_flip",
    "sample_mixup",
]
