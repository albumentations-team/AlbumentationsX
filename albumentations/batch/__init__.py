"""Operations on collated PyTorch batches."""

from .cutmix import CutMixPlan, apply_cutmix, sample_cutmix
from .erasing import ErasingPlan, apply_erasing, sample_coarse_dropout, sample_erasing
from .flip import FlipPlan, apply_flip_, sample_flip
from .mixup import MixUpPlan, apply_mixup, sample_mixup
from .normalization import InputNormalizer

__all__ = [
    "CutMixPlan",
    "ErasingPlan",
    "FlipPlan",
    "InputNormalizer",
    "MixUpPlan",
    "apply_cutmix",
    "apply_erasing",
    "apply_flip_",
    "apply_mixup",
    "sample_coarse_dropout",
    "sample_cutmix",
    "sample_erasing",
    "sample_flip",
    "sample_mixup",
]
