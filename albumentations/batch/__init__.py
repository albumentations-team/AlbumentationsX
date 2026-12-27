"""Operations on collated PyTorch batches."""

from .brightness_contrast import BrightnessContrastPlan, apply_brightness_contrast, sample_brightness_contrast
from .cutmix import CutMixPlan, apply_cutmix, sample_cutmix
from .d4 import D4_ELEMENTS, D4Element, D4Plan, apply_d4, sample_d4
from .erasing import ErasingPlan, apply_erasing, sample_coarse_dropout, sample_erasing
from .flip import FlipPlan, apply_flip_, sample_flip
from .gamma import GammaPlan, apply_gamma, sample_gamma
from .mixup import MixUpPlan, apply_mixup, sample_mixup
from .normalization import InputNormalizer
from .random_resized_crop import RandomResizedCropPlan, apply_random_resized_crop, sample_random_resized_crop
from .uint8 import (
    InvertPlan,
    PosterizePlan,
    SolarizePlan,
    apply_invert,
    apply_posterize,
    apply_solarize,
    sample_invert,
    sample_posterize,
    sample_solarize,
)

__all__ = [
    "D4_ELEMENTS",
    "BrightnessContrastPlan",
    "CutMixPlan",
    "D4Element",
    "D4Plan",
    "ErasingPlan",
    "FlipPlan",
    "GammaPlan",
    "InputNormalizer",
    "InvertPlan",
    "MixUpPlan",
    "PosterizePlan",
    "RandomResizedCropPlan",
    "SolarizePlan",
    "apply_brightness_contrast",
    "apply_cutmix",
    "apply_d4",
    "apply_erasing",
    "apply_flip_",
    "apply_gamma",
    "apply_invert",
    "apply_mixup",
    "apply_posterize",
    "apply_random_resized_crop",
    "apply_solarize",
    "sample_brightness_contrast",
    "sample_coarse_dropout",
    "sample_cutmix",
    "sample_d4",
    "sample_erasing",
    "sample_flip",
    "sample_gamma",
    "sample_invert",
    "sample_mixup",
    "sample_posterize",
    "sample_random_resized_crop",
    "sample_solarize",
]
