"""Operations on collated PyTorch batches.

RGB shift, multiplicative noise and gamma serialize their CUDA draws across threads.
During a draw, a callback may sample on CPU or request a plan with p=0. A nested CUDA
draw from these samplers raises RuntimeError, even with a different generator. Never
wait in that callback for another thread to perform one of these draws.

Coordinate other uses of a shared generator yourself, including CPU sampling, other
batch operations such as flip, and direct PyTorch calls.
"""

from .brightness_contrast import BrightnessContrastPlan, apply_brightness_contrast, sample_brightness_contrast
from .cutmix import CutMixPlan, apply_cutmix, sample_cutmix
from .d4 import D4_ELEMENTS, D4Element, D4Plan, apply_d4, sample_d4
from .erasing import ErasingPlan, apply_erasing, sample_coarse_dropout, sample_erasing
from .flip import FlipPlan, apply_flip_, sample_flip
from .gain_bias import (
    MultiplicativeNoisePlan,
    RGBShiftPlan,
    apply_multiplicative_noise,
    apply_rgb_shift,
    sample_multiplicative_noise,
    sample_rgb_shift,
)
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
    "MultiplicativeNoisePlan",
    "PosterizePlan",
    "RGBShiftPlan",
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
    "apply_multiplicative_noise",
    "apply_posterize",
    "apply_random_resized_crop",
    "apply_rgb_shift",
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
    "sample_multiplicative_noise",
    "sample_posterize",
    "sample_random_resized_crop",
    "sample_rgb_shift",
    "sample_solarize",
]
