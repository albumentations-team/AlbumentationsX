"""Basic color, tone, histogram, brightness, and contrast transforms."""

from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, cast

import torch
from albucore import ImageInputT
from numpy.typing import NDArray

from albumentations.augmentations.utils import has_supported_channels, warn_unchanged
from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import (
    SampledParams,
    TargetParams,
    TargetSet,
    TargetView,
    requirements_for_views,
)

from ._color_shared import (
    NUM_RGB_CHANNELS,
    PAIR,
    SEVEN,
    AfterValidator,
    BaseTransformInitSchema,
    Field,
    ImageOnlyTransform,
    Self,
    VolumeType,
    albucore,
    check_range_bounds,
    field_validator,
    fpixel,
    model_validator,
    nondecreasing,
    np,
)


def _equalize_mask_input(view: TargetView) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Return the image unit Equalize will receive when it applies a target."""
    if view.canonical_type not in {"images", "volume", "volumes"}:
        return view.value
    if view.canonical_type == "volumes":
        if view.value.shape[0] == 0:
            return np.empty(view.value.shape[2:], dtype=view.value.dtype)
        if view.value.shape[1] == 0:
            return np.empty(view.value.shape[2:], dtype=view.value.dtype)
        return view.value[0, 0]
    if view.value.shape[0] == 0:
        return np.empty(view.value.shape[1:], dtype=view.value.dtype)
    return view.value[0]


def _volume_collection_exposure_gains(
    volumes: np.ndarray,
    target_mean: float,
    gain_range: tuple[float, float] | None,
) -> np.ndarray:
    """Compute one per-depth gain shared by every member of a volume collection."""
    item_count, depth, height, width, channels = volumes.shape
    if item_count == 0:
        return np.ones(depth, dtype=np.float32)

    # Integer accumulation of uint8 is exact and faster than summing through float64.
    sums = np.sum(volumes, axis=(0, 2, 3, 4), dtype=np.int64 if volumes.dtype == np.uint8 else np.float64).astype(
        np.float64, copy=False
    )
    normalized_means = sums / (item_count * height * width * channels * albucore.MAX_VALUES_BY_DTYPE[volumes.dtype])
    gains = target_mean / np.maximum(normalized_means, 1e-6)
    if gain_range is not None:
        np.clip(gains, gain_range[0], gain_range[1], out=gains)
    return gains.astype(np.float32)


class RandomToneCurve(ImageOnlyTransform):
    """Randomly warp image tone curves to create natural nonlinear changes in contrast, brightness, and tonal
    distribution for realistic exposure variation.

    This transform applies a random S-curve to the image's tone curve, adjusting the brightness and contrast
    in a non-linear manner. It can be applied to the entire image or to each channel separately.

    Args:
        scale (float): Standard deviation of the normal distributions used to sample the two inner control
            ordinates that modify the image's curve. Values should be in range [0, 1].
            Higher values will result in more dramatic changes to the image. Default: 0.1
        per_channel (bool): If True, the tone curve will be applied to each channel of the input image separately,
            which can lead to color distortion. If False, the same curve is applied to all channels,
            preserving the original color relationships. Default: False
        p (float): Probability of applying the transform. Default: 0.5

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        Any

    Note:
        - This transform modifies the image's histogram by applying a smooth, S-shaped curve to it.
        - The S-curve is defined by sampling the two inner control ordinates of a cubic Bézier curve.
        - Float32 images use continuous curve evaluation, while uint8 images use a 256-entry lookup table.
        - When per_channel is False, the same curve is applied to all channels, maintaining color balance.
        - When per_channel is True, different curves are applied to each channel, which can create color shifts.
        - This transform can be used to adjust image contrast and brightness in a more natural way than linear
            transforms.
        - The effect can range from subtle contrast adjustments to more dramatic "vintage" or "faded" looks.

    Mathematical Formulation:
        1. The two inner control ordinates start at 0.25 and 0.75.
        2. Their values are sampled independently from normal distributions centered at 0.25 and 0.75, with
           standard deviation given by `scale`, then clipped to [0, 1].
        3. Together with fixed endpoint ordinates 0 and 1, they define the scalar cubic Bézier function `y(t)`;
           the normalized input intensity is used directly as `t`.
        4. The function is evaluated continuously for float32 images and through a lookup table for uint8 images:
           new_intensity = curve(original_intensity)

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

        # Apply a random tone curve to all channels together
        >>> transform = A.RandomToneCurve(scale=0.1, per_channel=False, p=1.0)
        >>> augmented_image = transform(image=image)['image']

        # Apply random tone curves to each channel separately
        >>> transform = A.RandomToneCurve(scale=0.2, per_channel=True, p=1.0)
        >>> augmented_image = transform(image=image)['image']

    References:
        - "What Else Can Fool Deep Learning? Addressing Color Constancy Errors on Deep Neural Network Performance":
          https://arxiv.org/abs/1912.06960
        - Bézier curve: https://en.wikipedia.org/wiki/B%C3%A9zier_curve#Cubic_B%C3%A9zier_curves
        - Tone mapping: https://en.wikipedia.org/wiki/Tone_mapping

    """

    class InitSchema(BaseTransformInitSchema):
        scale: float = Field(
            ge=0,
            le=1,
        )
        per_channel: bool

    def __init__(
        self,
        scale: float = 0.1,
        per_channel: bool = False,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.scale = scale
        self.per_channel = per_channel

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        low_y: float | np.ndarray,
        high_y: float | np.ndarray,
        num_channels: int,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fpixel.move_tone_curve(img, low_y, high_y, num_channels)

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        low_y: float | np.ndarray,
        high_y: float | np.ndarray,
        num_channels: int,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fpixel.move_tone_curve(images, low_y, high_y, num_channels)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        sampling.applied_overrides["scale"] = self.scale
        groups: list[TargetParams] = []
        for views in targets.group_image_like_by(lambda view: view.descriptor.channels):
            view = views[0]
            num_channels = view.descriptor.channels or 1
            if self.per_channel and num_channels != 1:
                low_y: float | np.ndarray = np.clip(
                    sampling.random_generator.normal(loc=0.25, scale=self.scale, size=(num_channels,)),
                    0,
                    1,
                )
                high_y: float | np.ndarray = np.clip(
                    sampling.random_generator.normal(loc=0.75, scale=self.scale, size=(num_channels,)),
                    0,
                    1,
                )
            else:
                low_y = min(max(sampling.random_generator.normal(loc=0.25, scale=self.scale), 0.0), 1.0)
                high_y = min(max(sampling.random_generator.normal(loc=0.75, scale=self.scale), 0.0), 1.0)
            groups.append(
                TargetParams(
                    targets=tuple(target.name for target in views),
                    params={"low_y": low_y, "high_y": high_y, "num_channels": num_channels},
                    requirements=requirements_for_views(views, channels=True),
                ),
            )
        return SampledParams(params={}, target_params=tuple(groups))


class HueSaturationValue(ImageOnlyTransform):
    """Randomly shift hue, saturation, and value (HSV). Separate ranges per channel. Common
    for color augmentation in classification.

    This transform adjusts the HSV (Hue, Saturation, Value) channels of an input RGB image.
    It allows for independent control over each channel, providing a wide range of color
    and brightness modifications.

    Args:
        hue_shift_range (tuple[float, float]): Range for changing hue, sampled per image.
            Values should be in the range [-180, 180]. Default: (-20, 20).

        sat_shift_range (tuple[float, float]): Range for changing saturation, sampled per image.
            Values should be in the range [-255, 255]. Default: (-30, 30).

        val_shift_range (tuple[float, float]): Range for changing value (brightness),
            sampled per image. Values should be in the range [-255, 255]. Default: (-20, 20).

        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        1 or 3

    Note:
        - The transform first converts the input RGB image to the HSV color space.
        - Each channel (Hue, Saturation, Value) is adjusted independently.
        - Hue is circular, so it wraps around at 180 degrees.
        - For float32 images, the shift values are applied as percentages of the full range.
        - This transform is particularly useful for color augmentation and simulating
          different lighting conditions.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> transform = A.HueSaturationValue(
        ...     hue_shift_range=(-20, 20),
        ...     sat_shift_range=(-30, 30),
        ...     val_shift_range=(-20, 20),
        ...     p=0.7,
        ... )
        >>> result = transform(image=image)
        >>> augmented_image = result["image"]

    References:
        HSV color space: https://en.wikipedia.org/wiki/HSL_and_HSV

    """

    class InitSchema(BaseTransformInitSchema):
        hue_shift_range: tuple[float, float]
        sat_shift_range: tuple[float, float]
        val_shift_range: tuple[float, float]

    def __init__(
        self,
        hue_shift_range: tuple[float, float] = (-20, 20),
        sat_shift_range: tuple[float, float] = (-30, 30),
        val_shift_range: tuple[float, float] = (-20, 20),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.hue_shift_range = hue_shift_range
        self.sat_shift_range = sat_shift_range
        self.val_shift_range = val_shift_range

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        hue_shift: int,
        sat_shift: int,
        val_shift: int,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if not has_supported_channels("HueSaturationValue", img, (1, NUM_RGB_CHANNELS)):
            return img
        return fpixel.shift_hsv(img, hue_shift, sat_shift, val_shift)

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        hue_shift: float,
        sat_shift: float,
        val_shift: float,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if not has_supported_channels("HueSaturationValue", images, (1, NUM_RGB_CHANNELS)):
            return images
        return fpixel.shift_hsv_images(images, hue_shift, sat_shift, val_shift)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        hue_shift = sampling.py_random.uniform(*self.hue_shift_range)
        sat_shift = sampling.py_random.uniform(*self.sat_shift_range)
        val_shift = sampling.py_random.uniform(*self.val_shift_range)

        sampling.applied_overrides.update(
            {
                "hue_shift_range": hue_shift,
                "sat_shift_range": sat_shift,
                "val_shift_range": val_shift,
            },
        )

        return SampledParams(
            params={
                "hue_shift": hue_shift,
                "sat_shift": sat_shift,
                "val_shift": val_shift,
            }
        )


class Solarize(ImageOnlyTransform):
    """Invert pixel values above a threshold. threshold_range controls cutoff. Strong
    highlight inversion; useful for data augmentation.

    This transform applies a solarization effect to the input image. Solarization is a phenomenon in
    photography in which the image recorded on a negative or on a photographic print is wholly or
    partially reversed in tone. Dark areas appear light or light areas appear dark.

    In this implementation, all pixel values above a threshold are inverted.

    Args:
        threshold_range (tuple[float, float]): Range for solarizing threshold as a fraction
            of maximum value. The threshold_range should be in the range [0, 1] and will be multiplied by the
            maximum value of the image type (255 for uint8 images or 1.0 for float images).
            Default: (0.5, 0.5) (corresponds to 127.5 for uint8 and 0.5 for float32).
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        Any

    Note:
        - For uint8 images, pixel values above the threshold are inverted as: 255 - pixel_value
        - For float32 images, pixel values above the threshold are inverted as: 1.0 - pixel_value
        - The threshold is applied to each channel independently
        - The threshold is calculated in two steps:
          1. Sample a value from threshold_range
          2. Multiply by the image's maximum value:
             * For uint8: threshold = sampled_value * 255
             * For float32: threshold = sampled_value * 1.0
        - This transform can create interesting artistic effects or be used for data augmentation

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        # Solarize uint8 image with fixed threshold at 50% of max value (127.5)
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> transform = A.Solarize(threshold_range=(0.5, 0.5), p=1.0)
        >>> solarized_image = transform(image=image)['image']
        >>>
        # Solarize uint8 image with random threshold between 40-60% of max value (102-153)
        >>> transform = A.Solarize(threshold_range=(0.4, 0.6), p=1.0)
        >>> solarized_image = transform(image=image)['image']
        >>>
        # Solarize float32 image at 50% of max value (0.5)
        >>> image = np.random.rand(100, 100, 3).astype(np.float32)
        >>> transform = A.Solarize(threshold_range=(0.5, 0.5), p=1.0)
        >>> solarized_image = transform(image=image)['image']

    Mathematical Formulation:
        Let f be a value sampled from threshold_range (min, max).
        For each pixel value p:
        threshold = f * max_value
        if p > threshold:
            p_new = max_value - p
        else:
            p_new = p

        Where max_value is 255 for uint8 images and 1.0 for float32 images.

    See Also:
        Invert: For inverting all pixel values regardless of a threshold.

    """

    class InitSchema(BaseTransformInitSchema):
        threshold_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, 1)),
            AfterValidator(nondecreasing),
        ]

    def __init__(
        self,
        threshold_range: tuple[float, float] = (0.5, 0.5),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.threshold_range = threshold_range

    def apply(
        self, img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], threshold: float, **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fpixel.solarize(img, threshold)

    def apply_to_images(
        self, images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return self.apply(images, **params)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        threshold = sampling.py_random.uniform(*self.threshold_range)

        sampling.applied_overrides["threshold_range"] = threshold

        return SampledParams(params={"threshold": threshold})


class Posterize(ImageOnlyTransform):
    """Reduce bits per color channel (e.g. 8→4). num_bits_range controls strength; lower
    gives stronger posterization. Simulates low-bit-depth or compression.

    This transform applies color posterization, a technique that reduces the number of distinct
    colors used in an image. It works by lowering the number of bits used to represent each
    color channel, effectively creating a "poster-like" effect with fewer color gradations.

    Args:
        num_bits (tuple[int, int] | list[tuple[int, int]]):
            Defines the number of bits to keep for each color channel. Can be specified as:
            - tuple of two ints: (min_bits, max_bits) to randomly choose from. Range for each: [1, 7].
            - list of per-channel tuples: Ranges per channel [(r_min, r_max), (g_min, g_max), ...].
            Default: (4, 4)

        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        Any

    Note:
        - The effect becomes more pronounced as the number of bits is reduced.
        - This transform can create interesting artistic effects or be used for image compression simulation.
        - Posterization is particularly useful for:
          * Creating stylized or retro-looking images
          * Reducing the color palette for specific artistic effects
          * Simulating the look of older or lower-quality digital images
          * Data augmentation in scenarios where color depth might vary

    Mathematical Background:
        For an 8-bit color channel, posterization to n bits can be expressed as:
        new_value = (old_value >> (8 - n)) << (8 - n)
        This operation keeps the n most significant bits and sets the rest to zero.

    See Also:
        ImageCompression: Add JPEG or WebP encoding artifacts instead of banding from fewer levels.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, [100, 100, 3], dtype=np.uint8)

        # Posterize all channels to 3 bits
        >>> transform = A.Posterize(num_bits=(3, 3), p=1.0)
        >>> posterized_image = transform(image=image)["image"]

        # Randomly posterize between 2 and 5 bits
        >>> transform = A.Posterize(num_bits=(2, 5), p=1.0)
        >>> posterized_image = transform(image=image)["image"]

        # Range of bits for each channel
        >>> transform = A.Posterize(num_bits=[(1, 3), (3, 5), (2, 4)], p=1.0)
        >>> posterized_image = transform(image=image)["image"]

    References:
        - Color Quantization: https://en.wikipedia.org/wiki/Color_quantization
        - Posterization: https://en.wikipedia.org/wiki/Posterization

    """

    class InitSchema(BaseTransformInitSchema):
        num_bits: tuple[int, int] | list[tuple[int, int]]

        @field_validator("num_bits")
        @classmethod
        def _validate_num_bits(
            cls,
            num_bits: Any,
        ) -> tuple[int, int] | list[tuple[int, int]]:
            def _check_pair(pair: Any) -> tuple[int, int]:
                if not isinstance(pair, Sequence) or isinstance(pair, str) or len(pair) != PAIR:
                    raise ValueError("num_bits must be a tuple of two ints or a list of such tuples")
                lo, hi = int(pair[0]), int(pair[1])
                if not (1 <= lo <= SEVEN and 1 <= hi <= SEVEN):
                    raise ValueError("num_bits values must be in [1, 7]")
                if lo > hi:
                    raise ValueError("num_bits min must be <= max")
                return (lo, hi)

            if isinstance(num_bits, list):
                return [_check_pair(item) for item in num_bits]
            return _check_pair(num_bits)

    def __init__(
        self,
        num_bits: tuple[int, int] | list[tuple[int, int]] = (4, 4),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.num_bits = num_bits

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        num_bits: Literal[1, 2, 3, 4, 5, 6, 7] | list[Literal[1, 2, 3, 4, 5, 6, 7]],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fpixel.posterize(img, num_bits)

    def apply_to_images(
        self, images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return self.apply(images, **params)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        if isinstance(self.num_bits, list):
            num_bits_list = [sampling.py_random.randint(*i) for i in self.num_bits]
            sampling.applied_overrides["num_bits"] = num_bits_list
            return SampledParams(params={"num_bits": num_bits_list})
        num_bits = sampling.py_random.randint(*self.num_bits)
        sampling.applied_overrides["num_bits"] = num_bits
        return SampledParams(params={"num_bits": num_bits})


class Equalize(ImageOnlyTransform):
    """Equalize histogram to spread intensities. mode: global or adaptive; mask optional.
    Improves contrast normalization across datasets.

    This transform applies histogram equalization to the input image. Histogram equalization
    is a method in image processing of contrast adjustment using the image's histogram.

    Args:
        mode (Literal['cv', 'pil']): Use OpenCV or Pillow equalization method.
            Default: 'cv'
        by_channels (bool): If True, use equalization by channels separately,
            else convert image to YCbCr representation and use equalization by `Y` channel.
            Default: True
        mask (np.ndarray, callable): If given, only the pixels selected by
            the mask are included in the analysis. Can be:
            - A 1-channel or 3-channel numpy array of the same size as the input image.
            - A callable (function) that generates a mask. The function should accept 'image'
              as its first argument, and can accept additional arguments specified in mask_params.
            Default: None
        mask_params (list[str]): Additional parameters to pass to the mask function.
            These parameters will be taken from the data dict passed to __call__.
            Default: ()
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        1,3

    Note:
        - When mode='cv', OpenCV's equalizeHist() function is used.
        - When mode='pil', Pillow's equalize() function is used.
        - The 'by_channels' parameter determines whether equalization is applied to each color channel
          independently (True) or to the luminance channel only (False).
        - If a mask is provided as a numpy array, it should have the same height and width as the input image.
        - Nonzero mask pixels select the histogram sample. The resulting mapping is applied to the whole
          image, including pixels outside the mask. An all-zero mask gives an identity mapping.
        - If a mask is provided as a function, it allows for dynamic mask generation based on the input image
          and additional parameters. This is useful for scenarios where the mask depends on the image content
          or external data (e.g., bounding boxes, segmentation masks).

    Mask Function:
        When mask is a callable, it should have the following signature:
        mask_func(image, *args) -> np.ndarray

        - image: The input image (numpy array)
        - *args: Additional arguments as specified in mask_params

        The function should return a numpy array of the same height and width as the input image,
        where non-zero pixels select the histogram sample.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>>
        >>> # Using a static mask
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> transform = A.Equalize(mask=mask, p=1.0)
        >>> result = transform(image=image)
        >>>
        >>> # Using a dynamic mask function
        >>> def mask_func(image, bboxes):
        ...     mask = np.ones_like(image[:, :, 0], dtype=np.uint8)
        ...     for bbox in bboxes:
        ...         x1, y1, x2, y2 = map(int, bbox)
        ...         mask[y1:y2, x1:x2] = 0  # Exclude areas inside bounding boxes
        ...     return mask
        >>>
        >>> transform = A.Equalize(mask=mask_func, mask_params=['bboxes'], p=1.0)
        >>> bboxes = [(10, 10, 50, 50), (60, 60, 90, 90)]  # Example bounding boxes
        >>> result = transform(image=image, bboxes=bboxes)

    References:
        - OpenCV equalizeHist: https://docs.opencv.org/3.4/d6/dc7/group__imgproc__hist.html#ga7e54091f0c937d49bf84152a16f76d6e
        - Pillow ImageOps.equalize: https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.equalize
        - Histogram Equalization: https://en.wikipedia.org/wiki/Histogram_equalization

    """

    class InitSchema(BaseTransformInitSchema):
        mode: Literal["cv", "pil"]
        by_channels: bool
        mask: np.ndarray | Callable[..., Any] | None
        mask_params: Sequence[str]

        @field_validator("mask", mode="before")
        @classmethod
        def deserialize_mask(cls, value: Any) -> Any:
            """Convert a static mask restored from JSON containers back into a NumPy array while leaving callables
            and absent masks unchanged.
            """
            return np.asarray(value) if isinstance(value, list) else value

    def __init__(
        self,
        mode: Literal["cv", "pil"] = "cv",
        by_channels: bool = True,
        mask: np.ndarray | Callable[..., Any] | None = None,
        mask_params: Sequence[str] = (),
        p: float = 0.5,
    ):
        super().__init__(p=p)

        self.mode = mode
        self.by_channels = by_channels
        self.mask = mask
        self.mask_params = mask_params

    def get_transform_init_args(self) -> dict[str, Any]:
        """Serialize a static Equalize mask as nested Python lists so constructor policies remain portable across
        dict, JSON, and YAML round trips.
        """
        args = super().get_transform_init_args()
        if isinstance(args.get("mask"), np.ndarray):
            args["mask"] = args["mask"].tolist()
        return args

    def apply(
        self, img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], mask: np.ndarray, **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if not has_supported_channels("Equalize", img, (1, NUM_RGB_CHANNELS)):
            return img
        if mask is not None:
            mask_channels = mask.shape[-1] if mask.ndim == img.ndim else 1
            allowed_channels = (1, img.shape[-1]) if self.by_channels else (1,)
            if mask.shape[:2] != img.shape[:2] or mask_channels not in allowed_channels:
                warn_unchanged("Equalize", f"mask shape {mask.shape} does not fit the image")
                return img
        return fpixel.equalize(
            img,
            mode=self.mode,
            by_channels=self.by_channels,
            mask=mask,
        )

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        if not callable(self.mask):
            sampling.applied_overrides.update({"mask": None, "mask_params": ()})
            return SampledParams(params={"mask": self.mask})

        sampling.applied_overrides.update({"mask": None, "mask_params": ()})
        groups: list[TargetParams] = []
        for view in targets.image_like():
            mask_params = {"image": _equalize_mask_input(view)}
            for key in self.mask_params:
                if key not in data:
                    raise KeyError(
                        f"Required parameter '{key}' for mask function is missing in data.",
                    )
                mask_params[key] = data[key]
            groups.append(
                TargetParams(
                    targets=(view.name,),
                    params={"mask": self.mask(**mask_params)},
                    requirements=requirements_for_views((view,), spatial_shape_suffix=True, channels=True),
                ),
            )
        if len(groups) == 1:
            return SampledParams(params=groups[0].params)
        return SampledParams(params={}, target_params=tuple(groups))

    @property
    def targets_as_params(self) -> list[str]:
        return [*list(self.mask_params)]


class RandomBrightnessContrast(ImageOnlyTransform):
    """Adjust brightness and contrast with a torchvision-compatible default or an OpenCV-style model.
    Useful for training models robust to lighting variation.

    Args:
        brightness_range (tuple[float, float]): Range from which the brightness adjustment is
            sampled. In the default torchvision-compatible mode, the multiplicative brightness
            factor is `1 + adjustment`; both endpoints must be at least -1. In the OpenCV-style
            mode, the adjustment is an additive fraction of the dtype maximum. Default: (-0.2, 0.2).
        contrast_range (tuple[float, float]): Range from which the contrast adjustment is sampled.
            The contrast factor is `1 + adjustment`. In the default torchvision-compatible mode,
            both endpoints must be at least -1. Default: (-0.2, 0.2).
        brightness_by_max (bool): Selects the photometric model. If False, use torchvision-compatible
            multiplicative brightness and mean-centered contrast. If True, use the legacy OpenCV-style
            affine formula with additive brightness scaled by the dtype maximum. Default: False.
        ensure_safe_output (bool): If True, reduce the combined affine gain and offset as needed so
            the complete input dtype range maps inside the output range without clipping. Default: False.
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        Any

    Note:
        - The default mode applies contrast first and brightness second, matching the corresponding
          torchvision operations in that fixed order. `ColorJitter` randomizes operation order.
        - RGB contrast uses the mean BT.601 grayscale luminance. Other multichannel inputs use the
          mean of their per-pixel channel averages.
        - A batch uses one sampled pair of factors but computes the contrast mean independently for
          each image. The `volume` target computes it independently for each slice.
        - Outputs are clipped to [0, 255] for uint8 and [0, 1] for float32 unless
          `ensure_safe_output=True` first reduces the affine coefficients to avoid clipping.

    Mathematical Formulation:
        Let `delta_b` and `delta_c` be the sampled brightness and contrast adjustments,
        `b = 1 + delta_b`, `c = 1 + delta_c`, `M` the dtype maximum, and `mu` the image's
        grayscale mean.

        With `brightness_by_max=False`:

        1. `x_contrast = clip(c * x + (1 - c) * mu)`
        2. `x_out = clip(b * x_contrast)`

        With `brightness_by_max=True`:

        `x_out = clip(c * x + delta_b * M)`

        With `ensure_safe_output=True`, the default mode first combines its operations as
        `gain = b * c` and `offset = b * (1 - c) * mu`, then reduces `gain` and `offset` so
        `gain * x + offset` remains in range for every valid input value.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, [100, 100, 3], dtype=np.uint8)

        # Torchvision-compatible brightness and mean-centered contrast
        >>> transform = A.RandomBrightnessContrast(p=1.0)
        >>> augmented_image = transform(image=image)["image"]

        # Stronger torchvision-compatible factors: brightness 0.7-1.3, contrast 0.6-1.4
        >>> transform = A.RandomBrightnessContrast(
        ...     brightness_range=(-0.3, 0.3),
        ...     contrast_range=(-0.4, 0.4),
        ...     p=1.0,
        ... )
        >>> augmented_image = transform(image=image)["image"]

        # Legacy OpenCV-style affine model with additive brightness
        >>> transform = A.RandomBrightnessContrast(
        ...     brightness_range=(-0.2, 0.2),
        ...     contrast_range=(-0.2, 0.2),
        ...     brightness_by_max=True,
        ...     p=1.0,
        ... )
        >>> augmented_image = transform(image=image)["image"]

    References:
        - Torchvision brightness and contrast implementation:
          https://docs.pytorch.org/vision/main/_modules/torchvision/transforms/v2/functional/_color.html
        - OpenCV basic linear transformations:
          https://docs.opencv.org/4.x/d3/dc1/tutorial_basic_linear_transform.html

    """

    class InitSchema(BaseTransformInitSchema):
        brightness_range: tuple[float, float]
        contrast_range: tuple[float, float]
        brightness_by_max: bool
        ensure_safe_output: bool

        @model_validator(mode="after")
        def validate_torchvision_factors(self) -> Self:
            """Validate non-negative torchvision brightness and contrast factors. Reject adjustments
            below -1 because they produce invalid negative multiplicative factors.
            """
            if not self.brightness_by_max:
                for field_name in ("brightness_range", "contrast_range"):
                    if min(getattr(self, field_name)) < -1:
                        raise ValueError(
                            f"{field_name} values must be greater than or equal to -1 when brightness_by_max=False",
                        )
            return self

    def __init__(
        self,
        brightness_range: tuple[float, float] = (-0.2, 0.2),
        contrast_range: tuple[float, float] = (-0.2, 0.2),
        brightness_by_max: bool = False,
        ensure_safe_output: bool = False,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.brightness_by_max = brightness_by_max
        self.ensure_safe_output = ensure_safe_output

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        alpha: float,
        beta: float,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if not self.brightness_by_max and not self.ensure_safe_output:
            return fpixel.apply_brightness_contrast_torchvision(
                img,
                brightness_factor=1.0 + beta,
                contrast_factor=alpha,
                brightness_first=False,
            )
        return fpixel.apply_random_brightness_contrast(
            img,
            alpha,
            beta,
            self.brightness_by_max,
            self.ensure_safe_output,
        )

    def apply_to_images(
        self, images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], *args: Any, **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if not self.brightness_by_max:
            return self._apply_to_batch_same_shape(images, lambda image: self.apply(image, *args, **params))
        return self.apply(images, *args, **params)

    def apply_to_volumes(
        self,
        volumes: np.ndarray,
        alpha: float,
        beta: float,
        **params: Any,
    ) -> np.ndarray:
        if volumes.size == 0:
            return np.require(volumes, requirements=["W"])
        if self.brightness_by_max:
            result = cast("np.ndarray", self.apply(volumes, alpha=alpha, beta=beta, **params))
            return np.require(result, requirements=["W"])

        has_channels = volumes.ndim == 5
        working_volumes = volumes if has_channels else volumes[..., None]
        item_count, depth, height, width, channels = working_volumes.shape
        if volumes.dtype == np.uint8 and channels != 1:
            return cast("np.ndarray", super().apply_to_volumes(volumes, alpha=alpha, beta=beta, **params))
        images = working_volumes.reshape(item_count * depth, height, width, channels)
        result = fpixel.apply_brightness_contrast_torchvision_batch(
            images,
            brightness_factor=1.0 + beta,
            contrast_factor=alpha,
            ensure_safe_output=self.ensure_safe_output,
        ).reshape(working_volumes.shape)
        result = result if has_channels else result[..., 0]
        return np.require(result, requirements=["W"])

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        # Sample initial values
        alpha = 1.0 + sampling.py_random.uniform(*self.contrast_range)
        beta = sampling.py_random.uniform(*self.brightness_range)

        sampling.applied_overrides.update(
            {
                "brightness_range": beta,
                "contrast_range": alpha - 1.0,
            },
        )

        return SampledParams(
            params={
                "alpha": alpha,
                "beta": beta,
            }
        )


class ExposureMatching(ImageOnlyTransform):
    """Scale each image toward a sampled global mean while preserving pixel ratios. Use it to
    model exposure changes whose strength depends on the input brightness.

    The transform samples one normalized target mean per call and computes the multiplicative gain
    from each image's global mean. Image batches and the `volume` target derive one gain per image or depth slice.
    A `volumes` collection derives one gain per depth by pooling corresponding slices across its batch, then reuses
    those gains for every volume. Values that exceed the dtype range are clipped, so saturation can keep the resulting
    mean below the sampled target. A zero image remains zero.

    Args:
        target_mean_range (tuple[float, float]): Lower and upper bounds for the normalized target mean.
            Both values must be in [0, 1]. Default: (0.3, 0.5).
        gain_range (tuple[float, float] | None): Optional lower and upper bounds for the derived gain.
            Both values must be non-negative. Use `None` to leave the gain unbounded. Default: None.
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        Any

    Note:
        - The global mean includes every pixel and channel.
        - For `images` and `volume`, each image or slice gets its own gain.
        - For `volumes`, the gain at each depth is shared across the collection.
        - Clipping saturated pixels is a one-pass operation; the transform does not compensate for
          the resulting difference between the requested and achieved means.

    Mathematical Formulation:
        For dtype maximum `M`, sampled target `t`, and image mean `mu`:

        `gain = t / max(mu / M, 1e-6)`

        The optional `gain_range` clips this gain before the transform computes
        `output = clip(image * gain, 0, M)`.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> bboxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
        >>> bbox_labels = [1]
        >>> keypoints = np.array([[20, 30]], dtype=np.float32)
        >>> keypoint_labels = [0]
        >>> # Define the exposure-matching pipeline
        >>> transform = A.Compose(
        ...     [
        ...         A.ExposureMatching(
        ...             target_mean_range=(0.3, 0.5),
        ...             gain_range=(1.0, 3.0),
        ...             p=1.0,
        ...         ),
        ...     ],
        ...     bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["bbox_labels"]),
        ...     keypoint_params=A.KeypointParams(coord_format="xy", label_fields=["keypoint_labels"]),
        ... )
        >>> # Apply the transform to the image while preserving annotation targets
        >>> transformed = transform(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels,
        ... )
        >>> matched_image = transformed["image"]
        >>> transformed_mask = transformed["mask"]
        >>> transformed_bboxes = transformed["bboxes"]
        >>> transformed_bbox_labels = transformed["bbox_labels"]
        >>> transformed_keypoints = transformed["keypoints"]
        >>> transformed_keypoint_labels = transformed["keypoint_labels"]

    """

    class InitSchema(BaseTransformInitSchema):
        target_mean_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, 1)),
            AfterValidator(nondecreasing),
        ]
        gain_range: (
            Annotated[
                tuple[float, float],
                AfterValidator(check_range_bounds(0, None)),
                AfterValidator(nondecreasing),
            ]
            | None
        )

    def __init__(
        self,
        target_mean_range: tuple[float, float] = (0.3, 0.5),
        gain_range: tuple[float, float] | None = None,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.target_mean_range = target_mean_range
        self.gain_range = gain_range

    def apply(
        self, img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], gain: float, **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        result = albucore.multiply(img, gain)
        return fpixel.clip(result, out=result) if img.dtype in (np.float16, np.float32) else result

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        gain: float | list[float],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fpixel.exposure_match_batch(images, np.asarray(gain, dtype=np.float32))

    def apply_to_volume(self, volume: VolumeType, gain: float | list[float], **params: Any) -> VolumeType:
        return fpixel.exposure_match_batch(volume, np.asarray(gain, dtype=np.float32))

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        target_mean = sampling.py_random.uniform(*self.target_mean_range)
        sampling.applied_overrides["target_mean_range"] = target_mean
        groups: list[TargetParams] = []
        for view in targets.image_like():
            volume_collection = view.canonical_type == "volumes"
            if volume_collection:
                gain = _volume_collection_exposure_gains(view.value, target_mean, self.gain_range).tolist()
            else:
                gain = fpixel.get_exposure_gains(view.value, target_mean, self.gain_range)
                gain = float(gain) if view.canonical_type == "image" else np.asarray(gain).tolist()
            groups.append(
                TargetParams(
                    targets=(view.name,),
                    params={"gain": gain},
                    requirements=requirements_for_views(
                        (view,),
                        shape=view.canonical_type in {"images", "volume"},
                        spatial_shape=volume_collection,
                        channels=volume_collection,
                        dtype=volume_collection,
                        sampling_topology=volume_collection,
                    ),
                ),
            )
        return SampledParams(params={"target_mean": target_mean}, target_params=tuple(groups))


class CLAHE(ImageOnlyTransform):
    """Contrast Limited Adaptive Histogram Equalization: local contrast with clip_range and
    tile_grid_size. Good for non-uniform lighting; preserves detail.

    CLAHE is an advanced method of improving the contrast in an image. Unlike regular histogram
    equalization, which operates on the entire image, CLAHE operates on small regions (tiles)
    in the image. This results in a more balanced equalization, preventing over-amplification
    of contrast in areas with initially low contrast.

    Args:
        clip_range (tuple[float, float]): Range for the contrast enhancement clip limit.
            Higher values allow for more contrast enhancement, but may also increase noise.
            Both bounds must be >= 1. Default: (1, 4)

        tile_grid_size (tuple[int, int]): Defines the number of tiles in the row and column directions.
            Format is (rows, columns). Smaller tile sizes can lead to more localized enhancements,
            while larger sizes give results closer to global histogram equalization.
            Default: (8, 8)

        p (float): Probability of applying the transform. Default: 0.5

    Notes:
        - Supports only RGB or grayscale images.
        - For color images, CLAHE is applied to the L channel in the LAB color space.
        - The clip limit determines the maximum slope of the cumulative histogram. A lower
          clip limit will result in more contrast limiting.
        - Tile grid size affects the adaptiveness of the method. More tiles increase local
          adaptiveness but can lead to an unnatural look if set too high.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        1, 3

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> transform = A.CLAHE(clip_range=(1, 4), tile_grid_size=(8, 8), p=1.0)
        >>> result = transform(image=image)
        >>> clahe_image = result["image"]

    References:
        - Tutorial: https://docs.opencv.org/master/d5/daf/tutorial_py_histogram_equalization.html
        - "Contrast Limited Adaptive Histogram Equalization.": https://ieeexplore.ieee.org/document/109340

    """

    class InitSchema(BaseTransformInitSchema):
        clip_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(1, None)),
            AfterValidator(nondecreasing),
        ]
        tile_grid_size: Annotated[tuple[int, int], AfterValidator(check_range_bounds(1, None))]

    def __init__(
        self,
        clip_range: tuple[float, float] = (1.0, 4.0),
        tile_grid_size: tuple[int, int] = (8, 8),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.clip_range = clip_range
        self.tile_grid_size = tile_grid_size

    def apply(
        self, img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], clip_limit: float, **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if not has_supported_channels("CLAHE", img, (1, NUM_RGB_CHANNELS)):
            return img

        return fpixel.clahe(img, clip_limit, self.tile_grid_size)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        clip_limit = sampling.py_random.uniform(*self.clip_range)

        sampling.applied_overrides["clip_range"] = clip_limit

        return SampledParams(params={"clip_limit": clip_limit})


class RandomGamma(ImageOnlyTransform):
    """Apply a random power-law correction (random gamma) to image intensities, brightening or darkening
    midtones to simulate exposure and display variation.

    Gamma correction, or simply gamma, is a nonlinear operation used to encode and decode luminance
    or tristimulus values in imaging systems. This transform can adjust the brightness of an image
    while preserving the relative differences between darker and lighter areas, making it useful
    for simulating different lighting conditions or correcting for display characteristics.

    Args:
        gamma_range (tuple[float, float]): Lower and upper bounds for a uniformly sampled value
            that is divided by 100 to obtain the exponent. For example, (80, 120) gives exponents
            from 0.8 to 1.2, while (100, 100) gives an exponent of 1. Default: (80, 120).
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        Any

    Note:
        - For normalized intensities in [0, 1], gamma > 1 darkens the image, while
          0 < gamma < 1 brightens it. Gamma = 1 leaves intensities unchanged.
        - This transform is particularly useful for:
          * Simulating different lighting conditions
          * Correcting for non-linear display characteristics
          * Enhancing contrast in certain regions of the image
          * Data augmentation in computer vision tasks

    Mathematical Formulation:
        Sample a value uniformly from gamma_range and set gamma = sampled_value / 100.
        For an input image I:
        1. For uint8 images, normalize to [0, 1]: I_norm = I / 255.
           For float32 images in [0, 1], use I_norm = I directly.
        2. Apply the power law: I_corrected = I_norm ** gamma.
        3. For uint8 images, multiply by 255 and convert to uint8, truncating fractional values.
           For float32 images, return I_corrected.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, [100, 100, 3], dtype=np.uint8)

        # Default usage
        >>> transform = A.RandomGamma(p=1.0)
        >>> augmented_image = transform(image=image)["image"]

        # Custom gamma range
        >>> transform = A.RandomGamma(gamma_range=(50, 150), p=1.0)
        >>> augmented_image = transform(image=image)["image"]

        # A fixed exponent of 2 darkens a normalized midtone
        >>> midtone = np.full((2, 2, 3), 0.5, dtype=np.float32)
        >>> transform = A.RandomGamma(gamma_range=(200, 200), p=1.0)
        >>> float(transform(image=midtone)["image"][0, 0, 0])
        0.25

        # Applying with other transforms
        >>> transform = A.Compose([
        ...     A.RandomGamma(gamma_range=(80, 120), p=0.5),
        ...     A.RandomBrightnessContrast(p=0.5),
        ... ])
        >>> augmented_image = transform(image=image)["image"]

    References:
        - Gamma correction: https://en.wikipedia.org/wiki/Gamma_correction
        - Power law (Gamma) encoding: https://www.cambridgeincolour.com/tutorials/gamma-correction.htm

    """

    class InitSchema(BaseTransformInitSchema):
        gamma_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(1)),
        ]

    def __init__(
        self,
        gamma_range: tuple[float, float] = (80, 120),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.gamma_range = gamma_range

    def apply(self, img: Annotated[ImageInputT, torch.Tensor], gamma: float, **params: Any) -> ImageInputT:
        return fpixel.gamma_transform(img, gamma=gamma)

    def apply_to_images(
        self, images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], gamma: float, **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return self.apply(images, gamma=gamma)

    def apply_to_volumes(self, volumes: np.ndarray, gamma: float, **params: Any) -> np.ndarray:
        if volumes.size == 0:
            return np.require(volumes, requirements=["W"])
        result = self.apply(volumes, gamma=gamma, **params)
        return np.require(result, requirements=["W"])

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        gamma = sampling.py_random.uniform(*self.gamma_range)

        sampling.applied_overrides["gamma_range"] = gamma

        return SampledParams(
            params={
                "gamma": gamma / 100.0,
            }
        )


class AutoContrast(ImageOnlyTransform):
    """Stretch each channel so its darkest value becomes black and its brightest white, linearly by
    default (autocontrast). Use on flat or badly exposed images.

    Args:
        cutoff (float): Percentage of pixels to exclude from both ends of the histogram.
            Range: [0, 100]. Default: 0 (use full intensity range)
            - 0 means use the minimum and maximum intensity values found
            - 20 means exclude darkest and brightest 20% of pixels
        ignore (int, optional): Intensity value to leave out of the histogram and keep
            unchanged, such as a fill or marker value. Range: [0, 255]. Default: None
        method (Literal['cdf', 'pil']): Intensity mapping applied to each channel.
            Default: "pil"
            - "pil": Linear stretch, as in PIL.ImageOps.autocontrast
            - "cdf": Histogram equalization through the cumulative distribution. It reshapes
              each channel's histogram and can shift colors strongly
        p (float): Probability of applying the transform. Default: 0.5

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Note:
        - The transform processes each color channel independently
        - For grayscale images, only one channel is processed
        - The output maintains the same dtype as input
        - Black and white are 0 and 255 for uint8 images, 0 and 1 for float images
        - Float images are processed at 256 intensity levels
        - Empty or single-color channels remain unchanged

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(60, 180, (100, 100, 3), dtype=np.uint8)
        >>>
        >>> # Linear stretch of each channel to [0, 255]
        >>> transform = A.Compose([A.AutoContrast(p=1.0)])
        >>> stretched = transform(image=image)["image"]
        >>>
        >>> # Exclude extreme values
        >>> transform = A.AutoContrast(cutoff=20, p=1.0)
        >>>
        >>> # Keep a fill value unchanged
        >>> transform = A.AutoContrast(ignore=255, p=1.0)
        >>>
        >>> # Per-channel histogram equalization
        >>> transform = A.AutoContrast(method="cdf", p=1.0)

    See Also:
        - Equalize: histogram equalization with luminance-only and mask options.
        - CLAHE: local, contrast-limited equalization for uneven lighting.

    """

    class InitSchema(BaseTransformInitSchema):
        cutoff: float = Field(ge=0, le=100)
        ignore: int | None = Field(ge=0, le=255)
        method: Literal["cdf", "pil"]

    def __init__(
        self,
        cutoff: float = 0,
        ignore: int | None = None,
        method: Literal["cdf", "pil"] = "pil",
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.cutoff = cutoff
        self.ignore = ignore
        self.method = method

    def apply(
        self, img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32], **params: Any
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fpixel.auto_contrast(img, self.cutoff, self.ignore, self.method)


__all__ = [
    "CLAHE",
    "AutoContrast",
    "Equalize",
    "ExposureMatching",
    "HueSaturationValue",
    "Posterize",
    "RandomBrightnessContrast",
    "RandomGamma",
    "RandomToneCurve",
    "Solarize",
]
