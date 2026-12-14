"""Functional implementations for domain adaptation image transformations.

This module provides low-level functions and classes for performing domain adaptation
between images. It includes implementations for histogram matching, Fourier domain adaptation,
and pixel distribution matching with various normalization techniques.
"""

import abc
from copy import copy, deepcopy
from typing import Any, Literal, Protocol, cast

import cv2
import numpy as np
from albucore import add_weighted, clip, convert_dtype, get_num_channels, match_histograms_uint8, mean_std
from numpy.typing import NDArray
from scipy import fft

import albumentations.augmentations.geometric.functional as fgeometric
from albumentations.augmentations.pixel._functional_shared import (
    restore_uint8_working_image,
    to_uint8_working_image,
)
from albumentations.augmentations.utils import PCA

__all__ = [
    "adapt_pixel_distribution",
    "adapt_pixel_distribution_images",
    "apply_histogram",
    "apply_histogram_images",
    "fourier_domain_adaptation",
    "fourier_domain_adaptation_images",
]


class BaseScaler:
    def __init__(self) -> None:
        self.data_min: np.ndarray | None = None
        self.data_max: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> None:
        """Fit the scaler to the data (n_samples, n_features). Subclasses compute statistics;
        raises NotImplementedError if called on this abstract base.

        Args:
            x (np.ndarray): The data to fit the scaler to. Expected shape is (n_samples, n_features).

        Raises:
            NotImplementedError: This is an abstract method that must be implemented by subclasses.

        """
        raise NotImplementedError

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Transform the data using the fitted scaler. Same shape as input; subclasses apply
        their scaling; raises NotImplementedError on this abstract base.

        Args:
            x (np.ndarray): The data to transform. Expected shape is (n_samples, n_features).

        Returns:
            np.ndarray: The transformed data with the same shape as the input.

        Raises:
            NotImplementedError: This is an abstract method that must be implemented by subclasses.

        """
        raise NotImplementedError

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """Fit the scaler to the data and then transform it in one step. Convenience method
        equivalent to fit(x) followed by transform(x); same shape as input.

        Args:
            x (np.ndarray): The data to fit and transform. Expected shape is (n_samples, n_features).

        Returns:
            np.ndarray: The transformed data with the same shape as the input.

        """
        self.fit(x)
        return self.transform(x)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Inverse of transform: reverse scaling; subclasses implement. Raises NotImplementedError
        on this abstract base; same shape as input.

        Args:
            x (np.ndarray): The transformed data to inverse transform. Expected shape is (n_samples, n_features).

        Returns:
            np.ndarray: The inverse transformed data with the same shape as the input.

        Raises:
            NotImplementedError: This is an abstract method that must be implemented by subclasses.

        """
        raise NotImplementedError


class MinMaxScaler(BaseScaler):
    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        super().__init__()
        self.min: float = feature_range[0]
        self.max: float = feature_range[1]
        self.data_range: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> None:
        """Fit MinMaxScaler to the data. Computes per-feature min and max for scaling to
        feature_range; zero-range features get range 1 to avoid division by zero.

        Args:
            x (np.ndarray): The data to fit the scaler to. Expected shape is (n_samples, n_features).

        Note:
            When data_min equals data_max for a feature, the range is set to 1 to avoid division by zero.

        """
        self.data_min = np.asarray(np.min(x, axis=0), dtype=np.float32)
        self.data_max = np.asarray(np.max(x, axis=0), dtype=np.float32)
        self.data_range = self.data_max - self.data_min
        # Handle case where data_min equals data_max
        self.data_range[self.data_range == 0] = 1

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Scale features to feature_range using fitted data_min/data_max. Formula:
        X_scaled = (X - data_min) / data_range * (max - min) + min; same shape as input.

        Args:
            x (np.ndarray): The data to transform. Expected shape is (n_samples, n_features).

        Returns:
            np.ndarray: The scaled data in the range [self.min, self.max].

        Raises:
            ValueError: If the scaler has not been fitted yet.

        """
        if self.data_min is None or self.data_max is None or self.data_range is None:
            raise ValueError(
                "This MinMaxScaler instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator.",
            )

        x_std = np.subtract(x, self.data_min, dtype=np.float32)
        np.divide(x_std, self.data_range, out=x_std)
        np.multiply(x_std, np.float32(self.max - self.min), out=x_std)
        np.add(x_std, np.float32(self.min), out=x_std)

        return x_std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Reverse min-max scaling: map from feature_range back to original scale using fitted
        data_min, data_range. Raises ValueError if not fitted; same shape as input.

        Args:
            x (np.ndarray): The scaled data to inverse transform. Expected shape is (n_samples, n_features).

        Returns:
            np.ndarray: The data in the original scale.

        Raises:
            ValueError: If the scaler has not been fitted yet.

        """
        if self.data_min is None or self.data_max is None or self.data_range is None:
            raise ValueError(
                "This MinMaxScaler instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator.",
            )
        x_std = np.subtract(x, np.float32(self.min), dtype=np.float32)
        np.divide(x_std, np.float32(self.max - self.min), out=x_std)
        np.multiply(x_std, self.data_range, out=x_std)
        np.add(x_std, self.data_min, out=x_std)
        return x_std


class StandardScaler(BaseScaler):
    def __init__(self) -> None:
        super().__init__()

    def fit(self, x: np.ndarray) -> None:
        """Fit StandardScaler: compute per-feature mean and std for z-score standardization.
        Zero-variance features get scale 1 to avoid division by zero.

        Args:
            x (np.ndarray): The data to fit the scaler to. Expected shape is (n_samples, n_features).

        Note:
            When variance is zero for a feature, the scale is set to 1 to avoid division by zero.

        """
        mean, scale = mean_std(x, axis=0, eps=0)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        # Handle case where std is zero
        self.scale[self.scale == 0] = 1

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize to zero mean, unit variance using fitted mean/scale. z = (x-mean)/std; raises
        ValueError if not fitted; same shape as input.

        Args:
            x (np.ndarray): The data to transform. Expected shape is (n_samples, n_features).

        Returns:
            np.ndarray: The standardized data with zero mean and unit variance.

        Raises:
            ValueError: If the scaler has not been fitted yet.

        """
        if self.mean is None or self.scale is None:
            raise ValueError(
                "This StandardScaler instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator.",
            )
        result = np.subtract(x, self.mean, dtype=np.float32)
        np.divide(result, self.scale, out=result)
        return result

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Reverse standardization: x = z * std + mean using fitted mean and scale. Raises
        ValueError if not fitted; same shape as input.

        Args:
            x (np.ndarray): The standardized data to inverse transform. Expected shape is (n_samples, n_features).

        Returns:
            np.ndarray: The data in the original scale.

        Raises:
            ValueError: If the scaler has not been fitted yet.

        """
        if self.mean is None or self.scale is None:
            raise ValueError(
                "This StandardScaler instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator.",
            )
        result = np.multiply(x, self.scale, dtype=np.float32)
        np.add(result, self.mean, out=result)
        return result


class TransformerInterface(Protocol):
    @abc.abstractmethod
    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Apply the inverse of the fitted transformation to the data. Protocol method;
        implementation returns data in original scale; same shape as input.

        Args:
            x (np.ndarray): The transformed data to inverse transform.

        Returns:
            np.ndarray: The inverse transformed data.

        """
        ...

    @abc.abstractmethod
    def fit(self, x: np.ndarray) -> Any:
        """Fit the transformer to the data (e.g. pixel samples). Subclasses may return self or
        None; callers do not consume the return value.

        Args:
            x (np.ndarray): The data to fit to.

        Returns:
            Any: Transformer-specific fit result.

        """
        ...

    @abc.abstractmethod
    def transform(self, x: np.ndarray) -> np.ndarray:
        """Transform data using the fitted model. Same shape as input. Abstract protocol method;
        subclasses implement the actual transformation.

        Args:
            x (np.ndarray): The data to transform.

        Returns:
            np.ndarray: The transformed data.

        """
        ...


class DomainAdapter:
    def __init__(
        self,
        transformer: TransformerInterface,
        ref_img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        color_conversions: tuple[None, None] = (None, None),
    ):
        self.color_in, self.color_out = color_conversions
        self.source_transformer = deepcopy(transformer)
        self.target_transformer = transformer
        self.num_channels = get_num_channels(ref_img)
        self.target_transformer.fit(self.flatten(ref_img))

    def to_colorspace(
        self, img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        """Convert the image to the target color space (e.g. for PCA). Uses cv2.cvtColor if
        color_in set; otherwise returns img unchanged.

        Args:
            img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The input image to convert.

        Returns:
            NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The image in the target color space, or the
                original image if no conversion is specified.

        """
        return (
            img
            if self.color_in is None
            else cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", cv2.cvtColor(img, self.color_in))
        )

    def from_colorspace(
        self, img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        """Convert image back from target color space to original (e.g. after PCA). Uses
        cv2.cvtColor when color_out is set; otherwise returns img unchanged.

        Args:
            img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The image to convert back.

        Returns:
            NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The image converted back to the original
                color space, or the original image
                if no conversion is specified.

        """
        if self.color_out is None:
            return img
        return cast(
            "NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]",
            cv2.cvtColor(
                clip(img, np.uint8, out=cast("NDArray[np.uint8]", img) if img.dtype == np.uint8 else None),
                self.color_out,
            ),
        )

    def flatten(self, img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]) -> np.ndarray:
        """Flatten image to (n_pixels, n_channels): target colorspace, to float, reshape. For
        pixel-domain adaptation (PCA, standard, minmax).

        Args:
            img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The input image to flatten.

        Returns:
            np.ndarray: The flattened image with shape (n_pixels, n_channels).

        """
        img = self.to_colorspace(img)
        if img.dtype == np.uint8:
            img = convert_dtype(img, np.float32)
        return img.reshape(-1, self.num_channels)

    def reconstruct(self, pixels: np.ndarray, height: int, width: int) -> np.ndarray:
        """Reconstruct image from flattened pixels: reshape, convert back from target colorspace.
        For reconstructing after pixel-domain transform.

        Args:
            pixels (np.ndarray): Normalized flattened pixels with shape (n_pixels, n_channels).
            height (int): The height of the output image.
            width (int): The width of the output image.

        Returns:
            np.ndarray: The reconstructed image with shape (height, width, n_channels), including
                an explicit singleton channel dimension for grayscale images.

        """
        pixels = convert_dtype(pixels.astype(np.float32, copy=False), np.uint8)
        return self.from_colorspace(pixels.reshape(height, width, self.num_channels))

    @staticmethod
    def _pca_sign(x: Any) -> np.ndarray:
        return np.sign(np.trace(cast("np.ndarray", x.components_)))

    def __call__(
        self, image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        height, width = image.shape[:2]
        pixels = self.flatten(image)
        self.source_transformer.fit(pixels)

        target_transformer = cast("Any", self.target_transformer)
        source_transformer = cast("Any", self.source_transformer)
        if (
            hasattr(target_transformer, "components_")
            and hasattr(source_transformer, "components_")
            and self._pca_sign(target_transformer) != self._pca_sign(source_transformer)
        ):
            # Flip a copy: the fitted reference stays immutable, so the result never depends on call order.
            target_transformer = copy(target_transformer)
            target_transformer.components_ = -target_transformer.components_

        representation = self.source_transformer.transform(pixels)
        result = target_transformer.inverse_transform(representation)
        return self.reconstruct(result, height, width)


def adapt_pixel_distribution(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    ref: np.ndarray,
    transform_type: Literal["pca", "standard", "minmax"],
    weight: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Adapt input pixel distribution to match a reference using PCA, standard, or minmax.
    weight controls blend with original; same shape and dtype as input.

    This function adapts the pixel distribution of an image to match a reference image
    using a specified transformation type and weight.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The input image to be adapted.
        ref (np.ndarray): The reference image.
        transform_type (Literal['pca', 'standard', 'minmax']): The type of transformation to use.
        weight (float): The weight of the transformation.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The adapted image.

    Raises:
        ValueError: If the input image and reference image have different dtypes or numbers of channels.

    """
    is_channel_less = img.ndim == 2
    if is_channel_less:
        img = img[..., None]
    if ref.ndim == 2:
        ref = ref[..., None]
    _check_pixel_reference(img, ref)

    original_dtype = img.dtype
    half_reference_aligned = _is_half_reference_aligned(img.shape, ref.shape, original_dtype)
    adapter = _fit_pixel_reference(ref, img.shape, transform_type)
    output = _adapt_pixel_image(img, adapter, half_reference_aligned, weight)
    return output[..., 0] if is_channel_less else output


def adapt_pixel_distribution_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    ref: np.ndarray,
    transform_type: Literal["pca", "standard", "minmax"],
    weight: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply `adapt_pixel_distribution` to a same-shape (N, H, W, C) batch that shares one reference.

    The reference is converted, resized and fitted once. Each frame still fits its own source transformer, and the
    fitted reference is never modified, so a frame's output does not depend on the frames before it.
    """
    if ref.ndim == 2:
        ref = ref[..., None]
    frame_shape = images.shape[1:]
    _check_pixel_reference(images[0], ref)
    half_reference_aligned = _is_half_reference_aligned(frame_shape, ref.shape, images.dtype)
    adapter = _fit_pixel_reference(ref, frame_shape, transform_type)
    result = np.empty_like(images)
    for source, destination in zip(images, result, strict=True):
        destination[...] = _adapt_pixel_image(source, adapter, half_reference_aligned, weight)
    return result


def _check_pixel_reference(img: np.ndarray, ref: np.ndarray) -> None:
    if img.dtype != ref.dtype:
        raise ValueError("Input image and reference image must have the same dtype.")
    if get_num_channels(img) != get_num_channels(ref):
        raise ValueError("Input image and reference image must have the same number of channels.")


def _is_half_reference_aligned(image_shape: tuple[int, ...], ref_shape: tuple[int, ...], dtype: np.dtype) -> bool:
    return dtype == np.float16 and image_shape == ref_shape


def _fit_pixel_reference(
    ref: np.ndarray,
    image_shape: tuple[int, ...],
    transform_type: Literal["pca", "standard", "minmax"],
) -> DomainAdapter:
    """Convert the reference to the uint8 working range, resize it to the image, and fit the target transformer."""
    original_dtype = ref.dtype
    if original_dtype == np.float16:
        if _is_half_reference_aligned(image_shape, ref.shape, original_dtype):
            ref = convert_dtype(ref, np.dtype(np.uint8))
        else:
            ref = convert_dtype(ref, np.float32)

    if ref.shape != image_shape:
        ref = fgeometric.resize(ref, cast("tuple[int, int]", image_shape[:2]), cv2.INTER_AREA)

    if ref.dtype != np.uint8:
        ref = convert_dtype(ref, np.dtype(np.uint8))

    transformer = {"pca": PCA, "standard": StandardScaler, "minmax": MinMaxScaler}[transform_type]()
    return DomainAdapter(transformer=transformer, ref_img=ref)


def _adapt_pixel_image(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    adapter: DomainAdapter,
    half_reference_aligned: bool,
    weight: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    original_dtype = img.dtype
    if original_dtype == np.float16 and not half_reference_aligned:
        img = convert_dtype(img, np.float32)
    if original_dtype != np.uint8:
        img = convert_dtype(img, np.dtype(np.uint8))

    image_uint8 = cast("NDArray[np.uint8]", img)
    transformed = cast("NDArray[np.uint8]", adapter(image_uint8))
    if original_dtype == np.uint8:
        image_float32 = image_uint8.astype(np.float32)
        transformed_float32 = transformed.astype(np.float32)
    else:
        image_float32 = convert_dtype(image_uint8, np.float32)
        transformed_float32 = convert_dtype(transformed, np.float32)
    result = add_weighted(image_float32, 1 - weight, transformed_float32, weight)
    return clip(result, out=result) if original_dtype == np.float32 else clip(result, original_dtype)


def low_freq_mutate(amp_src: np.ndarray, amp_trg: np.ndarray, beta: float) -> np.ndarray:
    image_shape = amp_src.shape[:2]

    border = int(np.floor(min(image_shape) * beta))

    center_x, center_y = fgeometric.center(image_shape)

    height, width = image_shape

    h1, h2 = max(0, int(center_y - border)), min(int(center_y + border), height)
    w1, w2 = max(0, int(center_x - border)), min(int(center_x + border), width)
    amp_src[h1:h2, w1:w2] = amp_trg[h1:h2, w1:w2]
    return amp_src


def fourier_domain_adaptation(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    target_img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    beta: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Fourier Domain Adaptation: swap low-frequency amplitude with target, keep phase. beta
    controls strength. Same shape as input.

    This function performs domain adaptation in the frequency domain by modifying the amplitude
    spectrum of the source image based on the target image's amplitude spectrum. It preserves
    the phase information of the source image, which helps maintain its content while adapting
    its style to match the target image.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The source image to be adapted. Can be
            grayscale or RGB.
        target_img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The target image used as a reference
            for adaptation.
            Should have the same dimensions as the source image; a smaller target works while the adaptation
            window still fits it.
        beta (float): The adaptation strength, typically in the range [0, 1].
            Higher values result in stronger adaptation towards the target image's style.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The adapted image with the same shape and type as
            the input image.

    Raises:
        ValueError: If the adaptation window, sized from the source image and beta, does not fit the target image.

    Note:
        - Both input images are converted to float32 for processing.
        - The function handles both grayscale (2D) and color (3D) images.
        - Grayscale inputs use an explicit singleton channel dimension.
        - The adaptation is performed channel-wise for color images.
        - The output is clipped to the valid range and preserves the original number of channels.

    The adaptation process involves the following steps for each channel:
    1. Compute the 2D Fourier Transform of both source and target images.
    2. Shift the zero frequency component to the center of the spectrum.
    3. Extract amplitude and phase information from the source image's spectrum.
    4. Mutate the source amplitude using the target amplitude and the beta parameter.
    5. Combine the mutated amplitude with the original phase.
    6. Perform the inverse Fourier Transform to obtain the adapted channel.

    The `low_freq_mutate` function (not shown here) is responsible for the actual
    amplitude mutation, focusing on low-frequency components which carry style information.

    Examples:
        >>> import numpy as np
        >>> from albumentations.augmentations.mixing.domain_adaptation_functional import fourier_domain_adaptation
        >>> source_img = np.random.rand(100, 100, 3).astype(np.float32)
        >>> target_img = np.random.rand(100, 100, 3).astype(np.float32)
        >>> adapted_img = fourier_domain_adaptation(source_img, target_img, beta=0.5)
        >>> assert adapted_img.shape == source_img.shape

    References:
        FDA: Fourier Domain Adaptation for Semantic Segmentation: Yang and Soatto, 2020, CVPR
            https://openaccess.thecvf.com/content_CVPR_2020/papers/Yang_FDA_Fourier_Domain_Adaptation_for_Semantic_Segmentation_CVPR_2020_paper.pdf

    """
    is_channel_less = img.ndim == 2
    if is_channel_less:
        img = img[..., None]
    if target_img.ndim == 2:
        target_img = target_img[..., None]
    height, width = img.shape[:2]
    window = _fda_low_frequency_window(height, width, beta)
    reference_amplitude = None if window is None else _fda_reference_amplitude(target_img, window, height, width)
    result = _fda_adapt_image(img, window, reference_amplitude)
    return result[..., 0] if is_channel_less else result


def fourier_domain_adaptation_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    target_img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    beta: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply `fourier_domain_adaptation` to a same-shape (N, H, W, C) batch that shares one target image.

    The low-frequency window and the target amplitude block depend only on the shape, beta and target, so the target FFT
    runs once for the batch, and not at all when the window is empty. Each frame still takes its own FFT round trip.
    """
    if target_img.ndim == 2:
        target_img = target_img[..., None]
    height, width = images.shape[1:3]
    window = _fda_low_frequency_window(height, width, beta)
    reference_amplitude = None if window is None else _fda_reference_amplitude(target_img, window, height, width)
    result = np.empty_like(images)
    for source, destination in zip(images, result, strict=True):
        destination[...] = _fda_adapt_image(source, window, reference_amplitude)
    return result


def _fda_low_frequency_window(height: int, width: int, beta: float) -> tuple[int, int, int, int] | None:
    """Return the centered low-frequency window (h1, h2, w1, w2) that FDA replaces, or None when it is empty."""
    border = int(np.floor(min(height, width) * beta))
    center_x, center_y = fgeometric.center((height, width))
    h1, h2 = max(0, int(center_y - border)), min(int(center_y + border), height)
    w1, w2 = max(0, int(center_x - border)), min(int(center_x + border), width)
    return (h1, h2, w1, w2) if h2 > h1 and w2 > w1 else None


def _fda_reference_amplitude(
    target_img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    window: tuple[int, int, int, int],
    height: int,
    width: int,
) -> NDArray[np.float32]:
    """Amplitude of the target spectrum over the source window, in unshifted FFT order of the window."""
    h1, h2, w1, w2 = window
    trg_height, trg_width = target_img.shape[:2]
    if h2 > trg_height or w2 > trg_width:
        raise ValueError(
            f"The adaptation window ({h2 - h1}, {w2 - w1}) does not fit the target image of shape "
            f"{(trg_height, trg_width)}",
        )
    trg_img = (
        convert_dtype(target_img, np.float32) if target_img.dtype.type is np.float16 else target_img.astype(np.float32)
    )
    trg_window = np.ix_(
        (np.arange(h1, h2) - trg_height // 2) % trg_height,
        (np.arange(w1, w2) - trg_width // 2) % trg_width,
    )
    return np.abs(fft.fft2(trg_img, axes=(0, 1))[trg_window])


def _fda_adapt_image(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    window: tuple[int, int, int, int] | None,
    reference_amplitude: NDArray[np.float32] | None,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Swap the low-frequency amplitude window of one (H, W, C) image for the reference amplitude, keeping its phase."""
    src_img = convert_dtype(img, np.float32) if img.dtype.type is np.float16 else img.astype(np.float32)
    height, width = src_img.shape[:2]
    fft_src = fft.fft2(src_img, axes=(0, 1))

    # Only the centered low-frequency window changes. Map it back to unshifted FFT coordinates
    # instead of shifting the whole spectrum.
    if window is not None and reference_amplitude is not None:
        h1, h2, w1, w2 = window
        index = np.ix_((np.arange(h1, h2) - height // 2) % height, (np.arange(w1, w2) - width // 2) % width)
        block = fft_src[index]
        amp_src = np.abs(block)
        # Keep the source phase; a zero source amplitude has phase 0, so it takes the target amplitude as is.
        # The ratio can exceed float32 range for tiny nonzero source amplitudes, so form it in float64.
        scale = np.divide(
            reference_amplitude.astype(np.float64),
            amp_src.astype(np.float64),
            out=np.zeros(amp_src.shape, dtype=np.float64),
            where=amp_src > 0,
        )
        fft_src[index] = np.where(amp_src > 0, block.astype(np.complex128) * scale, reference_amplitude)

    src_in_trg = fft.ifft2(fft_src, axes=(0, 1)).real
    return clip(src_in_trg, img.dtype)


def apply_histogram(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    reference_image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    blend_ratio: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Match input histogram to a reference, then blend with original. blend_ratio in [0,1]
    controls strength. Same shape and dtype as input.

    This function performs histogram matching between the input image and a reference image,
    then blends the result with the original input image based on the specified blend ratio.

    Args:
        img (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The input image to be transformed. Can be
            either grayscale or RGB.
            Supported dtypes: uint8, float16, float32 (floating values are in [0, 1]).
        reference_image (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The reference image used for
            histogram matching.
            Should have the same number of channels as the input image.
            Supported dtypes: uint8, float16, float32 (floating values are in [0, 1]).
        blend_ratio (float): The ratio for blending the matched image with the original image.
            Should be in the range [0, 1], where 0 means no change and 1 means full histogram matching.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: The transformed image after histogram matching
            and blending.
            The output will have the same shape and dtype as the input image.

    Supported image types:
        - Grayscale images: `(H, W, 1)` arrays
        - RGB images: `(H, W, 3)` arrays
        - Multispectral images: `(H, W, C)` arrays with C greater than 3

    Note:
        - If the input and reference images have different sizes, the reference image
          will be resized to match the input image's dimensions.
        - The function uses a custom implementation of histogram matching based on OpenCV and NumPy.
        - The function clips its output to the valid range and retains the input shape.

    """
    reference_uint8 = _prepare_histogram_reference(img.shape, img.dtype, reference_image)
    return _match_and_blend_histogram(
        img,
        reference_uint8,
        blend_ratio,
        reference_is_half=reference_image.dtype == np.float16,
        shapes_match=img.shape == reference_image.shape,
    )


def apply_histogram_images(
    images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    reference_image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    blend_ratio: float,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Apply `apply_histogram` to a same-shape (N, H, W, C) batch that shares one reference image.

    The reference is converted, resized and quantized to uint8 once. Each frame still matches its own histogram.
    """
    frame_shape = images.shape[1:]
    reference_uint8 = _prepare_histogram_reference(frame_shape, images.dtype, reference_image)
    reference_is_half = reference_image.dtype == np.float16
    shapes_match = frame_shape == reference_image.shape
    result = np.empty_like(images)
    for source, destination in zip(images, result, strict=True):
        destination[...] = _match_and_blend_histogram(
            source,
            reference_uint8,
            blend_ratio,
            reference_is_half=reference_is_half,
            shapes_match=shapes_match,
        )
    return result


def _prepare_histogram_reference(
    image_shape: tuple[int, ...],
    image_dtype: np.dtype,
    reference_image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
) -> NDArray[np.uint8]:
    """Resize the reference to the image and quantize it to the uint8 range `match_histograms` works in."""
    if image_dtype == np.float16 and reference_image.dtype == np.float16:
        if image_shape == reference_image.shape:
            return convert_dtype(reference_image, np.dtype(np.uint8))
        reference_image = convert_dtype(reference_image, np.float32)

    if image_shape[:2] != reference_image.shape[:2]:
        reference_image = fgeometric.resize(reference_image, cast("tuple[int, int]", image_shape[:2]), cv2.INTER_LINEAR)

    reference_image = reference_image.reshape(image_shape)
    if reference_image.dtype == np.uint8:
        return cast("NDArray[np.uint8]", reference_image)
    return convert_dtype(reference_image, np.dtype(np.uint8))


def _match_and_blend_histogram(
    img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    reference_uint8: NDArray[np.uint8],
    blend_ratio: float,
    *,
    reference_is_half: bool,
    shapes_match: bool,
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Match one image to the prepared uint8 reference and blend; float16 pairs keep their float32 blend."""
    original_dtype = img.dtype
    if original_dtype == np.float16 and reference_is_half:
        image_float32 = convert_dtype(img, np.float32)
        if shapes_match:
            image_uint8 = convert_dtype(img, np.dtype(np.uint8))
            matched_uint8 = match_histograms(image_uint8, reference_uint8)
            del image_uint8
            matched_float32 = convert_dtype(matched_uint8, np.float32)
            half_result = add_weighted(matched_float32, blend_ratio, image_float32, 1 - blend_ratio)
            return clip(half_result, original_dtype)
        img = image_float32

    matched = match_histograms(img, reference_uint8)
    result = add_weighted(matched, blend_ratio, img, 1 - blend_ratio)
    return result if result.dtype == np.uint8 else clip(result, original_dtype)


def match_histograms(
    image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
    reference: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
    """Adjust image so its CDF matches the reference, per channel. Uses uint8 CDFs and restores
    the input dtype; the reference is quantized separately. Reference may be resized.

    The adjustment is applied separately for each channel.

    Args:
        image (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Input image. Can be gray-scale or in
            color.
        reference (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): Image to match histogram of. Must
            have the same number of channels as image.
        channel_axis (int | None): If None, the image is assumed to be a grayscale (single channel) image.
            Otherwise, this indicates which axis of the array corresponds to channels.

    Returns:
        NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]: Transformed input image.

    Raises:
        ValueError: Thrown when the number of channels in the input image and the reference differ.

    """
    image, input_dtype = to_uint8_working_image(image)
    reference_uint8 = np.asarray(
        reference if reference.dtype.type is np.uint8 else convert_dtype(reference, np.uint8),
        dtype=np.uint8,
    )

    matched = match_histograms_uint8(image, reference_uint8)
    return restore_uint8_working_image(matched, input_dtype)
