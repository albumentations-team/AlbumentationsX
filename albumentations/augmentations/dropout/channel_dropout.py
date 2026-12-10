"""Drop a fraction of eligible image channels."""

import warnings
from decimal import Decimal
from typing import Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, field_validator

from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import (
    SampledParams,
    TargetParams,
    TargetSet,
    requirements_for_views,
)
from albumentations.core.transforms_interface import BaseTransformInitSchema, ImageOnlyTransform
from albumentations.core.type_definitions import VolumeType

from .functional import channel_dropout

__all__ = ["ChannelDropout"]


class ChannelDropout(ImageOnlyTransform):
    """Replace a fraction of eligible channels with a fill value to model missing spectral bands
    or unavailable sensors while retaining at least one input channel.

    Args:
        channels_to_drop (tuple[int, ...] | None): Unique, non-negative channel indices eligible for
            dropout. None makes every input channel eligible. An explicit sequence must be
            non-empty; indices an input does not have are ignored with a `UserWarning`. Default: None.
        dropout_ratio (float): Fraction of eligible channels to replace, in [0, 1]. The count
            is rounded to the nearest integer using decimal half-up rounding, then capped at the
            total number of input channels minus one. Default: 0.5.
        fill (float | Literal["mean"]): A constant in the input dtype's image range, or
            "mean" to replace each selected channel with its own spatial mean. Means are
            computed separately for each image or volume, over all pixels or voxels in
            that channel. For uint8, the mean is rounded to the nearest integer. Positive
            and negative zero are equivalent. Default: 0.
        p (float): Probability of applying the transform, in [0, 1]. Default: 0.5.

    Targets:
        image, images, volume, volumes

    Image types:
        uint8, float16, float32

    Number of channels:
        Any

    Note:
        - Channels are selected uniformly without replacement from the eligible set.
        - The fraction is measured against eligible channels, not all input channels.
          With four eligible channels, dropout_ratio=0.5 selects two of them.
        - At least one input channel is retained. A single-channel input is unchanged.
        - A zero ratio or a count rounded to zero leaves the input unchanged.
        - Targets with equal channel counts share the selected indices, including all
          frames in an image batch and all slices in a volume. Different channel counts
          receive separate selections.
        - Retained channel values are unchanged; no dropout rescaling is applied.

    Raises:
        ValueError: If channels_to_drop is empty or contains duplicate or negative indices, or if dropout_ratio
            is outside [0, 1].

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.ones((64, 96, 10), dtype=np.float32)
        >>> transform = A.ChannelDropout(
        ...     channels_to_drop=(0, 2, 4, 6), dropout_ratio=0.5, p=1.0,
        ... )
        >>> result = transform(image=image)["image"]
        >>> assert np.count_nonzero(np.all(result == 0, axis=(0, 1))) == 2
        >>> np.testing.assert_array_equal(result[..., (1, 3, 5, 7, 8, 9)], 1)

        Replace the first channel with its average intensity:

        >>> image = np.array([[[20, 100], [40, 200]]], dtype=np.uint8)
        >>> transform = A.ChannelDropout(channels_to_drop=(0,), dropout_ratio=1, fill="mean", p=1.0)
        >>> np.testing.assert_array_equal(transform(image=image)["image"], [[[30, 100], [30, 200]]])

    See Also:
        - PixelDropout: Replace individual pixels instead of entire channels.
        - CoarseDropout: Replace rectangular spatial regions.

    """

    class InitSchema(BaseTransformInitSchema):
        channels_to_drop: (
            Annotated[
                tuple[Annotated[int, Field(strict=True, ge=0)], ...],
                Field(min_length=1),
            ]
            | None
        )
        dropout_ratio: float = Field(ge=0, le=1)
        fill: float | Literal["mean"]

        @field_validator("channels_to_drop")
        @classmethod
        def _validate_channels_to_drop(cls, value: tuple[int, ...] | None) -> tuple[int, ...] | None:
            if value is not None and len(value) != len(set(value)):
                raise ValueError("channels_to_drop must not contain duplicate indices")
            return value

    def __init__(
        self,
        channels_to_drop: tuple[int, ...] | None = None,
        dropout_ratio: float = 0.5,
        fill: float | Literal["mean"] = 0,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.channels_to_drop = channels_to_drop
        self.dropout_ratio = dropout_ratio
        self.fill = fill

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        selected_channels: tuple[int, ...],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return channel_dropout(img, selected_channels, self.fill)

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        selected_channels: tuple[int, ...],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return channel_dropout(images, selected_channels, self.fill, batched=True)

    def apply_to_volume(self, volume: VolumeType, selected_channels: tuple[int, ...], **params: Any) -> VolumeType:
        return channel_dropout(volume, selected_channels, self.fill)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        ratio_numerator, ratio_denominator = Decimal(str(self.dropout_ratio)).as_integer_ratio()
        groups: list[TargetParams] = []
        for views in targets.group_image_like_by(lambda view: view.descriptor.channels):
            num_channels = views[0].descriptor.channels or 1
            eligible_channels = range(num_channels) if self.channels_to_drop is None else self.channels_to_drop
            if self.channels_to_drop is not None and max(self.channels_to_drop) >= num_channels:
                warnings.warn(
                    "channels_to_drop has indices the input does not have; they are ignored.",
                    UserWarning,
                    stacklevel=2,
                )
                eligible_channels = tuple(channel for channel in self.channels_to_drop if channel < num_channels)
            num_drop_channels = min(
                (2 * len(eligible_channels) * ratio_numerator + ratio_denominator) // (2 * ratio_denominator),
                num_channels - 1,
            )
            selected_channels = tuple(sampling.py_random.sample(eligible_channels, k=num_drop_channels))
            groups.append(
                TargetParams(
                    targets=tuple(view.name for view in views),
                    params={"selected_channels": selected_channels},
                    requirements=requirements_for_views(views, channels=True),
                ),
            )
        return SampledParams(params={}, target_params=tuple(groups))
