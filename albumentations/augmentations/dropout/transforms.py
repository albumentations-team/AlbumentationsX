"""Transform classes for dropout-based augmentations.

This module contains transform classes for various dropout techniques used in image
augmentation. It provides the base dropout class and specialized implementations like
PixelDropout. These transforms randomly remove or modify pixels, channels, or regions
in images, which can help models become more robust to occlusions and missing information.
"""

from typing import Any, ClassVar, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from albumentations.augmentations.dropout import functional as fdropout
from albumentations.augmentations.dropout.functional import (
    FillValueLiteral,
    cutout,
    cutout_on_volume,
    filter_bboxes_by_holes,
    filter_keypoints_in_holes,
)
from albumentations.augmentations.pixel import functional as fpixel
from albumentations.core.bbox_utils import BboxProcessor, denormalize_bboxes, normalize_bboxes
from albumentations.core.invocation import SamplingContext
from albumentations.core.keypoints_utils import KeypointsProcessor
from albumentations.core.transform_params import (
    SampledParams,
    TargetParams,
    TargetRequirement,
    TargetSet,
    TargetView,
    requirements_for_views,
)
from albumentations.core.transforms_interface import BaseTransformInitSchema, DualTransform
from albumentations.core.type_definitions import ALL_GEOMETRIC_TARGETS, Targets, VolumeType

__all__ = ["PixelDropout"]

DropoutFillValue = tuple[float, ...] | float | FillValueLiteral


def _pixel_dropout_reference(view: TargetView) -> np.ndarray:
    value = view.value
    if view.canonical_type in {"volumes", "masks3d"}:
        if value.shape[0] == 0 or value.shape[1] == 0:
            return np.empty(value.shape[2:], dtype=value.dtype)
        return value[0, 0]
    if view.canonical_type in {"images", "volume", "masks", "mask3d"}:
        if value.shape[0] == 0:
            return np.empty(value.shape[1:], dtype=value.dtype)
        return value[0]
    return value


def _pixel_dropout_is_empty(view: TargetView) -> bool:
    if view.canonical_type in {"volumes", "masks3d"}:
        return view.value.shape[0] == 0 or view.value.shape[1] == 0
    return view.canonical_type in {"images", "volume", "masks", "mask3d"} and view.value.shape[0] == 0


def _pixel_dropout_group_key(view: TargetView) -> tuple[Any, ...]:
    descriptor = view.descriptor
    return (
        "mask" if view.canonical_type in {"mask", "masks", "mask3d", "masks3d"} else "image",
        descriptor.shape,
        descriptor.value_scale,
        descriptor.sampling_topology,
    )


def _pixel_dropout_group(
    views: tuple[TargetView, ...],
    params: dict[str, Any],
    *,
    annotations: tuple[TargetView, ...] = (),
) -> TargetParams:
    target_views = list(views)
    requirements = requirements_for_views(views, shape=True, dtype=True, sampling_topology=True)
    target_views.extend(annotations)
    requirements.update({view.name: TargetRequirement() for view in annotations})
    return TargetParams(
        targets=tuple(view.name for view in target_views),
        params=params,
        requirements=requirements,
    )


class BaseDropoutInitSchema(BaseTransformInitSchema):
    fill: DropoutFillValue
    fill_mask: tuple[float, ...] | float | None


class BaseDropout(DualTransform):
    """Base class for dropout-style transforms. Shared cutout, fill, fill_mask; subclasses implement
    sample_parameters and hole generation.

    This class provides common functionality for various dropout techniques,
    including applying cutouts to images and masks.

    Args:
        fill (float | tuple[float, ...] | str):
            Value to fill dropped regions.
        fill_mask (tuple[float, ...] | float | None): Value to fill
            dropped regions in the mask. If None, the mask is not modified.
        p (float): Probability of applying the transform.

    Targets:
        image, mask, bboxes, keypoints, volume, mask3d

    Image types:
        uint8, float16, float32

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> # Example of a custom dropout transform inheriting from BaseDropout
        >>> class CustomDropout(A.BaseDropout):
        ...     def __init__(self, num_holes_range=(4, 8), hole_size_range=(10, 20), *args, **kwargs):
        ...         super().__init__(*args, **kwargs)
        ...         self.num_holes_range = num_holes_range
        ...         self.hole_size_range = hole_size_range
        ...
        ...     def sample_parameters(self, params, data, targets, sampling):
        ...         img = data["image"]
        ...         height, width = img.shape[:2]
        ...
        ...         # Generate random holes
        ...         num_holes = sampling.py_random.randint(*self.num_holes_range)
        ...         hole_sizes = [sampling.py_random.randint(*self.hole_size_range) for _ in range(num_holes)]
        ...
        ...         holes = []
        ...         for i in range(num_holes):
        ...             # Random position for each hole
        ...             x1 = sampling.py_random.randint(0, max(1, width - hole_sizes[i]))
        ...             y1 = sampling.py_random.randint(0, max(1, height - hole_sizes[i]))
        ...             x2 = min(width, x1 + hole_sizes[i])
        ...             y2 = min(height, y1 + hole_sizes[i])
        ...             holes.append([x1, y1, x2, y2])
        ...
        ...         from albumentations.core.transform_params import SampledParams
        ...
        ...         return SampledParams(params={
        ...             "holes": np.array(holes) if holes else np.empty((0, 4), dtype=np.int32),
        ...             "seed": int(sampling.random_generator.integers(0, 100000)),
        ...         })
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> bboxes = np.array([[0.1, 0.1, 0.4, 0.4], [0.6, 0.6, 0.9, 0.9]])
        >>>
        >>> # Create a transform with custom dropout
        >>> transform = A.Compose([
        ...     CustomDropout(
        ...         num_holes_range=(3, 6),       # Generate 3-6 random holes
        ...         hole_size_range=(5, 15),      # Holes of size 5-15 pixels
        ...         fill=0,                       # Fill holes with black
        ...         fill_mask=1,                  # Fill mask holes with 1
        ...         p=1.0                         # Always apply for this example
        ...     )
        ... ], bbox_params=A.BboxParams(format='yolo', min_visibility=0.3))
        >>>
        >>> # Apply the transform
        >>> transformed = transform(image=image, mask=mask, bboxes=bboxes)
        >>>
        >>> # Get the transformed data
        >>> dropout_image = transformed["image"]      # Image with random holes filled with 0
        >>> dropout_mask = transformed["mask"]        # Mask with same holes filled with 1
        >>> dropout_bboxes = transformed["bboxes"]    # Bboxes filtered by visibility threshold

    """

    _targets: tuple[Targets | str, ...] | Targets | str = ALL_GEOMETRIC_TARGETS

    InitSchema: ClassVar[type[BaseTransformInitSchema]] = BaseDropoutInitSchema

    def __init__(
        self,
        fill: DropoutFillValue,
        fill_mask: tuple[float, ...] | float | None,
        p: float,
    ):
        super().__init__(p=p)
        if fill == "grayscale" and fill_mask is not None:
            raise ValueError("fill_mask must be None when fill='grayscale'")
        self.fill = fill
        self.fill_mask = fill_mask

    def _validate_fill_channel_count(
        self, data: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | VolumeType, channel_ndims: set[int]
    ) -> None:
        num_channels = data.shape[-1] if data.ndim in channel_ndims else 1

        if self.fill in {"inpaint_telea", "inpaint_ns"} and num_channels not in {1, 3}:
            raise ValueError("Inpainting works only for 1 or 3 channel images")

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        holes: np.ndarray,
        seed: int,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if holes.size == 0:
            return img
        self._validate_fill_channel_count(img, {2, 3})
        return cutout(img, holes, self.fill, np.random.default_rng(seed))

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        holes: np.ndarray,
        seed: int,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if holes.size == 0:
            return images
        self._validate_fill_channel_count(images, {4})
        # Images (N, H, W, C) have the same structure as a volume (D, H, W, C)
        return cutout_on_volume(images, holes, self.fill, np.random.default_rng(seed))

    def apply_to_volume(self, volume: VolumeType, holes: np.ndarray, seed: int, **params: Any) -> VolumeType:
        # Volume (D, H, W, C) has the same structure as images (N, H, W, C)
        # We can reuse the same logic
        return self.apply_to_images(volume, holes, seed, **params)

    def apply_to_mask3d(self, mask3d: VolumeType, holes: np.ndarray, seed: int, **params: Any) -> VolumeType:
        if self.fill_mask is None or holes.size == 0:
            return mask3d
        return cutout_on_volume(mask3d, holes, self.fill_mask, np.random.default_rng(seed))

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        holes: np.ndarray,
        seed: int,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if self.fill_mask is None or holes.size == 0:
            return mask
        return cutout(mask, holes, self.fill_mask, np.random.default_rng(seed))

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        holes: np.ndarray,
        shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        if holes.size == 0:
            return bboxes
        processor = cast("BboxProcessor", self.get_processor("bboxes"))
        if processor is None:
            return bboxes

        image_shape = shape[:2]
        denormalized_bboxes = denormalize_bboxes(bboxes, image_shape)

        return normalize_bboxes(
            filter_bboxes_by_holes(
                denormalized_bboxes,
                holes,
                image_shape,
                min_area=processor.params.min_area,
                min_visibility=processor.params.min_visibility,
            ),
            image_shape,
        )

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        holes: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        if holes.size == 0:
            return keypoints
        processor = cast("KeypointsProcessor", self.get_processor("keypoints"))

        if processor is None or not processor.params.remove_invisible:
            return keypoints

        return filter_keypoints_in_holes(keypoints, holes)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        raise NotImplementedError("Subclasses must implement this method.")


class PixelDropout(DualTransform):
    """Drop random pixels. dropout_prob, per_channel, drop_value; applies to image and mask. Fill:
    constant, random, or inpainting.

    This transform randomly sets pixels in the image to a specified value, effectively "dropping out" those pixels.
    It can be applied to both the image and its corresponding mask.

    Args:
        dropout_prob (float): Probability of dropping out each pixel. Should be in the range [0, 1].
            Default: 0.01

        per_channel (bool): If True, the dropout mask will be generated independently for each channel.
            If False, the same dropout mask will be applied to all channels.
            Default: False

        drop_value (float | tuple[float, ...] | None): Value to assign to the dropped pixels.
            If None, the value will be randomly sampled for each application:
                - For uint8 images: Random integer in [0, 255]
                - For float32 images: Random float in [0, 1]
            If a single number, that value will be used for all dropped pixels.
            If a sequence, it should contain one value per channel.
            Default: 0

        mask_drop_value (float | tuple[float, ...] | None): Value to assign to dropped pixels in the mask.
            If None, the mask will remain unchanged.
            If a single number, that value will be used for all dropped pixels in the mask.
            If a sequence, it should contain one value per channel.
            Default: None

        p (float): Probability of applying the transform. Should be in the range [0, 1].
            Default: 0.5

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb, obb

    Note:
        - When applied to bounding boxes, this transform may cause some boxes to have zero area
          if all pixels within the box are dropped. Such boxes will be removed.
        - When applied to keypoints, keypoints that fall on dropped pixels will be removed if
          the keypoint processor is configured to remove invisible keypoints.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> transform = A.PixelDropout(dropout_prob=0.1, per_channel=True, p=1.0)
        >>> result = transform(image=image, mask=mask)
        >>> dropped_image, dropped_mask = result['image'], result['mask']

    See Also:
        - ChannelDropout: Replace entire channels selected from an eligible set.

    """

    class InitSchema(BaseTransformInitSchema):
        dropout_prob: float = Field(ge=0, le=1)
        per_channel: bool
        drop_value: tuple[float, ...] | float | None
        mask_drop_value: tuple[float, ...] | float | None

    _targets = ALL_GEOMETRIC_TARGETS
    _supported_bbox_types: frozenset[str] = frozenset({"hbb", "obb"})
    _sampling_spatial_rank = None

    def __init__(
        self,
        dropout_prob: float = 0.01,
        per_channel: bool = False,
        drop_value: tuple[float, ...] | float | None = 0,
        mask_drop_value: tuple[float, ...] | float | None = None,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.dropout_prob = dropout_prob
        self.per_channel = per_channel
        self.drop_value = drop_value
        self.mask_drop_value = mask_drop_value

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        drop_mask: np.ndarray | None,
        drop_values: np.ndarray | None,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if drop_mask is None or drop_values is None:
            return img
        return fpixel.pixel_dropout(img, drop_mask, drop_values)

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        drop_mask: np.ndarray | None,
        drop_values: np.ndarray | None,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return self.apply(images, drop_mask, drop_values, **params)

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        drop_mask: np.ndarray | None,
        drop_values: np.ndarray | None,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if self.mask_drop_value is None or drop_mask is None or drop_values is None:
            return mask

        return fpixel.pixel_dropout(mask, drop_mask, drop_values)

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        drop_mask: np.ndarray | None,
        shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        if drop_mask is None or self.per_channel:
            return bboxes

        processor = cast("BboxProcessor", self.get_processor("bboxes"))
        if processor is None:
            return bboxes

        image_shape = shape[:2]
        # Without per_channel every channel drops the same pixels, so one plane describes them all.
        if drop_mask.ndim == 3:
            drop_mask = drop_mask[..., 0]

        denormalized_bboxes = denormalize_bboxes(bboxes, image_shape)
        result = fdropout.mask_dropout_bboxes(
            denormalized_bboxes,
            drop_mask,
            image_shape,
            processor.params.min_area,
            processor.params.min_visibility,
        )

        return normalize_bboxes(result, image_shape)

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        **params: Any,
    ) -> np.ndarray:
        return keypoints

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        sampling.applied_overrides["dropout_prob"] = self.dropout_prob
        annotations = tuple(view for view in targets.ordered if view.canonical_type in {"bboxes", "keypoints"})
        annotations_attached = False
        groups: list[TargetParams] = []

        for views in targets.group_image_like_by(_pixel_dropout_group_key):
            reference = _pixel_dropout_reference(views[0])
            groups.append(
                _pixel_dropout_group(
                    views,
                    {
                        "drop_mask": None
                        if _pixel_dropout_is_empty(views[0])
                        else fpixel.get_drop_mask(
                            reference.shape,
                            self.per_channel,
                            self.dropout_prob,
                            sampling.random_generator,
                        ),
                        "drop_values": None
                        if _pixel_dropout_is_empty(views[0])
                        else fpixel.prepare_drop_values(
                            reference,
                            self.drop_value,
                            sampling.random_generator,
                        ),
                    },
                    annotations=annotations if not annotations_attached else (),
                )
            )
            annotations_attached = annotations_attached or bool(annotations)

        for views in targets.group_by(_pixel_dropout_group_key):
            if not views or views[0].canonical_type not in {"mask", "masks", "mask3d", "masks3d"}:
                continue
            reference = _pixel_dropout_reference(views[0])
            groups.append(
                _pixel_dropout_group(
                    views,
                    {
                        "drop_mask": (
                            None
                            if _pixel_dropout_is_empty(views[0])
                            else (
                                fpixel.get_drop_mask(
                                    reference.shape,
                                    self.per_channel,
                                    self.dropout_prob,
                                    sampling.random_generator,
                                )
                                if self.mask_drop_value is not None
                                else None
                            )
                        ),
                        "drop_values": (
                            None
                            if _pixel_dropout_is_empty(views[0])
                            else (
                                fpixel.prepare_drop_values(
                                    reference,
                                    self.mask_drop_value,
                                    sampling.random_generator,
                                )
                                if self.mask_drop_value is not None
                                else None
                            )
                        ),
                    },
                    annotations=annotations if not annotations_attached else (),
                )
            )
            annotations_attached = annotations_attached or bool(annotations)

        return SampledParams(params={}, target_params=tuple(groups))
