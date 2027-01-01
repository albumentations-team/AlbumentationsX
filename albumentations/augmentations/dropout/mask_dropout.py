"""Implementation of mask-based dropout augmentation.

This module provides the MaskDropout transform, which identifies objects in a segmentation mask
and drops out random objects completely. This augmentation is particularly useful for instance
segmentation and object detection tasks, as it simulates occlusions or missing objects in a
semantically meaningful way, rather than dropping out random pixels or regions.
"""

import warnings
from typing import Annotated, Any, Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic.functional_validators import AfterValidator

import albumentations.augmentations.dropout.functional as fdropout
from albumentations.augmentations.pixel._functional_shared import to_uint8_working_image
from albumentations.core.bbox_utils import BboxProcessor, denormalize_bboxes, normalize_bboxes
from albumentations.core.invocation import SamplingContext
from albumentations.core.keypoints_utils import KeypointsProcessor
from albumentations.core.pydantic import check_range_bounds
from albumentations.core.transform_params import SampledParams, TargetSet
from albumentations.core.transforms_interface import BaseTransformInitSchema, DualTransform
from albumentations.core.type_definitions import VECTOR_FIELD_TARGETS, ImageUInt8, Targets

__all__ = ["MaskDropout"]


class MaskDropout(DualTransform):
    """Dropout random objects in a mask; zero those regions in image and mask. max_objects_range, fill,
    fill_mask; filters bboxes/keypoints by visibility.

    This transform identifies objects in the mask (where each unique non-zero value represents a distinct object),
    randomly selects a number of these objects, and sets their corresponding regions to zero in both the image and mask.
    It can also handle bounding boxes and keypoints, removing or adjusting them based on the dropout regions.

    Args:
        max_objects_range (tuple[int, int]): Inclusive range `(min, max)` for the number of objects
            to dropout per image.
        fill (float | str): Value to fill dropped out regions in the image.
            Can be one of:
            - float: Constant value to fill the regions (e.g., 0 for black, 255 for white)
            - "inpaint_telea": Use Telea inpainting algorithm
            - "inpaint_ns": Use Navier-Stokes inpainting algorithm
            - "grayscale": Convert dropped regions to grayscale while preserving channel count
        fill_mask (float): Value to fill the dropped out regions in the mask.
        min_area (float): Minimum area (in pixels) of a bounding box that must remain visible after dropout to be kept.
            Only applicable if bounding box augmentation is enabled. Default: 0.0
        min_visibility (float): Minimum visibility ratio (visible area / total area) of a bounding box after dropout
            to be kept. Only applicable if bounding box augmentation is enabled. Default: 0.0
        p (float): Probability of applying the transform. Default: 0.5.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32

    Supported bboxes:
        hbb

    Note:
        - The mask should be a single-channel image where 0 represents the background and non-zero values represent
          different object instances.
        - For bounding box and keypoint augmentation, make sure to set up the corresponding processors in the pipeline.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.zeros((100, 100), dtype=np.uint8)
        >>> mask[20:40, 20:40] = 1  # Object 1
        >>> mask[60:80, 60:80] = 2  # Object 2
        >>> bboxes = np.array([[20, 20, 40, 40], [60, 60, 80, 80]], dtype=np.float32)
        >>> bbox_labels = [1, 2]
        >>> keypoints = np.array([[30, 30], [70, 70]], dtype=np.float32)
        >>> keypoint_labels = [0, 1]
        >>>
        >>> # Define the transform with tuple for max_objects_range
        >>> transform = A.Compose(
        ...     transforms=[
        ...         A.MaskDropout(
        ...             max_objects_range=(1, 2),  # Using tuple to specify min and max objects to drop
        ...             fill=0,  # Fill value for dropped regions in image
        ...             fill_mask=0,  # Fill value for dropped regions in mask
        ...             p=1.0
        ...         ),
        ...     ],
        ...     bbox_params=A.BboxParams(
        ...         coord_format='pascal_voc',
        ...         label_fields=['bbox_labels'],
        ...         min_area=1,
        ...         min_visibility=0.1
        ...     ),
        ...     keypoint_params=A.KeypointParams(
        ...         coord_format='xy',
        ...         label_fields=['keypoint_labels'],
        ...         remove_invisible=True
        ...     )
        ... )
        >>>
        >>> # Apply the transform
        >>> transformed = transform(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> transformed_image = transformed['image']  # Image with dropped out regions
        >>> transformed_mask = transformed['mask']    # Mask with dropped out regions
        >>> transformed_bboxes = transformed['bboxes']  # Remaining bboxes after dropout
        >>> transformed_bbox_labels = transformed['bbox_labels']  # Labels for remaining bboxes
        >>> transformed_keypoints = transformed['keypoints']  # Remaining keypoints after dropout
        >>> transformed_keypoint_labels = transformed['keypoint_labels']  # Labels for remaining keypoints

    """

    _targets = (
        Targets.IMAGE,
        Targets.IMAGES,
        Targets.MASK,
        Targets.MASKS,
        Targets.BBOXES,
        Targets.KEYPOINTS,
        Targets.VOLUME,
        Targets.VOLUMES,
        Targets.MASK3D,
        Targets.MASKS3D,
        *VECTOR_FIELD_TARGETS,
    )

    class InitSchema(BaseTransformInitSchema):
        max_objects_range: Annotated[
            tuple[int, int],
            AfterValidator(check_range_bounds(1)),
        ]

        fill: float | Literal["inpaint_telea", "inpaint_ns", "grayscale"]
        fill_mask: float

    def __init__(
        self,
        max_objects_range: tuple[int, int] = (1, 1),
        fill: float | Literal["inpaint_telea", "inpaint_ns", "grayscale"] = 0,
        fill_mask: float = 0,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.max_objects_range = max_objects_range
        self.fill = fill
        self.fill_mask = fill_mask

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        if "mask" not in data:
            # Objects are read from `mask`. A `masks` stack alone says nothing about which to drop.
            warnings.warn("MaskDropout: without a `mask` there are no objects to drop.", UserWarning, stacklevel=2)
            sampling.applied_overrides["max_objects_range"] = 0
            return SampledParams(params={"dropout_mask": None})

        mask = data["mask"]
        # A zero-channel mask has no objects.
        mask = np.squeeze(mask, axis=-1) if mask.shape[-1] else np.zeros(mask.shape[:2], dtype=mask.dtype)

        label_image, num_labels = fdropout.label(mask, return_num=True)

        if num_labels == 0:
            dropout_mask = None
            objects_to_drop = 0
        else:
            objects_to_drop = sampling.py_random.randint(*self.max_objects_range)
            objects_to_drop = min(num_labels, objects_to_drop)

            if objects_to_drop == num_labels:
                dropout_mask = mask > 0
            else:
                labels_index = sampling.py_random.sample(range(1, num_labels + 1), objects_to_drop)
                dropout_mask = fdropout.select_labels(label_image, labels_index, num_labels)

        sampling.applied_overrides["max_objects_range"] = objects_to_drop

        return SampledParams(params={"dropout_mask": dropout_mask})

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        dropout_mask: np.ndarray | None,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if dropout_mask is None:
            return img

        if self.fill == "grayscale":
            return fdropout.fill_mask_with_grayscale(img, dropout_mask)

        if isinstance(self.fill, str):
            _, _, width, height = cv2.boundingRect(dropout_mask)
            radius = max(1, min(3, max(width, height) // 2))
            inpaint_method = cv2.INPAINT_TELEA if self.fill == "inpaint_telea" else cv2.INPAINT_NS
            # OpenCV inpaints these inputs natively and drops a single channel axis.
            if img.dtype == np.uint8 or (img.dtype == np.float32 and img.shape[-1] == 1):
                result = fdropout.inpaint(img, dropout_mask, radius, inpaint_method).reshape(img.shape)
                return cast("NDArray[np.uint8] | NDArray[np.float32]", result)
            working, _ = to_uint8_working_image(img)
            result = fdropout.inpaint(working, dropout_mask, radius, inpaint_method).reshape(img.shape)
            return fdropout.restore_inpainted(cast("ImageUInt8", result), img, dropout_mask)

        return fdropout.fill_masked_pixels(img, dropout_mask, self.fill)

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        dropout_mask: np.ndarray | None,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if dropout_mask is None or self.fill_mask is None:
            return mask

        return fdropout.fill_masked_pixels(mask, dropout_mask, self.fill_mask)

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        dropout_mask: np.ndarray | None,
        shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        if dropout_mask is None:
            return bboxes

        processor = cast("BboxProcessor", self.get_processor("bboxes"))
        if processor is None:
            return bboxes

        image_shape = shape[:2]

        denormalized_bboxes = denormalize_bboxes(bboxes, image_shape)

        result = fdropout.mask_dropout_bboxes(
            denormalized_bboxes,
            dropout_mask,
            image_shape,
            processor.params.min_area,
            processor.params.min_visibility,
        )

        return normalize_bboxes(result, image_shape)

    def apply_to_keypoints(self, keypoints: np.ndarray, dropout_mask: np.ndarray | None, **params: Any) -> np.ndarray:
        if dropout_mask is None:
            return keypoints
        processor = cast("KeypointsProcessor", self.get_processor("keypoints"))

        if processor is None or not processor.params.remove_invisible:
            return keypoints

        return fdropout.mask_dropout_keypoints(keypoints, dropout_mask)
