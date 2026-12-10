"""Bounding-box-aware safe crop transforms."""

from typing import Annotated, Any, ClassVar, cast

from numpy.typing import NDArray

from albumentations.augmentations.geometric._functional_vector_fields import crop_and_resize_vector_field_2d
from albumentations.core.bbox_utils import BboxProcessor, obb_corner_extents
from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import SampledParams, TargetSet

from ._transforms_shared import (
    ALL_GEOMETRIC_TARGETS,
    CV2_INTER_LINEAR,
    CV2_INTER_NEAREST,
    AfterValidator,
    BaseTransformInitSchema,
    BorderModeType,
    Field,
    FullInterpolationType,
    check_range_bounds,
    cv2,
    denormalize_bboxes,
    fcrops,
    fgeometric,
    math,
    nondecreasing,
    np,
    union_of_bboxes,
)
from .base import (
    BaseCrop,
    BaseCropAndPad,
)

# Normalized overshoot that float32 coordinates can add to a box edge lying on a whole pixel. It stays below the
# tolerance of OBB clipping, so a crop edge snapped by it cannot reset the angle of a kept OBB.
_EDGE_TOLERANCE = 5e-7


def _whole_pixel_ceil(value: float, size: int) -> int:
    """Round a pixel coordinate up to a whole pixel, ignoring float32 noise above a whole pixel."""
    return math.ceil(value - _EDGE_TOLERANCE * size)


def _extents_to_contain(bboxes: np.ndarray, shape: tuple[int, int], params: dict[str, Any]) -> np.ndarray:
    """Return the normalized extents a crop must cover to keep each box: the stored coordinates of an HBB, the rotated
    corners of an OBB, whose stored coordinates describe it before rotation.
    """
    if params.get("bbox_type") == "obb":
        return obb_corner_extents(bboxes, shape)
    return bboxes


class _BBoxSafeRandomCropInitSchema(BaseTransformInitSchema):
    erosion_rate: float = Field(
        ge=0.0,
        le=1.0,
    )


class BBoxSafeRandomCrop(BaseCrop):
    """Random crop that keeps all bboxes inside (erosion_rate). Use when losing any object
    is unacceptable. For at least one bbox use AtLeastOneBBoxRandomCrop.

    Similar to AtLeastOneBboxRandomCrop, but with a key difference:
    - BBoxSafeRandomCrop ensures ALL bounding boxes are preserved in the crop when erosion_rate=0.0
    - AtLeastOneBboxRandomCrop ensures AT LEAST ONE bounding box is present in the crop

    This makes BBoxSafeRandomCrop more suitable for scenarios where:
    - You need to preserve all objects in the scene
    - Losing any bounding box would be problematic (e.g., rare object classes)
    - You're training a model that needs to detect multiple objects simultaneously

    The algorithm:
    1. If bounding boxes exist:
        - Computes the union of all bounding boxes, taken over the rotated corners for OBB
        - Applies erosion based on erosion_rate to this union
        - Clips the eroded union to valid image coordinates [0,1]
        - Randomly samples crop coordinates within the clipped union area
    2. If no bounding boxes exist:
        - Computes crop height based on erosion_rate
        - Sets crop width to maintain original aspect ratio
        - Randomly places the crop within the image

    Args:
        erosion_rate (float): Controls how much the valid crop region can deviate from the bbox union.
            Must be in range [0.0, 1.0].
            - 0.0: crop must contain the exact bbox union (safest option that guarantees all boxes are preserved)
            - 1.0: crop can deviate maximally from the bbox union (increases likelihood of cutting off some boxes)
            Defaults to 0.0.
        p (float, optional): Probability of applying the transform. Defaults to 1.0.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb, obb
    Raises:
        CropSizeError: If requested crop size exceeds image dimensions

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> bboxes = np.array([[10, 10, 50, 50], [40, 40, 80, 80]], dtype=np.float32)
        >>> bbox_labels = [1, 2]
        >>> keypoints = np.array([[20, 30], [60, 70]], dtype=np.float32)
        >>> keypoint_labels = [0, 1]
        >>>
        >>> # Define transform with erosion_rate parameter
        >>> transform = A.Compose([
        ...     A.BBoxSafeRandomCrop(erosion_rate=0.2),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']),
        ...    keypoint_params=A.KeypointParams(coord_format='xy', label_fields=['keypoint_labels']))
        >>>
        >>> # Apply the transform
        >>> result = transform(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> # Get the transformed data
        >>> transformed_image = result['image']  # Cropped image containing all bboxes
        >>> transformed_mask = result['mask']    # Cropped mask
        >>> transformed_bboxes = result['bboxes']  # All bounding boxes preserved with adjusted coordinates
        >>> transformed_bbox_labels = result['bbox_labels']  # Original labels preserved
        >>> transformed_keypoints = result['keypoints']  # Keypoints with adjusted coordinates
        >>> transformed_keypoint_labels = result['keypoint_labels']  # Original keypoint labels preserved
        >>>
        >>> # Example with a different erosion_rate
        >>> transform_more_flexible = A.Compose([
        ...     A.BBoxSafeRandomCrop(erosion_rate=0.5),  # More flexibility in crop placement
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']))
        >>>
        >>> # Apply transform with only image and bboxes
        >>> result_bboxes_only = transform_more_flexible(
        ...     image=image,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels
        ... )
        >>> transformed_image = result_bboxes_only['image']
        >>> transformed_bboxes = result_bboxes_only['bboxes']  # All bboxes still preserved

    Note:
        - IMPORTANT: Using erosion_rate > 0.0 may result in some bounding boxes being cut off,
          particularly narrow boxes at the boundary of the union area. For guaranteed preservation
          of all bounding boxes, use erosion_rate=0.0.
        - Aspect ratio is preserved only when no bounding boxes are present
        - May be more restrictive in crop placement compared to AtLeastOneBboxRandomCrop
        - The crop size is determined by the bounding boxes when present

    """

    _targets = ALL_GEOMETRIC_TARGETS

    InitSchema: ClassVar[type[BaseTransformInitSchema]] = _BBoxSafeRandomCropInitSchema

    def __init__(self, erosion_rate: float = 0.0, p: float = 1.0):
        super().__init__(p=p)
        self.erosion_rate = erosion_rate

    def _get_coords_no_bbox(self, image_shape: tuple[int, int], sampling: SamplingContext) -> tuple[int, int, int, int]:
        image_height, image_width = image_shape

        erosive_h = int(image_height * (1.0 - self.erosion_rate))
        crop_height = image_height if erosive_h >= image_height else sampling.py_random.randint(erosive_h, image_height)

        crop_width = int(crop_height * image_width / image_height)

        h_start = sampling.py_random.random()
        w_start = sampling.py_random.random()

        crop_shape = (crop_height, crop_width)

        return fcrops.get_crop_coords(image_shape, crop_shape, h_start, w_start)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        image_shape = targets.require_aligned_spatial_shape(2)

        if len(data["bboxes"]) == 0:  # less likely, this class is for use with bboxes.
            crop_coords = self._get_coords_no_bbox(image_shape, sampling)
            return SampledParams(params={"crop_coords": crop_coords})

        extents = _extents_to_contain(data["bboxes"], image_shape, params)
        bbox_union = union_of_bboxes(bboxes=extents, erosion_rate=self.erosion_rate)

        if bbox_union is None:
            crop_coords = self._get_coords_no_bbox(image_shape, sampling)
            return SampledParams(params={"crop_coords": crop_coords})

        x_min, y_min, x_max, y_max = bbox_union

        x_min = np.clip(x_min, 0, 1)
        y_min = np.clip(y_min, 0, 1)
        x_max = np.clip(x_max, x_min, 1)
        y_max = np.clip(y_max, y_min, 1)

        image_height, image_width = image_shape

        crop_x_min = int(x_min * sampling.py_random.random() * image_width)
        crop_y_min = int(y_min * sampling.py_random.random() * image_height)

        bbox_xmax = x_max + (1 - x_max) * sampling.py_random.random()
        bbox_ymax = y_max + (1 - y_max) * sampling.py_random.random()
        # Truncating alone would cut a union that ends between two pixels.
        crop_x_max = max(int(bbox_xmax * image_width), _whole_pixel_ceil(x_max * image_width, image_width))
        crop_y_max = max(int(bbox_ymax * image_height), _whole_pixel_ceil(y_max * image_height, image_height))

        return SampledParams(params={"crop_coords": (crop_x_min, crop_y_min, crop_x_max, crop_y_max)})


class RandomSizedBBoxSafeCrop(BBoxSafeRandomCrop):
    """Random crop keeping every bbox inside, then resize to (height, width). erosion_rate sets
    minimum crop size. Use when no object can be cut off.

    This transform first attempts to crop a random portion of the input image while ensuring that all bounding boxes
    remain within the cropped area. It then resizes the crop to the specified size. This is particularly useful for
    object detection tasks where preserving all objects in the image is crucial while also standardizing the image size.

    Args:
        height (int): Height of the output image after resizing.
        width (int): Width of the output image after resizing.
        erosion_rate (float): A value between 0.0 and 1.0 that determines the minimum allowable size of the crop
            as a fraction of the original image size. For example, an erosion_rate of 0.2 means the crop will be
            at least 80% of the original image height and width. Default: 0.0 (no minimum size).
        interpolation (OpenCV flag): Flag that is used to specify the interpolation algorithm. Should be one of:
            cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.AREA, cv2.INTER_LANCZOS4.
            Default: cv2.INTER_LINEAR.
        mask_interpolation (OpenCV flag): Flag that is used to specify the interpolation algorithm for mask.
            Should be one of: cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.AREA, cv2.INTER_LANCZOS4.
            Default: cv2.INTER_NEAREST.
        p (float): Probability of applying the transform. Default: 1.0.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb, obb
    Note:
        - This transform ensures that all bounding boxes in the original image are fully contained within the
          cropped area. If it's not possible to find such a crop (e.g., when bounding boxes are too spread out),
          it will default to cropping the entire image.
        - After cropping, the result is resized to the specified (height, width) size.
        - Bounding box coordinates are adjusted to match the new image size.
        - Keypoints are moved along with the crop and scaled to the new image size.
        - If there are no bounding boxes in the image, it will fall back to a random crop.

    Mathematical Details:
        1. A crop region is selected that includes all bounding boxes.
        2. The crop size is determined by the erosion_rate:
           min_crop_size = (1 - erosion_rate) * original_size
        3. If the selected crop is smaller than min_crop_size, it's expanded to meet this requirement.
        4. The crop is then resized to the specified (height, width) size.
        5. Bounding box coordinates are transformed to match the new image size:
           new_coord = (old_coord - crop_start) * (new_size / crop_size)

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (300, 300), dtype=np.uint8)
        >>>
        >>> # Create bounding boxes with some overlap and separation
        >>> bboxes = np.array([
        ...     [10, 10, 80, 80],    # top-left box
        ...     [100, 100, 200, 200], # center box
        ...     [210, 210, 290, 290]  # bottom-right box
        ... ], dtype=np.float32)
        >>> bbox_labels = ['cat', 'dog', 'bird']
        >>>
        >>> # Create keypoints inside the bounding boxes
        >>> keypoints = np.array([
        ...     [45, 45],    # inside first box
        ...     [150, 150],  # inside second box
        ...     [250, 250]   # inside third box
        ... ], dtype=np.float32)
        >>> keypoint_labels = ['nose', 'eye', 'tail']
        >>>
        >>> # Example 1: Basic usage with default parameters
        >>> transform_basic = A.Compose([
        ...     A.RandomSizedBBoxSafeCrop(height=224, width=224, p=1.0),
        ... ], bbox_params=A.BboxParams(
        ...     coord_format='pascal_voc',
        ...     label_fields=['bbox_labels']
        ... ), keypoint_params=A.KeypointParams(
        ...     coord_format='xy',
        ...     label_fields=['keypoint_labels']
        ... ))
        >>>
        >>> # Apply the transform
        >>> result_basic = transform_basic(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> # Access the transformed data
        >>> transformed_image = result_basic['image']  # Shape will be (224, 224, 3)
        >>> transformed_mask = result_basic['mask']    # Shape will be (224, 224)
        >>> transformed_bboxes = result_basic['bboxes']  # All original bounding boxes preserved
        >>> transformed_bbox_labels = result_basic['bbox_labels']  # Original labels preserved
        >>> transformed_keypoints = result_basic['keypoints']  # Keypoints adjusted to new coordinates
        >>> transformed_keypoint_labels = result_basic['keypoint_labels']  # Original labels preserved
        >>>
        >>> # Example 2: With erosion_rate for more flexibility in crop placement
        >>> transform_erosion = A.Compose([
        ...     A.RandomSizedBBoxSafeCrop(
        ...         height=256,
        ...         width=256,
        ...         erosion_rate=0.2,  # Allows 20% flexibility in crop placement
        ...         interpolation=cv2.INTER_CUBIC,  # Higher quality interpolation
        ...         mask_interpolation=cv2.INTER_NEAREST,  # Preserve mask edges
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(
        ...     coord_format='pascal_voc',
        ...     label_fields=['bbox_labels'],
        ...     min_visibility=0.3  # Only keep bboxes with at least 30% visibility
        ... ), keypoint_params=A.KeypointParams(
        ...     coord_format='xy',
        ...     label_fields=['keypoint_labels'],
        ...     remove_invisible=True  # Remove keypoints outside the crop
        ... ))
        >>>
        >>> # Apply the transform with erosion
        >>> result_erosion = transform_erosion(
        ...     image=image,
        ...     mask=mask,
        ...     bboxes=bboxes,
        ...     bbox_labels=bbox_labels,
        ...     keypoints=keypoints,
        ...     keypoint_labels=keypoint_labels
        ... )
        >>>
        >>> # With erosion_rate=0.2, the crop has more flexibility in placement
        >>> # while still ensuring all bounding boxes are included

    """

    _targets = ALL_GEOMETRIC_TARGETS

    class InitSchema(BaseTransformInitSchema):
        height: Annotated[int, Field(ge=1)]
        width: Annotated[int, Field(ge=1)]
        erosion_rate: float = Field(
            ge=0.0,
            le=1.0,
        )
        interpolation: FullInterpolationType
        mask_interpolation: FullInterpolationType

    def __init__(
        self,
        height: int,
        width: int,
        erosion_rate: float = 0.0,
        interpolation: FullInterpolationType = CV2_INTER_LINEAR,
        mask_interpolation: FullInterpolationType = CV2_INTER_NEAREST,
        p: float = 1.0,
    ):
        super().__init__(erosion_rate=erosion_rate, p=p)
        self.height = height
        self.width = width
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        crop_coords: tuple[int, int, int, int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        crop = fcrops.crop(img, *crop_coords)
        result = fgeometric.resize(crop, (self.height, self.width), self.interpolation)
        return fgeometric.clip_if_interpolation_can_overshoot(result, self.interpolation)

    def _apply_vector_field_target(self, target: str, field: np.ndarray, **params: Any) -> np.ndarray:
        return crop_and_resize_vector_field_2d(
            field,
            params["crop_coords"],
            (self.height, self.width),
            semantics=target,
        )

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        crop_coords: tuple[int, int, int, int],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        crop = fcrops.crop(mask, *crop_coords)
        return fgeometric.resize(crop, (self.height, self.width), self.mask_interpolation)

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        crop_coords: tuple[int, int, int, int],
        shape: tuple[int, int],
        **params: Any,
    ) -> np.ndarray:
        processor = self.get_processor("bboxes")
        if isinstance(processor, BboxProcessor) and processor.params.bbox_type == "obb":
            return fcrops.crop_and_resize_bboxes(bboxes, crop_coords, shape[:2], (self.height, self.width), "obb")
        return super().apply_to_bboxes(bboxes, crop_coords, shape, **params)

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        crop_coords: tuple[int, int, int, int],
        **params: Any,
    ) -> np.ndarray:
        keypoints = fcrops.crop_keypoints_by_coords(keypoints, crop_coords)

        crop_height = crop_coords[3] - crop_coords[1]
        crop_width = crop_coords[2] - crop_coords[0]

        scale_y = self.height / crop_height
        scale_x = self.width / crop_width
        return fgeometric.keypoints_scale(keypoints, scale_x=scale_x, scale_y=scale_y)


class BBoxSubsetSafeRandomCrop(BBoxSafeRandomCrop):
    """Random crop around the union of a randomly sampled subset of bboxes, for use when
    preserving every box is unnecessary and a variable-size crop is preferable.

    Unlike BBoxSafeRandomCrop, which guarantees every bbox survives the crop, this transform
    samples a random subset of the available bboxes (sized between subset_fraction_range[0] and
    subset_fraction_range[1] of the total count), computes the union of only that subset, and
    crops around it. Bboxes outside the sampled subset may remain complete, be clipped, or be
    removed entirely depending on where they fall relative to the crop.

    This makes BBoxSubsetSafeRandomCrop useful for:
    - Dense-detection datasets with many overlapping/nearby objects,
      where forcing every box into one crop would be too restrictive
    - Training pipelines that benefit from varied, object-focused crops without a fixed output size

    The algorithm:
    1. If no bboxes exist, follows BBoxSafeRandomCrop's erosion-based random crop behavior.
    2. Otherwise, samples one count and one unique subset of bboxes.
    3. Computes their eroded union, then directly samples integer crop dimensions and position
       that contain it and satisfy the requested aspect-ratio range.
    4. If no such crop exists, returns the full image to preserve the selected subset.

    Args:
        subset_fraction_range (tuple[float, float]): Fraction of bboxes to select for the union,
            as (min_fraction, max_fraction). Must satisfy 0 < min_fraction <= max_fraction <= 1.
            A value of (1.0, 1.0) always selects every bbox. Defaults to (0.5, 1.0).
        erosion_rate (float): Controls how much the valid crop region can deviate from the
            selected bboxes' union. Must be in range [0.0, 1.0].
            - 0.0: crop must contain the exact union of the selected bboxes (guarantees every
              selected bbox is preserved)
            - 1.0: no selected bbox is protected
            Defaults to 0.0.
        aspect_ratio_range (tuple[float, float]): Inclusive (height / width) range for the
            sampled crop when a feasible crop exists.
            Defaults to (0.5, 2.0).
        p (float, optional): Probability of applying the transform. Defaults to 1.0.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32

    Supported bboxes:
        hbb, obb

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> image = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (200, 200), dtype=np.uint8)
        >>> bboxes = np.array(
        ...     [[10, 10, 40, 40], [60, 60, 90, 90], [120, 20, 150, 50], [30, 120, 70, 160]],
        ...     dtype=np.float32,
        ... )
        >>> bbox_labels = [1, 2, 3, 4]
        >>>
        >>> transform = A.Compose(
        ...     [
        ...         A.BBoxSubsetSafeRandomCrop(
        ...             subset_fraction_range=(0.5, 1.0),
        ...             erosion_rate=0.2,
        ...             aspect_ratio_range=(0.5, 2.0),
        ...         ),
        ...     ],
        ...     bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["bbox_labels"]),
        ... )
        >>>
        >>> result = transform(image=image, mask=mask, bboxes=bboxes, bbox_labels=bbox_labels)
        >>> transformed_image = result["image"]
        >>> transformed_bboxes = result["bboxes"]

    Note:
        - IMPORTANT: only bboxes selected in the sampled subset are guaranteed to survive when
          erosion_rate=0.0. Non-selected bboxes may be clipped or removed like any ordinary crop.
        - If no crop can contain the selected union and satisfy aspect_ratio_range, the full
          image is returned. Its aspect ratio can fall outside the requested range.
        - The crop size is not fixed; add A.Resize afterward for a fixed output shape.

    """

    _targets = ALL_GEOMETRIC_TARGETS

    class InitSchema(BaseTransformInitSchema):
        subset_fraction_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, 1, min_inclusive=False)),
            AfterValidator(nondecreasing),
        ]
        erosion_rate: float = Field(ge=0.0, le=1.0)
        aspect_ratio_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, None, min_inclusive=False)),
            AfterValidator(nondecreasing),
        ]

    def __init__(
        self,
        subset_fraction_range: tuple[float, float] = (0.5, 1.0),
        erosion_rate: float = 0.0,
        aspect_ratio_range: tuple[float, float] = (0.5, 2.0),
        p: float = 1.0,
    ):
        super().__init__(erosion_rate=erosion_rate, p=p)
        self.subset_fraction_range = subset_fraction_range
        self.aspect_ratio_range = aspect_ratio_range

    def _get_crop_coords(
        self,
        bbox_union: np.ndarray | None,
        image_shape: tuple[int, int],
        sampling: SamplingContext,
    ) -> tuple[int, int, int, int]:
        image_height, image_width = image_shape
        full_image = (0, 0, image_width, image_height)
        if bbox_union is None:
            union_x_min = union_y_min = union_x_max = union_y_max = 0
        else:
            x_min, y_min, x_max, y_max = bbox_union
            x_min, y_min = np.clip((x_min, y_min), 0, 1)
            x_max, y_max = np.clip((x_max, y_max), (x_min, y_min), 1)
            union_x_min = math.floor(x_min * image_width)
            union_y_min = math.floor(y_min * image_height)
            union_x_max = math.ceil(x_max * image_width)
            union_y_max = math.ceil(y_max * image_height)
        union_width = union_x_max - union_x_min
        union_height = union_y_max - union_y_min

        min_ratio, max_ratio = self.aspect_ratio_range
        min_width = max(1, math.ceil(max(union_width, union_height / max_ratio)))
        max_width = math.floor(min(image_width, image_height / min_ratio))
        if min_width > max_width:
            return full_image

        crop_width = sampling.py_random.randint(min_width, max_width)
        min_height = math.ceil(max(union_height, min_ratio * crop_width))
        max_height = math.floor(min(image_height, max_ratio * crop_width))
        if min_height > max_height:
            # A very narrow ratio range can leave gaps between feasible integer dimensions.
            valid_widths = []
            for width in range(min_width, max_width + 1):
                height_lower = math.ceil(max(union_height, min_ratio * width))
                height_upper = math.floor(min(image_height, max_ratio * width))
                if height_lower <= height_upper:
                    valid_widths.append(width)
            if not valid_widths:
                return full_image
            crop_width = sampling.py_random.choice(valid_widths)
            min_height = math.ceil(max(union_height, min_ratio * crop_width))
            max_height = math.floor(min(image_height, max_ratio * crop_width))

        crop_height = sampling.py_random.randint(min_height, max_height)
        if bbox_union is None:
            min_x, max_x = 0, image_width - crop_width
            min_y, max_y = 0, image_height - crop_height
        else:
            min_x = max(0, union_x_max - crop_width)
            max_x = min(union_x_min, image_width - crop_width)
            min_y = max(0, union_y_max - crop_height)
            max_y = min(union_y_min, image_height - crop_height)
        crop_x_min = sampling.py_random.randint(min_x, max_x)
        crop_y_min = sampling.py_random.randint(min_y, max_y)
        return (crop_x_min, crop_y_min, crop_x_min + crop_width, crop_y_min + crop_height)

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        image_shape = targets.require_aligned_spatial_shape(2)

        if len(data["bboxes"]) == 0:
            crop_coords = self._get_coords_no_bbox(image_shape, sampling)
            return SampledParams(params={"crop_coords": crop_coords})

        num_bboxes = len(data["bboxes"])
        min_subset_size = math.ceil(num_bboxes * self.subset_fraction_range[0])
        max_subset_size = min(math.ceil(num_bboxes * self.subset_fraction_range[1]), num_bboxes)

        subset_size = sampling.random_generator.integers(min_subset_size, max_subset_size + 1)
        bbox_indices = sampling.random_generator.choice(num_bboxes, size=subset_size, replace=False)
        extents = _extents_to_contain(data["bboxes"][bbox_indices], image_shape, params)
        bbox_union = union_of_bboxes(extents, erosion_rate=self.erosion_rate)
        return SampledParams(
            params={
                "crop_coords": self._get_crop_coords(bbox_union, image_shape, sampling),
                "bbox_indices": tuple(sorted(int(index) for index in bbox_indices)),
            }
        )


class AtLeastOneBBoxRandomCrop(BaseCropAndPad):
    """Random crop of fixed size that contains at least one bbox. erosion_factor controls
    overlap with reference box. Use when some object loss is acceptable.

    Similar to BBoxSafeRandomCrop, but with a key difference:
    - BBoxSafeRandomCrop ensures ALL bounding boxes are preserved in the crop
    - AtLeastOneBBoxRandomCrop ensures AT LEAST ONE bounding box is present in the crop

    This makes AtLeastOneBBoxRandomCrop more flexible for scenarios where:
    - You want to focus on individual objects rather than all objects
    - You're willing to lose some bounding boxes to get more varied crops
    - The image has many bounding boxes and keeping all of them would be too restrictive

    The algorithm:
    1. If bounding boxes exist:
        - Randomly selects a reference bounding box from available boxes
        - Computes an eroded version of this box (shrunk by erosion_factor)
        - Calculates valid crop bounds that ensure overlap with the eroded box
        - Randomly samples crop coordinates within these bounds
    2. If no bounding boxes exist:
        - Uses full image dimensions as valid bounds
        - Randomly samples crop coordinates within these bounds

    Args:
        height (int): Fixed height of the crop
        width (int): Fixed width of the crop
        erosion_factor (float, optional): Factor by which to erode (shrink) the reference
            bounding box when computing valid crop regions. Must be in range [0.0, 1.0].
            - 0.0 means no erosion (crop must fully contain the reference box)
            - 1.0 means maximum erosion (crop can be anywhere that intersects the reference box)
            Defaults to 0.0.
        p (float, optional): Probability of applying the transform. Defaults to 1.0.

    Targets:
        image, images, mask, masks, bboxes, keypoints, volume, volumes, mask3d, masks3d, gradient, gradient3d,
        displacement, displacement3d, vector_field, vector_field3d, normal, normal3d

    Image types:
        uint8, float16, float32


    Supported bboxes:
        hbb, obb
    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Prepare sample data
        >>> image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 2, (300, 300), dtype=np.uint8)
        >>> # Create multiple bounding boxes - the transform will ensure at least one is in the crop
        >>> bboxes = np.array([
        ...     [30, 50, 100, 140],   # first box
        ...     [150, 120, 270, 250], # second box
        ...     [200, 30, 280, 90]    # third box
        ... ], dtype=np.float32)
        >>> bbox_labels = [1, 2, 3]
        >>> keypoints = np.array([
        ...     [50, 70],    # keypoint inside first box
        ...     [190, 170],  # keypoint inside second box
        ...     [240, 60]    # keypoint inside third box
        ... ], dtype=np.float32)
        >>> keypoint_labels = [0, 1, 2]
        >>>
        >>> # Define transform with different erosion_factor values
        >>> transform = A.Compose([
        ...     A.AtLeastOneBBoxRandomCrop(
        ...         height=200,
        ...         width=200,
        ...         erosion_factor=0.2,  # Allows moderate flexibility in crop placement
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']),
        ...    keypoint_params=A.KeypointParams(coord_format='xy', label_fields=['keypoint_labels']))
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
        >>> # Get the transformed data
        >>> transformed_image = transformed['image']       # Shape: (200, 200, 3)
        >>> transformed_mask = transformed['mask']         # Shape: (200, 200)
        >>> transformed_bboxes = transformed['bboxes']     # At least one bbox is guaranteed
        >>> transformed_bbox_labels = transformed['bbox_labels']  # Labels for the preserved bboxes
        >>> transformed_keypoints = transformed['keypoints']      # Only keypoints in crop are kept
        >>> transformed_keypoint_labels = transformed['keypoint_labels']  # Their labels
        >>>
        >>> # Verify that at least one bounding box was preserved
        >>> assert len(transformed_bboxes) > 0, "Should have at least one bbox in the crop"
        >>>
        >>> # With erosion_factor=0.0, the crop must fully contain the selected reference bbox
        >>> conservative_transform = A.Compose([
        ...     A.AtLeastOneBBoxRandomCrop(
        ...         height=200,
        ...         width=200,
        ...         erosion_factor=0.0,  # No erosion - crop must fully contain a bbox
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']))
        >>>
        >>> # With erosion_factor=1.0, the crop must only intersect with the selected reference bbox
        >>> flexible_transform = A.Compose([
        ...     A.AtLeastOneBBoxRandomCrop(
        ...         height=200,
        ...         width=200,
        ...         erosion_factor=1.0,  # Maximum erosion - crop only needs to intersect a bbox
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_labels']))

    Note:
        - Uses fixed crop dimensions (height and width); smaller images are first padded to them with zeros, centered
        - Bounding boxes that end up partially outside the crop will be adjusted
        - Bounding boxes that end up completely outside the crop will be removed
        - If no bounding boxes are provided, acts as a regular random crop

    """

    _targets = ALL_GEOMETRIC_TARGETS

    class InitSchema(BaseTransformInitSchema):  # pyrefly: ignore[bad-override]
        height: Annotated[int, Field(ge=1)]
        width: Annotated[int, Field(ge=1)]
        erosion_factor: Annotated[float, Field(ge=0.0, le=1.0)]

    def __init__(
        self,
        height: int,
        width: int,
        erosion_factor: float = 0.0,
        p: float = 1.0,
    ):
        super().__init__(
            pad_if_needed=False,
            border_mode=cast("BorderModeType", cv2.BORDER_CONSTANT),
            fill=0,
            fill_mask=0,
            pad_position="center",
            p=p,
        )
        self.height = height
        self.width = width
        self.erosion_factor = erosion_factor

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        image_height, image_width = targets.require_aligned_spatial_shape(2)
        bboxes = data.get("bboxes", [])

        pad_params = self._get_pad_params((image_height, image_width), (self.height, self.width), sampling)
        pad_left, pad_top = (pad_params["pad_left"], pad_params["pad_top"]) if pad_params else (0, 0)
        source_shape = (image_height, image_width)
        if pad_params:
            image_height += pad_top + pad_params["pad_bottom"]
            image_width += pad_left + pad_params["pad_right"]

        if len(bboxes) > 0:
            # Pick a bbox amongst all possible as our reference bbox.
            idx = sampling.random_generator.integers(0, len(bboxes))
            extents = _extents_to_contain(bboxes[idx : idx + 1], source_shape, params)
            reference_bbox = denormalize_bboxes(extents, shape=source_shape)[0]

            bbox_x1, bbox_y1, bbox_x2, bbox_y2 = reference_bbox[:4] + np.array([pad_left, pad_top, pad_left, pad_top])

            # Compute valid crop bounds:
            # erosion_factor = 0.0: crop must fully contain the bbox
            # erosion_factor = 1.0: crop can be anywhere that intersects the bbox
            if self.erosion_factor < 1.0:
                # Regular case: compute eroded box dimensions
                bbox_width = bbox_x2 - bbox_x1
                bbox_height = bbox_y2 - bbox_y1
                eroded_width = bbox_width * (1.0 - self.erosion_factor)
                eroded_height = bbox_height * (1.0 - self.erosion_factor)

                min_crop_x = np.clip(
                    a=bbox_x1 + eroded_width - self.width,
                    a_min=0.0,
                    a_max=image_width - self.width,
                )
                max_crop_x = np.clip(
                    a=bbox_x2 - eroded_width,
                    a_min=0.0,
                    a_max=image_width - self.width,
                )

                min_crop_y = np.clip(
                    a=bbox_y1 + eroded_height - self.height,
                    a_min=0.0,
                    a_max=image_height - self.height,
                )
                max_crop_y = np.clip(
                    a=bbox_y2 - eroded_height,
                    a_min=0.0,
                    a_max=image_height - self.height,
                )
            else:
                # Maximum erosion case: crop can be anywhere that intersects the bbox
                min_crop_x = np.clip(
                    a=bbox_x1 - self.width,  # leftmost position that still intersects
                    a_min=0.0,
                    a_max=image_width - self.width,
                )
                max_crop_x = np.clip(
                    a=bbox_x2,  # rightmost position that still intersects
                    a_min=0.0,
                    a_max=image_width - self.width,
                )

                min_crop_y = np.clip(
                    a=bbox_y1 - self.height,  # topmost position that still intersects
                    a_min=0.0,
                    a_max=image_height - self.height,
                )
                max_crop_y = np.clip(
                    a=bbox_y2,  # bottommost position that still intersects
                    a_min=0.0,
                    a_max=image_height - self.height,
                )
        else:
            # If there are no bboxes, just crop anywhere in the image.
            min_crop_x = 0.0
            max_crop_x = image_width - self.width

            min_crop_y = 0.0
            max_crop_y = image_height - self.height

        # Randomly draw the upper-left corner of the crop.
        crop_x1 = int(sampling.py_random.uniform(a=min_crop_x, b=max_crop_x))
        crop_y1 = int(sampling.py_random.uniform(a=min_crop_y, b=max_crop_y))
        # Truncating alone could start the crop before the first position that reaches the far edge of the box.
        # A box larger than the crop has no such position, so its range is left as it was.
        if min_crop_x <= max_crop_x:
            crop_x1 = max(crop_x1, _whole_pixel_ceil(min_crop_x, image_width))
        if min_crop_y <= max_crop_y:
            crop_y1 = max(crop_y1, _whole_pixel_ceil(min_crop_y, image_height))

        crop_x2 = crop_x1 + self.width
        crop_y2 = crop_y1 + self.height

        return SampledParams(params={"crop_coords": (crop_x1, crop_y1, crop_x2, crop_y2), "pad_params": pad_params})


__all__ = [
    "AtLeastOneBBoxRandomCrop",
    "BBoxSafeRandomCrop",
    "BBoxSubsetSafeRandomCrop",
    "RandomSizedBBoxSafeCrop",
]
