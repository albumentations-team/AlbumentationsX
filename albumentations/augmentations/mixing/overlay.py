"""OverlayElements mixing transform."""

import warnings
from collections.abc import Sequence
from typing import Any, cast

from numpy.typing import NDArray

from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import SampledParams, TargetSet

from ._transforms_shared import (
    LENGTH_RAW_BBOX,
    BaseTransformInitSchema,
    DualTransform,
    Targets,
    cv2,
    denormalize_bboxes,
    fgeometric,
    fmixing,
    np,
    random,
)


def _bbox_pixels(bbox: Sequence[float], image_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Return the whole pixels of a normalized element bbox, or `None` when it covers no pixel of the image."""
    corners = np.array([bbox])
    # The same float tolerance as `check_bboxes`; NaN fails the comparison.
    if not all(-1e-8 <= corner <= 1 + 1e-5 for corner in corners[0, :4].tolist()):
        return None
    x_min, y_min, x_max, y_max = (int(x) for x in denormalize_bboxes(corners, image_shape)[0][:4])
    return None if x_max <= x_min or y_max <= y_min else (x_min, y_min, x_max, y_max)


class OverlayElements(DualTransform):
    """Apply overlay images/masks onto an input image (e.g. stickers, logos). Optional bboxes
    and masks for placement. Uses metadata_key.

    Args:
        metadata_key (str): Additional target key for metadata. Default `overlay_metadata`.
        p (float): Probability of applying the transformation. Default: 0.5.

    Possible Metadata Fields:
        - image (NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]): The overlay image to be applied. This
            is a required field.
        - bbox (list[float]): Optional region for the overlay, normalized [x_min, y_min, x_max, y_max] (the
            Albumentations format). Without it the overlay is placed at a random position.
        - bbox_id (int): Optional identifier kept with the box as its fifth element.
        - mask (np.ndarray): An optional mask that defines the non-rectangular region of the overlay image. If not
                             provided, the entire overlay image is used.
        - mask_id (int): An optional identifier for the mask. If provided, the regions specified by the mask will
                         be labeled with this identifier in the output mask.

    Targets:
        image, images, mask, masks

    Image types:
        uint8, float16, float32

    References:
        doc-augmentation: https://github.com/danaaubakirova/doc-augmentation

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Prepare primary data (base image and mask)
        >>> image = np.zeros((300, 300, 3), dtype=np.uint8)
        >>> mask = np.zeros((300, 300), dtype=np.uint8)
        >>>
        >>> # 1. Create a simple overlay image (a red square)
        >>> overlay_image1 = np.zeros((50, 50, 3), dtype=np.uint8)
        >>> overlay_image1[:, :, 0] = 255  # Red color
        >>>
        >>> # 2. Create another overlay with a mask (a blue circle with transparency)
        >>> overlay_image2 = np.zeros((80, 80, 3), dtype=np.uint8)
        >>> overlay_image2[:, :, 2] = 255  # Blue color
        >>> overlay_mask2 = np.zeros((80, 80), dtype=np.uint8)
        >>> # Create a circular mask
        >>> center = (40, 40)
        >>> radius = 30
        >>> for i in range(80):
        ...     for j in range(80):
        ...         if (i - center[0])**2 + (j - center[1])**2 < radius**2:
        ...             overlay_mask2[i, j] = 255
        >>>
        >>> # 3. Create an overlay with both bbox and mask_id
        >>> overlay_image3 = np.zeros((60, 120, 3), dtype=np.uint8)
        >>> overlay_image3[:, :, 1] = 255  # Green color
        >>> # Create a rectangular mask with rounded corners
        >>> overlay_mask3 = np.zeros((60, 120), dtype=np.uint8)
        >>> cv2.rectangle(overlay_mask3, (10, 10), (110, 50), 255, -1)
        >>>
        >>> # Create the metadata list - each item is a dictionary with overlay information
        >>> overlay_metadata = [
        ...     {
        ...         'image': overlay_image1,
        ...         # No bbox provided - will be placed randomly
        ...     },
        ...     {
        ...         'image': overlay_image2,
        ...         'bbox': [0.6, 0.1, 0.9, 0.4],  # Normalized coordinates [x_min, y_min, x_max, y_max]
        ...         'mask': overlay_mask2,
        ...         'mask_id': 1  # This overlay will update the mask with id 1
        ...     },
        ...     {
        ...         'image': overlay_image3,
        ...         'bbox': [0.1, 0.7, 0.5, 0.9],  # Bottom left placement
        ...         'mask': overlay_mask3,
        ...         'mask_id': 2  # This overlay will update the mask with id 2
        ...     }
        ... ]
        >>>
        >>> transform = A.Compose([
        ...     A.OverlayElements(p=1.0),
        ... ])
        >>>
        >>> # Apply the transform
        >>> result = transform(
        ...     image=image,
        ...     mask=mask,
        ...     overlay_metadata=overlay_metadata  # Pass metadata using the default key
        ... )
        >>>
        >>> # Get results with overlays applied
        >>> result_image = result['image']  # Image with the three overlays applied
        >>> result_mask = result['mask']    # Mask with regions labeled using the mask_id values
        >>>
        >>> # Let's verify the mask contains the specified mask_id values
        >>> has_mask_id_1 = np.any(result_mask == 1)  # Should be True
        >>> has_mask_id_2 = np.any(result_mask == 2)  # Should be True

    """

    _targets = (Targets.IMAGE, Targets.IMAGES, Targets.MASK, Targets.MASKS)
    _skip_when_vector_fields_present = True

    class InitSchema(BaseTransformInitSchema):
        metadata_key: str

    def __init__(
        self,
        metadata_key: str = "overlay_metadata",
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.metadata_key = metadata_key

    @property
    def targets_as_params(self) -> list[str]:
        return [self.metadata_key]

    @staticmethod
    def preprocess_metadata(
        metadata: dict[str, Any],
        img_shape: tuple[int, int],
        random_state: random.Random,
    ) -> dict[str, Any] | None:
        overlay_image = metadata["image"]
        overlay_height, overlay_width = overlay_image.shape[:2]
        image_height, image_width = img_shape[:2]

        if "bbox" in metadata:
            bbox = metadata["bbox"]
            pixels = _bbox_pixels(bbox, img_shape[:2])
            if pixels is None:
                warnings.warn(
                    "OverlayElements: an element whose bbox covers no pixel of the image is skipped.",
                    UserWarning,
                    stacklevel=2,
                )
                return None
            x_min, y_min, x_max, y_max = pixels

            if "mask" in metadata:
                mask = metadata["mask"]
                mask = fgeometric.resize(mask, (y_max - y_min, x_max - x_min), cv2.INTER_NEAREST)
            else:
                mask = np.ones((y_max - y_min, x_max - x_min), dtype=np.uint8)

            overlay_image = fgeometric.resize(overlay_image, (y_max - y_min, x_max - x_min), cv2.INTER_AREA)
            offset = (y_min, x_min)

            if len(bbox) == LENGTH_RAW_BBOX and "bbox_id" in metadata:
                bbox = [x_min, y_min, x_max, y_max, metadata["bbox_id"]]
            else:
                bbox = (x_min, y_min, x_max, y_max, *bbox[4:])
        else:
            mask = metadata.get("mask")
            if image_height < overlay_height or image_width < overlay_width:
                overlay_image = fgeometric.resize(overlay_image, (image_height, image_width), cv2.INTER_AREA)
                overlay_height, overlay_width = image_height, image_width
                if mask is not None:
                    mask = fgeometric.resize(mask, (image_height, image_width), cv2.INTER_NEAREST)

            if mask is None:
                mask = np.ones((overlay_height, overlay_width), dtype=np.uint8)

            max_x_offset = image_width - overlay_width
            max_y_offset = image_height - overlay_height

            offset_x = random_state.randint(0, max_x_offset)
            offset_y = random_state.randint(0, max_y_offset)

            offset = (offset_y, offset_x)

            bbox = [
                offset_x,
                offset_y,
                offset_x + overlay_width,
                offset_y + overlay_height,
            ]

            if "bbox_id" in metadata:
                bbox = [*bbox, metadata["bbox_id"]]

        result = {
            "overlay_image": overlay_image,
            "overlay_mask": mask,
            "offset": offset,
            "bbox": bbox,
        }

        if "mask_id" in metadata:
            result["mask_id"] = metadata["mask_id"]

        return result

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        metadata = data[self.metadata_key]
        image_views = targets.image_like()
        reference = (
            image_views[0]
            if image_views
            else next(
                (view for view in targets.ordered if view.descriptor.spatial_shape is not None),
                None,
            )
        )
        if reference is None:
            return SampledParams(params={"overlay_data": []})
        img_shape = cast("tuple[int, int]", reference.raster_shape[-2:])

        elements = metadata if isinstance(metadata, list) else [metadata]
        image_channels = {
            view.descriptor.channels or 1
            for view in (*targets.by_canonical_type("image"), *targets.by_canonical_type("images"))
        }
        elements = fmixing.donors_fitting_channels(elements, image_channels, "OverlayElements")
        prepared = (self.preprocess_metadata(element, img_shape, sampling.py_random) for element in elements)
        overlay_data = [element for element in prepared if element is not None]

        return SampledParams(
            params={
                "overlay_data": overlay_data,
            }
        )

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        overlay_data: list[dict[str, Any]],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if not overlay_data:
            return img
        img = img.copy()
        for data in overlay_data:
            overlay_image = data["overlay_image"]
            overlay_mask = data["overlay_mask"]
            offset = data["offset"]
            fmixing.copy_and_paste_blend(img, overlay_image, overlay_mask, offset=offset, inplace=True)
        return img

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        overlay_data: list[dict[str, Any]],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        result = mask.copy()
        for data in overlay_data:
            if "mask_id" in data and data["mask_id"] is not None:
                overlay_mask = data["overlay_mask"]
                offset = data["offset"]
                mask_id = data["mask_id"]

                y_min, x_min = offset
                y_max = y_min + overlay_mask.shape[0]
                x_max = x_min + overlay_mask.shape[1]

                mask_section = result[y_min:y_max, x_min:x_max]
                mask_section[overlay_mask > 0] = mask_id

        return result


__all__ = [
    "OverlayElements",
]
