"""Mosaic mixing transform."""

from functools import partial
from typing import Annotated, Any, Literal, Self, cast

from albucore import get_num_channels
from numpy.typing import NDArray

from albumentations.augmentations.utils import cycle_to_channels
from albumentations.core.binding import TargetResult
from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import (
    SampledParams,
    TargetParams,
    TargetSet,
    TargetView,
    requirements_for_views,
)

from ._frames import BoundFrames, bound_frames, join_coordinates, join_instance_masks, mask_target_params
from ._transforms_shared import (
    _BBOX_INSTANCE_ID,
    CV2_INTER_LINEAR,
    CV2_INTER_NEAREST,
    AfterValidator,
    BaseTransformInitSchema,
    BboxProcessor,
    DualTransform,
    FullInterpolationType,
    KeypointsProcessor,
    StackedMasks4D,
    Targets,
    check_range_bounds,
    filter_bboxes_with_mask,
    fmixing,
    model_validator,
    nondecreasing,
    np,
    warnings,
)


def _as_full_interpolation_type(interpolation: int) -> FullInterpolationType:
    return cast("FullInterpolationType", interpolation)


class Mosaic(DualTransform):
    """Combine multiple images and annotations into one image via a mosaic grid. Uses metadata
    for additional images; common in object detection training.

    Mosaic creates a grid of images by placing the primary image and additional images from metadata
    into cells of a larger canvas, then crops a region to produce the final output. This is commonly
    used in object detection training to increase data diversity and help models learn to detect
    objects at different scales and contexts.

    The transform takes a primary input image (and its annotations) and combines it with
    additional images/annotations provided via metadata. It calculates the geometry for
    a mosaic grid, selects additional items, preprocesses annotations consistently
    (handling label encoding updates), applies geometric transformations, and assembles
    the final output.

    Args:
        grid_yx (tuple[int, int]): The number of rows (y) and columns (x) in the mosaic grid.
            Determines the maximum number of images involved (grid_yx[0] * grid_yx[1]).
            Default: (2, 2).
        target_size (tuple[int, int]): The desired output (height, width) for the final mosaic image.
            after cropping the mosaic grid.
        cell_shape (tuple[int, int]): cell shape of each cell in the mosaic grid.
        fit_mode (Literal['cover', 'contain']): How to fit images into mosaic cells.
            - "cover": Scale image to fill the entire cell, potentially cropping parts.
            - "contain": Scale image to fit entirely within the cell, potentially adding padding.
            Default: "cover".
        metadata_key (str): Key in the input dictionary specifying the list of additional data dictionaries
            for the mosaic. Each dictionary in the list should represent one potential additional item.
            Expected keys: 'image' (required, np.ndarray), and optionally 'mask' (np.ndarray),
            'masks' (np.ndarray, stacked instance masks), 'bboxes' (np.ndarray), 'keypoints' (np.ndarray),
            and label fields supplied via the `bbox_labels` and `keypoint_labels` wrapper dicts
            (see Metadata Format below). Default: "mosaic_metadata".
        center_range (tuple[float, float]): Range [0.0-1.0] to sample the center point of the mosaic view
            relative to the valid central region of the conceptual large grid. This affects which parts
            of the assembled grid are visible in the final crop. Default: (0.3, 0.7).
        interpolation (int): OpenCV interpolation flag used for resizing images during geometric processing.
            Default: cv2.INTER_LINEAR.
        mask_interpolation (int): OpenCV interpolation flag used for resizing masks during geometric processing.
            Default: cv2.INTER_NEAREST.
        fill (tuple[float, ...] | float): Value used for padding images if needed during geometric processing.
            Default: 0.
        fill_mask (tuple[float, ...] | float): Value used for padding masks if needed during geometric processing.
            Default: 0.
        p (float): Probability of applying the transform. Default: 0.5.

    Workflow (`sample_parameters`):
        1. Validate Raw Additional Metadata: Filter canonical-incompatible records, then validate
           active image and semantic mask aliases across the valid donor pool.
        2. Calculate Geometry & Visible Cells: Determine which grid cells are visible in the final
           `target_size` crop and their placement coordinates on the output canvas.
        3. Select Subset of Raw Additional Metadata: Choose a subset of the valid raw items based
           on the number of visible cells requiring additional data.
        4. Preprocess Selected Raw Additional Items: Preprocess bboxes/keypoints for the *selected*
           additional items *only*. This uses shared processors from `Compose`, updating their
           internal state (e.g., `LabelEncoder`) based on labels in these selected items.
        5. Prepare Primary Data: Extract preprocessed primary data fields from the input `data` dictionary
            into a `primary` dictionary.
        6. Determine & Perform Replication: If fewer additional items were selected than needed,
           replicate the preprocessed primary data as required.
        7. Combine Final Items: Create the list of all preprocessed items (primary, selected additional,
           replicated primary) that will be used.
        8. Assign Items to VISIBLE Grid Cells
        9. Process Geometry & Shift Coordinates: For each assigned item:
            a. Apply geometric transforms to image/mask based on `fit_mode`:
               - "cover": Resize to smallest dimension covering the cell, then center crop to cell size
               - "contain": Resize to largest dimension fitting in the cell, then center pad to cell size
            b. Apply geometric shift to the *preprocessed* bboxes/keypoints based on cell placement.
       10. Return Parameters: Return the processed cell data (image, mask, shifted bboxes, shifted kps)
           keyed by placement coordinates.

    Label Handling:
        - The transform relies on `bbox_processor` and `keypoint_processor` provided by `Compose`.
        - `Compose.preprocess` initially fits the processors' `LabelEncoder` on the primary data.
        - This transform (`Mosaic`) preprocesses the *selected* additional raw items using the same
          processors. If new labels are found, the shared `LabelEncoder` state is updated via its
          `update` method.
        - `Compose.postprocess` uses the final updated encoder state to decode all labels present
          in the mosaic output for the current `Compose` call.
        - The encoder state is transient per `Compose` call.

    Note:
        Image targets registered with `additional_targets` share the primary image's donor selection
        and geometry, while retaining their own pixels, dtype and channel count. Each active image
        target must be present in every valid donor record, aligned in H/W with that record's image,
        and match its primary target's dtype and channel count. HW and HWC1 donor arrays are compatible.
        uint8, float16, and float32 targets can be combined; use a scalar fill for targets with different
        channel counts.
        A donor with an incomplete or mismatched pair is skipped with a UserWarning before geometry and
        donor selection; an unusable primary alias raises ValueError.
        An alias absent from the primary call does not require corresponding donor fields.

        Semantic mask aliases registered as 'mask' also retain their own pixels, dtype and channels
        through the same donor selection and geometry. They use mask_interpolation and fill_mask.
        Each supplied, non-None alias requires a non-empty HW/HWC NumPy array in every valid donor,
        matching that donor's image H/W and its primary alias's dtype and channel count.
        HW and HWC1 are compatible. Mask dtypes follow the canonical mask operations; for example,
        int32 supports nearest resizing but not linear resizing. No dtype conversion is added.
        Every valid donor must also provide a non-None canonical mask when a semantic mask alias
        is active. Donors with a missing canonical mask or an incompatible pair are skipped with a UserWarning
        before geometry and donor selection, including surplus donors and donors unused by a 1x1 mosaic.
        Registered aliases absent or None in the primary call impose no donor requirement.
        Without active semantic mask aliases, a missing donor mask keeps the usual fill_mask behavior.
        A tuple fill or fill_mask shorter than the targets' shared channel count is repeated cyclically with a
        UserWarning; extra values are dropped. When targets differ in channel count, its first value is used.
        Instance 'masks' aliases are outside this paired-target contract.

        If fewer additional images are provided than needed to fill the grid, the primary image
        will be replicated to fill the remaining cells. For example, with a 2x2 grid, if only
        one additional image is provided, the mosaic will contain the primary image in two cells
        and the additional image in one cell, with one visible cell selected from these three.
        Stacked instance masks on the `masks` key (N, H, W) are transformed via `apply_to_masks`.

    Frame binding:
        With `Compose(frame_binding=...)` the donors and the grid are sampled once. Each frame's annotations replace
        the primary ones in its own mosaic, so donor annotations are repeated into every frame, and each frame equals
        a single-image call with the same seed.
        Donors are checked once against the targets of all frames, so a frame given fewer targets can skip a donor
        that its own single-image call would take.

    Targets:
        image, images, mask, masks, bboxes, keypoints

    Image types:
        uint8, float16, float32

    Supported bboxes:
        hbb, obb

    Reference:
        YOLOv4: Optimal Speed and Accuracy of Object Detection: https://arxiv.org/pdf/2004.10934

    Metadata Format:
        Each dict in the metadata list represents one additional image and must contain:
            - image (np.ndarray): Additional image. Required.
            - Registered image aliases (np.ndarray): For example, 'thermal' when the call includes
              `thermal` and Compose registers `additional_targets={"thermal": "image"}`.
              Required for each active image alias; see Note for alignment and dtype constraints.
            - mask (np.ndarray): Semantic mask for the additional image. Required and non-None when
              a semantic mask alias is active in the primary call; otherwise optional.
            - Registered semantic mask aliases (np.ndarray): For example, 'auxmask' registered as
              'mask'. Required for each supplied non-None primary alias; see Note for pair constraints.
            - masks (np.ndarray): Stacked instance masks (N, H, W) for the additional image.
              Optional; same geometry as image. Use with instance_binding / pipeline masks target. With
              bound instance masks, a donor needs one mask per bbox, otherwise it is skipped with a `UserWarning`.
              A donor whose label fields are missing or do not have one value per annotation is skipped the same way.
            - bboxes (np.ndarray): Bounding boxes in the **same coordinate format** as
              `BboxParams.coord_format` declared in `Compose`. Optional.
            - keypoints (np.ndarray): Keypoints in the **same format** as
              `KeypointParams.coord_format` declared in `Compose`. Optional.
            - bbox_labels (dict[str, Any]): Label lists for bboxes, keyed by label field name
              as declared in `BboxParams.label_fields`. Each value must be a list with one
              entry per bbox. E.g. `{"class_id": [3, 7], "is_crowd": [0, 1]}`.
            - keypoint_labels (dict[str, Any]): Label lists for keypoints, keyed by label
              field name as declared in `KeypointParams.label_fields`. Each value must be a
              list with one entry per keypoint. E.g. `{"joint_name": ["left_eye", "nose"]}`.

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>> import cv2
        >>>
        >>> # Prepare primary data
        >>> primary_image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> primary_mask = np.random.randint(0, 2, (100, 100), dtype=np.uint8)
        >>> primary_bboxes = np.array([[10, 10, 40, 40], [50, 50, 90, 90]], dtype=np.float32)
        >>> primary_bbox_classes = [1, 2]
        >>> primary_keypoints = np.array([[25, 25], [75, 75]], dtype=np.float32)
        >>> primary_keypoint_classes = ['eye', 'nose']
        >>>
        >>> # Prepare additional images for mosaic.
        >>> # bbox_labels and keypoint_labels are dicts mapping field name -> list of values.
        >>> mosaic_metadata = [
        ...     {
        ...         'image': np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8),
        ...         'mask': np.random.randint(0, 2, (100, 100), dtype=np.uint8),
        ...         'bboxes': np.array([[20, 20, 60, 60]], dtype=np.float32),
        ...         'bbox_labels': {'bbox_classes': [3]},
        ...         'keypoints': np.array([[40, 40]], dtype=np.float32),
        ...         'keypoint_labels': {'keypoint_classes': ['mouth']},
        ...     },
        ...     {
        ...         'image': np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8),
        ...         'mask': np.random.randint(0, 2, (100, 100), dtype=np.uint8),
        ...         'bboxes': np.array([[30, 30, 70, 70]], dtype=np.float32),
        ...         'bbox_labels': {'bbox_classes': [4]},
        ...         'keypoints': np.array([[50, 50], [65, 65]], dtype=np.float32),
        ...         'keypoint_labels': {'keypoint_classes': ['eye', 'eye']},
        ...     },
        ... ]
        >>>
        >>> transform = A.Compose([
        ...     A.Mosaic(
        ...         grid_yx=(2, 2),
        ...         target_size=(200, 200),
        ...         cell_shape=(120, 120),
        ...         center_range=(0.4, 0.6),
        ...         fit_mode="cover",
        ...         p=1.0
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['bbox_classes']),
        ...    keypoint_params=A.KeypointParams(coord_format='xy', label_fields=['keypoint_classes']))
        >>>
        >>> transformed = transform(
        ...     image=primary_image,
        ...     mask=primary_mask,
        ...     bboxes=primary_bboxes,
        ...     bbox_classes=primary_bbox_classes,
        ...     keypoints=primary_keypoints,
        ...     keypoint_classes=primary_keypoint_classes,
        ...     mosaic_metadata=mosaic_metadata,
        ... )
        >>>
        >>> mosaic_image = transformed['image']
        >>> mosaic_bboxes = transformed['bboxes']
        >>> mosaic_bbox_classes = transformed['bbox_classes']
        >>> mosaic_keypoint_classes = transformed['keypoint_classes']
        >>>
        >>> # Paired RGB and single-channel thermal inputs use the same donor records.
        >>> paired = [
        ...     {"image": np.full((8, 8, 3), index, dtype=np.uint8),
        ...      "thermal": np.full((8, 8), 100 + index, dtype=np.uint8)}
        ...     for index in range(4)
        ... ]
        >>> paired_transform = A.Compose(
        ...     [A.Mosaic(cell_shape=(8, 8), target_size=(16, 16), p=1)],
        ...     additional_targets={"thermal": "image"}, seed=137,
        ... )
        >>> paired_result = paired_transform(**paired[0], mosaic_metadata=paired[1:])
        >>> assert paired_result["thermal"].shape == (16, 16)
        >>> assert np.array_equal(paired_result["thermal"], paired_result["image"][..., 0] + 100)

    """

    _targets = (Targets.IMAGE, Targets.IMAGES, Targets.MASK, Targets.MASKS, Targets.BBOXES, Targets.KEYPOINTS)
    _skip_when_vector_fields_present = True
    _adds_instances = True
    _runtime_generated_params = frozenset({"frame_ids", "instance_ids", "instance_frame_ids", "frame_id_column"})
    _supported_bbox_types: frozenset[str] = frozenset({"hbb", "obb"})

    class InitSchema(BaseTransformInitSchema):
        grid_yx: tuple[int, int]
        target_size: Annotated[
            tuple[int, int],
            AfterValidator(check_range_bounds(1, None)),
        ]
        cell_shape: Annotated[
            tuple[int, int],
            AfterValidator(check_range_bounds(1, None)),
        ]
        metadata_key: str
        center_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, 1)),
            AfterValidator(nondecreasing),
        ]
        interpolation: FullInterpolationType
        mask_interpolation: FullInterpolationType
        fill: tuple[float, ...] | float
        fill_mask: tuple[float, ...] | float
        fit_mode: Literal["cover", "contain"]

        @model_validator(mode="after")
        def _check_cell_shape(self) -> Self:
            if (
                self.cell_shape[0] * self.grid_yx[0] < self.target_size[0]
                or self.cell_shape[1] * self.grid_yx[1] < self.target_size[1]
            ):
                raise ValueError("Target size should be smaller than cell_shape * grid_yx")
            return self

    def __init__(
        self,
        grid_yx: tuple[int, int] = (2, 2),
        target_size: tuple[int, int] = (512, 512),
        cell_shape: tuple[int, int] = (512, 512),
        center_range: tuple[float, float] = (0.3, 0.7),
        fit_mode: Literal["cover", "contain"] = "cover",
        interpolation: FullInterpolationType = CV2_INTER_LINEAR,
        mask_interpolation: FullInterpolationType = CV2_INTER_NEAREST,
        fill: tuple[float, ...] | float = 0,
        fill_mask: tuple[float, ...] | float = 0,
        metadata_key: str = "mosaic_metadata",
        p: float = 0.5,
    ) -> None:
        super().__init__(p=p)
        self.grid_yx = grid_yx
        self.target_size = target_size

        self.metadata_key = metadata_key
        self.center_range = center_range
        self.interpolation = interpolation
        self.mask_interpolation = mask_interpolation
        self.fill = fill
        self.fill_mask = fill_mask
        self.fit_mode = fit_mode
        self.cell_shape = cell_shape

    @property
    def targets_as_params(self) -> list[str]:
        """Return list of target keys passed as params (e.g. to sample_parameters).
        For Mosaic/FMix: metadata key for preprocessed mosaic/mix.

        Returns:
            list[str]: List containing the metadata key name

        """
        return [self.metadata_key]

    def _calculate_geometry(
        self,
        data: dict[str, Any],
        sampling: SamplingContext,
    ) -> list[tuple[int, int, int, int]]:
        center_xy = fmixing.calculate_mosaic_center_point(
            grid_yx=self.grid_yx,
            cell_shape=self.cell_shape,
            target_size=self.target_size,
            center_range=self.center_range,
            py_random=sampling.py_random,
        )

        rows, cols = self.grid_yx
        cell_height, cell_width = self.cell_shape
        target_height, target_width = self.target_size
        min_center_x = target_width // 2
        min_center_y = target_height // 2
        valid_width = cols * cell_width - target_width + 1
        valid_height = rows * cell_height - target_height + 1
        relative_center_x = (center_xy[0] - min_center_x) / max(valid_width, 1)
        relative_center_y = (center_xy[1] - min_center_y) / max(valid_height, 1)

        sampling.applied_overrides["center_range"] = (
            min(relative_center_x, relative_center_y),
            max(relative_center_x, relative_center_y),
        )

        return fmixing.calculate_cell_placements(
            grid_yx=self.grid_yx,
            cell_shape=self.cell_shape,
            target_size=self.target_size,
            center_xy=center_xy,
        )

    def _skip_items_with_unmatched_instance_masks(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """With bound instance masks, drop donors without exactly one `masks` row per bbox."""
        bbox_processor = self.get_processor("bboxes")
        if not (isinstance(bbox_processor, BboxProcessor) and bbox_processor.binds_instance_masks):
            return items
        matched = []
        for item in items:
            mask_count, bbox_count = (0 if item.get(key) is None else len(item[key]) for key in ("masks", "bboxes"))
            if mask_count == bbox_count:
                matched.append(item)
            else:
                warnings.warn(
                    f"Mosaic skipped a donor with {mask_count} instance `masks` for {bbox_count} bboxes.",
                    UserWarning,
                    stacklevel=4,
                )
        return matched

    def _select_additional_items(
        self,
        valid_items: list[dict[str, Any]],
        num_additional_needed: int,
        sampling: SamplingContext,
    ) -> list[dict[str, Any]]:
        if len(valid_items) > num_additional_needed:
            return sampling.py_random.sample(valid_items, num_additional_needed)
        return valid_items

    def _preprocess_additional_items(
        self,
        additional_items: list[dict[str, Any]],
        data: dict[str, Any],
    ) -> list[fmixing.ProcessedMosaicItem]:
        if "bboxes" in data or "keypoints" in data:
            bbox_processor = cast("BboxProcessor", self.get_processor("bboxes"))
            keypoint_processor = cast("KeypointsProcessor", self.get_processor("keypoints"))
            # Donor annotations of a type the pipeline has no params for are not part of the sample.
            processors = (("bboxes", bbox_processor), ("keypoints", keypoint_processor))
            if unused := {key for key, processor in processors if processor is None}:
                additional_items = [
                    {key: value for key, value in item.items() if key not in unused} for item in additional_items
                ]
            return fmixing.preprocess_selected_mosaic_items(additional_items, bbox_processor, keypoint_processor)
        # Without `bbox_params` and `keypoint_params` a donor's boxes and keypoints are not part of the sample.
        out: list[fmixing.ProcessedMosaicItem] = []
        for item in additional_items:
            entry: fmixing.ProcessedMosaicItem = {"image": item["image"], "mask": item.get("mask")}
            if item.get("masks") is not None:
                entry["masks"] = np.copy(np.asarray(item["masks"]))
            out.append(entry)
        return out

    def _prepare_final_items(
        self,
        primary: fmixing.ProcessedMosaicItem,
        additional_items: list[fmixing.ProcessedMosaicItem],
        num_needed: int,
    ) -> list[fmixing.ProcessedMosaicItem]:
        num_replications = max(0, num_needed - len(additional_items))
        # Cell processing only reads an item, so replicated cells share the primary arrays.
        return [primary, *additional_items, *[primary] * num_replications]

    def _prepare_mosaic_items(
        self,
        data: dict[str, Any],
        additional_items: list[dict[str, Any]],
        num_needed: int,
        image_aliases: tuple[str, ...],
        mask_aliases: tuple[str, ...],
        frames: dict[str, np.ndarray],
    ) -> list[fmixing.ProcessedMosaicItem]:
        preprocessed = self._preprocess_additional_items(additional_items, data)
        primary = self.get_primary_data(data)
        if image_aliases:
            primary["additional_images"] = {name: data[name] for name in image_aliases}
            for processed, raw in zip(preprocessed, additional_items, strict=True):
                processed["additional_images"] = {name: raw[name] for name in image_aliases}
        if frames:
            primary["additional_images"] = {**primary.get("additional_images", {}), **frames}
        if mask_aliases:
            primary["additional_masks"] = {name: data[name] for name in mask_aliases}
            for processed, raw in zip(preprocessed, additional_items, strict=True):
                processed["additional_masks"] = {name: raw[name] for name in mask_aliases}
        return self._prepare_final_items(primary, preprocessed, num_needed)

    @staticmethod
    def _additional_image_defect(value: Any, reference: np.ndarray, image_shape: tuple[int, ...]) -> str | None:
        if not isinstance(value, np.ndarray) or value.ndim not in (2, 3) or any(size == 0 for size in value.shape):
            return "must be a non-empty HW or HWC NumPy image"
        if value.dtype not in (np.uint8, np.float16, np.float32) or value.dtype != reference.dtype:
            return f"must have dtype {reference.dtype} (uint8, float16, or float32)"
        channels = value.shape[-1] if value.ndim == 3 else 1
        reference_channels = reference.shape[-1] if reference.ndim == 3 else 1
        if value.shape[:2] != image_shape[:2] or channels != reference_channels:
            return "must match its paired image H/W and primary target channels"
        return None

    def _validate_additional_images(self, data: dict[str, Any], aliases: tuple[str, ...]) -> None:
        for name in aliases:
            defect = self._additional_image_defect(data[name], data[name], data["image"].shape)
            if defect:
                raise ValueError(f"Mosaic target {name!r} {defect}")

    def _image_target_params(self, targets: TargetSet) -> tuple[TargetParams, ...]:
        return tuple(
            TargetParams(
                targets=(view.name,),
                params={
                    "target_shape": self._get_target_shape(view.value.shape),
                    "additional_image": None if view.name == "image" else view.name,
                },
                requirements=requirements_for_views((view,), shape=True, dtype=True),
            )
            for view in targets.by_canonical_type("image")
        )

    @staticmethod
    def _additional_mask_defect(value: Any, reference: np.ndarray, image_shape: tuple[int, ...]) -> str | None:
        if not isinstance(value, np.ndarray) or value.ndim not in (2, 3) or any(size == 0 for size in value.shape):
            return "must be a non-empty HW or HWC NumPy mask"
        if value.dtype != reference.dtype:
            return f"must have dtype {reference.dtype}"
        channels = value.shape[-1] if value.ndim == 3 else 1
        reference_channels = reference.shape[-1] if reference.ndim == 3 else 1
        if value.shape[:2] != image_shape[:2] or channels != reference_channels:
            return "must match its paired image H/W and primary target channels"
        return None

    def _validate_additional_masks(self, data: dict[str, Any], aliases: tuple[str, ...]) -> None:
        if data.get("mask") is None:
            raise ValueError(
                f"Mosaic primary sample requires a non-None canonical mask for active semantic mask aliases {aliases}"
            )
        for name in aliases:
            defect = self._additional_mask_defect(data[name], data[name], data["image"].shape)
            if defect:
                raise ValueError(f"Mosaic target {name!r} {defect}")

    def _image_targets_defect(
        self,
        item: dict[str, Any],
        data: dict[str, Any],
        aliases: tuple[str, ...],
        frame_references: dict[str, np.ndarray],
    ) -> str | None:
        for name in aliases:
            defect = self._additional_image_defect(item.get(name), data[name], item["image"].shape)
            if defect:
                return f"target {name!r} {defect}"
        # A donor has no frames of its own, so its `image` must have the channels of every `images` target.
        for name, frame in frame_references.items():
            if get_num_channels(item["image"]) != get_num_channels(frame):
                return f"`image` must have the channels of target {name!r}"
        return None

    def _donor_defect(
        self,
        item: dict[str, Any],
        data: dict[str, Any],
        aliases: tuple[str, ...],
        mask_aliases: tuple[str, ...],
        frame_references: dict[str, np.ndarray],
    ) -> str | None:
        """Say why a donor cannot join this mosaic, or return None."""
        image_defect = self._image_targets_defect(item, data, aliases, frame_references)
        if image_defect:
            return image_defect
        if mask_aliases and item.get("mask") is None:
            return f"requires a non-None canonical mask for active semantic mask aliases {mask_aliases}"
        for name in mask_aliases:
            defect = self._additional_mask_defect(item.get(name), data[name], item["image"].shape)
            if defect:
                return f"target {name!r} {defect}"
        if "bboxes" not in data and "keypoints" not in data:
            return None
        for data_key, wrapper in (("bboxes", "bbox_labels"), ("keypoints", "keypoint_labels")):
            processor = self.get_processor(data_key)
            defect = fmixing.mosaic_label_defect(fmixing.unpack_label_wrappers(item, wrapper), processor, data_key)
            if defect:
                return defect
        return None

    def _skip_unusable_donors(
        self,
        items: list[dict[str, Any]],
        data: dict[str, Any],
        aliases: tuple[str, ...],
        mask_aliases: tuple[str, ...],
        frame_references: dict[str, np.ndarray],
    ) -> list[dict[str, Any]]:
        usable = []
        for item in items:
            defect = self._donor_defect(item, data, aliases, mask_aliases, frame_references)
            if defect is None:
                usable.append(item)
            else:
                warnings.warn(f"Mosaic skipped a donor: {defect}.", UserWarning, stacklevel=4)
        return usable

    def _mask_target_params(self, targets: TargetSet) -> tuple[TargetParams, ...]:
        return tuple(
            TargetParams(
                targets=(view.name,),
                params={
                    "target_mask_shape": self._get_target_shape(view.value.shape),
                    "additional_mask": None if view.name == "mask" else view.name,
                },
                requirements=requirements_for_views((view,), shape=True, dtype=True),
            )
            for view in targets.by_canonical_type("mask")
        )

    @staticmethod
    def _fit_fill(fill: float | tuple[float, ...], channel_counts: set[int], name: str) -> float | tuple[float, ...]:
        """Make a tuple fill usable by every target, which share one cell geometry."""
        channel_counts = channel_counts - {0}
        if not isinstance(fill, tuple) or len(fill) == 1 or channel_counts <= {len(fill)}:
            return fill
        if len(channel_counts) == 1:
            return tuple(cycle_to_channels(np.array(fill), channel_counts.pop(), name).tolist())
        warnings.warn(f"{name} does not match every target; its first value is used.", UserWarning, stacklevel=4)
        return fill[0] if fill else 0

    def _fit_fills(self, targets: TargetSet) -> tuple[float | tuple[float, ...], ...]:
        """Return the image fill, the mask canvas fill and the mask padding fill for this call."""
        image_views = (*targets.by_canonical_type("image"), *targets.by_canonical_type("images"))
        image_channels = {view.descriptor.channels or 1 for view in image_views}
        mask_channels = {
            view.value.shape[-1] if view.value.ndim == ndim else 1
            for canonical, ndim in (("mask", 3), ("masks", 4))
            for view in targets.by_canonical_type(canonical)
            if view.value.size  # an empty mask or instance stack does not fix the channels of the donors' stacks
        }
        fill = self._fit_fill(self.fill, image_channels, "Mosaic fill")
        if self.fill_mask is None:
            return fill, 0, self._fit_fill(self.fill, mask_channels, "Mosaic fill")
        fill_mask = self._fit_fill(self.fill_mask, mask_channels, "Mosaic fill_mask")
        return fill, fill_mask, fill_mask

    @staticmethod
    def _frame_key(name: str, index: int) -> str:
        return f"\0{name}:{index}"  # the NUL keeps frame keys apart from user target names

    @staticmethod
    def _split_frames(
        data: dict[str, Any],
        frame_views: tuple[TargetView, ...],
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Name each frame of the `images` targets and give the primary item an `image` when it has none."""
        # Each frame shares the primary cell geometry, so it is processed like one more image of that cell.
        frames = {
            Mosaic._frame_key(view.name, index): frame for view in frame_views for index, frame in enumerate(view.value)
        }
        if "image" not in data:
            images = data[frame_views[0].name]
            data = {**data, "image": images[0] if len(images) else np.zeros(images.shape[1:], images.dtype)}
        return data, frames

    @staticmethod
    def _frame_target_params(frame_views: tuple[TargetView, ...]) -> tuple[TargetParams, ...]:
        return tuple(
            TargetParams(
                targets=(view.name,),
                params={"frames_name": view.name},
                requirements=requirements_for_views((view,), shape=True, dtype=True),
            )
            for view in frame_views
        )

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        frame_views = targets.by_canonical_type("images")
        data, frames = self._split_frames(data, frame_views)
        bound = bound_frames(data, self._additional_targets)
        bound_data = data
        if bound is not None:
            data = bound.single_image_data(data)
        aliases = tuple(view.name for view in targets.by_canonical_type("image") if view.name != "image")
        mask_aliases = tuple(
            view.name
            for view in targets.by_canonical_type("mask")
            if view.name != "mask" and 0 not in view.value.shape[:2]  # one without pixels is passed through
        )
        if bound is not None:
            mask_aliases = tuple(name for name in bound.semantic.values() if name != "mask")
        valid_items = fmixing.filter_valid_metadata(data.get(self.metadata_key), self.metadata_key, data)
        valid_items = self._skip_items_with_unmatched_instance_masks(valid_items)
        if aliases:
            self._validate_additional_images(data, aliases)
        if mask_aliases:
            self._validate_additional_masks(data, mask_aliases)
        frame_references = {view.name: view.value[0] for view in frame_views if len(view.value)}
        valid_items = self._skip_unusable_donors(valid_items, data, aliases, mask_aliases, frame_references)
        cell_placements = self._calculate_geometry(data, sampling)

        num_cells = len(cell_placements)
        num_additional_needed = max(0, num_cells - 1)

        additional_items = self._select_additional_items(valid_items, num_additional_needed, sampling)

        final_items = self._prepare_mosaic_items(
            data,
            additional_items,
            num_additional_needed,
            aliases,
            mask_aliases,
            frames,
        )
        canonical_key = None if bound is None else self._set_frame_masks(final_items[0], bound, bound_data)

        placement_to_item_index = fmixing.assign_items_to_grid_cells(
            num_items=len(final_items),
            cell_placements=cell_placements,
            py_random=sampling.py_random,
        )

        fill, fill_mask, padding_fill_mask = self._fit_fills(targets)
        bbox_proc = self.get_processor("bboxes")
        processed_cells = fmixing.process_all_mosaic_geometries(
            canvas_shape=self.target_size,
            cell_shape=self.cell_shape,
            placement_to_item_index=placement_to_item_index,
            final_items_for_grid=final_items,
            fill=fill,
            fill_mask=padding_fill_mask,
            fit_mode=self.fit_mode,
            interpolation=_as_full_interpolation_type(self.interpolation),
            mask_interpolation=_as_full_interpolation_type(self.mask_interpolation),
            bbox_type=bbox_proc.params.bbox_type if isinstance(bbox_proc, BboxProcessor) else "hbb",
        )

        result: dict[str, Any] = {
            "fill": fill,
            "fill_mask": fill_mask,
            "target_shape": self._get_target_shape(data["image"].shape),
            "additional_image": None,
            "frame_params": None,
        }
        if "mask" in data:
            result["target_mask_shape"] = self._get_target_shape(data["mask"].shape)
            result["additional_mask"] = None
        if bound is None:
            result.update(self._finalize_cells(processed_cells, data))
        else:
            primary_placements = {
                placement
                for placement, index in placement_to_item_index.items()
                if final_items[index] is final_items[0]
            }
            result["processed_cells"] = processed_cells
            result["mosaic_survival"] = None
            result["frame_params"] = self._frame_annotation_params(
                processed_cells,
                primary_placements,
                canonical_key,
                bound,
                bound_data,
            )
        target_params: tuple[TargetParams, ...] = ()
        if aliases:
            del result["target_shape"]
            del result["additional_image"]
            target_params += self._image_target_params(targets)
        if mask_aliases and bound is None:
            del result["target_mask_shape"]
            del result["additional_mask"]
            target_params += self._mask_target_params(targets)
        target_params += self._frame_target_params(frame_views)
        target_params += mask_target_params(targets, bound)
        return SampledParams(params=result, target_params=target_params)

    def _finalize_cells(
        self,
        processed_cells: dict[tuple[int, int, int, int], fmixing.ProcessedMosaicItem],
        data: dict[str, Any],
    ) -> dict[str, Any]:
        """Move the annotations of one image's cells to the canvas and decide which instances survive."""
        if "bboxes" in data or "keypoints" in data or "masks" in data:
            bbox_proc = self.get_processor("bboxes")
            kp_proc = self.get_processor("keypoints")
            processed_cells = fmixing.shift_all_coordinates(processed_cells, canvas_shape=self.target_size)
            # Per-cell mask realignment MUST run BEFORE `remap_mosaic_instance_label_ids`:
            # at this point each cell's surviving bbox `_bbox_instance_id` column still holds
            # the LOCAL position of the input mask stack (id k == row k in `cell_data["masks"]`).
            # Once remap rewrites those to globally-unique ids, the local-position handle is gone.
            # Without this pass, the cell-level Crop drops some bboxes but leaves all input mask
            # rows intact, breaking positional alignment the moment we concatenate cells.
            if "masks" in data and isinstance(bbox_proc, BboxProcessor):
                processed_cells = self._filter_cell_masks_to_surviving_bboxes(processed_cells, bbox_proc)
            processed_cells = fmixing.remap_mosaic_instance_label_ids(
                processed_cells,
                bbox_proc if isinstance(bbox_proc, BboxProcessor) else None,
                kp_proc if isinstance(kp_proc, KeypointsProcessor) else None,
            )
            self._record_labels_in_replay(bbox_proc, kp_proc)
        # One survival decision, shared by `apply_to_{bboxes,masks,keypoints}`: filtering inside `apply_to_bboxes`
        # would leave masks and keypoints unaligned with the boxes.
        return {"processed_cells": processed_cells, **self._compute_mosaic_survival(processed_cells, data)}

    def _set_frame_masks(
        self,
        primary: fmixing.ProcessedMosaicItem,
        bound: BoundFrames,
        data: dict[str, Any],
    ) -> str | None:
        """Give the primary item every frame's semantic mask, so one geometry pass transforms them all.

        Return the key of the mask that stands as `mask`, which the cell pipeline needs beside mask aliases.
        """
        masks = {
            self._frame_key(name, row): mask
            for name in bound.semantic
            for row, mask in enumerate(data[name])
            if 0 not in mask.shape[:2]
        }
        canonical_key = next(iter(masks), None)
        primary["mask"] = None if canonical_key is None else masks.pop(canonical_key)
        primary["additional_masks"] = masks
        return canonical_key

    def _primary_frame_cell(
        self,
        cell: fmixing.ProcessedMosaicItem,
        canonical_key: str | None,
        bound: BoundFrames,
        frame: int,
    ) -> dict[str, Any]:
        """Cut one frame's annotations out of a transformed primary cell."""
        result: dict[str, Any] = {**cell, "mask": None, "additional_masks": {}}
        for name in ("bboxes", "keypoints"):
            if name in bound.state.frame_columns and result.get(name) is not None:
                result[name] = bound.coordinates(result[name], name, frame)
        if "masks" in result:
            result["masks"] = result["masks"][bound.state.rows["masks"].frame_ids == frame]
        masks = dict(cell.get("additional_masks", {}))
        if canonical_key is not None and (canonical_mask := cell["mask"]) is not None:
            masks[canonical_key] = canonical_mask
        for name, single in bound.semantic.items():
            row = bound.semantic_row(name, frame)
            mask = None if row is None else masks.get(self._frame_key(name, row))
            if mask is None:
                continue
            if single == "mask":
                result["mask"] = mask
            else:
                result["additional_masks"][single] = mask
        return result

    def _frame_annotation_params(
        self,
        processed_cells: dict[tuple[int, int, int, int], fmixing.ProcessedMosaicItem],
        primary_placements: set[tuple[int, int, int, int]],
        canonical_key: str | None,
        bound: BoundFrames,
        data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Finalize the cells once per frame, with that frame's annotations in the primary cells."""
        frame_params = []
        instance_offset = 0
        for frame in range(bound.count):
            view = bound.view(data, frame)
            cells: dict[tuple[int, int, int, int], fmixing.ProcessedMosaicItem] = {}
            for placement, cell in processed_cells.items():
                frame_cell = (
                    self._primary_frame_cell(cell, canonical_key, bound, frame)
                    if placement in primary_placements
                    else dict(cell)
                )
                # A target the frame was not given takes no donor annotations either.
                for name in ("bboxes", "keypoints", "masks"):
                    if name not in view:
                        frame_cell.pop(name, None)
                cells[placement] = cast("fmixing.ProcessedMosaicItem", frame_cell)
            own = self._finalize_cells(cells, view)
            own["instance_offset"] = instance_offset
            survival = own["mosaic_survival"]
            instance_offset += (
                len(survival["combined_bboxes"])
                if survival is not None
                else sum(len(cell.get("masks", ())) for cell in own["processed_cells"].values())
            )
            frame_params.append(own)
        return frame_params

    @staticmethod
    def _record_labels_in_replay(*processors: Any) -> None:
        """The cells hold encoded rows, also those of the primary input, so replay needs their encoding."""
        for processor in processors:
            if processor is not None:
                processor.label_manager.record_fields_in_replay()

    @staticmethod
    def _filter_cell_masks_to_surviving_bboxes(
        processed_cells: dict[tuple[int, int, int, int], fmixing.ProcessedMosaicItem],
        bbox_proc: BboxProcessor,
    ) -> dict[tuple[int, int, int, int], fmixing.ProcessedMosaicItem]:
        """Per-cell, slice `cell_data["masks"]` down to rows whose corresponding bbox survived
        the cell-level crop in `process_cell_geometry`.

        The cell pipeline (PadIfNeeded + Crop) drops bboxes but leaves the input mask stack
        untouched, so per-cell `len(masks) > len(bboxes)` is the rule, not the exception.
        Surviving bboxes still carry their LOCAL `_bbox_instance_id` (== input mask row
        position) in their last label column at this point — `remap_mosaic_instance_label_ids`
        hasn't run yet. We use that handle to fancy-index the per-cell mask stack so cells
        come out of this pass with `len(masks) == len(bboxes)`, which is what the global
        concat in `_compute_mosaic_survival` and `assemble_mosaic_instance_masks_stack` rely
        on for keep-mask sharing.

        Cells without bboxes (e.g. metadata items that brought masks-only) keep their masks
        unchanged because there is no bbox-driven survival decision to mirror.
        """
        bbox_fields = bbox_proc.params.label_fields or []
        if _BBOX_INSTANCE_ID not in bbox_fields:
            return processed_cells
        n_bf = len(bbox_fields)
        id_offset_from_end = n_bf - bbox_fields.index(_BBOX_INSTANCE_ID)
        out: dict[tuple[int, int, int, int], fmixing.ProcessedMosaicItem] = {}
        for placement, cell in processed_cells.items():
            masks = cell.get("masks")
            if masks is None or not isinstance(masks, np.ndarray) or len(masks) == 0:
                out[placement] = cell
                continue
            bboxes = cell.get("bboxes")
            new_cell = cast("fmixing.ProcessedMosaicItem", dict(cell))
            if bboxes is None or not isinstance(bboxes, np.ndarray) or bboxes.size == 0:
                # No surviving bboxes in this cell → drop ALL its mask rows so the cell does
                # not contribute orphan mask layers to the global stack. Keeping them would
                # restore the per-cell desync this pass exists to eliminate.
                new_cell["masks"] = masks[:0]
            else:
                id_col = bboxes.shape[1] - id_offset_from_end
                local_ids = bboxes[:, id_col].astype(np.int64, copy=False)
                valid = local_ids[(local_ids >= 0) & (local_ids < masks.shape[0])]
                new_cell["masks"] = masks[valid] if valid.shape[0] > 0 else masks[:0]
            out[placement] = new_cell
        return out

    def _compute_mosaic_survival(
        self,
        processed_cells: dict[tuple[int, int, int, int], fmixing.ProcessedMosaicItem],
        data: dict[str, Any],
    ) -> dict[str, Any]:
        """Concatenate per-cell bboxes once, run `filter_bboxes_with_mask`, and stash the result
        so all three apply methods share one survival decision per call.

        `keep_mask` is positional over `combined_bboxes`. `surviving_instance_ids` is the
        `_INSTANCE_ID` set extracted from `combined_bboxes[keep_mask]` when instance binding
        is active. Without binding, bbox survival uses the existing in-bounds-only policy.
        """
        bbox_processor = cast("BboxProcessor", self.get_processor("bboxes"))
        if bbox_processor is None:
            return {"mosaic_survival": None}

        all_shifted: list[np.ndarray] = []
        for cell_data in processed_cells.values():
            shifted = cell_data.get("bboxes")
            if shifted is not None and np.asarray(shifted).size > 0:
                all_shifted.append(shifted)

        if not all_shifted:
            return {"mosaic_survival": None}

        combined_bboxes = np.concatenate(all_shifted, axis=0)
        filtered_bboxes, keep_mask = filter_bboxes_with_mask(
            combined_bboxes,
            self.target_size,
            bbox_processor.params.bbox_type,
            min_area=bbox_processor.params.min_area,
            min_visibility=bbox_processor.params.min_visibility,
            min_width=bbox_processor.params.min_width,
            min_height=bbox_processor.params.min_height,
            max_accept_ratio=bbox_processor.params.max_accept_ratio,
            clip_after_transform=bbox_processor.params.clip_after_transform,
        )

        label_fields = bbox_processor.params.label_fields or []
        surviving_instance_ids: set[int] | None = None
        if _BBOX_INSTANCE_ID in label_fields and combined_bboxes.size > 0:
            n_lf = len(label_fields)
            id_col = combined_bboxes.shape[1] - n_lf + label_fields.index(_BBOX_INSTANCE_ID)
            surviving_instance_ids = set(combined_bboxes[keep_mask, id_col].astype(np.int64).tolist())

        return {
            "mosaic_survival": {
                "combined_bboxes": combined_bboxes,
                "filtered_bboxes": filtered_bboxes,
                "keep_mask": keep_mask,
                "surviving_instance_ids": surviving_instance_ids,
            },
        }

    @staticmethod
    def get_primary_data(data: dict[str, Any]) -> fmixing.ProcessedMosaicItem:
        """Return a copy of the primary item from data so the original is not mutated. Call from
        Mosaic/FMix to build composed image from primary plus patches.

        Args:
            data (dict[str, Any]): Dictionary containing the primary data.

        Returns:
            fmixing.ProcessedMosaicItem: A copy of the primary data.

        """
        mask = data.get("mask")
        if mask is not None:
            mask = mask.copy()
        bboxes = data.get("bboxes")
        if bboxes is not None:
            bboxes = bboxes.copy()
        keypoints = data.get("keypoints")
        if keypoints is not None:
            keypoints = keypoints.copy()
        masks = data.get("masks")
        if masks is not None:
            masks = masks.copy()
        primary: fmixing.ProcessedMosaicItem = {
            "image": data["image"],
            "mask": mask,
            "bboxes": bboxes,
            "keypoints": keypoints,
        }
        if masks is not None:
            primary["masks"] = masks
        return primary

    def _get_target_shape(self, np_shape: tuple[int, ...]) -> list[int]:
        target_shape = list(np_shape)
        target_shape[0] = self.target_size[0]
        target_shape[1] = self.target_size[1]
        return target_shape

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
        target_shape: tuple[int, int],
        additional_image: str | None,
        fill: float | tuple[float, ...],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fmixing.assemble_mosaic_from_processed_cells(
            processed_cells=processed_cells,
            target_shape=target_shape,
            dtype=img.dtype,
            data_key="image",
            fill=fill,
            additional_image=additional_image,
        )

    def apply_to_images(
        self,
        images: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
        frames_name: str,
        fill: float | tuple[float, ...],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        frame_shape = (*self.target_size, *images.shape[3:])
        result = np.empty((len(images), *frame_shape), dtype=images.dtype)
        for index in range(len(images)):
            result[index] = fmixing.assemble_mosaic_from_processed_cells(
                processed_cells=processed_cells,
                target_shape=frame_shape,
                dtype=images.dtype,
                data_key="image",
                fill=fill,
                additional_image=self._frame_key(frames_name, index),
            )
        return cast("NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]", result)

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
        target_mask_shape: tuple[int, int],
        additional_mask: str | None,
        fill_mask: float | tuple[float, ...],
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        return fmixing.assemble_mosaic_from_processed_cells(
            processed_cells=processed_cells,
            target_shape=target_mask_shape,
            dtype=mask.dtype,
            data_key="mask",
            fill=fill_mask,
            additional_mask=additional_mask,
        )

    def apply_to_masks(
        self,
        masks: StackedMasks4D,
        processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
        mosaic_survival: dict[str, Any] | None,
        fill_mask: float | tuple[float, ...],
        frame_params: list[dict[str, Any]] | None,
        frame_ids: np.ndarray | None,
        instance_ids: np.ndarray | None,
        semantic_mask: str | None,
        **params: Any,
    ) -> StackedMasks4D | TargetResult[StackedMasks4D]:
        if frame_params is None or frame_ids is None:
            return self._assemble_instance_masks(masks, processed_cells, mosaic_survival, fill_mask)
        if semantic_mask is not None:
            return self._assemble_frame_masks(masks, frame_params, frame_ids, semantic_mask, fill_mask)
        assemble = partial(self._assemble_instance_masks, fill_mask=fill_mask)
        return join_instance_masks(masks, frame_ids, instance_ids, frame_params, assemble)

    def _assemble_frame_masks(
        self,
        masks: StackedMasks4D,
        frame_params: list[dict[str, Any]],
        frame_ids: np.ndarray,
        semantic_mask: str,
        fill_mask: float | tuple[float, ...],
    ) -> StackedMasks4D:
        """Build one semantic mosaic per row from the cells of the frame that owns it."""
        frame_shape = (*self.target_size, *masks.shape[3:])
        result = np.empty((len(masks), *frame_shape), dtype=masks.dtype)
        for row, frame in enumerate(frame_ids):
            result[row] = fmixing.assemble_mosaic_from_processed_cells(
                processed_cells=frame_params[frame]["processed_cells"],
                target_shape=frame_shape,
                dtype=masks.dtype,
                data_key="mask",
                fill=fill_mask,
                additional_mask=None if semantic_mask == "mask" else semantic_mask,
            )
        return StackedMasks4D(result)

    def _assemble_instance_masks(
        self,
        masks: StackedMasks4D,
        processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
        mosaic_survival: dict[str, Any] | None,
        fill_mask: float | tuple[float, ...],
        **params: Any,
    ) -> StackedMasks4D:
        dtype = masks.dtype
        # The zero-size placeholder of an empty instance binding has no dtype of its own: take the donors'.
        if masks.shape[1:3] == (0, 0):
            donor_dtypes = [cell["masks"].dtype for cell in processed_cells.values() if len(cell.get("masks", ()))]
            if donor_dtypes:
                dtype = np.result_type(*donor_dtypes)
        # Mirror the bbox survival decision onto masks so `len(masks) == len(bboxes)` going
        # into the next transform. Without instance binding, each cell keeps its input mask rows.
        keep_mask = None
        if mosaic_survival is not None and mosaic_survival.get("surviving_instance_ids") is not None:
            keep_mask = mosaic_survival["keep_mask"]
        assembled = fmixing.assemble_mosaic_instance_masks_stack(
            processed_cells=processed_cells,
            canvas_hw=self.target_size,
            dtype=dtype,
            fill=fill_mask,
            channels=masks.shape[-1],
            keep=keep_mask,
        )
        return StackedMasks4D(assembled)

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,  # Original bboxes - ignored
        processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
        mosaic_survival: dict[str, Any] | None,
        frame_params: list[dict[str, Any]] | None,
        frame_id_column: int | None,
        instance_frame_ids: np.ndarray | None,
        **params: Any,
    ) -> np.ndarray:
        if frame_params is None or frame_id_column is None:
            return self._assemble_bboxes(bboxes, mosaic_survival)
        return join_coordinates(bboxes, frame_id_column, instance_frame_ids, frame_params, self._assemble_bboxes)

    def _assemble_bboxes(
        self,
        bboxes: np.ndarray,
        mosaic_survival: dict[str, Any] | None,
        **params: Any,
    ) -> np.ndarray:
        bbox_processor = cast("BboxProcessor", self.get_processor("bboxes"))

        if mosaic_survival is not None:
            return mosaic_survival["filtered_bboxes"]

        # Empty / no-bbox-processor fallback (mosaic_survival is None when there were no
        # input bboxes anywhere in the grid).
        if bbox_processor is None or bbox_processor.params.bbox_type == "obb":
            num_cols = max(bboxes.shape[1] if bboxes.ndim > 1 else 5, 5)
        else:
            num_cols = max(bboxes.shape[1] if bboxes.ndim > 1 else 4, 4)
        return np.empty((0, num_cols), dtype=bboxes.dtype)

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,  # Original keypoints - ignored
        processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
        mosaic_survival: dict[str, Any] | None,
        frame_params: list[dict[str, Any]] | None,
        frame_id_column: int | None,
        instance_frame_ids: np.ndarray | None,
        **params: Any,
    ) -> np.ndarray:
        if frame_params is None or frame_id_column is None:
            return self._assemble_keypoints(keypoints, processed_cells, mosaic_survival)
        return join_coordinates(keypoints, frame_id_column, instance_frame_ids, frame_params, self._assemble_keypoints)

    def _assemble_keypoints(
        self,
        keypoints: np.ndarray,
        processed_cells: dict[tuple[int, int, int, int], dict[str, Any]],
        mosaic_survival: dict[str, Any] | None,
        **params: Any,
    ) -> np.ndarray:
        return fmixing.assemble_mosaic_keypoints(
            keypoints,
            processed_cells,
            mosaic_survival,
            self.get_processor("keypoints"),
            self.target_size,
        )


__all__ = [
    "Mosaic",
]
