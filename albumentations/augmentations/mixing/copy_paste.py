"""CopyAndPaste mixing transform."""

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Annotated, Any, Literal, cast

from albucore.tensor_bridge import numpy_to_tensor_storage, tensor_to_numpy_storage
from numpy.typing import NDArray

from albumentations.core.binding import TargetResult
from albumentations.core.invocation import SamplingContext
from albumentations.core.transform_params import SampledParams, TargetSet

from ._frames import BoundFrames, bound_frames, join_coordinates, join_instance_masks, mask_target_params
from ._transforms_shared import (
    _BBOX_INSTANCE_ID,
    _KP_INSTANCE_ID,
    AfterValidator,
    BaseTransformInitSchema,
    BboxProcessor,
    ClassVar,
    DualTransform,
    Field,
    KeypointsProcessor,
    StackedMasks4D,
    Targets,
    check_range_bounds,
    convert_bboxes_from_albumentations,
    convert_bboxes_to_albumentations,
    convert_keypoints_from_albumentations,
    convert_keypoints_to_albumentations,
    cv2,
    fgeometric,
    fmixing,
    nondecreasing,
    np,
    warnings,
)


class CopyAndPaste(DualTransform):
    """Paste object instances onto the primary image, updating all annotations (instance masks,
    bboxes, keypoints). Designed for instance segmentation training.

    Each donor object is tight-cropped to its `mask` (or `bbox` rect for bbox-only donors,
    optionally expanded to include `keypoints`), shrunk to fit the target image with aspect
    preserved (no upscaling), optionally jittered by `scale_range`, and stamped at a uniformly
    random location inside the target. Existing instances that become sufficiently occluded by
    pasted objects are removed from annotations. An existing instance that stays but loses some
    pixels gets the box of its remaining mask, as in the Simple Copy-Paste paper. Donors are pasted in list order,
    and a donor is treated the same way under the donors pasted after it.

    All per-object **content** augmentation (rotation, flip, color jitter, scale-up beyond fit)
    is the user's responsibility — the transform only does crop -> shrink-fit -> optional scale
    jitter -> uniform random placement -> stamp.

    Note:
        Most Copy-Paste implementations (e.g. detectron2) accept a single donor image with all
        its instance masks and internally sample a random subset of instances to paste, coupling
        donor selection, instance sampling, and pasting into one opaque step. This implementation
        separates those concerns: donor selection and instance selection are done by the user
        externally, and the transform pastes every object in the provided list. The metadata
        format is `list[dict]` (one dict per object), consistent with `Mosaic`.

    Args:
        min_visibility_after_paste (float): Minimum mask area ratio (area_after / area_before) for
            an existing instance to survive after occlusion by pasted objects, and for a donor under later
            donors. Instances whose remaining visible area falls below this threshold are removed from masks and
            bboxes; a removed donor also takes its labels and keypoints with it. Its visible pixels stay.
            A kept instance that lost pixels gets the tight box of its remaining mask; boxes of untouched
            instances stay as given. An instance with no pixel left, kept by a threshold of 0.0, keeps its box.
            With `instance_binding`, a primary instance is dropped if its mask becomes fully occluded
            (empty) after pasting, regardless of `min_visibility_after_paste=0.0`.
            Default: 0.05.
        blend_mode (Literal["hard", "gaussian"]): How to blend pasted pixels. "hard" does direct
            pixel copy (paper default). "gaussian" applies gaussian blur to the alpha mask for
            soft edges at instance boundaries. Default: "hard".
        blend_sigma_range (tuple[float, float]): Sigma range for gaussian blur when
            blend_mode="gaussian". Ignored when blend_mode="hard". Default: (1.0, 3.0).
        scale_range (tuple[float, float]): Multiplicative scale jitter applied on top of the
            shrink-to-fit scale. Sampled uniformly from this range and capped at the fit scale,
            so the result can shrink the donor further but never exceed fit-to-target.
            Default: `(1.0, 1.0)` (pure shrink-to-fit, no jitter).
        min_paste_area (int): Minimum scaled paste footprint area (pixels). Donors whose final
            scaled `H*W` falls below this value are silently dropped — useful to avoid pasting
            tiny blob-noise from huge donors onto small targets. Default: 1.
        metadata_key (str): Key in the Compose call data dict containing the list of object
            dictionaries to paste. Default: "copy_paste_metadata".
        p (float): Probability of applying the transform. Default: 0.5.

    Metadata Format:
        The value at `metadata_key` must be a list of dicts. Each dict describes one donor object;
        donor image dimensions can differ from the target image dimensions and from each other.
        Coordinates for `bbox` / `keypoints` MUST be in the same `coord_format` declared in the
        pipeline's `BboxParams` / `KeypointParams`, normalized (where applicable) to the
        **donor** image dimensions — exactly as you would provide them if the donor were the
        primary image. The transform handles internal coordinate conversions.
            - image (np.ndarray): Donor image (Hd, Wd, C) containing the object. Required.
            - mask (np.ndarray): **Instance** mask (Hd, Wd) or (Hd, Wd, C) defining the paste footprint:
              the pixels positive (non-zero for unsigned masks) in any channel. Optional when `bbox` is
              provided. Empty masks (no positive pixels) are dropped. A one-channel donor, like a
              bbox-only donor, pastes ones into every channel of its instance in `masks`. A multi-channel
              donor keeps its channel values inside the footprint, cast to the dtype of `masks`; it needs
              as many channels as every `masks` target, otherwise it is skipped with a `UserWarning`.
            - bbox (np.ndarray | list): Horizontal bounding box of the object in
              `BboxParams.coord_format` on donor dims. Required for bbox-only donors; optional
              otherwise (a tight box is derived from `mask` if absent).
            - semantic_mask (np.ndarray): Optional semantic label map (Hd, Wd) or (Hd, Wd, C), same dims as
              `image`. When provided AND the pipeline passes a `mask` target, the donor's class
              ids replace the primary semantic mask inside its paste footprint. Under a donor without
              `semantic_mask` the mask keeps what lies below: the primary class or an earlier donor's. A
              `semantic_mask` has one channel, applied to every channel, or as many channels as every mask
              target; other donors are skipped with a `UserWarning`. When the pipeline has a `mask` target
              but no donor supplies `semantic_mask`, a `UserWarning` fires once.
            - keypoints (np.ndarray): Keypoints in `KeypointParams.coord_format` on donor dims.
              Optional. Keypoints outside the mask/bbox tight crop expand the crop bounds so they
              are preserved into the target.
            - bbox_labels (dict[str, Any]): Label values for this donor's bbox, keyed by the
              names declared in `BboxParams.label_fields`. E.g. `{"class_id": 3, "is_crowd": 0}`.
              A donor without every declared label field, or without one keypoint label per keypoint, is
              skipped with a `UserWarning`.
            - keypoint_labels (dict[str, Any]): Label values for this donor's keypoints, keyed by
              the names declared in `KeypointParams.label_fields`. A list value is accepted when
              the object has multiple keypoints.

    Targets:
        image, images, mask, masks, bboxes, keypoints

    Frame binding:
        With `Compose(frame_binding=...)` the donors and their placement are sampled once. Each frame's annotations
        are occluded as in a single-image call, and the donor annotations are repeated into every frame.
        Donors are checked once against the targets of all frames, so a frame given fewer targets can skip a donor
        that its own single-image call would take.

    Boxes vs instance masks:
        Boxes are recomputed from `masks`, so a pipeline without `masks` keeps primary boxes as given.
        Without `instance_binding`, box `i` belongs to mask `i`, and boxes are recomputed only when there is
        one box per mask. `BboxParams` filters such as `min_area` then apply to the recomputed boxes.
        Keypoints of a partly occluded instance are not moved or removed. Donor boxes need no `masks`
        target: they follow the donors' own footprints.

    Keypoints vs instance masks:
        When the pipeline supplies instance masks as `masks` (N, H, W) or (N, H, W, C) and
        `paste_surviving_indices` is computed from them, primary keypoints are filtered only if
        `keypoints.shape[0]` equals N (one row per instance, same order as stacked masks).
        Otherwise existing keypoints are left unchanged and pasted keypoints are still appended.

    Image types:
        uint8, float16, float32

    Supported bboxes:
        hbb

    Reference:
        Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation: https://arxiv.org/abs/2012.07177

    Examples:
        >>> import numpy as np
        >>> import albumentations as A
        >>>
        >>> # Primary data (target image is 100x100)
        >>> image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        >>> instance_masks = np.zeros((1, 100, 100), dtype=np.uint8)
        >>> instance_masks[0, 10:30, 10:30] = 1
        >>> bboxes = np.array([[10, 10, 30, 30]], dtype=np.float32)
        >>> class_labels = [1]
        >>>
        >>> # Donor 1: tight 40x40 mask-based donor (any donor dims work).
        >>> donor1_image = np.full((40, 40, 3), 200, dtype=np.uint8)
        >>> donor1_mask = np.ones((40, 40), dtype=np.uint8)
        >>>
        >>> # Donor 2: bbox-only donor on a 60x80 image (rectangle paste footprint).
        >>> donor2_image = np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8)
        >>>
        >>> transform = A.Compose([
        ...     A.CopyAndPaste(
        ...         min_visibility_after_paste=0.05,
        ...         scale_range=(0.5, 1.0),  # randomly shrink donors to 50%-100% of fit
        ...         p=1.0,
        ...     ),
        ... ], bbox_params=A.BboxParams(coord_format='pascal_voc', label_fields=['class_labels']), seed=137)
        >>>
        >>> result = transform(
        ...     image=image,
        ...     masks=instance_masks,
        ...     bboxes=bboxes,
        ...     class_labels=class_labels,
        ...     copy_paste_metadata=[
        ...         {
        ...             'image': donor1_image,
        ...             'mask': donor1_mask,
        ...             'bbox_labels': {'class_labels': 2},
        ...         },
        ...         {
        ...             'image': donor2_image,
        ...             'bbox': [10, 5, 70, 55],  # pascal_voc on 60x80 donor dims
        ...             'bbox_labels': {'class_labels': 3},
        ...         },
        ...     ],
        ... )
        >>> result_image = result['image']
        >>> result_masks = result['masks']         # (N_surviving + K, H, W)
        >>> result_bboxes = result['bboxes']       # Updated bboxes (in pascal_voc, target dims)
        >>> result_labels = result['class_labels'] # Updated labels

    """

    _targets = (Targets.IMAGE, Targets.IMAGES, Targets.MASK, Targets.MASKS, Targets.BBOXES, Targets.KEYPOINTS)
    _skip_when_vector_fields_present = True
    _adds_instances = True
    _runtime_generated_params = frozenset({"frame_ids", "instance_ids", "instance_frame_ids", "frame_id_column"})

    class InitSchema(BaseTransformInitSchema):
        min_visibility_after_paste: float
        blend_mode: Literal["hard", "gaussian"]
        blend_sigma_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, None)),
            AfterValidator(nondecreasing),
        ]
        scale_range: Annotated[
            tuple[float, float],
            AfterValidator(check_range_bounds(0, None)),
            AfterValidator(nondecreasing),
        ]
        min_paste_area: Annotated[int, Field(ge=1)]
        metadata_key: str

    def __init__(
        self,
        min_visibility_after_paste: float = 0.05,
        blend_mode: Literal["hard", "gaussian"] = "hard",
        blend_sigma_range: tuple[float, float] = (1.0, 3.0),
        scale_range: tuple[float, float] = (1.0, 1.0),
        min_paste_area: int = 1,
        metadata_key: str = "copy_paste_metadata",
        p: float = 0.5,
    ) -> None:
        super().__init__(p=p)
        self.min_visibility_after_paste = min_visibility_after_paste
        self.blend_mode = blend_mode
        self.blend_sigma_range = blend_sigma_range
        self.scale_range = scale_range
        self.min_paste_area = min_paste_area
        self.metadata_key = metadata_key

    @property
    def targets_as_params(self) -> list[str]:
        return [self.metadata_key]

    @staticmethod
    def _positive_in_any_channel(masks: np.ndarray) -> np.ndarray:
        """Reduce `(..., C)` masks to the `(...)` 0/1 uint8 map of pixels positive in any channel."""
        positive = (masks > 0).view(np.uint8)
        if positive.shape[-1] == 1:
            return positive[..., 0]
        # Torch reduces the channel axis several times faster than NumPy for a few channels.
        return tensor_to_numpy_storage(numpy_to_tensor_storage(positive).amax(dim=-1))

    @staticmethod
    def _instance_masks_to_3d(masks: np.ndarray | None) -> np.ndarray | None:
        """Reduce a stacked masks array to `(N, H, W)` so CopyAndPaste can calculate
        the visible fraction of every existing instance after applying the paste footprint.
        A multi-channel instance covers the pixels that are positive in any channel.
        """
        if masks is None:
            return None
        if not isinstance(masks, np.ndarray):
            raise TypeError("masks must be numpy array type")
        if masks.size == 0:
            return None
        if masks.ndim == 3:
            return masks
        return masks[..., 0] if masks.shape[-1] == 1 else CopyAndPaste._positive_in_any_channel(masks)

    def _compute_surviving_indices(
        self,
        masks_3d: np.ndarray | None,
        paste_union_mask: np.ndarray,
    ) -> tuple[np.ndarray | None, int | None, np.ndarray]:
        """Return surviving indices, n_instances and the partly occluded survivors from stacked masks vs paste
        visibility, or (None, None, empty) without instance masks.

        Compares each instance mask to the opaque paste footprint for visibility ratios.
        n_instances is the stacked `masks` axis length and matches keypoint row count when filtering survivors.
        Partly occluded survivors lost some pixels but not all of them.
        """
        if masks_3d is None:
            return None, None, np.empty(0, dtype=np.int64)

        n_instances = int(masks_3d.shape[0])
        visibility = fmixing.compute_instance_visibility(masks_3d, paste_union_mask)
        survives = visibility >= self.min_visibility_after_paste
        occluded = np.where(survives & (visibility > 0) & (visibility < 1))[0]
        return np.where(survives)[0], n_instances, occluded

    def _bbox_instance_id_column(self, data: dict[str, Any]) -> np.ndarray | None:
        """Return the per-row `_bbox_instance_id` integer values from `data["bboxes"]`
        when instance binding is active, otherwise return `None`.

        Drives ID-based filtering in `apply_to_bboxes` and keeps `apply_to_masks` row-aligned with the
        surviving bboxes so `Compose._repack_instances` can take its row-aligned fast path instead of the
        sparse fallback that crashes when positions and IDs disagree.
        """
        bbox_processor = cast("BboxProcessor", self.get_processor("bboxes"))
        if bbox_processor is None:
            return None
        label_fields = bbox_processor.params.label_fields or []
        if _BBOX_INSTANCE_ID not in label_fields:
            return None
        bboxes = data.get("bboxes")
        if bboxes is None:
            return np.empty((0,), dtype=np.int64)
        if not isinstance(bboxes, np.ndarray):
            raise TypeError(
                f"CopyAndPaste expects data['bboxes'] to be a numpy.ndarray when instance binding is active, "
                f"got {type(bboxes).__name__}",
            )
        if bboxes.size == 0:
            return np.empty((0,), dtype=np.int64)
        n_lf = len(label_fields)
        id_col_idx = bboxes.shape[1] - n_lf + label_fields.index(_BBOX_INSTANCE_ID)
        return bboxes[:, id_col_idx].astype(np.int64, copy=False)

    def _resolve_paste_surviving_ids(
        self,
        data: dict[str, Any],
        masks_3d: np.ndarray | None,
        surviving_indices: np.ndarray | None,
        n_instances: int | None,
    ) -> tuple[list[int] | None, int]:
        """Compute the ordered list of surviving original instance IDs and the next
        paste ID for ID-driven survival selection in CopyAndPaste.

        Returns `(paste_surviving_ids_ordered, next_paste_instance_id)` where:
        - `paste_surviving_ids_ordered` is in current bbox order, intersected with visibility-surviving
          mask positions (treated as IDs since the binding contract keeps `data["masks"]` positionally
          indexed by `_bbox_instance_id`). Empty mask rows are excluded so we never resurrect
          zero-area instances that an upstream transform happened to leave behind. Returns `None`
          when binding is not active.
        - `next_paste_instance_id` is `max(all_existing_ids) + 1` so pasted IDs cannot collide with
          existing ones (prevents the bug where positions != IDs after upstream bbox filtering).
        """
        bbox_id_col = self._bbox_instance_id_column(data)
        if bbox_id_col is None:
            keypoint_processor = self.get_processor("keypoints")
            if keypoint_processor is not None and _KP_INSTANCE_ID in (keypoint_processor.params.label_fields or []):
                # Keypoints bound to masks without bboxes: the mask rows are the instance IDs.
                survivors = [] if surviving_indices is None else surviving_indices.tolist()
                return survivors, max(survivors, default=-1) + 1
            if surviving_indices is not None and surviving_indices.size > 0:
                next_paste = int(np.max(surviving_indices)) + 1
            else:
                next_paste = 0
            return None, next_paste

        ordered = self._select_alive_ids(bbox_id_col, masks_3d, surviving_indices)

        candidates: list[int] = []
        if n_instances is not None and n_instances > 0:
            candidates.append(n_instances - 1)
        if bbox_id_col.size > 0:
            candidates.append(int(bbox_id_col.max()))
        next_paste = (max(candidates) + 1) if candidates else 0
        return ordered, next_paste

    @staticmethod
    def _select_alive_ids(
        bbox_id_col: np.ndarray,
        masks_3d: np.ndarray | None,
        surviving_indices: np.ndarray | None,
    ) -> list[int]:
        """Vectorized survivor selection: keep `_bbox_instance_id` values whose mask row is both
        non-empty and visible after paste, preserving current bbox order.

        Filters `bbox_id_col` (per-row `_bbox_instance_id`) to the IDs that point at a non-empty mask row
        in `masks_3d` AND lie in `surviving_indices` (the visibility-survivor set from
        `_compute_surviving_indices`). Guards against upstream transforms (e.g. Crop without explicit
        `min_area`) leaving zero-area mask rows behind, since `compute_instance_visibility` returns 1.0
        for empty masks and would otherwise resurrect dead instances.
        """
        if masks_3d is None or bbox_id_col.size == 0:
            return bbox_id_col.astype(int).tolist()
        n_rows = masks_3d.shape[0]
        in_range = (bbox_id_col >= 0) & (bbox_id_col < n_rows)
        alive = in_range.copy()
        valid_ids = bbox_id_col[in_range]
        nonempty_mask = np.any(masks_3d > 0, axis=(1, 2))
        alive[in_range] &= nonempty_mask[valid_ids]
        if surviving_indices is not None:
            visibility_mask = np.zeros(n_rows, dtype=bool)
            if surviving_indices.size > 0:
                visibility_mask[surviving_indices.astype(np.int64)] = True
            alive[in_range] &= visibility_mask[valid_ids]
        return bbox_id_col[alive].astype(int).tolist()

    # ------------------------------------------------------------------
    # Donor-side / target-side coord_format <-> pixel conversion helpers.
    # The user passes donor `bbox` / `keypoints` in the same coord_format declared in
    # BboxParams / KeypointParams (today's contract). The transform converts them into
    # donor pixel coords for the geometric remap, then back to the pipeline coord_format
    # on target dims before handing to _prepare_pasted_bboxes / _prepare_pasted_keypoints.
    # ------------------------------------------------------------------

    @staticmethod
    def _donor_bbox_to_pascal_px(
        item: dict[str, Any],
        bbox_processor: BboxProcessor | None,
        donor_shape: tuple[int, int],
    ) -> np.ndarray | None:
        """Convert one user-provided donor bbox into pascal_voc pixel coordinates on donor dims,
        round-tripping through the albumentations normalized representation.

        Returns a 1D array (4 cols for HBB, 5 cols for OBB) preserving the angle column for OBB.
        Returns None when the item has no bbox or no bbox processor is wired in.
        """
        if bbox_processor is None or "bbox" not in item:
            return None
        coord_format = bbox_processor.params.coord_format
        bbox_type = bbox_processor.params.bbox_type
        bbox_2d = np.asarray(item["bbox"], dtype=np.float32).reshape(1, -1)
        if coord_format == "albumentations":
            alb = bbox_2d
        else:
            alb = convert_bboxes_to_albumentations(
                bbox_2d,
                coord_format,
                donor_shape,
                bbox_type,
                check_validity=False,
            )
        pascal_px = convert_bboxes_from_albumentations(
            alb,
            "pascal_voc",
            donor_shape,
            bbox_type,
            check_validity=False,
        )
        return pascal_px.reshape(-1)

    @staticmethod
    def _donor_keypoints_to_pixels(
        item: dict[str, Any],
        kp_processor: KeypointsProcessor | None,
    ) -> np.ndarray | None:
        """Convert one user-provided donor keypoint array into the internal albumentations layout
        with donor pixel positions in cols 0/1 and z/angle/scale preserved.

        Returns an (N, 5+) array with pixel x in column 0, pixel y in column 1, plus z/angle/scale
        and any extras preserved. Coordinate values are donor pixel positions (the alb keypoint
        format is *not* normalized). Returns None when the item has no keypoints.
        """
        if kp_processor is None or "keypoints" not in item:
            return None
        raw = np.asarray(item["keypoints"], dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[np.newaxis]
        if raw.size == 0:
            return None
        coord_format = kp_processor.params.coord_format
        angle_in_degrees = kp_processor.params.angle_in_degrees
        # Shape arg only matters for check_validity (which we skip), so any (h, w) works.
        return convert_keypoints_to_albumentations(
            raw,
            coord_format,
            (1, 1),
            check_validity=False,
            angle_in_degrees=angle_in_degrees,
        )

    @staticmethod
    def _target_pascal_px_to_coord_format(
        pascal_px: np.ndarray,
        target_shape: tuple[int, int],
        bbox_processor: BboxProcessor,
    ) -> np.ndarray:
        """Convert one bbox in pascal_voc pixel coords on target dims back to the pipeline
        coord_format declared in BboxParams, returning a 1D array.
        """
        bbox_type = bbox_processor.params.bbox_type
        coord_format = bbox_processor.params.coord_format
        bbox_2d = pascal_px.reshape(1, -1)
        alb = convert_bboxes_to_albumentations(
            bbox_2d,
            "pascal_voc",
            target_shape,
            bbox_type,
            check_validity=False,
        )
        if coord_format == "albumentations":
            return alb.reshape(-1)
        return convert_bboxes_from_albumentations(
            alb,
            coord_format,
            target_shape,
            bbox_type,
            check_validity=False,
        ).reshape(-1)

    @staticmethod
    def _target_alb_keypoints_to_coord_format(
        alb_kps: np.ndarray,
        kp_processor: KeypointsProcessor,
    ) -> np.ndarray:
        """Convert (N, 5+) albumentations-format keypoints (with target-pixel x,y in cols 0,1) back to
        the pipeline coord_format. Returns an (N, 2+) array.
        """
        coord_format = kp_processor.params.coord_format
        angle_in_degrees = kp_processor.params.angle_in_degrees
        return convert_keypoints_from_albumentations(
            alb_kps,
            coord_format,
            (1, 1),
            check_validity=False,
            angle_in_degrees=angle_in_degrees,
        )

    # ------------------------------------------------------------------
    # Per-donor geometry helpers: tight crop -> fit-to-target shrink + jitter -> random placement -> stamp.
    # All work in pixel coords; coord_format <-> pixel translation is handled by the helpers above.
    # ------------------------------------------------------------------

    @staticmethod
    def _split_donor_mask(
        item: dict[str, Any],
        instance_channels: set[int] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Split a donor `mask` into its (H, W) 0/1 footprint and the (H, W, C) values to carry into `masks`.

        Values are None for one-channel masks, which paste the footprint itself, and without a `masks` target.
        """
        mask = item.get("mask")
        if mask is None:
            return None, None
        mask = np.atleast_3d(mask)
        footprint = CopyAndPaste._positive_in_any_channel(mask)
        return footprint, mask if instance_channels is not None and mask.shape[-1] > 1 else None

    @staticmethod
    def _resolve_crop_bounds(
        footprint: np.ndarray | None,
        bbox_px: np.ndarray | None,
        kp_alb: np.ndarray | None,
        donor_shape: tuple[int, int],
    ) -> tuple[int, int, int, int] | None:
        """Resolve (y0, y1, x0, x1) tight crop bounds in donor pixel coords from footprint / bbox /
        keypoints, returning None when there is no usable footprint.

        Mask path takes the mask tight bbox; bbox-only path uses floor/ceil of the user bbox rect.
        Keypoints (when present) expand the bounds so every keypoint stays inside the crop.
        Returns None when the donor has neither mask nor bbox or when the resulting crop is empty.
        """
        height, width = donor_shape
        bounds: tuple[int, int, int, int] | None = None

        x, y, mask_width, mask_height = (0, 0, 0, 0) if footprint is None else cv2.boundingRect(footprint)
        if mask_width:
            bounds = (y, y + mask_height, x, x + mask_width)
        elif bbox_px is not None:
            x0_f, y0_f, x1_f, y1_f = (float(v) for v in bbox_px[:4])
            bounds = (
                max(0, int(np.floor(y0_f))),
                min(height, int(np.ceil(y1_f))),
                max(0, int(np.floor(x0_f))),
                min(width, int(np.ceil(x1_f))),
            )

        if bounds is None:
            return None

        if kp_alb is not None and kp_alb.size > 0:
            xs = kp_alb[:, 0]
            ys = kp_alb[:, 1]
            bounds = (
                min(bounds[0], int(np.floor(ys.min()))),
                max(bounds[1], int(np.ceil(ys.max())) + 1),
                min(bounds[2], int(np.floor(xs.min()))),
                max(bounds[3], int(np.ceil(xs.max())) + 1),
            )

        y0, y1, x0, x1 = bounds
        y0 = max(0, y0)
        x0 = max(0, x0)
        y1 = min(height, y1)
        x1 = min(width, x1)
        if y1 <= y0 or x1 <= x0:
            return None
        return y0, y1, x0, x1

    @staticmethod
    def _tight_crop(
        item: dict[str, Any],
        footprint: np.ndarray | None,
        instance_values: np.ndarray | None,
        bounds: tuple[int, int, int, int],
        bbox_px: np.ndarray | None,
        kp_alb: np.ndarray | None,
    ) -> dict[str, Any]:
        """Slice donor arrays to the resolved bounds and translate bbox/keypoints into crop-local
        pixels, synthesizing a footprint mask when the donor is bbox-only.

        For bbox-only donors (`footprint` is None) the helper synthesizes an all-ones uint8 mask covering
        the crop so the downstream paste pipeline has a single uniform "footprint" representation.
        """
        y0, y1, x0, x1 = bounds
        crop_h, crop_w = y1 - y0, x1 - x0

        image = item["image"][y0:y1, x0:x1]
        mask = np.ones((crop_h, crop_w), dtype=np.uint8) if footprint is None else footprint[y0:y1, x0:x1]
        instance_mask = None if instance_values is None else instance_values[y0:y1, x0:x1]
        semantic_mask = item["semantic_mask"][y0:y1, x0:x1] if item.get("semantic_mask") is not None else None

        local_bbox = None if bbox_px is None else bbox_px.copy()
        if local_bbox is not None:
            local_bbox[0] -= x0
            local_bbox[1] -= y0
            local_bbox[2] -= x0
            local_bbox[3] -= y0

        local_kp = None if kp_alb is None or kp_alb.size == 0 else kp_alb.copy()
        if local_kp is not None:
            local_kp[:, 0] -= x0
            local_kp[:, 1] -= y0

        return {
            "image": image,
            "mask": mask,
            "instance_mask": instance_mask,
            "semantic_mask": semantic_mask,
            "bbox_px": local_bbox,
            "kp_alb": local_kp,
        }

    @staticmethod
    def _fit_and_jitter_scale(
        crop_h: int,
        crop_w: int,
        target_shape: tuple[int, int],
        scale_jitter: float,
    ) -> float:
        """Compute the per-donor scale combining the shrink-to-fit cap with a uniform `scale_range`
        jitter, capped so the scaled donor still fits inside the target image.

        `s_fit = min(1, target_h/crop_h, target_w/crop_w)` ensures the scaled crop fits inside the
        target without upscaling. The final scale is `min(s_fit, s_fit * scale_jitter)` so users
        opting into `scale_range > 1.0` cannot upscale beyond what fits.
        """
        height, width = target_shape
        s_fit = min(1.0, height / max(crop_h, 1), width / max(crop_w, 1))
        return min(s_fit, s_fit * scale_jitter)

    @staticmethod
    def _resize_cropped(cropped: dict[str, Any], scale: float) -> dict[str, Any]:
        """Resize the cropped donor data by `scale`: INTER_AREA for the image, INTER_NEAREST for masks,
        and bbox / keypoint pixel coords multiplied by the same factor.

        Bbox / keypoint pixel coords are multiplied by the same factor. When `scale == 1.0` the
        arrays are returned as-is to skip the resize round trip.
        """
        image = cropped["image"]
        mask = cropped["mask"]
        crop_h, crop_w = mask.shape[:2]

        scaled_instance = cropped["instance_mask"]
        scaled_semantic = cropped["semantic_mask"]
        if abs(scale - 1.0) < 1e-6:
            new_h, new_w = crop_h, crop_w
            scaled_image = image
            scaled_mask = mask
        else:
            new_h = max(1, round(crop_h * scale))
            new_w = max(1, round(crop_w * scale))
            scaled_image = fgeometric.resize(image, (new_h, new_w), cv2.INTER_AREA)
            scaled_mask = fgeometric.resize(mask, (new_h, new_w), cv2.INTER_NEAREST)
            if scaled_instance is not None:
                scaled_instance = fgeometric.resize(scaled_instance, (new_h, new_w), cv2.INTER_NEAREST)
            if scaled_semantic is not None:
                scaled_semantic = fgeometric.resize(scaled_semantic, (new_h, new_w), cv2.INTER_NEAREST)

        local_bbox = cropped["bbox_px"]
        if local_bbox is not None:
            local_bbox = local_bbox.copy()
            local_bbox[:4] = local_bbox[:4] * scale

        local_kp = cropped["kp_alb"]
        if local_kp is not None:
            local_kp = local_kp.copy()
            local_kp[:, :2] = local_kp[:, :2] * scale

        return {
            "image": scaled_image,
            "mask": scaled_mask,
            "instance_mask": scaled_instance,
            "semantic_mask": scaled_semantic,
            "bbox_px": local_bbox,
            "kp_alb": local_kp,
            "shape": (new_h, new_w),
        }

    def _sample_placement(
        self,
        scaled_h: int,
        scaled_w: int,
        target_shape: tuple[int, int],
        sampling: SamplingContext,
    ) -> tuple[int, int]:
        """Sample a top-left (y0, x0) for the scaled donor uniformly inside the target image,
        relying on the shrink-to-fit cap to guarantee non-negative placement bounds.

        Bounds are inclusive and guaranteed non-negative thanks to the shrink-to-fit cap in
        `_fit_and_jitter_scale`.
        """
        height, width = target_shape
        y0 = sampling.py_random.randint(0, max(0, height - scaled_h))
        x0 = sampling.py_random.randint(0, max(0, width - scaled_w))
        return y0, x0

    @staticmethod
    def _stamp(
        scaled: dict[str, Any],
        y0: int,
        x0: int,
        target_shape: tuple[int, int],
        composite_image: np.ndarray,
        semantic_canvas: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Stamp the scaled donor onto the target-shaped canvases (image + optional semantic mask)
        and shift the donor bbox / keypoints into target pixel coordinates.

        Returns `(stamped_mask, instance_mask, bbox_target_px, kp_target_alb)` where `stamped_mask` is the
        target-shaped binary footprint (uint8) and `instance_mask` holds the carried donor channel values
        inside it (None when the footprint is the instance mask). `bbox_target_px` is in pascal_voc pixel coords on
        target dims (None if no donor bbox, or none of it is inside the image). `kp_target_alb` keeps the (N, 5+)
        albumentations layout with target-pixel x,y in cols 0,1 (None if no donor keypoints).
        """
        h_s, w_s = scaled["shape"]
        stamped_mask = np.zeros(target_shape, dtype=np.uint8)
        local_bool = scaled["mask"] > 0
        stamped_mask[y0 : y0 + h_s, x0 : x0 + w_s] = local_bool
        fmixing.copy_and_paste_blend(composite_image, scaled["image"], local_bool, (y0, x0), inplace=True)

        instance_mask = None
        if (values := scaled["instance_mask"]) is not None:
            instance_mask = np.zeros((*target_shape, values.shape[-1]), values.dtype)
            fmixing.copy_and_paste_blend(instance_mask, values, local_bool, (y0, x0), inplace=True)

        if semantic_canvas is not None and scaled["semantic_mask"] is not None:
            fmixing.copy_and_paste_blend(
                semantic_canvas,
                scaled["semantic_mask"],
                local_bool,
                (y0, x0),
                inplace=True,
            )

        bbox_target_px = None
        if scaled["bbox_px"] is not None:
            bbox_target_px = scaled["bbox_px"].copy()
            bbox_target_px[0] += x0
            bbox_target_px[1] += y0
            bbox_target_px[2] += x0
            bbox_target_px[3] += y0
            # Resize rounds the donor size, and a donor bbox can be larger than its mask crop.
            # Ufuncs, not np.clip: its overhead is measurable at this per-donor size.
            height, width = target_shape
            corners = bbox_target_px[:4]
            np.minimum(np.maximum(corners, 0, out=corners), (width, height, width, height), out=corners)
            # A donor bbox away from its mask can end up fully outside; the box then comes from the pasted mask.
            if corners[2] <= corners[0] or corners[3] <= corners[1]:
                bbox_target_px = None

        kp_target_alb = None
        if scaled["kp_alb"] is not None:
            kp_target_alb = scaled["kp_alb"].copy()
            kp_target_alb[:, 0] += x0
            kp_target_alb[:, 1] += y0
            # The same rounding can push a keypoint on the donor edge past the last pixel.
            positions = kp_target_alb[:, :2]
            limits = (target_shape[1] - 0.5, target_shape[0] - 0.5)
            np.minimum(np.maximum(positions, -0.5, out=positions), limits, out=positions)

        return stamped_mask, instance_mask, bbox_target_px, kp_target_alb

    @classmethod
    def _derive_bbox_from_mask(cls, mask: np.ndarray, bbox_processor: BboxProcessor) -> np.ndarray:
        """Derive a tight HBB from a binary mask in BboxParams.coord_format via internal Pascal VOC pixels; OBB appends
        angle zero.
        """
        height, width = mask.shape[:2]
        # An empty mask gives the zero rectangle.
        x, y, box_width, box_height = cv2.boundingRect((mask > 0).view(np.uint8))
        pascal_px = np.array([[x, y, x + box_width, y + box_height]], dtype=np.float32)

        if bbox_processor.params.bbox_type == "obb":
            pascal_px = np.column_stack([pascal_px, np.zeros(1, dtype=np.float32)])

        return cls._target_pascal_px_to_coord_format(pascal_px.reshape(-1), (height, width), bbox_processor)

    @staticmethod
    def _keypoint_label_values_for_item(val: Any, num_keypoints: int) -> list[Any]:
        if isinstance(val, np.ndarray):
            return np.asarray(val).reshape(-1).tolist()
        if isinstance(val, list):
            return val
        return [val] * num_keypoints

    def _donor_label_defect(
        self,
        item: Any,
        data: dict[str, Any],
        bbox_processor: BboxProcessor | None,
        kp_processor: KeypointsProcessor | None,
    ) -> str | None:
        """Say why a donor's labels cannot be pasted, or return None."""
        if not isinstance(item, dict):
            return None  # `_accepts_donor` drops it
        if "bboxes" in data and bbox_processor is not None:
            labels = item.get("bbox_labels") or {}
            names = [
                field.removeprefix("_ibl_bbox_")
                for field in bbox_processor.params.label_fields or []
                if field != _BBOX_INSTANCE_ID
            ]
            missing = [name for name in names if name not in labels]
            if missing:
                return f"missing bbox label fields {missing}"
        if "keypoints" in data and np.size(item.get("keypoints", ())) and kp_processor is not None:
            labels = item.get("keypoint_labels") or {}
            names = [
                field.removeprefix("_ibl_kp_")
                for field in kp_processor.params.label_fields or []
                if field != _KP_INSTANCE_ID
            ]
            num_keypoints = len(np.atleast_2d(item["keypoints"]))
            unusable = [
                name
                for name in names
                if name not in labels
                or len(self._keypoint_label_values_for_item(labels[name], num_keypoints)) != num_keypoints
            ]
            if unusable:
                return f"keypoint label fields {unusable} need one value per keypoint"
        return None

    def _skip_unlabelled_donors(
        self,
        items: list[Any],
        data: dict[str, Any],
        bbox_processor: BboxProcessor | None,
        kp_processor: KeypointsProcessor | None,
    ) -> list[Any]:
        usable = []
        for item in items:
            defect = self._donor_label_defect(item, data, bbox_processor, kp_processor)
            if defect is None:
                usable.append(item)
            else:
                warnings.warn(f"CopyAndPaste skipped a donor: {defect}.", UserWarning, stacklevel=4)
        return usable

    def _prepare_pasted_bboxes(
        self,
        items: list[dict[str, Any]],
        pasted_masks: np.ndarray,
        target_image: np.ndarray,
        instance_ids: list[int],
    ) -> np.ndarray | None:
        """Build a preprocessed bounding-box array from all pasted object items, encoding extra
        label fields through the bbox processor.

        Label values are read from `bbox_labels` in each item — a dict mapping
        label field name to the scalar value for that object, e.g.
        `{"class_id": 3, "is_crowd": 0}`. With instance binding, internal `_ibl_bbox_*` fields
        map to user keys; `_bbox_instance_id` is taken from `instance_ids`.
        """
        bbox_processor = cast("BboxProcessor", self.get_processor("bboxes"))
        label_fields = (bbox_processor.params.label_fields or []) if bbox_processor else []

        all_bboxes: list[np.ndarray] = []
        all_labels: dict[str, list[Any]] = {field: [] for field in label_fields}

        for idx, item in enumerate(items):
            bbox = (
                np.asarray(item["bbox"], dtype=np.float32).ravel()
                if "bbox" in item
                else self._derive_bbox_from_mask(pasted_masks[idx], bbox_processor)
            )
            all_bboxes.append(bbox)

            item_labels: dict[str, Any] = item.get("bbox_labels", {})
            for field in label_fields:
                if field == _BBOX_INSTANCE_ID:
                    all_labels[field].append(instance_ids[idx])
                else:
                    all_labels[field].append(item_labels[field.removeprefix("_ibl_bbox_")])

        donor_item: dict[str, Any] = {
            "image": target_image,
            "bboxes": np.array(all_bboxes, dtype=np.float32),
        }
        for field in label_fields:
            donor_item[field] = all_labels[field]

        return fmixing.preprocess_copy_paste_annotations(donor_item, bbox_processor, "bboxes")

    def _collect_labels_for_one_pasted_keypoint_item(
        self,
        item_idx: int,
        item: dict[str, Any],
        kp_label_fields: Sequence[str],
        instance_ids: list[int],
        num_keypoints: int,
        all_labels: dict[str, list[Any]],
    ) -> None:
        item_labels: dict[str, Any] = item.get("keypoint_labels", {})
        for field in kp_label_fields:
            if field == _KP_INSTANCE_ID:
                all_labels[field].extend([instance_ids[item_idx]] * num_keypoints)
            else:
                value = item_labels[field.removeprefix("_ibl_kp_")]
                all_labels[field].extend(self._keypoint_label_values_for_item(value, num_keypoints))

    def _prepare_pasted_keypoints(
        self,
        items: list[dict[str, Any]],
        target_image: np.ndarray,
        instance_ids: list[int],
    ) -> np.ndarray | None:
        """Build a preprocessed keypoints array from all pasted object items, encoding label
        fields through the keypoint processor.

        Label values are read from `keypoint_labels` in each item — a dict mapping
        label field name to scalar or list of values for that object, e.g.
        `{"joint_name": "left_eye"}` or `{"visibility": [2, 2]}`. With instance binding,
        `_kp_instance_id` is replicated per keypoint row from `instance_ids`.
        """
        keypoint_processor = cast("KeypointsProcessor", self.get_processor("keypoints"))
        kp_label_fields = (keypoint_processor.params.label_fields or []) if keypoint_processor else []

        all_kps: list[np.ndarray] = []
        all_labels: dict[str, list[Any]] = {field: [] for field in kp_label_fields}

        for item_idx, item in enumerate(items):
            if not np.size(item.get("keypoints", ())):
                continue
            raw = np.asarray(item["keypoints"], dtype=np.float32)
            if raw.ndim == 1:
                raw = raw[np.newaxis]
            num_keypoints = raw.shape[0]
            all_kps.append(raw)
            self._collect_labels_for_one_pasted_keypoint_item(
                item_idx,
                item,
                kp_label_fields,
                instance_ids,
                num_keypoints,
                all_labels,
            )

        if not all_kps:
            return None

        concatenated_keypoints = np.concatenate(all_kps, axis=0)

        donor_item: dict[str, Any] = {
            "image": target_image,
            "keypoints": concatenated_keypoints,
        }
        for field in kp_label_fields:
            donor_item[field] = all_labels[field]

        return fmixing.preprocess_copy_paste_annotations(donor_item, keypoint_processor, "keypoints")

    # Sentinel for `_process_one_donor` to signal "donor lacked a usable footprint" without
    # conflating it with the silent-drop None return.
    _NO_FOOTPRINT: ClassVar[object] = object()

    @staticmethod
    def _accepts_donor(item: Any, instance_channels: set[int] | None) -> bool:
        """False drops a malformed donor, or one whose multi-channel `mask` the `masks` targets cannot take.

        Runs before any resize: OpenCV cannot resize the widest donor masks, and a skipped donor must not raise.
        """
        if not isinstance(item, dict) or "image" not in item:
            return False
        mask = item.get("mask")
        channels = 1 if mask is None or mask.ndim == 2 else mask.shape[-1]
        if channels == 1 or not instance_channels or instance_channels == {channels}:
            return True
        warnings.warn(
            f"CopyAndPaste skipped a donor whose `mask` has {channels} channels, "
            f"`masks` targets have {sorted(instance_channels)}.",
            UserWarning,
            stacklevel=5,
        )
        return False

    @staticmethod
    def _prepare_semantic_canvas(
        scaled: dict[str, Any],
        target_shape: tuple[int, int],
        semantic_canvas_holder: list[np.ndarray | None],
        mask_channels: set[int],
    ) -> bool:
        """Allocate or widen the semantic canvas for one donor; False skips a donor the mask targets cannot take."""
        semantic_mask = scaled["semantic_mask"]
        if semantic_mask is None or not mask_channels:  # only mask targets take donor class ids
            return True
        # Donor semantic masks may arrive as (H, W); the canvas always carries a channel axis.
        if semantic_mask.ndim == 2:
            scaled["semantic_mask"] = semantic_mask = semantic_mask[..., np.newaxis]
        channels = semantic_mask.shape[-1]
        if channels != 1 and mask_channels != {channels}:
            warnings.warn(
                f"CopyAndPaste skipped a donor whose `semantic_mask` has {channels} channels, "
                f"mask targets have {sorted(mask_channels)}.",
                UserWarning,
                stacklevel=5,
            )
            return False
        canvas = semantic_canvas_holder[0]
        if canvas is None:
            semantic_canvas_holder[0] = np.zeros((*target_shape, channels), semantic_mask.dtype)
        elif channels > canvas.shape[-1]:
            # One-channel donors stamped earlier apply to every channel of this one.
            semantic_canvas_holder[0] = np.repeat(canvas, channels, axis=-1)
        return True

    def _process_one_donor(
        self,
        item: dict[str, Any],
        target_shape: tuple[int, int],
        composite_image: np.ndarray,
        semantic_canvas_holder: list[np.ndarray | None],
        mask_channels: set[int],
        instance_channels: set[int] | None,
        bbox_processor: BboxProcessor | None,
        kp_processor: KeypointsProcessor | None,
        scale_jitter: float,
        sampling: SamplingContext,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None] | object | None:
        """Run the per-donor pipeline (convert, crop, scale, place, stamp, back-convert) returning
        the stamped item + mask, `_NO_FOOTPRINT` sentinel, or None on drop.

        Returns the stamped item + binary footprint + carried instance mask values on success, the
        `_NO_FOOTPRINT` sentinel when the donor has neither a usable mask nor a bbox (caller counts it for
        the UserWarning), or `None` when the donor is dropped (incompatible channels, below `min_paste_area`, etc.).
        """
        if not self._accepts_donor(item, instance_channels):
            return None

        donor_image = item["image"]
        donor_shape = (donor_image.shape[0], donor_image.shape[1])

        footprint, instance_values = self._split_donor_mask(item, instance_channels)
        has_mask = footprint is not None and footprint.any()
        has_bbox = "bbox" in item and bbox_processor is not None
        if not has_mask and not has_bbox:
            return self._NO_FOOTPRINT

        bbox_px = self._donor_bbox_to_pascal_px(item, bbox_processor, donor_shape) if has_bbox else None
        kp_alb = self._donor_keypoints_to_pixels(item, kp_processor)

        bounds = self._resolve_crop_bounds(footprint, bbox_px, kp_alb, donor_shape)
        if bounds is None:
            return self._NO_FOOTPRINT

        cropped = self._tight_crop(item, footprint, instance_values, bounds, bbox_px, kp_alb)
        crop_h, crop_w = cropped["mask"].shape[:2]
        scale = self._fit_and_jitter_scale(crop_h, crop_w, target_shape, scale_jitter)
        scaled = self._resize_cropped(cropped, scale)

        h_s, w_s = scaled["shape"]
        if h_s * w_s < self.min_paste_area or not self._prepare_semantic_canvas(
            scaled,
            target_shape,
            semantic_canvas_holder,
            mask_channels,
        ):
            return None

        y0, x0 = self._sample_placement(h_s, w_s, target_shape, sampling)

        stamped_mask, instance_mask, bbox_target_px, kp_target_alb = self._stamp(
            scaled,
            y0,
            x0,
            target_shape,
            composite_image,
            semantic_canvas_holder[0],
        )
        if not np.any(stamped_mask > 0):
            return None
        # An empty instance binding has no channel count yet: the first pasted multi-channel donor sets it.
        if instance_mask is not None:
            cast("set[int]", instance_channels).add(instance_mask.shape[-1])

        stamped_item = self._build_stamped_item(
            item,
            bbox_target_px,
            kp_target_alb,
            target_shape,
            bbox_processor,
            kp_processor,
        )
        stamped_item["window"] = slice(y0, y0 + h_s), slice(x0, x0 + w_s)
        return stamped_item, stamped_mask, instance_mask

    def _build_stamped_item(
        self,
        item: dict[str, Any],
        bbox_target_px: np.ndarray | None,
        kp_target_alb: np.ndarray | None,
        target_shape: tuple[int, int],
        bbox_processor: BboxProcessor | None,
        kp_processor: KeypointsProcessor | None,
    ) -> dict[str, Any]:
        """Assemble the per-donor output dict, converting bbox / keypoints back to the pipeline
        coord_format on target dims while forwarding labels unchanged.
        """
        stamped: dict[str, Any] = {}
        if bbox_target_px is not None and bbox_processor is not None:
            stamped["bbox"] = self._target_pascal_px_to_coord_format(bbox_target_px, target_shape, bbox_processor)
        if "bbox_labels" in item:
            stamped["bbox_labels"] = item["bbox_labels"]
        if kp_target_alb is not None and kp_target_alb.size > 0 and kp_processor is not None:
            stamped["keypoints"] = self._target_alb_keypoints_to_coord_format(kp_target_alb, kp_processor)
        if "keypoint_labels" in item:
            stamped["keypoint_labels"] = item["keypoint_labels"]
        return stamped

    def _gather_valid_copy_paste_items(
        self,
        data: dict[str, Any],
        target_shape: tuple[int, int],
        scale_jitter: float,
        sampling: SamplingContext,
        image_channels: set[int],
        aliases: Mapping[str, str],
    ) -> (
        tuple[
            list[dict[str, Any]], list[np.ndarray], list[np.ndarray | None], list[bool], np.ndarray, np.ndarray | None
        ]
        | None
    ):
        """Iterate donors through `_process_one_donor` to collect stamped items and masks, and
        emit the no-footprint UserWarning if any donors lacked both mask and bbox.

        Returns `(stamped_items, footprints, instance_values, labelled, composite_image, semantic_canvas)` or
        `None` when no usable donor produced a stamp. `labelled` marks the donors with a `semantic_mask`;
        `semantic_canvas` is None when no donor provided one.
        """
        metadata = data.get(self.metadata_key)
        if not isinstance(metadata, list) or not metadata:
            return None

        bbox_processor = cast("BboxProcessor | None", self.get_processor("bboxes"))
        kp_processor = cast("KeypointsProcessor | None", self.get_processor("keypoints"))

        composite_image = data["image"].copy()
        # Wrapped in a 1-element list so `_process_one_donor` can lazily allocate it on first use
        # without forcing a separate plumbing path.
        semantic_canvas_holder: list[np.ndarray | None] = [None]
        mask_channels = {
            1 if value.ndim == 2 else value.shape[-1]
            for name, value in data.items()
            if value is not None and aliases.get(name, name) == "mask"
        }
        instance_stacks = [
            value for name, value in data.items() if value is not None and aliases.get(name, name) == "masks"
        ]
        # None without a `masks` target. The zero-size placeholder of an empty instance binding constrains nothing.
        instance_channels = (
            {1 if value.ndim == 3 else value.shape[-1] for value in instance_stacks if value.shape[1:3] != (0, 0)}
            if instance_stacks
            else None
        )
        stamped_items: list[dict[str, Any]] = []
        footprints: list[np.ndarray] = []
        instance_values: list[np.ndarray | None] = []
        labelled: list[bool] = []
        dropped_no_footprint = 0

        donors = fmixing.donors_fitting_channels(metadata, image_channels, "CopyAndPaste")
        for item in self._skip_unlabelled_donors(donors, data, bbox_processor, kp_processor):
            outcome = self._process_one_donor(
                item,
                target_shape,
                composite_image,
                semantic_canvas_holder,
                mask_channels,
                instance_channels,
                bbox_processor,
                kp_processor,
                scale_jitter,
                sampling,
            )
            if outcome is None:
                continue
            if outcome is self._NO_FOOTPRINT:
                dropped_no_footprint += 1
                continue
            stamped_item, stamped_mask, instance_mask = cast(
                "tuple[dict[str, Any], np.ndarray, np.ndarray | None]",
                outcome,
            )
            stamped_items.append(stamped_item)
            footprints.append(stamped_mask)
            instance_values.append(instance_mask)
            labelled.append(item.get("semantic_mask") is not None)

        if dropped_no_footprint > 0:
            warnings.warn(
                f"CopyAndPaste dropped {dropped_no_footprint} donor item(s) with neither a usable "
                "`mask` (non-empty) nor a usable `bbox` (requires `bbox_params` on the pipeline). "
                "Each donor must provide at least one to define the paste footprint.",
                UserWarning,
                stacklevel=3,
            )

        if not stamped_items:
            return None
        return stamped_items, footprints, instance_values, labelled, composite_image, semantic_canvas_holder[0]

    @staticmethod
    def _stack_instance_masks(footprints: np.ndarray, instance_values: list[np.ndarray | None]) -> np.ndarray:
        """Stack pasted instances as (K, H, W, C). Without carried values C is 1 and the array views `footprints`."""
        channels = next((values.shape[-1] for values in instance_values if values is not None), None)
        if channels is None:
            return footprints[..., np.newaxis]
        shape = (*footprints.shape[1:], channels)
        return np.stack(
            [
                np.broadcast_to(footprint[..., np.newaxis], shape) if values is None else values
                for footprint, values in zip(footprints, instance_values, strict=True)
            ],
        )

    def _occlude_earlier_donors(
        self,
        items: list[dict[str, Any]],
        footprints: np.ndarray,
        instance_values: list[np.ndarray | None],
    ) -> tuple[list[dict[str, Any]], np.ndarray, list[np.ndarray | None]]:
        """Treat each donor like an existing instance under the donors pasted after it: cut its mask, refit its box to
        what stays visible, and drop it with its labels and keypoints below `min_visibility_after_paste`.
        """
        bbox_processor = cast("BboxProcessor | None", self.get_processor("bboxes"))
        windows = [item["window"] for item in items]
        kept, hidden_by_index = fmixing.compute_hidden_by_later_donors(
            footprints,
            windows,
            self.min_visibility_after_paste,
        )
        for index, (hidden, visible) in hidden_by_index.items():
            footprint, item, window = footprints[index], items[index], windows[index]
            if visible:
                item.pop("bbox", None)  # `_prepare_pasted_bboxes` derives it from the cut footprint
            elif "bbox" not in item and bbox_processor is not None:
                item["bbox"] = self._derive_bbox_from_mask(footprint, bbox_processor)  # nothing visible: keep the box
            inside = footprint[window]
            cv2.bitwise_xor(inside, hidden, dst=inside)  # numpy's `^=` is 10x slower on uint8
            if (values := instance_values[index]) is not None:
                values[window][hidden > 0] = 0
        if len(kept) == len(items):
            return items, footprints, instance_values
        return [items[index] for index in kept], footprints[kept], [instance_values[index] for index in kept]

    @staticmethod
    def _offset_instance_ids(
        rows: np.ndarray | None,
        label_fields: Sequence[str],
        id_field: str,
        offset: int,
    ) -> np.ndarray | None:
        """Number the pasted instances after the image's own: donor rows are encoded with donor positions as IDs."""
        if rows is None or id_field not in label_fields:
            return rows
        result = rows.copy()
        result[:, result.shape[1] - len(label_fields) + label_fields.index(id_field)] += offset
        return result

    def _annotation_params(
        self,
        data: dict[str, Any],
        paste_union_mask: np.ndarray,
        donor_count: int,
        donor_bboxes: np.ndarray | None,
        donor_keypoints: np.ndarray | None,
    ) -> dict[str, Any]:
        """Decide what pasting does to the annotations of one image."""
        masks_3d = self._instance_masks_to_3d(data.get("masks"))
        surviving_indices, paste_primary_instance_count, occluded_ids = self._compute_surviving_indices(
            masks_3d,
            paste_union_mask,
        )
        occluded_bboxes = np.empty((0, 4), dtype=np.float32)
        if "bboxes" in data and occluded_ids.size:
            occluded_bboxes = fmixing.compute_visible_bboxes(
                cast("np.ndarray", masks_3d),
                paste_union_mask,
                occluded_ids,
            )

        paste_surviving_ids_ordered, next_paste_instance_id = self._resolve_paste_surviving_ids(
            data,
            masks_3d,
            surviving_indices,
            paste_primary_instance_count,
        )
        pasted_bboxes = None
        if "bboxes" in data and donor_bboxes is not None:
            bbox_fields = cast("BboxProcessor", self.get_processor("bboxes")).params.label_fields or []
            pasted_bboxes = self._offset_instance_ids(
                donor_bboxes, bbox_fields, _BBOX_INSTANCE_ID, next_paste_instance_id
            )
        pasted_keypoints = None
        if "keypoints" in data and donor_keypoints is not None:
            keypoint_fields = cast("KeypointsProcessor", self.get_processor("keypoints")).params.label_fields or []
            pasted_keypoints = self._offset_instance_ids(
                donor_keypoints, keypoint_fields, _KP_INSTANCE_ID, next_paste_instance_id
            )
        return {
            "paste_surviving_indices": surviving_indices,
            "paste_surviving_ids_ordered": paste_surviving_ids_ordered,
            "paste_primary_instance_count": paste_primary_instance_count,
            "paste_occluded_ids": occluded_ids,
            "paste_occluded_bboxes": occluded_bboxes,
            "paste_bboxes": pasted_bboxes,
            "paste_keypoints": pasted_keypoints,
            "paste_instance_ids": [next_paste_instance_id + k for k in range(donor_count)],
        }

    def _frame_annotation_params(
        self,
        bound: BoundFrames,
        data: dict[str, Any],
        paste_union_mask: np.ndarray,
        donor_count: int,
        donor_bboxes: np.ndarray | None,
        donor_keypoints: np.ndarray | None,
    ) -> list[dict[str, Any]]:
        """Decide what pasting does to the annotations of each bound frame."""
        frame_params = []
        instance_offset = 0
        for frame in range(bound.count):
            view = bound.view(data, frame)
            own = self._annotation_params(view, paste_union_mask, donor_count, donor_bboxes, donor_keypoints)
            own["instance_offset"] = instance_offset
            if "masks" not in view:
                own["paste_instance_masks"] = None  # a frame without `masks` takes no donor masks
            survivors = own["paste_surviving_ids_ordered"]
            if survivors is None:
                survivors = own["paste_surviving_indices"]
            instance_offset += donor_count + (0 if survivors is None else len(survivors))
            frame_params.append(own)
        return frame_params

    def sample_parameters(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
        targets: TargetSet,
        sampling: SamplingContext,
    ) -> SampledParams:
        # Sample blend_sigma + scale_jitter upfront so the applied record captures them even when the
        # no-op path is taken (e.g. no valid paste items provided). scale_jitter is shared across
        # all donors in a single call so the recorded value matches what was actually applied.
        blend_sigma = sampling.py_random.uniform(*self.blend_sigma_range)
        sampling.applied_overrides["blend_sigma_range"] = blend_sigma
        scale_jitter = sampling.py_random.uniform(*self.scale_range)
        sampling.applied_overrides["scale_range"] = scale_jitter

        target_shape = targets.require_aligned_spatial_shape(2)
        if "image" not in data:
            # Donors are prepared against one frame. `apply` puts the pasted pixels onto each frame.
            images = data["images"]
            data = {**data, "image": images[0] if len(images) else np.zeros(images.shape[1:], images.dtype)}
        bound = bound_frames(data, self._additional_targets)
        bound_data = data
        # `data` holds single-image targets, so frame-binding routes do not apply to its names.
        aliases = self._additional_targets
        if bound is not None:
            data = bound.single_image_data(data)
            aliases = {**aliases, **dict.fromkeys(bound.semantic.values(), "mask")}
        image_views = (*targets.by_canonical_type("image"), *targets.by_canonical_type("images"))
        image_channels = {view.descriptor.channels or 1 for view in image_views}
        gathered = self._gather_valid_copy_paste_items(
            data, target_shape, scale_jitter, sampling, image_channels, aliases
        )
        if gathered is None:
            return SampledParams(params=self._no_op_params(), target_params=mask_target_params(targets, bound))

        valid_items, footprints, instance_values, labelled, composite_image, donor_mask = gathered
        pasted_footprints = np.stack(footprints, axis=0)
        # Stamped footprints hold 0 and 1, so their maximum is the union.
        paste_union_mask = pasted_footprints.max(axis=0).view(bool)
        # The semantic canvas holds labels only where a labelled donor was stamped.
        semantic_region = paste_union_mask if all(labelled) else pasted_footprints[labelled].any(axis=0)

        alpha = fmixing.create_copy_paste_alpha(paste_union_mask[np.newaxis], self.blend_mode, blend_sigma)

        # The union, alpha and semantic canvas above keep every stamped pixel; only annotations change here.
        valid_items, pasted_footprints, instance_values = self._occlude_earlier_donors(
            valid_items,
            pasted_footprints,
            instance_values,
        )
        donor_positions = list(range(len(valid_items)))
        donor_bboxes = (
            self._prepare_pasted_bboxes(valid_items, pasted_footprints, composite_image, donor_positions)
            if "bboxes" in data
            else None
        )
        donor_keypoints = (
            self._prepare_pasted_keypoints(valid_items, composite_image, donor_positions)
            if "keypoints" in data
            else None
        )

        if donor_mask is None and "mask" in data:
            warnings.warn(
                "CopyAndPaste received a `mask` target but no donor item provided `semantic_mask`; "
                "the primary mask will be returned unchanged. Add a `semantic_mask` (H, W) entry to "
                "each donor dict to update the semantic mask under the paste footprint, or drop the "
                "`mask` target from the pipeline if this is intentional.",
                UserWarning,
                stacklevel=2,
            )

        result = {
            **self._no_op_params(),
            "paste_donor_image": composite_image,
            "paste_alpha": alpha,
            "paste_instance_masks": self._stack_instance_masks(pasted_footprints, instance_values),
            "paste_region": paste_union_mask,
            "paste_donor_mask": donor_mask,
            "paste_semantic_region": semantic_region,
        }
        donor_annotations = paste_union_mask, len(valid_items), donor_bboxes, donor_keypoints
        if bound is None:
            result.update(self._annotation_params(data, *donor_annotations))
        else:
            result["frame_params"] = self._frame_annotation_params(bound, bound_data, *donor_annotations)
        return SampledParams(params=result, target_params=mask_target_params(targets, bound))

    @staticmethod
    def _no_op_params() -> dict[str, Any]:
        return {
            "paste_donor_image": None,
            "paste_alpha": None,
            "paste_instance_masks": None,
            "paste_region": None,
            "paste_surviving_indices": None,
            "paste_surviving_ids_ordered": None,
            "paste_primary_instance_count": None,
            "paste_occluded_ids": None,
            "paste_occluded_bboxes": None,
            "paste_bboxes": None,
            "paste_keypoints": None,
            "paste_donor_mask": None,
            "paste_semantic_region": None,
            "paste_instance_ids": None,
            "frame_params": None,
        }

    def apply(
        self,
        img: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        paste_donor_image: np.ndarray | None,
        paste_alpha: np.ndarray | None,
        paste_region: np.ndarray | None,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if paste_donor_image is None or paste_alpha is None or paste_region is None:
            return img
        # A soft alpha reaches past the pasted pixels, where the composite must hold this image's own pixels.
        if self.blend_mode == "gaussian":
            paste_donor_image = fmixing.copy_and_paste_blend(img, paste_donor_image, paste_region, (0, 0))
        return fmixing.blend_images_using_alpha(img, paste_donor_image, paste_alpha)

    def apply_to_mask(
        self,
        mask: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        paste_donor_mask: np.ndarray | None,
        paste_semantic_region: np.ndarray | None,
        **params: Any,
    ) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32]:
        if paste_semantic_region is None or paste_donor_mask is None:
            return mask
        result = mask.copy()
        # A direct transform call may pass an (H, W) mask.
        donor = paste_donor_mask if result.ndim == 3 else paste_donor_mask[..., 0]
        result[paste_semantic_region] = donor[paste_semantic_region]
        return result

    @staticmethod
    def _normalize_existing_masks(
        masks: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32],
        paste_instance_masks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Normalize existing masks to the canonical `(N, H, W, C)` 4-D shape that the rest of the paste
        path assumes and match the pasted `(K, H, W, 1 or C)` instances to it.

        Existing masks under instance binding arrive 4-D from `Compose._add_grayscale_channels`;
        direct callers may provide a 3-D stacked array. Multi-channel stacks, empty ones included, take
        the pasted instances in every channel.
        """
        if masks.ndim == 3:
            masks = masks[..., np.newaxis]
        pasted = paste_instance_masks
        if masks.shape[-1] > 1:
            pasted = np.broadcast_to(pasted, (*pasted.shape[:3], masks.shape[-1])).astype(masks.dtype)
        return masks, pasted

    @staticmethod
    def _select_surviving_masks(
        masks: np.ndarray,
        paste_surviving_ids_ordered: list[int] | None,
        paste_surviving_indices: np.ndarray | None,
    ) -> np.ndarray:
        """Select surviving mask rows by instance id or by unbound positional indices.

        When `paste_surviving_ids_ordered` is set, it contains the surviving `_bbox_instance_id`
        values. The unbound path uses `paste_surviving_indices`.
        """
        if paste_surviving_ids_ordered is not None:
            if len(paste_surviving_ids_ordered) > 0:
                return masks[paste_surviving_ids_ordered]
            return np.empty((0, *masks.shape[1:]), dtype=masks.dtype)
        if paste_surviving_indices is not None:
            return masks[paste_surviving_indices]
        return masks.copy()

    @staticmethod
    def _zero_out_paste_region(surviving: np.ndarray, paste_region: np.ndarray) -> None:
        # Pixels outside the region's bounding box keep their values, so only that box is multiplied.
        x, y, width, height = cv2.boundingRect(np.ascontiguousarray(paste_region).view(np.uint8))
        if width == 0 or height == 0:
            return
        surviving = surviving[:, y : y + height, x : x + width]
        keep = ~paste_region[y : y + height, x : x + width, np.newaxis]
        if (channels := surviving.shape[-1]) > 1:
            # A full (H, W, C) factor multiplies several times faster than broadcasting over a short channel axis.
            keep = np.repeat(keep, channels, axis=-1)
        surviving *= keep

    def apply_to_masks(
        self,
        masks: StackedMasks4D,
        paste_instance_masks: np.ndarray | None,
        paste_region: np.ndarray | None,
        paste_surviving_indices: np.ndarray | None,
        paste_surviving_ids_ordered: list[int] | None,
        frame_params: list[dict[str, Any]] | None,
        frame_ids: np.ndarray | None,
        instance_ids: np.ndarray | None,
        semantic_mask: str | None,
        **params: Any,
    ) -> StackedMasks4D | TargetResult[StackedMasks4D]:
        paste = partial(
            self._paste_instance_masks,
            paste_instance_masks=paste_instance_masks,
            paste_region=paste_region,
            paste_surviving_indices=paste_surviving_indices,
            paste_surviving_ids_ordered=paste_surviving_ids_ordered,
        )
        if frame_params is None or frame_ids is None:
            return paste(masks)
        if semantic_mask is None:
            return join_instance_masks(masks, frame_ids, instance_ids, frame_params, paste)
        # One semantic mask per frame: each takes the donor classes like a single `mask`.
        pasted = [self.apply_to_mask(mask, **params) for mask in masks]
        return StackedMasks4D(np.stack(pasted)) if pasted else masks

    def _paste_instance_masks(
        self,
        masks: StackedMasks4D,
        paste_instance_masks: np.ndarray | None,
        paste_region: np.ndarray | None,
        paste_surviving_indices: np.ndarray | None,
        paste_surviving_ids_ordered: list[int] | None,
        **params: Any,
    ) -> StackedMasks4D:
        if paste_instance_masks is None or paste_region is None:
            return masks

        existing, pasted = self._normalize_existing_masks(masks, paste_instance_masks)

        # ID-driven path (instance binding active): index masks by surviving _bbox_instance_id values
        # so the output stays row-aligned with `apply_to_bboxes`. Without this, upstream bbox-only
        # filtering (e.g. Crop with min_area) leaves position != ID and mask rows attach to wrong ids.
        surviving = (
            existing
            if existing.size == 0
            else self._select_surviving_masks(existing, paste_surviving_ids_ordered, paste_surviving_indices)
        )
        if surviving.size == 0:
            # The zero-size placeholder of an empty instance binding has no dtype of its own.
            if existing.shape[1:3] != (0, 0):
                pasted = pasted.astype(existing.dtype, copy=False)
            return StackedMasks4D(pasted)

        self._zero_out_paste_region(surviving, paste_region)
        # The pasted footprints are uint8 and must not promote bool or int8 stacks.
        return StackedMasks4D(np.concatenate([surviving, pasted], dtype=existing.dtype, casting="unsafe"))

    def add_targets(self, additional_targets: dict[str, str]) -> None:
        """Register aliases as the base class does, but leave boxes of a `bboxes` alias unfitted to `masks`.

        Args:
            additional_targets (dict[str, str]): New target names mapped to existing ones.

        """
        super().add_targets(additional_targets)
        # `masks` describe the instances of `bboxes` only, so occlusion refits no other box target.
        for alias, target in additional_targets.items():
            if target == "bboxes" and alias != target:
                self._key2func[alias] = self._apply_to_bbox_alias

    def _apply_to_bbox_alias(self, bboxes: np.ndarray, **params: Any) -> np.ndarray:
        unrefitted = {"paste_occluded_ids": np.empty(0, dtype=np.int64)}
        params.update(unrefitted)
        if frame_params := params.get("frame_params"):
            params["frame_params"] = [{**own, **unrefitted} for own in frame_params]
        return self.apply_to_bboxes(bboxes, **params)

    def apply_to_bboxes(
        self,
        bboxes: np.ndarray,
        frame_params: list[dict[str, Any]] | None,
        frame_id_column: int | None,
        instance_frame_ids: np.ndarray | None,
        **params: Any,
    ) -> np.ndarray:
        if frame_params is None or frame_id_column is None:
            return self._paste_bboxes(bboxes, **params)
        paste = partial(self._paste_bboxes, **params)
        return join_coordinates(bboxes, frame_id_column, instance_frame_ids, frame_params, paste)

    def _paste_bboxes(
        self,
        bboxes: np.ndarray,
        paste_surviving_indices: np.ndarray | None,
        paste_surviving_ids_ordered: list[int] | None,
        paste_bboxes: np.ndarray | None,
        paste_alpha: np.ndarray | None,
        paste_occluded_ids: np.ndarray,
        paste_occluded_bboxes: np.ndarray,
        paste_primary_instance_count: int | None,
        **params: Any,
    ) -> np.ndarray:
        if paste_alpha is None:
            return bboxes
        bbox_processor = cast("BboxProcessor", self.get_processor("bboxes"))
        return fmixing.combine_copy_paste_bboxes(
            bboxes,
            paste_alpha,
            paste_surviving_indices,
            paste_surviving_ids_ordered,
            paste_bboxes,
            bbox_processor.params.label_fields or [],
            paste_occluded_ids,
            paste_occluded_bboxes,
            paste_primary_instance_count,
        )

    def apply_to_keypoints(
        self,
        keypoints: np.ndarray,
        frame_params: list[dict[str, Any]] | None,
        frame_id_column: int | None,
        instance_frame_ids: np.ndarray | None,
        **params: Any,
    ) -> np.ndarray:
        if frame_params is None or frame_id_column is None:
            return self._paste_keypoints(keypoints, **params)
        paste = partial(self._paste_keypoints, **params)
        return join_coordinates(keypoints, frame_id_column, instance_frame_ids, frame_params, paste)

    def _paste_keypoints(
        self,
        keypoints: np.ndarray,
        paste_alpha: np.ndarray | None,
        paste_keypoints: np.ndarray | None,
        paste_surviving_indices: np.ndarray | None,
        paste_surviving_ids_ordered: list[int] | None,
        paste_primary_instance_count: int | None,
        paste_instance_ids: list[int] | None,
        **params: Any,
    ) -> np.ndarray:
        if paste_alpha is None:
            return keypoints
        keypoint_processor = cast("KeypointsProcessor", self.get_processor("keypoints"))
        return fmixing.combine_copy_paste_keypoints(
            keypoints,
            paste_alpha,
            paste_keypoints,
            paste_surviving_indices,
            paste_surviving_ids_ordered,
            paste_primary_instance_count,
            paste_instance_ids,
            keypoint_processor.params.label_fields or [],
        )


__all__ = [
    "CopyAndPaste",
]
