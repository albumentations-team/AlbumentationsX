# Instance Binding

## Problem

Albumentations treats `masks`, `bboxes`, and `keypoints` as independent targets. When bbox
filtering removes an instance (e.g., after a crop makes it too small), the corresponding mask
and keypoints stay behind, causing index misalignment. Pose estimation models also expect a
fixed number of keypoints per surviving instance, but `filter_keypoints` may drop individual
out-of-bounds keypoints independently.

## Solution

A `Compose(..., instance_binding=[...])` parameter plus a structured `instances` input format.
Users pass `instances` as a list of dicts, each representing one object. `Compose` unpacks
them into flat arrays for the existing pipeline, then repacks the survivors into the same
format.

The pipeline is held together by **two structural invariants** enforced by the code's
construction, not by per-transform discipline. Wrong states are unrepresentable; there is no
"rule" to follow.

## Structural contracts

Both contracts are zero-cost at runtime: one comes from a `NewType` brand, the other from a
target-aware resync after bbox-affecting nodes plus a mirror-drop in
`check_data_post_transform`.

### 1. Canonical 4-D mask shape (`StackedMasks4D`)

Every value bound to `data["masks"]` while the pipeline is running is a `StackedMasks4D` with
shape `(N, H, W, C)`. `StackedMasks4D` is a `typing.NewType` declared in
`albumentations.core.type_definitions`:

```python
StackedMasks4D = NewType("StackedMasks4D", np.ndarray)
```

`NewType` is identity at runtime (zero overhead). Static checkers treat it as distinct from
`np.ndarray`, so a function annotated `-> StackedMasks4D` cannot return a raw ndarray without
branding it.

The trailing channel dimension comes from preprocessing:
- `Compose._unpack_masks` stacks the user's instance dicts into `data["masks"]`.
- `Compose._init_empty_instance_data` supplies a zero-row `(0, 0, 0)` placeholder when no instances
  are provided.
- `Compose._add_grayscale_channels` turns a `(N, H, W)` stack into `(N, H, W, 1)` and records the
  added axis, which the output drops again. `Mosaic.apply_to_masks` and
  `CopyAndPaste.apply_to_masks` preserve the brand on output.

Inside the pipeline, **`data["masks"]` is never 3-D**.
Every `apply_to_masks` override (Affine, Crop, Flip, Rotate, Perspective, ToTensorV2, …) takes
`StackedMasks4D` and returns `StackedMasks4D`. Their bodies index `masks.shape[3]`
unconditionally — there is no `ndim == 4` branch to forget.

mypy enforces this on
`albumentations.{core.composition, augmentations.mixing.*, augmentations.geometric.{transforms,flip}, augmentations.crops.transforms, pytorch.transforms}`.
Returning a raw `np.ndarray` from any `apply_to_masks` override breaks CI.

### 2. Single positional-alignment invariant

After every bbox-affecting transform has been finalized, the following hold simultaneously when
`instance_binding` is active:

1. `len(data["masks"]) == len(data["bboxes"])` (when both bound).
2. Row `i` of masks describes the same instance as row `i` of bboxes.
3. `data["keypoints"][:, -1]` (the `_instance_id` column) contains only ids present in
   `data["bboxes"][:, -1]`. No orphan keypoints.
4. Going into the next transform, `data["bboxes"][:, -1] == arange(N)`.

Compose removes keypoints whose box did not survive. A mask count that cannot be
aligned to the surviving boxes raises `RuntimeError`.

#### How the invariant is enforced (one chokepoint, three layers)

```mermaid
flowchart TB
  subgraph T [transform t.__call__]
    direction TB
    GP[sample_parameters computes shared keep_mask] --> AB[apply_to_bboxes uses keep_mask]
    GP --> AM[apply_to_masks uses same keep_mask]
    GP --> AK[apply_to_keypoints filters by surviving _instance_id]
    AB --> OUT[t OUT: positional 1:1 always]
    AM --> OUT
    AK --> OUT
  end
  OUT --> CHK[check_data_post_transform]
  subgraph CHK_DETAIL [check_data_post_transform]
    direction TB
    BPF[BboxProcessor.filter_with_keep_mask]
    MIRROR[Select masks by keep mask or surviving bbox IDs]
    BPF --> MIRROR
  end
  CHK --> RES[_resync_instance_ids]
  RES --> ASSERT[Drop orphan keypoints and rebase surviving IDs]
  ASSERT --> NEXT[next transform]
```

##### Layer 1 — shared survival decision in transforms that filter

Mosaic and CopyAndPaste compute a single `keep_mask` (or surviving id set) inside
`sample_parameters` and ferry it through `params` to all three apply methods. This keeps every
bound target aligned when a transform removes bbox rows.

- `Mosaic.sample_parameters` calls `_compute_mosaic_survival(...)` once. The
  resulting `keep_mask`, `surviving_instance_ids`, and `filtered_bboxes` are read by
  `apply_to_{bboxes,masks,keypoints}`.
- A per-cell pre-pass `_filter_cell_masks_to_surviving_bboxes` runs *before*
  `remap_mosaic_instance_label_ids` so each cell's mask stack is already aligned with its
  surviving bboxes; otherwise concatenation across cells would produce orphan mask rows.
- `CopyAndPaste.apply_to_bboxes` re-stamps `_bbox_instance_id = arange(N)` at output;
  `apply_to_keypoints` calls `_restamp_keypoint_ids` with the matching old→new table. The
  outputs use one dense positional id namespace.
- An instance that CopyAndPaste partly covers gets the box of its remaining mask before the processor filters, so
  `min_area` and the other bbox filters judge the visible part. Its keypoints are left as they are.
- Donors follow the same rule under the donors pasted after them; a donor dropped by `min_visibility_after_paste`
  leaves no mask, box or keypoint rows.

##### Layer 2 — mirror-drop in the processor layer

`BboxProcessor.filter_with_keep_mask` returns `(filtered_bboxes, keep_mask: np.ndarray[bool])`.
`BboxProcessor.filter` and module-level `filter_bboxes` delegate to this primitive.

`Compose.check_data_post_transform` delegates to `_bbox_filter_with_mirror` when bound boxes
are due for filtering. It filters boxes first and selects masks at most once. If the
pre-filter boxes and masks were aligned, the processor's keep mask selects the mask rows.
If the transform removed boxes and left their masks, the surviving box IDs select the
original mask rows directly. If all instances survive, the mask array stays in place.

##### Layer 3 — `_resync_instance_ids`

Nested containers use the root `Compose` instance binding policy. With
`BboxParams(check_each_transform=False)`, resync aligns masks by the IDs retained by the
transform. The bbox processor still filters at the final boundary.

Once bound rows are aligned, resync:

1. Check that the mask count equals the nonempty bbox count.
2. Drop keypoints whose bbox was removed and translate the remaining `_kp_instance_id`
   values to the new row positions.
3. Rebase bbox IDs to `arange(N)` when their positions changed.

### Consequence: a single repack path

Because the invariants above always hold going into `_repack_instances`, the repack path
collapses to one branch — `bbox_row_idx == mask_row_idx == row_idx` for every surviving
instance. There are no fallback branches, no per-id lookups, no "what if `len(masks)`
disagrees with `len(bboxes)`" cases.

## Id namespace

There is one logical instance-id namespace (last column of both bboxes and keypoints
arrays). Inside the `data` dict it ferries under two distinct keys because the bbox
per-row id list and the keypoint per-row id list can have different lengths and both
must coexist between unpack and per-processor preprocess:

- `_BBOX_INSTANCE_ID = "_bbox_instance_id"` — one entry per bbox row.
- `_KP_INSTANCE_ID = "_kp_instance_id"` — one entry per keypoint row, valued at the parent
  bbox's id.

Both are members of the constant set `_INSTANCE_ID_FERRY_KEYS` so `_clean_params_dict` and
similar utilities filter them out as a group rather than naming each one.

## Instance Dict Schema

```python
{
    "mask": np.ndarray,                      # (H, W) binary mask
    "bbox": np.ndarray,                      # (4,) or (5+,) per coord format
    "keypoints": np.ndarray,                 # (K, C) e.g. (K, 2) for xy
    "bbox_labels": {"class": "cat", ...},    # scalars, keys = BboxParams.label_fields
    "keypoint_labels": {"name": [...], ...}, # lists len==K, keys = KeypointParams.label_fields
}
```

Which keys are required depends on `instance_binding`:

- `"masks"` or `"mask"` → requires `"mask"` key
- `"bboxes"` → requires `"bbox"` key
- `"keypoints"` → requires `"keypoints"` key (use a zero-row array such as
  `np.empty((0, 2))` for no points)

`bbox_labels` / `keypoint_labels` are present when the corresponding `Params.label_fields`
are non-empty. They use nested dicts to avoid name collisions (both bbox and keypoint can
have a `"class"` field).

## Compose Parameters

```python
A.Compose(
    transforms,
    bbox_params=...,
    keypoint_params=...,
    instance_binding=["masks", "bboxes", "keypoints"],
)
```

Valid binding targets: `"mask"`, `"masks"`, `"bboxes"`, `"keypoints"`. Minimum 2. `"mask"` and
`"masks"` are mutually exclusive.

`Mosaic` and `CopyAndPaste` add instances. A pipeline with either runs `"mask"` binding as `"masks"`,
so `Mosaic` donors supply their instance masks under `masks`. `instances` input and output are the same.
A donor without one `masks` row per bbox is skipped with a `UserWarning`.

`_resync_instance_ids` raises `RuntimeError` on contract violations.

## Frame Binding

`frame_binding` associates an image collection with one annotation collection. It is independent of
`instance_binding`, so the two can be combined for per-frame instance annotations.

Use `frame_binding=["images", "masks"]` when each image has one semantic mask. Both arrays have
the same leading frame count; frame `i` in `masks` belongs to frame `i` in `images`.

Use `frame_binding=["images", "frame_annotations"]` when annotations vary by frame:

```python
A.Compose(
    transforms,
    bbox_params=A.BboxParams(coord_format="pascal_voc", label_fields=["class_id"]),
    frame_binding=["images", "frame_annotations"],
)(
    images=video,
    frame_annotations=[
        {"bboxes": [[2, 3, 10, 12]], "class_id": ["cat"]},
        {},
    ],
)
```

Each entry is a per-frame mapping and may contain `mask`, `masks`, `bboxes`, `keypoints`, and their
configured label fields. Video masks use the same number of channels across frames; the number
of instance masks per frame may vary. Empty mappings represent frames without annotations. To combine frame
binding with instance binding, place an `instances` list in each frame mapping; an empty frame may
use `{}` or `{"instances": []}`. Each instance uses the schema described above.
With instance binding, frame-level spatial targets outside `instances` are rejected, including
aliases; other frame-level metadata is retained.

Compose flattens frame dictionaries once at entry and restores them at exit. Bboxes and keypoints
carry a numeric `frame_id` column before their encoded labels; bound `instance_id` remains the last
column. One processor session per annotation type encodes labels across the video. Output dictionaries
restore each source frame's label container, optional channel axis, and NumPy or CPU Tensor layout.
Label buffers belong to individual coordinate target names, so aliases in different frames retain
their own labels and row counts. Label counts are checked per frame at entry.

If targets in one frame share a label field, the frame returns the labels of the first one it has, in the order
`bboxes`, `additional_targets` aliases of `bboxes`, `keypoints`, aliases of `keypoints`. Aliases follow their
declaration order, not the order of keys in the frame. Between a target and its aliases this matches calls without
`frame_binding`. Filtering and `label_mapping` can give the other targets different
rows or names; those are not returned, and no error is raised.

Instance masks are stacked as `(N, H, W, C)`, with
separate `frame_id` and `instance_id` arrays. The number of objects can vary by frame. Video instance
binding uses this representation even when the constructor specifies packed `mask` binding.

`Mosaic` and `CopyAndPaste` sample donors and placement once. Their annotation code then runs once per
frame with that frame's rows, so donor annotations are repeated into every frame and each frame equals a
single-image call with the same seed. A frame takes donor annotations only for the targets it was given;
donor labels are encoded from the donor item. Donors are checked
once against the targets of all frames, so a frame given fewer targets can skip a donor that its own
single-image call would take. `masks` under `["images", "masks"]`, and `mask` inside
`frame_annotations`, are one semantic mask per frame.

Temporal transforms sample `frame_indices` as ordinary `SampledParams.params`. Their
`apply_to_images`, `apply_to_masks`, `apply_to_bboxes`, and `apply_to_keypoints` select the arrays or
rows and update ownership explicitly. Selecting old frame `i` into output position `j` assigns
`frame_id=j`; repeated frames create independent copies and distinct instance IDs. Annotation rows
can omit empty frames, so their frame IDs need not cover every output position.

Handlers receive arrays plus ownership parameters. When ownership changes, image and mask handlers
return `TargetResult`; its type parameter preserves the array type, including the `StackedMasks4D`
brand. Ordinary spatial handlers return arrays. Mask results carry `frame_ids` and
optional `instance_ids`. Image results carry `source_frame_ids`, identifying the original input frames
independently of their current output positions. Compose retains returned IDs after all handlers finish
and uses selected image source IDs to restore
empty frame dictionaries and their original public layouts. The generic dispatcher does not recognize
`frame_indices` or select frame dictionaries.

Transforms declare ownership parameters in `_runtime_generated_params` and take them as explicit
handler arguments. An unbound call supplies `None`. These parameters belong to the current invocation
and are never written into sampled parameters or replay payloads.

Nested Tensors are validated before sampling. Bboxes and keypoints use the root annotation bridge;
spatial collections use each leaf's native Tensor or NumPy fallback route. Nested containers use the
root binding policy to filter flattened annotations. Keypoint label swaps stay within a frame or,
when instance binding is active, within each instance.

An `additional_targets` alias to `images` or frame-bound `masks` is checked against the canonical
collection's frame count and follows its frame selection. `frame_annotations` has no alias route.

## Preprocessing (Unpack)

1. Pop `data["instances"]` list.
2. Stack the instance masks → `data["masks"]`, expanded to the canonical `(N, H, W, C)`, or concat as
   channels → `data["mask"]` `(H, W, C)`.
3. Stack bboxes → `data["bboxes"]` `(N, 4+)`.
4. Concatenate keypoints → `data["keypoints"]` `(M, C)`.
5. Flatten `bbox_labels` → `data[field_name]` as list of N scalars.
6. Flatten `keypoint_labels` → `data[field_name]` as concatenated list of M values.
7. Inject hidden label fields: `_bbox_instance_id = [0..N-1]`,
   `_kp_instance_id = [0, 0, …, 1, 1, …]` (one per keypoint row, repeated by parent
   instance's bbox id).

The processor `preprocess` then `numpy.hstack`s these label columns onto the bbox / keypoint
arrays, so `_bbox_instance_id` lives in the last column of `data["bboxes"]` mid-pipeline.

## Postprocessing (Repack)

1. Processor `postprocess` runs (filter, format convert, split label fields back out).
2. `Compose._resync_instance_ids` runs — asserts the row-alignment invariant and rebases ids.
3. `Compose._repack_instances` walks `range(N)` once: every row index is simultaneously the
   bbox row, the mask row, and the keypoint group id.
4. Hidden fields and flat arrays are removed; `data["instances"]` is the final list of
   instance dicts.

## Anchor

- When `"bboxes"` is bound, bbox filtering (`min_area`, `min_visibility`, etc.) drives
  instance removal.
- When `"bboxes"` is not bound, nothing drives removal; binding only enforces correspondence.

## Keypoint Behavior

When keypoints are bound, `remove_invisible` and `check_each_transform` on `KeypointParams`
are forced to `False`. Keypoints may land outside image bounds; the only removal is via
instance survival (driven by their parent bbox).

## Border copies

Reflect modes and `cv2.BORDER_WRAP` in `Pad`, `PadIfNeeded`, `CropAndPad`, pad-before-crop, `Affine`, `Rotate`, and
`SafeRotate` repeat objects in the border. With `"bboxes"` bound, each copy that reaches the output is a separate instance.

- its box and labels come from the source instance, mirrored where the image is mirrored;
- its mask holds only the pixels of its own tile, so the source mask no longer covers the copies;
- its keypoints are the copies from the same tile, kept even outside the image like other bound keypoints.

Bbox filtering then treats copies like any instance. Without `"bboxes"` in the binding, copies stay part of their
source instance. For keypoints bound only to `"mask"` or `"masks"`, a `SafeRotate` projection can overflow float32.
In that case it emits a warning and retains the affected original row, including its label, at its input position.
Finite copies and other points still move. Independent keypoint aliases use the free-point policy.

`BorderCopyInstances` in `albumentations/augmentations/geometric/_border_copies.py` implements this. The annotation
kernels mark copied rows with negative instance IDs, the transform cuts one mask per box row before the processor
filters, and `_resync_instance_ids` rebases the IDs as usual.

## Authoring custom DualTransforms

If you write a `DualTransform` whose `apply_to_bboxes` drops rows (min-area culling,
out-of-frame removal, etc.), your `apply_to_masks` MUST drop the corresponding rows. The
canonical pattern is to compute the keep-mask once in `sample_parameters` and ferry
it to both apply methods via `params` (see `Mosaic` / `CopyAndPaste`).

The default `BasicTransform.apply_to_masks` is total — it preserves alignment for transforms
whose `apply_to_mask` doesn't drop rows. The `BboxProcessor` mirror handles the case where the
processor's visibility/area filter is the SOLE drop cause. Transform-internal filters need
their own shared keep-mask plumbing; otherwise `_resync_instance_ids` raises.

## Where to look in the code

| Concern                                  | File                                                                          |
|------------------------------------------|-------------------------------------------------------------------------------|
| `StackedMasks4D` brand                   | `albumentations/core/type_definitions.py`                                     |
| Resync + assert hook                     | `albumentations/core/composition.py` (`Compose._resync_instance_ids`)         |
| Bbox-processor mirror                    | `albumentations/core/composition.py` (`Compose._bbox_filter_with_mirror`)     |
| `filter_bboxes_with_mask` primitive      | `albumentations/core/bbox_utils.py`                                           |
| Mosaic shared keep-mask                  | `albumentations/augmentations/mixing/mosaic.py` (`Mosaic._compute_mosaic_survival`)     |
| CopyAndPaste dense-id output             | `albumentations/augmentations/mixing/copy_paste.py` (`CopyAndPaste.apply_to_bboxes`)    |
| `apply_to_masks` row-alignment contract  | `albumentations/core/transforms_interface.py` (`BasicTransform.apply_to_masks`)         |
| Property-based invariant fuzz            | `tests/test_instance_binding.py` (`TestPipelineInvariantsHypothesis`)         |
| Contract test for broken transforms      | `tests/test_instance_binding.py` (`TestStructuralInvariantContract`)          |
