# Correctness Contracts

This document defines the vocabulary used by the existing transform tests,
regression tests, property tests, and public release reports. It distinguishes
behavior AlbumentationsX guarantees from behavior that is tested structurally
or intentionally left unspecified.

Changes to these guarantees follow the [behavior compatibility policy](behavior-compatibility.md), including migration
evidence and deliberate regression-epoch updates.

The mature verification model is layered:

- parameterized transform sweeps are the primary broad coverage mechanism for
  construction, target routing, dtype/shape behavior, masks, serialization, and
  common parameter sets;
- focused unit and functional tests cover exact algorithms, annotation
  geometry, OBB behavior, 3D behavior, optional targets, and edge cases;
- property tests exercise cross-cutting invariants over generated inputs;
- golden vectors are compact compatibility sentinels for behavior that should
  not drift silently.

Golden vectors are not intended to mirror every transform test. A large golden
dump would be expensive to review and brittle across supported dependency
versions. New public transform-like APIs must instead have a real coverage
route: a parameterized sweep route, an explicit focused test route, a
composition/tensor route, or a deliberate golden compatibility contract.

## Contract Dimensions

- Transform class and family: image-only, dual 2D, 3D, mixing/reference-data,
  or composition helper.
- Target support: image, images, mask, masks, bboxes, keypoints, volume,
  mask3d, and additional targets.
- Shape contract: NumPy targets are channel-last with an explicit channel dimension inside `Compose`; plain CPU Tensor
  targets are channel-first (`CHW`, `NCHW`, or `CDHW`). Public optional-channel ranks are restored after dispatch.
  The complete table and dtype boundary are in [the CPU Tensor routing design](../design/numpy-tensor-routing.md).
- Dtype contract: outputs preserve documented dtype semantics for the tested
  target.
- Channel contract: transforms document whether arbitrary channels, RGB only,
  or a narrower channel set is supported.
- Randomness contract: fixed seeds reproduce tested outputs.
- Label contract: bbox and keypoint labels stay aligned with surviving
  annotations.
- Geometry and bounds contract. The [2D geometry contract](../geometry.md)
  describes coordinate systems, target alignment, and the bounds enforced by
  the configured annotation filters.
- Serialization contract: supported transforms round-trip through
  serialization and replay checks.

## Optional Hub loading

[`Compose.from_pretrained`](../../albumentations/core/hub_mixin.py) loads valid local configurations without
`huggingface_hub`. Pipelines with non-serializable transforms take the same `nonserializable` mapping as `A.load`.
Loading a Hub repository ID without that optional dependency raises `ImportError` with an
installation command. An existing local directory missing its configuration retains `FileNotFoundError` with a
dependency hint. The [offline Hub tests](../../tests/test_hub_optional_dependency.py) cover these routes, the
existing push guard, and installed-Hub download forwarding and HTTP errors.

## Box-aware RandomResizedCrop sampling

When `RandomResizedCrop.bbox_preservation` is `"one_box"`, the sampled crop contains one uniformly
selected box across active bbox fields. The `"all_boxes"` mode contains every box. With no boxes, the
transform uses ordinary random-resized-crop sampling. The configured `scale` and aspect-ratio bounds
are relaxed only when needed to satisfy the selected box constraint; `BboxParams` filters still apply
after the crop. The [permanent transform tests](../../tests/test_random_resized_crop.py) cover both
selection modes, aliases, replay, and geometry.

## Macenko stain estimation

`MacenkoNormalizer` fits its optical-density plane from the two eigenvectors associated with the
largest eigenvalues. OpenCV returns these eigenvectors as rows. On the
[synthetic known-stain test](../../tests/functional/test_functional.py), the recovered hematoxylin
and eosin vectors each remain within five degrees of their known directions.

## 3D Orientation Label Mappings

An orientation-reversing `Transform3D` may emit a transform-name event that activates configured semantic mappings.
The augmented output must match a manual annotation of the transformed volume:

- `mask3d` and every target aliased to `mask3d` receive the spatial transform, then a simultaneous semantic-label
  mapping. A swap such as `2: 3, 3: 2` uses the source mask for both assignments.
- `KeypointParams.label_mapping` remaps configured keypoint label fields in the row that already holds the coordinate
  transformed by `Transform3D`. It never moves coordinate rows to express a label mapping.
- Semantic-label remapping does not add, remove, or reorder instance rows. When `instance_binding` is active, masks,
  bounding boxes, and keypoint groups retain their positional alignment.

`semantic_mask_label_mappings` and `KeypointParams.label_mapping` are independent configuration surfaces. A transform
event activates each mapping only when the caller configured it for that target type.

## 2D Orientation Label Mappings

Orientation-reversing 2D transforms apply `KeypointParams.label_mapping` as follows:

- Every output point carries, for every mapped label field, the mapped label of the input point it came from.
- A row's label is the combination of all mapped fields. Points whose combinations form a mapping cycle (usually a
  left/right pair) trade rows, in row order, so the mapped fields read the same by row index as in the input.
  Coordinates and unmapped label fields move with their point.
- A point without a partner stays in its row and is only renamed. This includes a one-way mapping, and fields whose
  combined mapped labels match no row. Unequal label counts in a sample are valid input and never raise.
- With `instance_binding` or `frame_binding`, rows never move between instances or frames.
- `keypoints` and every target aliased to it receive the same mapping, in 2D and 3D. They share the label fields: the
  returned labels are those of `keypoints`, or of the first declared alias when `keypoints` is not passed.
- A label field listed in both `bbox_params` and `keypoint_params` is read by both, so it needs one value per row of
  each target passed. The returned labels are those of `bboxes` or their first declared alias, and of keypoints when
  no bbox target is passed. Bbox filtering applies to them; keypoint filtering and `label_mapping` do not.
- With `frame_binding`, each frame returns one list per label field: the labels of the first target the frame has,
  in the order `bboxes`, their aliases, `keypoints`, their aliases. Targets that keep different rows never raise;
  the list lines up with the rows of that first target only.

The [label swapping tests](../../tests/test_keypoint_label_swapping.py) cover these cases.

## Label Values and Containers

- A label field returns in the container of the primary input: a list as a list, an array as an array, also when no row
  is left. An empty primary array gives donor labels its dtype.
- A label that a donor or `label_mapping` adds keeps its value. An array whose dtype cannot hold it returns as a float
  or object array: `2.5` widens an integer array to float, and a string turns it into an object array.
- Annotation columns are float32. An added label that float32 cannot hold, such as a large id, travels as a reserved
  code. Fractions added to a float32 or float16 array keep that array's precision.
- `label_mapping` and label selections on a numeric field match numbers only. Strings that donors add pass through.
- Replay does not raise for other labels: annotations from the replayed call keep their labels, and recorded donor
  annotations keep theirs. `Mosaic` replays its recorded canvas, so it returns the recorded labels.

## CUDA input normalization

`InputNormalizer` applies fixed statistics and computes per-sample normalization in FP32 and casts to the requested dtype.
On supported CUDA inputs, Triton writes the reduced-precision result directly while preserving shape and memory
format. Both z-score modes standardize independently per sample and channel. `per_sample_nonzero` excludes zeros
from its statistics and preserves zero padding. Fused reductions use tiled FP32 statistics and are checked with
numerical tolerances. Unsupported inputs and recognized Triton compilation failures use the PyTorch implementation.
The [batch normalization tests](../../tests/test_batch_normalization.py) check parity, constant planes, layout,
and fallback behavior.

## Settings loading

Package import loads settings from defaults, then merges every entry of `settings.json` only when its JSON root is
an object, then applies environment overrides. Object values and unknown keys are preserved without validation or
coercion. Non-object roots contribute no general settings.

One compatibility exception preserves telemetry opt-outs in legacy arrays accepted by the previous dictionary
merge. If the entire array converts to a dictionary and its final `telemetry` value is falsey (`false`, `0`, `null`,
`""`, `[]`, or `{}`), telemetry is set to Boolean `false` in memory. The last duplicate key wins; other entries are
ignored. Missing or truthy telemetry values do not change defaults. If any element prevents conversion, the entire
array is ignored, including a valid opt-out prefix. Loading never partially applies an array. Prefer an object such
as `{"telemetry": false}` for settings; this exception does not restore general array settings.

`ALBUMENTATIONS_NO_TELEMETRY` and `ALBUMENTATIONS_OFFLINE` independently disable telemetry when set to `1` or
case-insensitive `true`, overriding file settings. Other environment values do not undo a stored opt-out. Without an
object setting, preserved legacy opt-out, or disabling environment override, telemetry defaults to `true`.
Loading never rewrites the file or creates a missing settings file. Missing files, malformed JSON, JSON decoder
limits on integer digits or nesting depth, and `OSError` while opening or reading a file all retain defaults before
environment overrides. Text encoding errors still propagate. The [settings import tests](../../tests/test_settings_import.py)
exercise JSON fallback and environment overrides in isolated processes, simulate a read error, and check Compose/client delivery with a transport
spy and an enabled positive control without contacting a telemetry endpoint.

## Stability Modes

Golden regression cases declare one stability mode:

- `exact`: exact array values are part of the tested contract.
- `tolerance`: array values are compared with documented tolerances.
- `digest`: compact digest and sentinel metadata are compared.
- `structural`: shape, dtype, value range, and annotation invariants are
  checked, but exact pixels are not promised.

OpenCV-backed interpolation and platform-sensitive effects should avoid exact
byte-level promises unless the behavior is known to be stable across supported
dependency versions.

## Coverage Route Registry

`tests/regression/transform_contracts.py` maintains the public transform
coverage route registry. It fails when a public transform-like API is neither
covered by the established transform sweeps nor assigned to an explicit route
such as composition, PyTorch conversion, custom transform behavior, or a golden
compatibility contract. This registry is an ownership check, not a substitute
for the underlying tests.

## Unspecified Behavior

AlbumentationsX does not promise behavior for unsupported target combinations,
invalid input arrays, direct calls that bypass documented Compose contracts, or
optional dependency cross-products that are not listed in the support policy.
