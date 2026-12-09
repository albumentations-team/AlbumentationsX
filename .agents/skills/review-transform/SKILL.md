---
name: review-transform
description: Reviews an AlbumentationsX transform for correctness, target contracts, sampling and replay, performance, documentation, and test coverage. Use when asked to review, audit, or check a transform or a PR that changes one ("review this transform", "проверь трансформ").
---

# Review a transform

Start with `pre-commit run check-ax-rules --all-files`. Report failing diagnostics with their rule and location.
The hook and [Coding Guidelines](../../../docs/contributing/coding_guidelines.md) own deterministic source contracts.
Then review the behavior the hook cannot prove.

## Correctness and API

- Check the public `Targets:` docstring, effective `_targets`, and active dispatch as one contract. Inherited working
  handlers count; stubs do not. `images` and `masks` require their own declarations, and `user_data` is active only for
  a custom transform that explicitly declares and implements it. See [Generated Transform Target Contracts](../../../docs/design/transform-target-contracts.md).
- When frame-aligned annotations are involved, review the binding configuration and supported data shape in
  [Instance and Frame Binding](../../../docs/design/instance_binding.md); do not infer frame ownership from collection
  lengths alone.
- Check the mathematical operation, coordinate boundaries, dtype range, and annotation semantics.
- For geometric targets, use [Vector fields](../../../docs/vector-fields.md) to review `gradient`, `displacement`,
  `vector_field`, and `normal` independently in 2D and 3D. Verify component transformations, NaN support, CPU Tensor
  layouts, and float16/float32 behavior; these do not inherit raster interpolation or image dtype rules. A field target
  may call only the Albucore functions that
  [Vector fields](../../../docs/vector-fields.md#albucore-functions-that-may-receive-a-field) lists.
- Verify that constructor fields, validators, and defaults express a coherent public policy.
- Reject proposed training-time errors under
  [initialization-only validation](../../../docs/contributing/coding_guidelines.md#initialization-only-validation).
  Check that missing/empty annotations, impossible geometry, and numerical boundaries have documented recovery
  with correct outputs. Configuration rejection belongs at initialization.
- Check empty inputs, ownership, aliasing, and unsupported input handling through the public route.
- Distinguish public grayscale inputs from internal execution: Compose normalizes NumPy inputs to explicit channels
  before dispatch. Use [NumPy and Tensor routing](../../../docs/design/numpy-tensor-routing.md) for boundary changes.
- Treat every channel as image data: reject special handling of a fourth channel as alpha or a mask, and reject
  channel-free compatibility branches inside `apply_*` methods and kernels that `Compose` dispatches to. Explicit
  single-channel or per-channel-group processing that the operation requires stays allowed, and public functional
  helpers keep their documented `(H, W)` support for direct calls. Labels belong in the mask targets.
- In NumPy code reject `shape[2]` or `axis=2` used for channels (Tensor handlers are channel-first); require
  `shape[-1]` and `axis=-1`, which also hold for `images`,
  `volume`, and `volumes`.
- Take bbox type from `BboxParams.bbox_type`, never column count. Convert OpenCV rotated rectangles through
  `cv2.boxPoints` and `polygons_to_obb`.
- Remove unreachable code and unused helpers after checking external callers and inherited dispatch.

## Sampling and replay

Use [Applied Configuration Replay Contracts](../../../docs/design/applied-config-replay-contracts.md) when reviewing
constructor serialization, applied configuration, or `ReplayCompose`.

- Identify what is sampled per invocation and which constructor fields remain policy.
- Check target prerequisites, deterministic sampling, and representation-dependent parameters.
- Verify that applied configuration records realized constructor values and clears conflicting source policy fields.
- Claim exact replay only when the recorded configuration captures every output-changing random value.
- Reconstruct through the public API and execute on fresh equivalent data without mutating caller-owned inputs.

## Performance

Read [Performance Optimization](../performance-optimization/SKILL.md) and its required reference before inspecting
runtime code. Tie each proposed optimization to an affected route and a measurement. Consider removable work,
existing Albucore primitives, allocation and conversion costs, and setup that can be shared across a batch.

## Documentation and tests

Use [Public docstring review](../docstring-deep-dive/SKILL.md) for reader-facing quality and
[Generated Transform Target Contracts](../../../docs/design/transform-target-contracts.md) for coverage.

- Register each public constructor mode, including mutually exclusive behavior.
- Derive target-profile applicability from declared capabilities and prerequisites.
- Keep focused tests for semantic properties the generated profiles cannot express.
- Check strict JSON transport, public reconstruction, fresh-data execution, and the declared replay strength.

## Report

For each finding, give severity, file and line, the affected public behavior, and evidence that demonstrates the issue.
Distinguish confirmed defects from benchmark hypotheses or design decisions. Report checks actually run and any
unresolved validation limits. If there are no actionable findings, say so.
