# NumPy and CPU Tensor Transform Routing

**Status:** Implemented

## Public behavior

`Compose` accepts NumPy arrays and plain CPU `torch.Tensor` values. Each target keeps the container supplied by the
caller: NumPy targets return as NumPy arrays, and Tensor targets return as Tensors. One call may mix containers across
targets.

`Compose` normalizes optional channel axes before transform dispatch. NumPy targets are channel-last; Tensor targets
are channel-first.

NumPy image operations preserve that explicit trailing channel throughout execution, including grayscale
intermediates. Channel reductions retain `C=1` with `keepdims=True` or a channel-preserving slice. Consumers rely on
this invariant and do not infer or reconstruct channels from dimension sizes. The owning kernel handles any native
backend representation at its boundary.

### Images and volumes

| Target | Container | Accepted by `Compose` | Inside `Compose` | Returned container |
| --- | --- | --- | --- | --- |
| `image` | NumPy | `H,W` or `H,W,C` | `H,W,C` | NumPy |
| `image` | Tensor | `H,W` or `C,H,W` | `C,H,W` | Tensor |
| `images` | NumPy | `N,H,W` or `N,H,W,C` | `N,H,W,C` | NumPy |
| `images` | Tensor | `N,C,H,W` | `N,C,H,W` | Tensor |
| `volume` | NumPy | `D,H,W` or `D,H,W,C` | `D,H,W,C` | NumPy |
| `volume` | Tensor | `C,D,H,W` | `C,D,H,W` | Tensor |
| `volumes` | NumPy | `N,D,H,W` or `N,D,H,W,C` | `N,D,H,W,C` | NumPy |
| `volumes` | Tensor | `N,C,D,H,W` | `N,C,D,H,W` | Tensor |

For video passed as `images`, `N=T`; the Tensor layout is `T,C,H,W`. Normal `DataLoader` collation produces
`B,T,C,H,W`. A model that consumes `B,C,T,H,W` performs that model-specific permutation after augmentation.

### Masks

| Target | Container | Accepted by `Compose` | Inside `Compose` |
| --- | --- | --- | --- |
| `mask` | NumPy | `H,W` or `H,W,C` | `H,W,C` |
| `mask` | Tensor | `H,W` or `C,H,W` | `C,H,W` |
| `masks` | NumPy | `N,H,W` or `N,H,W,C` | `N,H,W,C` |
| `masks` | Tensor | `N,H,W` or `N,C,H,W` | `N,C,H,W` |
| `mask3d` | NumPy | `D,H,W` or `D,H,W,C` | `D,H,W,C` |
| `mask3d` | Tensor | `D,H,W` or `C,D,H,W` | `C,D,H,W` |
| `masks3d` | NumPy | `N,D,H,W` or `N,D,H,W,C` | `N,D,H,W,C` |
| `masks3d` | Tensor | `N,D,H,W` or `N,C,D,H,W` | `N,C,D,H,W` |

Mask channels may hold categorical labels, independent binary planes, depth values, or another target-specific value.
Transforms apply masks only through their declared target methods.

### Vector fields

Vector fields have a required component axis. Unlike masks, their channels are ordered spatial components and their
values may be negative, exceed one, or contain NaN. Compose validates the component count and float16/float32 dtype at
the root. No image range scaling, clipping, or optional-channel insertion applies.

| Targets | NumPy layout | CPU Tensor layout | Components |
|---|---|---|---|
| `gradient`, `displacement`, `vector_field` | `(H,W,2)` | `(2,H,W)` | X, Y |
| `normal` | `(H,W,3)` | `(3,H,W)` | X, Y, Z |
| `gradient3d`, `displacement3d`, `vector_field3d`, `normal3d` | `(D,H,W,3)` | `(3,D,H,W)` | X, Y, Z |

One field target represents one field; there are no plural or collection field targets. `additional_targets` can pass a
second named field through the same single-field handler. Fields share the image or volume spatial axes, so shape checks
compare their `(H,W)` or `(D,H,W)` dimensions with the other active spatial targets.

For `volumes` and `masks3d`, one transform invocation samples its parameters once and reuses them across the
collection. `Affine3D` sends the collection to Albucore's batch resampling route with one shared grid.
`RandomGamma` applies its pointwise operation to the complete `volumes` array. `RandomBrightnessContrast` batches the
`N × D` slices while computing contrast means independently for each slice. Uint8 volumes with multiple channels retain
the faster per-slice LUT route. Other transforms can use the inherited per-item handler. The number of items in the two
collections may differ; `Compose` checks their shared `(D,H,W)` shape. The caller owns item-to-item alignment. These
targets do not add binding or temporal-sampling behavior.

### Optional-channel restoration

When a public input omits its channel axis, `Compose` adds a singleton axis before the first transform. It removes that
axis at the public boundary only when the result still has one channel.

```text
NumPy H,W  -> internal H,W,1 -> public H,W
Tensor H,W -> internal 1,H,W -> public H,W
```

A channel-changing transform keeps the resulting channel axis. For example, a NumPy `H,W` image transformed to RGB
returns as `H,W,3`.

Empty `Compose`, root `p=0`, skipped transforms, and `NoOp` return the original target object when no transform changes
it. Applied transforms do not guarantee storage identity, contiguity, strides, or aliasing.

For example, flips and crops return views of the input rather than copies. A flip view has negative strides, so
`torch.from_numpy(result)` raises `ValueError`, and OpenCV calls that write into the result with `dst=result` fail. A
crop view shares memory with the input, so writing into it changes the input. Call `np.ascontiguousarray(result)` before
such code. `ToTensorV2` and `ToTensor3D` already return contiguous Tensors that own their storage.

### Independent target containers

Container choice is per target:

```python
transform(image=numpy_image, mask=tensor_mask)
transform(image=tensor_image, mask=numpy_mask, bboxes=tensor_boxes)
```

Each returned target uses its own input container. `additional_targets` inherit the layout and container behavior of
their canonical target type.

### Bounding boxes and keypoints

Tensor `bboxes` and `keypoints` use two-dimensional `float32` matrices shaped as `N,K`. Their processors temporarily
use NumPy for preprocessing, filtering, and postprocessing, then restore Tensor output with the resulting row count.
NumPy annotations are two-dimensional `N,K` arrays and return as NumPy arrays; an empty set is `0,K`. Python lists and
tuples are rejected with `TypeError`; convert them with `np.asarray(..., dtype=np.float32)` first.

Annotation containers do not need to match image or mask containers.

## Tensor input boundary

AlbumentationsX accepts exact `torch.Tensor` instances with these properties:

- CPU device;
- `torch.strided` layout;
- `requires_grad=False`;
- a rank listed in the target tables;
- a dtype listed below.

Tensor subclasses and accelerator Tensors are rejected. Non-contiguous positive-stride Tensors are accepted; a helper
may materialize contiguous or writable storage when its kernel requires it.

| Target family | Accepted Tensor dtypes |
| --- | --- |
| `image`, `images`, `volume`, `volumes` | `torch.uint8`, `torch.float16`, `torch.float32` |
| `mask`, `masks`, `mask3d`, `masks3d` | `torch.uint8`, `torch.int16`, `torch.float16`, `torch.float32` |
| `gradient`, `displacement`, `vector_field`, `normal`, and 3D counterparts | `torch.float16`, `torch.float32` |
| `bboxes`, `keypoints` | `torch.float32` |

This table describes validation at the `Compose` boundary. An applied fallback uses the transform's existing NumPy
implementation and preserves the accepted dtype unless that transform's public contract intentionally changes it.

Complex, quantized, and floating Tensor dtypes other than `float16`/`float32` are rejected during root validation.
Full float16 transform coverage remains in progress; boundary acceptance does not establish every kernel's dtype support.
The Compose-level float16 matrix runs `tests/contracts/test_target_cluster_contract.py` and
`tests/contracts/test_image_range_contract.py` for NumPy and Tensor routes. These check target/dtype preservation and
range contracts; operation-specific numerical references and two-platform speed/memory acceptance remain separate.
Vector fields have their own generated target matrix: every 2D mode and every 3D constructor mode runs through NumPy and
CPU Tensor paths, with float16 all-valid, float32 sparse-NaN, and float16 sparse-NaN variants on every field mode.

## Execution model

### Ownership

| Layer | Responsibility |
| --- | --- |
| Root `Compose` | Validate Tensor inputs before sampling, add optional channels, and restore public rank |
| Annotation processors | Adapt Tensor bbox and keypoint matrices around the existing NumPy processor lifecycle |
| `BasicTransform` | Derive a native route from the invoked handler's annotations and own fallback conversion |
| Functional helpers and Albucore | Execute the selected NumPy or Tensor-aware operation |
| Concrete transform | Declare targets and implement transform semantics |

Nested `Compose`, `OneOf`, `SomeOf`, `Sequential`, and `ReplayCompose` nodes do not create representation boundaries.
Each applied leaf selects its own route.

`SelectiveChannelTransform` uses an image-only local fallback. When it applies to a Tensor image, it converts that
image to HWC NumPy for its existing channel-selection route and children, then restores a C,H,W Tensor before returning.
The outer `Compose` retains ownership of root normalization and annotation processors.

```mermaid
flowchart LR
    I["Canonical target values"] --> P{"Leaf applies?"}
    P -->|"No"| ID["Return unchanged values"]
    P -->|"Yes"| R{"Handler accepts Tensor?"}
    R -->|"Yes"| T["Run Tensor-aware lifecycle"]
    R -->|"No Tensor targets"| N["Run NumPy lifecycle directly"]
    R -->|"No"| B1["Convert this leaf's Tensor targets to NumPy"]
    B1 --> OLD["Run the existing NumPy lifecycle"]
    OLD --> B2["Restore converted targets to Tensor"]
```

### Root normalization

The root validates recognized Tensor targets and declared target-bearing metadata before it samples Compose
probability or transform parameters. It then adds optional channel axes and stores call-local restoration state.

Shape checks use logical spatial axes. A Tensor image and a NumPy image therefore report the same height and width even
though their channel axes differ.

Direct calls to a leaf transform bypass root normalization. Tensor targets passed directly to a leaf must already use
their canonical inside-`Compose` layout.

### Leaf-local fallback

For a call that contains no Tensor targets, `BasicTransform` enters the existing NumPy lifecycle directly.

For a Tensor call, the leaf collects only recognized Tensor targets that it dispatches or reads through
`targets_as_params`. A leaf runs directly only when every invoked handler accepts Tensor. Otherwise, it
converts those targets to canonical channel-last NumPy views, runs parameter extraction, sampling, target dispatch,
and output construction through the existing lifecycle, then restores the converted outputs to Tensor.

A skipped leaf performs no conversion. Two consecutive fallback leaves may each perform their own conversion pair.

### Native Tensor handlers

`BasicTransform` derives native execution from the handler selected for each target in `targets`. A handler is native
for Tensor input when its primary data argument includes `torch.Tensor`:

```python
def apply(
    self, image: NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor, **params: Any
) -> NDArray[np.uint8] | NDArray[np.float16] | NDArray[np.float32] | torch.Tensor: ...
```

A helper that preserves image dtype and container can use Albucore `ImageInputT`. A native handler can declare
`Annotated[ImageInputT, torch.Tensor]` so its generic signature retains the explicit Tensor capability marker.
`RandomGamma.apply` uses this image-only route; its other handlers keep their declared routes.

Handlers without a Tensor input annotation use the leaf-local NumPy fallback. This keeps the declaration with the code
that receives the value: no transform-level Tensor flags, target lists, channel lists, or adapters are needed. Tensor
contract tests execute the selected paths.

The inherited `volumes` and `masks3d` handlers check the single-item handler they invoke. That handler determines
whether the collection uses native Tensor execution or NumPy fallback, including calls through aliases and transforms
that declare only the collection target.

### Declared metadata

`targets_as_params` is the only transform-level declaration for auxiliary data. A transform does not define a separate
Tensor schema or Tensor adapter.

The base adapter handles Tensor values under those keys as follows:

- a direct Tensor parameter becomes a NumPy view with the same rank and dtype;
- a sequence of Tensor reference images uses the `image` layout conversion;
- standard target fields in donor records use their public target conversion, with `semantic_mask` treated as `mask`;
- direct Tensor fields with other names become NumPy views without layout changes; and
- nested containers below an unrecognized field remain unchanged.

This keeps crop coordinates, callback inputs, and custom auxiliary arrays under the transform's existing NumPy
contract. Standard spatial donor fields accept the same optional-channel forms as their public target family.

The fallback restores the original metadata container after the leaf invocation.

### `ToTensorV2` and `ToTensor3D`

`ToTensorV2` and `ToTensor3D` are NumPy-to-Tensor terminal transforms. They accept NumPy inputs only. They convert
2D and 3D field component axes to channel-first and preserve float16/float32 and NaN values. The base target
interface permits NumPy or Tensor outputs; concrete terminal handlers declare Tensor returns without untyped
intermediate overrides. Default NumPy batch handlers require array-producing callbacks. Collection identity handlers preserve
the caller's container and NumPy dtype in their return types.

When a Compose call contains any Tensor target, the presence of either terminal transform anywhere in the selectable
graph raises an error before probability or parameter sampling. Mixed-container calls follow the same rule.

### Conversion and storage

AX selects the target layout and calls the CPU bridge in `albucore.tensor_bridge`. Leaf fallback and annotation
processors preserve compatible views, including strided views. `ToTensorV2` and `ToTensor3D` request contiguous storage.
The bridge copies read-only arrays, normalizes foreign byte order, and materializes strides PyTorch cannot represent,
including negative strides on singleton axes. Compatible writable arrays can share storage.

Transforms must not modify caller input values in place. Applied outputs carry no public storage-sharing guarantee.

### Sampling, replay, and concurrency

Route state belongs to one invocation. It is not stored on the configured transform or Compose graph.

- Root validation happens before RNG consumption.
- Skipped transforms do not bridge data.
- Route selection happens before target-dependent sampling.
- Replay applies recorded parameters through the route selected for the replay input container.
- Tracing, applied-configuration capture, and overlapping calls use the same invocation-local state model.

## References

- [Generated Transform Target Contracts](transform-target-contracts.md)
- [Compose Serialization and Execution Tracing](compose-serialization-and-tracing.md)
- [Instance Binding](instance_binding.md)
- [PyTorch `Tensor.numpy`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.numpy.html)
- [PyTorch `torch.from_numpy`](https://docs.pytorch.org/docs/stable/generated/torch.from_numpy.html)
