# Determinism and replay

Use a pipeline seed to repeat an experiment with the same execution setup. Use `invocation_seed` to repeat a
particular sample when worker assignment or call order changes. Save a replay record when you need the parameters
that were actually applied.

These guarantees assume the same configured graph, input values and target metadata, library revision, dependencies,
platform, and supported execution path. Custom transforms and callbacks must obey the same sampling contract.
For callbacks that call other transforms directly, also [match each helper's state](#calling-a-transform-from-lambda).

Transforms and containers that are part of the graph draw from the pipeline's streams, including `self.py_random` and
`self.random_generator` inside a custom transform. Any other object, such as a transform that a custom method or a
callback holds and calls, draws from its own streams. Plain, traced and parameter-saving calls follow the same rule.

## Repeat an ordered sequence

`Compose(seed=137)` owns its Python and NumPy random sources. Global `random.seed()` and `np.random.seed()` do not
control them. With the same graph, seed, inputs, and ordered calls on the same execution thread, two fresh pipelines
produce the same sampled decisions and outputs. Calling one pipeline repeatedly advances its stream.
`set_random_seed(137)` resets that stream. Outside DataLoader workers, an unseeded pipeline has no reproducibility
guarantee.

```python
import numpy as np
import albumentations as A


def make_pipeline():
    return A.Compose(
        [A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=0.7)],
        seed=137,
    )


image = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
first, second = make_pipeline(), make_pipeline()
initial = first(image=image)["image"]
np.testing.assert_array_equal(initial, second(image=image)["image"])
for _ in range(3):
    np.testing.assert_array_equal(first(image=image)["image"], second(image=image)["image"])
first.set_random_seed(137)
np.testing.assert_array_equal(first(image=image)["image"], initial)
```

Nested `Compose`, `ReplayCompose`, `OneOf`, `SomeOf`, `RandomOrder`, `OneOrOther`, `Sequential`, and
`SelectiveChannelTransform` share the enclosing invocation's random sources. A child seed does not create an
independent stream while that child runs inside a configured parent. A separate public `Compose(...)` call made by
custom code opens a separate root invocation.

Work scheduled during a call can inherit a copy of its Python context. If that work starts after the call returns
or raises, an augmentation validates its own inputs and uses its own random sources and observers. It cannot resume
the completed call through the copied context. Calling the same configured pipeline again still advances its stream.

### Calling a transform from Lambda

A transform called directly by a `Lambda` target function uses its own stream, including when the outer
pipeline is traced or saves applied parameters. For example, putting a `OneOf` in the list passed to
`Compose` makes the pipeline choose the branch. Calling it from Python as below makes the selector choose
from its own stream. Only the configured Lambda and its parent appear in the outer trace.

```python
import albumentations as A
import numpy as np

image = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
selector = A.OneOf([A.HorizontalFlip(p=1), A.NoOp(p=1)], p=1)
selector.set_random_seed(271)


def select(image, **params):
    return selector(image=image)["image"]


pipeline = A.Compose([A.Lambda(image=select, p=1)], seed=137)
result = pipeline.run_with_trace(image=image)
assert [record.node_path for record in result.records] == [(0,), ()]
```

The outer `invocation_seed` controls configured draws. The selector continues across calls, including retries.
To repeat the whole result, start from equivalent helper state and make the same calls in the same order.

A callback receives already encoded boxes or keypoints. A directly called helper can use the active box type
and label mappings on those rows. Even a direct `Lambda(image=inner)` called with only the image receives
`bbox_type="obb"` in `inner` when the outer callback holds oriented boxes. It can pass those captured rows to a
flip. For a separate sample with its own annotation format or labels, call a separate `Compose`.

### Reading a direct helper's result

Inside Lambda, `helper.params` and `helper.applied_config` (also available through `get_applied_params()` and
`get_applied_config()`) read the latest completed call for helpers that have entered direct execution.
A later callback on the same invocation follows the same rule. A skip yields empty dictionaries. If another
call replaces or clears the completed result, a missing helper reads empty too. An argument error before
entry leaves the preceding result alone.

Suppose a callback calls `flip(image=large)`, then a deterministic `Lambda(image=inner, p=1)` directly.
On the fast path, `inner` can still read the large shape. If it calls `flip(image=small)` and raises, catching
that error reveals the small shape. A successful return instead publishes the Lambda's own result. A call
requiring a full invocation, such as a probabilistic Lambda, clears the completed result on failure. Its
successful return can include several external helper results. A tracing or recording root retains each
successful external result for observers, while a configured occurrence of the same object keeps its own
record.

For example, configure a flip before Lambda and reuse that flip in a second pipeline called from Lambda.
When the second pipeline calls the flip directly for the first time and it skips, the next callback reads
empty dictionaries. The configured flip can still have applied. A plain inner pipeline eligible for execution
without activation can leave its last direct result available. An inner pipeline that must add a channel axis
to an HW input always activates and completes its own invocation.

A synchronous trace observer between two Lambdas reads the active root. Its own direct transform calls
use those transforms' own streams, including a transform that is also part of the graph, so observing a call does
not change its output. If the first Lambda calls a flip and the observer calls a separate pipeline or
catches a rejected trace, the second Lambda can still read the flip's result. The observer restores the
completed result when it returns. Doing the same work inside the first Lambda can clear that result.

If a helper copies its Python context, the copy loses access to that helper's invocation as soon as the helper
returns or raises. This holds even while the surrounding Lambda is still running.

## Repeat a sample independently of call order

`pipeline(..., invocation_seed=137)` creates isolated sources for that call. Reusing that seed with the same graph
and input repeats the configured draws, regardless of intervening calls. It leaves the configured stream alone.
The same option is available on `ReplayCompose` and `run_with_trace()`.

```python
import numpy as np
import albumentations as A

image = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
pipeline = A.Compose([A.RandomBrightnessContrast(p=1.0)], seed=137)
expected = pipeline(image=image, invocation_seed=137)["image"]
pipeline(image=image)
actual = pipeline(image=image, invocation_seed=137)["image"]
np.testing.assert_array_equal(actual, expected)
pipeline.set_random_seed(137)
pipeline(image=image, invocation_seed=137)
after_explicit_call = pipeline(image=image)["image"]
pipeline.set_random_seed(137)
np.testing.assert_array_equal(after_explicit_call, pipeline(image=image)["image"])
```

Choose the seed from stable sample identity. Include experiment seed, epoch, sample ID, and view ID when those should
produce different augmentation. Avoid Python's process-randomized `hash()`, arrival order, and worker ID. For example,
`int(np.random.SeedSequence([137, epoch, sample_id, view_id]).generate_state(1, dtype=np.uint64)[0])` gives a stable
integer key for non-negative integer fields. Persist the mapping along with the experiment configuration.

```mermaid
flowchart LR
    K["Experiment, epoch, sample ID, view ID"] --> S["Stable integer invocation_seed"]
    S --> C["Compose invocation"]
    I["Input and configured policy"] --> C
    C --> O["Sampled decisions and augmented targets"]
```

## PyTorch DataLoader workers

For ordinary calls, each worker combines the pipeline seed with its PyTorch worker seed and maintains a local
stream. Seed the loader's `generator` as well as `Compose`. Reproducibility requires the same worker count,
persistence setting, sampler order, batch assignment, and ordered calls. Global seeds alone do not establish this
contract. Do not reset every worker's pipeline to an identical manual RNG state.

Unseeded pipelines in the same worker, such as two views built with separate `Compose` objects, draw from separate
streams. They are numbered in the order of their first use in that worker, so a seeded loader `generator` repeats them
only if that order repeats. Pipelines given the same explicit `seed` share a sequence, as they do without workers.

Persistent workers keep advancing their streams between epochs. Respawned workers receive new worker seeds from
the loader generator. Recreating the same loader configuration with a freshly seeded generator reproduces its
sequence; merely starting another epoch does not restart augmentation.

Changing `num_workers` can change ordinary augmentations. This is the expectation reported in
[#81](https://github.com/albumentations-team/AlbumentationsX/issues/81). For worker-count-independent sample identity,
pass a stable `invocation_seed` in `Dataset.__getitem__`. Pass the epoch as part of each sample request: changing an
attribute on the parent dataset does not update copies already held by persistent worker processes.

Save this example as a Python file and run it. The guard and module-level dataset make it compatible with `spawn`.

```python
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import albumentations as A


class Images(Dataset):
    def __init__(self):
        self.pipeline = A.Compose([A.RandomBrightnessContrast(p=1.0)], seed=137)

    def __len__(self):
        return 8

    def __getitem__(self, request):
        epoch, sample_id = divmod(request, len(self))
        seed = int(np.random.SeedSequence([137, epoch, sample_id]).generate_state(1, dtype=np.uint64)[0])
        image = np.full((24, 32, 3), 137, dtype=np.uint8)
        return self.pipeline(image=image, invocation_seed=seed)["image"]


def collect(num_workers):
    dataset = Images()
    requests = list(range(len(dataset)))
    loader = DataLoader(
        dataset,
        sampler=requests,
        batch_size=4,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        multiprocessing_context="spawn" if num_workers else None,
        generator=torch.Generator().manual_seed(137),
    )
    epochs = []
    for epoch in range(2):
        requests[:] = range(epoch * len(dataset), (epoch + 1) * len(dataset))
        epochs.append(torch.cat(list(loader)).numpy())
    return np.stack(epochs)


if __name__ == "__main__":
    np.testing.assert_array_equal(collect(0), collect(2))
```

This controls augmentation only. Dataset decoding, external random code, samplers, model operations, and distributed
training have their own reproducibility requirements.

## Concurrent calls

Concurrent calls on one configured pipeline keep execution state isolated. Each execution thread advances a private
stream; the configuring thread uses its original stream. Scheduling determines which other thread first reserves
each derived stream. Neither caller-to-stream assignment nor a worker-count-independent order is promised.
Use explicit sample keys when results must survive a different schedule. Do not reseed or mutate the configured
graph while calls are running.

```python
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import albumentations as A

image = np.full((24, 32, 3), 137, dtype=np.uint8)
pipeline = A.Compose([A.RandomBrightnessContrast(p=1.0)], seed=137)


def augment(seed):
    return pipeline(image=image, invocation_seed=seed)["image"]


seeds = [137, 138, 139]
expected = [augment(seed) for seed in seeds]
with ThreadPoolExecutor(max_workers=2) as executor:
    actual = list(executor.map(augment, reversed(seeds)))
for first, second in zip(expected, reversed(actual), strict=True):
    np.testing.assert_array_equal(first, second)
```

## Failure and stream consumption

Root input validation runs before random probability or sampling draws. Rejected input containers, ranks, aligned
shapes, and root annotation formats therefore do not advance the configured stream. Creating an invocation does
not necessarily reserve or draw from its lazy RNG sources. A deterministic no-op need not consume randomness.

```python
import numpy as np
import albumentations as A

image = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
pipeline = A.Compose([A.RandomBrightnessContrast(p=1.0)], seed=137)
reference = A.Compose([A.RandomBrightnessContrast(p=1.0)], seed=137)
try:
    pipeline(image=np.zeros((3,), dtype=np.uint8))
except TypeError:
    pass
else:
    raise AssertionError("Invalid image rank was accepted")
np.testing.assert_array_equal(pipeline(image=image)["image"], reference(image=image)["image"])
```

An execution failure preserves every draw already consumed; there is no RNG rollback. This includes failures in a
custom sampler, target handler, callback, or later execution validation. Retrying an ordinary call therefore need
not repeat the failed sample. Retrying with the same explicit `invocation_seed` restarts that sample's isolated
random sources, provided the input and configuration are unchanged. Direct helpers in Lambda retain the draws
they consumed. A failed pipeline publishes no partial applied observation. See the [validation contract](validation.md)
for rejection behavior.

## Choose the persistence contract

Replay records configured visits. Even when a nested ReplayCompose and a callback share a flip, calling it
directly leaves the configured visit intact. A flat deterministic transform called directly still expects its
save key (normally `replay`) in the supplied data. Outer replay cannot reproduce private choices made by
arbitrary Python callbacks.

| Mechanism | What it saves | What it reproduces |
| --- | --- | --- |
| Constructor serialization: `A.to_dict` / `A.from_dict`, JSON, YAML | Configured stochastic graph and seed | A fresh configured sequence under the same execution setup; it does not save the current stream position |
| `ReplayCompose` | Parameters and applied/skipped decisions for one call | That invocation on compatible input targets, without resampling |
| Applied configuration: `save_applied_params=True` and `Compose.from_applied_transforms` | Realized constructor policy for applied transforms | A runnable reconstructed policy; exactness depends on the registered transform case |

`ReplayCompose` preserves repeated children, skipped visits, execution order, and each visit's sampled parameters in
`SomeOf` and `RandomOrder`. Selectors, including `OneOf` and `OneOrOther`, store visit metadata in their existing
`params` dictionary as `visits`; the configured child pool remains constructor policy. A child entry under a selector
reads `applied: true` if the selector ran it, while its parameters stay in `visits`. Nested selectors and selective
channel scopes use the same invocation recording path. Replay does not sample probabilities or parameter values.

A record holds sampled values as they are, NumPy arrays included. `ReplayCompose.to_json_ready(record)` returns a copy
that `json.dumps` accepts, with arrays, scalars, tuples, `bytes` and non-string keys marked by `__replay_type__`;
`ReplayCompose.replay` takes either form. A value of any other type, such as a tensor that a custom transform samples
or a custom label object, is kept as is, and such a record needs `pickle`.

Each repeated visit retains its own parameter payload. Dense sampled arrays therefore make record size grow with
the number of visits. Replay traces use `skipped_replay` for direct leaf replay skips. Skipped `Compose` and
`SelectiveChannelTransform` subtrees can use `skipped_probability`.

Both `replay` and `replay_with_trace` honor the root decision. When the root skips, the record has
`applied=False` and `params["root_skipped"]=True`. Replay validates the new inputs and returns their original
targets. When the root runs, including through `force_apply=True`, the record has `applied=True` even if
every child skips. Annotation processors can then remove a box below `min_area` and its label.

Older records can have `applied=False` in either case. If the root has `p < 1`, `applied=False` and no
`root_skipped` marker, both replay methods issue a `UserWarning` and run the root as earlier versions did.
This can filter annotations that the original call kept. Capture a new record for exact replay.
An older record with `p=1` or `applied=True` runs without this warning.

Upgrade replay readers before writing records with `root_skipped`. Older readers, including 2.7.6,
can silently run a skipped root and filter out boxes and labels that the original call kept.
If you roll back, keep records with this marker away from readers that do not honor it.

Older records without `visits` remain readable with their original applied-child interpretation. A historical record
that omitted repeated visits or random order cannot recover that missing information; capture a new record for an
exact replay of those routes. Constructor serialization is unchanged.

```python
import json
import numpy as np
import albumentations as A

image = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
pipeline = A.Compose([A.HorizontalFlip(p=0.5)], seed=137)
restored = A.from_dict(json.loads(json.dumps(A.to_dict(pipeline))))
np.testing.assert_array_equal(pipeline(image=image)["image"], restored(image=image)["image"])

replay_pipeline = A.ReplayCompose([A.HorizontalFlip(p=0.5)], seed=137)
sample = replay_pipeline(image=image)
stored = json.dumps(A.ReplayCompose.to_json_ready(sample["replay"]))
replayed = A.ReplayCompose.replay(json.loads(stored), image=image)
np.testing.assert_array_equal(sample["image"], replayed["image"])

recorded = A.Compose([A.HorizontalFlip(p=1.0)], seed=137, save_applied_params=True)(image=image)
record = json.loads(json.dumps(recorded["applied_transforms"]))
applied = A.Compose.from_applied_transforms(record)
np.testing.assert_array_equal(recorded["image"], applied(image=image)["image"])
```

Pickle is a Python process transport, used by spawned workers, rather than a portable experiment format.
Process-local locks and thread reservations are rebuilt on unpickling; automatic sources synchronize with the
receiving DataLoader worker seed. Persist sample keys or replay records for durable sample identity.

## Version and exactness boundary

A seed is not a promise of identical random sequences across releases, changed graphs, dependency versions,
platforms, dtypes, or backend routes. Pin the environment and preserve input data when comparing exact outputs.
Interpolation and numerical kernels can change pixels even when sampled parameters agree.

Cross-version exact output stability applies only to cases registered with an exact stability contract, within
that contract's declared environment. Replay and applied-configuration cases declare their own strength; see the
[applied-configuration contracts](design/applied-config-replay-contracts.md) and
[correctness contracts](maintaining/correctness-contracts.md). No general cross-platform bitwise guarantee is made.

The [composition audit and CI evidence](maintaining/determinism-audit.md) map these guarantees to permanent tests.
