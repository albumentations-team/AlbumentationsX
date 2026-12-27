"""Tests for worker-aware seed functionality in Compose."""

import json
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import numpy as np
import pytest

import albumentations as A
from albumentations.core.random_utils import _derive_effective_seed, _RuntimeRngContext

try:
    import torch
    import torch.utils.data

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None
    _TORCH_AVAILABLE = False


class MockWorkerInfo:
    """Mock torch.utils.data.get_worker_info() response."""

    def __init__(self, id: int):
        self.id = id


if _TORCH_AVAILABLE:

    class TestDataset(torch.utils.data.Dataset):
        """Dataset for worker seed testing - must be at module level for pickling."""

        def __init__(self, transform):
            self.transform = transform
            self.worker_results = {}

        def __len__(self):
            return 10

        def __getitem__(self, idx):
            worker_info = torch.utils.data.get_worker_info()
            worker_id = worker_info.id if worker_info else -1

            img = np.zeros((10, 10, 3), dtype=np.uint8)
            img[:, :5] = 255

            result = self.transform(image=img)
            was_flipped = result["image"][0, 0, 0] == 0

            if worker_id not in self.worker_results:
                self.worker_results[worker_id] = []
            self.worker_results[worker_id].append((idx, was_flipped))

            return float(was_flipped)

    class SimpleDataset(torch.utils.data.Dataset):
        """Dataset for epoch diversity testing - must be at module level for pickling."""

        def __init__(self, transform):
            self.transform = transform
            self.data = [np.ones((10, 10, 3), dtype=np.uint8) * 255] * 4

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            image = self.data[idx].copy()
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented["image"]
            return float(np.sum(image))

    class DropoutPositionDataset(torch.utils.data.Dataset):
        """Dataset that exposes sampled dropout geometry for DataLoader RNG regression tests."""

        def __init__(self, *, use_compose: bool, seed: int | None = None):
            dropout = A.CoarseDropout(
                num_holes_range=(1, 1),
                hole_height_range=(0.25, 0.25),
                hole_width_range=(0.25, 0.25),
                fill=0,
                p=1.0,
            )
            if use_compose:
                self.transform = A.Compose([dropout], seed=seed)
            else:
                dropout.set_random_seed(seed)
                self.transform = dropout
            self.data = np.ones((64, 32, 32, 3), dtype=np.uint8) * 255

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            result = self.transform(image=self.data[idx])
            coords = np.argwhere(result["image"][:, :, 0] == 0)
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0) + 1
            return torch.tensor([y_min, x_min, y_max, x_max], dtype=torch.int64)

    class PipelinePairDataset(torch.utils.data.Dataset):
        """Crop positions from two unseeded pipelines and a `seed=0` one, whose worker seed is the unoffset one.

        The pipelines are built in the reverse of their use order, behind an unseeded one that is never used.
        """

        def __init__(self, *, use_compose: bool, build_in_worker: bool) -> None:
            self.use_compose = use_compose
            self.image = np.arange(64 * 64, dtype=np.float32).reshape(64, 64, 1)
            self.pipelines = None if build_in_worker else self._build_pipelines()

        def _build(self, seed: int | None) -> A.Compose | A.RandomCrop:
            crop = A.RandomCrop(16, 16, p=1.0)
            if self.use_compose:
                return A.Compose([A.OneOf([crop], p=1.0)], seed=seed)
            crop.set_random_seed(seed)
            return crop

        def _build_pipelines(self) -> list[A.Compose | A.RandomCrop]:
            _unused, second, first = self._build(None), self._build(None), self._build(None)
            return [first, second, self._build(0)]

        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int) -> torch.Tensor:
            if self.pipelines is None:
                self.pipelines = self._build_pipelines()
            return torch.tensor([float(pipeline(image=self.image)["image"][0, 0, 0]) for pipeline in self.pipelines])


def _fork_worker_context() -> str:
    if not _TORCH_AVAILABLE:
        pytest.skip("PyTorch not available")
    if sys.platform == "win32":
        pytest.skip("fork multiprocessing context is not available on Windows")
    if sys.platform == "darwin":
        pytest.skip("fork multiprocessing context is not supported for these tests on macOS")
    if "fork" not in torch.multiprocessing.get_all_start_methods():
        pytest.skip("fork multiprocessing context is not available")
    return "fork"


def _first_batches_across_epochs(
    dataset: "torch.utils.data.Dataset",
    *,
    generator_seed: int = 137,
    num_workers: int = 4,
    epochs: int = 3,
    persistent_workers: bool = False,
) -> list[list[list[int]]]:
    generator = torch.Generator()
    generator.manual_seed(generator_seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        generator=generator,
        multiprocessing_context=_fork_worker_context(),
    )

    first_batches = []
    if persistent_workers:
        for _epoch in range(epochs):
            for batch_index, batch in enumerate(loader):
                if batch_index == 0:
                    first_batches.append(batch.tolist())
        return first_batches

    for _epoch in range(epochs):
        first_batches.append(next(iter(loader)).tolist())
    return first_batches


def _assert_any_epoch_differs(first_batches: list[list[list[int]]]) -> None:
    unique_batches = {tuple(tuple(position) for position in batch) for batch in first_batches}
    assert len(unique_batches) > 1, f"All epochs produced identical dropout positions: {first_batches}"


def test_worker_seed_without_torch():
    """Test that worker seed functionality works when PyTorch is not available."""
    transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
        ],
        seed=137,
    )

    # Should work fine without PyTorch
    img = np.ones((100, 100, 3), dtype=np.uint8)
    result = transform(image=img)
    assert result["image"].shape == (100, 100, 3)


@pytest.mark.pytorch
@pytest.mark.skipif(
    "torch" not in sys.modules and not any("torch" in str(p) for p in sys.path),
    reason="PyTorch not available",
)
@pytest.mark.skipif(
    sys.platform in ["darwin", "win32"],
    reason="Multiprocessing test incompatible with spawn method used on macOS/Windows",
)
def test_worker_seed_with_torch():
    """Test worker seed functionality with PyTorch available."""
    # Test with worker-aware seed (now always enabled)
    transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
        ],
        seed=137,
    )

    dataset = TestDataset(transform)

    # Test 1: Verify different workers produce different results with same indices
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        num_workers=2,
        persistent_workers=True,  # Use persistent to ensure consistent worker assignment
        shuffle=False,
    )

    # Collect one epoch of data
    dataset.worker_results.clear()
    results = []
    for batch in loader:
        results.append(batch.item())

    # Check that different workers produced different patterns
    if len(dataset.worker_results) >= 2:
        # Get results from two different workers for the same indices
        worker_ids = list(dataset.worker_results.keys())
        if len(worker_ids) >= 2:
            worker0_results = dict(dataset.worker_results[worker_ids[0]])
            worker1_results = dict(dataset.worker_results[worker_ids[1]])

            # Find common indices processed by both workers
            common_indices = set(worker0_results.keys()) & set(worker1_results.keys())

            if len(common_indices) >= 2:
                # Workers should produce different results for at least some indices
                differences = sum(1 for idx in common_indices if worker0_results[idx] != worker1_results[idx])

                # With p=0.5, we expect roughly half to be different
                # But we'll accept any difference as proof of different seeds
                assert differences > 0, "Different workers produced identical results"


@pytest.mark.pytorch
@pytest.mark.skipif(
    "torch" not in sys.modules and not any("torch" in str(p) for p in sys.path),
    reason="PyTorch not available",
)
@pytest.mark.skipif(
    sys.platform in ["darwin", "win32"],
    reason="Multiprocessing test incompatible with spawn method used on macOS/Windows",
)
def test_dataloader_epoch_diversity():
    """Test that DataLoader produces different augmentations across epochs with worker-aware seed."""
    # Create transform with fixed seed (worker-aware seed is always enabled)
    transform = A.Compose(
        [
            A.RandomBrightnessContrast(p=1.0, brightness_range=(-0.3, 0.3)),
            A.HorizontalFlip(p=0.5),
            A.Rotate(angle_range=(-30, 30), p=0.5),
        ],
        seed=42,
    )

    dataset = SimpleDataset(transform=transform)

    # Test with persistent_workers=False
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        num_workers=2,
        persistent_workers=False,
    )

    # Collect data from multiple epochs
    epoch_data = []
    for _epoch in range(3):
        epoch_batch_sums = []
        for batch in dataloader:
            # Convert batch to list and sum all values
            batch_sum = float(torch.sum(batch))
            epoch_batch_sums.append(batch_sum)
        epoch_data.append(epoch_batch_sums)

    # Check that epochs produce different results
    # At least one epoch should differ from the others
    assert not (epoch_data[0] == epoch_data[1] == epoch_data[2]), (
        f"All epochs produced identical augmentations: {epoch_data}"
    )


@pytest.mark.pytorch
@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not available")
def test_unseeded_compose_dataloader_respawns_use_new_worker_seed():
    """Unseeded Compose should not replay identical dropout geometry when workers respawn."""
    first_batches = _first_batches_across_epochs(DropoutPositionDataset(use_compose=True))

    _assert_any_epoch_differs(first_batches)


@pytest.mark.pytorch
@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not available")
def test_unseeded_direct_transform_dataloader_respawns_use_new_worker_seed():
    """Direct BasicTransform usage should get the same worker RNG protection as Compose."""
    first_batches = _first_batches_across_epochs(DropoutPositionDataset(use_compose=False))

    _assert_any_epoch_differs(first_batches)


@pytest.mark.pytorch
@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not available")
def test_seeded_compose_dataloader_reproducible_with_same_torch_generator_seed():
    """Compose seed plus DataLoader generator seed should reproduce the worker-derived sequence."""
    first_run = _first_batches_across_epochs(
        DropoutPositionDataset(use_compose=True, seed=137),
        generator_seed=138,
    )
    second_run = _first_batches_across_epochs(
        DropoutPositionDataset(use_compose=True, seed=137),
        generator_seed=138,
    )

    assert first_run == second_run


@pytest.mark.pytorch
@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not available")
def test_seeded_compose_dataloader_seed_changes_child_random_params():
    """Changing Compose seed should change child transform params under the same worker seeds."""
    seed_137_batch = _first_batches_across_epochs(
        DropoutPositionDataset(use_compose=True, seed=137),
        generator_seed=140,
        epochs=1,
    )[0]
    seed_138_batch = _first_batches_across_epochs(
        DropoutPositionDataset(use_compose=True, seed=138),
        generator_seed=140,
        epochs=1,
    )[0]

    assert seed_137_batch != seed_138_batch


@pytest.mark.pytorch
@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not available")
def test_persistent_workers_advance_rng_across_epochs():
    """Persistent workers should keep advancing RNG instead of resetting to worker seed every call."""
    first_batches = _first_batches_across_epochs(
        DropoutPositionDataset(use_compose=True, seed=137),
        generator_seed=139,
        num_workers=2,
        persistent_workers=True,
    )

    _assert_any_epoch_differs(first_batches)


@pytest.mark.pytorch
@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not available")
@pytest.mark.parametrize("build_in_worker", [False, True])
@pytest.mark.parametrize("use_compose", [True, False])
def test_unseeded_pipelines_are_independent_and_reproducible_in_dataloader_workers(
    use_compose: bool,
    build_in_worker: bool,
) -> None:
    """Unseeded pipelines in one worker must not share a stream, and a seeded loader generator must repeat them."""

    def run() -> torch.Tensor:
        loader = torch.utils.data.DataLoader(
            PipelinePairDataset(use_compose=use_compose, build_in_worker=build_in_worker),
            batch_size=None,
            num_workers=2,
            multiprocessing_context="spawn",
            generator=torch.Generator().manual_seed(137),
        )
        return torch.stack(list(loader))

    first_run = run()
    first, second, seed_zero = first_run.unbind(dim=1)

    assert not torch.equal(first, second)
    assert torch.equal(first, seed_zero)
    assert torch.equal(first_run, run())


def _replay_before_crops(_worker_id: int, *, record: dict[str, Any], traced: bool, through_json: bool) -> None:
    if through_json:
        record = json.loads(json.dumps(A.ReplayCompose.to_json_ready(record)))
    replay = A.ReplayCompose.replay_with_trace if traced else A.ReplayCompose.replay
    replay(record, image=np.zeros((8, 8, 3), np.uint8))


@pytest.mark.pytorch
@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not available")
@pytest.mark.parametrize("traced", [False, True], ids=["replay", "replay_with_trace"])
@pytest.mark.parametrize("through_json", [False, True], ids=["plain", "json"])
def test_skipped_replay_preserves_first_worker_stream(traced: bool, through_json: bool) -> None:
    recorder = A.ReplayCompose([A.HorizontalFlip(p=0)], p=0.5, telemetry=False)
    record = recorder(image=np.zeros((8, 8, 3), np.uint8), invocation_seed=0)["replay"]
    assert not record["applied"]
    assert record["params"]["root_skipped"] is True

    loader = torch.utils.data.DataLoader(
        PipelinePairDataset(use_compose=True, build_in_worker=True),
        batch_size=None,
        num_workers=1,
        multiprocessing_context="spawn",
        generator=torch.Generator().manual_seed(137),
        worker_init_fn=partial(_replay_before_crops, record=record, traced=traced, through_json=through_json),
    )

    # Stream zero uses the unoffset worker seed, just like a pipeline with seed=0.
    first, second, seed_zero = torch.stack(list(loader)).unbind(dim=1)
    assert torch.equal(first, seed_zero)
    assert not torch.equal(first, second)


def test_concurrent_first_use_takes_one_worker_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = A.Compose([A.HorizontalFlip(p=0.5)])
    requests = []

    def slow_runtime_context(base_seed: int | None) -> None:
        requests.append(base_seed)
        # Widens the race window only; the assertion does not depend on timing when synchronization is atomic.
        time.sleep(0.05)

    monkeypatch.setattr("albumentations.core.invocation._get_runtime_rng_context", slow_runtime_context)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda _: pipeline(image=image), range(2)))

    assert requests == [None]


def test_compose_serialization():
    """Test that Compose serialization works properly."""
    # Test with worker-aware seed (always enabled)
    transform1 = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
        ],
        seed=137,
    )

    # Serialize and deserialize
    serialized = transform1.to_dict()

    # Test deserialization
    transform2 = A.from_dict(serialized)
    assert hasattr(transform2, "seed")
    assert transform2.seed == 137


def test_compose_serialization_preserves_base_seed_after_manual_random_state():
    """Manual RNG state should not rewrite the user seed that serialization exposes."""
    transform = A.Compose([A.HorizontalFlip(p=0.5)], seed=137)
    transform.set_random_state(np.random.default_rng(138), random.Random(139))

    serialized = transform.to_dict()

    assert serialized["transform"]["seed"] == 137


def test_derive_effective_seed():
    """Effective seeds should cleanly separate user seed from worker seed."""
    assert _derive_effective_seed(None, None) is None
    assert _derive_effective_seed(137, None) == 137
    assert _derive_effective_seed(None, 138) == 138
    assert _derive_effective_seed(137, 138) == 275
    assert _derive_effective_seed(2**32 - 1, 2) == 1


def test_unpickled_compose_resets_runtime_context():
    """Pickled Compose objects should re-sync against the worker context after unpickling."""
    transform = A.Compose([A.HorizontalFlip(p=0.5)], seed=137)
    trace_result = transform.run_with_trace(image=np.zeros((10, 10, 3), dtype=np.uint8))
    assert trace_result.records
    transform._rng_context = _RuntimeRngContext(worker_seed=138, effective_seed=275)

    restored = pickle.loads(pickle.dumps(transform))  # noqa: S301 - controlled round-trip in a test

    assert restored.seed == 137
    assert restored._base_seed == 137
    assert restored._rng_context is None


def test_unpickled_basic_transform_resets_runtime_context():
    """Pickled direct transforms should re-sync against the worker context after unpickling."""
    transform = A.CoarseDropout(p=1.0)
    transform._rng_context = _RuntimeRngContext(worker_seed=138, effective_seed=138)

    restored = pickle.loads(pickle.dumps(transform))  # noqa: S301 - controlled round-trip in a test

    assert restored._base_seed is None
    assert restored._rng_context is None


def test_manual_compose_random_state_disables_worker_sync(monkeypatch):
    """Explicit Compose RNG objects should stay under user control in worker contexts."""
    transform = A.Compose([A.HorizontalFlip(p=0.5)], seed=137)
    transform.set_random_state(np.random.default_rng(138), random.Random(139))
    original_random_generator = transform.random_generator
    monkeypatch.setattr(
        "albumentations.core.invocation._get_runtime_rng_context",
        lambda _base_seed: _RuntimeRngContext(worker_seed=140, effective_seed=277),
    )

    transform._sync_runtime_random_state()

    assert transform.random_generator is original_random_generator


def test_worker_seed_reservation_lives_only_at_compose_root(monkeypatch):
    """A Compose worker stream is created at the root without materializing a child owner."""

    def runtime_context(base_seed: int | None) -> _RuntimeRngContext:
        effective_seed = _derive_effective_seed(base_seed, 140)
        assert effective_seed is not None
        return _RuntimeRngContext(
            worker_seed=140,
            effective_seed=effective_seed,
        )

    monkeypatch.setattr("albumentations.core.invocation._get_runtime_rng_context", runtime_context)
    transform = A.Compose([A.HorizontalFlip(p=0.5)], seed=137)
    expected_root_context = _RuntimeRngContext(worker_seed=140, effective_seed=277)

    transform(image=np.zeros((8, 8, 3), dtype=np.uint8))
    child_transform = transform.transforms[0]

    assert transform._rng_context == expected_root_context
    assert not child_transform._rng_initialized


def test_compose_eagerly_prepares_only_its_root_rng_owner():
    """Pipeline construction pays root setup once while leaves stay dormant until direct use."""
    transform = A.Compose([A.HorizontalFlip(p=0.5)], seed=137)
    child_transform = transform.transforms[0]

    assert transform._rng_initialized
    assert not child_transform._rng_initialized

    transform(image=np.zeros((8, 8, 3), dtype=np.uint8))

    assert transform._rng_initialized
    assert not child_transform._rng_initialized


def test_manual_basic_transform_random_state_disables_worker_sync(monkeypatch):
    """Explicit direct-transform RNG objects should stay under user control in worker contexts."""
    transform = A.HorizontalFlip(p=0.5)
    transform.set_random_state(np.random.default_rng(138), random.Random(139))
    original_random_generator = transform.random_generator
    monkeypatch.setattr(
        "albumentations.core.invocation._get_runtime_rng_context",
        lambda _base_seed: _RuntimeRngContext(worker_seed=140, effective_seed=140),
    )

    transform._sync_runtime_random_state()

    assert transform.random_generator is original_random_generator


def test_deterministic_behavior_single_process():
    """Test that transforms are deterministic in a single process."""
    transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
        ],
        seed=137,
    )

    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    # Reset seed and get results
    results = []
    for _ in range(3):
        transform.set_random_seed(137)
        result = transform(image=img.copy())
        results.append(result["image"])

    # All results should be identical
    for i in range(1, len(results)):
        np.testing.assert_array_equal(results[0], results[i])


def test_deterministic_behavior_property():
    """Property test: same seed always produces same result for any image."""
    import hypothesis.strategies as st
    from hypothesis import given, settings
    from hypothesis.extra import numpy as npst

    @given(
        image=npst.arrays(
            dtype=np.uint8,
            shape=st.tuples(
                st.integers(20, 100),  # height
                st.integers(20, 100),  # width
                st.just(3),  # RGB channels
            ),
            elements=st.integers(0, 255),
        ),
        seed=st.integers(0, 10000),
    )
    @settings(max_examples=30, deadline=3000)
    def property_test(image, seed):
        transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
            ],
            seed=seed,
        )

        # Apply twice with same seed - must produce identical results
        transform.set_random_seed(seed)
        result1 = transform(image=image.copy())["image"]

        transform.set_random_seed(seed)
        result2 = transform(image=image.copy())["image"]

        np.testing.assert_array_equal(result1, result2)

    property_test()


def test_multiple_compose_instances():
    """Test that multiple Compose instances with same seed produce same results."""
    transform1 = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(angle_range=(-45, 45), p=0.5),
        ],
        seed=137,
    )

    transform2 = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(angle_range=(-45, 45), p=0.5),
        ],
        seed=137,
    )

    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    # Both should produce the same result
    result1 = transform1(image=img.copy())
    result2 = transform2(image=img.copy())

    np.testing.assert_array_equal(result1["image"], result2["image"])


def test_explicit_invocation_seed_is_sample_keyed_and_does_not_advance_the_worker_stream():
    image = np.full((32, 32, 3), 137, dtype=np.uint8)

    def make_compose() -> A.Compose:
        return A.Compose(
            [A.RandomBrightnessContrast(brightness_range=(-0.3, 0.3), contrast_range=(-0.3, 0.3), p=1.0)],
            seed=137,
        )

    expected_stream = make_compose()
    expected_first = expected_stream(image=image)["image"]

    compose = make_compose()
    first_explicit = compose(image=image, invocation_seed=1_000_001)["image"]
    second_explicit = compose(image=image, invocation_seed=1_000_001)["image"]
    different_explicit = compose(image=image, invocation_seed=1_000_002)["image"]
    first_worker_stream = compose(image=image)["image"]

    np.testing.assert_array_equal(first_explicit, second_explicit)
    assert not np.array_equal(first_explicit, different_explicit)
    np.testing.assert_array_equal(first_worker_stream, expected_first)
