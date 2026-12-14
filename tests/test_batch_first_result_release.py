"""The first transformed item must not stay live after it is copied into a batch output."""

import gc
import weakref

import numpy as np
import pytest
import torch

from albumentations.core.transforms_interface import BasicTransform


def _owned_numpy(item: np.ndarray) -> np.ndarray:
    return item * np.float32(2.0)


def _owned_tensor(item: torch.Tensor) -> torch.Tensor:
    return item * 2.0


@pytest.mark.parametrize("batch_size", [2, 4, 16])
def test_apply_to_batch_releases_the_first_result_before_the_second_call(batch_size: int) -> None:
    batch = np.random.default_rng(137).random((batch_size, 8, 9, 3), dtype=np.float32)
    first_refs: list[weakref.ref] = []
    first_alive_during_second: list[bool] = []

    def apply_fn(item: np.ndarray) -> np.ndarray:
        if first_refs:
            gc.collect()
            first_alive_during_second.append(first_refs[0]() is not None)
        result = _owned_numpy(item)
        if not first_refs:
            first_refs.append(weakref.ref(result))
        return result

    result = BasicTransform._apply_to_batch(batch, apply_fn)

    np.testing.assert_array_equal(result, batch * np.float32(2.0), strict=True)
    assert first_alive_during_second == [False] * (batch_size - 1)


@pytest.mark.parametrize("batch_size", [2, 4, 16])
def test_apply_to_tensor_batch_releases_the_first_result_before_the_second_call(batch_size: int) -> None:
    batch = torch.rand(batch_size, 3, 8, 9)
    first_refs: list[weakref.ref] = []
    first_alive_during_second: list[bool] = []

    def apply_fn(item: torch.Tensor) -> torch.Tensor:
        if first_refs:
            gc.collect()
            first_alive_during_second.append(first_refs[0]() is not None)
        result = _owned_tensor(item)
        if not first_refs:
            first_refs.append(weakref.ref(result))
        return result

    result = BasicTransform._apply_to_tensor_batch(batch, apply_fn)

    torch.testing.assert_close(result, batch * 2.0, rtol=0, atol=0)
    assert first_alive_during_second == [False] * (batch_size - 1)


def test_apply_to_batch_single_item_keeps_a_view_of_the_first_result() -> None:
    batch = np.random.default_rng(137).random((1, 5, 6, 3), dtype=np.float32)
    produced: list[np.ndarray] = []

    def apply_fn(item: np.ndarray) -> np.ndarray:
        produced.append(_owned_numpy(item))
        return produced[0]

    result = BasicTransform._apply_to_batch(batch, apply_fn)

    assert result.shape == batch.shape
    assert np.shares_memory(result, produced[0])


def test_apply_to_batch_infers_the_shape_from_the_first_result_and_handles_empty_input() -> None:
    batch = np.random.default_rng(137).random((3, 6, 8, 3), dtype=np.float32)

    resized = BasicTransform._apply_to_batch(batch, lambda item: item[::2, ::2].copy())
    empty = BasicTransform._apply_to_batch(batch[:0], lambda item: item[::2, ::2].copy(), transform_empty_batch=True)

    assert resized.shape == (3, 3, 4, 3)
    assert empty.shape == (0, 3, 4, 3)
    assert BasicTransform._apply_to_tensor_batch(torch.zeros(0, 3, 4, 4), lambda item: item).shape == (0, 3, 4, 4)
