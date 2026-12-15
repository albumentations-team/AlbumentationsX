"""Behavior and CUDA contracts for batch D4 symmetries."""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

import albumentations.batch.d4 as d4_module
from albumentations.augmentations.geometric import _functional_images as fgeometric
from albumentations.batch import D4_ELEMENTS, D4Element, D4Plan, apply_d4, sample_d4

CPU = torch.device("cpu")


def _draw(batch_size: int, **arguments: Any) -> D4Plan:
    return sample_d4(batch_size=batch_size, device=CPU, generator=torch.Generator().manual_seed(137), **arguments)


@pytest.mark.parametrize(("index", "element"), list(enumerate(D4_ELEMENTS)))
@pytest.mark.parametrize("channels", [1, 3, 5])
def test_every_element_matches_the_single_image_albumentations_function(
    index: int, element: D4Element, channels: int
) -> None:
    images = torch.randint(0, 256, (3, channels, 6, 6), dtype=torch.uint8)
    result = apply_d4(images, D4Plan(torch.full((3,), index)))
    for row in range(3):
        expected = fgeometric.d4(np.ascontiguousarray(images[row].permute(1, 2, 0).numpy()), element)
        np.testing.assert_array_equal(result[row].permute(1, 2, 0).numpy(), expected)


def test_each_sample_uses_its_own_element_and_the_input_is_not_modified() -> None:
    images = torch.arange(8 * 4 * 4, dtype=torch.float32).reshape(8, 1, 4, 4)
    original = images.clone()
    result = apply_d4(images, D4Plan(torch.arange(8)))
    assert torch.equal(images, original)
    assert torch.equal(result[0], images[0])
    for index in range(1, 8):
        single = apply_d4(images[index : index + 1], D4Plan(torch.tensor([index])))
        assert torch.equal(result[index : index + 1], single)
        assert not torch.equal(result[index], images[index])


@pytest.mark.parametrize("shape", [(3, 2, 5, 5), (4, 5, 5), (2, 2, 3, 4, 4)])
def test_the_last_two_axes_are_transformed_for_any_rank(shape: tuple[int, ...]) -> None:
    values = torch.rand(shape)
    result = apply_d4(values, D4Plan(torch.tensor([1, 7, 5, 3])[: shape[0]]))
    assert torch.equal(result[0], values[0].rot90(1, (-2, -1)))
    assert torch.equal(result[1], values[1].transpose(-2, -1))


def test_sampling_is_reproducible_covers_every_element_and_honors_the_subset() -> None:
    assert torch.equal(_draw(32).elements, _draw(32).elements)
    assert set(_draw(500).elements.tolist()) == set(range(8))
    rotations = _draw(500, elements=("e", "r90", "r180", "r270"))
    assert set(rotations.elements.tolist()) == {0, 1, 2, 3}
    assert set(_draw(50, elements=("h",)).elements.tolist()) == {6}


@pytest.mark.parametrize(("p", "identity"), [(0.0, True), (1.0, False)])
def test_probability_extremes_select_none_or_all(p: float, identity: bool) -> None:
    elements = _draw(200, p=p).elements
    assert bool((elements == 0).all()) is identity
    if not identity:
        assert bool((elements > 0).any())


@pytest.mark.parametrize("arguments", [{"batch_size": 0}, {"elements": ()}, {"elements": ("x",)}, {"p": 1.5}])
def test_sampling_rejects_invalid_arguments(arguments: dict[str, Any]) -> None:
    keyword: dict[str, Any] = {"batch_size": 2, "device": CPU, "generator": torch.Generator()} | arguments
    with pytest.raises(ValueError, match="D4"):
        sample_d4(**keyword)


@pytest.mark.parametrize(
    ("values", "elements"),
    [
        (torch.zeros(2, 1, 4, 5), torch.zeros(2, dtype=torch.long)),
        (torch.zeros(2, 4), torch.zeros(2, dtype=torch.long)),
        (torch.zeros(2, 1, 4, 4), torch.zeros(3, dtype=torch.long)),
        (torch.zeros(2, 1, 4, 4), torch.zeros(2)),
    ],
)
def test_apply_rejects_unsupported_inputs(values: torch.Tensor, elements: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="D4"):
        apply_d4(values, D4Plan(elements))


@pytest.mark.parametrize("elements", [[0, 8], [-1, 0]])
def test_apply_rejects_element_indices_outside_the_group(elements: list[int]) -> None:
    with pytest.raises(ValueError, match="D4"):
        apply_d4(torch.zeros(2, 1, 4, 4), D4Plan(torch.tensor(elements)))


def test_empty_batches_pass_through() -> None:
    assert apply_d4(torch.zeros(0, 1, 4, 4), D4Plan(torch.zeros(0, dtype=torch.long))).shape == (0, 1, 4, 4)


def test_cpu_batches_never_reach_the_cuda_kernel() -> None:
    with patch.object(d4_module, "_cuda_module") as module:
        apply_d4(torch.zeros(2, 1, 4, 4), _draw(2))
    module.assert_not_called()


@pytest.fixture(scope="module")
def triton_cuda() -> None:
    if (
        sys.platform != "linux"
        or not torch.cuda.is_available()
        or torch.version.cuda is None
        or torch.cuda.get_device_capability() < (8, 0)
    ):
        pytest.skip("Requires Linux and a CUDA GPU with compute capability 8.0 or higher.")
    pytest.importorskip("triton")


def _unfused(values: torch.Tensor, plan: D4Plan) -> torch.Tensor:
    with patch.object(d4_module, "_cuda_module", return_value=None):
        return apply_d4(values, plan)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    "dtype",
    [torch.uint8, torch.int16, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
@pytest.mark.parametrize("shape", [(1, 3, 1, 1), (9, 3, 5, 5), (16, 3, 64, 64), (4, 2, 3, 9, 9), (7, 33, 33)])
def test_cuda_matches_the_unfused_path(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    values = (torch.rand(shape, device="cuda") * 100).to(dtype)
    plan = sample_d4(
        batch_size=shape[0],
        device=torch.device("cuda"),
        generator=torch.Generator(device="cuda").manual_seed(137),
    )
    cuda = pytest.importorskip("albumentations.batch._d4_cuda")
    with patch.object(cuda, "d4", wraps=cuda.d4) as fused:
        actual = apply_d4(values, plan)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(values, plan))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("index", range(8))
def test_cuda_every_element_matches_the_reference(index: int) -> None:
    values = torch.randint(0, 255, (5, 3, 17, 17), device="cuda", dtype=torch.uint8)
    plan = D4Plan(torch.full((5,), index, device="cuda"))
    assert torch.equal(apply_d4(values, plan), _unfused(values, plan))


@pytest.mark.usefixtures("triton_cuda")
def test_cuda_allocates_only_the_result() -> None:
    values = torch.randint(0, 255, (16, 3, 128, 128), device="cuda", dtype=torch.uint8)
    plan = sample_d4(
        batch_size=16,
        device=torch.device("cuda"),
        generator=torch.Generator(device="cuda").manual_seed(137),
    )
    apply_d4(values, plan)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = apply_d4(values, plan)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= result.numel() * result.element_size() + 4096


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(("elements", "valid"), [([0, 7, 3], True), ([8, 0, 1], False), ([0, 1, -1], False)])
def test_cuda_reports_elements_outside_the_group_through_a_device_assertion(elements: list[int], valid: bool) -> None:
    values = torch.zeros((3, 1, 8, 8), device="cuda", dtype=torch.uint8)
    cuda = pytest.importorskip("albumentations.batch._d4_cuda")
    with patch.object(cuda.torch, "_assert_async") as assertion:
        apply_d4(values, D4Plan(torch.tensor(elements, device="cuda")))
    torch.cuda.synchronize()
    assertion.assert_called_once()
    assert bool(assertion.call_args.args[0].item()) is valid


@pytest.mark.usefixtures("triton_cuda")
def test_cuda_falls_back_on_compilation_failure_and_for_strided_inputs() -> None:
    values = torch.randint(0, 255, (4, 3, 8, 16), device="cuda", dtype=torch.uint8)
    plan = D4Plan(torch.tensor([1, 2, 5, 7], device="cuda"))
    cuda = pytest.importorskip("albumentations.batch._d4_cuda")
    error = cuda.COMPILATION_ERRORS[0](None, None, "Unable to compile")
    with patch.object(cuda, "d4", side_effect=error) as fused:
        actual = apply_d4(values[:, :, :8, :8], plan)
    fused.assert_not_called()
    assert torch.equal(actual, _unfused(values[:, :, :8, :8], plan))
    square = values[..., :8].contiguous()
    with patch.object(cuda, "d4", side_effect=error) as fused:
        actual = apply_d4(square, plan)
    fused.assert_called_once()
    assert torch.equal(actual, _unfused(square, plan))
