"""Gamma plan ownership, CUDA launch arguments and fused execution boundaries."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from math import prod
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.utils.dlpack import from_dlpack

from albumentations.batch import GammaPlan, apply_gamma, gamma, sample_gamma

if TYPE_CHECKING:
    from types import ModuleType


@pytest.fixture
def cuda_kernels() -> ModuleType:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    module = gamma._cuda_module(device)
    if module is None or module._get_kernels(device) is None:
        pytest.skip("Requires a working CUDA NVRTC runtime")
    return module


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_gamma_replay_reads_current_plan_after_dlpack_write(device: str) -> None:
    values = torch.full((2, 1, 768, 1024), 0.5, device=device, dtype=torch.float16)
    plan = sample_gamma(batch_size=2, device=values.device, generator=torch.Generator(device=device), p=0)
    first = apply_gamma(values, plan)
    # DLPack shares storage but has its own version counter. A sampled skip can become an active row.
    from_dlpack(plan.exponents)[0] = 2
    replay = apply_gamma(values, plan)
    assert torch.all(first == 0.5) and torch.all(values == 0.5)
    assert torch.all(replay[0] == 0.25) and torch.all(replay[1] == 0.5)


def test_gamma_reentrant_map_preserves_outer_arguments() -> None:
    from albumentations.batch import _gamma_cuda

    outer, inner = torch.empty(2, dtype=torch.uint8), torch.empty(1, dtype=torch.uint8)
    handle = ctypes.c_void_p()

    def reenter(*args: Any) -> int:
        # The outer driver call has received pointers to its scalar arguments but has not read them yet.
        _gamma_cuda._launch_map(lambda *_: 0, handle, inner, inner, inner, 1, 1, 1, handle)
        assert ctypes.c_void_p.from_address(args[9][0]).value == outer.data_ptr()
        assert ctypes.c_uint64.from_address(args[9][3]).value == 2
        return 0

    driver = Mock(side_effect=reenter)
    _gamma_cuda._launch_map(driver, handle, outer, outer, outer, 2, 1, 1, handle)
    driver.assert_called_once()


def test_gamma_select_tail_on_current_stream(cuda_kernels: ModuleType) -> None:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        generator = torch.Generator(device="cuda").manual_seed(137)
        peer = generator.clone_state()
        powers = torch.empty(257, device="cuda").uniform_(1.25, 2, generator=peer)
        draws = torch.rand(257, device="cuda", generator=peer)
        # The only live thread in the second block must skip on equality.
        probability = draws[-1].item()
        assert 0 < probability < 1
        with patch.object(cuda_kernels, "_launch_select", wraps=cuda_kernels._launch_select) as launch:
            plan = sample_gamma(
                batch_size=257, device=powers.device, generator=generator, gamma_range=(125, 200), p=probability
            )
        expected = torch.where(draws < probability, powers, 1.0)
    stream.synchronize()
    launch.assert_called_once()
    assert launch.call_args.args[-2] == stream.cuda_stream
    assert torch.equal(plan.exponents, expected)
    assert torch.equal(generator.get_state(), peer.get_state())


@pytest.mark.parametrize("shape", [(4, 1, 768, 512), (4, 3, 5, 197, 137)])
@pytest.mark.parametrize("offset", [0, 1])
def test_gamma_half_tiles_on_current_stream(cuda_kernels: ModuleType, shape: tuple[int, ...], offset: int) -> None:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        ramp = torch.arange(prod(shape) + offset, device="cuda", dtype=torch.float32).remainder_(1024).div_(1023)
        values = ramp.half()[offset:].view(shape)
        powers = torch.tensor([0.01, 1.0, 1.37, 2.0], device="cuda", requires_grad=True)
        before = values.clone()
        with patch.object(cuda_kernels, "_launch_half", wraps=cuda_kernels._launch_half) as launch:
            result = apply_gamma(values.requires_grad_(), GammaPlan(powers))
    stream.synchronize()
    launch.assert_called_once()
    assert launch.call_args.args[-3] == stream.cuda_stream
    assert result.shape == values.shape and result.device == values.device and result.dtype == torch.float16
    assert not result.requires_grad and result.data_ptr() != values.data_ptr()
    assert torch.equal(before, values)
    assert torch.equal(result[1], values[1])
    exponents = np.array([0.01, 1.0, 1.37, 2.0], dtype=np.float32)
    np.testing.assert_array_equal(powers.detach().cpu().numpy(), exponents)
    exponents = exponents.reshape(4, *([1] * (values.ndim - 1)))
    expected = np.power(before.float().cpu().numpy(), exponents).astype(np.float16)
    np.testing.assert_array_max_ulp(result.cpu().numpy(), expected, maxulp=1)


@pytest.mark.parametrize(
    ("batch", "width", "eligible"), [(1, 2**20 - 1, False), (1, 2**20, True), (65535, 17, True), (65536, 17, False)]
)
def test_gamma_half_dispatch_boundaries(cuda_kernels: ModuleType, batch: int, width: int, eligible: bool) -> None:
    values = torch.full((batch, 1, 1, width), 0.25, dtype=torch.float16, device="cuda")
    plan = GammaPlan(torch.full((batch,), 0.5, device="cuda"))
    with patch.object(cuda_kernels, "_launch_half", wraps=cuda_kernels._launch_half) as launch:
        result = apply_gamma(values, plan)
    assert launch.call_count == int(eligible)
    assert torch.all(result == 0.5)


@pytest.mark.parametrize("case", ["negative-input", "negative-plan", "strided-plan"])
def test_gamma_half_portable_cases(cuda_kernels: ModuleType, case: str) -> None:
    values = torch.full((2, 1, 768, 1024), 0.25, dtype=torch.float16, device="cuda")
    powers = torch.full((2,), 0.5, device="cuda")
    if case == "negative-input":
        values = torch.ops.aten._neg_view.default(-values)
    elif case == "negative-plan":
        powers = torch.ops.aten._neg_view.default(-powers)
    elif case == "strided-plan":
        powers = torch.tensor([0.5, 1.0, 0.5, 1.0], device="cuda")[::2]
    with patch.object(cuda_kernels, "_launch_half") as launch:
        result = apply_gamma(values, GammaPlan(powers))
    launch.assert_not_called()
    assert torch.all(result == 0.5)


@pytest.mark.parametrize("blocks", [2**31 - 1, 2**31])
def test_gamma_new_kernels_grid_x_limit(blocks: int) -> None:
    from albumentations.batch import _gamma_cuda

    # Use metadata only. The first unsupported thread block must bypass even runtime preparation.
    half = torch.empty((1, 1, 1, blocks * 4096), device="meta", dtype=torch.float16)
    draws = torch.empty(blocks * 256, device="meta")
    with patch.object(_gamma_cuda, "_get_kernels", return_value=None) as prepare:
        assert _gamma_cuda.apply_half(half, draws[:1]) is None
        assert not _gamma_cuda.select_exponents(draws, draws, 0.5)
    assert prepare.call_count == (2 if blocks == 2**31 - 1 else 0)


def test_gamma_half_new_thread_and_forward_ad(cuda_kernels: ModuleType) -> None:
    # Kernel preparation happened on the main thread. The worker must use its own context and stream.
    values = torch.full((4, 1, 768, 512), 0.5, device="cuda", dtype=torch.float16)
    powers = torch.full((4,), 2.0, device="cuda")
    tangent = torch.ones_like(powers)
    torch.cuda.synchronize()

    def worker() -> None:
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(powers, tangent)
            result = apply_gamma(values, GammaPlan(dual))
            assert torch.autograd.forward_ad.unpack_dual(result).tangent is None
            assert torch.all(result == 0.25)

    with (
        patch.object(cuda_kernels, "_RAW_STREAM", None),
        patch.object(cuda_kernels, "_launch_half", wraps=cuda_kernels._launch_half) as launch,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pool.submit(worker).result(timeout=30)
    launch.assert_called_once()


def _selection_for_fixed_square(peer: torch.Generator) -> torch.Tensor:
    # A fixed exponent still consumes the uniform draw before the Bernoulli selection.
    torch.empty(16, device="cuda").uniform_(2, 2, generator=peer)
    return torch.rand(16, device="cuda", generator=peer) < 0.5


def test_gamma_select_and_half_share_setup_fallback(cuda_kernels: ModuleType) -> None:
    generator = torch.Generator(device="cuda").manual_seed(137)
    peer = generator.clone_state()
    values = torch.full((16, 1, 384, 256), 0.5, dtype=torch.float16, device="cuda")
    with (
        patch.object(cuda_kernels, "_KERNELS", {}),
        patch.object(cuda_kernels, "_load_into_cache", side_effect=cuda_kernels._RtcSetupError("compile")) as build,
    ):
        plan = sample_gamma(batch_size=16, device=values.device, generator=generator, gamma_range=(200, 200), p=0.5)
        build.assert_called_once()
        result = apply_gamma(values, plan)
        build.assert_called_once()
    selected = _selection_for_fixed_square(peer)
    assert torch.equal(generator.get_state(), peer.get_state())
    assert torch.equal(plan.exponents, torch.where(selected, 2.0, 1.0))
    assert torch.all(result == torch.where(selected, 0.25, 0.5).view(-1, 1, 1, 1))


@pytest.mark.parametrize("stage", ["_launch_select", "_launch_half"])
@pytest.mark.parametrize(("status", "error"), [(209, RuntimeError), (2, torch.cuda.OutOfMemoryError)])
def test_gamma_cuda_launch_error_and_retry(
    cuda_kernels: ModuleType, stage: str, status: int, error: type[Exception]
) -> None:
    values = torch.full((16, 1, 384, 256), 0.5, dtype=torch.float16, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(137)
    peer = generator.clone_state()

    def run() -> torch.Tensor:
        plan = sample_gamma(batch_size=16, device=values.device, generator=generator, gamma_range=(200, 200), p=0.5)
        return apply_gamma(values, plan)

    # A status that permits fallback during module setup must propagate once the driver starts launching.
    launch = getattr(cuda_kernels, stage)
    driver = Mock(return_value=status)
    with (
        patch.object(cuda_kernels, stage, side_effect=lambda _driver, *args: launch(driver, *args)),
        pytest.raises(error, match=f"status {status}"),
    ):
        run()
    driver.assert_called_once()
    # A launch failure happens after both draws. Retry must consume exactly one more pair.
    _selection_for_fixed_square(peer)
    assert torch.equal(generator.get_state(), peer.get_state())
    selected = _selection_for_fixed_square(peer)
    with patch.object(cuda_kernels, stage, wraps=launch) as retry:
        result = run()
        retry.assert_called_once()
    assert torch.equal(generator.get_state(), peer.get_state())
    assert torch.all(result == torch.where(selected, 0.25, 0.5).view(-1, 1, 1, 1))


@pytest.mark.parametrize("offset", [0, 4, 1])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("width", [16384, 16384 + 137])
@pytest.mark.parametrize("negative", [False, True])
def test_gamma_uint8_map_alignment_and_tail(
    cuda_kernels: ModuleType, offset: int, batch: int, width: int, negative: bool
) -> None:
    ramp = torch.arange(batch * width + offset, device="cuda", dtype=torch.int64).remainder_(256).to(torch.uint8)
    values = ramp[offset:].view(batch, 1, 1, width)
    if negative:
        values = torch.ops.aten._neg_view.default(values)
    powers = torch.tensor([1.0, 2.0, 0.5][:batch], device="cuda", dtype=torch.float32)
    expected = gamma._apply_uint8_portable(values, powers)
    with patch.object(cuda_kernels, "_launch_map", wraps=cuda_kernels._launch_map) as mapping:
        result = apply_gamma(values, GammaPlan(powers))
    mapping.assert_called_once()
    assert mapping.call_args.args[-1] == batch
    assert torch.equal(result, expected)


def test_gamma_uint8_map_grid_y_fallback_large_batch(cuda_kernels: ModuleType) -> None:
    batch = 65536
    values = torch.arange(batch, device="cuda", dtype=torch.int64).remainder_(256).to(torch.uint8).view(batch, 1, 1, 1)
    powers = torch.where(torch.arange(batch, device="cuda") % 2 == 0, 1.0, 2.0).to(torch.float32)
    expected = gamma._apply_uint8_portable(values, powers)
    with patch.object(cuda_kernels, "_launch_map", wraps=cuda_kernels._launch_map) as mapping:
        result = apply_gamma(values, GammaPlan(powers))
    mapping.assert_called_once()
    assert mapping.call_args.args[-1] == 1
    assert torch.equal(result, expected)


def test_gamma_local_initialized_tracks_device_mismatch(cuda_kernels: ModuleType) -> None:
    values = torch.full((4, 1, 512, 512), 0.25, device="cuda", dtype=torch.float16)
    powers = torch.full((4,), 0.5, device="cuda", dtype=torch.float32)
    index = values.get_device()
    cuda_kernels._LOCAL.initialized.add(index)
    # Simulate another device being current on this thread: the guard must enter and restore context.
    with (
        patch.object(cuda_kernels, "_CURRENT_DEVICE", return_value=index + 1),
        patch.object(torch.cuda, "device", wraps=torch.cuda.device) as guard,
    ):
        result = apply_gamma(values, GammaPlan(powers))
    guard.assert_called_once_with(index)
    assert index in cuda_kernels._LOCAL.initialized
    assert torch.all(result == 0.5)
