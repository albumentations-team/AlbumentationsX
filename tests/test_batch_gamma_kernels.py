"""Gamma plan ownership, launch argument isolation and kernel grid limits."""

from __future__ import annotations

import ctypes
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
from torch.utils.dlpack import from_dlpack

from albumentations.batch import apply_gamma, sample_gamma


def test_gamma_replay_reads_current_plan_after_dlpack_write() -> None:
    device = "cpu"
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
