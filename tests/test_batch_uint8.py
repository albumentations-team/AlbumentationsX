"""Independent CPU oracles and sampling contracts for collated uint8 images."""

from __future__ import annotations

import ctypes
import errno
import math
import random
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from threading import local
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode

import albumentations as A
from albumentations import batch
from albumentations.batch import _flip_rtc, _sampling
from albumentations.batch import _solarize_cuda as cuda
from tests.helpers.tensor_memory import assert_cuda_output_only, report_cuda_peak

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
_NVIDIA = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="NVIDIA CUDA required")
_OPERATIONS = ("solarize", "posterize", "invert")
_CODES = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=_CUDA)])
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


def _sample(name: str, generator: torch.Generator, size: int, **kwargs: Any) -> Any:
    return getattr(batch, f"sample_{name}")(batch_size=size, generator=generator, device=generator.device, **kwargs)


def test_every_solarize_threshold_matches_the_cpu_curve(device: torch.device) -> None:
    thresholds = torch.arange(256, dtype=torch.int16, device=device)
    images = torch.arange(256, dtype=torch.uint8, device=device).repeat(256, 1).view(256, 1, 16, 16)
    expected = []
    rng = torch.Generator(device=device).manual_seed(137)
    sampled = []
    for code in range(256):
        bounds = (code / 255, code / 255)
        expected.append(A.Solarize(threshold_range=bounds, p=1)(image=_CODES)["image"])
        plan = batch.sample_solarize(batch_size=1, generator=rng, device=device, threshold_range=bounds, p=1)
        sampled.append(plan.thresholds)
    assert torch.equal(torch.cat(sampled), thresholds)
    result = batch.apply_solarize(images, batch.SolarizePlan(thresholds))
    torch.testing.assert_close(result.cpu(), torch.from_numpy(np.stack(expected)).movedim(-1, 1))


@pytest.mark.parametrize(
    ("threshold", "middle"),
    [(math.nextafter(0.2, 0), 204), (0.2, 204), (math.nextafter(0.2, 1), 51), (0.200000001, 51)],
)
def test_fixed_threshold_keeps_original_precision(device: torch.device, threshold: float, middle: int) -> None:
    bounds = (threshold, threshold)
    rng = torch.Generator(device=device)
    plan = batch.sample_solarize(batch_size=1, device=device, generator=rng, threshold_range=bounds, p=1)
    values = torch.tensor([[[[50, 51, 52]]]], dtype=torch.uint8, device=device)
    assert batch.apply_solarize(values, plan).tolist() == [[[[50, middle, 203]]]]


@pytest.mark.parametrize("per_channel", [False, True])
def test_every_posterize_depth_matches_cpu(device: torch.device, *, per_channel: bool) -> None:
    rng = torch.Generator(device=device)
    image = np.repeat(_CODES, 7, axis=-1)
    values = torch.from_numpy(image).movedim(-1, 0).unsqueeze(0).to(device)
    for bits in range(1, 8):
        ranges = [((bits + offset) % 7 + 1,) * 2 for offset in range(7)] if per_channel else (bits, bits)
        plan = batch.sample_posterize(batch_size=1, device=device, generator=rng, num_bits=ranges, channels=7, p=1)
        expected = A.Posterize(num_bits=ranges, p=1)(image=image)["image"]
        result = batch.apply_posterize(values, plan)
        torch.testing.assert_close(result[0].cpu(), torch.from_numpy(expected).movedim(-1, 0))


@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("name", _OPERATIONS)
def test_selection_matches_individual_cpu_calls(device: torch.device, name: str, p: float) -> None:
    rng = torch.Generator(device=device).manual_seed(137)
    plan = _sample(name, rng, 32, p=p)
    transform = {"solarize": A.Solarize, "posterize": A.Posterize, "invert": A.InvertImg}[name](p=1)
    reference = transform(image=_CODES)["image"]
    images = torch.arange(256, dtype=torch.uint8, device=device).repeat(32, 1).view(32, 1, 16, 16)
    operation = getattr(batch, f"apply_{name}")
    result = operation(images, plan)
    selected = plan.thresholds != 256 if name == "solarize" else plan.masks != (255 if name == "posterize" else 0)
    if p == 0.5:
        assert selected.any() and not selected.all()
    else:
        assert (selected == bool(p)).all()
    expected = np.stack([reference if active else _CODES for active in selected.tolist()])
    torch.testing.assert_close(result.cpu(), torch.from_numpy(expected).movedim(-1, 1))
    if name == "invert":
        assert torch.equal(operation(result, plan), images)


@pytest.mark.parametrize("name", _OPERATIONS)
def test_bad_sampling_arguments_leave_rng_untouched(name: str, device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    fresh = torch.Generator(device=device).manual_seed(137)
    sample = getattr(batch, f"sample_{name}")
    invalid: list[dict[str, object]] = [{"batch_size": value} for value in (0, -1, True, 1.5)]
    invalid.extend({"p": value} for value in (-0.1, 1.1, math.nan, True, torch.tensor([0.25]), np.array([0.25])))
    if name == "solarize":
        invalid.extend(
            {"threshold_range": value}
            for value in [
                (-0.01, 1),
                (0, 1.01),
                (1, 0),
                (0, math.nan),
                (False, 1),
                (0, torch.tensor([0.5])),
                (0,),
                [0.2, 0.8, 1.0],
                [0.8, 0.2],
                None,
            ]
        )
    elif name == "posterize":
        invalid.extend(
            {"num_bits": value}
            for value in [
                (0, 1),
                (7, 8),
                (3, 2),
                (True, 1),
                (4, 4.0),
                [4, 4],
                [],
                (3,),
                [(2, 5), (6, 8)],
                [(1, 3), (2, False)],
            ]
        )
        invalid.extend([{"num_bits": [(1, 3)], "channels": 3}, {"channels": 0}, {"channels": True}])
    devices = ["cpu"] if device.type == "cuda" else ["cuda", "cpu:256", "cuda:1", "cuda:256"]
    devices.extend(["meta", "cuda:255", "cuda:512"])
    invalid.extend({"device": other} for other in devices)
    for arguments in invalid:
        with pytest.raises(ValueError):
            sample(**({"batch_size": 8, "device": device, "generator": generator} | arguments))
        assert torch.equal(generator.get_state(), fresh.get_state())
    with pytest.raises(TypeError):
        sample(batch_size=8, device=device, generator=None)
    retried = _sample(name, generator, 8)
    control = _sample(name, fresh, 8)
    field = "thresholds" if name == "solarize" else "masks"
    assert torch.equal(getattr(retried, field), getattr(control, field))
    assert torch.equal(generator.get_state(), fresh.get_state())


@pytest.mark.parametrize("name", _OPERATIONS)
def test_sampling_requires_a_private_generator(name: str, device: torch.device) -> None:
    generator = (
        torch.default_generator if device.type == "cpu" else torch.cuda.default_generators[torch.cuda.current_device()]
    )
    state = generator.get_state()
    with pytest.raises(ValueError, match="private"):
        _sample(name, generator, 8)
    assert torch.equal(state, generator.get_state())


def test_threshold_list_matches_tuple(device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    peer = generator.clone_state()
    actual = batch.sample_solarize(batch_size=8, device=device, generator=generator, threshold_range=[0.2, 0.8])
    expected = batch.sample_solarize(batch_size=8, device=device, generator=peer, threshold_range=(0.2, 0.8))
    assert torch.equal(actual.thresholds, expected.thresholds)
    assert torch.equal(generator.get_state(), peer.get_state())


@_CUDA
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("solarize", {"threshold_range": (0.2, 0.8)}),
        ("posterize", {"num_bits": (4, 4)}),
        ("posterize", {"num_bits": (1, 7)}),
        ("posterize", {"num_bits": [(1, 7), (4, 4), (2, 5)]}),
        ("invert", {}),
    ],
)
def test_cuda_sampling_accepts_current_device_aliases(name: str, parameters: dict[str, Any], p: float) -> None:
    images = torch.empty((8, 3, 1, 1), dtype=torch.uint8, device="cuda")
    index = torch.cuda.current_device()
    sample = getattr(batch, f"sample_{name}")
    field = "thresholds" if name == "solarize" else "masks"
    kwargs = {"batch_size": len(images), "p": p, **parameters}
    for source in ("cuda", str(images.device)):
        generator = torch.Generator(device=source).manual_seed(137)
        fresh = torch.Generator(device=images.device).manual_seed(137)
        for ordinal in (index + 1, index + 256):
            with pytest.raises(ValueError):
                sample(device=f"cuda:{ordinal}", generator=generator, **kwargs)
            assert torch.equal(generator.get_state(), fresh.get_state())
        for target in (images.device, str(images.device), "cuda"):
            plan = sample(device=target, generator=generator, **kwargs)
            control = sample(device=images.device, generator=fresh, **kwargs)
            assert getattr(plan, field).device == images.device
            assert torch.equal(getattr(plan, field), getattr(control, field))
            assert torch.equal(generator.get_state(), fresh.get_state())
        next_draw = torch.rand(4, device=images.device, generator=generator)
        assert torch.equal(next_draw, torch.rand(4, device=images.device, generator=fresh))


def test_independent_selection_and_conditional_parameter_laws(device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(137)
    size = 32768
    thresholds = _sample("solarize", generator, size, threshold_range=(0.0, 1.0)).thresholds.cpu()
    masks = _sample("posterize", generator, size, num_bits=((1, 7), (2, 3))).masks.cpu()
    inverted = _sample("invert", generator, size).masks.cpu()
    solarized = thresholds != 256
    posterized = masks[:, 0] != 255
    assert torch.equal(posterized, masks[:, 1] != 255)
    assert ((inverted == 0) | (inverted == 255)).all()

    # Three independent Bernoulli(0.5) decisions yield eight equiprobable combinations.
    choices = solarized.int() + 2 * posterized.int() + 4 * (inverted == 255).int()
    torch.testing.assert_close(torch.bincount(choices) / size, torch.full((8,), 1 / 8), rtol=0, atol=0.01)
    # CPU Solarize draws a continuous uniform threshold. At each integer code the CDF is code / 255.
    active = thresholds[solarized]
    assert active.min() >= 0 and active.max() <= 255
    cdf = torch.bincount(active, minlength=256).cumsum(0) / len(active)
    torch.testing.assert_close(cdf, torch.arange(256) / 255, rtol=0, atol=0.02)
    # CPU Posterize draws inclusive uniform integers independently for each channel.
    pairs, counts = torch.unique(masks[posterized], dim=0, return_counts=True)
    assert {tuple(row) for row in pairs.tolist()} == {
        (mask, other) for mask in (128, 192, 224, 240, 248, 252, 254) for other in (192, 224)
    }
    torch.testing.assert_close(counts / counts.sum(), torch.full((14,), 1 / 14), rtol=0, atol=0.01)


@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    ("low", "high", "code"),
    [
        (0.0, math.nextafter(0.0, 1.0), 0),
        (0.2, math.nextafter(0.2, 1.0), 51),
        (1 / 3, math.nextafter(math.nextafter(1 / 3, 1.0), 1.0), 85),
        (math.nextafter(0.2, 0.0), 0.2, 51),
    ],
)
def test_solarize_nearby_thresholds_match_cpu_rounding(
    device: torch.device, low: float, high: float, code: int, p: float
) -> None:
    size = 4096
    generator = torch.Generator(device=device).manual_seed(137)
    plan = _sample("solarize", generator, size, threshold_range=(low, high), p=p)
    selected = plan.thresholds != 256
    images = torch.full((size, 1, 1, 1), code, dtype=torch.uint8, device=device)
    state = generator.get_state()
    output = batch.apply_solarize(images, plan)
    assert torch.equal(output, batch.apply_solarize(images, plan))
    assert torch.equal(generator.get_state(), state)
    assert torch.equal(output[~selected], images[~selected])
    if p == 0:
        assert not selected.any()
        return
    # CPU Solarize uses Python uniform and compares the original code with threshold * 255.
    oracle = random.Random(137)
    expected = sum(code >= oracle.uniform(low, high) * 255 for _ in range(size)) / size
    active = plan.thresholds[selected]
    assert len(active) / size == pytest.approx(p, abs=0.04)
    assert set(active.tolist()) == ({code} if expected == 1 else {code, code + 1})
    assert (output[selected] == 255 - code).float().mean().item() == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize("name", _OPERATIONS)
def test_apply_validates_batch_and_plan_before_dispatch(name: str, device: torch.device) -> None:
    values = torch.ones((2, 3, 1, 1), dtype=torch.uint8, device=device)
    apply = getattr(batch, f"apply_{name}")
    plan = _sample(name, torch.Generator(device=device), 2)
    other = "invert" if name == "posterize" else "posterize"
    with pytest.raises(TypeError):
        apply(values, _sample(other, torch.Generator(device=device), 2))
    dtype = torch.int16 if name == "solarize" else torch.uint8
    for wrong in (values[0], values.unsqueeze(0), values.float().requires_grad_(), values.short(), values.to_sparse()):
        with pytest.raises(ValueError):
            apply(wrong, plan)
    for parameters in (
        torch.zeros(2, device=device, requires_grad=True),
        torch.ones((1,), device=device, dtype=dtype),
        torch.ones((2, 1), device=device, dtype=dtype),
        torch.ones((2, 3, 1), device=device, dtype=dtype),
        torch.ones(2, device="meta", dtype=dtype),
    ):
        with pytest.raises(ValueError):
            apply(values, type(plan)(parameters))


@_NVIDIA
@pytest.mark.parametrize("size", [1, 16, 256, 257])
@pytest.mark.parametrize(
    "bounds",
    [(0.5, 0.5), (0.05, 0.95), (0.2, 0.8), (0.2, math.nextafter(0.2, 1.0)), (0.0, math.ulp(0.0))],
)
def test_solarize_cuda_codes_match_portable_draws(size: int, bounds: tuple[float, float]) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC")
    generator = torch.Generator(device=device).manual_seed(137)
    control = generator.clone_state()
    for p in (0.0, 0.125, 0.5, 1.0):
        launch = Mock(wraps=kernel.launch)
        with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
            plan = _sample("solarize", generator, size, threshold_range=bounds, p=p)
        with patch.dict(cuda._KERNELS, {device: None}):
            reference = _sample("solarize", control, size, threshold_range=bounds, p=p)
        assert torch.equal(plan.thresholds, reference.thresholds)
        assert torch.equal(generator.get_state(), control.get_state())
        variable = bounds[0] != bounds[1]
        if size <= 256 and p and bounds[1] != math.ulp(0.0) and (variable or p < 1):
            launch.assert_called_once()
            assert launch.call_args.args[0] == kernel.functions[cuda._THRESHOLDS]
        else:
            launch.assert_not_called()


@_NVIDIA
@pytest.mark.parametrize("size", [1, 4, 16, 256, 257])
def test_invert_cuda_reserved_draw_matches_bernoulli_and_replay(size: int) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC and CUDA Philox reservations")
    generator = torch.Generator(device=device).manual_seed(2**64 - 137)
    generator.set_offset(2**63 + 48)
    control = generator.clone_state()
    images = torch.arange(size * 4096, device=device, dtype=torch.uint8).view(size, 1, 64, 64)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for p in (0.125, 0.5, 0.999, math.nextafter(1.0, 0.0)):
            plan = _sample("invert", generator, size, p=p)
            masks = torch.empty(size, device=device, dtype=torch.uint8).bernoulli_(p, generator=control).neg_()
            assert torch.equal(generator.get_state(), control.get_state())
            assert torch.equal(
                torch.rand(7, device=device, generator=generator), torch.rand(7, device=device, generator=control)
            )
            launch = Mock(wraps=kernel.launch)
            with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
                for values in (images, images[:, :, :5].contiguous()):
                    expected = values ^ masks.view(-1, 1, 1, 1)
                    result = batch.apply_invert(values, plan)
                    assert torch.equal(result, expected)
                    assert result.data_ptr() != values.data_ptr()
            assert launch.call_count == (2 if size <= 256 else 0)
            for call in launch.call_args_list:
                assert call.args[0] == kernel.functions[cuda._INVERT_DRAW]
                assert call.args[8].value == stream.cuda_stream
            assert torch.equal(plan.masks, masks)
            plan.masks.fill_(255)
            assert torch.equal(batch.apply_invert(images, plan), ~images)
            assert torch.equal(generator.get_state(), control.get_state())
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "error", [OSError(errno.ENOMEM, "allocation failed"), OSError("libcuda.so: cannot allocate memory")]
)
def test_cuda_loader_allocation_failure_allows_retry_on_cpu(error: OSError) -> None:
    device = torch.device("cuda:0")
    runtime = _flip_rtc.get_runtime.__wrapped__
    with (
        patch.object(_flip_rtc.cuda_utils, "_get_gpu_rtc_library", side_effect=[error, Mock()]) as load,
        patch.object(_flip_rtc.cuda_utils, "_get_gpu_runtime_library"),
        patch.object(_flip_rtc, "_target", return_value=(b"target", True)),
    ):
        discover = cache(runtime)
        with pytest.raises(OSError) as failure:
            discover(device)
        assert failure.value is error
        assert discover(device) is not None
        assert load.call_count == 2


def test_cuda_incomplete_module_is_unloaded_on_cpu() -> None:
    def load_module(pointer: Any, _code: Any) -> int:
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0] = 137
        return 0

    driver = Mock()
    driver.cuModuleLoadData.side_effect = load_module
    driver.cuModuleGetFunction.side_effect = [0, 500]
    runtime = (Mock(), driver, b"target", True)
    with (
        patch.object(torch.version, "hip", None),
        patch.object(_flip_rtc, "_compile") as compile_source,
        pytest.raises(RuntimeError, match="kernel lookup failed with CUDA status 500"),
    ):
        _flip_rtc.load_kernels(cuda._SOURCE, runtime, cuda._NAMES)
    compile_source.assert_called_once()
    assert [call.args[2] for call in driver.cuModuleGetFunction.call_args_list] == [b"solarize", b"posterize"]
    driver.cuModuleUnload.assert_called_once_with(driver.cuModuleGetFunction.call_args.args[1])


@pytest.fixture
def cuda_launch(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep real CPU storage and intercept only the driver boundary."""
    launch = Mock(return_value=0)
    kernel = Mock(spec=_flip_rtc.Kernels, functions=cuda._NAMES, launch=launch)
    monkeypatch.setattr(cuda, "_CONTEXT", local())
    monkeypatch.setattr(cuda, "_KERNELS", {torch.device("cuda:0"): kernel, torch.device("cpu"): kernel})
    monkeypatch.setattr(cuda, "_current_device", lambda: 0)
    monkeypatch.setattr(cuda, "_raw_stream", lambda index: 2**35 + index)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", "mock")
    monkeypatch.setattr(torch.Tensor, "get_device", lambda _self: 0)
    return launch


@pytest.mark.parametrize("stage", ["compile", "load", "lookup"])
def test_cuda_incompatible_module_falls_back_on_cpu(cuda_launch: Mock, stage: str) -> None:
    device = torch.device("cuda:0")
    generator = Mock(spec=torch.Generator, device=device)
    rtc, driver = Mock(), Mock()
    rtc.nvrtcCreateProgram.return_value = 0
    rtc.nvrtcCompileProgram.return_value = 6 if stage == "compile" else 0
    rtc.nvrtcGetProgramLogSize.return_value = rtc.nvrtcGetProgramLog.return_value = 0
    rtc.nvrtcGetCUBINSize.return_value = rtc.nvrtcGetCUBIN.return_value = 0
    driver.cuModuleLoadData.return_value = 209 if stage == "load" else 0
    driver.cuModuleGetFunction.return_value = 500
    with (
        patch.dict(cuda._KERNELS, clear=True),
        patch.object(cuda, "get_runtime", return_value=(rtc, driver, b"target", True)) as discover,
        patch.object(cuda, "_philox_state") as reserve,
    ):
        for _ in range(2):
            assert cuda.reserve_draw(8, device, generator, 0.5) is None
        discover.assert_called_once_with(device)
        reserve.assert_not_called()
    cuda_launch.assert_not_called()


@pytest.mark.parametrize(("status", "error"), [(2, torch.cuda.OutOfMemoryError), (700, RuntimeError)])
def test_cuda_module_failure_does_not_disable_retries_on_cpu(
    cuda_launch: Mock, status: int, error: type[Exception]
) -> None:
    device = torch.device("cuda:0")
    driver = Mock()
    driver.cuModuleLoadData.side_effect = [status, 0]
    driver.cuModuleGetFunction.return_value = 0
    with (
        patch.dict(cuda._KERNELS, clear=True),
        patch.object(cuda, "get_runtime", return_value=(Mock(), driver, b"target", True)),
        patch.object(_flip_rtc, "_compile"),
    ):
        with pytest.raises(error, match=f"status {status}"):
            cuda._kernel(device)
        assert device not in cuda._KERNELS
        assert cuda._kernel(device) is not None
        assert driver.cuModuleLoadData.call_count == 2
        driver.cuModuleUnload.assert_not_called()
    cuda_launch.assert_not_called()


def _launch_args(launch: Mock, name: bytes, grid: tuple[int, int, int], types: str) -> list[int | float]:
    launch.assert_called_once()
    function, x, y, z, threads, ty, tz, shared, stream, pointers, extra = launch.call_args.args
    assert function == name
    assert (x, y, threads) == grid
    assert (z, ty, tz, shared, stream.value, extra) == (1, 1, 1, 0, 2**35, None)
    # Read the arguments individually, as the driver does, using the kernel declaration.
    return [
        struct.unpack(kind, ctypes.string_at(pointers[i], struct.calcsize(kind)))[0] for i, kind in enumerate(types)
    ]


@pytest.mark.parametrize("name", _OPERATIONS)
def test_cuda_pixel_launch_on_cpu(cuda_launch: Mock, name: str) -> None:
    images = torch.empty((2, 3, 1, 4097), dtype=torch.uint8)
    shape = (2, 3) if name == "posterize" else (2,)
    parameters = torch.zeros(shape, dtype=torch.int16 if name == "solarize" else torch.uint8)
    result = getattr(cuda, name)(images, parameters)
    grid = (2, 6, 256) if name == "posterize" else (4, 2, 256)
    assert _launch_args(cuda_launch, name.encode(), grid, "PPPQ") == [
        images.data_ptr(),
        parameters.data_ptr(),
        result.data_ptr(),
        images.numel() // parameters.numel(),
    ]
    cuda_launch.reset_mock()
    assert getattr(cuda, name)(images[:, :, :, ::2], parameters) is None
    cuda_launch.assert_not_called()


@pytest.mark.parametrize(
    ("bounds", "uniform", "offset"),
    [([0.375, 0.375], None, 0.375), ([0.05, 0.95], (0.05, 0.95), 0.0), ([0.2, 0.8], (0.0, 0.8 - 0.2), 0.2)],
)
def test_cuda_threshold_launch_on_cpu(
    cuda_launch: Mock, bounds: list[float], uniform: tuple[float, float] | None, offset: float
) -> None:
    generator = Mock(spec=torch.Generator, device=torch.device("cuda:0"))
    out = torch.empty(13, dtype=torch.int16)
    draws = torch.empty(13, dtype=torch.float64)
    choices = torch.linspace(0, 1, 13)

    def select(*_args: Any, **kwargs: Any) -> torch.Tensor:
        assert _sampling._CUDA_SAMPLE_LOCK.locked()
        assert kwargs["generator"] is generator
        return choices

    with (
        patch.object(torch, "empty", side_effect=[out, draws]),
        patch.object(draws, "uniform_", return_value=draws) as fill,
        patch.object(torch, "rand", select),
    ):
        plan = _sample("solarize", generator, 13, threshold_range=bounds, p=0.25)
    if uniform is None:
        fill.assert_not_called()
    else:
        fill.assert_called_once_with(*uniform, generator=generator)
    assert plan.thresholds is out
    assert _launch_args(cuda_launch, b"thresholds", (1, 1, 13), "PPPfd") == [
        out.data_ptr(),
        draws.data_ptr() if uniform else 0,
        choices.data_ptr(),
        0.25,
        offset,
    ]


def _reserve(_generator: torch.Generator, _count: int) -> tuple[torch.Tensor, torch.Tensor, None]:
    assert _sampling._CUDA_SAMPLE_LOCK.locked()
    return torch.tensor(-1), torch.tensor(48), None


def test_cuda_channel_reservations_on_cpu(cuda_launch: Mock) -> None:
    generator = Mock(spec=torch.Generator, device=torch.device("cuda:0"))
    masks = torch.empty((11, 3), dtype=torch.uint8)
    ranges = [(1, 3), (5, 5), (2, 7)]
    with (
        patch.object(cuda, "_philox_state", side_effect=_reserve) as reserve,
        patch.object(torch, "empty", return_value=masks),
    ):
        plan = _sample("posterize", generator, 11, num_bits=ranges, p=0.25)
    reserve.assert_called_once_with(generator, 12)  # Two variable channels and a shared selection.
    assert plan.masks is masks
    # The final two slots are independent 64-bit seed and offset values.
    assert _launch_args(cuda_launch, b"sample_masks", (1, 1, 11), "PIQfQQ") == [
        masks.data_ptr(),
        3,
        0x310B1D,
        0.25,
        2**64 - 1,
        48,
    ]


@pytest.mark.parametrize("name", ["invert", "posterize"])
def test_cuda_reserved_replay_on_cpu(cuda_launch: Mock, name: str) -> None:
    generator = Mock(spec=torch.Generator, device=torch.device("cuda:0"))
    images = torch.empty(3, 1, 1, 4100, dtype=torch.uint8)
    options = {"num_bits": (2, 6)} if name == "posterize" else {}
    with patch.object(cuda, "_philox_state", side_effect=_reserve) as reserve:
        plan = _sample(name, generator, 3, p=0.25, **options)
        for _ in range(2):
            with patch.object(torch.Tensor, "is_cuda", True):
                result = getattr(batch, f"apply_{name}")(images, plan)
            args = [images.data_ptr(), result.data_ptr(), 4100, 0.25, 2**64 - 1, 48]
            if options:
                args.append(42)  # First shift 2 and five possible depths.
            assert (
                _launch_args(cuda_launch, f"{name}_draw".encode(), (2, 3, 256), "PPQfQQI" if options else "PPQfQQ")
                == args
            )
            cuda_launch.reset_mock()
        reserve.assert_called_once_with(generator, 8 if options else 4)

    masks = torch.tensor([0, 255, 0], dtype=torch.uint8)
    event = Mock(spec=torch.cuda.Event)
    event.query.side_effect = [False, True]
    writer, reader = Mock(), Mock()
    with (
        patch.object(torch, "empty", return_value=masks) as allocate,
        patch.object(torch.cuda, "Event", return_value=event),
        patch.object(torch.cuda, "current_stream", side_effect=[writer, reader]),
        patch.object(torch.Tensor, "record_stream") as record,
    ):
        assert plan.masks is masks
        writer.record_event.assert_called_once_with(event)
        assert plan.masks is masks
        reader.wait_event.assert_called_once_with(event)
        record.assert_called_once_with(reader)
        assert plan.masks is masks
        allocate.assert_called_once_with((3,), dtype=torch.uint8, device=generator.device)
        assert _launch_args(cuda_launch, b"sample_masks", (1, 1, 3), "PIQfQQ") == [
            masks.data_ptr(),
            1,
            42 if options else 0,
            0.25,
            2**64 - 1,
            48,
        ]
    cuda_launch.reset_mock()
    masks.fill_(255)
    assert torch.equal(getattr(batch, f"apply_{name}")(images, plan), images if options else ~images)
    cuda_launch.assert_not_called()


def test_cuda_setup_and_capture_before_reservation_on_cpu(cuda_launch: Mock) -> None:
    generator = Mock(spec=torch.Generator, device=torch.device("cuda:0"))
    device = generator.device
    with patch.object(cuda, "_philox_state") as reserve, patch.dict(cuda._KERNELS, clear=True):
        with patch.object(cuda, "get_runtime", side_effect=[KeyboardInterrupt, None]) as discover:
            with pytest.raises(KeyboardInterrupt):
                cuda.reserve_draw(8, device, generator, 0.5)
            assert device not in cuda._KERNELS
            for _ in range(2):
                assert cuda.reserve_draw(8, device, generator, 0.5) is None
            assert discover.call_count == 2
        reserve.assert_not_called()
    with (
        patch.object(cuda, "_philox_state") as reserve,
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
    ):
        assert cuda.reserve_draw(8, device, generator, 0.5) is None
        reserve.assert_not_called()
    cuda_launch.assert_not_called()


@_NVIDIA
def test_invert_cuda_nested_launch_and_retry() -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC and CUDA Philox reservations")
    generator = torch.Generator(device=device).manual_seed(137)
    control = generator.clone_state()
    images = torch.arange(8 * 4096, device=device, dtype=torch.uint8).view(8, 1, 64, 64)
    other = ~images
    outer = _sample("invert", generator, 8, p=0.25)
    inner = _sample("invert", generator, 8, p=0.75)
    first = torch.empty(8, device=device, dtype=torch.uint8).bernoulli_(0.25, generator=control).neg_()
    second = torch.empty(8, device=device, dtype=torch.uint8).bernoulli_(0.75, generator=control).neg_()
    expected = images ^ first[:, None, None, None]
    nested: list[torch.Tensor] = []

    def launch(*args: Any) -> int:
        # The outer arguments are live until the driver has copied them.
        with patch.dict(cuda._KERNELS, {device: kernel}):
            nested.append(batch.apply_invert(other, inner))
        return kernel.launch(*args)

    with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
        actual = batch.apply_invert(images, outer)
    assert torch.equal(nested[0], other ^ second[:, None, None, None])
    assert torch.equal(actual, expected)
    failed = Mock(side_effect=RuntimeError("launch interrupted"))
    with (
        patch.dict(cuda._KERNELS, {device: kernel._replace(launch=failed)}),
        pytest.raises(RuntimeError, match="launch interrupted"),
    ):
        batch.apply_invert(images, outer)
    assert torch.equal(batch.apply_invert(images, outer), expected)
    assert torch.equal(generator.get_state(), control.get_state())


@_NVIDIA
@pytest.mark.parametrize("name", ["invert", "posterize"])
def test_cuda_failed_mask_read_can_retry_without_kernel(name: str) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._current_device is None or cuda._philox_state is None:
        pytest.skip("Requires NVRTC and CUDA draw reservations")
    generator = torch.Generator(device=device).manual_seed(137)
    control = generator.clone_state()
    options = {"num_bits": [(1, 7)]} if name == "posterize" else {}
    plan = _sample(name, generator, 8, **options)
    failed = Mock(return_value=500)
    with (
        patch.dict(cuda._KERNELS, {device: kernel._replace(launch=failed)}),
        pytest.raises(RuntimeError, match="status 500"),
    ):
        _ = plan.masks
    failed.assert_called_once()
    with patch.dict(cuda._KERNELS, {device: None}):
        expected = _sample(name, control, 8, **options).masks
        assert torch.equal(plan.masks, expected)
    assert torch.equal(generator.get_state(), control.get_state())


@_NVIDIA
@pytest.mark.parametrize("side", [64, 512])
@pytest.mark.parametrize("first_read", ["slice", "masks"])
def test_invert_cuda_independent_consumers(side: int, first_read: str) -> None:
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(137)
    reference = generator.clone_state()
    images = torch.full((8, 1, side, side), 51, device=device, dtype=torch.uint8)
    plan = _sample("invert", generator, 8, p=0.5)
    masks = torch.empty(8, device=device, dtype=torch.uint8).bernoulli_(0.5, generator=reference).neg_()
    expected = images ^ masks[:, None, None, None]
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    source = torch.cuda.current_stream()
    first.wait_stream(source)
    second.wait_stream(source)
    with torch.cuda.stream(first):
        # Leave the producer queued while the other consumer starts. Both waited for sampling.
        torch.cuda._sleep(100_000_000)
        # A non-dense slice forces materialization even when a transpose can run directly.
        view = images[..., ::2]
        left = batch.apply_invert(view, plan) if first_read == "slice" else view ^ plan.masks[:, None, None, None]
    with torch.cuda.stream(second):
        right = batch.apply_invert(images, plan)
    source.wait_stream(first)
    source.wait_stream(second)
    assert torch.equal(left, expected[..., ::2])
    assert torch.equal(right, expected), (right != expected).sum().item()
    assert torch.equal(plan.masks, masks)
    assert torch.equal(generator.get_state(), reference.get_state())


@_NVIDIA
@pytest.mark.parametrize("first_read", ["slice", "masks"])
def test_invert_cuda_first_read_in_inference_mode(first_read: str) -> None:
    generator = torch.Generator(device="cuda:0").manual_seed(137)
    images = torch.full((4, 1, 32, 32), 51, device="cuda", dtype=torch.uint8)
    plan = _sample("invert", generator, 4, p=0.5)
    state = generator.get_state()
    with torch.inference_mode():
        if first_read == "slice":
            batch.apply_invert(images[..., ::2], plan)
        else:
            assert plan.masks.size(0) == 4
    plan.masks.fill_(255)
    assert torch.equal(batch.apply_invert(images, plan), ~images)
    assert torch.equal(generator.get_state(), state)


@_NVIDIA
@pytest.mark.parametrize(("name", "p"), [("solarize", 0), ("posterize", 0), ("invert", 0), ("invert", 1)])
def test_deferred_constant_validates_and_honors_edits(name: str, p: int) -> None:
    generator = torch.Generator(device="cuda:0").manual_seed(137)
    before = generator.get_state()
    images = torch.full((4, 2, 32, 32), 137, device="cuda", dtype=torch.uint8)
    kwargs = {"num_bits": [(1, 4), (1, 7)]} if name == "posterize" else {}
    plan = _sample(name, generator, 4, p=p, **kwargs)
    apply = getattr(batch, f"apply_{name}")
    for invalid in (images[:2], images.float(), images.cpu()):
        with pytest.raises(ValueError):
            apply(invalid, plan)
    if name == "posterize":
        with pytest.raises(ValueError):
            apply(images[:, :1], plan)
    with patch.object(cuda, "_kernel", side_effect=AssertionError("unnecessary kernel")):
        result = apply(images, plan)
        assert torch.equal(result, ~images if p else images)
        assert result.data_ptr() != images.data_ptr()
    with torch.inference_mode():
        params = plan.thresholds if name == "solarize" else plan.masks
    params.fill_({"solarize": 137, "posterize": 128, "invert": 0 if p else 255}[name])
    expected = images & 128 if name == "posterize" else (images if p else ~images)
    assert torch.equal(apply(images, plan), expected)
    assert torch.equal(generator.get_state(), before)


@_NVIDIA
@pytest.mark.parametrize("bits", [1, 4, 7])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("width", [511, 512, 513])
def test_deferred_fixed_posterize_keeps_mask_editable(bits: int, width: int, *, per_channel: bool) -> None:
    generator = torch.Generator(device="cuda:0").manual_seed(137)
    before = generator.get_state()
    values = torch.arange(8 * 512 * width, dtype=torch.uint8, device="cuda").view(8, 1, 512, width)
    step = 1 << (8 - bits)
    expected = values.div(step, rounding_mode="floor").mul_(step)
    pair = (bits, bits)
    with (
        patch.object(torch, "full", wraps=torch.full) as fill,
        patch.object(torch, "empty", wraps=torch.empty) as allocate,
        patch.object(cuda, "_kernel", wraps=cuda._kernel) as lookup,
    ):
        plan = _sample("posterize", generator, 8, p=1, num_bits=[pair] if per_channel else pair)
        if per_channel:
            with pytest.raises(ValueError):
                batch.apply_posterize(values.expand(-1, 2, -1, -1), plan)
        result = batch.apply_posterize(values, plan)
        assert result.data_ptr() != values.data_ptr()
        assert torch.equal(result, expected)
        assert torch.equal(batch.apply_posterize(values.mT, plan), expected.mT)
        fill.assert_not_called()
        allocate.assert_not_called()
        lookup.assert_not_called()
    reader = torch.cuda.Stream()
    with torch.cuda.stream(reader), torch.inference_mode():
        masks = plan.masks
    assert masks.shape == ((8, 1) if per_channel else (8,))
    assert plan.masks is masks
    assert torch.equal(masks, torch.full_like(masks, 256 - step))
    masks[0] = 255
    expected[0] = values[0]
    assert torch.equal(batch.apply_posterize(values, plan), expected)
    assert torch.equal(batch.apply_posterize(values.mT, plan), expected.mT)
    assert torch.equal(generator.get_state(), before)


@_NVIDIA
def test_deferred_invert_cancel_and_concurrent_first_read() -> None:
    generator = torch.Generator(device="cuda:0").manual_seed(137)
    plan = _sample("invert", generator, 4, p=0.5)
    if not isinstance(plan, batch.uint8._DeferredInvert):
        pytest.skip("Requires CUDA Philox reservations")
    state = generator.get_state()
    with (
        patch.object(torch.cuda.Stream, "record_event", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        _ = plan.masks
    with ThreadPoolExecutor(max_workers=2) as pool:
        readers = [pool.submit(getattr, plan, "masks") for _ in range(2)]
        masks = readers[0].result()
        assert readers[1].result() is masks
    masks.bitwise_not_()
    images = torch.full((4, 1, 32, 32), 51, device="cuda", dtype=torch.uint8)
    for values in (images, images.transpose(2, 3)):
        assert torch.equal(batch.apply_invert(values, plan), values ^ masks[:, None, None, None])
    assert torch.equal(generator.get_state(), state)


@_NVIDIA
@pytest.mark.parametrize("pre_dispatch", [False, True])
@pytest.mark.parametrize("name", _OPERATIONS)
def test_cuda_trace_replays_changed_plan(name: str, *, pre_dispatch: bool) -> None:
    from torch.fx.experimental.proxy_tensor import make_fx

    apply = getattr(batch, f"apply_{name}")
    plan_type = getattr(batch, f"{name.title()}Plan")
    values = torch.full((2, 1, 1024, 1024), 51, dtype=torch.uint8, device="cuda")
    dtype = torch.int16 if name == "solarize" else torch.uint8
    identity = {"solarize": 256, "invert": 0, "posterize": 255}[name]
    controls = torch.full((2,), identity, dtype=dtype, device="cuda")
    with patch.object(cuda, "_kernel", side_effect=AssertionError("unrecorded driver call")):
        graph = make_fx(lambda x, y: apply(x, plan_type(y)), pre_dispatch=pre_dispatch)(values, controls)
    controls[0] = {"solarize": 51, "invert": 255, "posterize": 128}[name]
    output = graph(values, controls)
    assert torch.equal(output[1], values[1])
    assert torch.equal(output[0], torch.full_like(values[0], 0 if name == "posterize" else 204))


def test_invert_honors_torch_function_mode(device: torch.device) -> None:
    class OverrideXor(TorchFunctionMode):
        def __torch_function__(
            self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
        ) -> Any:
            if func is torch.Tensor.__xor__:
                return torch.full_like(args[0], 17)
            return func(*args, **(kwargs or {}))

    values = torch.full((2, 1, 1024, 1024), 253, dtype=torch.uint8, device=device)
    plan = batch.InvertPlan(torch.full((2,), 255, dtype=torch.uint8, device=device))
    expected = torch.full_like(values, 17)
    with OverrideXor(), patch.object(cuda, "_kernel", side_effect=AssertionError("unobserved driver call")):
        assert torch.equal(batch.apply_invert(values, plan), expected)
        assert torch.equal(batch.apply_invert(values.mT, plan), expected)
        assert cuda._tracing()
    assert torch.equal(batch.apply_invert(values, plan), ~values)


@pytest.mark.parametrize("trace", [False, True])
def test_fake_mode_keeps_deferred_plan_editable_on_cpu(trace: bool) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    images = torch.arange(16, dtype=torch.uint8).view(2, 1, 2, 4)
    plan = batch.uint8._DeferredInvert.defer((images.device, (2,), 255, None))
    with patch.object(torch.cuda, "Event"), patch.object(torch.cuda, "current_stream"):
        if trace:
            make_fx(lambda x: batch.apply_invert(x, plan), tracing_mode="fake", _allow_non_fake_inputs=True)(images)
        else:
            with FakeTensorMode():
                _ = plan.masks
    assert type(plan.masks) is torch.Tensor
    assert torch.equal(batch.apply_invert(images, plan), ~images)
    plan.masks.zero_()
    assert torch.equal(batch.apply_invert(images, plan), images)


@_NVIDIA
@pytest.mark.parametrize("pre_dispatch", [False, True])
@pytest.mark.parametrize("fake", [False, True])
@pytest.mark.parametrize(
    ("name", "p", "kwargs"),
    [
        ("solarize", 0, {}),
        ("invert", 0, {}),
        ("invert", 0.5, {}),
        ("invert", 1, {}),
        ("posterize", 0, {"num_bits": [(1, 7)]}),
        ("posterize", 0.5, {"num_bits": (4, 4)}),
        ("posterize", 0.5, {"num_bits": (1, 7)}),
        ("posterize", 1, {"num_bits": (4, 4)}),
        ("posterize", 1, {"num_bits": (1, 7)}),
    ],
)
def test_cuda_trace_replays_unread_fields(
    name: str, p: float, kwargs: dict[str, Any], *, pre_dispatch: bool, fake: bool
) -> None:
    from torch.fx.experimental.proxy_tensor import make_fx

    apply = getattr(batch, f"apply_{name}")
    values = torch.full((32, 1, 8, 8), 253, dtype=torch.uint8, device="cuda")
    generator = torch.Generator(device=values.device).manual_seed(137)
    plan = _sample(name, generator, len(values), p=p, **kwargs)
    if not isinstance(plan, batch.uint8._DeferredPlan):
        pytest.skip("Requires CUDA Philox reservations")
    state = generator.get_state()
    graph = make_fx(
        lambda x: apply(x, plan),
        pre_dispatch=pre_dispatch,
        tracing_mode="fake" if fake else "real",
        _allow_non_fake_inputs=fake,
    )(values)
    for images in (values, ~values, values):
        assert torch.equal(graph(images), apply(images, plan))
    params = plan.thresholds if name == "solarize" else plan.masks
    params.fill_({"solarize": 128, "invert": 0 if p else 255, "posterize": 255 if p else 128}[name])
    assert torch.equal(graph(values), apply(values, plan))
    assert torch.equal(generator.get_state(), state)


@_NVIDIA
@pytest.mark.parametrize(("size", "channels"), [(1, 1), (16, 3), (256, 8), (257, 3), (16, 9)])
def test_posterize_cuda_sampling_matches_portable_stream(size: int, channels: int) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC and CUDA Philox reservations")
    generator = torch.Generator(device=device).manual_seed(2**64 - 137)
    generator.set_offset(2**36 + 4)
    control = generator.clone_state()
    ranges = [(1, 7), (2, 2), (3, 5), (1, 4), (1, 6), (2, 3), (1, 5), (7, 7), (5, 6)][:channels]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    launch = Mock(wraps=kernel.launch)
    with torch.cuda.stream(stream):
        for probability in (0.0, 0.5, 1.0, 0.125, math.nextafter(1.0, 0.0)):
            with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
                plan = batch.sample_posterize(
                    batch_size=size, device=device, generator=generator, p=probability, num_bits=ranges
                )
            with patch.dict(cuda._KERNELS, {device: None}):
                reference = batch.sample_posterize(
                    batch_size=size, device=device, generator=control, p=probability, num_bits=ranges
                )
            assert torch.equal(plan.masks, reference.masks)
            assert torch.equal(generator.get_state(), control.get_state())
    torch.cuda.current_stream().wait_stream(stream)
    assert launch.call_count == (4 if size <= 256 and 1 < channels <= 8 else 0)
    for call in launch.call_args_list:
        assert call.args[0] == kernel.functions[cuda._SAMPLE]
        assert call.args[8].value == stream.cuda_stream


def _posterize_reference(generator: torch.Generator, size: int, bits: Any, p: float) -> torch.Tensor:
    pairs = bits if isinstance(bits, list) else [bits]
    masks = torch.full((size, len(pairs)), 255, device=generator.device, dtype=torch.uint8)
    if p:
        for channel, (low, high) in enumerate(pairs):
            shift = torch.empty(size, dtype=torch.uint8, device=generator.device)
            if low == high:
                shift.fill_(8 - low)
            else:
                shift.random_(8 - high, 9 - low, generator=generator)
            masks[:, channel] <<= shift
        if p < 1:
            skip = torch.rand(size, dtype=torch.float32, device=generator.device, generator=generator) >= p
            masks.masked_fill_(skip[:, None], 255)
    return masks if isinstance(bits, list) else masks[:, 0]


@_NVIDIA
@pytest.mark.parametrize("size", [8, 256, 257])
@pytest.mark.parametrize("bits", [(1, 7), (4, 4), [(1, 7)], [(4, 4)], [(1, 7), (4, 4), (2, 6)]])
def test_posterize_cuda_probability_preserves_draws(size: int, bits: Any) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires NVRTC and CUDA Philox reservations")
    pairs = bits if isinstance(bits, list) else [bits]
    values = torch.arange(256, device=device, dtype=torch.uint8).repeat(size, len(pairs), 1).view(size, -1, 16, 16)
    for p in (0.0, 0.5, 1.0):
        control = torch.Generator(device=device).manual_seed(137)
        control.set_offset(128)
        expected = _posterize_reference(control, size, bits, p)
        draws = sum(low != high for low, high in pairs) + (p < 1) if p else 0
        assert control.get_offset() == 128 + 4 * draws
        for probability in (p, np.float64(p)):
            generator = torch.Generator(device=device).manual_seed(137)
            generator.set_offset(128)
            launch = Mock(wraps=kernel.launch)
            with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
                plan = _sample("posterize", generator, size, num_bits=bits, p=probability)
                assert torch.equal(generator.get_state(), control.get_state())
                result = batch.apply_posterize(values, plan)
            functions = [call.args[0] for call in launch.call_args_list]
            op = cuda._SAMPLE if len(pairs) > 1 else cuda._POSTERIZE_DRAW
            assert functions == ([kernel.functions[op]] if draws and size <= 256 else [])
            reference = values & expected.view(size, -1, 1, 1)
            assert torch.equal(result, reference)
            assert torch.equal(batch.apply_posterize(values.mT, plan), reference.mT)
            assert torch.equal(plan.masks, expected)
            plan.masks.fill_(255)
            assert torch.equal(batch.apply_posterize(values, plan), values)
            peer = control.clone_state()
            tail = torch.rand(7, generator=generator, device=device)
            assert torch.equal(tail, torch.rand(7, generator=peer, device=device))
            next_masks = torch.empty(size, dtype=torch.uint8, device=device).bernoulli_(0.5, generator=peer).neg_()
            assert torch.equal(_sample("invert", generator, size).masks, next_masks)
            assert torch.equal(generator.get_state(), peer.get_state())


@_NVIDIA
@pytest.mark.parametrize("size", [1, 16, 256, 257])
@pytest.mark.parametrize("bits", [(1, 7), (4, 4), [(2, 6)]])
def test_deferred_posterize_draw_and_edits(size: int, bits: Any) -> None:
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(2**64 - 137)
    generator.set_offset(2**36 + 4)
    peer = generator.clone_state()
    values = torch.arange(256, device=device, dtype=torch.uint8).repeat(size, 17).view(size, 1, 16, 272)
    for p in (0.125, 0.5, 1.0):
        plan = _sample("posterize", generator, size, num_bits=bits, p=p)
        with patch.dict(cuda._KERNELS, {device: None}):
            ref = _sample("posterize", peer, size, num_bits=bits, p=p)
        if isinstance(bits, list):
            with pytest.raises(ValueError):
                batch.apply_posterize(values.expand(-1, 3, -1, -1), plan)
        expected = values & ref.masks.view(size, 1, 1, 1)
        assert torch.equal(batch.apply_posterize(values, plan), expected)
        assert torch.equal(batch.apply_posterize(values.mT, plan), expected.mT)
        assert torch.equal(plan.masks, ref.masks)
        plan.masks.fill_(255)
        assert torch.equal(batch.apply_posterize(values, plan), values)
        assert torch.equal(generator.get_state(), peer.get_state())


@_NVIDIA
@pytest.mark.parametrize("name", ["cuda", "cuda:0"])
def test_posterize_rng_reservation_on_cuda_failure(name: str) -> None:
    if cuda._philox_state is None or cuda._current_device is None:
        pytest.skip("Requires CUDA Philox reservations")
    if name == "cuda" and torch.cuda.device_count() != 1:
        pytest.skip("Resolving an implicit index requires a single CUDA device")
    device = torch.device("cuda:0")
    generator = torch.Generator(device=name).manual_seed(137)
    control = generator.clone_state()
    ranges = [(1, 3), (5, 5), (2, 7)]
    with patch.object(cuda, "_kernel", side_effect=RuntimeError("setup")), pytest.raises(RuntimeError, match="setup"):
        _sample("posterize", generator, 8, num_bits=ranges)
    assert torch.equal(generator.get_state(), control.get_state())
    launch = Mock(return_value=500)
    kernel = Mock(spec=_flip_rtc.Kernels, functions=cuda._NAMES, launch=launch)
    with (
        patch.dict(cuda._KERNELS, {device: kernel}),
        pytest.raises(RuntimeError, match="status 500"),
    ):
        _sample("posterize", generator, 8, num_bits=ranges)
    launch.assert_called_once()
    with patch.dict(cuda._KERNELS, {device: None}):
        _sample("posterize", control, 8, num_bits=ranges)
    assert torch.equal(generator.get_state(), control.get_state())


@_CUDA
def test_cuda_apply_has_no_host_synchronization() -> None:
    images = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(8, 1).view(8, 1, 16, 16)
    generator = torch.Generator(device="cuda").manual_seed(137)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for name in _OPERATIONS:
            plan = _sample(name, generator, 8)
            apply = getattr(batch, f"apply_{name}")
            apply(images, plan)
            apply(images.transpose(2, 3), plan)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.parametrize("name", _OPERATIONS)
@pytest.mark.parametrize("shape", [(0, 3, 4, 5), (2, 0, 4, 5), (2, 1, 0, 5), (2, 3, 4, 0)])
def test_empty_batch_owns_its_storage(name: str, shape: tuple[int, ...], device: torch.device) -> None:
    values = torch.empty(shape, dtype=torch.uint8, device=device)
    plan = _sample(name, torch.Generator(device=device), max(1, len(values)))
    if not len(values):
        plan = type(plan)(torch.empty(0, dtype=torch.int16 if name == "solarize" else torch.uint8, device=device))
    output = getattr(batch, f"apply_{name}")(values, plan)
    torch.testing.assert_close(output, values)
    assert output.untyped_storage() is not values.untyped_storage()


@pytest.mark.parametrize("layout", ["offset", "transpose", "channels_last", "expand", "negative"])
def test_cpu_lut_leaves_storage_resizable(layout: str) -> None:
    owner = torch.arange(256, dtype=torch.uint8)
    images = owner[1:241].view(2, 3, 5, 8)
    if layout == "transpose":
        images = images.transpose(2, 3)
    elif layout == "channels_last":
        owner = images.contiguous(memory_format=torch.channels_last)
        images = owner.view_as(owner)
    elif layout == "expand":
        images = images[:1].expand_as(images)
    elif layout == "negative":
        images = torch._neg_view(images)
    expected = images.clone()
    expected[0] = 255 - expected[0]
    result = batch.apply_solarize(images, batch.SolarizePlan(torch.tensor([0, 256], dtype=torch.int16)))
    assert owner.untyped_storage().resizable()
    owner.resize_(owner.numel() + 1).zero_()
    assert torch.equal(result, expected)


@_NVIDIA
@pytest.mark.parametrize(
    ("name", "per_channel"), [("solarize", False), ("posterize", False), ("posterize", True), ("invert", False)]
)
@pytest.mark.parametrize("offset", [0, 1])
def test_cuda_packed_words_and_tail(
    name: str, offset: int, monkeypatch: pytest.MonkeyPatch, *, per_channel: bool
) -> None:
    # An odd plane size varies alignment across groups and leaves a partial tile.
    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    size = 4097
    owner = codes.repeat(3 * size + 1)
    images = owner[offset : offset + 256 * 3 * size].view(256, 3, 1, size)
    plan: batch.SolarizePlan | batch.PosterizePlan | batch.InvertPlan
    if name == "solarize":
        plan = batch.SolarizePlan(codes.short())
        expected = torch.where(images >= plan.thresholds.view(-1, 1, 1, 1), 255 - images, images)
    elif name == "posterize":
        masks = torch.tensor([128, 192, 240, 255], dtype=torch.uint8, device="cuda").repeat(64)
        if per_channel:
            masks = torch.stack((masks, masks.roll(1), masks.roll(2)), dim=1)
        plan = batch.PosterizePlan(masks)
        expected = images & masks.view(256, -1, 1, 1)
    else:
        plan = batch.InvertPlan((codes % 2) * 255)
        expected = images ^ plan.masks.view(-1, 1, 1, 1)
    with torch.cuda.device(images.device):
        kernel = cuda._kernel(images.device)
    if kernel is None:
        pytest.skip("Requires the optional NVRTC backend")
    launch = Mock(wraps=kernel.launch)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    if offset:
        monkeypatch.setattr(cuda, "_raw_stream", None)
        monkeypatch.setattr(cuda, "_current_device", None)
    with torch.cuda.stream(stream), patch.dict(cuda._KERNELS, {images.device: kernel._replace(launch=launch)}):
        result = getattr(batch, f"apply_{name}")(images, plan)
    torch.cuda.current_stream().wait_stream(stream)
    launch.assert_called_once()
    assert launch.call_args.args[8].value == stream.cuda_stream
    assert result.data_ptr() != images.data_ptr()
    assert torch.equal(result, expected)


@_NVIDIA
def test_cuda_new_host_thread_initializes_context_once() -> None:
    images = torch.full((4, 3, 512, 512), 137, device="cuda:0", dtype=torch.uint8)
    plan = batch.InvertPlan(torch.full((4,), 255, device=images.device, dtype=torch.uint8))
    torch.cuda.synchronize()
    with (
        patch.object(torch.cuda, "set_device", wraps=torch.cuda.set_device) as select,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        first = pool.submit(batch.apply_invert, images, plan).result()
        second = pool.submit(batch.apply_invert, images, plan).result()
    select.assert_called_once_with(images.device)
    assert torch.equal(first, 255 - images)
    assert torch.equal(first, second)


@_NVIDIA
@pytest.mark.parametrize("name", _OPERATIONS)
@pytest.mark.parametrize("layout", ["transpose", "channels_last"])
def test_cuda_dense_image_replay(name: str, layout: str) -> None:
    device = torch.device("cuda:0")
    kernel = cuda._kernel(device)
    if kernel is None or cuda._current_device is None or cuda._philox_state is None:
        pytest.skip("Requires NVRTC and CUDA draw reservations")
    # Non-square, unaligned and above the threshold for applying a materialized mask.
    owner = torch.arange(4 * 3 * 385 * 513 + 1, dtype=torch.uint8, device=device)
    images = (
        owner[1:].view(4, 3, 385, 513).mT if layout == "transpose" else owner[1:].view(4, 385, 513, 3).movedim(-1, 1)
    )
    saved = owner.clone()
    rng = torch.Generator(device=device).manual_seed(137)
    peer = rng.clone_state()
    options = {"num_bits": (1, 7)} if name == "posterize" else {}
    plan = _sample(name, rng, 4, **options)
    with patch.dict(cuda._KERNELS, {device: None}):
        reference = _sample(name, peer, 4, **options)
    apply = getattr(batch, f"apply_{name}")
    field = "thresholds" if name == "solarize" else "masks"
    launch = Mock(wraps=kernel.launch)
    with patch.dict(cuda._KERNELS, {device: kernel._replace(launch=launch)}):
        result = apply(images, plan)
        params = getattr(plan, field)
        assert torch.equal(params, getattr(reference, field))
        params.fill_(127)
        replay = apply(images, plan)
    functions = [call.args[0] for call in launch.call_args_list]
    op = name.encode()
    expected = [op, op] if name == "solarize" else [op + b"_draw", b"sample_masks", op]
    assert functions == [kernel.functions[cuda._NAMES.index(entry)] for entry in expected]
    with patch.dict(cuda._KERNELS, {device: None}):
        assert torch.equal(result, apply(images, reference))
        getattr(reference, field).fill_(127)
        assert torch.equal(replay, apply(images, reference))
    assert result.stride() == replay.stride() == images.stride()
    assert result.data_ptr() != images.data_ptr()
    assert torch.equal(owner, saved)
    assert torch.equal(rng.get_state(), peer.get_state())


@pytest.mark.parametrize("layout", ["crop", "planes", "batch", "expand"])
def test_cuda_non_dense_images_use_pytorch(cuda_launch: Mock, layout: str) -> None:
    # Each view has unit row stride, but the columns, planes or images are not adjacent.
    images = torch.empty((4, 3, 5, 7), dtype=torch.uint8).mT
    if layout == "crop":
        images = images[:, :, :-1]
    elif layout == "planes":
        images = images[:, ::2]
    elif layout == "batch":
        images = images[::2]
    else:
        images = images[:1].expand_as(images)
    thresholds = torch.full((images.size(0),), 128, dtype=torch.int16)
    assert cuda.solarize(images, thresholds) is None
    cuda_launch.assert_not_called()


@_NVIDIA
@pytest.mark.parametrize("view", ["transpose", "channels_last", "negative_image", "negative_mask", "strided_mask"])
def test_cuda_posterize_logical_views_use_pytorch(view: str) -> None:
    images = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(8192).view(2, 2, 512, 1024)
    masks = torch.tensor([[128, 224], [240, 255]], dtype=torch.uint8, device="cuda")
    if view == "transpose":
        images = images.transpose(2, 3)
    elif view == "channels_last":
        images = images.contiguous(memory_format=torch.channels_last)
    elif view == "negative_image":
        images = torch._neg_view(images)
    elif view == "negative_mask":
        masks = torch._neg_view(masks)
    else:
        masks = masks.transpose(0, 1)
    with patch.object(cuda, "_kernel") as lookup:
        result = batch.apply_posterize(images, batch.PosterizePlan(masks))
    lookup.assert_not_called()
    assert torch.equal(result, images & masks[:, :, None, None])


@_NVIDIA
@pytest.mark.parametrize("name", _OPERATIONS)
@pytest.mark.parametrize("size", [2**21 - 1, 2**21])
def test_cuda_dispatch_by_batch_size(name: str, size: int) -> None:
    images = torch.full((1, 1, 1, size), 137, dtype=torch.uint8, device="cuda")
    plan = _sample(name, torch.Generator(device="cuda"), 1, p=1)
    if name == "invert":
        # This threshold applies to materialized masks. Constant plans bypass dispatch.
        plan = batch.InvertPlan(plan.masks)
    elif name == "posterize":
        plan = batch.PosterizePlan(plan.masks)
    with patch.object(cuda, "_kernel", return_value=None) as lookup:
        result = getattr(batch, f"apply_{name}")(images, plan)
    assert lookup.call_count == int(name == "solarize" or size >= 2**21)
    assert torch.equal(result, torch.full_like(images, 128 if name == "posterize" else 118))


@_NVIDIA
@pytest.mark.parametrize("channels", [65535, 65536])
def test_cuda_posterize_grid_limit_counts_channel_planes(channels: int) -> None:
    images = torch.full((1, channels, 1, 64), 137, dtype=torch.uint8, device="cuda")
    masks = torch.full((1, channels), 240, dtype=torch.uint8, device="cuda")
    with patch.object(cuda, "_kernel", return_value=None) as lookup:
        result = batch.apply_posterize(images, batch.PosterizePlan(masks))
    assert lookup.call_count == int(channels == 65535)
    assert torch.equal(result, images & 240)


@_CUDA
def test_cuda_peak_detects_an_extra_uint8_buffer() -> None:
    # A non-aligned size distinguishes the requested size from an allocator's rounded size.
    images = torch.zeros((3, 1, 137, 137), dtype=torch.uint8, device="cuda")
    if not assert_cuda_output_only(images.clone, images, images):
        pytest.skip("Requires allocation statistics to detect a second buffer")
    with pytest.raises(AssertionError, match="peak grew by"):
        assert_cuda_output_only(lambda: images.clone().clone(), images, images)


@_CUDA
@pytest.mark.parametrize("stats", [{}, {"allocated_bytes.all.current": 0, "allocated_bytes.all.peak": 0}])
def test_cuda_result_checked_on_retry_without_statistics(stats: dict[str, int]) -> None:
    values = torch.full((2, 1, 4, 4), 51, dtype=torch.uint8, device="cuda")
    expected = torch.full_like(values, 204)
    operation = Mock(side_effect=[expected.clone(), values.clone()])
    previous = torch.cuda.get_sync_debug_mode()
    with patch.object(torch.cuda, "memory_stats", return_value=stats):
        assert not assert_cuda_output_only(operation, values, expected)
        with pytest.raises(AssertionError):
            assert_cuda_output_only(operation, values, expected)
    assert operation.call_count == 2
    assert torch.cuda.get_sync_debug_mode() == previous


@_CUDA
@pytest.mark.parametrize(("phase", "field"), [(0, "current"), (1, "peak"), (2, "current")])
@pytest.mark.parametrize("zero", [False, True])
def test_cuda_peak_uses_complete_counters(phase: int, field: str, *, zero: bool) -> None:
    images = torch.full((2, 1, 4, 4), 137, dtype=torch.uint8, device="cuda")
    # Each cycle records the baseline, held output and release. Only allocated bytes include rounding.
    snapshots = [
        {"requested_bytes.all.current": 64, "allocated_bytes.all.current": 1024},
        {"requested_bytes.all.peak": 96, "allocated_bytes.all.peak": 1536},
        {"requested_bytes.all.current": 64, "allocated_bytes.all.current": 1024},
    ]
    calibration = [row.copy() for row in snapshots]
    # First lose the exact measurement, then also lose the calibrated alternative.
    for cycle, metric, available in ((snapshots, "requested_bytes", True), (calibration, "allocated_bytes", False)):
        key = f"{metric}.all.{field}"
        if zero:
            cycle[phase][key] = 0
        else:
            del cycle[phase][key]
        with patch.object(torch.cuda, "memory_stats", side_effect=calibration + snapshots):
            measured = assert_cuda_output_only(images.clone, images, images)
        assert measured is available


@_CUDA
@pytest.mark.parametrize("release", [2, 5], ids=["calibration", "operation"])
@pytest.mark.parametrize("metric", ["requested_bytes", "allocated_bytes"])
def test_cuda_peak_checks_live_bytes_even_without_peak(release: int, metric: str) -> None:
    images = torch.full((2, 1, 4, 4), 137, dtype=torch.uint8, device="cuda")
    snapshots = [{"requested_bytes.all.current": 64, "allocated_bytes.all.current": 1024} for _ in range(6)]
    snapshots[release][f"{metric}.all.current"] += 256
    with (
        patch.object(torch.cuda, "memory_stats", side_effect=snapshots),
        pytest.raises(AssertionError, match="live bytes changed"),
    ):
        assert_cuda_output_only(images.clone, images, images)


@_CUDA
@pytest.mark.parametrize("size", [4, 16])
@pytest.mark.parametrize("fallback", [pytest.param(False, marks=_NVIDIA), True])
@pytest.mark.parametrize(
    ("name", "per_channel"), [("solarize", False), ("posterize", False), ("posterize", True), ("invert", False)]
)
def test_cuda_peak_and_no_sync(
    size: int, name: str, subtests: pytest.Subtests, *, fallback: bool, per_channel: bool
) -> None:
    images = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(size, 8192).view(size, 2, 1024, 1024)
    plan: batch.SolarizePlan | batch.PosterizePlan | batch.InvertPlan
    if name == "solarize":
        plan = batch.SolarizePlan(torch.tensor([51, 256] * (size // 2), device="cuda", dtype=torch.int16))
        expected = torch.where(images >= plan.thresholds.view(-1, 1, 1, 1), 255 - images, images)
    elif name == "posterize":
        masks = torch.tensor([240, 255] * (size // 2), device="cuda", dtype=torch.uint8)
        if per_channel:
            masks = torch.stack((masks, masks.roll(1)), dim=1)
        plan = batch.PosterizePlan(masks)
        expected = images & masks.view(size, -1, 1, 1)
    else:
        plan = batch.InvertPlan(torch.tensor([255, 0] * (size // 2), device="cuda", dtype=torch.uint8))
        expected = images ^ plan.masks.view(size, 1, 1, 1)
    apply = getattr(batch, f"apply_{name}")
    kernel = None if fallback else cuda._kernel(images.device)
    if not fallback and kernel is None:
        pytest.skip("Requires the optional NVRTC backend")
    launch = Mock(wraps=kernel.launch if kernel is not None else None)
    with patch.dict(cuda._KERNELS, {images.device: kernel._replace(launch=launch) if kernel is not None else None}):
        apply(images, plan)
        launch.reset_mock()
        measured = assert_cuda_output_only(lambda: apply(images, plan), images, expected)
    assert launch.call_count == int(not fallback)
    report_cuda_peak(subtests, measured=measured)


@_CUDA
def test_solarize_without_nvidia_build_skips_nvrtc() -> None:
    values = torch.full((2, 1, 4, 4), 51, dtype=torch.uint8, device="cuda")
    plan = batch.SolarizePlan(torch.tensor([51, 256], device="cuda", dtype=torch.int16))
    with patch.object(torch.version, "cuda", None), patch.object(cuda, "solarize") as accelerated:
        result = batch.apply_solarize(values, plan)
    accelerated.assert_not_called()
    assert torch.equal(result[0], 255 - values[0])
    assert torch.equal(result[1], values[1])


@_NVIDIA
@pytest.mark.parametrize("name", _OPERATIONS)
@pytest.mark.parametrize("status", [500, 2])
def test_launch_failure_never_falls_back(name: str, status: int) -> None:
    values = torch.zeros((2, 1, 1024, 1024), dtype=torch.uint8, device="cuda")
    plan = _sample(name, torch.Generator(device="cuda"), 2)
    launch = Mock(return_value=status)
    kernel = Mock(spec=_flip_rtc.Kernels, functions=cuda._NAMES, launch=launch)
    expected = torch.cuda.OutOfMemoryError if status == 2 else RuntimeError
    with (
        patch.object(torch, "empty_like", wraps=torch.empty_like) as allocate,
        patch.dict(cuda._KERNELS, {values.device: kernel}),
        pytest.raises(expected, match=f"status {status}"),
    ):
        getattr(batch, f"apply_{name}")(values, plan)
    allocate.assert_called_once_with(values)
    launch.assert_called_once()
    deferred = isinstance(plan, (batch.uint8._DeferredInvert, batch.uint8._DeferredPosterize))
    expected_kernel = f"{name}_draw".encode() if deferred else name.encode()
    assert launch.call_args.args[0] == expected_kernel
