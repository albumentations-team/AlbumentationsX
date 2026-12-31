"""Behavior and memory contracts for batch MixUp."""

from __future__ import annotations

import math
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import FunctionType, SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

import albumentations.batch.mixup as mixing
from albumentations.batch import InputNormalizer, MixUpPlan, apply_mixup, sample_mixup
from tests.helpers.tensor_memory import measure_peak_tensor_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal


def test_mixup_pairs_leave_an_odd_sample_untouched() -> None:
    plan = sample_mixup(
        batch_size=3, alpha=1.0, device=torch.device("cpu"), generator=torch.Generator().manual_seed(137)
    )
    assert torch.count_nonzero(plan.permutation == torch.arange(3)) == 1
    untouched = int(torch.nonzero(plan.permutation == torch.arange(3), as_tuple=False).item())
    assert plan.lambdas[untouched] == 1


@pytest.mark.parametrize("mode", ["pair", "element", "batch"])
def test_mixup_draws_are_reproducible_from_the_supplied_generator(mode: mixing.MixingMode) -> None:
    first = sample_mixup(
        batch_size=4,
        alpha=0.7,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(137),
        mode=mode,
    )
    second = sample_mixup(
        batch_size=4,
        alpha=0.7,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(137),
        mode=mode,
    )
    torch.testing.assert_close(first.permutation, second.permutation)
    torch.testing.assert_close(first.lambdas, second.lambdas)


def test_mixup_batch_mode_shares_one_weight_except_for_the_unpaired_sample() -> None:
    plan = sample_mixup(
        batch_size=5,
        alpha=1.0,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(137),
        mode="batch",
    )
    paired = plan.permutation != torch.arange(5)
    assert paired.sum() == 4
    torch.testing.assert_close(plan.lambdas[~paired], torch.ones(1))
    torch.testing.assert_close(plan.lambdas[paired], plan.lambdas[paired][0].expand(4))


def test_mixup_preserves_uint8_transport_contract_with_explicit_rounding() -> None:
    plan = MixUpPlan(permutation=torch.tensor([1, 0]), lambdas=torch.tensor([0.5, 0.5]))
    mixed = apply_mixup(torch.tensor([[[[0]]], [[[255]]]], dtype=torch.uint8), plan)
    assert mixed.dtype is torch.uint8
    assert mixed.flatten().tolist() == [128, 128]


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_mixup_flips_only_the_donor_width(dtype: torch.dtype) -> None:
    values = torch.tensor([[[[0, 4], [8, 12]]], [[[20, 28], [32, 40]]]], dtype=dtype)
    original = values.clone()
    plan = MixUpPlan(torch.tensor([1, 0]), torch.tensor([0.75, 0.5]))
    expected = torch.tensor([[[[7, 8], [16, 17]]], [[[12, 14], [22, 24]]]], dtype=dtype)
    torch.testing.assert_close(apply_mixup(values, plan, flip_donor=True), expected)
    torch.testing.assert_close(apply_mixup(values, plan, flip_donor=False), apply_mixup(values, plan))
    torch.testing.assert_close(values, original)


def test_mixup_rejects_flipping_class_targets() -> None:
    plan = MixUpPlan(torch.tensor([1, 0]), torch.tensor([0.75, 0.5]))
    with pytest.raises(ValueError, match="spatial tensors"):
        apply_mixup(torch.ones(2, 10), plan, flip_donor=True)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("flip_donor", [False, True])
def test_mixup_bounds_workspace_without_changing_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, flip_donor: bool
) -> None:
    """Force multiple blocks and compare against one full-tensor interpolation."""
    values = (torch.arange(9 * 2 * 3 * 64 * 65) % 251).reshape(9, 2, 3, 64, 65).to(dtype).transpose(-1, -2)
    original = values.clone()
    plan = MixUpPlan(torch.tensor([8, 0, 7, 1, 6, 2, 5, 3, 4]), torch.linspace(0, 1, len(values)))
    workspace = 2 * values[0].numel() * torch.float32.itemsize
    monkeypatch.setattr(mixing, "_MIXUP_WORKSPACE_BYTES", workspace)
    reference_float = values.float()
    donors = reference_float[plan.permutation]
    if flip_donor:
        donors = donors.flip((-1,))
    reference = torch.lerp(reference_float, donors, (1 - plan.lambdas).view(-1, 1, 1, 1, 1))
    expected = reference.round().clamp(0, 255).to(dtype) if dtype == torch.uint8 else reference.to(dtype)
    result, peak_bytes = measure_peak_tensor_bytes(
        lambda: apply_mixup(values, plan, flip_donor=flip_donor), tmp_path / f"{dtype}-{flip_donor}.json"
    )
    workspace_blocks = 1 if dtype is torch.float32 else 3
    assert peak_bytes <= result.numel() * result.element_size() + workspace_blocks * workspace + 4096
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(values, original)


def test_batch_operations_return_training_inputs_outside_autograd() -> None:
    """Check graph isolation and the model's ability to save the outputs for backward."""
    values = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2).requires_grad_()
    lambdas = torch.tensor([0.75, 0.25], requires_grad=True)
    permutation = torch.tensor([1, 0])
    normalizer = InputNormalizer("per_sample_nonzero", output_precision="fp32")

    with torch.autograd.forward_ad.dual_level():
        dual_values = torch.autograd.forward_ad.make_dual(values, torch.ones_like(values))
        dual_lambdas = torch.autograd.forward_ad.make_dual(lambdas, torch.ones_like(lambdas))
        plan = MixUpPlan(permutation, dual_lambdas)
        mixed = apply_mixup(dual_values, plan)
        flipped = apply_mixup(dual_values, plan, flip_donor=True)
        normalized = normalizer(dual_values)
        for output in (mixed, flipped, normalized):
            assert torch.autograd.forward_ad.unpack_dual(output).tangent is None
            assert not output.requires_grad
            assert not output.is_inference()

    model = torch.nn.Linear(4, 1, bias=False)
    batch = normalized.flatten(1) + mixed.flatten(1) + flipped.flatten(1)
    model(batch).sum().backward()
    torch.testing.assert_close(model.weight.grad, batch.sum(dim=0, keepdim=True))
    assert values.grad is None
    assert lambdas.grad is None


@pytest.mark.parametrize("flip_donor", [False, True])
def test_mixup_donor_flip_supports_an_empty_batch(flip_donor: bool) -> None:
    values = torch.empty((0, 2, 3, 7), dtype=torch.float16)
    plan = MixUpPlan(torch.empty(0, dtype=torch.int64), torch.empty(0))

    result = apply_mixup(values, plan, flip_donor=flip_donor)

    torch.testing.assert_close(result, values)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_mixup_interpolates_with_weights_in_other_float_dtypes(dtype: torch.dtype) -> None:
    values = torch.tensor([0.0, 4.0], dtype=torch.float32)
    lambdas = torch.tensor([0.75, 0.25], dtype=dtype)
    result = apply_mixup(values, MixUpPlan(torch.tensor([1, 0]), lambdas))

    torch.testing.assert_close(result, torch.tensor([1.0, 1.0], dtype=torch.float32))


@pytest.mark.parametrize(
    ("targets", "expected"),
    [
        ([[2.0], [10.0]], [[4.0], [8.0]]),
        ([[0.9, 0.1], [0.2, 0.8]], [[0.725, 0.275], [0.375, 0.625]]),
    ],
)
def test_mixup_reuses_the_input_plan_for_float_targets(
    targets: list[list[float]],
    expected: list[list[float]],
) -> None:
    plan = MixUpPlan(permutation=torch.tensor([1, 0]), lambdas=torch.tensor([0.75, 0.75]))
    inputs = torch.tensor([[[[0.0]]], [[[4.0]]]], dtype=torch.float16)
    torch.testing.assert_close(apply_mixup(inputs, plan).flatten(), torch.tensor([1.0, 3.0], dtype=torch.float16))
    torch.testing.assert_close(apply_mixup(torch.tensor(targets), plan), torch.tensor(expected))


def test_mixup_can_use_the_input_plan_to_soften_class_labels() -> None:
    plan = MixUpPlan(permutation=torch.tensor([1, 0]), lambdas=torch.tensor([0.75, 0.75]))
    labels = torch.nn.functional.one_hot(torch.tensor([0, 1]), num_classes=2).float()

    mixed_labels = apply_mixup(labels, plan)

    torch.testing.assert_close(mixed_labels, torch.tensor([[0.75, 0.25], [0.25, 0.75]]))


def test_mixup_beta_sampling_returns_finite_batch_lambdas() -> None:
    plan = sample_mixup(
        batch_size=8,
        alpha=1.0,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(137),
    )

    assert torch.isfinite(plan.lambdas).all()
    assert torch.all((plan.lambdas >= 0) & (plan.lambdas <= 1))


@pytest.mark.parametrize("alpha", [float("nan"), float("inf"), -float("inf")])
def test_mixup_rejects_nonfinite_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="finite positive alpha"):
        sample_mixup(
            batch_size=2,
            alpha=alpha,
            device=torch.device("cpu"),
            generator=torch.Generator().manual_seed(137),
        )


@pytest.mark.parametrize("alpha", [0.01, 1e-40])
def test_mixup_small_alpha_concentrates_weights_at_both_endpoints(alpha: float) -> None:
    plan = sample_mixup(
        batch_size=4096,
        alpha=alpha,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(137),
    )
    low_fraction = (plan.lambdas <= 0.01).float().mean()
    high_fraction = (plan.lambdas >= 0.99).float().mean()

    assert 0.45 < low_fraction < 0.55
    assert 0.45 < high_fraction < 0.55


def test_mixup_large_finite_alpha_rounds_to_the_midpoint() -> None:
    plan = sample_mixup(
        batch_size=2,
        alpha=1e300,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(137),
    )

    torch.testing.assert_close(plan.lambdas, torch.full((2,), 0.5))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_mixup_donor_flip_example(device: str) -> None:
    images = torch.tensor([[[0.0, 4.0, 8.0]], [[12.0, 20.0, 28.0]]], device=device)
    plan = MixUpPlan(torch.tensor([1, 0], device=device), torch.tensor([0.75, 0.5], device=device))
    assert apply_mixup(images, plan, flip_donor=True).tolist() == [[[7, 8, 9]], [[10, 12, 14]]]
    standard = [[[3, 8, 13]], [[6, 12, 18]]]
    assert apply_mixup(images, plan).tolist() == standard
    assert apply_mixup(images, plan, flip_donor=False).tolist() == standard
    assert apply_mixup(torch.eye(2, device=device), plan).tolist() == [[0.75, 0.25], [0.5, 0.5]]


@pytest.mark.parametrize("shape", [(2, 3, 5), (2, 4, 3, 5), (2, 4, 2, 3, 5), (2, 3, 1)])
def test_mixup_donor_flip_width_coordinates(shape: tuple[int, ...]) -> None:
    values = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    plan = MixUpPlan(torch.tensor([1, 0]), torch.zeros(2))
    expected = values[[1, 0]][..., list(reversed(range(shape[-1])))]
    assert torch.equal(apply_mixup(values, plan, flip_donor=True), expected)


@pytest.mark.parametrize("shape", [(), (2,), (0, 2)])
def test_mixup_donor_flip_rejects_low_rank(shape: tuple[int, ...]) -> None:
    batch = shape[0] if shape else 0
    plan = MixUpPlan(torch.arange(batch), torch.ones(batch))
    with pytest.raises(ValueError):
        apply_mixup(torch.empty(shape), plan, flip_donor=True)


def test_mixup_donor_flip_manual_self_match() -> None:
    values = torch.tensor([[[0.0, 4.0, 8.0]]])
    plan = MixUpPlan(torch.tensor([0]), torch.tensor([0.75]))
    assert apply_mixup(values, plan, flip_donor=True).tolist() == [[[2, 4, 6]]]
    with pytest.raises(TypeError):
        apply_mixup(values, plan, True)


@pytest.mark.parametrize("mode", ["pair", "element", "batch"])
def test_mixup_donor_flip_sampled_plan(mode: mixing.MixingMode) -> None:
    generator = torch.Generator().manual_seed(137)
    values = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3)
    plan = sample_mixup(batch_size=5, alpha=1.0, device=values.device, generator=generator, mode=mode)
    original = values.clone()
    donors = plan.permutation.clone()
    weights = plan.lambdas.clone()
    cpu_state = torch.get_rng_state()
    sampler_state = generator.get_state()
    flipped = apply_mixup(values, plan, flip_donor=True)
    standard = apply_mixup(values, plan)
    explicit = apply_mixup(values, plan, flip_donor=False)
    assert torch.equal(torch.get_rng_state(), cpu_state)
    assert torch.equal(generator.get_state(), sampler_state)
    assert torch.equal(standard, explicit)
    for index, (donor, weight) in enumerate(zip(donors, weights, strict=True)):
        recipient = weight * original[index]
        donor_values = original[donor]
        torch.testing.assert_close(standard[index], recipient + (1 - weight) * donor_values)
        torch.testing.assert_close(flipped[index], recipient + (1 - weight) * donor_values[:, [2, 1, 0]])
    if mode == "pair":
        self_match = donors == torch.arange(5)
        assert self_match.sum() == 1
        assert torch.equal(flipped[self_match], original[self_match])
    flipped.zero_()
    assert torch.equal(values, original)
    assert torch.equal(plan.permutation, donors)
    assert torch.equal(plan.lambdas, weights)


@pytest.mark.parametrize(
    ("shape", "dtype", "weight_dtype", "index_dtype"),
    [
        ((17, 32, 32), torch.bfloat16, torch.float32, torch.int64),
        ((17, 32, 32), torch.bfloat16, torch.float16, torch.int64),
        ((17, 32, 32), torch.float64, torch.float32, torch.int64),
        ((17, 32, 32), torch.int64, torch.float32, torch.int64),
        ((4096, 1, 1), torch.bfloat16, torch.float16, torch.int32),
        ((4096, 1, 1), torch.float32, torch.float16, torch.int32),
    ],
)
def test_mixup_bounds_workspace_for_reflected_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    index_dtype: torch.dtype,
) -> None:
    """Small CPU samples exercise the same block gather as accelerator tensors."""
    values = (torch.arange(math.prod(shape)) % 251).reshape(shape).to(dtype)
    indices = torch.arange(-1, -len(values) - 1, -1, dtype=index_dtype)
    plan = MixUpPlan(indices, torch.full((len(values),), 0.25, dtype=weight_dtype))
    workspace = 64 * 1024
    monkeypatch.setattr(mixing, "_MIXUP_WORKSPACE_BYTES", workspace)

    result, peak_bytes = measure_peak_tensor_bytes(
        lambda: apply_mixup(values, plan, flip_donor=True), tmp_path / "memory.json"
    )

    expected = 0.25 * values.float() + 0.75 * values.flip((0, -1)).float()
    torch.testing.assert_close(result, expected.to(dtype), rtol=0, atol=0)
    assert peak_bytes - result.nbytes <= workspace


def test_mixup_bounds_workspace_for_oversized_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    values = torch.arange(8 * 32 * 64, dtype=torch.float32).reshape(8, 32, 64)
    plan = MixUpPlan(torch.arange(7, -1, -1), torch.full((8,), 0.75))
    monkeypatch.setattr(mixing, "_MIXUP_WORKSPACE_BYTES", 4096)
    batch, height, width = torch.meshgrid(torch.arange(8), torch.arange(32), torch.arange(64), indexing="ij")
    expected = 0.75 * values[batch, height, width] + 0.25 * values[7 - batch, height, 63 - width]
    result, peak_bytes = measure_peak_tensor_bytes(
        lambda: apply_mixup(values, plan, flip_donor=True), tmp_path / "memory.json"
    )
    assert torch.equal(result, expected)
    assert peak_bytes <= result.nbytes + 2 * values[0].nbytes + 4096


def test_mixup_numeric_transport_uint8() -> None:
    # Half-integers round to even. Extrapolation must saturate both ends.
    values = torch.tensor([[[0, 2]], [[1, 1]], [[0, 255]], [[0, 255]]], dtype=torch.uint8)
    plan = MixUpPlan(torch.tensor([1, 0, 3, 2]), torch.tensor([0.5, 0.5, 2.0, 2.0], dtype=torch.float16))
    assert apply_mixup(values, plan, flip_donor=True).tolist() == [[[0, 2]], [[2, 0]], [[0, 255]], [[0, 255]]]


@pytest.mark.parametrize(
    ("dtype", "endpoint", "recipient_weight", "expected"),
    [
        (torch.float16, 32768, 2**-26, [2**-11, 32768]),
        (torch.uint8, 3, 0.5 - 2**-25, [1, 2]),
    ],
)
def test_mixup_donor_flip_numeric_transport_keeps_recipient_weight(
    dtype: torch.dtype, endpoint: int, recipient_weight: float, expected: list[float]
) -> None:
    values = torch.tensor([[[endpoint, 0]]], dtype=dtype)
    plan = MixUpPlan(torch.tensor([0]), torch.tensor([recipient_weight], dtype=torch.float32))
    assert apply_mixup(values, plan, flip_donor=True).tolist() == [[expected]]


def test_mixup_numeric_transport_float64() -> None:
    values = torch.tensor([[[0.0, 16_777_217.0]]], dtype=torch.float64)
    plan = MixUpPlan(torch.tensor([0]), torch.tensor([0.5], dtype=torch.float64))
    result = apply_mixup(values, plan, flip_donor=True)
    assert result.dtype == torch.float64
    assert result.tolist() == [[[8_388_608.0, 8_388_608.0]]]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("recipient_weight", [1.0, 0.0, 0.5])
def test_mixup_donor_flip_large_opposite_endpoints(dtype: torch.dtype, recipient_weight: float) -> None:
    values = torch.tensor([[[2e38, -2e38]]], dtype=torch.float32).to(dtype)
    plan = sample_mixup(batch_size=1, alpha=1.0, device=values.device, generator=torch.Generator().manual_seed(137))
    if recipient_weight == 1:
        assert plan.lambdas.item() == 1
        expected = values
    else:
        plan = MixUpPlan(plan.permutation, torch.tensor([recipient_weight]))
        expected = values[..., [1, 0]] if recipient_weight == 0 else torch.zeros_like(values)
    assert torch.equal(apply_mixup(values, plan, flip_donor=True), expected)


@pytest.mark.parametrize("width", [mixing._CPU_DONOR_VIEW_MIN_ELEMENTS - 1, mixing._CPU_DONOR_VIEW_MIN_ELEMENTS])
def test_mixup_donor_flip_cpu_view_boundary(width: int) -> None:
    values = torch.arange(6 * width, dtype=torch.float32).reshape(3, 1, 2 * width)[..., ::2]
    original = values.clone()
    # Two recipients share the last donor. Both index spellings must resolve to the same row.
    plan = MixUpPlan(torch.tensor([-1, 2, 0], dtype=torch.int32), torch.tensor([0.0, 0.5, 1.0]))
    result = apply_mixup(values, plan, flip_donor=True)
    reversed_last = original[2, :, torch.arange(width - 1, -1, -1)]
    expected = torch.stack((reversed_last, 0.5 * (original[1] + reversed_last), original[2]))
    assert torch.equal(result, expected)
    assert torch.equal(values, original)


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


def _reference_mixup(values: torch.Tensor, plan: MixUpPlan, *, flip_donor: bool) -> torch.Tensor:
    with patch.object(mixing, "_cuda_mixup_module", return_value=None):
        return apply_mixup(values, plan, flip_donor=flip_donor)


def _cuda_values(dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(137)
    if dtype is torch.uint8:
        return torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8, generator=generator)
    return (torch.randn(shape, device="cuda", generator=generator) * 100).to(dtype)


def test_cpu_batches_never_reach_the_cuda_kernel() -> None:
    values = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
    plan = MixUpPlan(torch.tensor([1, 0]), torch.tensor([0.25, 0.75]))
    with patch.object(mixing, "_cuda_mixup_module") as module:
        apply_mixup(values, plan)
    module.assert_not_called()


class _MixupBackend(NamedTuple):
    call: Callable[[], torch.Tensor | None]
    driver_available: Callable[[torch.device], bool]
    active: PropertyMock
    launch: Mock
    clock: Mock


def _load_mixup_backend(*, interpret: bool = False) -> _MixupBackend:
    """Exercise the backend on CPU without importing Triton or replacing the live CUDA module."""
    active_lookup = PropertyMock()
    launch = Mock(return_value=None)

    class Driver:
        active = active_lookup

    class JITFunction(dict[tuple[int, int], Mock]):
        pass

    kernel = {(1, 2): launch}
    runtime = SimpleNamespace(driver=Driver(), JITFunction=JITFunction)
    triton = SimpleNamespace(
        runtime=runtime, jit=lambda _: kernel if interpret else JITFunction(kernel), cdiv=lambda *_: 1
    )
    modules = {
        "triton": triton,
        "triton.language": SimpleNamespace(tensor=object, constexpr=object),
        "triton.language.extra.libdevice": SimpleNamespace(),
        "triton.compiler.errors": SimpleNamespace(CompilationError=SyntaxError),
        "triton.runtime.errors": SimpleNamespace(),
    }
    with patch.dict(sys.modules, modules), patch("time.monotonic", return_value=137.0) as clock:
        backend = runpy.run_path(str(Path(mixing.__file__).with_name("_mixup_cuda.py")))

    def call() -> torch.Tensor | None:
        with patch.object(torch.cuda, "device", return_value=nullcontext()):
            return backend["mixup"](torch.zeros(2, 1), torch.tensor([1, 0]), torch.full((2,), 0.5), flip_donor=False)

    return _MixupBackend(call, backend["_driver_available"], active_lookup, launch, clock)


def _find_compiler() -> None:
    raise RuntimeError("Failed to find C compiler. Please specify via CC environment variable.")


def libcuda_dirs() -> None:
    raise AssertionError("libcuda.so cannot found!\nPlease refresh the linker cache.")


@pytest.mark.parametrize(
    ("discover", "module", "error"),
    [
        (_find_compiler, "triton.runtime.build", RuntimeError),
        (libcuda_dirs, "triton.backends.nvidia.driver", AssertionError),
    ],
)
def test_mixup_driver_failure_and_retry(discover: Callable[[], None], module: str, error: type[Exception]) -> None:
    backend = _load_mixup_backend()
    # Give the same exception two origins, as when a custom build hook raises Triton's diagnostic.
    missing = FunctionType(discover.__code__, {"__name__": module})
    backend.active.side_effect = missing
    with (
        patch.object(torch, "empty_like", side_effect=AssertionError("unexpected output allocation")),
        patch.object(torch, "ones", side_effect=AssertionError("unexpected donor flag allocation")),
    ):
        for now, attempts in ((137.0, 1), (137.999, 1), (138.0, 2), (138.999, 2)):
            backend.clock.return_value = now
            assert backend.call() is None
            assert backend.active.call_count == attempts
    backend.launch.assert_not_called()

    backend.clock.return_value = 139.0
    backend.active.side_effect = discover
    with pytest.raises(error):
        backend.call()
    backend.launch.assert_not_called()
    backend.active.side_effect = None
    backend.launch.side_effect = lambda *args, **kwargs: missing()
    with pytest.raises(error):
        backend.call()
    backend.launch.assert_called_once()
    # Neither a launch error nor a cancelled launch should start a new pause.
    backend.launch.side_effect = None
    assert backend.call() is None
    assert backend.call() is None
    assert backend.launch.call_count == 3


def test_mixup_driver_pause_is_per_device() -> None:
    backend = _load_mixup_backend()
    first, second = torch.device("cuda:0"), torch.device("cuda:1")
    backend.active.side_effect = FunctionType(_find_compiler.__code__, {"__name__": "triton.runtime.build"})
    assert not backend.driver_available(first)
    backend.active.assert_called_once()

    backend.active.side_effect = None
    assert backend.driver_available(second)
    assert backend.active.call_count == 2
    backend.clock.return_value = 137.999
    assert not backend.driver_available(first)
    assert backend.active.call_count == 2
    backend.clock.return_value = 138.0
    assert backend.driver_available(first)
    assert backend.active.call_count == 3


@pytest.mark.parametrize("error", [RuntimeError, AssertionError, torch.cuda.OutOfMemoryError])
def test_mixup_propagates_other_driver_errors(error: type[Exception]) -> None:
    backend = _load_mixup_backend()
    backend.active.side_effect = error("driver failure")
    with pytest.raises(error, match="driver failure"):
        backend.call()
    backend.launch.assert_not_called()


def test_mixup_interpreter_skips_driver_setup() -> None:
    backend = _load_mixup_backend(interpret=True)
    backend.active.side_effect = AssertionError("unexpected driver setup")
    backend.call()
    backend.active.assert_not_called()
    backend.launch.assert_called_once()


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "flip_donor"),
    [
        (torch.uint8, False),
        (torch.uint8, True),
        (torch.float16, False),
        (torch.float16, True),
        (torch.bfloat16, False),
        (torch.bfloat16, True),
        (torch.float32, False),
        (torch.float32, True),
    ],
)
@pytest.mark.parametrize("shape", [(1, 3, 5, 7), (7, 3, 33, 31), (16, 3, 64, 64), (4, 3, 2, 3, 17), (3, 2049)])
@pytest.mark.parametrize("mode", ["pair", "element", "batch"])
@pytest.mark.parametrize("permutation_dtype", [torch.int32, torch.int64])
def test_mixup_cuda_matches_the_unfused_blend_bit_for_bit(
    dtype: torch.dtype,
    flip_donor: bool,
    shape: tuple[int, ...],
    mode: mixing.MixingMode,
    permutation_dtype: torch.dtype,
) -> None:
    if flip_donor and len(shape) < 3:
        pytest.skip("Donor flipping needs spatial dimensions.")
    values = _cuda_values(dtype, shape)
    drawn = sample_mixup(
        batch_size=shape[0],
        alpha=0.4,
        device=values.device,
        generator=torch.Generator(device="cuda").manual_seed(137),
        mode=mode,
    )
    plan = MixUpPlan(drawn.permutation.to(permutation_dtype), drawn.lambdas)
    expected = _reference_mixup(values, plan, flip_donor=flip_donor)
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    with (
        patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")),
        patch.object(cuda, "mixup", wraps=cuda.mixup) as fused,
    ):
        actual = apply_mixup(values, plan, flip_donor=flip_donor)
    fused.assert_called_once()
    assert torch.equal(actual, expected)
    if expected.is_floating_point():
        assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("flip_donor", [False, True])
def test_mixup_cuda_rounds_uint8_ties_to_even_and_keeps_endpoint_weights(flip_donor: bool) -> None:
    values = torch.tensor([[0, 255, 1, 2]], device="cuda", dtype=torch.uint8).repeat(2, 1).reshape(2, 1, 2, 2)
    for weights in ([0.5, 0.5], [0.0, 1.0], [1e-8, 1 - 1e-8], [0.25, 0.75]):
        plan = MixUpPlan(torch.tensor([1, 0], device="cuda"), torch.tensor(weights, device="cuda"))
        assert torch.equal(
            apply_mixup(values, plan, flip_donor=flip_donor),
            _reference_mixup(values, plan, flip_donor=flip_donor),
        )


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("flip_donor", [False, True])
def test_mixup_cuda_keeps_near_endpoint_weights_bit_exact(dtype: torch.dtype, flip_donor: bool) -> None:
    values = torch.tensor([[[[0.0, 2.0]]], [[[1.0, 0.0]]]], device="cuda", dtype=dtype)
    for weights in (
        [0.0, 1.0],
        [1e-8, 1 - 1e-8],
        [1 - 1e-8, 1e-8],
        [1.0 - 2**-24, 2**-24],
        [2**-24, 1.0 - 2**-24],
    ):
        plan = MixUpPlan(
            torch.tensor([1, 0], device="cuda"),
            torch.tensor(weights, device="cuda", dtype=torch.float32),
        )
        expected = _reference_mixup(values, plan, flip_donor=flip_donor)
        with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")):
            actual = apply_mixup(values, plan, flip_donor=flip_donor)
        assert torch.equal(actual, expected)
        assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "flip_donor"),
    [(torch.uint8, True), (torch.bfloat16, False), (torch.bfloat16, True), (torch.float32, True)],
)
def test_mixup_cuda_allocates_only_the_result(dtype: torch.dtype, flip_donor: bool) -> None:
    values = _cuda_values(dtype, (16, 3, 128, 128))
    plan = sample_mixup(
        batch_size=16, alpha=0.4, device=values.device, generator=torch.Generator(device="cuda").manual_seed(137)
    )
    apply_mixup(values, plan, flip_donor=flip_donor)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = apply_mixup(values, plan, flip_donor=flip_donor)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= result.numel() * result.element_size() + 4096
    assert result is not values and result.data_ptr() != values.data_ptr()
    assert torch.equal(result, _reference_mixup(values, plan, flip_donor=flip_donor))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "flip_donor"),
    [
        (torch.uint8, False),
        (torch.uint8, True),
        (torch.bfloat16, False),
        (torch.bfloat16, True),
        (torch.float32, True),
    ],
)
def test_mixup_cuda_falls_back_on_compilation_failure(dtype: torch.dtype, flip_donor: bool) -> None:
    values = _cuda_values(dtype, (4, 3, 8, 8))
    plan = sample_mixup(
        batch_size=4, alpha=0.4, device=values.device, generator=torch.Generator(device="cuda").manual_seed(137)
    )
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    error = cuda.COMPILATION_ERRORS[0](None, None, "Unable to compile")
    with patch.object(cuda, "mixup", side_effect=error) as fused:
        actual = apply_mixup(values, plan, flip_donor=flip_donor)
    fused.assert_called_once()
    assert torch.equal(actual, _reference_mixup(values, plan, flip_donor=flip_donor))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "flip_donor", "layout"),
    [
        (torch.float64, False, "contiguous"),
        (torch.float64, True, "contiguous"),
        (torch.uint8, False, "strided"),
        (torch.uint8, True, "channels_last"),
        (torch.float16, True, "channels_last"),
        (torch.bfloat16, True, "channels_last"),
        (torch.float32, True, "channels_last"),
    ],
)
def test_mixup_cuda_leaves_unsupported_inputs_to_the_unfused_path(
    dtype: torch.dtype, flip_donor: bool, layout: Literal["contiguous", "strided", "channels_last"]
) -> None:
    values = _cuda_values(dtype, (4, 3, 8, 16))
    if layout == "strided":
        values = values[..., ::2]
    elif layout == "channels_last":
        values = values.contiguous(memory_format=torch.channels_last)
    plan = sample_mixup(
        batch_size=4, alpha=0.4, device=values.device, generator=torch.Generator(device="cuda").manual_seed(137)
    )
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    with patch.object(cuda, "mixup") as fused:
        apply_mixup(values, plan, flip_donor=flip_donor)
    fused.assert_not_called()


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("flip_donor", [False, True])
def test_mixup_cuda_wraps_negative_donor_indices_like_the_gather(flip_donor: bool) -> None:
    backing = torch.tensor([200, 0, 100], device="cuda", dtype=torch.uint8).reshape(3, 1, 1, 1).repeat(1, 1, 1, 2)
    values = backing[1:]
    plan = MixUpPlan(torch.tensor([-1, 0], device="cuda"), torch.tensor([0.5, 0.5], device="cuda"))
    assert torch.equal(
        apply_mixup(values, plan, flip_donor=flip_donor),
        _reference_mixup(values, plan, flip_donor=flip_donor),
    )


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("flip_donor", [False, True])
@pytest.mark.parametrize("weights", ["sliced", "expanded"])
def test_mixup_cuda_reads_strided_weights_like_the_gather(flip_donor: bool, weights: str) -> None:
    values = torch.tensor([[[[0, 0]]], [[[100, 100]]]], device="cuda", dtype=torch.uint8)
    lambdas = (
        torch.tensor([0.25, 0.75, 0.5, 0.5], device="cuda")[::2]
        if weights == "sliced"
        else torch.tensor(0.4, device="cuda").expand(2)
    )
    plan = MixUpPlan(torch.tensor([1, 0], device="cuda"), lambdas)
    assert torch.equal(
        apply_mixup(values, plan, flip_donor=flip_donor),
        _reference_mixup(values, plan, flip_donor=flip_donor),
    )


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(("donors", "valid"), [([2, 0, -3], True), ([3, 0, 1], False), ([0, 1, -4], False)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
def test_mixup_cuda_reports_donors_outside_the_batch_through_a_device_assertion(
    donors: list[int], valid: bool, dtype: torch.dtype
) -> None:
    values = _cuda_values(dtype, (3, 1, 4, 4))
    plan = MixUpPlan(torch.tensor(donors, device="cuda"), torch.tensor([0.5, 0.5, 0.5], device="cuda"))
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    with (
        patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")),
        patch.object(cuda.torch, "_assert_async") as assertion,
    ):
        apply_mixup(values, plan)
    torch.cuda.synchronize()
    assertion.assert_called_once()
    assert bool(assertion.call_args.args[0].item()) is valid


class _TensorSubclass(torch.Tensor):
    pass


def _make_cuda_batch(
    dtype: torch.dtype, shape: tuple[int, ...], layout: Literal["contiguous", "channels_last"] = "contiguous"
) -> torch.Tensor:
    values = _cuda_values(dtype, shape)
    return values.contiguous(memory_format=torch.channels_last) if layout == "channels_last" else values


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [(1, 3, 5, 7), (7, 3, 5, 17), (3, 3, 2, 1025), (2, 3, 1, 5), (2, 3, 4, 1), (2, 1, 4, 5)],
)
@pytest.mark.parametrize("mode", ["pair", "element", "batch"])
@pytest.mark.parametrize("permutation_dtype", [torch.int32, torch.int64])
def test_mixup_cuda_channels_last_matches_unfused_bit_for_bit(
    dtype: torch.dtype,
    shape: tuple[int, int, int, int],
    mode: mixing.MixingMode,
    permutation_dtype: torch.dtype,
) -> None:
    values = _make_cuda_batch(dtype, shape, "channels_last")
    original = values.clone()
    assert values.is_contiguous(memory_format=torch.channels_last)
    drawn = sample_mixup(
        batch_size=shape[0],
        alpha=0.4,
        device=values.device,
        generator=torch.Generator(device="cuda").manual_seed(137),
        mode=mode,
    )
    plan = MixUpPlan(drawn.permutation.to(permutation_dtype), drawn.lambdas)
    saved_donors, saved_weights = plan.permutation.clone(), plan.lambdas.clone()
    expected = _reference_mixup(values, plan, flip_donor=False)
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    with (
        patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")),
        patch.object(cuda, "mixup", wraps=cuda.mixup) as fused,
    ):
        actual = apply_mixup(values, plan, flip_donor=False)
    fused.assert_called_once()
    source = fused.call_args.args[0]
    assert source.data_ptr() == values.data_ptr()
    assert source.stride() == values.stride()
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    assert actual.untyped_storage().data_ptr() != values.untyped_storage().data_ptr()
    assert torch.equal(actual, expected)
    if expected.is_floating_point():
        assert torch.equal(torch.signbit(actual), torch.signbit(expected))
    assert torch.equal(values, original)
    assert torch.equal(plan.permutation, saved_donors)
    assert torch.equal(plan.lambdas, saved_weights)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "layout", "flip_donor"),
    [
        (torch.bfloat16, "contiguous", False),
        (torch.bfloat16, "contiguous", True),
        (torch.float32, "contiguous", True),
        (torch.uint8, "channels_last", False),
        (torch.float16, "channels_last", False),
        (torch.bfloat16, "channels_last", False),
        (torch.float32, "channels_last", False),
    ],
)
def test_mixup_cuda_manual_tile_boundaries_and_storage(
    dtype: torch.dtype, layout: Literal["contiguous", "channels_last"], flip_donor: bool
) -> None:
    manual = torch.tensor([[[0, 4, 8]], [[12, 20, 28]]], device="cuda", dtype=dtype)
    expected_rows = [[[7, 8, 9]], [[10, 12, 14]]] if flip_donor else [[[3, 8, 13]], [[6, 12, 18]]]
    expected_manual = torch.tensor(expected_rows, device="cuda", dtype=dtype)
    if layout == "channels_last":
        offsets = torch.tensor([0, 32, 64], device="cuda", dtype=dtype).view(1, 3, 1, 1)
        manual = (manual.unsqueeze(1) + offsets).contiguous(memory_format=torch.channels_last)
        expected_manual = (expected_manual.unsqueeze(1) + offsets).contiguous(memory_format=torch.channels_last)
    manual_plan = MixUpPlan(torch.tensor([-1, 0], device="cuda"), torch.tensor([0.75, 0.5], device="cuda"))
    with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")):
        actual_manual = apply_mixup(manual, manual_plan, flip_donor=flip_donor)
    assert actual_manual.stride() == expected_manual.stride()
    assert torch.equal(actual_manual, expected_manual)

    shapes = ((3, 4, 5),) if layout == "channels_last" else ((1, 1023), (1, 1, 1024), (1, 1, 1, 1025), (3, 2, 1))
    donors = torch.tensor([-4, -1, 3, 3], device="cuda")
    weights = torch.tensor([0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.5], device="cuda", dtype=torch.float64)[::2]
    for shape in shapes:
        sliced = _make_cuda_batch(dtype, (5, *shape), layout)[1:]
        original_sliced = sliced.clone()
        assert sliced.storage_offset() > 0
        with patch.object(mixing, "_MIXUP_WORKSPACE_BYTES", 1):
            expected_sliced = _reference_mixup(sliced, MixUpPlan(donors, weights), flip_donor=flip_donor)
        with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")):
            actual_sliced = apply_mixup(sliced, MixUpPlan(donors, weights), flip_donor=flip_donor)
        assert actual_sliced.stride() == expected_sliced.stride()
        assert actual_sliced.untyped_storage().data_ptr() != sliced.untyped_storage().data_ptr()
        assert torch.equal(actual_sliced, expected_sliced)
        if expected_sliced.is_floating_point():
            assert torch.equal(torch.signbit(actual_sliced), torch.signbit(expected_sliced))
        actual_sliced.zero_()
        assert torch.equal(sliced, original_sliced)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_mixup_cuda_channels_last_memory_stride_and_device_assertion(dtype: torch.dtype) -> None:
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    weird_single = _make_cuda_batch(dtype, (2, 3, 4, 5), "channels_last").as_strided((1, 3, 4, 5), (999, 1, 15, 3))
    single_plan = MixUpPlan(torch.tensor([0], device="cuda"), torch.tensor([0.25], device="cuda"))
    expected_single = _reference_mixup(weird_single, single_plan, flip_donor=False)
    with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")):
        actual_single = apply_mixup(weird_single, single_plan)
    assert actual_single.stride() == expected_single.stride()
    assert torch.equal(actual_single, expected_single)

    mem_values = _make_cuda_batch(dtype, (16, 3, 128, 128), "channels_last")
    mem_plan = sample_mixup(
        batch_size=16, alpha=0.4, device=mem_values.device, generator=torch.Generator(device="cuda").manual_seed(137)
    )
    apply_mixup(mem_values, mem_plan)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = apply_mixup(mem_values, mem_plan)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= result.numel() * result.element_size() + 4096

    bad_values = _make_cuda_batch(dtype, (3, 3, 4, 4), "channels_last")
    for bad_index in (3, -4):
        bad_plan = MixUpPlan(torch.tensor([0, bad_index, 1], device="cuda"), torch.ones(3, device="cuda"))
        with (
            patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")),
            patch.object(cuda.torch, "_assert_async") as assertion,
        ):
            apply_mixup(bad_values, bad_plan)
        torch.cuda.synchronize()
        assertion.assert_called_once()
        assert bool(assertion.call_args.args[0].item()) is False


@pytest.mark.usefixtures("triton_cuda")
def test_mixup_cuda_channels_last_uint8_rounding_and_clamping() -> None:
    rows = [[0, 2, 0], [1, 1, 255], [0, 255, 0], [255, 0, 255]]
    values = torch.tensor(rows, dtype=torch.uint8, device="cuda").view(4, 1, 1, 3)
    values = values.repeat(1, 3, 1, 1).contiguous(memory_format=torch.channels_last)
    plan = MixUpPlan(torch.tensor([1, 0, 3, 2], device="cuda"), torch.tensor([0.5, 0.5, 2.0, 2.0], device="cuda"))
    with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")):
        mixed = apply_mixup(values, plan)
    assert mixed[:, 0, 0].tolist() == [[0, 2, 128], [0, 2, 128], [0, 255, 0], [255, 0, 255]]


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_mixup_cuda_reflected_opposite_endpoints_avoid_fp32_overflow(dtype: torch.dtype, weight: float) -> None:
    extreme = torch.tensor([[[2e38, -2e38]]], device="cuda", dtype=dtype)
    expected = {0.0: extreme.flip((-1,)), 0.5: torch.zeros_like(extreme), 1.0: extreme}[weight]
    plan = MixUpPlan(torch.tensor([0], device="cuda"), torch.tensor([weight], device="cuda"))
    with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")):
        actual = apply_mixup(extreme, plan, flip_donor=True)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, expected)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mixup_cuda_reflected_recipient_precision(dtype: torch.dtype) -> None:
    values = torch.tensor([[[32768, 1, 0]]], device="cuda", dtype=dtype).repeat(3, 1, 1)
    weights = torch.tensor([2**-26, 0.5 - 2**-25, 0.5 + 2**-24], device="cuda")
    plan = MixUpPlan(torch.arange(3, device="cuda"), weights)
    expected = _reference_mixup(values, plan, flip_donor=True)
    with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")):
        actual = apply_mixup(values, plan, flip_donor=True)
    assert actual[0, 0, 0].item() == 2**-11
    assert torch.equal(actual, expected)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "layout", "flip_donor"),
    [
        (torch.bfloat16, "contiguous", False),
        (torch.bfloat16, "contiguous", True),
        (torch.float32, "contiguous", True),
        (torch.float16, "channels_last", False),
        (torch.bfloat16, "channels_last", False),
        (torch.float32, "channels_last", False),
    ],
)
def test_mixup_cuda_preserves_signed_zeros_and_autograd_isolation(
    dtype: torch.dtype, layout: Literal["contiguous", "channels_last"], flip_donor: bool
) -> None:
    zeros = torch.tensor([[[0.0, -0.0, 0.0, -0.0]], [[-0.0, -0.0, 0.0, 0.0]]], device="cuda", dtype=dtype)
    if layout == "channels_last":
        zeros = zeros.unsqueeze(1).repeat(1, 3, 1, 1).contiguous(memory_format=torch.channels_last)
    zeros.requires_grad_()
    zero_plan = MixUpPlan(torch.tensor([1, 0], device="cuda"), torch.tensor([0.5, 0.0], device="cuda"))
    expected = _reference_mixup(zeros.detach(), zero_plan, flip_donor=flip_donor)
    with (
        torch.autograd.forward_ad.dual_level(),
        patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")),
    ):
        dual_zeros = torch.autograd.forward_ad.make_dual(zeros, torch.ones_like(zeros))
        mixed = apply_mixup(dual_zeros, zero_plan, flip_donor=flip_donor)
        assert torch.autograd.forward_ad.unpack_dual(mixed).tangent is None
    assert not mixed.requires_grad and not mixed.is_inference()
    assert mixed.stride() == expected.stride()
    assert torch.equal(mixed, expected)
    assert torch.equal(torch.signbit(mixed), torch.signbit(expected))
    projection = torch.nn.Parameter(torch.ones(mixed[0].numel(), 1, device="cuda"))
    (mixed.reshape(2, -1).float() @ projection).sum().backward()
    assert projection.grad is not None and zeros.grad is None


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "layout", "flip_donor"),
    [
        (torch.float16, "contiguous", False),
        (torch.bfloat16, "contiguous", False),
        (torch.float32, "contiguous", False),
        (torch.uint8, "channels_last", False),
        (torch.float16, "channels_last", False),
        (torch.bfloat16, "channels_last", False),
        (torch.float32, "channels_last", False),
        (torch.bfloat16, "contiguous", True),
        (torch.float32, "contiguous", True),
    ],
)
@pytest.mark.parametrize("pre_dispatch", [False, True])
def test_mixup_cuda_falls_back_during_fx_tracing_and_replays_new_plans(
    dtype: torch.dtype, layout: Literal["contiguous", "channels_last"], flip_donor: bool, pre_dispatch: bool
) -> None:
    def mix(data: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return apply_mixup(data, MixUpPlan(indices, weights), flip_donor=flip_donor)

    raw = torch.arange(120, device="cuda", dtype=torch.uint8 if dtype is torch.uint8 else torch.float32)
    values = raw.to(dtype).reshape(2, 3, 4, 5)
    changed = values.flip((-1,))
    if layout == "channels_last":
        values = values.contiguous(memory_format=torch.channels_last)
        changed = changed.contiguous(memory_format=torch.channels_last)
    else:
        changed = changed.contiguous()
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    with patch.object(cuda, "mixup", side_effect=AssertionError("fused kernel executed during FX tracing")):
        graph = make_fx(mix, pre_dispatch=pre_dispatch)(
            values, torch.arange(2, device="cuda"), torch.ones(2, device="cuda")
        )
    plan = MixUpPlan(torch.tensor([1, 0], device="cuda"), torch.tensor([0.75, 0.5], device="cuda"))
    replayed = graph(changed, plan.permutation, plan.lambdas)
    expected = _reference_mixup(changed, plan, flip_donor=flip_donor)
    assert replayed.stride() == expected.stride()
    assert not torch.equal(replayed, values)
    assert torch.equal(replayed, expected)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "layout", "flip_donor"),
    [
        (torch.uint8, "channels_last", False),
        (torch.float16, "channels_last", False),
        (torch.bfloat16, "channels_last", False),
        (torch.uint8, "strided", False),
        (torch.float16, "strided", False),
        (torch.bfloat16, "strided", False),
        (torch.bfloat16, "contiguous", True),
        (torch.float32, "contiguous", True),
    ],
)
def test_mixup_cuda_falls_back_for_vmap(
    dtype: torch.dtype, layout: Literal["contiguous", "strided", "channels_last"], flip_donor: bool
) -> None:
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    plan = MixUpPlan(torch.tensor([1, 0], device="cuda"), torch.tensor([0.75, 0.5], device="cuda"))
    if layout == "strided":
        sample = _cuda_values(dtype, (2, 3, 4, 10))[..., ::2]
    else:
        sample = _make_cuda_batch(dtype, (2, 3, 4, 5), layout)
    batches = sample.unsqueeze(0).expand(3, -1, -1, -1, -1)
    if layout != "contiguous":
        assert not batches[0].is_contiguous()
    expected = torch.stack([_reference_mixup(batch, plan, flip_donor=flip_donor) for batch in batches])
    with patch.object(cuda, "mixup", side_effect=AssertionError("fused kernel executed inside vmap")):
        if dtype is torch.float32 and flip_donor:
            # PyTorch's unfused float32 reflected path uses addcmul(..., out=...), which vmap does not batch.
            with pytest.raises(RuntimeError, match=r"aten::addcmul\.out"):
                torch.vmap(lambda batch: apply_mixup(batch, plan, flip_donor=flip_donor))(batches)
        else:
            actual = torch.vmap(lambda batch: apply_mixup(batch, plan, flip_donor=flip_donor))(batches)
            assert torch.equal(actual, expected)


@pytest.mark.usefixtures("triton_cuda")
def test_mixup_cuda_falls_back_for_views_subclasses_empty_and_grid_limits() -> None:
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    values = _cuda_values(torch.bfloat16, (2, 3, 4, 5))
    cl_values = values.contiguous(memory_format=torch.channels_last)
    donors = torch.tensor([1, 0], device="cuda")
    weights = torch.tensor([0.75, 0.5], device="cuda")
    plan = MixUpPlan(donors, weights)
    fallback_cases = [
        (values._neg_view(), plan, False),
        (values.as_subclass(_TensorSubclass), plan, False),
        (cl_values._neg_view(), plan, False),
        (cl_values.as_subclass(_TensorSubclass), plan, False),
        (values.unsqueeze(2).repeat(1, 1, 2, 1, 1).contiguous(memory_format=torch.channels_last_3d), plan, False),
        (values[:1].contiguous(memory_format=torch.channels_last).expand(2, -1, -1, -1), plan, False),
        (values, MixUpPlan(donors._neg_view(), weights), False),
        (values, MixUpPlan(donors.as_subclass(_TensorSubclass), weights), False),
        (values, MixUpPlan(donors, weights._neg_view()), False),
        (values, MixUpPlan(donors, weights.as_subclass(_TensorSubclass)), False),
        (values, MixUpPlan(donors, weights.clone().requires_grad_()), False),
        (torch.empty((2, 3, 4, 0), device="cuda", dtype=torch.float32), plan, True),
    ]
    for candidate_values, candidate_plan, flip_donor in fallback_cases:
        expected = _reference_mixup(candidate_values, candidate_plan, flip_donor=flip_donor)
        with patch.object(cuda, "mixup", side_effect=AssertionError("unexpected fused kernel")):
            assert torch.equal(apply_mixup(candidate_values, candidate_plan, flip_donor=flip_donor), expected)

    for dtype, layout, flip_donor in (
        (torch.bfloat16, "contiguous", False),
        (torch.uint8, "channels_last", False),
        (torch.float32, "contiguous", True),
    ):
        for size, expect_fused in ((65535, True), (65536, False)):
            grid_values = _make_cuda_batch(dtype, (size, 3, 1, 2), layout)
            grid_plan = MixUpPlan(torch.arange(size, device="cuda"), torch.full((size,), 0.5, device="cuda"))
            expected_grid = _reference_mixup(grid_values, grid_plan, flip_donor=flip_donor)
            if expect_fused:
                with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("unexpected unfused fallback")):
                    actual_grid = apply_mixup(grid_values, grid_plan, flip_donor=flip_donor)
            else:
                with patch.object(cuda, "mixup", side_effect=AssertionError("unexpected fused kernel")):
                    actual_grid = apply_mixup(grid_values, grid_plan, flip_donor=flip_donor)
            assert torch.equal(actual_grid, expected_grid)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "layout", "flip_donor"),
    [
        (torch.bfloat16, "contiguous", False),
        (torch.float16, "channels_last", False),
        (torch.float32, "channels_last", False),
        (torch.bfloat16, "contiguous", True),
        (torch.float32, "contiguous", True),
    ],
)
def test_mixup_cuda_falls_back_on_cancelled_launch_async_compile_and_missing_detectors(
    dtype: torch.dtype,
    layout: Literal["contiguous", "channels_last"],
    flip_donor: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    values = _make_cuda_batch(dtype, (2, 3, 4, 5), layout)
    plan = MixUpPlan(torch.tensor([1, 0], device="cuda"), torch.tensor([0.75, 0.5], device="cuda"))
    expected = _reference_mixup(values, plan, flip_donor=flip_donor)

    with (
        patch.object(cuda, "_mixup_kernel", {(1, 2): lambda *args, **kwargs: None}),
        patch.object(cuda.torch, "_assert_async") as assertion,
    ):
        assert torch.equal(apply_mixup(values, plan, flip_donor=flip_donor), expected)
    assertion.assert_not_called()

    with monkeypatch.context() as ctx:
        ctx.setattr(cuda.triton, "AsyncCompileMode", None, raising=False)
        assert cuda.can_compile() is True

    async_mode = getattr(cuda.triton, "AsyncCompileMode", None)
    if async_mode is not None:
        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            async_mode(executor),
            patch.object(cuda, "mixup", side_effect=AssertionError("unexpected fused launch in AsyncCompileMode")),
        ):
            for _ in range(2):
                assert torch.equal(apply_mixup(values, plan, flip_donor=flip_donor), expected)
        with patch.object(mixing, "_mixup_blocks", side_effect=AssertionError("expected fused recovery")):
            assert torch.equal(apply_mixup(values, plan, flip_donor=flip_donor), expected)

    for detector in (
        "_get_proxy_mode",
        "_get_current_dispatch_mode",
        "_get_current_function_mode",
        "_is_tracing",
        "_are_functorch_transforms_active",
    ):
        with (
            monkeypatch.context() as ctx,
            patch.object(cuda, "mixup", side_effect=AssertionError("unexpected fused launch without detector")),
        ):
            ctx.setattr(mixing, detector, None)
            assert torch.equal(apply_mixup(values, plan, flip_donor=flip_donor), expected)


@pytest.mark.usefixtures("triton_cuda")
@pytest.mark.parametrize(
    ("dtype", "layout", "flip_donor"),
    [
        (torch.bfloat16, "contiguous", False),
        (torch.uint8, "channels_last", False),
        (torch.float32, "channels_last", False),
        (torch.bfloat16, "contiguous", True),
        (torch.float32, "contiguous", True),
    ],
)
@pytest.mark.parametrize("mode_kind", ["dispatch", "function"])
def test_mixup_cuda_falls_back_inside_custom_dispatch_and_function_modes(
    dtype: torch.dtype,
    layout: Literal["contiguous", "channels_last"],
    flip_donor: bool,
    mode_kind: Literal["dispatch", "function"],
) -> None:
    cuda = pytest.importorskip("albumentations.batch._mixup_cuda")
    values = _make_cuda_batch(dtype, (2, 3, 4, 5), layout)
    plan = MixUpPlan(torch.tensor([1, 0], device="cuda"), torch.tensor([0.75, 0.5], device="cuda"))
    expected = _reference_mixup(values, plan, flip_donor=flip_donor)
    seen: list[object] = []

    class _RecordDispatch(TorchDispatchMode):
        def __torch_dispatch__(
            self, func: object, types: object, args: tuple[object, ...] = (), kwargs: dict[str, object] | None = None
        ) -> object:
            seen.append(func)
            return func(*args, **(kwargs or {}))  # type: ignore[operator]

    class _RecordFunction(TorchFunctionMode):
        def __torch_function__(
            self, func: object, types: object, args: tuple[object, ...] = (), kwargs: dict[str, object] | None = None
        ) -> object:
            seen.append(func)
            return func(*args, **(kwargs or {}))  # type: ignore[operator]

    mode = _RecordDispatch() if mode_kind == "dispatch" else _RecordFunction()
    with (
        patch.object(cuda, "mixup", side_effect=AssertionError(f"fused kernel ran inside {mode_kind} mode")),
        mode,
    ):
        actual = apply_mixup(values, plan, flip_donor=flip_donor)
    assert seen
    assert actual.stride() == expected.stride()
    assert torch.equal(actual, expected)
