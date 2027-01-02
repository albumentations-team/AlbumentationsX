"""Batch operations must follow new images and plans when a graph or `vmap` runs them."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.jit._trace import trace as jit_trace

from albumentations.batch import (
    BrightnessContrastPlan,
    CutMixPlan,
    D4Plan,
    ErasingPlan,
    FlipPlan,
    GammaPlan,
    InputNormalizer,
    MixUpPlan,
    MultiplicativeNoisePlan,
    RandomResizedCropPlan,
    RGBShiftPlan,
    SolarizePlan,
    apply_brightness_contrast,
    apply_cutmix,
    apply_d4,
    apply_erasing,
    apply_flip_,
    apply_gamma,
    apply_mixup,
    apply_multiplicative_noise,
    apply_random_resized_crop,
    apply_rgb_shift,
    apply_solarize,
    brightness_contrast,
    cutmix,
    d4,
    erasing,
    flip,
    gain_bias,
    gamma,
    mixup,
    normalization,
    random_resized_crop,
    sample_brightness_contrast,
    sample_coarse_dropout,
    sample_cutmix,
    sample_d4,
    sample_erasing,
    sample_flip,
    sample_mixup,
    sample_multiplicative_noise,
    sample_random_resized_crop,
    sample_rgb_shift,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_DTYPES = (torch.uint8, torch.float16, torch.float32)
_BATCH = 4
_SIZE = 16
# Large enough for the CPU donor-view route of a flipped MixUp, which reads donor indices on the host.
_LARGE_SIZE = 96
_CPU = torch.device("cpu")


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _images(dtype: torch.dtype, seed: int, size: int = _SIZE) -> torch.Tensor:
    images = torch.randint(0, 256, (_BATCH, 3, size, size), dtype=torch.uint8, generator=_generator(seed))
    return images if dtype == torch.uint8 else images.to(dtype) / 255


def _cutmix_plan(seed: int) -> tuple[torch.Tensor, ...]:
    plan = sample_cutmix(
        batch_size=_BATCH, alpha=1.0, height=_SIZE, width=_SIZE, device=_CPU, generator=_generator(seed)
    )
    return plan.permutation, plan.lambdas, plan.boxes


def _erasing_plan(seed: int) -> tuple[torch.Tensor, ...]:
    plan = sample_erasing(batch_size=_BATCH, height=_SIZE, width=_SIZE, device=_CPU, generator=_generator(seed), p=0.8)
    return (plan.boxes,)


def _dropout_plan(seed: int) -> tuple[torch.Tensor, ...]:
    plan = sample_coarse_dropout(
        batch_size=_BATCH, height=_SIZE, width=_SIZE, device=_CPU, generator=_generator(seed), p=0.8
    )
    return (plan.boxes,)


def _outside_boxes(seed: int) -> tuple[torch.Tensor, ...]:
    # Boxes that leave the image, have negative ends or are inverted.
    return (torch.randint(-_SIZE, 2 * _SIZE, (_BATCH, 4), dtype=torch.int32, generator=_generator(seed)),)


def _flip_plan(seed: int) -> tuple[torch.Tensor, ...]:
    return (sample_flip(batch_size=_BATCH, direction="horizontal", device=_CPU, generator=_generator(seed)).selected,)


def _d4_plan(seed: int) -> tuple[torch.Tensor, ...]:
    return (sample_d4(batch_size=_BATCH, device=_CPU, generator=_generator(seed)).elements,)


def _mixup_plan(seed: int) -> tuple[torch.Tensor, ...]:
    plan = sample_mixup(batch_size=_BATCH, alpha=1.0, device=_CPU, generator=_generator(seed))
    return plan.permutation, plan.lambdas


def _shift_plan(seed: int) -> tuple[torch.Tensor, ...]:
    return (sample_rgb_shift(batch_size=_BATCH, device=_CPU, generator=_generator(seed), p=0.8).shifts,)


def _gain_plan(seed: int) -> tuple[torch.Tensor, ...]:
    plan = sample_multiplicative_noise(
        batch_size=_BATCH,
        channels=3,
        device=_CPU,
        generator=_generator(seed),
        multiplier_range=(0.5, 1.5),
        per_channel=True,
        p=0.8,
    )
    return (plan.multipliers,)


def _brightness_contrast_plan(seed: int) -> tuple[torch.Tensor, ...]:
    plan = sample_brightness_contrast(batch_size=_BATCH, device=_CPU, generator=_generator(seed), p=0.8)
    return plan.brightness, plan.contrast


def _crop_plan(seed: int) -> tuple[torch.Tensor, ...]:
    plan = sample_random_resized_crop(
        batch_size=_BATCH, height=_SIZE, width=_SIZE, device=_CPU, generator=_generator(seed)
    )
    return (plan.boxes,)


def _cutmix(values: torch.Tensor, *plan: torch.Tensor) -> torch.Tensor:
    return apply_cutmix(values, CutMixPlan(*plan))


def _erase(values: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    return apply_erasing(values, ErasingPlan(boxes))


def _flip_horizontal(values: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    return apply_flip_(values.clone(), FlipPlan("horizontal", selected))


def _flip_vertical(values: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    return apply_flip_(values.clone(), FlipPlan("vertical", selected))


def _d4(values: torch.Tensor, elements: torch.Tensor) -> torch.Tensor:
    return apply_d4(values, D4Plan(elements))


def _mix(values: torch.Tensor, *plan: torch.Tensor) -> torch.Tensor:
    return apply_mixup(values, MixUpPlan(*plan))


def _mix_flipped(values: torch.Tensor, *plan: torch.Tensor) -> torch.Tensor:
    return apply_mixup(values, MixUpPlan(*plan), flip_donor=True)


def _shift(values: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    return apply_rgb_shift(values, RGBShiftPlan(shifts))


def _gain(values: torch.Tensor, multipliers: torch.Tensor) -> torch.Tensor:
    return apply_multiplicative_noise(values, MultiplicativeNoisePlan(multipliers))


def _brightness_contrast(values: torch.Tensor, *plan: torch.Tensor) -> torch.Tensor:
    return apply_brightness_contrast(values, BrightnessContrastPlan(*plan))


def _crop(values: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    return apply_random_resized_crop(values, RandomResizedCropPlan(boxes), (8, 8))


_CASES = {
    "cutmix": (_cutmix, _cutmix_plan, _SIZE),
    "erasing": (_erase, _erasing_plan, _SIZE),
    "coarse_dropout": (_erase, _dropout_plan, _SIZE),
    "erasing_outside_image": (_erase, _outside_boxes, _SIZE),
    "flip_horizontal": (_flip_horizontal, _flip_plan, _SIZE),
    "flip_vertical": (_flip_vertical, _flip_plan, _SIZE),
    "d4": (_d4, _d4_plan, _SIZE),
    "mixup": (_mix, _mixup_plan, _SIZE),
    "mixup_flipped_donor": (_mix_flipped, _mixup_plan, _SIZE),
    "mixup_flipped_donor_large": (_mix_flipped, _mixup_plan, _LARGE_SIZE),
    "rgb_shift": (_shift, _shift_plan, _SIZE),
    "multiplicative_noise": (_gain, _gain_plan, _SIZE),
    "brightness_contrast": (_brightness_contrast, _brightness_contrast_plan, _SIZE),
    "random_resized_crop": (_crop, _crop_plan, _SIZE),
}


def _fx(operation: Callable[..., torch.Tensor], example: tuple, inputs: tuple) -> torch.Tensor:
    return make_fx(operation, pre_dispatch=False)(*example)(*inputs)


def _fx_pre_dispatch(operation: Callable[..., torch.Tensor], example: tuple, inputs: tuple) -> torch.Tensor:
    return make_fx(operation, pre_dispatch=True)(*example)(*inputs)


def _jit(operation: Callable[..., torch.Tensor], example: tuple, inputs: tuple) -> torch.Tensor:
    # torch 2.16 dropped the public torch.jit.trace, but the tracer still runs, for example under ONNX export.
    return jit_trace(operation, example)(*inputs)


def _compiled(operation: Callable[..., torch.Tensor], example: tuple, inputs: tuple) -> torch.Tensor:
    compiled = torch.compile(operation, backend="eager", fullgraph=True)
    compiled(*example)
    return compiled(*inputs)


def _vmap(operation: Callable[..., torch.Tensor], example: tuple, inputs: tuple) -> torch.Tensor:
    del example
    return torch.vmap(operation)(*(tensor.unsqueeze(0) for tensor in inputs)).squeeze(0)


@pytest.fixture(autouse=True)
def _fresh_compiler_cache() -> None:
    # Every case compiles the same library code, which would otherwise exhaust the recompile limit.
    torch._dynamo.reset()


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize("replay", [_fx, _fx_pre_dispatch, _jit, _compiled, _vmap])
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("case", _CASES)
def test_captured_operation_follows_new_images_and_plans(
    case: str, dtype: torch.dtype, replay: Callable[..., torch.Tensor]
) -> None:
    operation, make_plan, size = _CASES[case]
    images, changed = _images(dtype, 1, size), _images(dtype, 2, size)
    new_plan = make_plan(3)
    expected = operation(changed, *new_plan)
    # A no-op, or an operation that ignores its plan, would agree with itself below.
    assert not torch.equal(expected, changed)
    assert not torch.equal(expected, operation(changed, *make_plan(137)))

    result = replay(operation, (images, *make_plan(137)), (changed, *new_plan))

    assert result.dtype == dtype
    assert torch.equal(result, expected)


class _Solarize(torch.nn.Module):
    def forward(self, images: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
        return apply_solarize(images, SolarizePlan(thresholds))


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize(
    "replay",
    [_fx, _fx_pre_dispatch, _jit, _compiled, _vmap, None],
    ids=lambda fn: "export" if fn is None else fn.__name__,
)
def test_captured_solarize_follows_images_and_thresholds(replay: Callable[..., torch.Tensor] | None) -> None:
    images = torch.arange(256, dtype=torch.uint8).view(1, 1, 16, 16).repeat(2, 1, 1, 1)
    example = (images, torch.tensor([128, 256], dtype=torch.int16))
    inputs = (images.roll(11, -1), torch.tensor([256, 64], dtype=torch.int16))
    operation = _Solarize()
    expected = operation(*inputs)

    if replay is None:
        result = torch.export.export(operation, example).module()(*inputs)
    else:
        result = replay(operation, example, inputs)

    assert result.dtype == torch.uint8
    assert torch.equal(result, expected)


@pytest.mark.parametrize("replay", [_fx, _vmap])
@pytest.mark.parametrize("shape", [(_BATCH, _SIZE, _SIZE), (_BATCH, 3, 2, _SIZE, _SIZE)], ids=["masks", "volumes"])
@pytest.mark.parametrize("case", ["cutmix", "erasing", "coarse_dropout", "flip_vertical", "d4", "mixup_flipped_donor"])
def test_captured_operation_on_masks_and_volumes(
    case: str, shape: tuple[int, ...], replay: Callable[..., torch.Tensor]
) -> None:
    operation, make_plan, _ = _CASES[case]
    images, changed = (torch.randn(shape, generator=_generator(seed)) for seed in (1, 2))
    new_plan = make_plan(3)
    expected = operation(changed, *new_plan)

    result = replay(operation, (images, *make_plan(137)), (changed, *new_plan))

    assert torch.equal(result, expected)


def _flip_a_raster_holding_its_flags(pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The flags are the first column of the raster, which the flip overwrites.
    raster = pixels.clone()
    plan = FlipPlan("horizontal", raster[:, 0, 0])
    paired = pixels.clone()
    apply_flip_(raster, plan)
    return raster, apply_flip_(paired, plan)


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize("replay", [_fx, _fx_pre_dispatch, _jit, _compiled])
def test_captured_flip_keeps_flags_that_the_raster_views(replay: Callable[..., torch.Tensor]) -> None:
    pixels = torch.tensor([[[True, False]], [[False, True]], [[True, True]], [[False, False]]])
    expected = torch.tensor([[[False, True]], [[False, True]], [[True, True]], [[False, False]]])

    raster, paired = replay(_flip_a_raster_holding_its_flags, (pixels,), (pixels,))

    assert torch.equal(raster, expected)
    assert torch.equal(paired, expected)


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize("replay", [_fx, _jit])
def test_captured_flip_copies_flags_that_only_alias_at_replay(replay: Callable[..., torch.Tensor]) -> None:
    pixels = torch.tensor([[[True, False]], [[False, True]], [[True, True]], [[False, False]]])
    expected = torch.tensor([[[False, True]], [[False, True]], [[True, True]], [[False, False]]])

    def flip_in_place(raster: torch.Tensor, selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        plan = FlipPlan("horizontal", selected)
        paired = raster.clone()
        return apply_flip_(raster, plan), apply_flip_(paired, plan)

    raster = pixels.clone()
    result, paired = replay(flip_in_place, (pixels.clone(), pixels[:, 0, 0].clone()), (raster, raster[:, 0, 0]))

    assert torch.equal(result, expected)
    assert torch.equal(paired, expected)


@pytest.mark.parametrize("replay", [_fx, _vmap])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32])
@pytest.mark.parametrize("case", ["cutmix", "mixup"])
def test_donor_indices_of_any_integer_dtype(case: str, dtype: torch.dtype, replay: Callable[..., torch.Tensor]) -> None:
    operation, make_plan, size = _CASES[case]
    images = _images(torch.float32, 1, size)[:2]
    wide = (torch.tensor([1, 0]), *(field[:2] for field in make_plan(3)[1:]))
    narrow = (wide[0].to(dtype), *wide[1:])
    expected = operation(images, *wide)

    torch.testing.assert_close(operation(images, *narrow), expected, rtol=0, atol=0)
    torch.testing.assert_close(replay(operation, (images, *narrow), (images, *narrow)), expected, rtol=0, atol=0)


@pytest.mark.parametrize("replay", [_compiled, _vmap])
@pytest.mark.parametrize("case", ["rgb_shift", "multiplicative_noise"])
def test_captured_results_from_inference_mode_can_be_trained_on(case: str, replay: Callable[..., torch.Tensor]) -> None:
    operation, make_plan, _ = _CASES[case]
    inputs = (_images(torch.float32, 1), *make_plan(3))
    weight = torch.ones((), requires_grad=True)

    with torch.inference_mode():
        result = replay(operation, inputs, inputs)
    (result * weight).sum().backward()

    assert weight.grad is not None


@pytest.mark.parametrize("case", ["mixup", "mixup_flipped_donor", "rgb_shift", "multiplicative_noise"])
def test_vmap_in_blocks_matches_eager(case: str) -> None:
    operation, make_plan, size = _CASES[case]
    inputs = (_images(torch.uint8, 1, size), *make_plan(3))
    expected = operation(*inputs)

    # A budget of one byte puts every image in its own block.
    with patch.object(mixup, "_MIXUP_WORKSPACE_BYTES", 1), patch.object(gain_bias, "_WORKSPACE_BYTES", 1):
        result = _vmap(operation, inputs, inputs)

    assert torch.equal(result, expected)


@pytest.mark.parametrize("max_int32_tables", [0, _BATCH])
def test_captured_gamma_table_indices(max_int32_tables: int) -> None:
    images = _images(torch.uint8, 1)
    plan = GammaPlan(torch.tensor([0.5, 1.0, 1.7, 2.2]))
    expected = apply_gamma(images, plan)

    with patch.object(gamma, "_MAX_INT32_TABLES", max_int32_tables):
        result = _vmap(
            lambda values, exponents: apply_gamma(values, GammaPlan(exponents)), (), (images, plan.exponents)
        )

    assert torch.equal(result, expected)


@pytest.mark.parametrize("flip_donor", [False, True])
def test_vmap_mixup_keeps_an_empty_batch_empty(flip_donor: bool) -> None:
    images = _images(torch.uint8, 1)[:0]
    plan = MixUpPlan(torch.empty(0, dtype=torch.int64), torch.empty(0))

    result = torch.vmap(lambda values: apply_mixup(values, plan, flip_donor=flip_donor))(images.unsqueeze(0))

    assert result.shape == (1, *images.shape)


def test_captured_erasing_without_holes_keeps_the_images() -> None:
    images = _images(torch.uint8, 1)

    result = _vmap(_erase, (), (images, torch.zeros((_BATCH, 0, 4), dtype=torch.int32)))

    assert torch.equal(result, images)


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize("replay", [_fx, _jit, _compiled, _vmap])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_captured_volume_brightness_contrast_follows_new_volumes_and_plans(
    dtype: torch.dtype,
    replay: Callable[..., torch.Tensor],
) -> None:
    volumes, changed = (torch.rand((_BATCH, 3, 2, 4, 5), generator=_generator(seed)).to(dtype) for seed in (1, 2))
    new_plan = _brightness_contrast_plan(3)
    expected = apply_brightness_contrast(changed, BrightnessContrastPlan(*new_plan))

    result = replay(_brightness_contrast, (volumes, *_brightness_contrast_plan(137)), (changed, *new_plan))

    torch.testing.assert_close(result, expected, rtol=0, atol=2**-10)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_vmap_over_plans_of_one_volume(dtype: torch.dtype) -> None:
    volumes = torch.rand((_BATCH, 3, 2, 4, 5), generator=_generator(1)).to(dtype)
    plans = [_brightness_contrast_plan(3), _brightness_contrast_plan(137)]
    expected = torch.stack([_brightness_contrast(volumes, *plan) for plan in plans])

    result = torch.vmap(lambda *plan: _brightness_contrast(volumes, *plan))(*map(torch.stack, zip(*plans, strict=True)))

    torch.testing.assert_close(result, expected, rtol=0, atol=2**-10)


def _exported(operation: Callable[..., torch.Tensor], example: tuple[torch.Tensor, ...]) -> torch.nn.Module:
    class Operation(torch.nn.Module):
        def forward(self, values: torch.Tensor, *plan: torch.Tensor) -> torch.Tensor:
            return operation(values, *plan)

    batch = torch.export.Dim("batch", min=2, max=64)
    shapes = ({0: batch}, tuple({0: batch} for _ in example[1:]))
    return torch.export.export(Operation(), example, dynamic_shapes=shapes, strict=False).module()


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("case", _CASES)
def test_exported_operation_accepts_other_batch_sizes(case: str, dtype: torch.dtype) -> None:
    operation, make_plan, size = _CASES[case]
    images, changed = _images(dtype, 1, size), _images(dtype, 2, size)
    program = _exported(operation, (images, *make_plan(137)))
    # Twice the batch, with a different plan for the second half.
    larger = (torch.cat((images, changed)), *map(torch.cat, zip(make_plan(3), make_plan(137), strict=True)))

    torch.testing.assert_close(program(*larger), operation(*larger), rtol=0, atol=2**-10)


@pytest.mark.parametrize("replay", [_compiled, _vmap])
@pytest.mark.parametrize("workspace", [1, 4 * 3 * 4 * 5 * 6])
def test_captured_volume_brightness_contrast_in_blocks(
    workspace: int, replay: Callable[..., torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    volumes = torch.rand((5, 3, 3, 4, 5), generator=_generator(1))
    plan = sample_brightness_contrast(batch_size=5, device=_CPU, generator=_generator(3), p=1.0)
    inputs = (volumes, plan.brightness, plan.contrast)
    expected = _brightness_contrast(*inputs)
    # One depth slice at a time, then one volume at a time.
    monkeypatch.setattr(brightness_contrast, "_CAPTURED_VOLUME_BYTES", workspace)

    torch.testing.assert_close(replay(_brightness_contrast, inputs, inputs), expected, rtol=0, atol=2**-10)


# In-place flips cannot write batched results into an unbatched raster.
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("case", [case for case in _CASES if not case.startswith("flip")])
def test_vmap_over_plans_of_one_batch(case: str, dtype: torch.dtype) -> None:
    operation, make_plan, size = _CASES[case]
    images = _images(dtype, 1, size)
    plans = [make_plan(3), make_plan(137)]
    expected = torch.stack([operation(images, *plan) for plan in plans])

    result = torch.vmap(lambda *plan: operation(images, *plan))(*map(torch.stack, zip(*plans, strict=True)))

    assert torch.equal(result, expected)


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize("replay", [_fx, _jit, _compiled, _vmap])
@pytest.mark.parametrize("mode", ["none", "fixed", "per_sample", "per_sample_nonzero"])
def test_captured_normalizer_follows_new_images(mode: str, replay: Callable[..., torch.Tensor]) -> None:
    statistics = {"mean": [1.0, 2.0, 3.0], "standard_deviation": [2.0, 3.0, 4.0]} if mode == "fixed" else {}
    normalizer = InputNormalizer(mode, output_precision="fp32", **statistics)
    images, changed = _images(torch.uint8, 1), _images(torch.uint8, 2)

    expected = normalizer(changed)
    assert not torch.equal(expected, normalizer(images))

    result = replay(normalizer, (images,), (changed,))

    assert torch.equal(result, expected)


@pytest.mark.parametrize(
    ("module", "fused", "case"),
    [(cutmix, "_cutmix_with_cuda", "cutmix"), (erasing, "_erase_with_cuda", "erasing"), (d4, "_d4_with_cuda", "d4")],
)
def test_fused_kernels_are_not_reached_while_captured(module: ModuleType, fused: str, case: str) -> None:
    operation, make_plan, size = _CASES[case]
    example = (_images(torch.uint8, 1, size), *make_plan(137))

    with patch.object(module, fused, side_effect=AssertionError("raw kernel launches are not recorded")) as kernel:
        make_fx(operation)(*example)

    kernel.assert_not_called()


def _cuda_raster() -> MagicMock:
    raster = MagicMock(is_cuda=True)
    raster.shape = (_BATCH, 3, _SIZE, _SIZE)
    raster.is_contiguous.return_value = True
    raster.is_neg.return_value = False
    return raster


@pytest.mark.parametrize("pre_dispatch", [False, True])
@pytest.mark.parametrize(
    "can_launch",
    [
        lambda: brightness_contrast._can_use_cuda(_cuda_raster()),
        lambda: random_resized_crop._resize_with_cuda(_cuda_raster(), MagicMock(), (8, 8)) is not None,
    ],
    ids=["brightness_contrast", "random_resized_crop"],
)
def test_cuda_launches_are_disabled_during_fx_tracing(can_launch: Callable[[], bool], pre_dispatch: bool) -> None:
    def probe(values: torch.Tensor) -> torch.Tensor:
        return values + int(can_launch())

    with patch.object(random_resized_crop, "_cuda_module"):
        assert can_launch()
        graph = make_fx(probe, pre_dispatch=pre_dispatch)(torch.zeros(1))

    assert graph(torch.zeros(1)).item() == 0


@pytest.mark.parametrize("pre_dispatch", [False, True])
def test_mixup_raw_cuda_launches_are_disabled_during_fx_tracing(pre_dispatch: bool) -> None:
    def probe(values: torch.Tensor) -> torch.Tensor:
        return values + int(mixup._can_mix_directly(values, values, values))

    assert mixup._can_mix_directly(*[torch.zeros(1)] * 3)
    graph = make_fx(probe, pre_dispatch=pre_dispatch)(torch.zeros(1))

    assert graph(torch.zeros(1)).item() == 0


@pytest.mark.parametrize("pre_dispatch", [False, True])
def test_flip_cuda_kernel_is_not_reached_while_captured(pre_dispatch: bool) -> None:
    def probe(values: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
        with patch.object(torch.Tensor, "is_cuda", True):
            return apply_flip_(values, FlipPlan("horizontal", selected))

    with patch.object(flip, "try_flip", side_effect=AssertionError("raw kernel launches are not recorded")) as kernel:
        make_fx(probe, pre_dispatch=pre_dispatch)(_images(torch.uint8, 1), *_flip_plan(137))

    kernel.assert_not_called()


@pytest.mark.parametrize("pre_dispatch", [False, True])
def test_normalizer_cuda_fusion_is_disabled_during_fx_tracing(pre_dispatch: bool) -> None:
    data = MagicMock()
    data.device = torch.device("cuda")
    data.is_neg.return_value = False
    data.names = ()
    data.numel.return_value = _BATCH

    def probe(values: torch.Tensor) -> torch.Tensor:
        return values + int(normalization._can_fuse_input(data))

    # Make the mock pass every other condition, so only the capture check can reject it.
    with patch.object(normalization, "Tensor", type(data)):
        assert normalization._can_fuse_input(data)
        graph = make_fx(probe, pre_dispatch=pre_dispatch)(torch.zeros(1))

    assert graph(torch.zeros(1)).item() == 0
