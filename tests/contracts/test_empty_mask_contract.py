"""A mask without instances or channels gets the same output layout as a non-empty one."""

import dataclasses
import inspect

import numpy as np
import pytest

import albumentations as A
from albumentations.core.tensor import numpy_to_tensor_spatial, tensor_to_numpy_spatial
from tests.helpers.transform_cases import ALL_DUAL_TRANSFORM_CONTRACT_CASES, TransformContractCase

_ROWS = 2
_DEPTH = 4
# (target, leading axes of its NumPy layout)
_MASK_LAYOUTS = {"mask": (), "masks": (_ROWS,), "mask3d": (_DEPTH,), "masks3d": (_ROWS, _DEPTH)}


def _run(case: TransformContractCase, target: str, rows: int, channels: int, as_tensor: bool) -> np.ndarray:
    data = case.make_data(np.random.default_rng(137))
    image = data.pop("image") if "image" in data else data.pop("volume")[0]
    image = image if image.ndim == 3 else image[..., None]
    data.pop("volume", None)
    data.pop("mask3d", None)
    mask = data.pop("mask", None)

    if target.endswith("3d"):
        data["volume"] = np.stack([image] * _DEPTH)
        if "mask" in case.required_targets:
            # A per-channel `fill_mask` applies to this mask too.
            fill_count = np.size(case.init_kwargs.get("fill_mask", 0))
            data["mask"] = np.repeat(np.atleast_3d(mask), fill_count, axis=-1)
    else:
        data["image"] = image

    leading = list(_MASK_LAYOUTS[target])
    if target.startswith("masks"):
        leading[0] = rows
    data[target] = np.zeros((*leading, *image.shape[:2], channels), dtype=np.uint8)

    if as_tensor:
        for name in {"image", "volume", "mask", target}:
            if name in data:
                value = data[name] if data[name].ndim > 2 else data[name][..., None]
                data[name] = numpy_to_tensor_spatial(np.ascontiguousarray(value), name)

    transform = case.transform_cls(**case.init_kwargs, p=1)
    result = A.Compose([transform], seed=137, **case.primary_compose_kwargs)(**data)[target]
    return tensor_to_numpy_spatial(result, target) if as_tensor else result


def _with_per_channel_fill(case: TransformContractCase) -> TransformContractCase:
    return dataclasses.replace(case, init_kwargs={**case.init_kwargs, "fill_mask": (1, 2, 3)})


_PAIRS = [
    (case, target, 1)
    for case in ALL_DUAL_TRANSFORM_CONTRACT_CASES
    for target in _MASK_LAYOUTS
    if target in case.transform_cls(**case.init_kwargs).available_keys
]
_PAIRS += [
    (_with_per_channel_fill(case), target, 3)
    for case, target, _ in _PAIRS
    if "fill_mask" in inspect.signature(case.transform_cls).parameters
    # MaskDropout takes a scalar fill, and 3D padding rejects a per-channel one (#819).
    and case.transform_cls not in {A.MaskDropout, A.Pad3D, A.PadIfNeeded3D}
]


@pytest.mark.parametrize("as_tensor", [False, True], ids=["numpy", "tensor"])
@pytest.mark.parametrize(
    ("case", "target", "channels"),
    _PAIRS,
    ids=[f"{case.case_id}--{target}--c{channels}" for case, target, channels in _PAIRS],
)
def test_empty_mask_gets_the_non_empty_output_layout(
    case: TransformContractCase,
    target: str,
    channels: int,
    as_tensor: bool,
) -> None:
    reference = _run(case, target, _ROWS, channels, as_tensor)
    stacked = target.startswith("masks")
    empty_layouts = [(_ROWS, 0), (0, channels), (0, 0)] if stacked else [(_ROWS, 0)]

    for rows, empty_channels in empty_layouts:
        result = _run(case, target, rows, empty_channels, as_tensor)

        expected = list(reference.shape)
        expected[-1] = empty_channels
        if stacked and rows == 0:
            # Output rows are linear in input rows: Mosaic repeats them and CopyAndPaste adds pasted instances.
            expected[0] = 2 * _run(case, target, 1, channels, as_tensor).shape[0] - reference.shape[0]
        assert (result.shape, result.dtype) == (tuple(expected), reference.dtype), (rows, empty_channels)


@pytest.mark.parametrize("as_tensor", [False, True], ids=["numpy", "tensor"])
def test_zero_channel_result_does_not_keep_the_placeholder_alive(as_tensor: bool) -> None:
    masks = np.zeros((_ROWS, 8, 12, 0), dtype=np.uint8)
    data = {"masks": numpy_to_tensor_spatial(masks, "masks") if as_tensor else masks}

    result = A.NoOp(p=1)(**data)["masks"]

    if as_tensor:
        assert result.untyped_storage().nbytes() == 0
    else:
        assert result.base is None
