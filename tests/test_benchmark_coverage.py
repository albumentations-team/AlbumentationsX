from __future__ import annotations

import copy
import importlib
from collections import Counter
from typing import Any

import numpy as np
import pytest

import albumentations
from tools import benchmark_coverage
from tools.benchmark_coverage import coverage_details, coverage_diff


def _coverage_for(transform_name: str) -> dict[str, Any]:
    details = coverage_details()
    transforms = {item["name"]: item for item in details["transforms"]}
    return transforms[transform_name]


def _transform_names_requiring_contract_layer(details: dict[str, Any], contract: str, layer: str) -> set[str]:
    return {
        transform["name"]
        for transform in details["transforms"]
        if layer in transform["performance_contract"][contract]["required_layers"]
    }


def _case_ids_for_layer(transform: dict[str, Any], layer: str) -> set[str]:
    return {case["case_id"] for case in transform["asv_cases"] if case["layer"] == layer}


@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("dtype", ["uint8", "float16", "float32"])
def test_normalize_benchmark_executes_its_declared_channel_and_dtype_routes(channels: int, dtype: str) -> None:
    benchmark_class = importlib.import_module("benchmarks.test_family_matrix").TimePixelFullMatrix
    benchmark = benchmark_class()
    benchmark.setup(f"normalize|small|{channels}|{dtype}")

    result = benchmark.transform(image=benchmark.image)["image"]

    assert result.shape == benchmark.image.shape
    assert result.dtype == (np.float16 if dtype == "float16" else np.float32)
    assert np.isfinite(result).all()


def test_benchmark_coverage_details_account_for_every_public_transform() -> None:
    details = coverage_details()

    assert details["schema_version"] == 6
    assert details["public_transforms"] == len(details["transforms"])
    assert (
        details["layer_counts"]["catalog_smoke"] + details["summary"]["dedicated_tensor_transforms"]
        == details["public_transforms"]
    )
    assert details["summary"]["contract_failures"] == 0
    assert details["contract_failures"] == []
    status_counts = details["summary"]["performance_contract_status_counts"]
    assert status_counts["batch"]["covered"] == len(
        _transform_names_requiring_contract_layer(details, "batch", "batch_matrix"),
    )
    assert status_counts["parameter_sensitivity"]["covered"] == len(
        _transform_names_requiring_contract_layer(details, "parameter_sensitivity", "parameter_sensitivity"),
    )


def test_benchmark_coverage_details_expose_deep_hot_path_layers() -> None:
    resize = _coverage_for("Resize")

    assert resize["smoke_only"] is False
    assert resize["class"] == {
        "module": "albumentations.augmentations.geometric.resize",
        "public_api": "albumentations.Resize",
        "qualname": "Resize",
    }
    assert resize["benchmark_spec"]["constructor_params"] == {"height": 128, "width": 128}
    assert resize["benchmark_spec"]["route"] == "image"
    assert {"annotation_scaling", "direct_kernel", "family_matrix", "geometry", "memory"}.issubset(
        resize["families"],
    )
    assert {"annotation_scaling", "catalog_smoke", "direct_kernel", "family_matrix", "memory"}.issubset(
        resize["layers"],
    )
    assert {
        ("catalog_smoke", "Resize"),
        ("family_matrix", "resize|small|1|uint8"),
        ("direct_kernel", "resize|small|1|uint8"),
        ("memory", "peakmem_resize_large_rgb"),
    }.issubset({(case["layer"], case["case_id"]) for case in resize["asv_cases"]})
    assert resize["scenario_contract"]["sizes"] == ["small", "medium", "large"]
    assert resize["scenario_contract"]["channels"] == [1, 3, 5]
    assert resize["scenario_contract"]["dtypes"] == ["uint8", "float16", "float32"]
    assert resize["scenario_contract"]["annotation_counts"] == [10, 100, 1000]
    assert resize["scenario_contract"]["batch_sizes"] == [4, 8]
    assert resize["scenario_axis_contracts"]["family_matrix"]["skipped"] == {}
    assert resize["scenario_axis_contracts"]["batch_matrix"]["skipped"] == {"sizes": ["large"]}
    assert resize["performance_contract"]["annotation"]["status"] == "covered"
    assert resize["performance_contract"]["batch"]["status"] == "covered"
    assert resize["performance_contract"]["direct_kernel"]["status"] == "covered"
    assert resize["performance_contract"]["memory"]["status"] == "covered_advisory"
    assert resize["performance_contract"]["parameter_sensitivity"]["status"] == "not_required"
    assert resize["performance_contract"]["batch"]["required_layers"] == ["batch_matrix"]
    assert {"bboxes", "image", "images", "masks"}.issubset(resize["scenario_contract"]["targets"])
    assert "peakmem_resize_large_rgb" in resize["scenario_contract"]["memory_cases"]
    assert {"geometry_annotation", "geometry_image"}.issubset(
        resize["scenario_contract"]["direct_kernel_groups"],
    )


def test_benchmark_coverage_details_map_volumetric_matrix_to_public_transforms() -> None:
    center_crop3d = _coverage_for("CenterCrop3D")

    assert center_crop3d["smoke_only"] is False
    assert "volumetric_matrix" in center_crop3d["layers"]


def test_benchmark_coverage_details_map_batch_matrix_to_public_transforms() -> None:
    horizontal_flip = _coverage_for("HorizontalFlip")

    assert horizontal_flip["smoke_only"] is False
    assert "batch_matrix" in horizontal_flip["layers"]
    assert horizontal_flip["performance_contract"]["batch"]["status"] == "covered"
    assert set(horizontal_flip["performance_contract"]["batch"]["implementation_methods"]) == {
        "apply_to_images",
        "apply_to_masks",
    }
    assert {"images", "masks"}.issubset(horizontal_flip["scenario_contract"]["targets"])
    assert {
        ("batch_matrix", "horizontal_flip|images|small|1|uint8|4"),
        ("batch_matrix", "horizontal_flip|images_and_masks|small|1|uint8|4"),
    }.issubset({(case["layer"], case["case_id"]) for case in horizontal_flip["asv_cases"]})


def test_benchmark_coverage_details_map_spatter_modes_to_batch_matrix() -> None:
    spatter = _coverage_for("Spatter")

    assert spatter["performance_contract"]["batch"]["status"] == "covered"
    assert spatter["scenario_contract"]["channels"] == [3]
    assert spatter["scenario_contract"]["dtypes"] == ["uint8", "float16", "float32"]
    assert spatter["scenario_contract"]["batch_sizes"] == [2, 4, 8, 16]
    assert spatter["scenario_contract"]["sizes"] == ["small", "medium", "large"]
    assert {"compose_batch", "direct_batch"}.issubset(spatter["scenario_contract"]["scopes"])
    assert "peakmem_spatter_batch_large_rgb" in spatter["scenario_contract"]["memory_cases"]
    assert (
        "memory",
        "benchmarks.test_batch_matrix.PeakMemorySpatterBatchMatrix.peakmem_spatter_batch_large_rgb",
    ) in {(case["layer"], case["benchmark"]) for case in spatter["asv_cases"]}
    assert {
        "spatter_mud|direct_images|large|3|float32|16",
        "spatter_mud|images|small|3|uint8|4",
        "spatter_rain|direct_images|small|3|uint8|2",
        "spatter_mud|images|medium|3|float32|8",
        "spatter_rain|images|small|3|uint8|4",
        "spatter_rain|images|large|3|float32|16",
    }.issubset({case["case_id"] for case in spatter["asv_cases"] if case["layer"] == "batch_matrix"})


def test_benchmark_coverage_details_map_illumination_modes_to_batch_matrix() -> None:
    illumination = _coverage_for("Illumination")
    expected_case_ids = set(benchmark_coverage.ILLUMINATION_DIRECT_CASES)
    expected_case_ids.update(
        case_id for case_id in benchmark_coverage.IMAGE_BATCH_CASES if case_id.startswith("illumination_")
    )

    assert illumination["performance_contract"]["batch"]["status"] == "covered"
    assert illumination["scenario_contract"]["channels"] == [1, 3, 5]
    assert illumination["scenario_contract"]["dtypes"] == ["uint8", "float16", "float32"]
    assert illumination["scenario_contract"]["batch_sizes"] == [2, 4, 8, 16]
    assert illumination["scenario_contract"]["sizes"] == ["small", "medium", "large"]
    assert {"compose_batch", "direct_batch"}.issubset(illumination["scenario_contract"]["scopes"])
    assert _case_ids_for_layer(illumination, "batch_matrix") == expected_case_ids


def test_benchmark_coverage_details_map_plasma_brightness_contrast_issue_matrix() -> None:
    plasma = _coverage_for("PlasmaBrightnessContrast")
    batch_cases = [case for case in plasma["asv_cases"] if case["layer"] == "batch_matrix"]
    batch_case_ids = {case["case_id"] for case in batch_cases}
    memory_cases = [case for case in plasma["asv_cases"] if case["layer"] == "memory"]
    expected_batch_case_ids = {
        *benchmark_coverage.PLASMA_BRIGHTNESS_CONTRAST_DIRECT_CASES,
        *benchmark_coverage.PLASMA_BRIGHTNESS_CONTRAST_IMAGE_CASES,
        *benchmark_coverage.PLASMA_BRIGHTNESS_CONTRAST_VOLUME_CASES,
    }

    assert plasma["performance_contract"]["batch"]["status"] == "covered"
    assert plasma["scenario_contract"]["channels"] == [1, 3, 5]
    assert plasma["scenario_contract"]["dtypes"] == ["uint8", "float16", "float32"]
    assert plasma["scenario_contract"]["batch_sizes"] == [1, 2, 4, 5, 8, 16, 3]
    assert plasma["scenario_contract"]["sizes"] == ["small", "medium", "large"]
    assert {"compose_batch", "compose_volume", "direct_batch"}.issubset(plasma["scenario_contract"]["scopes"])
    assert {"images", "volume"}.issubset(plasma["scenario_contract"]["targets"])
    assert len(batch_cases) == len(batch_case_ids) == len(expected_batch_case_ids) == 816
    assert batch_case_ids == expected_batch_case_ids
    assert Counter(case_id.split("|")[1] for case_id in batch_case_ids) == {
        "direct_images": 378,
        "images": 378,
        "volume": 60,
    }
    assert Counter((case_id.split("|")[0], case_id.split("|")[1]) for case_id in batch_case_ids) == {
        ("plasma_brightness_contrast", "direct_images"): 162,
        ("plasma_brightness_contrast", "images"): 162,
        ("plasma_brightness_contrast", "volume"): 27,
        ("plasma_brightness_contrast_brightness_only", "direct_images"): 108,
        ("plasma_brightness_contrast_brightness_only", "images"): 108,
        ("plasma_brightness_contrast_zero", "direct_images"): 108,
        ("plasma_brightness_contrast_zero", "images"): 108,
        ("plasma_brightness_contrast_zero", "volume"): 33,
    }
    assert {
        "plasma_brightness_contrast|direct_images|large|5|float32|16",
        "plasma_brightness_contrast|direct_images|small|1|uint8|1",
        "plasma_brightness_contrast|direct_images|small|1|uint8|4",
        "plasma_brightness_contrast|direct_images|small|1|uint8|5",
        "plasma_brightness_contrast|images|large|5|float32|16",
        "plasma_brightness_contrast|images|small|1|uint8|1",
        "plasma_brightness_contrast_zero|direct_images|large|5|float32|16",
        "plasma_brightness_contrast_zero|images|small|1|uint8|1",
        "plasma_brightness_contrast_brightness_only|direct_images|large|5|uint8|2",
        "plasma_brightness_contrast_brightness_only|direct_images|large|5|uint8|4",
        "plasma_brightness_contrast_brightness_only|images|large|5|uint8|5",
        "plasma_brightness_contrast|volume|medium|3|float32|1",
        "plasma_brightness_contrast_zero|volume|medium|3|float32|1",
        "plasma_brightness_contrast_zero|volume|large|5|float32|16",
    }.issubset(batch_case_ids)
    assert len(memory_cases) == 18
    assert {case["case_id"] for case in memory_cases} == set(
        benchmark_coverage.PLASMA_BRIGHTNESS_CONTRAST_PEAK_MEMORY_CASES,
    )
    assert {case["benchmark"] for case in memory_cases} == {
        (
            "benchmarks.test_batch_matrix.PeakMemoryPlasmaBrightnessContrastBatchMatrix."
            "peakmem_plasma_brightness_contrast_batch_large_multichannel"
        ),
    }


def test_benchmark_coverage_details_map_random_shadow_issue_matrix() -> None:
    random_shadow = _coverage_for("RandomShadow")
    batch_cases = [case for case in random_shadow["asv_cases"] if case["layer"] == "batch_matrix"]
    batch_case_ids = {case["case_id"] for case in batch_cases}

    assert random_shadow["performance_contract"]["batch"]["status"] == "covered"
    assert random_shadow["scenario_contract"]["channels"] == [1, 3, 5]
    assert random_shadow["scenario_contract"]["dtypes"] == ["uint8", "float16", "float32"]
    assert random_shadow["scenario_contract"]["batch_sizes"] == [2, 4, 8, 16]
    assert random_shadow["scenario_contract"]["sizes"] == ["small", "medium", "large"]
    assert {"compose_batch", "compose_volume", "direct_batch"}.issubset(
        random_shadow["scenario_contract"]["scopes"],
    )
    assert {"images", "volume"}.issubset(random_shadow["scenario_contract"]["targets"])
    assert "peakmem_random_shadow_batch_large_multichannel" in random_shadow["scenario_contract"]["memory_cases"]
    assert len(batch_cases) == len(batch_case_ids) == 324
    assert Counter(case_id.split("|")[1] for case_id in batch_case_ids) == {
        "direct_images": 108,
        "images": 108,
        "volume": 108,
    }
    assert {
        "random_shadow|direct_images|large|5|float32|16",
        "random_shadow|direct_images|small|1|uint8|2",
        "random_shadow|images|large|5|float32|16",
        "random_shadow|images|small|1|uint8|2",
        "random_shadow|volume|large|5|float32|16",
        "random_shadow|volume|small|1|uint8|2",
    }.issubset(batch_case_ids)


def test_benchmark_coverage_details_map_median_blur_kernel_and_dtype_routes() -> None:
    median_blur = _coverage_for("MedianBlur")

    cases_by_layer = {
        layer: {case["case_id"] for case in median_blur["asv_cases"] if case["layer"] == layer}
        for layer in ("batch_matrix", "direct_kernel", "family_matrix", "memory")
    }
    assert "median_blur_k5|images|small|5|float32|4" in cases_by_layer["batch_matrix"]
    assert "median_blur_k3|large|1|float32" in cases_by_layer["direct_kernel"]
    assert "median_blur_k7|medium|3|uint8" in cases_by_layer["family_matrix"]
    assert "peakmem_median_blur_large_float32" in cases_by_layer["memory"]
    assert {"uint8", "float32"}.issubset(median_blur["scenario_contract"]["dtypes"])
    assert {"image", "images"}.issubset(median_blur["scenario_contract"]["targets"])


def test_benchmark_coverage_details_map_parameter_sensitivity_to_public_transforms() -> None:
    blur = _coverage_for("Blur")
    superpixels = _coverage_for("Superpixels")

    assert "parameter_sensitivity" in blur["layers"]
    assert blur["performance_contract"]["parameter_sensitivity"]["status"] == "covered"
    assert set(blur["scenario_contract"]["parameter_scenarios"]) == {"kernel_3", "kernel_15"}
    assert blur["scenario_contract"]["sizes"] == ["small", "medium", "large"]
    assert blur["scenario_contract"]["channels"] == [1, 3, 5]
    assert blur["scenario_contract"]["dtypes"] == ["uint8", "float16", "float32"]
    assert blur["scenario_axis_contracts"]["parameter_sensitivity"]["skipped"] == {
        "channels": [1, 5],
        "dtypes": ["float16"],
        "sizes": ["large"],
    }
    assert ("parameter_sensitivity", "blur_kernel_15|kernel_15|medium|3|float32") in {
        (case["layer"], case["case_id"]) for case in blur["asv_cases"]
    }
    assert any(
        case["scenario"].get("parameter_values", {}).get("blur_range") == [15, 15]
        for case in blur["asv_cases"]
        if case["layer"] == "parameter_sensitivity"
    )
    assert "parameter_sensitivity" in superpixels["layers"]
    assert superpixels["performance_contract"]["parameter_sensitivity"]["status"] == "covered"
    assert set(superpixels["scenario_contract"]["parameter_scenarios"]) == {"segments_32", "segments_128"}
    assert superpixels["scenario_contract"]["dtypes"] == ["uint8"]
    assert superpixels["scenario_axis_contracts"]["family_matrix"]["skipped"] == {
        "channels": [1, 5],
        "dtypes": ["float16", "float32"],
    }


def test_benchmark_coverage_details_map_expanded_pixel_matrix_to_public_transforms() -> None:
    random_rain = _coverage_for("RandomRain")

    assert random_rain["smoke_only"] is False
    assert "family_matrix" in random_rain["layers"]


def test_benchmark_coverage_details_map_both_random_tone_curve_modes() -> None:
    random_tone_curve = _coverage_for("RandomToneCurve")
    family_case_ids = {case["case_id"] for case in random_tone_curve["asv_cases"] if case["layer"] == "family_matrix"}
    direct_case_ids = {case["case_id"] for case in random_tone_curve["asv_cases"] if case["layer"] == "direct_kernel"}
    batch_cases = [case for case in random_tone_curve["asv_cases"] if case["layer"] == "batch_matrix"]
    batch_case_ids = {case["case_id"] for case in batch_cases}

    assert {case_id.split("|", maxsplit=1)[0] for case_id in family_case_ids} == {
        "random_tone_curve",
        "random_tone_curve_per_channel",
    }
    assert {case_id.split("|", maxsplit=1)[0] for case_id in direct_case_ids} == {
        "move_tone_curve_shared",
        "move_tone_curve_per_channel",
    }
    assert len(family_case_ids) == 54
    assert len(direct_case_ids) == 54
    assert {case_id.split("|", maxsplit=1)[0] for case_id in batch_case_ids} == {
        "random_tone_curve",
        "random_tone_curve_per_channel",
    }
    assert len(batch_cases) == len(batch_case_ids) == 144
    assert Counter(case_id.split("|")[1] for case_id in batch_case_ids) == {
        "direct_images": 72,
        "images": 72,
    }
    assert {
        "random_tone_curve|images|small|1|uint8|4",
        "random_tone_curve|direct_images|medium|5|float32|8",
    }.issubset(batch_case_ids)
    assert random_tone_curve["performance_contract"]["batch"]["status"] == "covered"
    assert {"compose_batch", "direct_batch"}.issubset(random_tone_curve["scenario_contract"]["scopes"])
    assert {"images"}.issubset(random_tone_curve["scenario_contract"]["targets"])
    assert random_tone_curve["scenario_axis_contracts"]["batch_matrix"] == {
        "covered": {
            "channels": [1, 3, 5],
            "dtypes": ["uint8", "float16", "float32"],
            "sizes": ["small", "medium"],
        },
        "skip_reason": "batch matrix omits large image batches to keep CI evidence stable and affordable",
        "skipped": {"sizes": ["large"]},
    }


def test_benchmark_coverage_details_require_family_matrix_for_image_transforms() -> None:
    details = coverage_details()

    missing_family_matrix = [
        item["name"]
        for item in details["transforms"]
        if item["route"] == "image" and "alias_coverage" not in item["layers"] and "family_matrix" not in item["layers"]
    ]

    assert missing_family_matrix == []


def test_benchmark_coverage_details_map_crop_and_dropout_matrix_to_public_transforms() -> None:
    random_resized_crop = _coverage_for("RandomResizedCrop")
    channel_dropout = _coverage_for("ChannelDropout")

    assert random_resized_crop["smoke_only"] is False
    assert channel_dropout["smoke_only"] is False
    assert "family_matrix" in random_resized_crop["layers"]
    assert "family_matrix" in channel_dropout["layers"]


def test_benchmark_coverage_details_map_special_target_matrix_to_public_transforms() -> None:
    bbox_safe_crop = _coverage_for("BBoxSafeRandomCrop")
    guided_coarse_dropout = _coverage_for("GuidedCoarseDropout")
    mask_dropout = _coverage_for("MaskDropout")

    assert bbox_safe_crop["smoke_only"] is False
    assert guided_coarse_dropout["smoke_only"] is False
    assert mask_dropout["smoke_only"] is False
    assert "target_matrix" in bbox_safe_crop["layers"]
    assert {"direct_kernel", "target_matrix"}.issubset(guided_coarse_dropout["layers"])
    assert "target_matrix" in mask_dropout["layers"]


def test_benchmark_coverage_details_explain_transform_aliases() -> None:
    alias = _coverage_for("ShiftScaleRotate")

    assert alias["smoke_only"] is False
    assert alias["covered_by"] == "Affine"
    assert alias["families"] == ["alias", "alias_coverage"]
    assert "alias_coverage" in alias["layers"]


def test_benchmark_coverage_details_keep_dedicated_tensor_transforms_explicit() -> None:
    to_tensor = _coverage_for("ToTensorV2")

    assert to_tensor["benchmark"] is False
    assert to_tensor["class"] == {
        "module": "albumentations.pytorch.transforms",
        "public_api": "albumentations.ToTensorV2",
        "qualname": "ToTensorV2",
    }
    assert to_tensor["benchmark_spec"]["route"] == "dedicated_tensor"
    assert to_tensor["layers"] == ["pytorch_tensor"]
    assert to_tensor["families"] == ["pytorch_tensor"]
    assert to_tensor["coverage_contract"]["status"] == "ok"
    assert to_tensor["coverage_contract"]["required_layers"] == ["pytorch_tensor"]
    assert to_tensor["performance_contract"]["batch"]["status"] == "covered_dedicated_tensor"
    assert "PyTorch" in str(to_tensor["benchmark_reason"])
    assert {
        ("pytorch", "pytorch_tensor", "small|1|uint8"),
        ("pytorch", "pytorch_tensor", "large|5|float32"),
    }.issubset({(case["config"], case["layer"], case["case_id"]) for case in to_tensor["asv_cases"]})
    assert to_tensor["scenario_contract"]["batch_sizes"] == [8]
    assert to_tensor["scenario_contract"]["configs"] == ["pytorch"]
    assert to_tensor["scenario_contract"]["targets"] == ["image", "images", "mask", "masks"]


def test_benchmark_coverage_details_keep_native_tensor_capabilities_beside_numpy_coverage() -> None:
    transpose = _coverage_for("Transpose")

    assert transpose["benchmark"] is True
    assert {"catalog_smoke", "family_matrix", "pytorch_tensor"}.issubset(transpose["layers"])
    assert transpose["coverage_contract"]["required_layers"] == ["catalog_smoke", "family_matrix", "pytorch_tensor"]
    tensor_cases = [case for case in transpose["asv_cases"] if case["layer"] == "pytorch_tensor"]
    assert {case["case_id"] for case in tensor_cases} == {
        f"{size}|{channels}|{dtype}"
        for size in ("small", "medium", "large")
        for channels in (1, 3)
        for dtype in ("uint8", "float16", "float32")
    }
    assert all(case["scenario"]["scope"] == "tensor_native_compose" for case in tensor_cases)
    assert all(case["scenario"]["targets"] == ["image"] for case in tensor_cases)


def test_registry_requires_dedicated_tensor_transforms_as_runtime_public_apis() -> None:
    dedicated = set(benchmark_coverage.DEDICATED_TENSOR_BENCHMARK_TRANSFORMS)
    spec_names = set(benchmark_coverage.benchmark_specs()) - dedicated
    public_names = set(benchmark_coverage.public_transform_names())

    registry_errors = benchmark_coverage._validate_public_registry(public_names, spec_names)
    layer_errors = benchmark_coverage._validate_coverage_layers(spec_names)

    assert registry_errors == ["Missing benchmark specs: ToTensor3D, ToTensorV2"]
    assert layer_errors == ["Benchmark coverage layers reference unknown transforms: ToTensor3D, ToTensorV2"]


def test_benchmark_coverage_details_include_reviewable_case_metadata_for_all_layers() -> None:
    details = coverage_details()

    for transform in details["transforms"]:
        assert transform["class"]["module"].startswith("albumentations.")
        assert transform["class"]["public_api"] == f"albumentations.{transform['name']}"
        assert transform["benchmark_spec"]["route"] == transform["route"]
        assert transform["asv_cases"]
        assert transform["scenario_contract"]["case_count"] == len(transform["asv_cases"])
        assert set(transform["scenario_contract"]["layers"]).issubset(transform["layers"])
        assert set(transform["scenario_axis_contracts"]).issubset(transform["layers"])
        assert set(transform["performance_contract"]) == {
            "annotation",
            "batch",
            "direct_kernel",
            "memory",
            "parameter_sensitivity",
        }
        for axis_contract in transform["performance_contract"].values():
            assert axis_contract["reason"]
            assert isinstance(axis_contract["implementation_methods"], list)
            assert set(axis_contract["required_layers"]).issubset(transform["layers"])
        for axis_contract in transform["scenario_axis_contracts"].values():
            if axis_contract["skipped"]:
                assert axis_contract["skip_reason"]
        for case in transform["asv_cases"]:
            assert case["benchmark"]
            assert case["case_id"]
            assert case["config"] in {"default", "pytorch"}
            assert case["layer"] in transform["layers"]
            assert case["scenario"]["layer"] == case["layer"]
            assert case["scenario"]["scope"]
            assert isinstance(case["scenario"]["targets"], list)


def test_benchmark_coverage_details_track_batch_and_annotation_audit_paths() -> None:
    auto_contrast = _coverage_for("AutoContrast")
    crop_and_pad = _coverage_for("CropAndPad")

    assert auto_contrast["performance_contract"]["batch"] == {
        "implementation_methods": [],
        "reason": "transform does not declare a custom batch route that needs dedicated batch scaling evidence",
        "required_layers": [],
        "status": "not_required",
    }
    assert crop_and_pad["performance_contract"]["annotation"]["status"] == "tracked_without_dedicated_scaling"
    assert crop_and_pad["performance_contract"]["annotation"]["implementation_methods"] == [
        "apply_to_bboxes",
        "apply_to_keypoints",
    ]


def test_benchmark_coverage_diff_reports_catalog_and_case_drift() -> None:
    base = copy.deepcopy(coverage_details())
    base["transforms"] = [item for item in base["transforms"] if item["name"] != "Resize"]
    base["transforms"].append(
        {
            "asv_cases": [],
            "coverage_contract": {"status": "ok"},
            "layers": ["catalog_smoke"],
            "name": "RemovedTransform",
            "route": "image",
            "scenario_axis_contracts": {},
        },
    )
    for item in base["transforms"]:
        if item["name"] == "Blur":
            item["layers"].remove("parameter_sensitivity")
            item["asv_cases"] = [case for case in item["asv_cases"] if case["layer"] != "parameter_sensitivity"]
            item["scenario_axis_contracts"].pop("parameter_sensitivity")
            break

    diff = coverage_diff(base)

    assert diff["kind"] == "benchmark-coverage-diff"
    assert diff["summary"]["status"] == "changed"
    assert "Resize" in {item["name"] for item in diff["added_transforms"]}
    assert "RemovedTransform" in {item["name"] for item in diff["removed_transforms"]}
    blur_diff = next(item for item in diff["changed_transforms"] if item["name"] == "Blur")
    assert set(blur_diff["changes"]["layers"]["current"]) == {
        "catalog_smoke",
        "direct_kernel",
        "family_matrix",
        "parameter_sensitivity",
    }
    assert blur_diff["changes"]["asv_cases"]["added"]


def test_catalog_discovery_is_shared_across_setup_calls_and_follows_export_changes(monkeypatch) -> None:
    catalog = importlib.import_module("benchmarks.catalog")
    catalog._class_index.cache_clear()
    catalog._spec_index.cache_clear()
    scans = 0
    original = catalog._class_index.__wrapped__

    def counting(signature):
        nonlocal scans
        scans += 1
        return original(signature)

    monkeypatch.setattr(catalog, "_class_index", catalog.lru_cache(maxsize=1)(counting))
    monkeypatch.setattr(catalog, "_spec_index", catalog.lru_cache(maxsize=1)(catalog._spec_index.__wrapped__))

    specs = catalog.benchmark_specs()
    for spec in list(specs.values())[:5]:
        catalog.instantiate_transform(spec)
        catalog.benchmark_specs()

    assert scans == 1

    class _Extra(albumentations.NoOp):
        pass

    _Extra.__module__ = "albumentations.extra"
    monkeypatch.setattr(albumentations, "ExtraCatalogTransform", _Extra, raising=False)

    assert "ExtraCatalogTransform" in catalog.benchmark_specs()
    assert scans == 2


def test_catalog_specs_do_not_share_the_returned_mapping() -> None:
    catalog = importlib.import_module("benchmarks.catalog")
    first = catalog.benchmark_specs()
    first.pop(next(iter(first)))

    assert len(catalog.benchmark_specs()) == len(first) + 1
