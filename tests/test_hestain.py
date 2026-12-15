import json
from typing import Literal

import numpy as np
import pytest

import albumentations as A
from albumentations.augmentations.medical import functional as fmedical
from albumentations.core.tensor import numpy_to_tensor_spatial, tensor_to_numpy_spatial
from albumentations.core.transform_params import SampledParams
from tests.helpers import TestDataFactory

CUSTOM_STAIN_MATRIX = np.array([[0.71, 0.65, 0.27], [0.18, 0.91, 0.37]], dtype=np.float32)
HED_STAIN_MATRIX = np.array(
    [
        [0.65, 0.70, 0.29],
        [0.07, 0.99, 0.11],
        [0.27, 0.57, 0.78],
    ],
    dtype=np.float32,
)


def _apply_three_stain_reference(
    image: np.ndarray,
    stain_matrix: np.ndarray,
    scale_factors: np.ndarray,
    shift_values: np.ndarray,
) -> np.ndarray:
    max_value = 255.0 if image.dtype == np.uint8 else 1.0
    pixel_matrix = image.reshape(-1, 3).astype(np.float32) / max_value
    pixel_matrix = np.maximum(pixel_matrix, np.float32(1e-6))
    optical_density = -np.log(pixel_matrix)
    if stain_matrix.shape == (2, 3):
        residual_vector = np.cross(stain_matrix[0], stain_matrix[1])
        residual_vector /= np.linalg.norm(residual_vector)
        stain_matrix = np.vstack([stain_matrix, residual_vector]).astype(np.float32)
    stain_concentrations = np.linalg.solve(stain_matrix.T, optical_density.T).T
    augmented_concentrations = stain_concentrations * scale_factors + shift_values
    result = np.clip(np.exp(-(augmented_concentrations @ stain_matrix)), 0, 1).reshape(image.shape)
    if image.dtype == np.uint8:
        return np.rint(result * 255).astype(np.uint8)
    return result


def _apply_he_project_legacy_reference(
    image: np.ndarray,
    stain_matrix: np.ndarray,
    scale_factors: np.ndarray,
    shift_values: np.ndarray,
    augment_background: bool,
) -> np.ndarray:
    max_value = 255.0 if image.dtype == np.uint8 else 1.0
    image_float = image.astype(np.float32) / max_value
    pixel_matrix = np.maximum(image_float.reshape(-1, 3), np.float32(1e-6))
    optical_density = -np.log(pixel_matrix)
    regularization = 1e-6
    stain_correlation = stain_matrix @ stain_matrix.T + regularization * np.eye(2)
    density_projection = stain_matrix @ optical_density.T
    stain_concentrations = np.linalg.solve(stain_correlation, density_projection).T
    if augment_background:
        stain_concentrations = stain_concentrations * scale_factors + shift_values
    else:
        luminosity = image_float @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        tissue_mask = luminosity.reshape(-1) < 0.85
        stain_concentrations[tissue_mask] = stain_concentrations[tissue_mask] * scale_factors + shift_values
    result = np.clip(np.exp(-(stain_concentrations @ stain_matrix)), 0, 1).reshape(image.shape)
    if image.dtype == np.uint8:
        return np.rint(result * 255).astype(np.uint8)
    return result.astype(np.float32)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_hestain_augment_residual_matches_full_basis_reference(dtype: type[np.generic]) -> None:
    rng = np.random.default_rng(137)
    if dtype == np.uint8:
        image = rng.integers(13, 256, size=(12, 10, 3), dtype=np.uint8)
    else:
        image = rng.uniform(0.05, 1.0, size=(12, 10, 3)).astype(np.float32)
    transform = A.HEStain(
        method="custom",
        stain_matrix=CUSTOM_STAIN_MATRIX,
        residual_mode="augment",
        intensity_scale_range=(0.8, 1.2),
        intensity_shift_range=(-0.1, 0.1),
        augment_background=True,
        p=1.0,
    )

    result = transform(image=image)["image"]
    params = SampledParams.from_dict(transform.get_applied_params()).params

    assert params["scale_factors"].shape == (3,)
    assert params["shift_values"].shape == (3,)
    expected = _apply_three_stain_reference(
        image,
        CUSTOM_STAIN_MATRIX,
        params["scale_factors"],
        params["shift_values"],
    )
    tolerance = 1 if dtype == np.uint8 else 1e-6
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=tolerance)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_hestain_explicit_full_basis_matches_direct_reference(dtype: type[np.generic]) -> None:
    image = TestDataFactory.create_image((12, 10, 3), dtype=dtype, seed=137)
    transform = A.HEStain(
        method="custom",
        stain_matrix=HED_STAIN_MATRIX,
        residual_mode="augment",
        intensity_scale_range=(0.8, 1.2),
        intensity_shift_range=(-0.1, 0.1),
        augment_background=True,
        p=1.0,
    )
    transform.set_random_seed(137)

    result = transform(image=image)["image"]
    params = SampledParams.from_dict(transform.get_applied_params()).params

    np.testing.assert_array_equal(params["stain_matrix"], HED_STAIN_MATRIX)
    assert params["scale_factors"][2] not in params["scale_factors"][:2]
    assert params["shift_values"][2] not in params["shift_values"][:2]
    expected = _apply_three_stain_reference(
        image,
        HED_STAIN_MATRIX,
        params["scale_factors"],
        params["shift_values"],
    )
    tolerance = 1 if dtype == np.uint8 else 1e-6
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=tolerance)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("container", ["numpy", "tensor"])
def test_hestain_compose_dtype_and_clipping(dtype, container):
    rng = np.random.default_rng(137)
    uint8_image = rng.integers(1, 256, (12, 10, 3), dtype=np.uint8)
    if dtype is np.uint8:
        image = uint8_image
    else:
        image = (uint8_image.astype(np.float32) / 255).astype(dtype)
    original = image.copy()
    source = numpy_to_tensor_spatial(image.copy(), "image") if container == "tensor" else image.copy()
    if container == "numpy":
        source.flags.writeable = False

    def pipeline():
        return A.Compose(
            [
                A.HEStain(
                    method="custom",
                    stain_matrix=HED_STAIN_MATRIX,
                    residual_mode="augment",
                    intensity_scale_range=(1.2, 1.2),
                    intensity_shift_range=(0.1, 0.1),
                    augment_background=True,
                    p=1.0,
                ),
            ],
            seed=137,
            strict=True,
        )

    result = pipeline()(image=source)["image"]
    actual = tensor_to_numpy_spatial(result, "image") if container == "tensor" else result
    preserved = tensor_to_numpy_spatial(source, "image") if container == "tensor" else source

    assert actual.shape == image.shape
    assert actual.dtype == dtype
    assert np.all((actual >= 0) & (actual <= (255 if dtype is np.uint8 else 1)))
    np.testing.assert_array_equal(preserved, original)
    if dtype == np.float16:
        float32_image = image.astype(np.float32)
        float32_source = (
            numpy_to_tensor_spatial(float32_image.copy(), "image") if container == "tensor" else float32_image
        )
        float32_result = pipeline()(image=float32_source)["image"]
        if container == "tensor":
            float32_result = tensor_to_numpy_spatial(float32_result, "image")
        np.testing.assert_array_equal(actual, float32_result.astype(np.float16))


def test_hestain_explicit_full_basis_preserves_third_stain_parameters() -> None:
    image = np.full((8, 8, 3), 0.5, dtype=np.float32)
    transform = A.HEStain(
        method="custom",
        stain_matrix=HED_STAIN_MATRIX,
        residual_mode="preserve",
        intensity_scale_range=(1.2, 1.2),
        intensity_shift_range=(0.1, 0.1),
        augment_background=True,
        p=1.0,
    )

    transform(image=image)
    params = SampledParams.from_dict(transform.get_applied_params()).params

    np.testing.assert_array_equal(params["scale_factors"], np.array([1.2, 1.2, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(params["shift_values"], np.array([0.1, 0.1, 0.0], dtype=np.float32))


def test_hestain_preserve_residual_reconstructs_identity() -> None:
    image = np.random.default_rng(137).uniform(0.05, 1.0, size=(12, 10, 3)).astype(np.float32)
    transform = A.HEStain(
        method="custom",
        stain_matrix=CUSTOM_STAIN_MATRIX,
        residual_mode="preserve",
        intensity_scale_range=(1.0, 1.0),
        intensity_shift_range=(0.0, 0.0),
        augment_background=True,
        p=1.0,
    )

    result = transform(image=image)["image"]
    params = SampledParams.from_dict(transform.get_applied_params()).params

    np.testing.assert_array_equal(params["scale_factors"], np.array([1.0, 1.0, 1.0]))
    np.testing.assert_array_equal(params["shift_values"], np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(result, image, rtol=1e-5, atol=1e-6)


def test_hestain_default_project_mode_does_not_consume_a_root_probability_draw() -> None:
    image = np.random.default_rng(137).integers(0, 256, size=(8, 7, 3), dtype=np.uint8)
    transform = A.HEStain(method="custom", stain_matrix=CUSTOM_STAIN_MATRIX, p=1.0)

    result = A.Compose([transform], save_applied_params=True, seed=137, strict=True)(image=image)["image"]
    params = SampledParams.from_dict(transform.get_applied_params()).params
    explicit_project = A.Compose(
        [A.HEStain(method="custom", stain_matrix=CUSTOM_STAIN_MATRIX, residual_mode="project", p=1.0)],
        seed=137,
        strict=True,
    )(image=image)["image"]

    np.testing.assert_allclose(
        params["scale_factors"],
        np.array([0.7434199412949428, 0.9460570722474746]),
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        params["shift_values"],
        np.array([0.19610188709225677, -0.10763109776870272]),
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_array_equal(result, explicit_project)


@pytest.mark.parametrize("residual_mode", ["preserve", "augment"])
def test_hestain_degenerate_extracted_residual_basis_falls_back_to_project(residual_mode: str) -> None:
    image = np.full((32, 32, 3), 32, dtype=np.uint8)
    project = A.Compose(
        [A.HEStain(method="macenko", residual_mode="project", p=1.0)],
        seed=137,
        strict=True,
    )(image=image)["image"]
    residual = A.Compose(
        [A.HEStain(method="macenko", residual_mode=residual_mode, p=1.0)],
        seed=137,
        strict=True,
    )(image=image)["image"]

    np.testing.assert_array_equal(residual, project)


def test_apply_he_stain_augmentation_nearly_collinear_residual_basis_falls_back_to_project() -> None:
    image = np.random.default_rng(137).uniform(0.05, 1.0, size=(12, 10, 3)).astype(np.float32)
    nearly_collinear_matrix = np.array([[1.0, 0.0, 0.0], [1.0, 5e-7, 0.0]], dtype=np.float32)
    scale_factors = np.array([1.2, 0.8, 1.5], dtype=np.float32)
    shift_values = np.array([0.1, -0.05, 0.2], dtype=np.float32)

    residual = fmedical.apply_he_stain_augmentation(
        image,
        nearly_collinear_matrix,
        scale_factors,
        shift_values,
        augment_background=True,
        residual_mode="augment",
    )
    project = fmedical.apply_he_stain_augmentation(
        image,
        nearly_collinear_matrix,
        scale_factors[:2],
        shift_values[:2],
        augment_background=True,
        residual_mode="project",
    )

    np.testing.assert_array_equal(residual, project)


@pytest.mark.parametrize(
    ("scale_factors", "shift_values", "invalid_parameter"),
    [
        (np.ones(2, dtype=np.float32), np.zeros(3, dtype=np.float32), "scale_factors"),
        (np.ones(3, dtype=np.float32), np.zeros(2, dtype=np.float32), "shift_values"),
    ],
)
def test_apply_he_stain_augmentation_rejects_mismatched_residual_parameters(
    scale_factors: np.ndarray,
    shift_values: np.ndarray,
    invalid_parameter: str,
) -> None:
    image = np.full((8, 8, 3), 0.5, dtype=np.float32)

    with pytest.raises(ValueError, match=rf"{invalid_parameter} must have shape \(3,\)"):
        fmedical.apply_he_stain_augmentation(
            image,
            CUSTOM_STAIN_MATRIX,
            scale_factors,
            shift_values,
            augment_background=True,
            residual_mode="augment",
        )


@pytest.mark.parametrize(
    ("stain_matrix", "residual_mode", "parameter_count", "message"),
    [
        (HED_STAIN_MATRIX, "project", 2, "full stain basis.*residual_mode='project'"),
        (
            np.vstack([HED_STAIN_MATRIX[:2], HED_STAIN_MATRIX[0] + HED_STAIN_MATRIX[1]]),
            "augment",
            3,
            "linearly independent",
        ),
    ],
)
def test_apply_he_stain_augmentation_rejects_invalid_full_basis(
    stain_matrix: np.ndarray,
    residual_mode: str,
    parameter_count: int,
    message: str,
) -> None:
    image = np.full((8, 8, 3), 0.5, dtype=np.float32)

    with pytest.raises(ValueError, match=message):
        fmedical.apply_he_stain_augmentation(
            image,
            stain_matrix,
            np.ones(parameter_count, dtype=np.float32),
            np.zeros(parameter_count, dtype=np.float32),
            augment_background=True,
            residual_mode=residual_mode,
        )


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("augment_background", [False, True])
def test_hestain_project_mode_stays_within_accepted_legacy_tolerance(
    dtype: type[np.generic],
    augment_background: bool,
) -> None:
    data = TestDataFactory.create_image((24, 20, 3), dtype=dtype, seed=137)
    transform = A.HEStain(
        method="custom",
        stain_matrix=CUSTOM_STAIN_MATRIX,
        residual_mode="project",
        intensity_scale_range=(0.8, 1.2),
        intensity_shift_range=(-0.1, 0.1),
        augment_background=augment_background,
        p=1.0,
    )

    result = transform(image=data)["image"]
    params = SampledParams.from_dict(transform.get_applied_params()).params
    expected = _apply_he_project_legacy_reference(
        data,
        CUSTOM_STAIN_MATRIX,
        params["scale_factors"],
        params["shift_values"],
        augment_background,
    )

    tolerance = 1 if dtype == np.uint8 else 1.5e-6
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=tolerance)


@pytest.mark.parametrize(
    ("stain_matrix", "target", "shape"),
    [
        (CUSTOM_STAIN_MATRIX, "image", (12, 10, 3)),
        (CUSTOM_STAIN_MATRIX, "images", (2, 12, 10, 3)),
        (CUSTOM_STAIN_MATRIX, "volume", (2, 12, 10, 3)),
        (HED_STAIN_MATRIX, "image", (12, 10, 3)),
    ],
    ids=["derived-image", "derived-images", "derived-volume", "explicit-full-basis"],
)
def test_hestain_augment_replay_reuses_all_sampled_parameters(
    target: str,
    shape: tuple[int, ...],
    stain_matrix: np.ndarray,
) -> None:
    data = TestDataFactory.create_image(shape, dtype=np.uint8, seed=137)
    pipeline = A.ReplayCompose(
        [
            A.HEStain(
                method="custom",
                stain_matrix=stain_matrix,
                residual_mode="augment",
                augment_background=True,
                p=1.0,
            ),
        ],
        seed=137,
    )

    result = pipeline(**{target: data})
    replay_params = SampledParams.from_dict(result["replay"]["transforms"][0]["params"]).params
    replayed = A.ReplayCompose.replay(result["replay"], **{target: data})

    assert len(replay_params["scale_factors"]) == 3
    assert len(replay_params["shift_values"]) == 3
    assert replay_params["scale_factors"][2] != 1.0
    assert replay_params["shift_values"][2] != 0.0
    np.testing.assert_array_equal(replayed[target], result[target])


@pytest.mark.parametrize("residual_mode", ["preserve", "augment"])
@pytest.mark.parametrize("dense_tissue", [False, True])
def test_hestain_residual_modes_respect_tissue_mask(residual_mode: str, dense_tissue: bool) -> None:
    if dense_tissue:
        image = np.full((12, 10, 3), np.array([0.2, 0.3, 0.4]), dtype=np.float32)
        image[:2] = 1.0
    else:
        image = np.ones((12, 10, 3), dtype=np.float32)
        image[3:9, 2:8] = np.array([0.2, 0.3, 0.4], dtype=np.float32)
    transform = A.HEStain(
        method="custom",
        stain_matrix=CUSTOM_STAIN_MATRIX,
        residual_mode=residual_mode,
        intensity_scale_range=(1.2, 1.2),
        intensity_shift_range=(0.1, 0.1),
        augment_background=False,
        p=1.0,
    )

    result = transform(image=image)["image"]
    tissue_mask = fmedical.get_tissue_mask(image).reshape(image.shape[:2])

    np.testing.assert_array_equal(result[~tissue_mask], image[~tissue_mask])
    assert not np.allclose(result[tissue_mask], image[tissue_mask])


def test_hestain_uses_custom_stain_matrix() -> None:
    image = TestDataFactory.create_image((32, 24, 3), dtype=np.uint8, seed=137)
    transform = A.HEStain(
        method="custom",
        stain_matrix=CUSTOM_STAIN_MATRIX,
        intensity_scale_range=(1.2, 1.2),
        intensity_shift_range=(0.05, 0.05),
        augment_background=True,
        p=1.0,
    )

    result = transform(image=image)

    params = SampledParams.from_dict(transform.get_applied_params()).params
    np.testing.assert_array_equal(params["stain_matrix"], CUSTOM_STAIN_MATRIX)
    expected = fmedical.apply_he_stain_augmentation(
        img=image,
        stain_matrix=CUSTOM_STAIN_MATRIX,
        scale_factors=np.array([1.2, 1.2]),
        shift_values=np.array([0.05, 0.05]),
        augment_background=True,
    )
    np.testing.assert_array_equal(result["image"], expected)


def test_hestain_custom_method_requires_stain_matrix() -> None:
    with pytest.raises(ValueError, match="stain_matrix is required"):
        A.HEStain(method="custom")


def test_hestain_rejects_stain_matrix_for_non_custom_method() -> None:
    with pytest.raises(ValueError, match="stain_matrix is only valid"):
        A.HEStain(method="preset", stain_matrix=CUSTOM_STAIN_MATRIX)


def test_hestain_custom_method_rejects_preset() -> None:
    with pytest.raises(ValueError, match="preset should not be specified"):
        A.HEStain(method="custom", preset="standard", stain_matrix=CUSTOM_STAIN_MATRIX)


def test_hestain_converts_custom_stain_matrix_to_owned_float32_array() -> None:
    stain_matrix = [[0.71, 0.65, 0.27], [0.18, 0.91, 0.37]]

    transform = A.HEStain(method="custom", stain_matrix=stain_matrix)
    stain_matrix[0][0] = 137

    assert transform.stain_matrix is not None
    assert transform.stain_matrix.dtype == np.float32
    np.testing.assert_allclose(
        transform.stain_matrix,
        np.array([[0.71, 0.65, 0.27], [0.18, 0.91, 0.37]], dtype=np.float32),
    )


@pytest.mark.parametrize(
    ("stain_matrix", "message"),
    [
        (np.ones((4, 3)), "shape"),
        (np.array([[0.71, np.nan, 0.27], [0.18, 0.91, 0.37]]), "finite"),
        (np.array([[0.0, 0.0, 0.0], [0.18, 0.91, 0.37]]), "non-zero"),
        (np.array([[0.71, 0.65, 0.27], [1.42, 1.30, 0.54]]), "linearly independent"),
        (np.vstack([HED_STAIN_MATRIX[:2], [np.nan, 0.57, 0.78]]), "finite"),
        (np.vstack([HED_STAIN_MATRIX[:2], np.zeros(3)]), "non-zero"),
        (np.vstack([HED_STAIN_MATRIX[:2], HED_STAIN_MATRIX[0] + HED_STAIN_MATRIX[1]]), "linearly independent"),
    ],
)
def test_hestain_rejects_invalid_custom_stain_matrix(stain_matrix: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        A.HEStain(method="custom", stain_matrix=stain_matrix)


def test_hestain_rejects_full_stain_matrix_with_project_mode() -> None:
    with pytest.raises(ValueError, match=r"full stain basis.*residual_mode='project'"):
        A.HEStain(method="custom", stain_matrix=HED_STAIN_MATRIX, residual_mode="project")


@pytest.mark.parametrize(
    ("stain_matrix", "residual_mode"),
    [(CUSTOM_STAIN_MATRIX, "project"), (HED_STAIN_MATRIX, "augment")],
    ids=["two-stain", "full-basis"],
)
def test_hestain_custom_stain_matrix_survives_json_serialization(
    stain_matrix: np.ndarray,
    residual_mode: str,
) -> None:
    pipeline = A.Compose(
        [A.HEStain(method="custom", stain_matrix=stain_matrix, residual_mode=residual_mode, p=1.0)],
        seed=137,
        strict=True,
    )

    serialized = json.loads(json.dumps(A.to_dict(pipeline), allow_nan=False))
    restored = A.from_dict(serialized)

    restored_transform = restored.transforms[0]
    assert isinstance(restored_transform, A.HEStain)
    assert restored_transform.stain_matrix is not None
    assert restored_transform.stain_matrix.dtype == np.float32
    np.testing.assert_array_equal(restored_transform.stain_matrix, stain_matrix)


@pytest.mark.parametrize("residual_mode", ["preserve", "augment"])
def test_hestain_residual_mode_survives_json_serialization(residual_mode: str) -> None:
    pipeline = A.Compose(
        [
            A.HEStain(
                method="custom",
                stain_matrix=CUSTOM_STAIN_MATRIX,
                residual_mode=residual_mode,
                p=1.0,
            ),
        ],
        seed=137,
        strict=True,
    )

    serialized = json.loads(json.dumps(A.to_dict(pipeline), allow_nan=False))
    restored = A.from_dict(serialized)

    restored_transform = restored.transforms[0]
    assert isinstance(restored_transform, A.HEStain)
    assert restored_transform.residual_mode == residual_mode


def test_hestain_rejects_invalid_residual_mode() -> None:
    with pytest.raises(ValueError, match="residual_mode"):
        A.HEStain(residual_mode="invalid")


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("residual_mode", ["project", "preserve", "augment"])
@pytest.mark.parametrize(
    ("target", "shape"),
    [
        ("image", (12, 10, 3)),
        ("images", (2, 12, 10, 3)),
        ("volume", (2, 12, 10, 3)),
    ],
)
def test_hestain_custom_matrix_supports_all_image_targets(
    target: str,
    shape: tuple[int, ...],
    dtype: type[np.generic],
    residual_mode: str,
) -> None:
    data = TestDataFactory.create_image(shape, dtype=dtype, seed=137)
    transform = A.Compose(
        [
            A.HEStain(
                method="custom",
                stain_matrix=CUSTOM_STAIN_MATRIX,
                residual_mode=residual_mode,
                intensity_scale_range=(1.1, 1.1),
                intensity_shift_range=(0.05, 0.05),
                augment_background=True,
                p=1.0,
            ),
        ],
        strict=True,
        seed=137,
    )

    result = transform(**{target: data})[target]

    assert result.shape == shape
    assert result.dtype == dtype
    assert np.isfinite(result).all()


@pytest.mark.parametrize("residual_mode", ["preserve", "augment"])
def test_he_stain_residual_skips_optical_density_on_empty_and_sparse_tissue(
    monkeypatch: pytest.MonkeyPatch,
    residual_mode: Literal["preserve", "augment"],
) -> None:
    from albumentations.augmentations.medical import _functional_histology as fh

    recorded_sizes: list[int] = []
    original = fh.rgb_to_optical_density

    def counted(arr, *args, **kwargs):
        recorded_sizes.append(arr.reshape(-1, 3).shape[0])
        return original(arr, *args, **kwargs)

    monkeypatch.setattr(fh, "rgb_to_optical_density", counted)
    scales = np.array([1.1, 0.9, 1.05], dtype=np.float32)
    shifts = np.array([0.02, -0.02, 0.01], dtype=np.float32)

    empty_tissue = np.full((16, 16, 3), 245, dtype=np.uint8)
    empty_out = fh.apply_he_stain_augmentation(
        empty_tissue,
        CUSTOM_STAIN_MATRIX,
        scales,
        shifts,
        augment_background=False,
        residual_mode=residual_mode,
    )
    assert recorded_sizes == []
    np.testing.assert_array_equal(empty_out, empty_tissue)

    sparse_tissue = np.full((16, 16, 3), 245, dtype=np.uint8)
    sparse_tissue[:2, :, :] = 100  # 32 / 256 = 12.5% <= 0.4
    sparse_out = fh.apply_he_stain_augmentation(
        sparse_tissue,
        CUSTOM_STAIN_MATRIX,
        scales,
        shifts,
        augment_background=False,
        residual_mode=residual_mode,
    )
    assert recorded_sizes == [32]
    assert sparse_out.shape == sparse_tissue.shape
    np.testing.assert_array_equal(sparse_out[2:], sparse_tissue[2:])


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("residual_mode", ["preserve", "augment"])
def test_he_stain_sparse_residual_matches_dense_across_dtypes(
    dtype: type[np.generic],
    residual_mode: Literal["preserve", "augment"],
) -> None:
    from albumentations.augmentations.medical import _functional_histology as fh

    image = np.full((16, 16, 3), 245 if dtype == np.uint8 else 0.96, dtype=dtype)
    image[:3, :, :] = 100 if dtype == np.uint8 else 0.4
    scales = np.array([1.1, 0.9, 1.0], dtype=np.float32)
    shifts = np.array([0.02, -0.02, 0.0], dtype=np.float32)

    sparse_res = fh.apply_he_stain_augmentation(
        image,
        CUSTOM_STAIN_MATRIX,
        scales,
        shifts,
        augment_background=False,
        residual_mode=residual_mode,
    )
    dense_res = fh.apply_he_stain_augmentation(
        image,
        CUSTOM_STAIN_MATRIX,
        scales,
        shifts,
        augment_background=True,
        residual_mode=residual_mode,
    )
    if dtype == np.uint8:
        np.testing.assert_array_equal(sparse_res[:3], dense_res[:3])
    else:
        np.testing.assert_allclose(sparse_res[:3], dense_res[:3], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(sparse_res[3:], image[3:])

    composed_sparse = A.Compose(
        [
            A.HEStain(
                method="custom",
                stain_matrix=CUSTOM_STAIN_MATRIX,
                residual_mode=residual_mode,
                augment_background=False,
                p=1.0,
            )
        ],
        seed=137,
    )(image=image)["image"]
    composed_dense = A.Compose(
        [
            A.HEStain(
                method="custom",
                stain_matrix=CUSTOM_STAIN_MATRIX,
                residual_mode=residual_mode,
                augment_background=True,
                p=1.0,
            )
        ],
        seed=137,
    )(image=image)["image"]
    assert composed_sparse.dtype == dtype
    if dtype == np.uint8:
        np.testing.assert_array_equal(composed_sparse[:3], composed_dense[:3])
    else:
        np.testing.assert_allclose(composed_sparse[:3], composed_dense[:3], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(composed_sparse[3:], image[3:])


@pytest.mark.parametrize("tissue_rows", [6, 7])
def test_he_stain_sparse_threshold_boundary_matches_dense(tissue_rows: int) -> None:
    from albumentations.augmentations.medical import _functional_histology as fh

    # 16 rows total: 6/16 = 0.375 <= 0.4 (_SPARSE_TISSUE_MAX_FRACTION), 7/16 = 0.4375 > 0.4
    image = np.full((16, 16, 3), 245, dtype=np.uint8)
    image[:tissue_rows, :, :] = 100
    scales = np.array([1.1, 0.9, 1.0], dtype=np.float32)
    shifts = np.array([0.02, -0.02, 0.0], dtype=np.float32)

    sparse_res = fh.apply_he_stain_augmentation(
        image,
        CUSTOM_STAIN_MATRIX,
        scales,
        shifts,
        augment_background=False,
        residual_mode="preserve",
    )
    dense_res = fh.apply_he_stain_augmentation(
        image,
        CUSTOM_STAIN_MATRIX,
        scales,
        shifts,
        augment_background=True,
        residual_mode="preserve",
    )
    np.testing.assert_array_equal(sparse_res[:tissue_rows], dense_res[:tissue_rows])
    np.testing.assert_array_equal(sparse_res[tissue_rows:], image[tissue_rows:])


def _reference_optical_density(img: np.ndarray, eps: float) -> np.ndarray:
    max_value = {np.uint8: 255.0, np.float16: 1.0, np.float32: 1.0}[img.dtype.type]
    pixels = np.ascontiguousarray(img).reshape(-1, 3).astype(np.float32)
    return -np.log(np.maximum(pixels / np.float32(max_value), np.float32(eps)))


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("layout", ["contiguous", "cropped", "reversed"])
@pytest.mark.parametrize("eps", [1e-6, 1e-3])
def test_rgb_to_optical_density_values_layout_and_storage(dtype, layout, eps) -> None:
    from albumentations.augmentations.medical._functional_histology import rgb_to_optical_density

    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (12, 14, 3)).astype(np.float32)
    base = base.astype(np.uint8) if dtype is np.uint8 else (base / 255.0).astype(dtype)
    img = {"contiguous": base, "cropped": base[2:-1, 3:-2], "reversed": base[::-1, ::-1]}[layout]
    before = img.copy()

    out = rgb_to_optical_density(img, eps=eps)

    np.testing.assert_allclose(out, _reference_optical_density(img, eps), rtol=1e-5, atol=1e-6)
    assert out.dtype == np.float32
    assert out.flags.c_contiguous
    assert not np.shares_memory(out, img)
    np.testing.assert_array_equal(img, before)


def _tissue_batch(dtype, densities=(0.0, 0.15, 0.6, 1.0)) -> np.ndarray:
    rng = np.random.default_rng(137)
    frames = []
    for density in densities:
        frame = np.full((20, 24, 3), 245, dtype=np.uint8)
        mask = rng.random((20, 24)) < density
        frame[mask] = rng.integers(40, 200, (int(mask.sum()), 3))
        frames.append(frame)
    batch = np.stack(frames)
    return batch if dtype == np.uint8 else (batch.astype(np.float32) / 255).astype(dtype)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("residual_mode", ["project", "preserve", "augment"])
@pytest.mark.parametrize("augment_background", [False, True])
@pytest.mark.parametrize("nearly_collinear", [False, True])
def test_hestain_images_match_per_image_bytes(dtype, residual_mode, augment_background, nearly_collinear) -> None:
    images = _tissue_batch(dtype)
    stain_matrix = (
        np.array([[1.0, 0.0, 0.0], [1.0, 5e-7, 0.0]], dtype=np.float32) if nearly_collinear else CUSTOM_STAIN_MATRIX
    )
    count = 2 if residual_mode == "project" else 3
    scale_factors = np.array([1.2, 0.8, 1.5], dtype=np.float32)[:count]
    shift_values = np.array([0.1, -0.05, 0.2], dtype=np.float32)[:count]
    transform = A.HEStain(
        method="custom",
        stain_matrix=CUSTOM_STAIN_MATRIX,
        augment_background=augment_background,
        residual_mode=residual_mode,
        p=1,
    )
    expected = np.stack(
        [
            fmedical.apply_he_stain_augmentation(
                image,
                stain_matrix,
                scale_factors,
                shift_values,
                augment_background,
                residual_mode,
            )
            for image in images
        ],
    )

    result = transform.apply_to_images(
        images,
        stain_matrix=stain_matrix,
        scale_factors=scale_factors,
        shift_values=shift_values,
    )

    np.testing.assert_array_equal(
        result.view(f"u{result.itemsize}"), expected.view(f"u{expected.itemsize}"), strict=True
    )


@pytest.mark.parametrize(
    ("residual_mode", "solver"),
    [("project", "solve"), ("preserve", "inv"), ("augment", "inv")],
)
def test_hestain_images_build_the_stain_algebra_once_per_batch(residual_mode, solver, monkeypatch) -> None:
    images = _tissue_batch(np.uint8)
    count = 2 if residual_mode == "project" else 3
    calls = 0
    original = getattr(np.linalg, solver)

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(np.linalg, solver, counting)
    A.HEStain(method="custom", stain_matrix=CUSTOM_STAIN_MATRIX, residual_mode=residual_mode, p=1).apply_to_images(
        images,
        stain_matrix=CUSTOM_STAIN_MATRIX,
        scale_factors=np.ones(count, dtype=np.float32),
        shift_values=np.zeros(count, dtype=np.float32),
    )

    assert calls == 1


def test_hestain_images_without_a_stain_matrix_are_returned_unchanged() -> None:
    images = _tissue_batch(np.uint8)

    result = A.HEStain(p=1).apply_to_images(
        images,
        stain_matrix=None,
        scale_factors=np.ones(2),
        shift_values=np.zeros(2),
    )

    assert result is images


def test_hestain_images_validate_parameters_once_before_any_frame() -> None:
    images = _tissue_batch(np.uint8)

    with pytest.raises(ValueError, match="scale_factors must have shape"):
        A.HEStain(method="custom", stain_matrix=CUSTOM_STAIN_MATRIX, p=1).apply_to_images(
            images,
            stain_matrix=CUSTOM_STAIN_MATRIX,
            scale_factors=np.ones(3),
            shift_values=np.zeros(2),
        )
