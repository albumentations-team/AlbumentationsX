import json
import warnings
from inspect import signature
from pathlib import Path

import pytest

import albumentations as A
from albumentations.core.renamed_arguments import RENAMED_ARGUMENTS

SAVED_2_0_8_PIPELINE = Path(__file__).parent / "files" / "albumentations_2_0_8_renamed_arguments.json"


def test_warning_names_the_replacement_and_keeps_the_default() -> None:
    with pytest.warns(UserWarning) as record:
        transform = A.Rotate(limit=10)

    assert str(record[0].message) == (
        "Argument(s) 'limit' are not valid for transform Rotate. 'limit' was renamed to 'angle_range'. "
        "Remove them or use the documented parameter names."
    )
    assert transform.angle_range == (-90, 90)


def test_warning_hints_only_renamed_arguments() -> None:
    with pytest.warns(UserWarning) as record:
        A.RandomBrightnessContrast(brightness_limit=0.1, foo=1, contrast_limit=0.1)

    assert str(record[0].message) == (
        "Argument(s) 'brightness_limit, foo, contrast_limit' are not valid for transform RandomBrightnessContrast. "
        "'brightness_limit' was renamed to 'brightness_range'. 'contrast_limit' was renamed to 'contrast_range'. "
        "Remove them or use the documented parameter names."
    )


def test_strict_error_names_the_replacement() -> None:
    with pytest.raises(ValueError, match="'blur_limit' was renamed to 'blur_range'"):
        A.Blur(blur_limit=15, strict=True)


@pytest.mark.filterwarnings("ignore:Argument:UserWarning")
def test_strict_compose_error_names_the_replacement() -> None:
    transform = A.Blur(blur_limit=15)

    with pytest.raises(ValueError, match=r"transform Blur\. 'blur_limit' was renamed to 'blur_range'\.$"):
        A.Compose([transform], strict=True)


def test_user_transform_reusing_a_renamed_name_gets_no_hint() -> None:
    class Blur(A.NoOp):
        class InitSchema(A.NoOp.InitSchema):
            pass

        def __init__(self, p: float = 0.5) -> None:
            super().__init__(p=p)

    with pytest.raises(ValueError, match="'blur_limit' are not valid") as error:
        Blur(blur_limit=15, strict=True)

    assert "renamed" not in str(error.value)


@pytest.mark.parametrize(
    ("transform_name", "old_name", "new_name"),
    [(name, old, new) for name, renames in RENAMED_ARGUMENTS.items() for old, new in renames.items()],
)
def test_rename_matches_the_current_signature(transform_name: str, old_name: str, new_name: str) -> None:
    parameters = signature(getattr(A, transform_name)).parameters

    assert old_name not in parameters
    assert new_name in parameters


def test_from_dict_of_a_saved_2_0_8_pipeline_names_every_replacement() -> None:
    payload = json.loads(SAVED_2_0_8_PIPELINE.read_text())

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        A.from_dict(payload)

    messages = [str(warning.message) for warning in record]
    saved = {transform["__class_fullname__"]: transform for transform in payload["transform"]["transforms"]}
    # 2.0.8 could not serialize FDA. A 2.0.8 XYMasking raises on load: its dropped mask lengths fail validation, naming the replacements.
    assert set(saved) == set(RENAMED_ARGUMENTS) - {"FDA", "XYMasking"}
    for name, arguments in saved.items():
        message = next(message for message in messages if f"not valid for transform {name}." in message)
        renamed = RENAMED_ARGUMENTS[name].keys() & arguments.keys()
        assert renamed
        for old_name in renamed:
            assert f"'{old_name}' was renamed to '{RENAMED_ARGUMENTS[name][old_name]}'" in message


def test_median_blur_warns_and_names_the_replacement() -> None:
    with pytest.warns(UserWarning, match="'blur_limit' was renamed to 'blur_range'"):
        transform = A.MedianBlur(blur_limit=15)

    assert transform.blur_range == (3, 7)


def test_median_blur_accepts_strict() -> None:
    with pytest.raises(ValueError, match="'blur_limit' was renamed to 'blur_range'"):
        A.MedianBlur(blur_limit=15, strict=True)


def test_xy_masking_error_names_the_replacements() -> None:
    with pytest.raises(ValueError, match="'num_masks_x' was renamed to 'num_masks_x_range'") as error:
        A.XYMasking(num_masks_x=2, mask_x_length=10)

    assert "'mask_x_length' was renamed to 'mask_x_length_range'" in str(error.value)


@pytest.mark.parametrize(
    ("params", "coord_format"),
    [(A.BboxParams, "coco"), (A.KeypointParams, "xy")],
)
def test_params_error_names_coord_format(params: type, coord_format: str) -> None:
    with pytest.raises(TypeError, match="'format' was renamed to 'coord_format'"):
        params(format=coord_format)


def test_params_keep_their_signature() -> None:
    assert "coord_format" in signature(A.BboxParams.__init__).parameters


def test_validation_error_skips_hint_when_replacement_is_supplied() -> None:
    with pytest.raises(ValueError, match="blur_range") as error:
        A.Blur(blur_limit=15, blur_range=(3, 4, 5))

    assert "renamed" not in str(error.value)
