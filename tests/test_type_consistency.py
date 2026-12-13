"""Check transform constructor annotations against InitSchema using albu-spec."""

import pytest
from albu_spec import (
    get_common_param_names,
    get_init_param_type,
    get_init_schema_param_type,
    get_type_mismatch,
)

from tests.utils import get_primary_public_transform_params


def get_transforms_with_init_schema():
    """Get all transforms that have InitSchema."""
    # Custom variants can share a transform class.
    return list(dict.fromkeys(transform_cls for transform_cls, _ in get_primary_public_transform_params()))


@pytest.mark.parametrize("transform_class", get_transforms_with_init_schema())
def test_init_vs_initschema_types(transform_class):
    mismatches = []
    for param_name in get_common_param_names(transform_class):
        if param_name in {"self", "strict"}:
            continue

        init_type = get_init_param_type(transform_class, param_name)
        schema_type = get_init_schema_param_type(transform_class, param_name)
        mismatch = get_type_mismatch(init_type, schema_type)
        if mismatch:
            mismatches.append(f"{param_name}: __init__={init_type}, InitSchema={schema_type}, mismatch={mismatch}")

    if mismatches:
        pytest.fail(f"Type mismatches in {transform_class.__name__}:\n" + "\n".join(mismatches))


def test_transforms_with_init_schema_exist():
    assert get_transforms_with_init_schema(), "No transforms with InitSchema found"
