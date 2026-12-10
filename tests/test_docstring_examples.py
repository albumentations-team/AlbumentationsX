"""Run the examples in public transform docstrings, so they stay copy-pasteable."""

import doctest
import inspect
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import albumentations as A


class _IgnoreOutput(doctest.OutputChecker):
    def check_output(self, want: str, got: str, optionflags: int) -> bool:
        return True


def _public_transforms() -> list[type]:
    return sorted(
        {
            value
            for value in vars(A).values()
            if inspect.isclass(value) and issubclass(value, (A.BasicTransform, A.BaseCompose))
        },
        key=lambda value: value.__name__,
    )


# The example is correct; it fails until a released albucore fixes the strided batch lookup table.
_BLOCKED = {A.UniformTemporalSubsample: "https://github.com/albumentations-team/albucore/issues/316"}


@pytest.mark.parametrize(
    "transform_class",
    [
        pytest.param(
            value,
            id=value.__name__,
            marks=[pytest.mark.xfail(reason=_BLOCKED[value], strict=True)] if value in _BLOCKED else [],
        )
        for value in _public_transforms()
    ],
)
def test_docstring_example_runs(transform_class: type, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    namespace = {
        **vars(sys.modules[transform_class.__module__]),
        "A": A,
        "np": np,
        "cv2": cv2,
        "image": np.zeros((100, 100, 3), dtype=np.uint8),
    }
    test = doctest.DocTestParser().get_doctest(
        inspect.getdoc(transform_class) or "", namespace, transform_class.__name__, None, 0
    )

    doctest.DebugRunner(checker=_IgnoreOutput()).run(test)
