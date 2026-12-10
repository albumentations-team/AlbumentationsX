"""Run every docstring example in the package, so they stay copy-pasteable."""

import doctest
import importlib
import pkgutil
from pathlib import Path

import cv2
import numpy as np
import pytest

import albumentations as A


class _IgnoreOutput(doctest.OutputChecker):
    def check_output(self, want: str, got: str, optionflags: int) -> bool:
        return True


def _docstring_examples() -> list[doctest.DocTest]:
    finder = doctest.DocTestFinder()
    return [
        test
        for module in pkgutil.walk_packages(A.__path__, "albumentations.")
        # CUDA kernels need packages that exist only on CUDA machines.
        if not module.name.endswith("_cuda")
        for test in finder.find(importlib.import_module(module.name))
        if test.examples
    ]


@pytest.mark.parametrize(
    "example",
    _docstring_examples(),
    ids=lambda test: test.name,
)
def test_docstring_example_runs(example: doctest.DocTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    example.globs.update(A=A, np=np, cv2=cv2, image=np.zeros((100, 100, 3), dtype=np.uint8))

    doctest.DebugRunner(checker=_IgnoreOutput()).run(example, clear_globs=False)
