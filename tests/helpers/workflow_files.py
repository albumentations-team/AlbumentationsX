"""Shared, per-process access to repository workflow files for read-only contract tests."""

from __future__ import annotations

import copy
from functools import cache
from pathlib import Path
from typing import Any

import yaml


@cache
def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@cache
def _parsed(path: Path) -> Any:
    return yaml.safe_load(_text(path))


def workflow_text(path: Path) -> str:
    """Return the workflow source, read from disk once per process."""
    return _text(path)


def workflow_yaml(path: Path) -> Any:
    """Return an independent copy of the workflow parsed once per process, so tests may mutate it."""
    return copy.deepcopy(_parsed(path))
