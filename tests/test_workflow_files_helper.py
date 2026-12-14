"""Contract for the shared workflow-file helper used by read-only workflow tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import workflow_files
from tests.helpers.workflow_files import workflow_text, workflow_yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "pr.yml"


def test_text_and_yaml_are_loaded_once_per_path(monkeypatch: pytest.MonkeyPatch) -> None:
    workflow_files._text.cache_clear()
    workflow_files._parsed.cache_clear()
    reads = 0
    original = Path.read_text

    def counting(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        nonlocal reads
        reads += 1
        return original(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", counting)

    for _ in range(3):
        assert workflow_text(WORKFLOW)
        assert workflow_yaml(WORKFLOW)["jobs"]

    assert reads == 1


def test_mutating_a_returned_workflow_does_not_leak_to_other_callers() -> None:
    first = workflow_yaml(WORKFLOW)
    first["jobs"].clear()

    assert workflow_yaml(WORKFLOW)["jobs"]
