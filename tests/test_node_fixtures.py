"""Recorded node outputs must still match the shared data formats in app/schemas/."""

import json

import pytest
from pydantic import TypeAdapter

from app.fixtures import NODE_OUTPUTS_DIR
from app.schemas import FolioState

FILES = sorted(NODE_OUTPUTS_DIR.glob("*/*.json"))


def test_fixtures_exist():
    assert FILES, "run `python scripts/regen_node_fixtures.py`"


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_node_output_matches_schema(path):
    update = json.loads(path.read_text())
    for field, value in update.items():
        assert field in FolioState.model_fields, f"unknown state field {field!r}"
        TypeAdapter(FolioState.model_fields[field].annotation).validate_python(value)
