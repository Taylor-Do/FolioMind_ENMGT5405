"""Load test personas from tests/fixtures/personas/. Used by tests, the UI and the eval harness."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import ROOT
from app.schemas import Persona

PERSONAS_DIR = ROOT / "tests" / "fixtures" / "personas"
NODE_OUTPUTS_DIR = ROOT / "tests" / "fixtures" / "node_outputs"


def list_personas(directory: Path = PERSONAS_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.json"))


def load_persona(persona_id: str, directory: Path = PERSONAS_DIR) -> Persona:
    with (directory / f"{persona_id}.json").open() as f:
        return Persona.model_validate(json.load(f))
