"""Regenerate tests/fixtures/node_outputs/<persona>/<node>.json from the current graph.

Each file holds exactly what that node returned (its state update), so you can test your part
against realistic inputs without running the whole graph. For nodes that run more than once
(optimizer, risk_post), the last round is kept.

Usage:  python scripts/regen_node_fixtures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel  # noqa: E402

from app.fixtures import NODE_OUTPUTS_DIR, list_personas, load_persona  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.schemas import FolioState  # noqa: E402


def to_json(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [to_json(v) for v in value]
    if isinstance(value, dict):
        return {k: to_json(v) for k, v in value.items()}
    return value


def main() -> None:
    graph = build_graph()
    for persona_id in list_personas():
        out_dir = NODE_OUTPUTS_DIR / persona_id
        out_dir.mkdir(parents=True, exist_ok=True)
        state = FolioState.from_persona(load_persona(persona_id))
        for chunk in graph.stream(state, stream_mode="updates"):
            for node, update in chunk.items():
                path = out_dir / f"{node}.json"
                path.write_text(json.dumps(to_json(update), indent=2) + "\n")
        print(f"wrote {out_dir.relative_to(NODE_OUTPUTS_DIR.parent.parent.parent)}")


if __name__ == "__main__":
    main()
