"""Evidence joins must preserve account rows and distinguish missing risk from zero."""

import json

from app.fixtures import NODE_OUTPUTS_DIR, load_persona
from app.report.card_builder import build_security_cards
from app.schemas import FolioState


def test_incomplete_state_has_no_cards():
    assert build_security_cards(FolioState.from_persona(load_persona("new_grad"))) == []


def test_card_evidence_and_account_rows():
    state = FolioState.from_persona(load_persona("new_grad"))
    for node in ("advisor_explain", "risk_post", "exposure", "equity_analyst"):
        update = json.loads((NODE_OUTPUTS_DIR / "mid_career" / f"{node}.json").read_text())
        state = FolioState.model_validate(
            {**state.model_dump(), **{k: v for k, v in update.items() if k != "activity"}}
        )
    sec = state.recommendation.securities[0]
    state.recommendation.securities.append(sec.model_copy(update={"account_id": "other-account"}))
    state.risk_post.stress_test.per_ticker_loss[sec.ticker] = 0.0
    cards = build_security_cards(state)
    assert len(cards) == len(state.recommendation.securities)
    assert cards[-1].recommendation.account_id == "other-account"
    assert cards[0].stress_loss_pct == 0.0
    assert len({s.model_dump_json() for s in cards[0].sources}) == len(cards[0].sources)
    state.risk_post = None
    assert build_security_cards(state)[0].stress_loss_pct is None


def test_six_personas_validate():
    from app.fixtures import list_personas

    assert len(list_personas()) == 6
    for persona_id in list_personas():
        persona = load_persona(persona_id)
        assert persona.id == persona_id
        assert persona.constraints
