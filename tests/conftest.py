import os

import pytest

# Tests never hit the network or an LLM.
os.environ.setdefault("FOLIOMIND_OFFLINE", "1")
os.environ.setdefault("FOLIOMIND_PLACEHOLDER", "1")
# A fixed analysis date, so results that depend on months to a goal or purchase don't change with the calendar.
# (Without it, new_grad's cash-flow test broke on 2026-12-02, when its purchase moved from 6 to 5 months away.)
os.environ.setdefault("FOLIOMIND_AS_OF", "2026-11-24")

from app.fixtures import list_personas, load_persona  # noqa: E402


@pytest.fixture(params=list_personas())
def persona(request):
    return load_persona(request.param)
