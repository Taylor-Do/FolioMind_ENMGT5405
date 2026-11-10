import os

import pytest

# Tests never hit the network or an LLM.
os.environ.setdefault("FOLIOMIND_OFFLINE", "1")
os.environ.setdefault("FOLIOMIND_PLACEHOLDER", "1")

from app.fixtures import list_personas, load_persona  # noqa: E402


@pytest.fixture(params=list_personas())
def persona(request):
    return load_persona(request.param)
