"""OAP benchmarks — live-LLM agentic tests, skipped unless explicitly opted in.

These tests run real agents against the configured backend. Their outcomes
depend on the model's execution and judgment, so they are flaky by nature
and are excluded from the usual test run.

Run them with:  PETEOS_RUN_OAP=1 pytest tests/oap/ -v
"""

import os

import pytest

_OPT_IN_ENV = "PETEOS_RUN_OAP"


def pytest_collection_modifyitems(config, items):
    """Skip every OAP benchmark unless the run explicitly opted in."""
    if os.environ.get(_OPT_IN_ENV):
        return
    skip = pytest.mark.skip(
        reason=f"live-LLM OAP benchmark — set {_OPT_IN_ENV}=1 to run"
    )
    oap_dir = os.path.dirname(__file__)
    for item in items:
        if str(item.fspath).startswith(oap_dir):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _oap_backend():
    """OAP tests auto-load backends from peteos.json — no env var needed."""
    yield
