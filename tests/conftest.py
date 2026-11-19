"""Test settings shared by every test module.

LiteLLM fetches its price map from GitHub at import time unless told to use the copy it ships with; the suite must
not need the network.
"""

import os
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest

from scorereceipt.endpoints import load_endpoints

FIXTURE_REGISTRY = Path(__file__).parent / "fixtures" / "registry" / "endpoints.yaml"


@pytest.fixture(scope="session")
def fixture_registry():
    """A frozen registry (tests/fixtures/registry): behaviour tests must not depend on the live one."""
    return load_endpoints(FIXTURE_REGISTRY)
