"""Pytest configuration ensuring project root is importable for evals/ and scripts/."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _isolate_unit_tests_from_dotenv(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    """Prevent developer .env DB/Supabase/Deepgram creds from leaking into offline unit tests."""
    if request.node.get_closest_marker("real"):
        return
    for key in (
        "DATABASE_URL",
        "GATEWAY_DATABASE_URL",
        "SUPABASE_URL",
        "SUPABASE_PUBLISHABLE_KEY",
    ):
        monkeypatch.setenv(key, "")
