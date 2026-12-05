"""Smoke tests for the bondengine package scaffold."""

import importlib


def test_import_scaffold() -> None:
    """Verify bondengine and all placeholder submodules import cleanly (e.g., pytest -v)."""
    module_names = (
        "bondengine",
        "bondengine.daycount",
        "bondengine.business_days",
        "bondengine.schedule",
        "bondengine.pricer",
        "bondengine.solver",
        "bondengine.risk",
        "bondengine.batch",
        "bondengine.io",
        "bondengine.cli",
    )
    for name in module_names:
        module = importlib.import_module(name)
        assert module is not None
