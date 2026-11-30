"""Smoke tests for the package layout."""

import importlib

import pytest

SUBPACKAGES = ["profiling", "rules", "llm", "report", "api"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_is_importable(name: str) -> None:
    module = importlib.import_module(f"dq_copilot.{name}")
    assert module.__doc__
