"""Tests use a throwaway LLM cache, never data/.cache/llm_cache.db (see conftest)."""
import os

from src.utils.llm_cache import LLMCache


def test_default_cache_in_tests_is_not_the_real_one():
    c = LLMCache()
    assert os.path.abspath(c.db_path) != os.path.abspath(os.path.join("data", ".cache", "llm_cache.db"))
    assert "thesis_test_cache_" in c.db_path
