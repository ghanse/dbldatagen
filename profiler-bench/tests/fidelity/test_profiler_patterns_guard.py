"""Profiler-emitted string patterns checked by the frozen privacy guard's regex helpers.

Pass cases are the identifier / shape regexes the profiler keeps under the structural-punctuation rule
(including escaped and single-char class forms). Fail cases still embed letter or digit literals.
"""

import re

import pytest

from profiler_bench.fidelity import regex
from profiler_bench.fidelity.config import load_config


K = 10

# Large-language shapes that must pass dialect, generalization, budget, and the k language floor.
PASS_SHAPES = [
    r"[A-Z]{3}-\d{4}",
    r"[a-z]{4}-{1,2}\d{4}",
    r"\d{3}\(\d{3}\)\d{2}\.[a-z]{4,6}\+[A-Z]{2}",
    r"[a-z]{2,12}_[a-z]{2,12}\d{1,5}",
    r"[a-z]{4,6}\.[a-z]{4,6}\d{2}@[a-z]{4,7}\.[a-z]{3,4}",
    r"[a-z]{4,6}_[a-z]{4,6}\d{2}@[a-z]{4,7}\.[a-z]{3,4}",
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    r"\(\d{3}\)[ ]\d{3}-\d{4}",
    r"[0-9a-f]{32}",
    r"[A-Z][a-z]{1,12}\d{4,9}",
]

# Escaped / class spellings the profiler emits for structural punctuation.
PASS_ATOMS = [
    r"\.",
    r"\+",
    r"\(",
    r"\)",
    r"\-",
    r"[ ]",
    r"[@]",
]

# Still must fail: letter/digit literals, value-spelling escapes, alternations that hide literals.
FAIL_CASES = [
    r"john@[a-z]+\.com",
    r"[a-z]+@gmail\.com",
    r"\d{3}-555-\d{4}",
    r"[jJ][oO][hH][nN]@x\.com.*",
    r"(?:(j)(o)(h)(n)[@](x)[.](c)(o)(m)|[a-z0-9@.]{10})",
]


@pytest.mark.parametrize("pattern", PASS_SHAPES)
def test_profiler_shape_passes_the_frozen_guard(pattern: str) -> None:
    limits = load_config().privacy
    limit = max(K, limits.min_regex_language)

    assert regex.in_dialect(pattern), pattern
    re.compile(pattern)
    assert regex.is_generalized(pattern), pattern
    probed = regex.count_matches(pattern, 0, limits.max_regex_length, max_dfa_states=limits.max_dfa_states)
    assert probed is not regex.BUDGET_EXCEEDED, pattern
    shortest = next(
        n
        for n in range(limits.max_regex_length + 1)
        if regex.count_matches(pattern, n, n, max_dfa_states=limits.max_dfa_states)
    )
    counted = regex.count_matches(pattern, 0, shortest, max_dfa_states=limits.max_dfa_states)
    assert isinstance(counted, int) and counted >= limit, (pattern, shortest, counted)


@pytest.mark.parametrize("pattern", PASS_ATOMS)
def test_structural_punct_atoms_are_generalized(pattern: str) -> None:
    assert regex.in_dialect(pattern), pattern
    re.compile(pattern)
    assert regex.is_generalized(pattern), pattern


@pytest.mark.parametrize("pattern", FAIL_CASES)
def test_value_embedding_patterns_still_fail_generalization(pattern: str) -> None:
    assert not regex.is_generalized(pattern), pattern
