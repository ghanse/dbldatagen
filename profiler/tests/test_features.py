"""Feature-flag helpers and API validation."""

from __future__ import annotations

import pytest

from dbldatagen_profiler.features import FEATURE_GROUPS, enabled, normalize_features, parse_features


def test_normalize_accepts_known_groups_and_dedupes() -> None:
    assert normalize_features(None) == frozenset()
    assert normalize_features([]) == frozenset()
    assert normalize_features(["numeric_fidelity", "numeric_fidelity", "identifier_statistics"]) == frozenset(
        {"numeric_fidelity", "identifier_statistics"}
    )
    assert (
        frozenset({"numeric_fidelity", "identifier_statistics", "text_composition", "pii_precision"}) == FEATURE_GROUPS
    )
    assert normalize_features(FEATURE_GROUPS) == FEATURE_GROUPS


@pytest.mark.parametrize("unknown", ["nope", "temporal_structure", "categorical_structure", "string_fidelity"])
def test_normalize_rejects_unknown_names(unknown: str) -> None:
    with pytest.raises(ValueError, match="unknown feature group"):
        normalize_features(["numeric_fidelity", unknown])


def test_parse_features_from_comma_separated_text() -> None:
    assert parse_features("") == frozenset()
    assert parse_features("  ") == frozenset()
    assert parse_features("numeric_fidelity, identifier_statistics") == frozenset(
        {"numeric_fidelity", "identifier_statistics"}
    )
    with pytest.raises(ValueError, match="unknown feature group"):
        parse_features("numeric_fidelity,bogus")


def test_enabled_membership() -> None:
    options = normalize_features(["numeric_fidelity"])
    assert enabled(options, "numeric_fidelity")
    assert not enabled(options, "identifier_statistics")
    assert not enabled(None, "numeric_fidelity")
    assert not enabled(frozenset(), "numeric_fidelity")
