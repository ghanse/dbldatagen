import copy
from typing import Any

import pytest
from pydantic import ValidationError

from dbldatagen_profiler.model import load_profile
from dbldatagen_profiler.model.profile import _is_generalized_pattern


def profile_with(
    minimal_profile: dict[str, Any], privacy: dict[str, Any] | None = None, **column_overrides: object
) -> dict[str, Any]:
    """Returns `minimal_profile` with 1000 rows, a nullable string column `s`, and an optional privacy block."""
    table = minimal_profile["tables"][0]
    table["row_count"] = 1000
    s = {"name": "s", "logical_type": "string", "source_type": "string", "nullable": True, "null_fraction": 0.5}
    table["columns"].append({**s, **column_overrides})
    if privacy is not None:
        minimal_profile["privacy"] = privacy
    return minimal_profile


def top_values(*frequencies: float) -> dict[str, Any]:
    """Returns string stats with one top value per frequency."""
    return {"top_values": [{"value": f"v{i}", "frequency": f} for i, f in enumerate(frequencies)]}


def numeric_top_values(*entries: tuple[object, float]) -> dict[str, Any]:
    return {"top_values": [{"value": value, "frequency": frequency} for value, frequency in entries]}


def numeric_profile(minimal_profile: dict[str, Any], stats: dict[str, Any], **overrides: object) -> dict[str, Any]:
    table = minimal_profile["tables"][0]
    table["row_count"] = 1000
    table["columns"].append(
        {
            "name": "n",
            "logical_type": "int64",
            "source_type": "long",
            "nullable": False,
            "null_fraction": 0.0,
            "numeric": stats,
            **overrides,
        }
    )
    return minimal_profile


def test_numeric_top_values_are_k_safe_distinct_and_bounded(minimal_profile: dict[str, Any]) -> None:
    load_profile(numeric_profile(copy.deepcopy(minimal_profile), numeric_top_values(("1", 0.01), ("2", 0.9))))
    for entries, message in [
        ((("1", 0.009),), "fewer than 10"),
        ((("1", 0.5), (1, 0.5)), "must be distinct"),
        ((("1", 0.6), ("2", 0.5)), "sum to at most 1"),
    ]:
        with pytest.raises(ValidationError, match=message):
            load_profile(numeric_profile(copy.deepcopy(minimal_profile), numeric_top_values(*entries)))


def test_numeric_top_values_use_exact_types_and_reject_sensitive_columns(minimal_profile: dict[str, Any]) -> None:
    invalid = numeric_profile(copy.deepcopy(minimal_profile), numeric_top_values((2**63 - 1, 0.5)))
    with pytest.raises(ValidationError, match="not valid int64 literals"):
        load_profile(invalid)
    sensitive = {
        "pii_class": "account_id",
        "sensitivity": "quasi_identifier",
        "confidence": 1.0,
        "evidence": [],
    }
    with pytest.raises(ValidationError, match="sensitive columns cannot carry numeric top_values"):
        load_profile(
            numeric_profile(copy.deepcopy(minimal_profile), numeric_top_values(("1", 0.5)), semantic=sensitive)
        )


def enumeration(min_value_count: int) -> dict[str, Any]:
    """Returns an enumeration constraint on column `s`."""
    return {
        "kind": "enumeration",
        "column": "s",
        "values": ["a", "b"],
        "min_value_count": min_value_count,
        "satisfied_fraction": 1.0,
    }


def test_default_policy_is_conservative(minimal_profile: dict[str, Any]) -> None:
    privacy = load_profile(minimal_profile).privacy
    assert (privacy.min_value_count, privacy.extremes.value, privacy.enumerations.value) == (10, "exact", "exact")
    assert privacy.allow_expression_constraints is False


def test_top_values_meeting_k_are_accepted(minimal_profile: dict[str, Any]) -> None:
    load_profile(profile_with(minimal_profile, string=top_values(0.5, 0.02)))


def test_top_values_below_default_k_are_rejected(minimal_profile: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="fewer than 10 rows"):
        load_profile(profile_with(minimal_profile, string=top_values(0.5, 0.018)))


def test_free_text_top_values_are_rejected(minimal_profile: dict[str, Any]) -> None:
    semantic = {
        "pii_class": "free_text_pii",
        "sensitivity": "free_text",
        "confidence": 1.0,
        "evidence": [],
    }

    with pytest.raises(ValidationError, match="free text cannot carry top_values"):
        load_profile(profile_with(minimal_profile, string=top_values(0.5), semantic=semantic))


@pytest.mark.parametrize(("k", "frequency", "ok"), [(1, 0.002, True), (100, 0.1, False), (100, 0.2, True)])
def test_k_is_taken_from_the_policy(minimal_profile: dict[str, Any], k: int, frequency: float, ok: bool) -> None:
    profile = profile_with(minimal_profile, {"min_value_count": k}, string=top_values(frequency))
    if ok:
        load_profile(profile)
    else:
        with pytest.raises(ValidationError):
            load_profile(profile)


def test_enumeration_below_k_is_rejected(minimal_profile: dict[str, Any]) -> None:
    profile = profile_with(minimal_profile)
    profile["tables"][0]["check_constraints"] = [enumeration(9)]
    with pytest.raises(ValidationError, match="fewer than 10 rows"):
        load_profile(profile)
    profile["tables"][0]["check_constraints"] = [enumeration(10)]
    load_profile(profile)


def array_profile(
    minimal_profile: dict[str, Any], string: dict[str, Any], value_count: int | None, row_count: int = 1000
) -> dict[str, Any]:
    """Returns `minimal_profile` with an array<string> column whose elements carry `string` stats."""
    element = {"name": "element", "logical_type": "string", "source_type": "string", "nullable": False}
    element |= {"null_fraction": 0.0, "string": string}
    if value_count is not None:
        element["value_count"] = value_count
    profile = profile_with(minimal_profile, logical_type="array", source_type="array<string>", children=[element])
    profile["tables"][0]["row_count"] = row_count
    return profile


@pytest.mark.parametrize(
    ("value_count", "frequency", "ok"),
    [
        (5000, 0.002, True),
        (100, 0.05, False),
        (100, 0.1, True),
        (None, 0.5, False),
    ],
    ids=["more-elements-than-rows", "fewer-elements-than-rows-rare", "fewer-elements-than-rows-ok", "missing"],
)
def test_nested_top_values_use_value_count(
    minimal_profile: dict[str, Any], value_count: int | None, frequency: float, ok: bool
) -> None:
    profile = array_profile(minimal_profile, top_values(frequency), value_count)
    if ok:
        load_profile(profile)
    else:
        with pytest.raises(ValidationError, match=r"value_count|fewer than 10"):
            load_profile(profile)


@pytest.mark.parametrize(
    ("value_count", "coverage", "ok"),
    [(20000, 0.001, True), (20, 0.4, False), (20, 0.5, True), (None, 1.0, False)],
    ids=["more-elements-than-rows", "fewer-elements-than-rows-rare", "fewer-elements-than-rows-ok", "missing"],
)
def test_nested_patterns_use_value_count(
    minimal_profile: dict[str, Any], value_count: int | None, coverage: float, ok: bool
) -> None:
    patterns = {"patterns": [{"regex": "[a-z]+", "coverage": coverage}]}
    profile = array_profile(minimal_profile, patterns, value_count)
    if ok:
        load_profile(profile)
    else:
        with pytest.raises(ValidationError, match=r"value_count|fewer than 10"):
            load_profile(profile)


def test_nested_value_count_wins_over_table_rows(minimal_profile: dict[str, Any]) -> None:
    profile = array_profile(minimal_profile, top_values(0.01), value_count=500, row_count=1_000_000)
    with pytest.raises(ValidationError, match="fewer than 10"):
        load_profile(profile)


def test_struct_fields_inherit_value_count(minimal_profile: dict[str, Any]) -> None:
    field: dict[str, Any] = {"name": "zip", "logical_type": "string", "source_type": "string", "nullable": True}
    field |= {"null_fraction": 0.0, "string": {"patterns": [{"regex": "[0-9]{5}", "coverage": 0.02}]}}
    struct: dict[str, Any] = {"logical_type": "struct", "source_type": "struct<zip:string>", "children": [field]}
    load_profile(profile_with(copy.deepcopy(minimal_profile), **struct))
    field["string"]["patterns"][0]["coverage"] = 0.005
    with pytest.raises(ValidationError, match="fewer than 10"):
        load_profile(profile_with(minimal_profile, **struct))


def test_struct_inside_array_needs_element_value_count(minimal_profile: dict[str, Any]) -> None:
    field = {"name": "f", "logical_type": "string", "source_type": "string", "nullable": True, "null_fraction": 0.0}
    field["string"] = {"patterns": [{"regex": "x", "coverage": 1.0}]}
    element = {"name": "element", "logical_type": "struct", "source_type": "struct<f:string>", "nullable": True}
    element |= {"null_fraction": 0.0, "children": [field]}
    profile = profile_with(
        minimal_profile, logical_type="array", source_type="array<struct<f:string>>", children=[element]
    )
    with pytest.raises(ValidationError, match="value_count"):
        load_profile(profile)
    element["value_count"] = 50
    load_profile(profile)


def test_value_count_is_rejected_on_top_level_columns(minimal_profile: dict[str, Any]) -> None:
    minimal_profile["tables"][0]["columns"][0]["value_count"] = 2
    with pytest.raises(ValidationError, match="nested"):
        load_profile(minimal_profile)


def test_suppressed_enumerations_forbid_top_values(minimal_profile: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="suppressed"):
        load_profile(profile_with(minimal_profile, {"enumerations": "suppressed"}, string=top_values(0.5)))


def test_suppressed_enumerations_forbid_enumeration_constraints(minimal_profile: dict[str, Any]) -> None:
    profile = profile_with(minimal_profile, {"enumerations": "suppressed"})
    profile["tables"][0]["check_constraints"] = [enumeration(100)]
    with pytest.raises(ValidationError, match="suppressed"):
        load_profile(profile)


def test_suppressed_extremes_forbid_min_max(minimal_profile: dict[str, Any]) -> None:
    minimal_profile["privacy"] = {"extremes": "suppressed"}
    minimal_profile["tables"][0]["columns"][0]["numeric"] = {"mean": 1.0}
    load_profile(minimal_profile)
    minimal_profile["tables"][0]["columns"][0]["numeric"] = {"max": "5"}
    with pytest.raises(ValidationError, match="suppressed"):
        load_profile(minimal_profile)


def test_strict_privacy_profile_may_omit_all_literals(minimal_profile: dict[str, Any]) -> None:
    privacy = {"min_value_count": 50, "extremes": "suppressed", "enumerations": "suppressed"}
    load_profile(profile_with(minimal_profile, privacy, string={"length": {"mean": 4.0}}), strict=True)


def numeric_column(**numeric: object) -> dict[str, Any]:
    """Returns a float64 column with the given numeric stats."""
    column = {"name": "x", "logical_type": "float64", "source_type": "double", "nullable": False}
    return {**column, "null_fraction": 0.0, "numeric": numeric}


@pytest.mark.parametrize(
    ("numeric", "ok"),
    [
        ({"quantiles": [{"q": 0.01, "value": 1.0}, {"q": 0.99, "value": 9.0}]}, True),
        ({"quantiles": [{"q": 0.0, "value": 0.0}]}, False),
        ({"quantiles": [{"q": 1.0, "value": 10.0}]}, False),
        ({"histogram": {"edges": [0, 5, 10], "counts": [30, 30], "generalized_outer_edges": True}}, True),
        ({"histogram": {"edges": [0.3, 5, 9.7], "counts": [30, 30]}}, False),
    ],
)
def test_suppressed_extremes_cover_quantiles_and_histogram_edges(
    minimal_profile: dict[str, Any], numeric: dict[str, Any], ok: bool
) -> None:
    minimal_profile["tables"][0]["row_count"] = 60
    minimal_profile["privacy"] = {"extremes": "suppressed"}
    minimal_profile["tables"][0]["columns"].append(numeric_column(**numeric))
    if ok:
        load_profile(minimal_profile)
    else:
        with pytest.raises(ValidationError, match="suppressed"):
            load_profile(minimal_profile)


def test_extreme_quantiles_and_exact_edges_are_allowed_by_default(minimal_profile: dict[str, Any]) -> None:
    minimal_profile["tables"][0]["row_count"] = 60
    histogram = {"edges": [0.3, 9.7], "counts": [60]}
    quantiles = [{"q": 0.0, "value": 0.3}, {"q": 1.0, "value": 9.7}]
    minimal_profile["tables"][0]["columns"].append(numeric_column(quantiles=quantiles, histogram=histogram))
    load_profile(minimal_profile)


@pytest.mark.parametrize(
    ("counts", "row_count", "match"),
    [
        ([1, 1], 60, "histogram bins cover fewer than 10"),
        ([9, 51], 60, "histogram bins cover fewer than 10"),
        ([10, 49], 60, "histogram counts must sum to 60"),
        ([30, 30], 59, "histogram counts must sum to 59"),
    ],
)
def test_histogram_bins_below_k_or_wrong_total_are_rejected(
    minimal_profile: dict[str, Any], counts: list[int], row_count: int, match: str
) -> None:
    minimal_profile["tables"][0]["row_count"] = row_count
    minimal_profile["tables"][0]["columns"].append(numeric_column(histogram={"edges": [0, 5, 10], "counts": counts}))
    with pytest.raises(ValidationError, match=match):
        load_profile(minimal_profile)


def test_histogram_bins_at_exactly_k_are_accepted(minimal_profile: dict[str, Any]) -> None:
    minimal_profile["tables"][0]["row_count"] = 20
    minimal_profile["tables"][0]["columns"].append(numeric_column(histogram={"edges": [0, 5, 10], "counts": [10, 10]}))
    load_profile(minimal_profile)


def test_nested_histogram_uses_value_count_for_k(minimal_profile: dict[str, Any]) -> None:
    histogram: dict[str, Any] = {"edges": [0, 1, 2], "counts": [9, 11]}
    element = {
        "name": "element",
        "logical_type": "int32",
        "source_type": "int",
        "nullable": True,
        "null_fraction": 0.0,
        "value_count": 20,
        "numeric": {"histogram": histogram},
    }
    profile = profile_with(minimal_profile, logical_type="array", source_type="array<int>", children=[element])
    with pytest.raises(ValidationError, match="histogram bins cover fewer than 10"):
        load_profile(profile)
    histogram["counts"] = [10, 10]
    load_profile(profile)


def test_quantiles_require_k_rows_per_grid_interval(minimal_profile: dict[str, Any]) -> None:
    minimal_profile["privacy"] = {"min_value_count": 10, "extremes": "suppressed"}
    minimal_profile["tables"][0]["row_count"] = 59
    minimal_profile["tables"][0]["columns"].append(numeric_column(quantiles=[{"q": 0.5, "value": 5.0}]))

    with pytest.raises(ValidationError, match="quantiles require at least 60 non-null values"):
        load_profile(minimal_profile, strict=True)


def dense_quantiles(steps: int, *, ends: bool = True) -> list[dict[str, Any]]:
    """Returns quantiles at every 1/`steps`, optionally without q=0 and q=1."""
    points = range(steps + 1) if ends else range(1, steps)
    return [{"q": i / steps, "value": float(i)} for i in points]


@pytest.mark.parametrize("extremes", ["exact", "suppressed"])
def test_strict_validation_rejects_a_dense_grid_on_too_few_rows(minimal_profile: dict[str, Any], extremes: str) -> None:
    minimal_profile["privacy"] = {"min_value_count": 10, "extremes": extremes}
    minimal_profile["tables"][0]["row_count"] = 60
    quantiles = dense_quantiles(100, ends=extremes == "exact")
    minimal_profile["tables"][0]["columns"].append(numeric_column(quantiles=quantiles))

    load_profile(copy.deepcopy(minimal_profile))
    with pytest.raises(ValidationError, match="quantile intervals cover fewer than 10 rows"):
        load_profile(minimal_profile, strict=True)


@pytest.mark.parametrize(
    ("quantiles", "ok"),
    [
        ([{"q": 0.17, "value": 1.0}, {"q": 0.83, "value": 9.0}], True),
        ([{"q": 0.16, "value": 1.0}, {"q": 0.83, "value": 9.0}], False),
        ([{"q": 0.17, "value": 1.0}, {"q": 0.84, "value": 9.0}], False),
        ([{"q": 0.17, "value": 1.0}, {"q": 0.33, "value": 5.0}, {"q": 0.83, "value": 9.0}], False),
    ],
)
def test_strict_quantile_intervals_include_the_implicit_ends(
    minimal_profile: dict[str, Any], quantiles: list[dict[str, Any]], ok: bool
) -> None:
    minimal_profile["privacy"] = {"min_value_count": 10, "extremes": "suppressed"}
    minimal_profile["tables"][0]["row_count"] = 60
    minimal_profile["tables"][0]["columns"].append(numeric_column(quantiles=quantiles))
    if ok:
        load_profile(minimal_profile, strict=True)
    else:
        with pytest.raises(ValidationError, match="quantile intervals cover fewer than 10 rows"):
            load_profile(minimal_profile, strict=True)


@pytest.mark.parametrize(
    "positions",
    [[0.0, 0.5, 0.5, 1.0], [0.0, 0.25, 0.75, 0.5, 1.0], [0.0, 0.0, 0.5, 1.0], [0.5, 1.0, 1.0]],
)
def test_strict_quantile_positions_must_be_strictly_increasing(
    minimal_profile: dict[str, Any], positions: list[float]
) -> None:
    minimal_profile["privacy"] = {"min_value_count": 10}
    minimal_profile["tables"][0]["row_count"] = 1000
    quantiles = [{"q": q, "value": float(i)} for i, q in enumerate(positions)]
    minimal_profile["tables"][0]["columns"].append(numeric_column(quantiles=quantiles))

    load_profile(copy.deepcopy(minimal_profile))
    with pytest.raises(ValidationError, match="quantile positions must be strictly increasing"):
        load_profile(minimal_profile, strict=True)


def test_strict_quantile_intervals_tolerate_float_rounding(minimal_profile: dict[str, Any]) -> None:
    minimal_profile["privacy"] = {"min_value_count": 10}
    minimal_profile["tables"][0]["row_count"] = 200
    quantiles = [{"q": i / 100, "value": float(i)} for i in range(0, 101, 5)]
    minimal_profile["tables"][0]["columns"].append(numeric_column(quantiles=quantiles))

    load_profile(minimal_profile, strict=True)


@pytest.mark.parametrize(("coverage", "ok"), [(0.02, True), (0.018, False)])
def test_patterns_must_cover_k_rows(minimal_profile: dict[str, Any], coverage: float, ok: bool) -> None:
    patterns = {"patterns": [{"regex": "[a-z]+", "coverage": 0.9}, {"regex": "ACME-[0-9]{4}", "coverage": coverage}]}
    profile = profile_with(minimal_profile, string=patterns)
    if ok:
        load_profile(profile)
    else:
        with pytest.raises(ValidationError, match="ACME"):
            load_profile(profile)


@pytest.mark.parametrize(("privacy", "ok"), [(None, False), ({"allow_expression_constraints": True}, True)])
def test_expression_constraints_need_explicit_permission(
    minimal_profile: dict[str, Any], privacy: dict[str, Any] | None, ok: bool
) -> None:
    profile = profile_with(minimal_profile, privacy)
    expression = {"kind": "expression", "expression": "s <> 'secret'", "satisfied_fraction": 1.0}
    profile["tables"][0]["check_constraints"] = [expression]
    if ok:
        load_profile(profile)
    else:
        with pytest.raises(ValidationError, match="expression"):
            load_profile(profile)


@pytest.mark.parametrize(
    ("regex", "generalized"),
    [
        (r"[a-z]{4,8}@example\.com", True),
        (r"[a-z]{4}\.[a-z]{4}\d{2}@mail-1\.test", True),
        (r"[a-z]{4}@[a-z]{7}\.[a-z]{3}", True),
        (r"user[a-z]{4}@example\.com", False),
        (r"[a-z]{4}@example\.com[a-z]", False),
        (r"[a-z]{4}example\.com", False),
    ],
)
def test_sensitive_patterns_may_end_in_one_literal_email_domain(regex: str, generalized: bool) -> None:
    assert _is_generalized_pattern(regex) is generalized
