"""Tests for default categorical structure: Cramér's V pairs and wide categorical levels."""

from collections.abc import Sequence
from datetime import datetime, timezone
from fractions import Fraction
from types import SimpleNamespace
from typing import cast

import pytest
from pyspark.sql import DataFrame, SparkSession

from dbldatagen_profiler.engines.spark import engine as spark_engine
from dbldatagen_profiler.engines.spark import profile_dataframe, profile_tables
from dbldatagen_profiler.features import FEATURE_GROUPS
from dbldatagen_profiler.model import (
    ColumnProfile,
    DependenceMethod,
    DistinctCount,
    KeyCandidate,
    LogicalType,
    PrivacyPolicy,
    Profile,
    Relationship,
    Sensitivity,
    StringStats,
    TableProfile,
    ValueFrequency,
)
from dbldatagen_profiler.pii import PiiAction, PiiPolicy, PiiRule


pytestmark = [pytest.mark.spark, pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")]

IDENTIFIERS = "identifier_statistics"


def _json(profile: Profile) -> str:
    return profile.model_copy(update={"created_at": datetime(2000, 1, 1, tzinfo=timezone.utc)}).model_dump_json()


def _without_repetition(profile: Profile) -> str:
    data = profile.model_dump(mode="json")
    for table in data["tables"]:
        for column in table["columns"]:
            column["repetition"] = None
    return _json(Profile.model_validate(data))


def test_categorical_structure_and_identifier_statistics_are_independent(spark: SparkSession) -> None:
    rows = [(*row, f"t{position % 150}") for position, row in enumerate(_dependent_frame(spark).collect())]
    frame = spark.createDataFrame(rows, "tier string, channel string, flavor string, shade string, token string")

    baseline = profile_dataframe("t", frame)
    identifiers = profile_dataframe("t", frame, features=[IDENTIFIERS])

    assert baseline.tables[0].dependencies
    assert _without_repetition(identifiers) == _json(baseline)
    assert identifiers.tables[0].dependencies == baseline.tables[0].dependencies
    assert _json(identifiers) != _json(baseline)
    assert identifiers.tables[0].columns[-1].repetition is not None


def _emitted(columns: Sequence[ColumnProfile]) -> list[str]:
    return [column.name for column in columns if column.string is not None and column.string.top_values is not None]


def _cramers(frame: DataFrame, **kwargs: object) -> dict[tuple[str, str], float]:
    table = profile_dataframe("t", frame, **kwargs).tables[0]  # type: ignore[arg-type]
    return {
        dependency.columns: dependency.value
        for dependency in table.dependencies or []
        if dependency.method == DependenceMethod.CRAMERS_V
    }


def _dependent_frame(spark: SparkSession) -> DataFrame:
    """Two dependent 3-level columns where every cell holds at least 20 rows, plus an independent pair."""
    cells = [(left, right, 100 if "abc".index(left) == "xyz".index(right) else 20) for left in "abc" for right in "xyz"]
    rows = [
        (left, right, ("p", "q")[index % 2], ("u", "v")[(index // 2) % 2])
        for left, right, count in cells
        for index in range(count)
    ]
    return spark.createDataFrame(rows, "tier string, channel string, flavor string, shade string")


def _wide_binary_frame(spark: SparkSession) -> DataFrame:
    schema = ", ".join(f"c{index} string" for index in range(20))
    rows = [tuple(f"value-{(row // (2 ** (index % 10))) & 1}" for index in range(20)) for row in range(1024)]
    return spark.createDataFrame(rows, schema)


def test_categorical_structure_is_default_and_independent_of_feature_flags(spark: SparkSession) -> None:
    struct = ", ".join(f"'c{index}', CAST(PMOD(HASH(id, {index}), 2) AS STRING)" for index in range(17))
    frames = [
        _dependent_frame(spark),
        _wide_binary_frame(spark),
        spark.range(2_000).selectExpr(f"named_struct({struct}) AS record"),
    ]
    for frame in frames:
        baseline = _json(profile_dataframe("t", frame))
        assert _json(profile_dataframe("t", frame, features=[])) == baseline
        for group in sorted(FEATURE_GROUPS - {"string_fidelity"}):
            assert _json(profile_dataframe("t", frame, features=[group])) == baseline

    assert _emitted(profile_dataframe("t", frames[1]).tables[0].columns)
    assert _cramers(frames[0])
    string_profile = profile_dataframe("t", frames[0], features=["string_fidelity"])
    default_profile = profile_dataframe("t", frames[0])
    assert string_profile.tables[0].dependencies == default_profile.tables[0].dependencies
    assert [column.string.top_values for column in string_profile.tables[0].columns if column.string] == [
        column.string.top_values for column in default_profile.tables[0].columns if column.string
    ]


def test_emits_k_safe_cramers_v_for_a_dependent_full_support_pair(spark: SparkSession) -> None:
    profile = profile_dataframe("t", _dependent_frame(spark))
    dependency = next(
        item for item in profile.tables[0].dependencies or [] if item.method == DependenceMethod.CRAMERS_V
    )
    actual = {dependency.columns: dependency.value}

    assert list(actual) == [("tier", "channel")]
    assert actual[("tier", "channel")] == pytest.approx(0.5, abs=0.1)
    assert [(cell.left_value, cell.right_value, cell.count) for cell in dependency.pair_cells or []] == [
        (left, right, 100 if "abc".index(left) == "xyz".index(right) else 20) for left in "abc" for right in "xyz"
    ]
    assert dependency.pair_residual_count == 0
    assert _cramers(_dependent_frame(spark)) == actual


@pytest.mark.parametrize(
    "counts,row_count",
    [
        ({("a", "x"): 10, ("a", "y"): 1, ("b", "y"): 10}, 21),
        ({("a", "x"): 10, ("b", "y"): 10, ("tail", "tail"): 1}, 21),
        ({("a", "x"): 10, ("a", "tail"): 1, ("b", "y"): 10, ("tail", "tail"): 10}, 31),
        ({("a", "x"): 20, ("b", "y"): 20, (None, "x"): 1}, 41),
    ],
)
def test_pair_cells_fail_closed_under_frozen_guard_rules(
    counts: dict[tuple[str | None, str | None], int], row_count: int
) -> None:
    assert spark_engine._safe_pair_cells(counts, _column(["a", "b"]), _column(["x", "y"]), row_count, 10) is None


def test_pair_cells_only_name_published_values_and_keep_k_safe_residuals() -> None:
    counts: dict[tuple[str | None, str | None], int] = {
        ("a", "x"): 20,
        ("b", "y"): 20,
        ("tail", "tail"): 10,
    }

    result = spark_engine._safe_pair_cells(counts, _column(["a", "b"]), _column(["x", "y"]), 50, 10)

    assert result is not None
    cells, residual = result
    assert [(cell.left_value, cell.right_value, cell.count) for cell in cells] == [("a", "x", 20), ("b", "y", 20)]
    assert residual == 10


def test_pair_cell_privacy_failure_keeps_the_cramers_v_dependency() -> None:
    counts: dict[tuple[str | None, str | None], int] = {
        ("a", "x"): 500,
        ("b", "y"): 500,
        ("tail", "tail"): 1,
    }

    dependencies = spark_engine._cramers_dependencies(
        [("left", "right")],
        [counts],
        [
            cast(ColumnProfile, SimpleNamespace(name="left", **vars(_column(["a", "b"])))),
            cast(ColumnProfile, SimpleNamespace(name="right", **vars(_column(["x", "y"])))),
        ],
        1_001,
        10,
    )

    assert len(dependencies) == 1
    assert dependencies[0].value == pytest.approx(1.0)
    assert dependencies[0].pair_cells is None
    assert dependencies[0].pair_residual_count is None


def test_cramers_v_is_emitted_for_exact_dependencies_but_withheld_for_rare_real_cells(spark: SparkSession) -> None:
    countries = ["US", "CA", "MX", "FR", "DE", "JP"]
    regions = {"US": "NA", "CA": "NA", "MX": "NA", "FR": "EU", "DE": "EU", "JP": "APAC"}
    exact = spark.createDataFrame(
        [(countries[index % 6], regions[countries[index % 6]]) for index in range(600)], "country string, area string"
    )
    rare = spark.createDataFrame(
        [(left, left.upper()) for left in "ab" for _ in range(200)] + [("a", "B")] * 3 + [("b", "A")] * 3,
        "letter string, upper string",
    )

    actual = _cramers(exact)

    assert list(actual) == [("country", "area")]
    assert actual[("country", "area")] == pytest.approx(1.0, abs=0.01)
    assert _cramers(rare) == {}


def test_cramers_v_needs_emitted_values_and_respects_max_top_values(spark: SparkSession) -> None:
    frame = _dependent_frame(spark)

    assert _cramers(frame, detect_pii=False) == {}
    assert _cramers(frame, max_top_values=2) == {}


@pytest.mark.parametrize("action", [PiiAction.SUBSTITUTE, PiiAction.KEEP])
def test_cramers_v_skips_policy_named_columns(spark: SparkSession, action: PiiAction) -> None:
    policy = PiiPolicy(columns={"t.tier": PiiRule(action=action)})

    assert _cramers(_dependent_frame(spark), pii_policy=policy) == {}


def test_cramers_v_matches_bias_corrected_reference() -> None:
    assert spark_engine._cramers_v({("a", "x"): 50, ("b", "y"): 50}) == pytest.approx(1.0)
    assert spark_engine._cramers_v({("a", "x"): 25, ("a", "y"): 25, ("b", "x"): 25, ("b", "y"): 25}) == 0.0
    assert spark_engine._cramers_v({("a", "x"): 50}) is None
    cells = {("a", "x"): 30, ("a", "y"): 10, ("b", "x"): 10, ("b", "y"): 30}
    phi2 = 80 * 0.25 / 80 - 1 / 79
    assert spark_engine._cramers_v(cells) == pytest.approx((phi2 / (2 - 1 / 79 - 1)) ** 0.5)


def _column(values: list[str]) -> ColumnProfile:
    top_values = [SimpleNamespace(value=value) for value in values]
    return cast(ColumnProfile, SimpleNamespace(boolean=None, string=SimpleNamespace(top_values=top_values)))


def test_cramers_bound_adds_worst_case_coupling_to_each_real_below_k_cell() -> None:
    labels = [f"v{index}" for index in range(20)]
    cells: dict[tuple[str | None, str | None], int] = {(left, right): 25 for left in labels for right in labels}
    cells[("v0", "v0")] = 1
    rows = sum(cells.values())
    left, right = _column(labels), _column(labels)

    independent = spark_engine._cramers_sub_k_mass(cells, left, right, rows, 10, Fraction(0))
    coupled = spark_engine._cramers_sub_k_mass(cells, left, right, rows, 10, Fraction(1, 10))

    assert independent <= spark_engine._MAX_PAIRWISE_SUB_K_MASS < coupled
    assert coupled == independent + Fraction(1, 10) * Fraction(476, rows)


def test_cramers_bound_ignores_zero_count_cells() -> None:
    cells: dict[tuple[str | None, str | None], int] = {("a", "x"): 500, ("b", "y"): 500}
    present = {**cells, ("a", "y"): 0}
    singleton = {**cells, ("a", "y"): 1}
    columns = _column(["a", "b"]), _column(["x", "y"])

    assert spark_engine._cramers_sub_k_mass(cells, *columns, 1_000, 10, Fraction(1)) == 0
    assert spark_engine._cramers_sub_k_mass(present, *columns, 1_000, 10, Fraction(1)) == 0
    assert spark_engine._cramers_sub_k_mass(singleton, *columns, 1_001, 10, Fraction(1)) > (
        spark_engine._MAX_PAIRWISE_SUB_K_MASS
    )


def test_cramers_bound_treats_unemitted_values_as_residual() -> None:
    cells: dict[tuple[str | None, str | None], int] = {("a", "x"): 500, ("b", "y"): 500, ("tail", "x"): 20}
    rows = sum(cells.values())

    mass = spark_engine._cramers_sub_k_mass(cells, _column(["a", "b"]), _column(["x", "y"]), rows, 10, Fraction(0))

    assert mass == Fraction(20, rows) * Fraction(520, rows)


def test_cramers_pairs_exclude_keys_sensitive_columns_and_quasi_identifier_pairs(spark: SparkSession) -> None:
    frame = spark.createDataFrame(
        [(f"o{index % 3}", f"s{index % 4}", f"e{index % 5}", f"q{index % 6}", f"r{index % 7}") for index in range(60)],
        "order_id string, secret string, email string, zip string, city string",
    )
    values = {f"c{index}_distinct": distinct for index, distinct in enumerate((3, 4, 5, 6, 7))}
    semantics = {
        "secret": SimpleNamespace(sensitivity=Sensitivity.SECRET),
        "email": SimpleNamespace(sensitivity=Sensitivity.DIRECT_IDENTIFIER),
        "zip": SimpleNamespace(sensitivity=Sensitivity.QUASI_IDENTIFIER),
        "city": SimpleNamespace(sensitivity=Sensitivity.QUASI_IDENTIFIER),
    }

    assert spark_engine._cramers_pairs(frame, values, "t", semantics, None, [], 100) == []
    del semantics["city"]
    assert spark_engine._cramers_pairs(frame, values, "t", semantics, None, [], 100) == [("city", "zip")]
    assert spark_engine._cramers_pairs(frame, values, "t", semantics, None, [(["zip", "city"], 0.5, 2)], 100) == []
    assert spark_engine._cramers_pairs(frame, values, "t", semantics, None, [], 6) == []


def test_cramers_pairs_are_capped(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    names = [f"c{index}" for index in range(10)]
    frame = spark.createDataFrame(
        [tuple(f"v{(row // 2) % 3}" for _ in names) for row in range(120)], ", ".join(f"{n} string" for n in names)
    )
    monkeypatch.setattr(spark_engine, "_MAX_CRAMERS_PAIRS", 7)
    calls: list[int] = []
    pair_counts = spark_engine._pair_counts

    def recording(df: DataFrame, pairs: list[tuple[str, str]]) -> list[dict[tuple[str | None, str | None], int]]:
        calls.append(len(pairs))
        return pair_counts(df, pairs)

    monkeypatch.setattr(spark_engine, "_pair_counts", recording)

    assert _cramers(frame) == _cramers(frame)
    assert calls == [7, 7]


def test_wide_level_admits_independent_columns_and_rejects_duplicates(spark: SparkSession) -> None:
    columns = profile_dataframe("t", _wide_binary_frame(spark)).tables[0].columns

    assert _emitted(columns) == [f"c{index}" for index in range(10)]


def test_wide_top_level_and_struct_levels_admit_independent_columns(spark: SparkSession) -> None:
    expressions = [f"CAST(PMOD(HASH(id, {index}), {2 + index % 10}) AS STRING) AS c{index}" for index in range(30)]
    wide = spark.range(10_000).selectExpr(*expressions)
    struct = ", ".join(f"'c{index}', CAST(PMOD(HASH(id, {index}), 2) AS STRING)" for index in range(17))
    nested = spark.range(10_000).selectExpr(f"named_struct({struct}) AS record")

    assert len(_emitted(profile_dataframe("wide", wide).tables[0].columns)) == 30
    (record,) = profile_dataframe("t", nested).tables[0].columns
    assert record.children is not None and len(_emitted(record.children)) == 17


def test_wide_level_uses_max_top_values_cap(spark: SparkSession) -> None:
    expressions = [f"CAST(PMOD(HASH(id, {index}), 3) AS STRING) AS c{index}" for index in range(17)]
    frame = spark.range(10_000).selectExpr(*expressions)

    assert len(_emitted(profile_dataframe("t", frame).tables[0].columns)) == 17
    assert _emitted(profile_dataframe("t", frame, max_top_values=2).tables[0].columns) == []


def _wide_fixture(row_count: int) -> tuple[dict[str, list[tuple[str, int]]], dict[str, int]]:
    found: dict[str, list[tuple[str, int]]] = {}
    values = {"__row_count": row_count}
    for index in range(30):
        cardinality = 2 + index % 10
        quotient, remainder = divmod(row_count, cardinality)
        found[f"c{index}"] = [(f"value-{value}", quotient + (value < remainder)) for value in range(cardinality)]
        values[f"c{index}_non_null"] = row_count
    return found, values


def _independent_pair_counts(
    found: dict[str, list[tuple[str, int]]], row_count: int
) -> dict[tuple[str, str], dict[tuple[int, int], int]]:
    prefixes = list(found)
    return {
        (left, right): {
            (left_value, right_value): row_count // (len(found[left]) * len(found[right]))
            for left_value in range(len(found[left]))
            for right_value in range(len(found[right]))
        }
        for left_index, left in enumerate(prefixes)
        for right in prefixes[left_index + 1 :]
    }


def test_independent_wide_fixture_admits_all_30_columns_deterministically() -> None:
    found, values = _wide_fixture(10_000)
    pair_counts = _independent_pair_counts(found, 10_000)

    selected = spark_engine._select_linkage_safe_top_values(
        found, values, 10, level_string_columns=30, pair_counts=pair_counts
    )
    reversed_selected = spark_engine._select_linkage_safe_top_values(
        dict(reversed(found.items())), values, 10, level_string_columns=30, pair_counts=pair_counts
    )

    assert len(selected) == 30
    assert list(selected) == list(reversed_selected)


@pytest.mark.parametrize("rare_cells", [[(0, 1), (1, 0)], [(0, 0), (1, 1)]], ids=["near-duplicate", "anti-correlated"])
def test_pairwise_rule_rejects_sparse_binary_relationships(rare_cells: list[tuple[int, int]]) -> None:
    found = {f"c{index}": [("a", 5_000), ("b", 5_000)] for index in range(17)}
    values = {"__row_count": 10_000, **{f"c{index}_non_null": 10_000 for index in range(17)}}
    pair_counts = _independent_pair_counts(found, 10_000)
    pair_counts[("c0", "c1")] = {
        (left, right): (5 if (left, right) in rare_cells else 4_995) for left in range(2) for right in range(2)
    }

    selected = spark_engine._select_linkage_safe_top_values(
        found, values, 10, level_string_columns=17, pair_counts=pair_counts
    )

    assert "c0" in selected and "c1" not in selected


def test_pairwise_rule_rejects_candidates_coupled_to_an_exactly_sampled_partner() -> None:
    found = {f"c{index}": [("a", 5_000), ("b", 5_000)] for index in range(17)}
    values = {"__row_count": 10_000, **{f"c{index}_non_null": 10_000 for index in range(17)}}
    pair_counts: dict[tuple[str, str], dict[tuple[object, object], int]] = {
        **_independent_pair_counts(found, 10_000),  # type: ignore[dict-item]
        **{
            (f"c{index}", "c17"): {(0, "1"): 2_500, (0, "2"): 2_500, (1, "1"): 2_500, (1, "2"): 2_500}
            for index in range(17)
        },
    }
    pair_counts[("c0", "c17")] = {(0, "1"): 5_000, (1, "2"): 5_000}

    selected = spark_engine._select_linkage_safe_top_values(
        found,
        values,
        10,
        level_string_columns=17,
        pair_counts=pair_counts,
        partners={f"c{index}": ["c17"] for index in range(17)},
    )

    assert list(selected) == [f"c{index}" for index in range(1, 17)]


def test_pairwise_rule_treats_residual_cells_as_below_k() -> None:
    found = {f"c{index}": [("a", 45), ("b", 45)] for index in range(17)}
    values = {"__row_count": 100, **{f"c{index}_non_null": 100 for index in range(17)}}
    pair_counts = _independent_pair_counts(found, 100)
    for counts in pair_counts.values():
        counts.update({(2, 0): 20, (0, 2): 20, (2, 2): 20})

    selected = spark_engine._select_linkage_safe_top_values(
        found, values, 10, level_string_columns=17, pair_counts=pair_counts
    )

    assert list(selected) == ["c0"]


@pytest.mark.parametrize(("rare_count", "expected"), [(49, True), (51, False)], ids=["under", "over"])
def test_pairwise_admission_boundary_around_half_percent(rare_count: int, expected: bool) -> None:
    found = {"c0": [("rare", rare_count), ("common", 10_000 - rare_count)]}
    found.update({f"c{index}": [("only", 10_000)] for index in range(1, 17)})
    values = {"__row_count": 10_000, **{f"c{index}_non_null": 10_000 for index in range(17)}}
    pair_counts = _independent_pair_counts(found, 10_000)
    for index in range(1, 17):
        pair_counts[("c0", f"c{index}")] = {(0, 0): 0, (1, 0): 10_000 - rare_count}

    selected = spark_engine._select_linkage_safe_top_values(
        found, values, 10, level_string_columns=17, pair_counts=pair_counts
    )

    assert ("c0" in selected) is expected


def test_more_than_50_columns_use_product_budget_fallback() -> None:
    found = {f"c{index}": [("a", 5_000), ("b", 5_000)] for index in range(51)}
    values = {"__row_count": 10_000, **{f"c{index}_non_null": 10_000 for index in range(51)}}

    selected = spark_engine._select_linkage_safe_top_values(found, values, 10, level_string_columns=51)

    assert list(selected) == [f"c{index}" for index in range(9)]


@pytest.mark.parametrize(("covered", "expected"), [(90, True), (89, False)])
def test_top_value_coverage_uses_exact_90_percent_boundary(covered: int, expected: bool) -> None:
    assert spark_engine._meets_top_value_coverage([("common", covered)], 100) is expected


@pytest.mark.parametrize("chunk", [1, 2, 300])
def test_pair_count_collection_streams_candidate_and_partner_pairs(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch, chunk: int
) -> None:
    frame = spark.range(100).selectExpr(
        "CAST(id % 2 AS STRING) AS c0",
        "CAST((id DIV 2) % 2 AS STRING) AS c1",
        "CAST((id DIV 4) % 2 AS STRING) AS c2",
        "CAST(id % 3 AS INT) AS c3",
    )
    found = {f"c{index}": [("0", 50), ("1", 50)] for index in range(3)}
    values = {"__row_count": 100, **{f"c{index}_non_null": 100 for index in range(3)}}
    monkeypatch.setattr(spark_engine, "_PAIR_COUNT_PAIRS_PER_CHUNK", chunk)

    counts = spark_engine._collect_string_pair_counts(
        frame,
        [(f"c{index}", frame[f"c{index}"]) for index in range(3)],
        found,
        values,
        {"c3": frame["c3"]},
        {"c0": ["c3"]},
    )

    assert list(counts) == [("c0", "c1"), ("c0", "c2"), ("c1", "c2"), ("c0", "c3")]
    assert all(sum(pair.values()) == 100 for pair in counts.values())
    assert set(counts[("c0", "c1")]) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert set(counts[("c0", "c3")]) == {(left, right) for left in range(2) for right in ("0", "1", "2")}
    assert not frame.is_cached


def test_unproven_partners_skips_only_pairs_their_marginals_prove_safe() -> None:
    found = {"c0": [("a", 5_000), ("b", 4_990)]}
    values = {"__row_count": 10_000, "c0_non_null": 9_990, "c1_non_null": 10_000, "c2_non_null": 10_000}
    marginals = {"c1": [(0, 9_995), (1, 5)], "c2": [(0, 5_000), (1, 5_000)], "c3": None}

    unproven = spark_engine._unproven_partners("c0", found, values, marginals, 10)

    assert unproven == ["c2", "c3"]


def test_candidates_with_too_many_unproven_partners_are_not_admitted(spark: SparkSession) -> None:
    strings = [f"CAST(PMOD(HASH(id, {index}), 2) AS STRING) AS s{index}" for index in range(17)]
    flags = [f"PMOD(HASH(id, {100 + index}), 2) = 0 AS f{index}" for index in range(17)]

    capped = spark.range(10_000).selectExpr(*strings, *flags[:16])
    over = spark.range(10_000).selectExpr(*strings, *flags)

    assert len(_emitted(profile_dataframe("t", capped).tables[0].columns)) == 17
    assert _emitted(profile_dataframe("t", over).tables[0].columns) == []


_COUNTRIES = ("France", "Germany", "Italy", "Japan", "Spain")


def _country_fk_tables(spark: SparkSession) -> dict[str, DataFrame]:
    """Low-card country dimension + child FK, plus a free-text comment and a non-key categorical."""
    return {
        "countries": spark.createDataFrame([(country,) for country in _COUNTRIES], "country string"),
        "employees": spark.createDataFrame(
            [(index, _COUNTRIES[index % 5], ("owner", "cleaner")[index % 2]) for index in range(100)],
            "employee_id long, country string, role string",
        ),
        "reviews": spark.createDataFrame(
            [(index, ("great", "ok", "bad", "meh", "wow")[index % 5]) for index in range(100)],
            "review_id long, comment string",
        ),
    }


def test_default_keeps_k_safe_top_values_on_foreign_key_categoricals(spark: SparkSession) -> None:
    tables = _country_fk_tables(spark)
    privacy = PrivacyPolicy(min_value_count=10)

    profile = profile_tables(tables, privacy=privacy)
    columns = {table.name: {column.name: column for column in table.columns} for table in profile.tables}

    assert any(
        relationship.child_table == "employees" and relationship.child_columns == ["country"]
        for relationship in profile.relationships or []
    )
    assert columns["employees"]["country"].string is not None
    assert [item.value for item in columns["employees"]["country"].string.top_values or []] == list(_COUNTRIES)
    assert all(item.frequency == pytest.approx(0.2) for item in columns["employees"]["country"].string.top_values or [])
    # Non-key categoricals retain their published values.
    assert columns["employees"]["role"].string is not None
    assert [item.value for item in columns["employees"]["role"].string.top_values or []] == ["cleaner", "owner"]


def test_suppressed_foreign_key_keeps_cramers_v_without_pair_cells(spark: SparkSession) -> None:
    countries = ("France", "Germany", "Italy", "Japan", "Spain")
    regions = dict(zip(countries, ("West", "West", "South", "East", "South"), strict=True))
    tables = {
        "countries": spark.createDataFrame([(country,) for country in countries], "ship_country_code string"),
        "shipments": spark.createDataFrame(
            [(index, countries[index % 5], regions[countries[index % 5]]) for index in range(100)],
            "shipment_id long, ship_country_code string, ship_region string",
        ),
    }

    profile = profile_tables(tables, privacy=PrivacyPolicy(min_value_count=10))
    shipments = next(table for table in profile.tables if table.name == "shipments")
    columns = {column.name: column for column in shipments.columns}
    dependency = next(
        item for item in shipments.dependencies or [] if set(item.columns) == {"ship_country_code", "ship_region"}
    )

    assert columns["ship_country_code"].string is not None
    assert columns["ship_country_code"].string.top_values is None
    assert dependency.method == DependenceMethod.CRAMERS_V
    assert dependency.pair_cells is None
    assert dependency.pair_residual_count is None
    Profile.model_validate(profile.model_dump(), context={"strict": True})


def test_default_still_withholds_free_text_and_direct_identifier_literals(spark: SparkSession) -> None:
    tables = _country_fk_tables(spark)
    tables["employees"] = spark.createDataFrame(
        [
            (index, _COUNTRIES[index % 5], f"user{index % 5}@example.com", ("great", "ok", "bad")[index % 3])
            for index in range(100)
        ],
        "employee_id long, country string, email string, notes string",
    )

    profile = profile_tables(tables, privacy=PrivacyPolicy(min_value_count=10))
    columns = {
        column.name: column for column in next(table for table in profile.tables if table.name == "employees").columns
    }
    reviews = {
        column.name: column for column in next(table for table in profile.tables if table.name == "reviews").columns
    }

    assert columns["country"].string is not None and columns["country"].string.top_values is not None
    assert columns["email"].semantic is not None
    assert columns["email"].semantic.sensitivity == Sensitivity.DIRECT_IDENTIFIER
    assert columns["email"].string is not None and columns["email"].string.top_values is None
    assert columns["notes"].semantic is not None
    assert columns["notes"].semantic.sensitivity == Sensitivity.FREE_TEXT
    assert columns["notes"].string is not None and columns["notes"].string.top_values is None
    assert reviews["comment"].semantic is not None
    assert reviews["comment"].semantic.sensitivity == Sensitivity.FREE_TEXT
    assert reviews["comment"].string is not None and reviews["comment"].string.top_values is None


def test_default_key_fk_top_values_are_independent_of_remaining_flags(spark: SparkSession) -> None:
    tables = _country_fk_tables(spark)
    privacy = PrivacyPolicy(min_value_count=10)

    default_profile = profile_tables(tables, privacy=privacy)
    baseline = _json(default_profile)
    string_profile = profile_tables(tables, privacy=privacy, features=["string_fidelity"])
    assert [table.dependencies for table in string_profile.tables] == [
        table.dependencies for table in default_profile.tables
    ]
    assert [
        column.string.top_values for table in string_profile.tables for column in table.columns if column.string
    ] == [column.string.top_values for table in default_profile.tables for column in table.columns if column.string]
    assert _json(profile_tables(tables, privacy=privacy, features=[])) == baseline
    for group in sorted(FEATURE_GROUPS - {"string_fidelity"}):
        flagged = profile_tables(tables, privacy=privacy, features=[group])
        if group == "text_composition":
            # This fixture includes reviews.comment; only its new additive statistics may differ.
            assert flagged.tables[-1].columns[-1].string is not None
            assert flagged.tables[-1].columns[-1].string.composition is not None
            flagged.spec_version = default_profile.spec_version
            for table in flagged.tables:
                for column in table.columns:
                    if column.string:
                        column.string.composition = None
        assert _json(flagged) == baseline


def test_default_suppresses_identifier_like_foreign_keys_even_when_k_safe(spark: SparkSession) -> None:
    """Id-named, short alphanumeric, UUID, and numeric-string FKs stay suppressed when k-safe."""
    privacy = PrivacyPolicy(min_value_count=10)
    customer_ids = [f"CUST-{index}" for index in range(5)]
    customer_codes = [f"C{1000 + index}" for index in range(5)]
    region_codes = [f"00000000-0000-4000-8000-00000000000{index}" for index in range(5)]
    widget_codes = [f"{10000000 + index}" for index in range(5)]
    tables = {
        "customers": spark.createDataFrame([(customer_id,) for customer_id in customer_ids], "customer_id string"),
        "orders": spark.createDataFrame(
            [(index, customer_ids[index % 5]) for index in range(100)],
            "order_id long, customer_id string",
        ),
        # Neither side is id/key-like, but short alphanumeric values are not categorical-shaped.
        "clients": spark.createDataFrame([(code,) for code in customer_codes], "customer_code string"),
        "tickets": spark.createDataFrame(
            [(index, customer_codes[index % 5]) for index in range(100)],
            "ticket_id long, customer_code string",
        ),
        "regions": spark.createDataFrame([(region_code,) for region_code in region_codes], "region_code string"),
        "shipments": spark.createDataFrame(
            [(index, region_codes[index % 5]) for index in range(100)],
            "shipment_id long, region_code string",
        ),
        "widgets": spark.createDataFrame([(widget_code,) for widget_code in widget_codes], "widget_code string"),
        "lines": spark.createDataFrame(
            [(index, widget_codes[index % 5]) for index in range(100)],
            "line_id long, widget_code string",
        ),
    }

    profile = profile_tables(tables, privacy=privacy)
    by_table = {table.name: {column.name: column for column in table.columns} for table in profile.tables}
    relationships = profile.relationships or []

    assert any(
        relationship.child_table == "orders" and relationship.child_columns == ["customer_id"]
        for relationship in relationships
    )
    assert any(
        relationship.child_table == "tickets" and relationship.child_columns == ["customer_code"]
        for relationship in relationships
    )
    assert any(
        relationship.child_table == "shipments" and relationship.child_columns == ["region_code"]
        for relationship in relationships
    )
    assert any(
        relationship.child_table == "lines" and relationship.child_columns == ["widget_code"]
        for relationship in relationships
    )

    assert by_table["orders"]["customer_id"].string is not None
    assert by_table["orders"]["customer_id"].string.top_values is None
    assert by_table["tickets"]["customer_code"].string is not None
    assert by_table["tickets"]["customer_code"].string.top_values is None
    assert by_table["shipments"]["region_code"].string is not None
    assert by_table["shipments"]["region_code"].string.top_values is None
    assert by_table["lines"]["widget_code"].string is not None
    assert by_table["lines"]["widget_code"].string.top_values is None


def test_keep_categorical_fk_requires_non_key_like_parent_name() -> None:
    """FK child `customer` → parent `customer_id` stays suppressed even when values look categorical."""
    labels = ["Alpha", "Bravo", "Charlie", "Delta", "Echo"]
    child = ColumnProfile(
        name="customer",
        logical_type=LogicalType.STRING,
        source_type="string",
        nullable=True,
        null_fraction=0.0,
        distinct_count=DistinctCount(value=5, exact=True),
        string=StringStats(top_values=[ValueFrequency(value=label, frequency=0.2) for label in labels]),
    )
    parent = ColumnProfile(
        name="customer_id",
        logical_type=LogicalType.STRING,
        source_type="string",
        nullable=False,
        null_fraction=0.0,
        distinct_count=DistinctCount(value=5, exact=True),
    )
    tables_by_name = {
        "customers": TableProfile(name="customers", row_count=5, columns=[parent]),
        "orders": TableProfile(name="orders", row_count=100, columns=[child]),
    }

    assert not spark_engine._keep_categorical_fk_top_values(
        "orders",
        child,
        discovered_keys={"customers": {"customer_id"}, "orders": set()},
        fk_parents={("orders", "customer"): ("customers", "customer_id")},
        tables_by_name=tables_by_name,
        max_top_values=100,
    )


def _all_letter_fk_keep(child_name: str, parent_name: str, labels: Sequence[str]) -> bool:
    """Unit helper: would default profiling keep all-letter top values for this FK pair?"""
    child = ColumnProfile(
        name=child_name,
        logical_type=LogicalType.STRING,
        source_type="string",
        nullable=True,
        null_fraction=0.0,
        distinct_count=DistinctCount(value=len(labels), exact=True),
        string=StringStats(top_values=[ValueFrequency(value=label, frequency=1 / len(labels)) for label in labels]),
    )
    parent = ColumnProfile(
        name=parent_name,
        logical_type=LogicalType.STRING,
        source_type="string",
        nullable=False,
        null_fraction=0.0,
        distinct_count=DistinctCount(value=len(labels), exact=True),
    )
    return spark_engine._keep_categorical_fk_top_values(
        "child",
        child,
        discovered_keys={"parent": {parent_name}, "child": set()},
        fk_parents={("child", child_name): ("parent", parent_name)},
        tables_by_name={
            "parent": TableProfile(name="parent", row_count=len(labels), columns=[parent]),
            "child": TableProfile(name="child", row_count=100, columns=[child]),
        },
        max_top_values=100,
    )


@pytest.mark.parametrize(
    "column",
    ["username", "handle", "owner", "customer", "user_type", "customer_status", "owner_country"],
)
def test_keep_categorical_fk_suppresses_non_allowlisted_all_letter_names(column: str) -> None:
    """All-letter labels stay suppressed when the whole FK name is outside the lookup allowlist."""
    assert not _all_letter_fk_keep(column, column, ["Alice", "Bob", "Carol", "Dave", "Eve"])


def test_keep_categorical_fk_allows_allowlisted_lookup_names() -> None:
    """Whole-name allowlisted parent/child concepts still qualify when values are categorical-shaped."""
    assert _all_letter_fk_keep("country", "country", list(_COUNTRIES))
    assert spark_engine._categorical_lookup_name("country")
    assert spark_engine._categorical_lookup_name("status")
    assert spark_engine._categorical_lookup_name("Country")
    assert not spark_engine._categorical_lookup_name("user_type")
    assert not spark_engine._categorical_lookup_name("customer_status")
    assert not spark_engine._categorical_lookup_name("owner_country")
    assert not spark_engine._categorical_lookup_name("home_country")
    assert not spark_engine._categorical_lookup_name("order_status")
    assert not spark_engine._categorical_lookup_name("username")
    assert not spark_engine._categorical_lookup_name("customer")


@pytest.mark.parametrize(
    "column",
    ["username", "handle", "owner", "customer", "user_type", "customer_status", "owner_country"],
)
def test_suppress_key_literals_clears_non_allowlisted_all_letter_fks(column: str) -> None:
    """Discovered FKs with non-exact allowlist names stay cleared even with all-letter values."""
    labels = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    top_values = [ValueFrequency(value=label, frequency=0.2) for label in labels]
    parent = TableProfile(
        name="parent",
        row_count=5,
        columns=[
            ColumnProfile(
                name=column,
                logical_type=LogicalType.STRING,
                source_type="string",
                nullable=False,
                null_fraction=0.0,
                distinct_count=DistinctCount(value=5, exact=True),
                string=StringStats(top_values=top_values),
            )
        ],
        primary_key=KeyCandidate(columns=[column], confidence=1.0),
    )
    child = TableProfile(
        name="child",
        row_count=100,
        columns=[
            ColumnProfile(
                name="row_id",
                logical_type=LogicalType.INT64,
                source_type="long",
                nullable=False,
                null_fraction=0.0,
                distinct_count=DistinctCount(value=100, exact=True),
            ),
            ColumnProfile(
                name=column,
                logical_type=LogicalType.STRING,
                source_type="string",
                nullable=True,
                null_fraction=0.0,
                distinct_count=DistinctCount(value=5, exact=True),
                string=StringStats(top_values=top_values),
            ),
        ],
        primary_key=KeyCandidate(columns=["row_id"], confidence=1.0),
    )
    relationships = [
        Relationship(
            child_table="child",
            child_columns=[column],
            parent_table="parent",
            parent_columns=[column],
            coverage=1.0,
            confidence=1.0,
        )
    ]

    suppressed = spark_engine._suppress_key_literals([parent, child], relationships)
    by_table = {table.name: {item.name: item for item in table.columns} for table in suppressed}
    child_string = by_table["child"][column].string
    parent_string = by_table["parent"][column].string
    assert child_string is not None and child_string.top_values is None
    assert parent_string is not None and parent_string.top_values is None
