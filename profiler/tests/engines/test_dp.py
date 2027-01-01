"""Differential-privacy mode of the batch engine (`privacy.mode = "dp"`, rsi-0031)."""

from __future__ import annotations

import json
import math
import random
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.model import (
    BASE_SPEC_VERSION,
    SPEC_VERSION,
    PrivacyPolicy,
    Profile,
    UnitColumn,
    ValueTreatment,
    dump_profile,
    load_profile,
)
from dbldatagen_profiler.model.profile import _is_generalized_pattern


pytestmark = [pytest.mark.spark, pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")]

# Profile of `_tables` written by the base revision 90f7162 (before dp mode existed), with the since-graduated
# `numeric_fidelity` and `identifier_statistics` groups on, as they now are by default:
#   PYTHONPATH=<90f7162 checkout>/profiler/src python profiler/tests/engines/test_dp.py <output path>
BASE_PROFILE = Path(__file__).parent / "fixtures" / "dp_mode_off_base_90f7162.json"
_FIXED = datetime(2000, 1, 1, tzinfo=timezone.utc)
_KEY = b"dp-test-key".ljust(32, b"!")
_SEGMENTS = ["alpha", "beta", "gamma", "delta"]


def _tables(spark: SparkSession, customers: int = 600, orders: int = 1500) -> dict[str, DataFrame]:
    rng = random.Random(7)
    customer_rows = [
        (
            index,
            rng.choice(_SEGMENTS),
            f"user{index}@{rng.choice(['example.com', 'mail.org'])}",
            rng.randint(18, 90),
            Decimal(f"{rng.uniform(0, 1000):.2f}"),
            date(2020, 1, 1) + timedelta(days=rng.randint(0, 900)),
            rng.random() < 0.3,
        )
        for index in range(customers)
    ]
    order_rows = [
        (
            index,
            rng.randrange(customers),
            rng.expovariate(0.01),
            datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=rng.randint(0, 10**7)),
            rng.choice(["new", "paid", "shipped"]) if rng.random() > 0.05 else None,
        )
        for index in range(orders)
    ]
    customer_frame = spark.createDataFrame(
        customer_rows,
        "customer_id long, segment string, email string, age int, balance decimal(10,2), signup date, vip boolean",
    )
    order_frame = spark.createDataFrame(
        order_rows, "order_id long, customer_id long, amount double, ts timestamp, status string"
    ).withColumn("shipped_ts", F.col("ts") + F.expr("INTERVAL 2 DAYS"))
    return {"customers": customer_frame, "orders": order_frame}


def _dp(epsilon: float, **fields: object) -> PrivacyPolicy:
    return PrivacyPolicy(mode="dp", epsilon=epsilon, delta=1e-6, **fields)


def _without_runtime(text: str) -> str:
    """Profile JSON with the runtime metadata (engine version, creation time) replaced by fixed values."""
    data = json.loads(text)
    data["engine"] = {"name": data["engine"]["name"], "version": "<runtime>"}
    data["created_at"] = "<runtime>"
    return json.dumps(data, indent=2)


def _column(profile: Profile, table: str, name: str) -> dict[str, Any]:
    found = next(item for item in profile.tables if item.name == table)
    return next(item for item in found.columns if item.name == name).model_dump(mode="json", exclude_none=True)


def test_mode_off_matches_the_base_revision_byte_for_byte(spark: SparkSession) -> None:
    base = _without_runtime(BASE_PROFILE.read_text())
    assert _without_runtime(dump_profile(profile_tables(_tables(spark)))) == base
    explicit = profile_tables(_tables(spark), privacy=PrivacyPolicy())
    assert _without_runtime(dump_profile(explicit)) == base
    assert explicit.spec_version == BASE_SPEC_VERSION


def test_dp_profile_records_accounting_and_validates_strictly(spark: SparkSession) -> None:
    from dbldatagen_profiler.engines.spark.dp import OMITTED  # noqa: PLC0415 - absent from the fixture's base revision

    profile = profile_tables(_tables(spark), privacy=_dp(4.0), dp_key=_KEY)
    text = dump_profile(profile)
    loaded = load_profile(text, strict=True)
    privacy = loaded.privacy
    accounting = privacy.accounting
    assert loaded.spec_version == SPEC_VERSION
    assert privacy.mode == "dp" and accounting is not None
    assert (accounting.epsilon, accounting.delta) == (4.0, 1e-6)
    assert accounting.realized.rho <= accounting.rho * (1 + 1e-9)
    assert accounting.realized.epsilon <= 4.0 * (1 + 1e-9) and accounting.realized.delta <= 1e-6
    assert [unit.table for unit in accounting.units] == ["customers", "orders"]
    assert all(unit.column is None and unit.max_rows == 1 for unit in accounting.units)
    assert accounting.omitted == list(OMITTED)
    names = {release.name for release in accounting.releases}
    assert {"customers:rows", "orders.amount:shape", "customers.segment:top_values"} <= names
    families = {release.family for release in accounting.releases}
    assert families <= {item.family for item in accounting.families}
    assert sum(item.rho for item in accounting.families) == pytest.approx(accounting.rho)
    for release in accounting.releases:
        assert release.sigma == pytest.approx(max(2.0, release.sensitivity / math.sqrt(2 * release.rho)), rel=1e-9)
    # Exact extremes and exact counts are not published: every count carries noise.
    assert all(table.quasi_identifier_sets is None for table in loaded.tables)
    assert all(
        column.distinct_count is None or not column.distinct_count.exact
        for table in loaded.tables
        for column in table.columns
    )


def test_same_key_reproduces_and_other_key_changes_the_profile(spark: SparkSession) -> None:
    tables = _tables(spark)

    def run(key: bytes) -> str:
        profile = profile_tables(tables, privacy=_dp(2.0), dp_key=key)
        return dump_profile(profile.model_copy(update={"created_at": _FIXED}))

    first = run(_KEY)
    assert run(_KEY) == first
    assert run(b"another-dp-test-key".ljust(32, b"?")) != first


def test_secret_key_never_appears_in_the_profile(spark: SparkSession) -> None:
    key = b"0123456789abcdef-SECRET-KEY-MARK"
    text = dump_profile(profile_tables(_tables(spark), privacy=_dp(1.0), dp_key=key))
    for encoding in (key.decode(), key.hex(), "SECRET-KEY-MARK"):
        assert encoding not in text
    import base64  # noqa: PLC0415

    assert base64.b64encode(key).decode() not in text


def test_structural_rules_still_apply(spark: SparkSession) -> None:
    profile = load_profile(dump_profile(profile_tables(_tables(spark), privacy=_dp(8.0), dp_key=_KEY)), strict=True)
    email = _column(profile, "customers", "email")
    string = email["string"]
    assert isinstance(string, dict)
    assert "top_values" not in string
    assert all(_is_generalized_pattern(pattern["regex"]) for pattern in string.get("patterns", []))
    # Keys and foreign keys publish no literals.
    customers = next(table for table in profile.tables if table.name == "customers")
    assert customers.primary_key is not None and customers.primary_key.columns == ["customer_id"]
    for table, name in (("customers", "customer_id"), ("orders", "customer_id"), ("orders", "order_id")):
        column = _column(profile, table, name)
        assert "numeric" not in column or not {"min", "max", "quantiles", "histogram"} & set(column["numeric"])
    assert profile.relationships is not None
    assert [(rel.child_table, rel.parent_table) for rel in profile.relationships] == [("orders", "customers")]
    semantic = email["semantic"]
    assert semantic == {"pii_class": "email", "sensitivity": "direct_identifier", "confidence": 1.0, "evidence": []}


def test_k_rules_are_replaced_in_dp_mode(spark: SparkSession) -> None:
    """A large k does not thin dp output: noise and partition selection replace the k rules."""
    profile = profile_tables(_tables(spark), privacy=_dp(8.0, min_value_count=10_000), dp_key=_KEY)
    load_profile(dump_profile(profile), strict=True)
    segment = _column(profile, "customers", "segment")
    published = {item["value"] for item in segment["string"]["top_values"]}
    assert published == set(_SEGMENTS)
    amount = _column(profile, "orders", "amount")
    assert len(amount["numeric"]["quantiles"]) == 101


def test_suppressed_extremes_and_enumerations_are_honoured(spark: SparkSession) -> None:
    privacy = _dp(8.0, extremes=ValueTreatment.SUPPRESSED, enumerations=ValueTreatment.SUPPRESSED)
    profile = load_profile(dump_profile(profile_tables(_tables(spark), privacy=privacy, dp_key=_KEY)), strict=True)
    for table in profile.tables:
        for column in table.columns:
            stats = column.numeric or column.temporal
            assert stats is None or (stats.min is None and stats.max is None)
            assert stats is None or all(0 < q.q < 1 for q in stats.quantiles or [])
            assert column.string is None or column.string.top_values is None


def test_partition_selection_does_not_publish_single_row_values(spark: SparkSession) -> None:
    rows = [("common",)] * 400 + [(f"rare-{index}",) for index in range(400)]
    frame = spark.createDataFrame(rows, "label string")
    profile = profile_tables({"t": frame}, privacy=_dp(8.0), dp_key=_KEY)
    text = dump_profile(profile)
    assert "rare-" not in text
    assert [item.value for item in profile.tables[0].columns[0].string.top_values or []] == ["common"]  # type: ignore[union-attr]


def test_contribution_bounding_caps_rows_per_unit(spark: SparkSession) -> None:
    from dbldatagen_profiler.engines.spark.dp import bound_contributions  # noqa: PLC0415

    rows = [(unit, index) for unit in range(20) for index in range(unit + 1)] + [(None, 100), (None, 101)]
    frame = spark.createDataFrame(rows, "unit long, value long")
    bounded = bound_contributions(frame, "unit", 3)
    kept = sorted((row["unit"], row["value"]) for row in bounded.collect() if row["unit"] is not None)
    per_unit = {unit: sum(1 for owner, _ in kept if owner == unit) for unit in range(20)}
    assert per_unit == {unit: min(unit + 1, 3) for unit in range(20)}
    assert bounded.where(F.col("unit").isNull()).count() == 2
    again = bound_contributions(frame.repartition(7), "unit", 3)
    assert sorted((row["unit"], row["value"]) for row in again.collect() if row["unit"] is not None) == kept


def test_contribution_bounding_across_fk_tables(spark: SparkSession) -> None:
    """One heavy customer contributes at most `max_rows_per_unit` rows to every table naming the unit column."""
    customers = spark.createDataFrame(
        [(index, f"c{index % 3}") for index in range(200)], "customer_id long, tier string"
    )
    order_rows = [(index, index % 200, float(index)) for index in range(400)]
    order_rows += [(1000 + index, 7, 5.0) for index in range(500)]  # customer 7 has 502 orders
    orders = spark.createDataFrame(order_rows, "order_id long, customer_id long, amount double")
    privacy = _dp(
        1e4,
        unit_columns=[
            UnitColumn(table="customers", column="customer_id"),
            UnitColumn(table="orders", column="customer_id"),
        ],
        max_rows_per_unit=2,
    )
    profile = profile_tables({"customers": customers, "orders": orders}, privacy=privacy, dp_key=_KEY)
    loaded = load_profile(dump_profile(profile), strict=True)
    accounting = loaded.privacy.accounting
    assert accounting is not None
    assert {unit.table: (unit.column, unit.max_rows) for unit in accounting.units} == {
        "customers": ("customer_id", 2),
        "orders": ("customer_id", 2),
    }
    rows = {table.name: table.row_count for table in loaded.tables}
    # 200 customers with 2 orders each after bounding; noise is tiny at this epsilon (sigma = 2).
    assert abs(rows["orders"] - 400) <= 20
    assert abs(rows["customers"] - 200) <= 20
    by_name = {release.name: release for release in accounting.releases}
    assert by_name["orders:rows"].sensitivity == 2
    assert by_name["orders.amount:shape"].sensitivity == 2
    fk = "orders.customer_id->customers.customer_id"
    assert by_name[f"{fk}:orphans"].sensitivity == 4
    assert by_name[f"{fk}:fan_out"].sensitivity == pytest.approx(2 + 2 * math.sqrt(2))
    # The unit column is an identifier: no literal is published for it.
    for table in ("customers", "orders"):
        column = _column(loaded, table, "customer_id")
        assert "numeric" not in column or not {"min", "max", "quantiles", "histogram"} & set(column["numeric"])


def _fk_tables(spark: SparkSession) -> dict[str, DataFrame]:
    customers = spark.createDataFrame(
        [(index, f"c{index % 3}") for index in range(300)], "customer_id long, tier string"
    )
    orders = spark.createDataFrame(
        [(index, index % 300, float(index)) for index in range(1200)], "order_id long, customer_id long, amount double"
    )
    return {"customers": customers, "orders": orders}


def _capped(epsilon: float, customers: int | None, orders: int | None, default: int | None = None) -> PrivacyPolicy:
    return _dp(
        epsilon,
        unit_columns=[
            UnitColumn(table="customers", column="customer_id", max_rows_per_unit=customers),
            UnitColumn(table="orders", column="customer_id", max_rows_per_unit=orders),
        ],
        max_rows_per_unit=default,
    )


def test_per_table_caps_scale_each_tables_noise(spark: SparkSession) -> None:
    """A parent with one row per person pays for m=1 while its child pays for m=100, under one accountant."""
    profile = profile_tables(_fk_tables(spark), privacy=_capped(1e4, 1, 100), dp_key=_KEY)
    loaded = load_profile(dump_profile(profile), strict=True)
    accounting = loaded.privacy.accounting
    assert accounting is not None
    assert {unit.table: (unit.column, unit.max_rows) for unit in accounting.units} == {
        "customers": ("customer_id", 1),
        "orders": ("customer_id", 100),
    }
    by_name = {release.name: release for release in accounting.releases}
    for table, cap in (("customers", 1), ("orders", 100)):
        rows = by_name[f"{table}:rows"]
        assert rows.sensitivity == cap
        assert rows.sigma == pytest.approx(max(2.0, cap / math.sqrt(2 * rows.rho)))
    assert by_name["customers.tier:top_values"].sensitivity == 1
    assert by_name["orders.amount:shape"].sensitivity == 100
    fk = "orders.customer_id->customers.customer_id"
    assert by_name[f"{fk}:orphans"].sensitivity == 101
    assert by_name[f"{fk}:fan_out"].sensitivity == pytest.approx(1 + 100 * math.sqrt(2))
    assert loaded.relationships is not None and len(loaded.relationships) == 1
    # Every release, whichever tables it reads, is charged to the one run budget.
    assert accounting.realized.rho <= accounting.rho * (1 + 1e-9)


def test_recorded_unit_cap_must_match_the_policy(spark: SparkSession) -> None:
    profile = profile_tables(_fk_tables(spark), privacy=_capped(1e4, 1, 100), dp_key=_KEY)
    data = json.loads(dump_profile(profile))
    unit = next(item for item in data["privacy"]["accounting"]["units"] if item["table"] == "customers")
    unit["max_rows"] = 100
    with pytest.raises(ValueError, match="'customers' does not match its max_rows_per_unit"):
        load_profile(json.dumps(data), strict=True)
    data["privacy"]["unit_columns"][0]["max_rows_per_unit"] = 100
    with pytest.raises(ValueError, match="sensitivity does not match"):
        load_profile(json.dumps(data), strict=True)


def test_single_cap_policies_keep_their_accounting(spark: SparkSession) -> None:
    """A top-level cap and the same cap on every entry give the same accounting; an override changes only its table."""
    tables = _fk_tables(spark)
    single = profile_tables(tables, privacy=_capped(4.0, None, None, default=5), dp_key=_KEY)
    explicit = profile_tables(tables, privacy=_capped(4.0, 5, 5), dp_key=_KEY)
    assert single.privacy.accounting is not None and explicit.privacy.accounting is not None
    assert single.privacy.accounting.model_dump() == explicit.privacy.accounting.model_dump()
    assert [table.model_dump() for table in single.tables] == [table.model_dump() for table in explicit.tables]
    mixed = profile_tables(tables, privacy=_capped(4.0, 1, None, default=5), dp_key=_KEY)
    assert mixed.privacy.accounting is not None
    base = {release.name: release.sensitivity for release in single.privacy.accounting.releases}
    for release in mixed.privacy.accounting.releases:
        if release.name in base:
            reads_customers = "customers" in (release.table, release.parent_table)
            assert (release.sensitivity != base[release.name]) == reads_customers, release.name


def test_dp_mode_plans_and_releases_repetition_by_default(spark: SparkSession) -> None:
    """Repetition is on by default in both modes, so dp mode always plans and releases it for eligible columns."""
    # 400 codes, each on 2 or 3 of 1,000 rows: too rare for DP top values, so the column is eligible for repetition.
    frame = spark.createDataFrame([(f"c{index % 400:04d}",) for index in range(1000)], "code string")
    profile = profile_tables({"t": frame}, privacy=_dp(4.0), dp_key=_KEY)
    accounting = profile.privacy.accounting
    assert accounting is not None
    assert "t.code:repetition" in {release.name for release in accounting.releases}
    assert profile.tables[0].columns[0].repetition


def test_repetition_uses_each_tables_cap(spark: SparkSession) -> None:
    """Repetition counts have sensitivity `sqrt(2) * m` with the cap of the table they describe."""
    rows = [(index, f"c{index % 400:04d}") for index in range(1000)]
    frames = {name: spark.createDataFrame(rows, "person long, code string") for name in ("people", "visits")}
    privacy = _dp(
        4.0,
        unit_columns=[
            UnitColumn(table="people", column="person", max_rows_per_unit=1),
            UnitColumn(table="visits", column="person", max_rows_per_unit=7),
        ],
    )
    profile = profile_tables(frames, privacy=privacy, dp_key=_KEY)
    assert profile.privacy.accounting is not None
    by_name = {release.name: release for release in profile.privacy.accounting.releases}
    assert by_name["people.code:repetition"].sensitivity == pytest.approx(math.sqrt(2))
    assert by_name["visits.code:repetition"].sensitivity == pytest.approx(7 * math.sqrt(2))


def test_classification_and_plan_do_not_depend_on_data(spark: SparkSession) -> None:
    """Two datasets with the same schema, differing in one row, get the same classification, plan, and budget split.

    The extra row puts one email into a column that is otherwise null; sample-based detection would classify that
    column as a direct identifier. dp mode classifies by name and policy only.
    """
    from dbldatagen_profiler.engines.spark.dp import _Plan, _table_state, _units  # noqa: PLC0415

    schema = "id long, contact string, customer_email string, notes string, amount double"
    rows = [(index, None, f"c{index}@example.com", "text", float(index)) for index in range(300)]
    first = spark.createDataFrame(rows, schema)
    second = spark.createDataFrame([*rows, (300, "someone@example.org", "c300@example.com", "text", 1.0)], schema)
    privacy = _dp(4.0)

    def plan(frame: DataFrame) -> tuple[Any, ...]:
        units = _units({"t": frame}, privacy)
        state = [_table_state("t", frame, units["t"], True, None)]
        planned = _Plan(state, privacy, True)
        semantics = {name: column.semantic for name, column in state[0].columns.items()}
        flags = {name: (column.numeric_allowed, column.literals_allowed) for name, column in state[0].columns.items()}
        return semantics, flags, planned.counts, sorted(planned.families), planned.selections

    assert plan(first) == plan(second)
    assert plan(first)[0]["contact"] is None
    profiles = [profile_tables({"t": frame}, privacy=privacy, dp_key=_KEY) for frame in (first, second)]
    semantics = [[(column.name, column.semantic) for column in profile.tables[0].columns] for profile in profiles]
    assert semantics[0] == semantics[1]
    accountings = [profile.privacy.accounting for profile in profiles]
    assert accountings[0] is not None and accountings[1] is not None
    assert accountings[0].families == accountings[1].families
    assert accountings[0].delta_selection == accountings[1].delta_selection

    def counts(accounting: object) -> list[tuple[str, float, float]]:
        releases = accounting.releases  # type: ignore[attr-defined]
        return [(item.name, item.rho, item.sensitivity) for item in releases if item.family == "counts"]

    assert counts(accountings[0]) == counts(accountings[1])


def test_unit_identifier_patterns_are_literal_free_without_domains(spark: SparkSession) -> None:
    """An email-shaped unit identifier with no PII name hint still publishes no literal domain or characters."""
    rows = [(f"user{index % 400}@example.com", index % 7) for index in range(2000)]
    frame = spark.createDataFrame(rows, "user_ref string, score long")
    privacy = _dp(1e4, unit_columns=[UnitColumn(table="t", column="user_ref")], max_rows_per_unit=5)
    profile = load_profile(dump_profile(profile_tables({"t": frame}, privacy=privacy, dp_key=_KEY)), strict=True)
    column = _column(profile, "t", "user_ref")
    assert "semantic" not in column
    string = column["string"]
    assert "top_values" not in string
    regexes = [pattern["regex"] for pattern in string.get("patterns", [])]
    assert regexes, "the unit identifier should still publish class-only patterns"
    assert all(_is_generalized_pattern(regex) and "example" not in regex for regex in regexes)
    assert "example" not in dump_profile(profile)


def test_unit_configuration_is_validated(spark: SparkSession) -> None:
    frame = spark.createDataFrame([(1, 2)], "a long, b long")
    with pytest.raises(ValueError, match="unknown tables"):
        profile_tables(
            {"t": frame}, privacy=_dp(1.0, unit_columns=[UnitColumn(table="x", column="a")], max_rows_per_unit=1)
        )
    with pytest.raises(ValueError, match="unknown column"):
        profile_tables(
            {"t": frame}, privacy=_dp(1.0, unit_columns=[UnitColumn(table="t", column="z")], max_rows_per_unit=1)
        )
    with pytest.raises(ValueError, match="dp_key requires"):
        profile_tables({"t": frame}, dp_key=_KEY)
    with pytest.raises(ValueError, match="at least 32 bytes"):
        profile_tables({"t": frame}, privacy=_dp(1.0), dp_key=b"short")


if __name__ == "__main__":
    session = SparkSession.builder.master("local[2]").config("spark.sql.session.timeZone", "UTC").getOrCreate()
    Path(sys.argv[1]).write_text(
        dump_profile(profile_tables(_tables(session), features=["numeric_fidelity", "identifier_statistics"]))
    )
