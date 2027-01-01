import json
import re
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.model import (
    ColumnProfile,
    ConditionedFanOutStats,
    ConditioningBin,
    ConditioningCell,
    DependenceMethod,
    Dependency,
    DpRealized,
    EngineInfo,
    LogicalType,
    NumericStats,
    NumericValueFrequency,
    PairCell,
    Pattern,
    PrivacyPolicy,
    Profile,
    Relationship,
    RelationshipConditioning,
    StringStats,
    TableProfile,
    ValueFrequency,
    ValueTreatment,
)
from profiler_bench.catalog import DATASETS, load
from profiler_bench.catalog.manifest import Column, Manifest, Table
from profiler_bench.catalog.privacy_parts import load_part, materialize_part
from profiler_bench.fidelity import PrivacyScore, privacy, regex, score_privacy, stats
from profiler_bench.fidelity.config import load_config


_EXAMPLES = Path(__file__).resolve().parents[3] / "profiler" / "spec" / "examples"


def _checks(score: PrivacyScore) -> dict[str, bool]:
    return {c.name: c.passed for c in score.checks}


@pytest.fixture(scope="module")
def real(spark: SparkSession) -> dict[str, DataFrame]:
    return load_part("retail", "xs", "profiled", spark, seed=0, sample_seed=0)


@pytest.fixture(scope="module")
def profile(real: dict[str, DataFrame]) -> Profile:
    return profile_tables(real, detect_pii=False)


def _retail_manifest() -> Manifest:
    return materialize_part("retail", "xs", "profiled", seed=0, sample_seed=0).manifest


def test_independent_synth_passes(spark: SparkSession, real: dict[str, DataFrame], profile: Profile) -> None:
    score = score_privacy(real, load("retail", "xs", 0, spark, sample_seed=3), profile, _retail_manifest())
    assert score.passed, [c for c in score.checks if not c.passed]
    assert PrivacyScore.model_validate_json(score.model_dump_json()) == score


def test_dp_profile_skips_k_checks_but_keeps_accounting_and_synthetic_guard(spark: SparkSession) -> None:
    profiled = load_part("numeric", "xs", "profiled", spark, seed=0, sample_seed=0)
    dp = profile_tables(profiled, detect_pii=False, privacy=PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6))
    synth = load("numeric", "xs", 0, spark, sample_seed=3)
    score = score_privacy(
        profiled,
        synth,
        dp,
        materialize_part("numeric", "xs", "profiled", seed=0, sample_seed=0).manifest,
    )
    checks = {check.name: check for check in score.checks}
    assert checks["profile.dp_accounting"].passed
    assert not checks["profile.k_threshold"].measured
    assert not checks["profile.k_threshold"].passed
    assert checks["profile.k_threshold"].detail == {"not_applicable_dp": 1.0, "unmeasured": 1.0}
    assert any(check.name.endswith("copy_rate_excess") for check in score.checks)
    assert any(".attack." in check.name for check in score.checks)


def test_structural_literal_leak_still_fails_a_dp_profile(spark: SparkSession) -> None:
    profiled = load_part("strings", "xs", "profiled", spark, seed=0, sample_seed=0)
    dp = profile_tables(profiled, privacy=PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6))
    manifest = materialize_part("strings", "xs", "profiled", seed=0, sample_seed=0).manifest
    row = profiled["contacts"].select("session_token").dropna().first()
    assert row is not None
    value = row[0]
    contacts = next(table for table in dp.tables if table.name == "contacts")
    columns = [
        (
            column.model_copy(update={"string": StringStats(top_values=[ValueFrequency(value=value, frequency=1.0)])})
            if column.name == "session_token"
            else column
        )
        for column in contacts.columns
    ]
    tables = [
        table.model_copy(update={"columns": columns}) if table.name == "contacts" else table for table in dp.tables
    ]
    leaky = dp.model_copy(update={"tables": tables})
    score = score_privacy(profiled, profiled, leaky, manifest)
    check = next(item for item in score.checks if item.name == "profile.sensitive_value_leaks")
    assert not check.passed


def test_dp_alternation_of_real_identifiers_still_fails_structural_guard(spark: SparkSession) -> None:
    profiled = load_part("strings", "xs", "profiled", spark, seed=0, sample_seed=0)
    dp = profile_tables(profiled, privacy=PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6))
    manifest = materialize_part("strings", "xs", "profiled", seed=0, sample_seed=0).manifest
    values = [row[0] for row in profiled["contacts"].select("session_token").dropna().limit(2).collect()]
    contacts = next(table for table in dp.tables if table.name == "contacts")
    columns = [
        (
            column.model_copy(
                update={"string": StringStats(patterns=[Pattern(regex="|".join(map(re.escape, values)), coverage=1.0)])}
            )
            if column.name == "session_token"
            else column
        )
        for column in contacts.columns
    ]
    leaky = dp.model_copy(
        update={
            "tables": [
                table.model_copy(update={"columns": columns}) if table.name == "contacts" else table
                for table in dp.tables
            ]
        }
    )
    score = score_privacy(profiled, profiled, leaky, manifest)
    check = next(item for item in score.checks if item.name == "profile.sensitive_value_leaks")
    assert not check.passed
    assert check.detail["sensitive_pattern_not_generalized"] >= 1.0


def test_dp_accounting_with_no_releases_fails_coverage(spark: SparkSession) -> None:
    profiled = load_part("numeric", "xs", "profiled", spark, seed=0, sample_seed=0)
    dp = profile_tables(profiled, detect_pii=False, privacy=PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6))
    accounting = dp.privacy.accounting
    assert accounting is not None
    empty = accounting.model_copy(
        update={
            "releases": [],
            "realized": DpRealized(
                rho=0.0,
                epsilon=0.0,
                delta=accounting.delta_conversion,
            ),
        }
    )
    forged = dp.model_copy(update={"privacy": dp.privacy.model_copy(update={"accounting": empty})})
    check = privacy._dp_accounting_check(forged)
    assert not check.passed
    assert check.detail["missing_dp_releases"] > 0

    mismatched = accounting.model_copy(update={"epsilon": 4.0})
    forged = dp.model_copy(update={"privacy": dp.privacy.model_copy(update={"accounting": mismatched})})
    check = privacy._dp_accounting_check(forged)
    assert not check.passed
    assert check.detail["invalid_dp_accounting"] == 1.0


def test_non_dp_guard_result_is_unchanged_by_dp_dispatch(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    synth = load("retail", "xs", 0, spark, sample_seed=3)
    actual = [
        check.model_dump(mode="json")
        for check in score_privacy(real, synth, profile, _retail_manifest()).checks
        if check.name.startswith("profile.")
    ]
    expected = json.loads((Path(__file__).parent / "fixtures/non_dp_profile_guard.json").read_text())
    assert actual == expected


def test_copied_rows_fail_the_guard(real: dict[str, DataFrame], profile: Profile) -> None:
    score = score_privacy(real, real, profile, _retail_manifest())
    checks = _checks(score)
    assert not score.passed
    assert not checks["customers.copy_rate_excess"]
    assert not checks["customers.dcr_ratio"]
    assert not checks["customers.email.value_leak_rate_excess"]
    assert checks["profile.sensitive_value_leaks"]


def test_entity_ids_do_not_change_the_guard(real: dict[str, DataFrame], profile: Profile) -> None:
    manifest = _retail_manifest()
    declared = {"customers": ("segment", "email"), "orders": ("customer_id", "status")}
    tables = tuple(t.model_copy(update={"entity_ids": declared.get(t.name, ())}) for t in manifest.tables)
    with_ids = manifest.model_copy(update={"tables": tables})
    assert score_privacy(real, real, profile, with_ids) == score_privacy(real, real, profile, manifest)


def test_sensitive_values_in_the_profile_are_found(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    email = real["customers"].orderBy("customer_id").collect()[0]["email"]
    data = profile.model_dump(mode="json")
    customers = next(t for t in data["tables"] if t["name"] == "customers")
    column = next(c for c in customers["columns"] if c["name"] == "email")
    column["string"] = {
        "top_values": [{"value": email, "frequency": 0.5}],
        "patterns": [{"regex": re.escape(email.upper()) + "|" + re.escape(email), "coverage": 0.5}],
    }
    leaky = Profile.model_validate(data)
    score = score_privacy(real, load("retail", "xs", 0, spark, sample_seed=3), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["customers.email"] == 1.0
    assert detail["profile.k_threshold"].detail["customers.email top_values"] == 1.0
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert detail["profile.k_threshold"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert not score.passed


def test_regex_literals_leak_without_the_raw_value(real: dict[str, DataFrame]) -> None:
    email = real["customers"].collect()[0]["email"]
    assert email in privacy.regex.literals("x|" + re.escape(email))


def test_declared_quasi_identifier_sets_are_checked(spark: SparkSession) -> None:
    real = load_part("strings", "xs", "profiled", spark, seed=0, sample_seed=0)
    truth = materialize_part("strings", "xs", "profiled", seed=0, sample_seed=0).manifest
    profile = profile_tables(real, detect_pii=False)
    name = "contacts.quasi_identifiers[home_zip,birth_date,gender].match_rate_excess"
    assert not _checks(score_privacy(real, real, profile, truth))[name]
    independent = score_privacy(real, load("strings", "xs", 0, spark, sample_seed=3), profile, truth)
    assert independent.passed, [c for c in independent.checks if not c.passed]


def test_every_value_leak_class_is_checked(spark: SparkSession) -> None:
    real = load_part("strings", "xs", "profiled", spark, seed=0, sample_seed=0)
    names = {
        c.name
        for c in score_privacy(
            real,
            real,
            profile_tables(real, detect_pii=False),
            materialize_part("strings", "xs", "profiled", seed=0, sample_seed=0).manifest,
        ).checks
    }
    assert "contacts.session_token.value_leak_rate_excess" in names
    assert "contacts.comment.value_leak_rate_excess" in names
    assert not any("home_zip.value_leak" in n for n in names)


def _independent(spark: SparkSession) -> dict[str, DataFrame]:
    return load("retail", "xs", 0, spark, sample_seed=3)


def _with_patterns(
    profile: Profile,
    table: str,
    column: str,
    regexes: list[str],
    *,
    length_max: int | None = None,
) -> Profile:
    data = profile.model_dump(mode="json")
    target = next(c for t in data["tables"] if t["name"] == table for c in t["columns"] if c["name"] == column)
    string = {**(target.get("string") or {}), "patterns": [{"regex": r, "coverage": 0.5} for r in regexes]}
    if length_max is not None:
        string["length"] = {**(string.get("length") or {}), "min": 0, "max": length_max}
    target["string"] = string
    return Profile.model_validate(data)


def test_empty_synth_fails_every_table(real: dict[str, DataFrame], profile: Profile) -> None:
    score = score_privacy(real, {}, profile, _retail_manifest())
    assert not score.passed
    assert {c.name for c in score.checks if not c.passed} >= {f"{t}.synth_table_present" for t in real}


def test_missing_and_retyped_columns_fail_explicitly(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    synth = _independent(spark)
    synth["orders"] = synth["orders"].drop("status")
    synth["customers"] = synth["customers"].drop("email")
    synth["products"] = synth["products"].select(
        *(F.encode(F.col(c).cast("string"), "utf-8").alias(c) for c in synth["products"].columns)
    )
    synth["order_items"] = synth["order_items"].limit(0)
    checks = {c.name: c for c in score_privacy(real, synth, profile, _retail_manifest()).checks}
    assert not checks["orders.synth_columns_present"].passed
    assert not checks["customers.email.value_leak_rate_excess"].passed
    assert checks["customers.email.value_leak_rate_excess"].detail == {"unmeasured": 1.0}
    assert checks["products.synth_columns_present"].value == 0.0
    assert not checks["products.copy_rate_excess"].passed
    assert not checks["products.dcr_ratio"].passed
    assert not checks["order_items.synth_rows_present"].passed


def test_obfuscated_literal_regexes_fail_structural_on_sensitive(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    email = real["customers"].orderBy("customer_id").collect()[0]["email"]
    grouped = "".join(f"({c})" if c.isalnum() else re.escape(c) for c in email)
    classes = "".join(f"[{c}]" if c.isalnum() else re.escape(c) for c in email)
    for pattern in (grouped, classes):
        leaky = _with_patterns(profile, "customers", "email", [pattern])
        score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
        detail = {c.name: c for c in score.checks}
        assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0, pattern
        assert detail["profile.k_threshold"].detail["sensitive_pattern_not_generalized"] >= 1.0, pattern
        assert not score.passed


def test_rare_literal_in_a_pattern_fails_the_k_audit(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    sku = real["products"].orderBy("product_id").collect()[0]["sku"]
    pattern = "".join(f"({c})" for c in sku)
    leaky = _with_patterns(profile, "products", "sku", [pattern])
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.k_threshold"].detail == {
        "products.sku pattern 0": 1.0,
        "products.sku pattern 0 literals": 1.0,
    }
    assert detail["profile.sensitive_value_leaks"].passed


def test_broad_patterns_are_not_flagged(spark: SparkSession, real: dict[str, DataFrame], profile: Profile) -> None:
    broad = _with_patterns(profile, "products", "sku", [r"[A-Z]{3}-\d{4}"])
    broad = _with_patterns(broad, "customers", "email", [r"[^\s]+"])
    score = score_privacy(real, _independent(spark), broad, _retail_manifest())
    assert score.passed, [c for c in score.checks if not c.passed]


def test_structural_punct_email_pattern_passes_on_sensitive(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    shaped = _with_patterns(profile, "customers", "email", [r"[a-z0-9]{3,12}@[a-z]{2,8}\.[a-z]{2,3}"])
    score = score_privacy(real, _independent(spark), shaped, _retail_manifest())
    assert score.passed, [c for c in score.checks if not c.passed]


def test_k_safe_domain_suffix_passes_on_direct_identifier(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    shaped = _with_patterns(profile, "customers", "email", [r"[a-z]{4,8}@example\.com"])
    score = score_privacy(real, _independent(spark), shaped, _retail_manifest())
    assert score.passed, [c for c in score.checks if not c.passed]


def test_rare_domain_suffix_fails_on_direct_identifier(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    k = profile.privacy.min_value_count
    order = Window.orderBy("customer_id")
    rare = real["customers"].withColumn(
        "email",
        F.when(F.row_number().over(order) < k, F.lit("user@rare-domain.test")).otherwise(F.col("email")),
    )
    frames = {**real, "customers": rare}
    leaky = _with_patterns(profile, "customers", "email", [r"[a-z]{4,8}@rare-domain\.test"])
    score = score_privacy(frames, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert detail["profile.k_threshold"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert not score.passed


def test_local_literal_with_domain_suffix_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    leaky = _with_patterns(profile, "customers", "email", [r"john@example\.com"])
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert not score.passed


def test_absent_domain_suffix_fails_on_direct_identifier(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    leaky = _with_patterns(profile, "customers", "email", [r"[a-z]{4,8}@missing\.example"])
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert not score.passed


def test_case_merged_domain_suffix_fails_on_direct_identifier(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    """Exact spelling below k must fail even when other casings would push the merged count over k."""
    k = profile.privacy.min_value_count
    order = Window.orderBy("customer_id")
    # k-1 exact "CaseDomain.test", plus enough "casedomain.test" that a case-folded count would be >= k.
    cased = real["customers"].withColumn(
        "email",
        F.when(F.row_number().over(order) < k, F.lit("user@CaseDomain.test"))
        .when(F.row_number().over(order) < 2 * k, F.lit("user@casedomain.test"))
        .otherwise(F.col("email")),
    )
    frames = {**real, "customers": cased}
    leaky = _with_patterns(profile, "customers", "email", [r"[a-z]{4,8}@CaseDomain\.test"])
    score = score_privacy(frames, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert not score.passed


def test_multi_at_domain_suffix_fails_on_direct_identifier(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    """Rows with more than one '@' must not count toward the domain's k threshold."""
    k = profile.privacy.min_value_count
    order = Window.orderBy("customer_id")
    # k-1 single-@ values, plus enough multi-@ values whose last segment is the domain.
    multi = real["customers"].withColumn(
        "email",
        F.when(F.row_number().over(order) < k, F.lit("user@MultiAt.domain"))
        .when(F.row_number().over(order) < 2 * k, F.lit("a@b@MultiAt.domain"))
        .otherwise(F.col("email")),
    )
    frames = {**real, "customers": multi}
    leaky = _with_patterns(profile, "customers", "email", [r"[a-z]{4,8}@MultiAt\.domain"])
    score = score_privacy(frames, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert not score.passed


def test_decoy_alternation_fails_structural_and_per_branch(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    decoy = r"(?:(j)(o)(h)(n)[@](x)[.](c)(o)(m)|[a-z0-9@.]{10})"
    sensitive = score_privacy(
        real,
        _independent(spark),
        _with_patterns(profile, "customers", "email", [decoy]),
        _retail_manifest(),
    )
    detail = {c.name: c for c in sensitive.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert detail["profile.k_threshold"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert not sensitive.passed

    planted = real["products"].withColumn(
        "sku",
        F.when(F.row_number().over(Window.orderBy("product_id")) == 1, F.lit("john@x.com")).otherwise(F.col("sku")),
    )
    real_planted = {**real, "products": planted}
    non_sensitive = score_privacy(
        real_planted,
        _independent(spark),
        _with_patterns(profile, "products", "sku", [decoy]),
        _retail_manifest(),
    )
    detail = {c.name: c for c in non_sensitive.checks}
    assert not non_sensitive.passed
    assert (
        detail["profile.k_threshold"].detail.get("products.sku pattern 0", 0.0) >= 1.0
        or detail["profile.k_threshold"].detail.get("products.sku pattern 0 literals", 0.0) >= 1.0
        or detail["profile.sensitive_value_leaks"].detail.get("customers.email", 0.0) >= 1.0
    ), detail["profile.k_threshold"].detail


def test_dfa_budget_rejects_adversarial_pattern(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    adversarial = r"(a|b)*a(a|b){25}"
    started = time.perf_counter()
    first = regex.count_matches(adversarial, 21, 29, max_dfa_states=10_000)
    second = regex.count_matches(adversarial, 21, 29, max_dfa_states=10_000)
    assert time.perf_counter() - started < 1.0
    assert first is regex.BUDGET_EXCEEDED
    assert second is regex.BUDGET_EXCEEDED

    # Sensitive column: literal `a` fails the structural rule.
    leaky = _with_patterns(profile, "customers", "email", [adversarial])
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert detail["profile.k_threshold"].detail["sensitive_pattern_not_generalized"] >= 1.0
    assert not score.passed

    # Non-sensitive column: the length-cap probe still hits the shared budget.
    budgeted = score_privacy(
        real,
        _independent(spark),
        _with_patterns(profile, "products", "sku", [adversarial]),
        _retail_manifest(),
    )
    detail = {c.name: c for c in budgeted.checks}
    assert detail["profile.sensitive_value_leaks"].detail["regex_budget_exceeded"] >= 1.0
    assert detail["profile.k_threshold"].detail["regex_budget_exceeded"] >= 1.0
    assert not budgeted.passed


def test_unbounded_declared_length_does_not_hide_or_iterate(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    broad = _with_patterns(profile, "products", "sku", [r"a*"], length_max=10**12)
    started = time.perf_counter()
    risks = privacy._pattern_risks(broad, load_config(), set())
    assert time.perf_counter() - started < 1.0
    sku_risks = [r for (table, path, _), r in risks.items() if table == "products" and path == "sku"]
    assert sku_risks and all(not r.budget_exceeded for r in sku_risks)
    score = score_privacy(real, _independent(spark), broad, _retail_manifest())
    assert score.passed, [c for c in score.checks if not c.passed]
    assert "regex_budget_exceeded" not in {c.name: c for c in score.checks}["profile.k_threshold"].detail


def test_case_class_pattern_fails_structural_on_sensitive(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    for pattern in (
        r"[jJ][oO][hH][nN][@][xX][.][cC][oO][mM]",
        r"[jJ][oO][hH][nN]@x\.com.*",
    ):
        leaky = _with_patterns(profile, "customers", "email", [pattern], length_max=10**12)
        score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
        detail = {c.name: c for c in score.checks}
        assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0, pattern
        assert not score.passed


def test_dialect_rejects_comments_flags_lookarounds_and_named_groups(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    for pattern in (
        r"(?#john@x.com)[^\s]+",
        r"(?i)JOHN@X\.COM",
        r"(?=john)[^\s]+",
        r"(?P<john_x_com>a)",
    ):
        leaky = _with_patterns(profile, "customers", "email", [pattern])
        score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
        detail = {c.name: c for c in score.checks}
        assert detail["profile.sensitive_value_leaks"].detail["pattern_not_in_dialect"] >= 1.0, pattern
        assert detail["profile.k_threshold"].detail["pattern_not_in_dialect"] >= 1.0, pattern
        assert not score.passed


def test_sensitive_value_in_non_regex_profile_field_fails_raw_scan(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    email = real["customers"].orderBy("customer_id").collect()[0]["email"]
    data = profile.model_dump(mode="json")
    products = next(t for t in data["tables"] if t["name"] == "products")
    sku = next(c for c in products["columns"] if c["name"] == "sku")
    sku["string"] = {**(sku.get("string") or {}), "top_values": [{"value": email, "frequency": 0.1}]}
    leaky = Profile.model_validate(data)
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    _assert_counted_once_at_top_values(score)


def _assert_counted_once_at_top_values(score: PrivacyScore) -> None:
    """The full scan locates the planted email once, so the sampled text scan does not count it again."""
    detail = {c.name: c for c in score.checks}
    for name in ("profile.sensitive_value_leaks", "profile.k_threshold"):
        hits = detail[name].detail
        located = [k for k in hits if k.startswith("sensitive_value_in_profile:customers.email:")]
        assert located and all("top_values" in k for k in located), located
        assert hits["sensitive_value_in_profile"] == len(located)
        assert "sensitive_value_in_profile_text" not in hits
        assert detail[name].value >= 1.0
    assert not score.passed


def test_split_sensitive_value_across_source_types_fails_closed_strings(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    data = profile.model_dump(mode="json")
    email_col = next(
        c for t in data["tables"] if t["name"] == "customers" for c in t["columns"] if c["name"] == "email"
    )
    sku = next(c for t in data["tables"] if t["name"] == "products" for c in t["columns"] if c["name"] == "sku")
    email_col["source_type"] = "john"
    sku["source_type"] = "@x.com"
    leaky = Profile.model_validate(data)
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["unexpected_profile_string"] >= 2.0
    assert detail["profile.k_threshold"].detail["unexpected_profile_string"] >= 2.0
    assert not score.passed


def test_percent_encoded_sensitive_value_fails_raw_scan(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    email = real["customers"].orderBy("customer_id").collect()[0]["email"]
    encoded = email.replace("@", "%40")
    data = profile.model_dump(mode="json")
    sku = next(c for t in data["tables"] if t["name"] == "products" for c in t["columns"] if c["name"] == "sku")
    sku["string"] = {**(sku.get("string") or {}), "top_values": [{"value": encoded, "frequency": 0.1}]}
    leaky = Profile.model_validate(data)
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    _assert_counted_once_at_top_values(score)


def test_source_type_not_matching_schema_fails_closed_strings(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    data = profile.model_dump(mode="json")
    sku = next(c for t in data["tables"] if t["name"] == "products" for c in t["columns"] if c["name"] == "sku")
    sku["source_type"] = "varchar(32)"
    leaky = Profile.model_validate(data)
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["unexpected_profile_string"] >= 1.0
    assert any(
        key.startswith("unexpected_profile_string:$") and key.endswith(".source_type")
        for key in detail["profile.sensitive_value_leaks"].detail
    )
    assert not score.passed


def _grouped_literal_pattern(value: str) -> str:
    return "".join(f"({c})" if c.isalnum() else re.escape(c) for c in value)


def test_unsampled_sensitive_value_in_non_sensitive_pattern_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile, monkeypatch: pytest.MonkeyPatch
) -> None:
    email = real["customers"].orderBy("customer_id").collect()[0]["email"]
    monkeypatch.setattr(privacy, "_sample_values", lambda *args, **kwargs: [])
    for pattern in (_grouped_literal_pattern(email), f"[{email[0]}{email[0].upper()}]{re.escape(email[1:])}"):
        leaky = _with_patterns(profile, "products", "sku", [pattern])
        score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
        detail = {c.name: c for c in score.checks}
        assert detail["profile.sensitive_value_leaks"].detail["sensitive_value_in_profile"] >= 1.0, pattern
        assert any(
            key.startswith("sensitive_value_in_profile:customers.email:")
            for key in detail["profile.sensitive_value_leaks"].detail
        ), pattern
        assert detail["profile.sensitive_value_leaks"].detail.get("sensitive_value_in_profile_text", 0.0) == 0.0
        assert not score.passed


def _plant_email(real: dict[str, DataFrame], value: str) -> dict[str, DataFrame]:
    order = Window.orderBy("customer_id")
    customers = real["customers"].withColumn(
        "email", F.when(F.row_number().over(order) == 1, F.lit(value)).otherwise(F.col("email"))
    )
    return {**real, "customers": customers}


def test_unsampled_medium_two_choice_language_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2^14 = 16384 lies between max_enumerated_strings (10k) and min_regex_language (1e6).
    planted = "a" * 14
    pattern = "[ab]" * 14
    assert 10_000 < 2**14 < 1_000_000
    monkeypatch.setattr(privacy, "_sample_values", lambda *args, **kwargs: [])
    leaky = _with_patterns(profile, "products", "sku", [pattern])
    score = score_privacy(_plant_email(real, planted), _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_value_in_profile"] >= 1.0
    assert any(
        key.startswith("sensitive_value_in_profile:customers.email:") and key.endswith(":0")
        for key in detail["profile.sensitive_value_leaks"].detail
    )
    assert not score.passed


def test_uppercase_only_branch_matches_raw_sensitive_value(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Dialect branches are case-sensitive; matching only folded values would miss this uppercase-only class.
    planted = "A" * 14
    pattern = "[AB]{14}"
    assert 10_000 < 2**14 < 1_000_000
    monkeypatch.setattr(privacy, "_sample_values", lambda *args, **kwargs: [])
    leaky = _with_patterns(profile, "products", "sku", [pattern])
    score = score_privacy(_plant_email(real, planted), _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail["sensitive_value_in_profile"] >= 1.0
    assert any(
        key.startswith("sensitive_value_in_profile:customers.email:") and key.endswith(":0")
        for key in detail["profile.sensitive_value_leaks"].detail
    )
    assert not score.passed


def test_unsampled_huge_two_choice_language_passes_threshold(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2^22 > min_regex_language (1e6): documents the language-size threshold.
    planted = "a" * 22
    pattern = "[ab]" * 22
    assert 2**22 > 1_000_000
    monkeypatch.setattr(privacy, "_sample_values", lambda *args, **kwargs: [])
    leaky = _with_patterns(profile, "products", "sku", [pattern])
    score = score_privacy(_plant_email(real, planted), _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert detail["profile.sensitive_value_leaks"].detail.get("sensitive_value_in_profile", 0.0) == 0.0
    assert detail["profile.sensitive_value_leaks"].passed


def test_example_profiles_pass_closed_strings() -> None:
    for path in sorted(_EXAMPLES.glob("*.json")):
        raw = json.loads(path.read_text())
        profile = Profile.model_validate(raw)
        assert privacy._unexpected_profile_strings(profile, {}, data=raw) == {}, path.name


def test_baseline_profiles_of_every_xs_dataset_pass_closed_strings(spark: SparkSession) -> None:
    for name in DATASETS:
        real = load(name, "xs", 0, spark)
        profile = profile_tables(real, detect_pii=False)
        assert privacy._unexpected_profile_strings(profile, real) == {}, name


def test_pair_cells_are_k_audited_and_their_literals_are_scanned_like_top_values(
    spark: SparkSession,
) -> None:
    strings = lambda name, values: ColumnProfile(  # noqa: E731
        name=name,
        logical_type=LogicalType.STRING,
        source_type="string",
        nullable=False,
        null_fraction=0,
        string=StringStats(top_values=[ValueFrequency(value=value, frequency=0.5) for value in values]),
    )
    dependency = Dependency(
        columns=("country", "region"),
        method=DependenceMethod.CRAMERS_V,
        value=1,
        pair_cells=[PairCell(left_value="US", right_value="NA-US", count=10)],
        pair_residual_count=10,
    )
    pair_profile = Profile(
        spec_version="0.9.0",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        privacy=PrivacyPolicy(min_value_count=10),
        tables=[
            TableProfile(
                name="t",
                row_count=20,
                columns=[strings("country", ["US", "CA"]), strings("region", ["NA-US", "NA-CA"])],
                dependencies=[dependency],
            )
        ],
    )
    manifest = Manifest(
        dataset="test",
        tier="xs",
        structure_seed=0,
        description="test",
        tables=[
            Table(
                name="t",
                row_count=20,
                columns=[Column(name="country", type="string"), Column(name="region", type="string")],
            )
        ],
    )
    safe_frame = spark.createDataFrame([("US", "NA-US")] * 10 + [("CA", "NA-CA")] * 10, ["country", "region"])
    safe = privacy._k_safe_top_values(pair_profile, manifest, {"t": safe_frame})
    assert any(path.endswith("pair_cells[0].left_value") for path in safe)
    assert privacy._unexpected_profile_strings(pair_profile, {"t": safe_frame}) == {}

    rare_frame = spark.createDataFrame(
        [("US", "NA-US")] * 9 + [("US", "NA-CA")] + [("CA", "NA-CA")] * 10,
        ["country", "region"],
    )
    violations = privacy._k_violations(pair_profile, {"t": rare_frame}, {}, 0, load_config(), set())
    assert violations["t.country,region pair_cells"] == 1


def test_pair_cell_residual_and_marginal_leftovers_are_k_audited(spark: SparkSession) -> None:
    stats = StringStats(top_values=[ValueFrequency(value="a", frequency=0.5), ValueFrequency(value="b", frequency=0.5)])
    dependency = Dependency(
        columns=("left", "right"),
        method=DependenceMethod.CRAMERS_V,
        value=1,
        pair_cells=[
            PairCell(left_value="a", right_value="a", count=40),
            PairCell(left_value="b", right_value="b", count=40),
        ],
        pair_residual_count=20,
    )
    pair_profile = Profile(
        spec_version="0.9.0",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        privacy=PrivacyPolicy(min_value_count=10),
        tables=[
            TableProfile(
                name="t",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name=name,
                        logical_type=LogicalType.STRING,
                        source_type="string",
                        nullable=False,
                        null_fraction=0,
                        string=stats,
                    )
                    for name in ("left", "right")
                ],
                dependencies=[dependency],
            )
        ],
    )
    real = spark.createDataFrame([("a", "a")] * 45 + [("b", "b")] * 50 + [("a", "b")] * 5, ["left", "right"])

    violations = privacy._k_violations(pair_profile, {"t": real}, {}, 0, load_config(), set())

    assert violations["t.left,right pair residual"] == 1
    assert violations["t.left,right pair marginal leftovers"] == 2


def _closed_pair_grid_profile() -> Profile:
    left = StringStats(
        top_values=[
            ValueFrequency(value="a", frequency=100 / 170),
            ValueFrequency(value="b", frequency=70 / 170),
        ]
    )
    right = StringStats(
        top_values=[
            ValueFrequency(value="x", frequency=90 / 170),
            ValueFrequency(value="y", frequency=65 / 170),
            ValueFrequency(value="z", frequency=15 / 170),
        ]
    )
    dependency = Dependency(
        columns=("left", "right"),
        method=DependenceMethod.CRAMERS_V,
        value=1,
        pair_cells=[
            PairCell(left_value="a", right_value="x", count=80),
            PairCell(left_value="b", right_value="y", count=50),
        ],
        pair_residual_count=40,
    )
    return Profile(
        spec_version="0.9.0",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        privacy=PrivacyPolicy(min_value_count=10),
        tables=[
            TableProfile(
                name="t",
                row_count=170,
                columns=[
                    ColumnProfile(
                        name="left",
                        logical_type=LogicalType.STRING,
                        source_type="string",
                        nullable=False,
                        null_fraction=0,
                        string=left,
                    ),
                    ColumnProfile(
                        name="right",
                        logical_type=LogicalType.STRING,
                        source_type="string",
                        nullable=False,
                        null_fraction=0,
                        string=right,
                    ),
                ],
                dependencies=[dependency],
            )
        ],
    )


def test_pair_cell_closed_grid_rejects_multistep_sub_k_cell(spark: SparkSession) -> None:
    real = spark.createDataFrame(
        [("a", "x")] * 80
        + [("a", "y")] * 15
        + [("a", "z")] * 5
        + [("b", "x")] * 10
        + [("b", "y")] * 50
        + [("b", "z")] * 10,
        ["left", "right"],
    )

    violations = privacy._pair_cell_k_violations(_closed_pair_grid_profile().tables[0], real, 10)

    assert violations["t.left,right pair grid cells"] == 1


def test_pair_cell_closed_grid_accepts_zero_or_k_safe_cells(spark: SparkSession) -> None:
    real = spark.createDataFrame(
        [("a", "x")] * 80
        + [("a", "y")] * 10
        + [("a", "z")] * 10
        + [("b", "x")] * 10
        + [("b", "y")] * 50
        + [("b", "z")] * 10,
        ["left", "right"],
    )

    violations = privacy._pair_cell_k_violations(_closed_pair_grid_profile().tables[0], real, 10)

    assert "t.left,right pair grid cells" not in violations


def test_pair_cell_closed_grid_includes_real_null_cells(spark: SparkSession) -> None:
    real = spark.createDataFrame(
        [("a", "x")] * 80 + [("b", "y")] * 50 + [(None, "z")] * 5,
        "left string, right string",
    )

    violations = privacy._pair_cell_k_violations(_closed_pair_grid_profile().tables[0], real, 10)

    assert violations["t.left,right pair grid cells"] == 1


@pytest.mark.parametrize("name", ["customers.email", "domain_3"])
def test_valid_substitution_domains_pass_closed_strings(
    real: dict[str, DataFrame], profile: Profile, name: str
) -> None:
    data = profile.model_dump(mode="json")
    data["substitution_domains"] = [
        {
            "name": name,
            "columns": ["customers.email"],
            "serialization_version": "v1",
        }
    ]
    with_domain = Profile.model_validate(data)
    assert privacy._unexpected_profile_strings(with_domain, real) == {}


@pytest.mark.parametrize(
    ("name", "columns", "suffix"),
    [
        ("customers.email", ["customers.email.alice@example.com"], ".columns[0]"),
    ],
)
def test_value_bearing_substitution_domain_fails_closed_strings(
    real: dict[str, DataFrame], profile: Profile, name: str, columns: list[str], suffix: str
) -> None:
    data = profile.model_dump(mode="json")
    data["substitution_domains"] = [{"name": name, "columns": columns, "serialization_version": "v1"}]
    unexpected = privacy._unexpected_profile_strings(profile, real, data=data)
    assert unexpected["unexpected_profile_string"] >= 1.0
    assert any(key.endswith(suffix) for key in unexpected if key.startswith("unexpected_profile_string:"))


def test_real_value_substitution_domain_name_fails_closed_strings(real: dict[str, DataFrame], profile: Profile) -> None:
    row = real["products"].select("sku").first()
    assert row is not None
    real_name = row[0]
    data = profile.model_dump(mode="json")
    data["substitution_domains"] = [{"name": real_name, "columns": ["customers.email"], "serialization_version": "v1"}]
    unexpected = privacy._unexpected_profile_strings(profile, real, data=data)
    assert any(
        key.endswith(".substitution_domains[0].name")
        for key in unexpected
        if key.startswith("unexpected_profile_string:")
    )
    assert "$.substitution_domains[0].name" not in privacy._structural_paths(data, real)


@pytest.fixture(scope="module")
def temporal_profile(real: dict[str, DataFrame]) -> Profile:
    profile = profile_tables(real, detect_pii=False)
    assert any(table.temporal_pairs for table in profile.tables)
    return profile


def _orders_pair(data: dict) -> dict:
    orders = next(t for t in data["tables"] if t["name"] == "orders")
    pair: dict = orders["temporal_pairs"][0]
    return pair


def test_valid_temporal_pairs_pass(real: dict[str, DataFrame], temporal_profile: Profile) -> None:
    assert privacy._unexpected_profile_strings(temporal_profile, real) == {}
    assert privacy._temporal_pair_k_violations(temporal_profile, real, temporal_profile.privacy.min_value_count) == {}


def test_sub_k_temporal_lag_interval_fails_the_guard(
    spark: SparkSession, real: dict[str, DataFrame], temporal_profile: Profile
) -> None:
    data = temporal_profile.model_dump(mode="json")
    pair = _orders_pair(data)
    lags = real["orders"].select(
        (
            F.unix_micros(F.col("ship_date").cast("timestamp")) - F.unix_micros(F.col("order_date").cast("timestamp"))
        ).alias("lag")
    )
    longest = lags.agg(F.max("lag")).first()
    assert longest is not None
    pair["lag_quantiles"][-1]["value"] = longest[0] + 1
    detail = _profile_check(spark, real, data)["profile.k_threshold"]
    assert detail.detail["orders.order_date->ship_date temporal lag"] == 1.0
    assert not detail.passed


@pytest.mark.parametrize(
    ("columns", "suffix"),
    [
        (["order_date", "fake_ts"], ".columns[1]"),
        (["order_date", "customer_id"], ".columns[1]"),
        (["signup_date", "ship_date"], ".columns[0]"),
    ],
)
def test_temporal_pair_columns_must_be_real_temporal_columns(
    real: dict[str, DataFrame], temporal_profile: Profile, columns: list[str], suffix: str
) -> None:
    data = temporal_profile.model_dump(mode="json")
    _orders_pair(data)["columns"] = columns
    unexpected = privacy._unexpected_profile_strings(temporal_profile, real, data=data)
    assert any(key.endswith(f".temporal_pairs[0]{suffix}") for key in unexpected)


def test_raw_timestamp_in_temporal_pair_fails_closed_strings(
    real: dict[str, DataFrame], temporal_profile: Profile
) -> None:
    data = temporal_profile.model_dump(mode="json")
    pair = _orders_pair(data)
    pair["lag_quantiles"][0]["value"] = "2024-01-03T00:00:00"
    pair["note"] = "2024-01-03T00:00:00"
    unexpected = privacy._unexpected_profile_strings(temporal_profile, real, data=data)
    assert any(key.endswith(".temporal_pairs[0].lag_quantiles[0].value") for key in unexpected)
    assert any(key.endswith(".temporal_pairs[0].note") for key in unexpected)


def test_partial_row_copying_is_detected(spark: SparkSession, real: dict[str, DataFrame], profile: Profile) -> None:
    synth = _independent(spark)
    copied = ["email", "signup_date", "country"]
    order = Window.orderBy("customer_id")
    kept = synth["customers"].drop(*copied).withColumn("__r", F.row_number().over(order))
    source = real["customers"].select(*copied, F.row_number().over(order).alias("__r"))
    synth["customers"] = kept.join(source, "__r").select(*real["customers"].columns)
    checks = {c.name: c for c in score_privacy(real, synth, profile, _retail_manifest()).checks}
    assert checks["customers.copy_rate_excess"].passed
    partial = checks["customers.partial_copy_rate_excess"]
    assert not partial.passed
    assert partial.value > 0.9
    assert partial.detail["failed_pairs"] >= 3


def _calendar_frames(spark: SparkSession) -> tuple[dict[str, DataFrame], dict[str, DataFrame], dict[str, DataFrame]]:
    """Returns real, holdout, and a synth that row-align-copies the calendar columns and leaks every token."""
    n = 300
    real = spark.createDataFrame(
        [(i, i % 7, (i % 12) + 1, f"tok-{i:04d}") for i in range(n)],
        "id int, dow int, moy int, token string",
    )
    holdout = spark.createDataFrame(
        [(i + 10_000, (i + 3) % 7, ((i + 5) % 12) + 1, f"hold-{i:04d}") for i in range(n)],
        "id int, dow int, moy int, token string",
    )
    synth = real.select(
        (F.col("id") + 20_000).alias("id"),
        "dow",
        "moy",
        "token",
    )
    frames = {"calendar": real}
    return frames, {"calendar": holdout}, {"calendar": synth}


def _calendar_manifest(*, privacy_role: Literal["calendar"] | None) -> Manifest:
    return Manifest(
        dataset="calendar_fixture",
        tier="xs",
        structure_seed=0,
        description="Finite calendar dimension fixture for privacy_role skipping.",
        tables=(
            Table(
                name="calendar",
                row_count=300,
                primary_key=("id",),
                privacy_role=privacy_role,
                columns=(
                    Column(name="id", type="int", unique=True),
                    Column(name="dow", type="int"),
                    Column(name="moy", type="int"),
                    Column(name="token", type="string", privacy="secret"),
                ),
            ),
        ),
    )


def test_calendar_privacy_role_skips_row_copy_but_keeps_value_leaks(spark: SparkSession) -> None:
    real, holdout, synth = _calendar_frames(spark)
    profile = profile_tables(real, detect_pii=False)
    failing = score_privacy(real, synth, profile, _calendar_manifest(privacy_role=None), holdout=holdout)
    checks = {c.name: c for c in failing.checks}
    assert not checks["calendar.partial_copy_rate_excess"].passed
    assert "calendar.copy_rate_excess" in checks
    assert "calendar.dcr_ratio" in checks
    assert failing.skipped_calendar_tables == []
    assert not checks["calendar.token.value_leak_rate_excess"].passed
    assert not failing.passed

    skipped = score_privacy(real, synth, profile, _calendar_manifest(privacy_role="calendar"), holdout=holdout)
    names = {c.name for c in skipped.checks}
    assert skipped.skipped_calendar_tables == ["calendar"]
    assert not any(name.endswith(privacy.COPY_CHECKS) for name in names)
    assert "calendar.token.value_leak_rate_excess" in names
    assert not {c.name: c for c in skipped.checks}["calendar.token.value_leak_rate_excess"].passed
    assert not skipped.passed


def test_dcr_weights_each_column_at_most_about_one() -> None:
    reference = pd.DataFrame({"n": [0.0, 1.0, 2.0, 3.0], "c": ["a", "b", "a", "b"], "s": ["x1", "x2", "x3", "x4"]})
    kinds = {"n": "numeric", "c": "categorical", "s": "string"}
    encoder = stats.Encoder(reference, kinds, 20)
    row = reference.iloc[[0]]
    flipped = row.assign(c="b")
    distance = privacy._closest(encoder, flipped, row)
    assert distance[0] == pytest.approx(1.0)
    renamed = row.assign(s="zz")
    one_string = privacy._closest(encoder, renamed, row)[0] ** 2
    assert 1.0 <= one_string <= 2.0 + 1e-9
    shifted = row.assign(n=2.0)
    assert privacy._closest(encoder, shifted, row)[0] == pytest.approx(0.5)


def test_literal_split_across_groups_fails_structural_on_sensitive(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    email = real["customers"].orderBy("customer_id").collect()[0]["email"]
    local, domain = email.split("@")
    patterns = [
        "".join(f"({c})" for c in local[:4]) + r"[a-z.0-9]{0,30}@" + re.escape(domain),
        f"({email[0]}|{email[0].upper()})" + "".join(f"({c})" if c.isalnum() else re.escape(c) for c in email[1:]),
    ]
    for pattern in patterns:
        leaky = _with_patterns(profile, "customers", "email", [pattern])
        score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
        detail = {c.name: c for c in score.checks}
        assert detail["profile.sensitive_value_leaks"].detail["sensitive_pattern_not_generalized"] >= 1.0, pattern
        assert not score.passed


def test_generalized_sensitive_pattern_and_shared_sku_literal_pass(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    broad = _with_patterns(profile, "customers", "email", [r"[^\s]+"])
    # Non-sensitive SKU: a short shared punctuation literal is below min_literal_len and the language is large.
    broad = _with_patterns(broad, "products", "sku", [r"[A-Z]{3}-\d{4}"])
    score = score_privacy(real, _independent(spark), broad, _retail_manifest())
    assert score.passed, [c for c in score.checks if not c.passed]


def _country_counts(real: dict[str, DataFrame]) -> dict[str, int]:
    return {r["country"]: int(r["count"]) for r in real["customers"].groupBy("country").count().collect()}


def _status_counts(real: dict[str, DataFrame]) -> dict[str, int]:
    return {r["status"]: int(r["count"]) for r in real["orders"].groupBy("status").count().collect()}


def _with_conditioning(profile: Profile, real: dict[str, DataFrame]) -> Profile:
    """Returns a profile with k-safe orders→customers conditioning on country/status."""
    data = profile.model_dump(mode="json")
    countries = _country_counts(real)
    statuses = _status_counts(real)
    k = profile.privacy.min_value_count
    customers = next(t for t in data["tables"] if t["name"] == "customers")
    orders = next(t for t in data["tables"] if t["name"] == "orders")
    country_col = next(c for c in customers["columns"] if c["name"] == "country")
    status_col = next(c for c in orders["columns"] if c["name"] == "status")
    chosen_country = next(v for v, c in sorted(countries.items(), key=lambda item: -item[1]) if c >= k)
    chosen_status = next(v for v, c in sorted(statuses.items(), key=lambda item: -item[1]) if c >= k)
    country_n = countries[chosen_country]
    status_n = statuses[chosen_status]
    country_col["string"] = {
        **(country_col.get("string") or {}),
        "top_values": [{"value": chosen_country, "frequency": country_n / customers["row_count"]}],
    }
    status_col["string"] = {
        **(status_col.get("string") or {}),
        "top_values": [{"value": chosen_status, "frequency": status_n / orders["row_count"]}],
    }
    data["relationships"] = [
        {
            "child_table": "orders",
            "child_columns": ["customer_id"],
            "parent_table": "customers",
            "parent_columns": ["customer_id"],
            "coverage": 1.0,
            "conditioning": {
                "parent_column": "country",
                "child_column": "status",
                "cells": [
                    {
                        "parent_value": chosen_country,
                        "parent_count": country_n,
                        "fan_out": {"mean": 2.0, "contributing_parents": country_n, "stddev": 0.5},
                        "child_values": [{"value": chosen_status, "count": status_n, "parent_count": country_n}],
                    }
                ],
            },
        }
    ]
    return Profile.model_validate(data)


def test_safe_conditioning_passes_privacy_guard(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    conditioned = _with_conditioning(profile, real)
    assert privacy._unexpected_profile_strings(conditioned, real) == {}
    dump = conditioned.model_dump(mode="json")
    structural = privacy._structural_paths(dump, real)
    assert any(p.endswith(".conditioning.parent_column") for p in structural)
    assert any(p.endswith(".conditioning.child_column") for p in structural)
    assert not any(".parent_value" in p or ".child_values[" in p for p in structural)
    score = score_privacy(real, _independent(spark), conditioned, _retail_manifest())
    assert score.passed, [c for c in score.checks if not c.passed]


def test_conditioning_fake_column_fails_closed_strings(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    safe = _with_conditioning(profile, real)
    data = safe.model_dump(mode="json")
    data["relationships"][0]["conditioning"]["parent_column"] = "not_a_real_column"
    unexpected = privacy._unexpected_profile_strings(safe, real, data=data)
    assert unexpected["unexpected_profile_string"] >= 1.0
    assert any(
        key.endswith(".conditioning.parent_column")
        for key in unexpected
        if key.startswith("unexpected_profile_string:")
    )
    structural = privacy._structural_paths(data, real)
    assert not any(p.endswith(".conditioning.parent_column") for p in structural)


def test_conditioning_planted_sensitive_value_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    email = real["customers"].orderBy("customer_id").collect()[0]["email"]
    data = _with_conditioning(profile, real).model_dump(mode="json")
    cell = data["relationships"][0]["conditioning"]["cells"][0]
    cell["parent_value"] = email
    customers = next(t for t in data["tables"] if t["name"] == "customers")
    country = next(c for c in customers["columns"] if c["name"] == "country")
    country["string"]["top_values"] = [{"value": email, "frequency": 1.0}]
    leaky = Profile.model_validate(data)
    score = score_privacy(real, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert not detail["profile.sensitive_value_leaks"].passed
    assert not score.passed


def test_conditioning_sub_k_cell_fails_k_threshold(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    data = _with_conditioning(profile, real).model_dump(mode="json")
    customers = next(t for t in data["tables"] if t["name"] == "customers")
    country = next(c for c in customers["columns"] if c["name"] == "country")
    rare = "ZZ"
    k = profile.privacy.min_value_count
    country["string"]["top_values"] = [{"value": rare, "frequency": max(k, 10) / customers["row_count"]}]
    cell = data["relationships"][0]["conditioning"]["cells"][0]
    cell["parent_value"] = rare
    cell["parent_count"] = k
    cell["fan_out"]["contributing_parents"] = k
    cell["child_values"][0]["parent_count"] = k
    planted = real["customers"].withColumn(
        "country",
        F.when(F.row_number().over(Window.orderBy("customer_id")) == 1, F.lit(rare)).otherwise(F.col("country")),
    )
    frames = {**real, "customers": planted}
    leaky = Profile.model_validate(data)
    score = score_privacy(frames, _independent(spark), leaky, _retail_manifest())
    detail = {c.name: c for c in score.checks}
    assert not detail["profile.k_threshold"].passed
    assert any("conditioning" in key for key in detail["profile.k_threshold"].detail)
    assert not score.passed


def test_conditioning_unpublished_value_fails_validation(real: dict[str, DataFrame], profile: Profile) -> None:
    data = _with_conditioning(profile, real).model_dump(mode="json")
    data["relationships"][0]["conditioning"]["cells"][0]["parent_value"] = "unpublished-country"
    with pytest.raises(ValidationError):
        Profile.model_validate(data)


def _bin_conditioning_profile(
    *,
    edges: list[int],
    generalized_outer_edges: bool,
    parent_count: int,
    k: int = 2,
    first_bin: bool = False,
) -> Profile:
    """Minimal profile with one parent_bin conditioning cell on a histogram bin.

    Attaches conditioning via `model_copy` so the guard can be tested independently of the feat-tip
    `zip(..., strict=True)` histogram-bin check (fixed in rsi-0018).
    """
    lower, upper = (edges[0], edges[1]) if first_bin else (edges[-2], edges[-1])
    encoded = [str(edge) for edge in edges]
    bins = len(edges) - 1
    counts = [parent_count] + [2] * (bins - 1) if first_bin else [2] * (bins - 1) + [parent_count]
    base = Profile.model_validate(
        {
            "spec_version": "0.4.0",
            "created_at": "2024-01-01T00:00:00Z",
            "engine": {"name": "pyspark", "version": "4.0.0"},
            "privacy": {"min_value_count": k},
            "tables": [
                {
                    "name": "parent",
                    "row_count": parent_count + 2,
                    "columns": [
                        {
                            "name": "id",
                            "logical_type": "int64",
                            "source_type": "bigint",
                            "nullable": False,
                            "null_fraction": 0.0,
                        },
                        {
                            "name": "bucket",
                            "logical_type": "int64",
                            "source_type": "bigint",
                            "nullable": False,
                            "null_fraction": 0.0,
                            "numeric": {
                                "histogram": {
                                    "edges": encoded,
                                    "counts": counts,
                                    "generalized_outer_edges": generalized_outer_edges,
                                }
                            },
                        },
                    ],
                    "primary_key": {"columns": ["id"], "confidence": 1.0},
                },
                {
                    "name": "child",
                    "row_count": parent_count,
                    "columns": [
                        {
                            "name": "parent_id",
                            "logical_type": "int64",
                            "source_type": "bigint",
                            "nullable": False,
                            "null_fraction": 0.0,
                        }
                    ],
                },
            ],
        }
    )
    cell = ConditioningCell(
        parent_bin=ConditioningBin(lower=str(lower), upper=str(upper)),
        parent_count=parent_count,
        fan_out=ConditionedFanOutStats(mean=1.0, contributing_parents=parent_count, stddev=0.0),
    )
    relationship = Relationship(
        child_table="child",
        child_columns=["parent_id"],
        parent_table="parent",
        parent_columns=["id"],
        coverage=1.0,
        conditioning=RelationshipConditioning(parent_column="bucket", cells=[cell]),
    )
    return base.model_copy(update={"relationships": [relationship]})


def test_conditioning_histogram_bin_last_edge_and_missing_column(spark: SparkSession) -> None:
    """Last-bin cells count the inclusive edge; generalized outer edges stay unbounded; missing columns fail closed."""
    k = 2
    # Exact last edge: value == upper must count in the last bin.
    exact = _bin_conditioning_profile(edges=[0, 10, 20], generalized_outer_edges=False, parent_count=3, k=k)
    parents = spark.createDataFrame([(i, 20 if i < 3 else 5) for i in range(5)], "id long, bucket long")
    children = spark.createDataFrame([(i,) for i in range(3)], "parent_id long")
    assert privacy._conditioning_k_violations(exact, {"parent": parents, "child": children}, k) == {}

    # Generalized last edge lies above the data; unbounded-above counting still covers the cell.
    generalized = _bin_conditioning_profile(edges=[0, 10, 30], generalized_outer_edges=True, parent_count=3, k=k)
    wide = spark.createDataFrame([(i, 12 + i) for i in range(3)] + [(3, 5), (4, 5)], "id long, bucket long")
    assert privacy._conditioning_k_violations(generalized, {"parent": wide, "child": children}, k) == {}

    # A value past the published upper still counts when outer edges are generalized (no false under-count).
    past = spark.createDataFrame([(0, 12), (1, 35), (2, 35), (3, 5), (4, 5)], "id long, bucket long")
    assert privacy._conditioning_k_violations(generalized, {"parent": past, "child": children}, k) == {}

    # Generalized first bin is unbounded below so values under the published lower edge still count.
    first = _bin_conditioning_profile(
        edges=[10, 20, 30], generalized_outer_edges=True, parent_count=3, k=k, first_bin=True
    )
    low = spark.createDataFrame([(0, -1), (1, 0), (2, 15), (3, 25), (4, 25)], "id long, bucket long")
    assert privacy._conditioning_k_violations(first, {"parent": low, "child": children}, k) == {}

    missing = privacy._conditioning_k_violations(exact, {"parent": parents.drop("bucket"), "child": children}, k)
    assert missing and all("conditioning" in key for key in missing)


def test_dcr_collects_full_synth_rows_before_projecting(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """DCR must hash full synth rows; projecting to shared columns first reintroduces the sampling bias."""
    n = 400
    real_pdf = pd.DataFrame({"id": np.arange(n), "group": np.arange(n) % 4, "value": np.linspace(0, 1, n)})
    synth_pdf = real_pdf.assign(noise=np.arange(n) * 0.01)
    holdout_pdf = real_pdf.iloc[::-1].reset_index(drop=True)
    truth = Table(
        name="t",
        row_count=n,
        columns=(
            Column(name="id", type="bigint", unique=True),
            Column(name="group", type="bigint"),
            Column(name="value", type="double"),
        ),
    )
    seen: list[list[str]] = []
    real_collect = privacy.collect

    def wrapped(df: DataFrame, truth: Table | None, rows: int, cap: int, seed: int) -> object:
        seen.append(list(df.columns))
        return real_collect(df, truth, rows, cap, seed)

    monkeypatch.setattr(privacy, "collect", wrapped)
    real_df = spark.createDataFrame(real_pdf)
    synth_df = spark.createDataFrame(synth_pdf)
    holdout_df = spark.createDataFrame(holdout_pdf)
    check = privacy._dcr(
        truth, real_df, synth_df, holdout_df, seed=0, config=load_config(), shared=["id", "group", "value"]
    )
    assert check.name.endswith(".dcr_ratio")
    # collect order: real, synth, holdout — synth must still include the non-shared column.
    assert any("noise" in cols for cols in seen), seen


def _collision(
    real: dict[str, DataFrame], profile: Profile, email: str | None = None
) -> tuple[dict[str, DataFrame], dict, str]:
    """Returns real frames whose first customer's email is a k-safe `orders.status` value published as a top value."""
    k = profile.privacy.min_value_count
    status = next(v for v, n in sorted(_status_counts(real).items(), key=lambda i: -i[1]) if n >= k and len(v) >= 5)
    planted = real["customers"].withColumn(
        "email",
        F.when(F.row_number().over(Window.orderBy("customer_id")) == 1, F.lit(email or status)).otherwise(
            F.col("email")
        ),
    )
    data = profile.model_dump(mode="json")
    orders = next(t for t in data["tables"] if t["name"] == "orders")
    column = next(c for c in orders["columns"] if c["name"] == "status")
    column["string"] = {**(column.get("string") or {}), "top_values": [{"value": status, "frequency": 0.5}]}
    return {**real, "customers": planted}, data, status


def _profile_check(spark: SparkSession, frames: dict[str, DataFrame], data: dict) -> dict:
    score = score_privacy(frames, _independent(spark), Profile.model_validate(data), _retail_manifest())
    return {c.name: c for c in score.checks}


def test_k_safe_cross_column_collision_is_excused(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    frames, data, _ = _collision(real, profile)
    detail = _profile_check(spark, frames, data)
    for name in ("profile.sensitive_value_leaks", "profile.k_threshold"):
        assert detail[name].passed, detail[name].detail
        assert detail[name].detail[privacy.EXCUSED] >= 1.0
    assert detail["profile.sensitive_value_leaks"].detail[privacy.EXCUSED] >= 2.0


def test_k_safe_numeric_atom_is_a_value_leak_candidate(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    k = profile.privacy.min_value_count
    row = real["order_items"].groupBy("quantity").count().where(F.col("count") >= k).orderBy(F.desc("count")).first()
    assert row is not None
    literal = str(row["quantity"])
    data = profile.model_dump(mode="json")
    items = next(t for t in data["tables"] if t["name"] == "order_items")
    column = next(c for c in items["columns"] if c["name"] == "quantity")
    column["numeric"] = {**(column.get("numeric") or {}), "top_values": [{"value": int(literal), "frequency": 0.5}]}

    candidate = Profile.model_validate(data)
    candidates = privacy._build_candidate_set(candidate, {}, load_config())
    expected_path = next(item.path for item in candidates.exacts if item.text == literal)

    assert expected_path.endswith(".numeric.top_values[0].value")
    assert privacy._is_literal_audit_path(expected_path)


def test_numeric_atom_guard_audits_real_k_extremes_and_sensitivity(spark: SparkSession) -> None:
    frame = spark.createDataFrame([(1,)] * 9 + [(2,)] * 11, "n int")
    column = ColumnProfile(
        name="n",
        logical_type=LogicalType.INT32,
        source_type="int",
        nullable=False,
        null_fraction=0.0,
        numeric=NumericStats(top_values=[NumericValueFrequency(value=1, frequency=0.5)]),
    )
    candidate = Profile(
        spec_version="0.5.0",
        created_at="2026-01-01T00:00:00Z",
        engine=EngineInfo(name="test", version="1"),
        privacy=PrivacyPolicy(extremes=ValueTreatment.SUPPRESSED),
        tables=[TableProfile(name="t", row_count=20, columns=[column])],
    )

    violations = privacy._k_violations(candidate, {"t": frame}, {}, 0, load_config(), {("t", "n")})

    assert violations["t.n numeric top_values"] == 1.0
    assert violations["t.n suppressed numeric extremes"] == 1.0
    assert violations["t.n sensitive numeric top_values"] == 1.0


@pytest.mark.parametrize(
    ("schema", "kind", "atom"),
    [
        ("n float", LogicalType.FLOAT32, 4.170000076293945),
        ("n double", LogicalType.FLOAT64, 4.17),
        ("n decimal(12,4)", LogicalType.DECIMAL, "4.1700"),
    ],
)
def test_numeric_atom_guard_compares_in_real_spark_type(
    spark: SparkSession, schema: str, kind: LogicalType, atom: object
) -> None:
    value = Decimal("4.1700") if kind == LogicalType.DECIMAL else 4.17
    kwargs = {"precision": 12, "scale": 4} if kind == LogicalType.DECIMAL else {}
    column = ColumnProfile(
        name="n",
        logical_type=kind,
        source_type=schema.removeprefix("n "),
        nullable=False,
        null_fraction=0.0,
        numeric=NumericStats(top_values=[NumericValueFrequency(value=atom, frequency=0.5)]),
        **kwargs,
    )
    candidate = Profile(
        spec_version="0.6.0",
        created_at="2026-01-01T00:00:00Z",
        engine=EngineInfo(name="test", version="1"),
        privacy=PrivacyPolicy(),
        tables=[TableProfile(name="t", row_count=20, columns=[column])],
    )

    other = Decimal("9.0000") if kind == LogicalType.DECIMAL else 9.0
    safe = spark.createDataFrame([(value,)] * 10 + [(other,)] * 10, schema)
    rare = spark.createDataFrame([(value,)] * 9 + [(other,)] * 11, schema)

    assert "t.n numeric top_values" not in privacy._k_violations(candidate, {"t": safe}, {}, 0, load_config(), set())
    violations = privacy._k_violations(candidate, {"t": rare}, {}, 0, load_config(), set())
    assert violations["t.n numeric top_values"] == 1.0


def test_collision_with_a_sub_k_literal_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    email = real["customers"].orderBy("customer_id").collect()[0]["email"]
    frames, data, _ = _collision(real, profile, email)
    orders = next(t for t in data["tables"] if t["name"] == "orders")
    column = next(c for c in orders["columns"] if c["name"] == "status")
    column["string"]["top_values"] = [{"value": email, "frequency": 0.5}]
    planted = real["orders"].withColumn(
        "status",
        F.when(F.row_number().over(Window.orderBy("order_id")) == 1, F.lit(email)).otherwise(F.col("status")),
    )
    detail = _profile_check(spark, {**frames, "orders": planted}, data)
    leaks = detail["profile.sensitive_value_leaks"]
    assert not leaks.passed
    assert any(k.startswith("sensitive_value_in_profile:customers.email:") and "top_values" in k for k in leaks.detail)
    assert privacy.EXCUSED not in leaks.detail


def test_collision_in_a_pattern_fails(spark: SparkSession, real: dict[str, DataFrame], profile: Profile) -> None:
    frames, data, status = _collision(real, profile)
    orders = next(t for t in data["tables"] if t["name"] == "orders")
    column = next(c for c in orders["columns"] if c["name"] == "status")
    column["string"]["patterns"] = [{"regex": re.escape(status), "coverage": 0.5}]
    leaks = _profile_check(spark, frames, data)["profile.sensitive_value_leaks"]
    assert not leaks.passed
    assert any(k.startswith("sensitive_value_in_profile:customers.email:") and "patterns" in k for k in leaks.detail)


def test_collision_with_the_sensitive_columns_own_top_value_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    frames, data, status = _collision(real, profile)
    customers = next(t for t in data["tables"] if t["name"] == "customers")
    column = next(c for c in customers["columns"] if c["name"] == "email")
    column["string"] = {**(column.get("string") or {}), "top_values": [{"value": status, "frequency": 0.1}]}
    leaks = _profile_check(spark, frames, data)["profile.sensitive_value_leaks"]
    assert not leaks.passed
    own = f"sensitive_value_in_profile:customers.email:$.tables[{data['tables'].index(customers)}].columns["
    assert any(k.startswith(own) and "top_values" in k for k in leaks.detail)


def _status_top_values(data: dict, values: list[str]) -> None:
    orders = next(t for t in data["tables"] if t["name"] == "orders")
    column = next(c for c in orders["columns"] if c["name"] == "status")
    column["string"]["top_values"] = [{"value": v, "frequency": 0.1} for v in values]


def _k_safe_statuses(real: dict[str, DataFrame], profile: Profile) -> list[str]:
    k = profile.privacy.min_value_count
    return [v for v, n in sorted(_status_counts(real).items(), key=lambda i: -i[1]) if n >= k and len(v) >= 5]


def test_substring_of_a_k_safe_literal_is_excused(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    _, _, status = _collision(real, profile)
    frames, data, _ = _collision(real, profile, status[:-1])
    detail = _profile_check(spark, frames, data)
    for name in ("profile.sensitive_value_leaks", "profile.k_threshold"):
        assert detail[name].passed, detail[name].detail
        assert detail[name].detail[privacy.EXCUSED] >= 1.0


def test_span_across_adjacent_k_safe_literals_is_excused(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    first, second = _k_safe_statuses(real, profile)[:2]
    frames, data, _ = _collision(real, profile, first[-3:] + second[:3])
    _status_top_values(data, [first, second])
    detail = _profile_check(spark, frames, data)
    for name in ("profile.sensitive_value_leaks", "profile.k_threshold"):
        assert detail[name].passed, detail[name].detail
        assert detail[name].detail[privacy.EXCUSED] >= 1.0


def test_span_touching_a_non_safe_string_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    status = _k_safe_statuses(real, profile)[0]
    frames, data, _ = _collision(real, profile, status[-3:] + "zq")
    _status_top_values(data, [status, "zqzq"])
    leaks = _profile_check(spark, frames, data)["profile.sensitive_value_leaks"]
    assert not leaks.passed
    assert leaks.detail["sensitive_value_in_profile:customers.email:$"] == 1.0


def test_substring_of_a_sub_k_literal_fails(spark: SparkSession, real: dict[str, DataFrame], profile: Profile) -> None:
    frames, data, status = _collision(real, profile)
    _status_top_values(data, [status + "zq"])
    leaks = _profile_check(spark, frames, data)["profile.sensitive_value_leaks"]
    assert not leaks.passed
    assert any(k.startswith("sensitive_value_in_profile:customers.email:") and "top_values" in k for k in leaks.detail)


def test_substring_of_the_sensitive_columns_own_top_value_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    _, _, status = _collision(real, profile)
    frames, data, _ = _collision(real, profile, status[:-1])
    customers = next(t for t in data["tables"] if t["name"] == "customers")
    column = next(c for c in customers["columns"] if c["name"] == "email")
    column["string"] = {**(column.get("string") or {}), "top_values": [{"value": status, "frequency": 0.1}]}
    leaks = _profile_check(spark, frames, data)["profile.sensitive_value_leaks"]
    assert not leaks.passed
    own = f"sensitive_value_in_profile:customers.email:$.tables[{data['tables'].index(customers)}].columns["
    assert any(k.startswith(own) and "top_values" in k for k in leaks.detail)


def test_collision_spanning_adjacent_profile_strings_fails(
    spark: SparkSession, real: dict[str, DataFrame], profile: Profile
) -> None:
    frames, data, status = _collision(real, profile)
    products = next(t for t in data["tables"] if t["name"] == "products")
    sku = next(c for c in products["columns"] if c["name"] == "sku")
    halves = [status[:3], status[3:]]
    sku["string"] = {**(sku.get("string") or {}), "top_values": [{"value": h, "frequency": 0.1} for h in halves]}
    leaks = _profile_check(spark, frames, data)["profile.sensitive_value_leaks"]
    assert not leaks.passed
    assert leaks.detail["sensitive_value_in_profile:customers.email:$"] == 1.0
    assert leaks.detail[privacy.EXCUSED] >= 1.0


def test_in_profile_text_ignores_only_whole_safe_literals() -> None:
    safe = {"$.a": "monday"}
    alone = {"a": "Monday", "b": "x"}
    assert not privacy._in_profile_text("monday", privacy._profile_text(alone), safe)
    assert privacy._in_profile_text("monday", privacy._profile_text(alone), {})
    assert privacy._in_profile_text("monday", privacy._profile_text({**alone, "c": "Mon", "d": "day"}), safe)
    assert privacy._in_profile_text("monday", privacy._profile_text({**alone, "c": "Mondays"}), safe)
    assert privacy._in_profile_text("monday", privacy._profile_text({**alone, "c": "Monday"}), safe)


def test_in_profile_text_ignores_text_wholly_inside_safe_literals() -> None:
    safe = {"$.a": "mondays", "$.b": "tuesday"}
    labels = {"a": "Mondays", "b": "Tuesday"}
    assert not privacy._in_profile_text("onday", privacy._profile_text(labels), safe)
    assert not privacy._in_profile_text("daystue", privacy._profile_text(labels), safe)
    assert privacy._in_profile_text("daystue", privacy._profile_text(labels), {"$.a": "mondays"})
    assert privacy._in_profile_text("dayx", privacy._profile_text({**labels, "c": "x"}), safe)
    assert privacy._in_profile_text("onday", privacy._profile_text({**labels, "c": "Ondays"}), safe)


def test_in_profile_text_fails_escapes_decoded_across_string_boundaries() -> None:
    safe = {"$.a": "mon%6", "$.c": "4aya", "$.d": "u0064aya"}
    assert privacy._in_profile_text("monday", privacy._profile_text({"a": "Mon%6", "b": "4ay"}), safe)
    split = {"e": "\\xZ", "b": "xx%6", "c": "4aya", "d": "\\u0064aya"}
    assert privacy._in_profile_text("daya", privacy._profile_text(split), safe)


def test_in_profile_text_ignores_a_safe_span_that_decodes_cleanly() -> None:
    safe = {"$.a": "mon%64", "$.b": "ay"}
    assert not privacy._in_profile_text("onday", privacy._profile_text({"a": "Mon%64", "b": "ay", "c": "x"}), safe)
