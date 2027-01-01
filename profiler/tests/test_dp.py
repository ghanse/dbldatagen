"""zCDP accounting, keyed discrete Gaussian noise, and dp-mode profile validation (rsi-0031)."""

from __future__ import annotations

import math
import random
import statistics
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dbldatagen_profiler.dp import (
    DEFAULT_WEIGHTS,
    FAMILIES,
    MIN_SIGMA,
    Accountant,
    NoiseSource,
    Selection,
    epsilon_from_rho,
    gaussian_sigma,
    rho_from_epsilon,
    selection_threshold,
)
from dbldatagen_profiler.dp.noise import _sigma2
from dbldatagen_profiler.model import DpUnit, FamilyWeight, PrivacyPolicy, UnitColumn, load_profile
from dbldatagen_profiler.model.profile import dp_sensitivity


_KEY = b"dp-unit-test-key".ljust(32, b"#")
# One fixed-domain mechanism per family, for driving the accountant directly.
_MECHANISM = {
    "counts": "rows",
    "distributions": "shape",
    "top_values": "top_values",
    "patterns": "patterns",
    "dependencies": "cramers_v",
    "relationships": "orphans",
}


def _gaussian(accountant: Accountant, name: str, sensitivity: float) -> float:
    family = accountant._shares[name][0] if name in accountant._shares else "counts"
    parent = "p" if family == "relationships" else None
    return accountant.gaussian(name, sensitivity, table="t", mechanism=_MECHANISM[family], parent_table=parent)


def _select(accountant: Accountant, name: str, sensitivity: float, keys: int, count: float) -> Selection:
    family = accountant._shares[name][0]
    return accountant.select(name, sensitivity, table="t", mechanism=_MECHANISM[family], max_keys=keys, max_count=count)


def test_rho_and_epsilon_follow_bun_steinke() -> None:
    delta = 1e-6
    for epsilon in (0.1, 1.0, 4.0, 16.0):
        rho = rho_from_epsilon(epsilon, delta)
        assert epsilon_from_rho(rho, delta) == pytest.approx(epsilon, rel=1e-12)
        assert rho == pytest.approx((math.sqrt(epsilon + math.log(1 / delta)) - math.sqrt(math.log(1 / delta))) ** 2)
    assert epsilon_from_rho(0.5, 1e-5) == pytest.approx(0.5 + 2 * math.sqrt(0.5 * math.log(1e5)))


def test_gaussian_sigma_and_selection_threshold() -> None:
    assert gaussian_sigma(0.01, 3.0) == pytest.approx(3.0 / math.sqrt(0.02))
    assert gaussian_sigma(1e6, 1.0) == MIN_SIGMA
    assert selection_threshold(10.0, 1e-6, 1, 1) == pytest.approx(1 + 10.0 * math.sqrt(2 * math.log(1e6)))
    assert selection_threshold(10.0, 1e-6, 4, 4, min_count=10) == pytest.approx(
        9 + 4 + 10.0 * math.sqrt(2 * math.log(4e6))
    )


@pytest.mark.parametrize("seed", range(25))
def test_accountant_never_exceeds_rho(seed: int) -> None:
    rng = random.Random(seed)
    families = rng.sample(FAMILIES, rng.randint(1, len(FAMILIES)))
    weights = {family: rng.choice([0.0, rng.random(), 1.0]) for family in FAMILIES}
    weights[families[0]] = 1.0
    selections = rng.randint(0, 20)
    accountant = Accountant(
        rng.uniform(0.1, 10), 10 ** -rng.uniform(3, 9), families=families, selections=selections, weights=weights
    )
    left = selections
    for family in families:
        if not accountant.funded(family):
            with pytest.raises(ValueError, match="no budget"):
                accountant.split(family, [(f"{family}:x", 1.0)])
            continue
        items = [(f"{family}:{index}", rng.uniform(0.1, 3)) for index in range(rng.randint(0, 30))]
        accountant.split(family, items)
        for name, _ in items:
            if rng.random() < 0.2:
                continue  # an unreleased share stays unspent
            if left and family in {"top_values", "patterns"} and rng.random() < 0.5:
                _select(accountant, name, rng.uniform(0.5, 4), rng.randint(1, 4), rng.randint(1, 4))
                left -= 1
            else:
                _gaussian(accountant, name, rng.uniform(0.5, 2000))
            with pytest.raises(ValueError, match="already released"):
                accountant.gaussian(name, 1.0, table="t", mechanism=_MECHANISM[family])
    assert accountant.rho_spent <= accountant.rho * (1 + 1e-9)
    assert accountant.epsilon_spent <= accountant.epsilon * (1 + 1e-9)
    assert accountant.delta_spent <= accountant.delta * (1 + 1e-9)
    assert sum(release.rho for release in accountant.releases) == pytest.approx(accountant.rho_spent)


def test_full_release_spends_the_whole_budget() -> None:
    accountant = Accountant(1.0, 1e-6, families=FAMILIES, selections=0)
    for family in FAMILIES:
        accountant.split(family, [(f"{family}:a", 1.0), (f"{family}:b", 3.0)])
        for name in (f"{family}:a", f"{family}:b"):
            _gaussian(accountant, name, 1.0)
    assert accountant.rho_spent == pytest.approx(accountant.rho)
    assert accountant.epsilon_spent == pytest.approx(1.0)
    assert accountant.delta_spent == pytest.approx(1e-6)
    shares = {release.name: release.rho for release in accountant.releases}
    assert shares["counts:b"] == pytest.approx(3 * shares["counts:a"])
    assert sum(shares[f"distributions:{part}"] for part in "ab") == pytest.approx(
        accountant.rho * DEFAULT_WEIGHTS["distributions"] / sum(DEFAULT_WEIGHTS.values())
    )


def test_accountant_rejects_misuse() -> None:
    accountant = Accountant(1.0, 1e-6, families={"counts"}, selections=1)
    accountant.split("counts", [("a", 1.0), ("b", 1.0)])
    with pytest.raises(ValueError, match="already split"):
        accountant.split("counts", [("c", 1.0)])
    accountant.select("a", 1.0, table="t", mechanism="rows", max_keys=1, max_count=1)
    with pytest.raises(ValueError, match="no partition-selection release is left"):
        accountant.select("b", 1.0, table="t", mechanism="rows", max_keys=1, max_count=1)
    with pytest.raises(ValueError, match="does not belong to the family"):
        accountant.gaussian("b", 1.0, table="t", mechanism="shape")
    with pytest.raises(ValueError, match="unknown statistic families"):
        Accountant(1.0, 1e-6, families={"nope"}, selections=0)
    with pytest.raises(ValueError, match="positive budget weight"):
        Accountant(1.0, 1e-6, families={"counts"}, selections=0, weights={"counts": 0.0})


@pytest.mark.parametrize("sensitivity", [1.0, 2.0, 1024 * math.sqrt(6)])
def test_noise_scale_matches_sensitivity_and_budget(sensitivity: float) -> None:
    """Over many runs with a test key, the empirical noise matches `sensitivity / sqrt(2 * rho)`."""
    accountant = Accountant(2.0, 1e-6, families={"counts"}, selections=0)
    accountant.split("counts", [("x", 1.0)])
    sigma = _gaussian(accountant, "x", sensitivity)
    assert sigma == pytest.approx(sensitivity / math.sqrt(2 * accountant.rho))
    release = accountant.releases[0]
    exact = Fraction.from_float(sensitivity) ** 2 / (2 * Fraction.from_float(sigma) ** 2)
    assert Fraction.from_float(release.rho) >= exact and release.rho == pytest.approx(float(exact), rel=1e-12)
    assert _sigma2(sigma) == Fraction.from_float(sigma) ** 2
    draws = NoiseSource(_KEY).gaussian("x", sigma, 20_000)
    assert abs(statistics.fmean(draws)) < 4 * sigma / math.sqrt(len(draws))
    assert statistics.pstdev(draws) == pytest.approx(sigma, rel=0.03)


def test_noise_is_keyed_and_streams_are_single_use() -> None:
    first = NoiseSource(_KEY)
    assert first.gaussian("a", 5.0, 50) == NoiseSource(_KEY).gaussian("a", 5.0, 50)
    assert first.gaussian("b", 5.0, 50) != NoiseSource(_KEY).gaussian("a", 5.0, 50)
    assert NoiseSource(b"x" * 32).gaussian("a", 5.0, 50) != NoiseSource(_KEY).gaussian("a", 5.0, 50)
    with pytest.raises(ValueError, match="already used"):
        first.gaussian("a", 5.0, 1)
    keyed = NoiseSource(_KEY).keyed("k", 5.0, ["x", "y", "z"])
    assert keyed == NoiseSource(_KEY).keyed("k", 5.0, ["z", "y", "x"])
    assert NoiseSource().gaussian("a", 5.0, 20) != NoiseSource().gaussian("a", 5.0, 20)
    with pytest.raises(ValueError, match="at least 32 bytes"):
        NoiseSource(b"short")
    assert _KEY.decode() not in repr(NoiseSource(_KEY))


@pytest.mark.parametrize(("max_rows", "delta"), [(1, 0.05), (3, 0.05), (1, 0.005)])
def test_partition_selection_publishes_single_unit_keys_with_probability_at_most_delta(
    max_rows: int, delta: float
) -> None:
    """Keys that one unit moves into existence are published with probability at most the release's delta.

    The unit touches `max_rows` keys. In the worst case each of them sits one row below the pre-noise cut without
    the unit and `max_rows` rows above it with the unit, so each has `min_count - 1 + max_rows` rows.
    """
    trials = 4_000
    published = 0
    keys = [f"k{index}" for index in range(max_rows)]
    for trial in range(trials):
        accountant = Accountant(1.0, 2 * delta, families={"top_values"}, selections=1)
        accountant.split("top_values", [("t", 1.0)])
        selection = _select(accountant, "t", max_rows, max_rows, max_rows)
        assert accountant.releases[0].delta == pytest.approx(delta)
        worst = selection.min_count - 1 + max_rows
        noise = NoiseSource(trial.to_bytes(4, "big").ljust(32, b"\0")).keyed("t", selection.sigma, keys)
        published += any(worst + noise[key] > selection.threshold for key in keys)
    assert published / trials <= delta + 3 * math.sqrt(delta * (1 - delta) / trials)


def test_dp_policy_fields_are_validated() -> None:
    PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6)
    with pytest.raises(ValidationError, match="requires both epsilon and delta"):
        PrivacyPolicy(mode="dp", epsilon=1.0)
    with pytest.raises(ValidationError, match=r"require privacy\.mode='dp'"):
        PrivacyPolicy(epsilon=1.0, delta=1e-6)
    with pytest.raises(ValidationError, match=r"\['t'\] need max_rows_per_unit"):
        PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6, unit_columns=[UnitColumn(table="t", column="id")])
    with pytest.raises(ValidationError, match=r"max_rows_per_unit requires privacy\.unit_columns"):
        PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6, max_rows_per_unit=3)
    with pytest.raises(ValidationError):
        UnitColumn(table="t", column="id", max_rows_per_unit=0)
    with pytest.raises(ValidationError, match="unknown statistic families"):
        PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6, budget_weights=[FamilyWeight(family="bogus", weight=1.0)])
    with pytest.raises(ValidationError):
        PrivacyPolicy(mode="dp", epsilon=1.0, delta=1.5)
    with pytest.raises(ValidationError):
        PrivacyPolicy(mode="other", epsilon=1.0, delta=1e-6)


def test_unit_caps_default_to_the_policy_cap() -> None:
    caps = [UnitColumn(table="p", column="id", max_rows_per_unit=1), UnitColumn(table="c", column="id")]
    policy = PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6, unit_columns=caps, max_rows_per_unit=100)
    assert policy.unit_caps() == {"p": ("id", 1), "c": ("id", 100)}
    own = [
        UnitColumn(table="p", column="id", max_rows_per_unit=1),
        UnitColumn(table="c", column="id", max_rows_per_unit=7),
    ]
    policy = PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6, unit_columns=own)
    assert policy.unit_caps() == {"p": ("id", 1), "c": ("id", 7)}


def test_relationship_sensitivity_uses_both_tables_caps() -> None:
    parent, child = DpUnit(table="p", column="id", max_rows=1), DpUnit(table="c", column="id", max_rows=100)
    assert dp_sensitivity("rows", parent) == 1
    assert dp_sensitivity("rows", child) == 100
    assert dp_sensitivity("orphans", child, parent) == 101
    assert dp_sensitivity("fan_out", child, parent) == pytest.approx(1 + 100 * math.sqrt(2))
    assert dp_sensitivity("orphans", parent, child) == 101
    assert dp_sensitivity("fan_out", parent, child) == pytest.approx(100 + math.sqrt(2))
    # Without a shared unit a person is in only one of the tables: the larger term bounds the change.
    rows = DpUnit(table="c", max_rows=1)
    assert dp_sensitivity("orphans", rows, DpUnit(table="p", column="id", max_rows=5)) == 5
    assert dp_sensitivity("fan_out", DpUnit(table="c", column="id", max_rows=5), DpUnit(table="p")) == pytest.approx(
        5 * math.sqrt(2)
    )


def _dp_profile(minimal_profile: dict[str, Any]) -> dict[str, Any]:
    accountant = Accountant(1.0, 1e-6, families={"counts"}, selections=0)
    accountant.split("counts", [("t:rows", 1.0)])
    accountant.gaussian("t:rows", 1.0, table="t", mechanism="rows")
    minimal_profile["spec_version"] = "0.11.0"
    minimal_profile["privacy"] = {
        "mode": "dp",
        "epsilon": 1.0,
        "delta": 1e-6,
        "accounting": {
            "epsilon": 1.0,
            "delta": 1e-6,
            "rho": accountant.rho,
            "delta_conversion": accountant.delta_conversion,
            "delta_selection": accountant.delta_selection,
            "families": [{"family": "counts", "weight": 0.2, "rho": accountant.family_rho["counts"]}],
            "units": [{"table": table["name"], "max_rows": 1} for table in minimal_profile["tables"]],
            "releases": [dict(vars(release)) for release in accountant.releases],
            "realized": {
                "rho": accountant.rho_spent,
                "epsilon": accountant.epsilon_spent,
                "delta": accountant.delta_spent,
            },
        },
    }
    return minimal_profile


def test_dp_profile_accounting_is_checked(minimal_profile: dict[str, Any]) -> None:
    profile = _dp_profile(minimal_profile)
    load_profile(profile, strict=True)
    tampered = [
        ("realized", lambda acc: acc["realized"].update(rho=acc["realized"]["rho"] * 2), "releases' sum"),
        ("realized eps", lambda acc: acc["realized"].update(epsilon=5.0), r"realized\.epsilon"),
        ("guarantee", lambda acc: acc.update(epsilon=2.0), "must equal privacy.epsilon"),
        ("weight", lambda acc: acc["families"][0].update(weight=0.5), "weight does not match the policy"),
        ("family rho", lambda acc: acc["families"][0].update(rho=1.0), "weighted share"),
        ("sensitivity", lambda acc: acc["releases"][0].update(sensitivity=0.5), "sensitivity does not match"),
        ("mechanism", lambda acc: acc["releases"][0].update(mechanism="shape"), "wrong or an unbudgeted family"),
        ("max_rows", lambda acc: acc["units"][0].update(max_rows=3), "max_rows_per_unit"),
        ("unit column", lambda acc: acc["units"][0].update(column="id"), "unit_columns"),
        ("selection", lambda acc: acc["releases"][0].update(delta=1e-7), "delta does not fit"),
        ("rho", lambda acc: acc.update(rho=acc["rho"] * 3), r"does not match privacy\.epsilon"),
        ("delta", lambda acc: acc.update(delta_conversion=1e-7), "add up to privacy.delta"),
        (
            "sigma",
            lambda acc: acc["releases"][0].update(sigma=acc["releases"][0]["sigma"] * 2),
            "sensitivity and sigma",
        ),
        ("sigma floor", lambda acc: acc["releases"][0].update(sigma=1.0), "sigma is below"),
        ("units", lambda acc: acc.update(units=[]), "names a table without a unit"),
    ]
    for _, change, message in tampered:
        broken = _dp_profile({**minimal_profile, "tables": [dict(table) for table in minimal_profile["tables"]]})
        change(broken["privacy"]["accounting"])
        with pytest.raises(ValidationError, match=message):
            load_profile(broken, strict=True)
    missing = _dp_profile(minimal_profile)
    del missing["privacy"]["accounting"]
    with pytest.raises(ValidationError, match=r"must record privacy\.accounting"):
        load_profile(missing)


def test_dp_profile_skips_k_rules_but_keeps_structural_ones(minimal_profile: dict[str, Any]) -> None:
    profile = _dp_profile(minimal_profile)
    table = profile["tables"][0]
    column: dict[str, Any] = {"name": "label", "logical_type": "string", "source_type": "string", "nullable": False}
    column["null_fraction"] = 0.0
    table["columns"].append(column)
    column["string"] = {"top_values": [{"value": "rare", "frequency": 1.0 / max(table["row_count"], 1)}]}
    load_profile(profile, strict=True)
    column["semantic"] = {"pii_class": "email", "sensitivity": "direct_identifier", "confidence": 1.0, "evidence": []}
    with pytest.raises(ValidationError, match="cannot carry literal statistics"):
        load_profile(profile, strict=True)
    column["string"] = {}
    column["semantic"]["confidence"] = 0.9
    with pytest.raises(ValidationError, match="without evidence, at confidence 1"):
        load_profile(profile, strict=True)


def test_streaming_rejects_dp_mode(tmp_path: Path) -> None:
    from dbldatagen_profiler.engines.streaming import StreamingProfiler, profile_states  # noqa: PLC0415

    privacy = PrivacyPolicy(mode="dp", epsilon=1.0, delta=1e-6)
    with pytest.raises(ValueError, match="not supported by the streaming engine"):
        profile_states({}, privacy=privacy)
    with pytest.raises(ValueError, match="not supported by the streaming engine"):
        StreamingProfiler({}, checkpoint_dir=tmp_path, privacy=privacy)
