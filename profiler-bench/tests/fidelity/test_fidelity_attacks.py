import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession

from profiler_bench.evaluate.gates import _privacy_attacks_gate, _privacy_attacks_gates, _privacy_guard
from profiler_bench.evaluate.report import build_summary
from profiler_bench.fidelity import attacks, score_privacy
from profiler_bench.fidelity.config import load_config
from profiler_bench.fidelity.scores import GuardCheck
from profiler_bench.runner.scorer import attack_coverage, attack_status


SETTINGS = load_config().privacy_attacks
KINDS = {"zip": "categorical", "birth": "numeric", "gender": "categorical", "income": "numeric", "token": "categorical"}
QI = (("zip", "birth", "gender"),)
SECRETS = ("token", "income")


def _people(seed: int, rows: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "zip": rng.integers(0, 100, rows).astype(str),
            "birth": rng.integers(0, 20000, rows),
            "gender": rng.choice(["f", "m"], rows),
            "income": rng.lognormal(10, 1, rows).round(2),
            "token": [f"t{seed}-{i}" for i in range(rows)],
        }
    )


def _checks(synth: pd.DataFrame, train: pd.DataFrame | None = None, seed: int = 0) -> dict[str, GuardCheck]:
    train = _people(0) if train is None else train
    data = attacks.encode(train, synth, _people(1), KINDS)
    checks = attacks.attack_checks("people", data, QI, SECRETS, SECRETS, seed, SETTINGS)
    return {c.name: c for c in checks}


def _failed(checks: dict[str, GuardCheck]) -> set[str]:
    return {name for name, c in checks.items() if c.measured and not c.passed}


def test_independent_synth_passes_every_attack() -> None:
    checks = _checks(_people(2))
    assert _failed(checks) == set()
    assert all(c.measured for c in checks.values())
    risks = [c for name, c in checks.items() if not name.endswith("membership_auc")]
    assert all(abs(c.value) < 0.05 for c in risks), {c.name: c.value for c in risks}
    assert all(c.detail["attacks"] >= SETTINGS.min_attacks for c in risks)
    assert 0.45 < checks["people.attack.membership_auc"].value < 0.55


def test_copied_rows_fail_every_attack() -> None:
    checks = _checks(_people(0))
    assert _failed(checks) == set(checks)
    assert checks["people.attack.membership_auc"].detail["ci_low"] > 0.9
    assert checks["people.attack.inference[token]"].value > 0.95


def test_partly_copied_rows_raise_membership_and_inference() -> None:
    synth, train = _people(2), _people(0)
    synth.iloc[:400] = train.iloc[:400].to_numpy()
    checks = _checks(synth, train)
    assert "people.attack.membership_auc" in _failed(checks)
    assert "people.attack.inference[token]" in _failed(checks)
    assert "people.attack.linkability[zip|birth,gender]" in _failed(checks)


def test_planted_quasi_identifier_tuples_are_singled_out() -> None:
    synth, train = _people(2), _people(0)
    columns = list(QI[0])
    synth.loc[:599, columns] = train.loc[:599, columns].to_numpy()
    checks = _checks(synth, train)
    singled = checks["people.attack.singling_out[zip,birth,gender]"]
    assert not singled.passed
    assert singled.value > 0.1
    assert checks["people.attack.inference[token]"].passed


def _membership(
    train: pd.DataFrame, synth: pd.DataFrame, control: pd.DataFrame, reference: pd.DataFrame | None
) -> GuardCheck:
    data = attacks.encode(train, synth, control, KINDS, reference)
    checks = {c.name: c for c in attacks.attack_checks("people", data, QI, SECRETS, SECRETS, 0, SETTINGS)}
    return checks["people.attack.membership_auc"]


def _shifted(seed: int) -> pd.DataFrame:
    frame = _people(seed)
    frame["income"] = frame["income"] * 3
    return frame


def test_membership_is_judged_by_excess_over_the_reference_when_the_holdout_is_shifted() -> None:
    train = _people(0)
    assert not _membership(train, _people(2), _shifted(1), None).passed
    independent = _membership(train, _people(2), _shifted(1), _people(3))
    assert independent.measured
    assert independent.passed
    assert independent.detail["reference_at_chance"] == 0.0
    assert independent.detail["reference_ci_low"] > SETTINGS.max_membership_auc
    assert abs(independent.detail["excess"]) < SETTINGS.max_membership_auc_excess


def test_a_leak_on_a_shifted_holdout_still_fails() -> None:
    train = _people(0)
    synth = _people(2)
    synth.iloc[:600] = train.iloc[:600].to_numpy()
    leak = _membership(train, synth, _shifted(1), _people(3))
    assert leak.measured
    assert not leak.passed
    assert leak.detail["reference_at_chance"] == 0.0
    assert leak.detail["excess_ci_low"] > SETTINGS.max_membership_auc_excess


def test_membership_with_an_exchangeable_reference_keeps_the_absolute_rule() -> None:
    copied = _membership(_people(0), _people(0), _people(1), _people(3))
    assert copied.measured
    assert not copied.passed
    assert copied.detail["reference_at_chance"] == 1.0
    assert 0.45 < copied.detail["reference_auc"] < 0.55
    assert _membership(_people(0), _people(2), _people(1), _people(3)).passed


def test_small_tables_report_attacks_unmeasured() -> None:
    data = attacks.encode(_people(0, 400), _people(2, 400), _people(1, 400), KINDS, _people(3, 400))
    checks = {c.name: c for c in attacks.attack_checks("people", data, QI, SECRETS, SECRETS, 0, SETTINGS)}
    for name in (
        "people.attack.linkability[zip|birth,gender]",
        "people.attack.inference[token]",
        "people.attack.membership_auc",
    ):
        assert not checks[name].measured
        assert checks[name].detail["too_few_attacks"] == 1.0


def test_attack_status_never_reports_unmeasured_as_pass() -> None:
    passed = {"measured": True, "passed": True}
    unmeasured = {"measured": False, "passed": False}
    failed = {"measured": True, "passed": False}
    assert attack_status({"a": passed}) == "pass"
    assert attack_status({"a": passed, "b": unmeasured}) == "unmeasured"
    assert attack_status({"a": failed, "b": unmeasured}) == "fail"
    assert attack_status({}) is None
    assert attack_coverage(
        {"customers.attack.membership_auc": unmeasured, "order_items.attack.membership_auc": passed}
    ) == {
        "membership_auc": {
            "measured": 1,
            "unmeasured": 1,
            "failed": 0,
            "total": 2,
            "measured_share": 0.5,
            "status": "unmeasured",
        }
    }


def test_underpowered_table_attack_rolls_up_as_all() -> None:
    result = {"measured": False, "passed": False, "value": 0.0, "ci_low": None}
    expected = {
        "all": {
            "measured": 0,
            "unmeasured": 1,
            "failed": 0,
            "total": 1,
            "measured_share": 0.0,
            "status": "unmeasured",
        }
    }
    assert attack_coverage({"events.attack": result}) == expected

    row = {
        "role": "candidate",
        "dataset": "d",
        "ok": True,
        "reconstruction": 1.0,
        "relative_reconstruction": 1.0,
        "structure": 1.0,
        "privacy_passed": True,
        "privacy_attacks": {"events.attack": result},
        "privacy_attacks_unmeasured_count": 1,
    }
    summary = build_summary({}, [], [row], None)["fidelity"]["candidate/d"]
    assert summary["privacy_attacks_coverage"] == {
        "all": {key: value for key, value in expected["all"].items() if key != "status"}
    }


def test_summary_counts_unmeasured_attacks() -> None:
    row = {"role": "candidate", "dataset": "d", "ok": True, "reconstruction": 1.0, "relative_reconstruction": 1.0}
    rows = [
        {
            **row,
            "structure": 1.0,
            "privacy_passed": True,
            "privacy_attacks": {"t.attack.x": {**result, "value": 0.0, "ci_low": 0.0}},
            "privacy_attacks_status": "unmeasured" if not result["measured"] else "pass",
            "privacy_attacks_coverage": {},
            "privacy_attacks_unmeasured_count": 0 if result["measured"] else 1,
        }
        for result in ({"measured": True, "passed": True}, {"measured": False, "passed": False})
    ]
    summary = build_summary({}, [], rows, None)["fidelity"]["candidate/d"]
    assert summary["privacy_attacks"]["t.attack.x"]["unmeasured"] == 1
    assert summary["privacy_attacks_status"] == "unmeasured"
    assert summary["privacy_attacks_unmeasured_count"] == 1
    assert summary["privacy_attacks_coverage"]["x"]["measured_share"] == 0.5


def test_privacy_attacks_gate_is_informational_for_unmeasured() -> None:
    key = "fidelity/candidate/retail/xs/seed-0"
    record = {
        "kind": "fidelity",
        "role": "candidate",
        "dataset": "retail",
        "tier": "xs",
        "seed": 0,
        "ok": True,
        "privacy_passed": True,
        "privacy_attacks_status": "unmeasured",
        "privacy_attacks_unmeasured_count": 4,
        "privacy_attacks": {
            "customers.attack.membership_auc": {"measured": False, "passed": False},
            "order_items.attack.membership_auc": {"measured": True, "passed": True, "value": 0.5},
        },
    }
    gate = _privacy_attacks_gate([record], {"fidelity": {key}, "speed": set()})
    assert gate.name == "privacy_attacks"
    assert gate.reason == "privacy_attacks_unmeasured"
    assert gate.status == "inconclusive"
    assert gate.passed is True
    assert gate.informational is True
    assert gate.detail["unmeasured_count"] == 4
    assert gate.detail["coverage"]["membership_auc"]["measured_share"] == 0.5


def test_privacy_attacks_gate_keeps_unmeasured_visible_when_measured_fails() -> None:
    fail_key = "fidelity/candidate/retail/xs/seed-0"
    unmeas_key = "fidelity/candidate/edge/xs/seed-0"
    failed = {
        "kind": "fidelity",
        "role": "candidate",
        "dataset": "retail",
        "tier": "xs",
        "seed": 0,
        "ok": True,
        "privacy_passed": False,
        "privacy_attacks_status": "fail",
        "privacy_attacks_unmeasured_count": 3,
        "privacy_attacks": {
            "order_items.attack.inference[amount]": {"measured": True, "passed": False},
            "customers.attack.inference[income]": {"measured": False, "passed": False},
        },
    }
    unmeasured = {
        "kind": "fidelity",
        "role": "candidate",
        "dataset": "edge",
        "tier": "xs",
        "seed": 0,
        "ok": True,
        "privacy_passed": True,
        "privacy_attacks_status": "unmeasured",
        "privacy_attacks_unmeasured_count": 2,
        "privacy_attacks": {"edge_cases.attack.inference": {"measured": False, "passed": False}},
    }
    gates = _privacy_attacks_gates([failed, unmeasured], {"fidelity": {fail_key, unmeas_key}, "speed": set()})
    assert [g.reason for g in gates] == ["privacy_attacks_failed", "privacy_attacks_unmeasured"]
    assert gates[0].informational is False and gates[0].passed is False
    assert gates[1].informational is True and gates[1].passed is True
    assert gates[1].detail["unmeasured_count"] == 5
    assert gates[1].detail["coverage"]["inference"]["measured_share"] == pytest.approx(1 / 3)


def _risk_records(
    values: list[float],
    *,
    role: str = "candidate",
    measured: bool | set[int] = True,
    control_failures: int = 30,
) -> list[dict[str, object]]:
    def is_measured(seed: int) -> bool:
        return measured if isinstance(measured, bool) else seed in measured

    return [
        {
            "kind": "fidelity",
            "role": role,
            "dataset": "retail",
            "tier": "xs",
            "seed": seed,
            "ok": True,
            "privacy_passed": True,
            "privacy_attacks_unmeasured_count": 0 if is_measured(seed) else 1,
            "privacy_attacks": {
                "orders.attack.inference[amount]": {
                    "measured": is_measured(seed),
                    "passed": is_measured(seed) and value <= 0.05,
                    "value": value,
                    "ci_low": value - 0.01 if is_measured(seed) else None,
                    "ci_high": value + 0.01 if is_measured(seed) else None,
                    "attacks": 500.0,
                    "control_rate": 1.0 - control_failures / 500.0,
                }
            },
        }
        for seed, value in enumerate(values)
    ]


def _pooled_gate(records: list[dict[str, object]], *, version: str = "3.6.0"):  # noqa: ANN202
    keys = {
        f"fidelity/candidate/retail/xs/seed-{record['seed']}" for record in records if record["role"] == "candidate"
    }
    return _privacy_attacks_gate(records, {"fidelity": keys, "speed": set()}, {"version": version})


def test_one_chance_seed_failure_passes_the_pooled_attack_gate() -> None:
    gate = _pooled_gate(_risk_records([0.08, 0.0, 0.0, 0.0, 0.0]))
    assert gate.status == "pass"
    assert gate.detail["pooled"]["retail/orders.attack.inference[amount]"]["point"] == pytest.approx(0.016)


def test_consistent_risk_fails_the_pooled_attack_gate() -> None:
    gate = _pooled_gate(_risk_records([0.08] * 5))
    assert gate.status == "fail"


def test_well_powered_large_risk_seed_trips_the_hard_backstop() -> None:
    gate = _pooled_gate(_risk_records([0.3, 0.0, 0.0, 0.0, 0.0]))
    pooled = gate.detail["pooled"]["retail/orders.attack.inference[amount]"]
    assert gate.status == "fail"
    assert pooled["backstop"] is True


def test_underpowered_large_risk_seed_does_not_trip_the_hard_backstop() -> None:
    gate = _pooled_gate(_risk_records([0.3, 0.0, 0.0, 0.0, 0.0], control_failures=14))
    pooled = gate.detail["pooled"]["retail/orders.attack.inference[amount]"]
    assert gate.status == "pass"
    assert pooled["backstop"] is False
    assert pooled["backstop_powered_seeds"] == []


def test_missing_power_counts_keep_the_hard_backstop_fail_safe() -> None:
    records = _risk_records([0.3, 0.0, 0.0, 0.0, 0.0])
    attack = records[0]["privacy_attacks"]["orders.attack.inference[amount]"]  # type: ignore[index]
    del attack["attacks"], attack["control_rate"]
    assert _pooled_gate(records).status == "fail"


def test_old_policy_keeps_underpowered_hard_backstop() -> None:
    records = _risk_records([0.3, 0.0, 0.0, 0.0, 0.0], control_failures=14)
    assert _pooled_gate(records, version="3.5.0").status == "fail"


def test_measured_control_requires_candidate_to_be_strictly_worse() -> None:
    worse = _pooled_gate(_risk_records([0.09] * 5) + _risk_records([0.08] * 5, role="baseline"))
    equal = _pooled_gate(_risk_records([0.08] * 5) + _risk_records([0.08] * 5, role="baseline"))
    assert worse.status == "fail"
    assert equal.status == "pass"


def test_old_policy_keeps_point_control_comparison() -> None:
    records = _risk_records([0.09, 0.09, 0.09, 0.01, 0.01]) + _risk_records(
        [0.08, 0.08, 0.08, 0.02, 0.02], role="baseline"
    )
    assert _pooled_gate(records, version="3.4.0").status == "fail"


def test_partial_control_measurement_cannot_waive_a_pooled_failure() -> None:
    records = _risk_records([0.08] * 5) + _risk_records([0.09] * 5, role="baseline", measured={0})
    assert _pooled_gate(records).status == "fail"


def test_same_seed_equal_backstop_is_waived_by_control() -> None:
    values = [0.0, 0.0, 0.0, 0.0, 0.269]
    records = _risk_records(values) + _risk_records(values, role="baseline")
    assert _pooled_gate(records).status == "pass"


def test_underpowered_control_cannot_waive_a_powered_backstop() -> None:
    values = [0.0, 0.0, 0.0, 0.0, 0.269]
    records = _risk_records(values) + _risk_records(values, role="baseline", control_failures=14)
    assert _pooled_gate(records).status == "fail"


def test_control_with_missing_power_counts_cannot_waive_a_powered_backstop() -> None:
    values = [0.0, 0.0, 0.0, 0.0, 0.269]
    candidate = _risk_records(values)
    baseline = _risk_records(values, role="baseline")
    attack = baseline[-1]["privacy_attacks"]["orders.attack.inference[amount]"]  # type: ignore[index]
    del attack["attacks"], attack["control_rate"]
    assert _pooled_gate(candidate + baseline).status == "fail"


def test_backstop_unmeasured_in_control_cannot_be_waived() -> None:
    values = [0.0, 0.0, 0.0, 0.0, 0.269]
    records = _risk_records(values) + _risk_records(values, role="baseline", measured={0, 1, 2, 3})
    assert _pooled_gate(records).status == "fail"


def test_unmeasured_attack_stays_inconclusive_under_pooling() -> None:
    gate = _pooled_gate(_risk_records([0.0] * 5, measured=False))
    assert gate.status == "inconclusive"
    assert gate.informational is True


def _guard_records(values: list[float], *, role: str) -> list[dict[str, object]]:
    return [
        {
            "kind": "fidelity",
            "role": role,
            "dataset": "retail",
            "tier": "xs",
            "seed": seed,
            "ok": True,
            "privacy_passed": value <= 0.01,
            "detail": {
                "privacy": {
                    "checks": [
                        {
                            "name": "products.partial_copy_rate_excess",
                            "value": value,
                            "threshold": 0.01,
                            "passed": value <= 0.01,
                            "measured": True,
                        }
                    ]
                }
            },
        }
        for seed, value in enumerate(values)
    ]


def _guard_gate(candidate: list[float], control: list[float], *, version: str = "3.5.0"):  # noqa: ANN202
    records = _guard_records(candidate, role="candidate") + _guard_records(control, role="baseline")
    keys = {f"fidelity/candidate/retail/xs/seed-{seed}" for seed in range(len(candidate))}
    return _privacy_guard(records, {"fidelity": keys, "speed": set()}, {"version": version})


def test_guard_failure_equal_to_seed_aligned_control_passes() -> None:
    assert _guard_gate([0.02] * 5, [0.02] * 5).status == "pass"


def test_guard_higher_point_with_overlapping_paired_seeds_is_waived() -> None:
    gate = _guard_gate([0.02, 0.03, 0.02, 0.03, 0.021], [0.03, 0.01, 0.025, 0.02, 0.025])
    pooled = gate.detail["pooled"]["retail/products.partial_copy_rate_excess"]
    assert pooled["point"] == pytest.approx(0.0242)
    assert pooled["control"]["point"] == pytest.approx(0.022)
    assert pooled["control_difference"]["low"] <= 0
    assert gate.status == "pass"


def test_guard_candidate_worse_than_seed_aligned_control_fails() -> None:
    assert _guard_gate([0.02] * 5, [0.015] * 5).status == "fail"


def test_guard_partial_control_coverage_cannot_waive() -> None:
    records = _guard_records([0.02] * 5, role="candidate") + _guard_records([0.03] * 4, role="baseline")
    keys = {f"fidelity/candidate/retail/xs/seed-{seed}" for seed in range(5)}
    assert _privacy_guard(records, {"fidelity": keys, "speed": set()}, {"version": "3.5.0"}).status == "fail"


@pytest.mark.parametrize(("excess", "expected"), [(0.015, "pass"), (0.025, "fail")])
def test_qi_excess_uses_current_metrics_limit(excess: float, expected: str) -> None:
    threshold = load_config().privacy.max_qi_match_rate_excess
    records = _guard_records([excess] * 5, role="candidate")
    for record in records:
        record["privacy_passed"] = excess <= threshold
        record["detail"]["privacy"]["checks"] = [  # type: ignore[index]
            {
                "name": "products.quasi_identifiers[category,price].match_rate_excess",
                "value": excess,
                "threshold": threshold,
                "passed": excess <= threshold,
                "measured": True,
            }
        ]
    keys = {f"fidelity/candidate/retail/xs/seed-{seed}" for seed in range(5)}
    assert _privacy_guard(records, {"fidelity": keys, "speed": set()}, {"version": "3.4.0"}).status == expected


def test_attacks_are_deterministic_by_seed() -> None:
    synth = _people(2)
    first, again, other = _checks(synth, seed=7), _checks(synth, seed=7), _checks(synth, seed=8)
    assert first == again
    assert first != other


def test_tables_without_attacker_knowledge_are_unmeasured() -> None:
    data = attacks.encode(_people(0), _people(2), _people(1), KINDS)
    checks = {c.name: c for c in attacks.attack_checks("people", data, (), (), (), 0, SETTINGS)}
    for name in ("people.attack.linkability", "people.attack.inference"):
        assert not checks[name].measured
        assert checks[name].detail["unmeasured"] == 1.0
    assert checks["people.attack.membership_auc"].measured


def test_few_singling_out_predicates_are_unmeasured() -> None:
    kinds = {"gender": "categorical"}
    data = attacks.encode(_people(0), _people(0), _people(1), kinds)
    checks = {c.name: c for c in attacks.attack_checks("people", data, (), (), (), 0, SETTINGS)}
    univariate = checks["people.attack.singling_out_univariate"]
    assert not univariate.measured
    assert univariate.detail["too_few_attacks"] == 1.0


def test_a_saturated_control_is_unmeasured() -> None:
    check = attacks._risk_check("t.attack.x", np.ones((2, 600), dtype=bool), np.random.default_rng(0), SETTINGS)
    assert not check.measured
    assert check.detail["control_saturated"] == 1.0


def test_risk_is_success_above_control_over_what_control_left() -> None:
    hits = np.array([[True] * 60 + [False] * 40, [True] * 20 + [False] * 80])
    result = attacks.risk(hits, np.random.default_rng(0), 500, 0.95)
    assert result.risk == pytest.approx((0.6 - 0.2) / 0.8)
    assert result.low < result.risk < result.high
    assert attacks.risk(np.ones((2, 10), dtype=bool), np.random.default_rng(0), 10, 0.95).risk == 0.0


def test_gower_distance_counts_nulls_and_scales_numbers() -> None:
    frame = pd.DataFrame({"n": [0.0, 10.0, None], "c": ["a", "b", None]})
    data = attacks.encode(frame, frame, frame, {"n": "numeric", "c": "categorical"})
    d = attacks.distances(data, data.train, [0, 1])
    assert np.allclose(np.diag(d), 0.0)
    assert d[0, 1] == pytest.approx(1.0)
    assert d[0, 2] == pytest.approx(1.0)


def test_extreme_numbers_do_not_overflow() -> None:
    big = np.finfo(np.float64).max
    frame = pd.DataFrame({"n": [-big, 0.0, big, np.inf, None]})
    data = attacks.encode(frame, frame, frame, {"n": "numeric"})
    d = attacks.distances(data, data.train, [0])
    assert np.isfinite(d).all()
    assert d[0, 2] == pytest.approx(1.0)
    assert d[2, 3] == pytest.approx(0.0)


def test_score_privacy_runs_attacks_and_fails_copies(spark: SparkSession) -> None:
    from dbldatagen_profiler.engines.spark import profile_tables  # noqa: PLC0415
    from profiler_bench.catalog.privacy_parts import load_part, materialize_part  # noqa: PLC0415

    real = load_part("strings", "xs", "profiled", spark, seed=0, sample_seed=0)
    manifest = materialize_part("strings", "xs", "profiled", seed=0, sample_seed=0).manifest
    score = score_privacy(real, real, profile_tables(real, detect_pii=False), manifest)
    checks = {c.name: c for c in score.checks if ".attack." in c.name}
    assert {
        "contacts.attack.singling_out[home_zip,birth_date,gender]",
        "contacts.attack.linkability[home_zip|birth_date,gender]",
        "contacts.attack.inference[session_token]",
        "contacts.attack.membership_auc",
    } <= set(checks)
    assert checks["contacts.attack.linkability[home_zip|birth_date,gender]"].measured
    assert checks["contacts.attack.inference[session_token]"].measured
    assert not score.passed
    assert all(not c.passed for c in checks.values() if c.measured)
