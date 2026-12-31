"""Policy gates over paired fidelity and speed differences.

Each gate reports a two-sided percentile confidence interval at the policy confidence
level (default 95%). Intervals are not adjusted for multiplicity: there is no
family-wise or simultaneous coverage guarantee across gates or datasets.

Real datasets (`run["real_datasets"]`) are a holdout suite: their samples are kept out of
every other gate and checked only by the `real_holdout` gate (see `_real_holdout`).

Accuracy proposals are judged by the policy's `accuracy_metric`. `discriminator` (policy 3.x) judges the
discriminator gap (`discriminator_gap` on each fidelity record; lower is better) and keeps the composite
relative reconstruction as a guard; see `_discriminator_gates`. A policy without `accuracy_metric` is a
`composite` policy (2.x and earlier) and is judged as it was, so old runs re-evaluate under their own policy.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from profiler_bench.evaluate.bootstrap import BootstrapCI, paired_bootstrap_ci, stratified_dataset_mean_ci


Verdict = Literal["accepted", "rejected", "inconclusive", "screen_pass", "screen_fail"]


@dataclass
class GateResult:
    """Outcome of one named gate.

    Attributes:
        name: Gate name.
        passed: Whether the gate's accept condition held.
        status: `pass`, `fail`, or `inconclusive`.
        reason: Machine-readable reason code.
        detail: Supporting numbers and intervals.
        informational: When true, the gate is visible in `reasons` but excluded from the accept/reject combine
            (soft-gated signals such as unmeasured privacy attacks in phase 1).
    """

    name: str
    passed: bool
    status: Literal["pass", "fail", "inconclusive"]
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)
    informational: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping."""
        return {
            "name": self.name,
            "passed": self.passed,
            "status": self.status,
            "reason": self.reason,
            "detail": self.detail,
            **({"informational": True} if self.informational else {}),
        }


def evaluate_gates(
    *,
    speed_records: Sequence[dict[str, Any]],
    fidelity_records: Sequence[dict[str, Any]],
    policy: dict[str, Any],
    proposal: dict[str, Any],
    run: dict[str, Any],
) -> dict[str, Any]:
    """Applies the frozen policy and returns a verdict with per-gate reasons."""
    proposal_type = str(proposal.get("type", "accuracy"))
    if proposal_type == "data_volume":
        from profiler_bench.evaluate.data_volume import evaluate_data_volume_gates  # noqa: PLC0415

        return evaluate_data_volume_gates(
            fidelity_records=fidelity_records,
            policy=policy,
            proposal=proposal,
            run=run,
        )

    real = set(run.get("real_datasets") or [])
    real_speed = [record for record in speed_records if record.get("dataset") in real]
    real_fidelity = [record for record in fidelity_records if record.get("dataset") in real]
    speed_records = [record for record in speed_records if record.get("dataset") not in real]
    fidelity_records = [record for record in fidelity_records if record.get("dataset") not in real]

    gates: list[GateResult] = []
    expected = expected_sample_keys(run)
    gates.append(_sample_completeness(speed_records, fidelity_records, expected))
    gates.append(_privacy_guard(fidelity_records, expected, policy))
    gates.extend(_privacy_attacks_gates(fidelity_records, expected, policy))
    gates.append(_control_guard(run))

    accuracy_path: Literal["mean", "targeted"] | None = None
    metric = accuracy_metric(policy)
    discriminator = proposal_type == "accuracy" and metric == "discriminator"
    if proposal_type == "accuracy":
        targets = _accuracy_targets(proposal)
        accuracy = _discriminator_gates if discriminator else _accuracy_gates
        gates.extend(accuracy(fidelity_records, policy, targets))
        gates.append(_accuracy_speed_guard(speed_records, policy))
    elif proposal_type == "speed":
        gates.extend(_accuracy_regression_gates(fidelity_records, policy))
        gates.extend(_speed_gates(speed_records, policy, proposal))
    else:
        gates.append(
            GateResult(
                name="proposal_type",
                passed=False,
                status="fail",
                reason="unknown_proposal_type",
                detail={"type": proposal_type},
            )
        )

    if run.get("suite", "synthetic") != "synthetic":
        gates.append(_real_holdout(real_speed, real_fidelity, policy, run, discriminator=discriminator))

    if proposal_type == "accuracy":
        verdict, accuracy_path = _combine_accuracy(gates, targeted=bool(targets))
    else:
        verdict = _combine(gates)
    stage = str(run.get("stage") or "official")
    if stage == "screen":
        verdict = _screen_verdict(verdict, gates)
    result: dict[str, Any] = {
        "verdict": verdict,
        "proposal_type": proposal_type,
        "gates": [gate.to_dict() for gate in gates],
        "reasons": _reasons(gates, accuracy_path=accuracy_path),
        "interval_note": (
            "Each gate uses a two-sided percentile CI at the policy confidence level; "
            "there is no family-wise coverage guarantee across gates."
        ),
    }
    extras = {
        "accuracy_path": accuracy_path,
        "accuracy_metric": metric if proposal_type == "accuracy" else None,
        "discriminator": discriminator_summary(fidelity_records, policy) if discriminator else None,
        "stage": "screen" if stage == "screen" else None,
    }
    return result | {key: value for key, value in extras.items() if value is not None}


def accuracy_metric(policy: dict[str, Any]) -> Literal["composite", "discriminator"]:
    """Returns the policy's accuracy metric; policies before 3.0.0 have none and use `composite`."""
    return "discriminator" if policy.get("accuracy_metric") == "discriminator" else "composite"


def _screen_verdict(verdict: Verdict, gates: Sequence[GateResult]) -> Verdict:
    """Maps official gate outcomes onto screen_pass / screen_fail.

    Screening never returns `accepted`. A privacy failure is always `screen_fail`. Any other
    official `rejected` is `screen_fail`. Official `accepted` or `inconclusive` (borderline under
    the loosened screen margins) is `screen_pass`.
    """
    privacy = next((gate for gate in gates if gate.name == "privacy"), None)
    if privacy is not None and privacy.status == "fail":
        return "screen_fail"
    if verdict == "rejected":
        return "screen_fail"
    return "screen_pass"


def expected_sample_keys(run: dict[str, Any]) -> dict[str, set[str]]:
    """Derives the expected speed and fidelity sample keys from `run.json`.

    Speed counts come from the recorded `speed_samples_effective` (reduced for accuracy
    proposals); runs recorded before that field fall back to the policy's `speed_samples`.
    """
    policy = run.get("policy") or {}
    datasets = [str(name) for name in run.get("datasets") or []]
    speed_tiers = [str(tier) for tier in run.get("speed_tiers") or policy.get("speed_tiers") or ["s"]]
    fidelity_tier = str(run.get("fidelity_tier") or policy.get("fidelity_tier") or "s")
    speed_n = run.get("speed_samples_effective") or policy.get("speed_samples") or {}
    fidelity_k = int(policy.get("fidelity_seeds", 5))
    roles = ("baseline", "candidate")
    speed: set[str] = set()
    for dataset in datasets:
        for tier in speed_tiers:
            n = int(speed_n[tier])
            for role in roles:
                for sample_index in range(n):
                    speed.add(f"speed/{role}/{dataset}/{tier}/{sample_index}")
    fidelity: set[str] = set()
    for dataset in datasets:
        for role in roles:
            for seed in range(fidelity_k):
                fidelity.add(f"fidelity/{role}/{dataset}/{fidelity_tier}/seed-{seed}")
    return {"speed": speed, "fidelity": fidelity}


def real_sample_keys(run: dict[str, Any]) -> set[str]:
    """Returns the expected speed and fidelity sample keys of the scored real datasets."""
    policy = run.get("policy") or {}
    fidelity_tier = str(run.get("fidelity_tier") or policy.get("fidelity_tier") or "s")
    speed_n = run.get("speed_samples_effective") or policy.get("speed_samples") or {}
    seeds = range(int(policy.get("fidelity_seeds", 5)))
    return {
        key
        for dataset in run.get("real_datasets") or []
        for role in ("baseline", "candidate")
        for key in (
            *(
                f"speed/{role}/{dataset}/{tier}/{index}"
                for tier in run.get("real_speed_tiers") or [fidelity_tier]
                for index in range(int(speed_n[tier]))
            ),
            *(f"fidelity/{role}/{dataset}/{fidelity_tier}/seed-{seed}" for seed in seeds),
        )
    }


def _real_holdout(  # noqa: PLR0912, PLR0915
    speed_records: Sequence[dict[str, Any]],
    fidelity_records: Sequence[dict[str, Any]],
    policy: dict[str, Any],
    run: dict[str, Any],
    *,
    discriminator: bool = False,
) -> GateResult:
    """Holdout check on the real datasets; it never counts towards acceptance.

    Reports, per real dataset, each build's relative reconstruction and the paired regression with CIs, the
    candidate's privacy status (`pass`, `fail`, or `unmeasured` when no copy-type check was measured), the privacy
    checks left unmeasured (too few independent baseline rows: recorded, neither a pass nor a fail), the copy checks
    that were underpowered (a 5% verbatim copy could not fail them; also unmeasured), the copy checks of key-only
    tables that used the shuffled control, and the holdout's overlap with the profiled part per table.

    Fails when privacy fails (pooled per-check rules from policy 3.4, per-sample flags earlier). Inconclusive when a
    candidate sample's privacy is unmeasured (`real_holdout_privacy_unmeasured`), when a dataset's regression CI
    upper bound exceeds `accuracy.max_dataset_regression` (`real_holdout_regression`), or when samples are failed or
    missing (`real_holdout_incomplete`).

    With `discriminator` (accuracy proposals under a discriminator policy), each dataset also reports both builds'
    discriminator gap and AUC and the paired gap regression (candidate minus baseline) with its CI, and a CI upper
    bound above `discriminator.max_dataset_regression` is a `real_holdout_regression` too.
    """
    boot = policy.get("bootstrap", {})
    n_bootstrap, seed = int(boot.get("samples", 2000)), int(boot.get("seed", 0))
    confidence = float(boot.get("confidence", 0.95))
    max_reg = float(policy.get("accuracy", {}).get("max_dataset_regression", 0.01))
    max_disc = float(policy.get("discriminator", {}).get("max_dataset_regression", 0.02))
    disc_paired = _paired_field(fidelity_records, "discriminator_gap") if discriminator else {}
    ok = {_sample_key(record): record for record in [*speed_records, *fidelity_records] if record.get("ok")}
    incomplete = sorted(real_sample_keys(run) - set(ok))
    candidate_privacy = {
        key: _privacy_status(record) for key, record in ok.items() if key.startswith("fidelity/candidate/")
    }
    pooled_real_privacy = _real_holdout_privacy(fidelity_records, policy) if _guard_control_policy(policy) else None
    if pooled_real_privacy is None:
        privacy_failed = sorted(key for key, status in candidate_privacy.items() if status == "fail")
        privacy_unmeasured = sorted(key for key, status in candidate_privacy.items() if status == "unmeasured")
    else:
        privacy_failed = pooled_real_privacy["failed"]
        privacy_unmeasured = pooled_real_privacy["unmeasured"]
    paired = _paired_relative(fidelity_records)
    datasets: dict[str, Any] = {}
    regressed = []
    for dataset in run.get("real_datasets") or []:
        relative = {
            role: [
                float(r["relative_reconstruction"])
                for r in fidelity_records
                if r.get("ok") and r.get("dataset") == dataset and r.get("role") == role
            ]
            for role in ("baseline", "candidate")
        }
        detail: dict[str, Any] = {
            f"{role}_relative_reconstruction": paired_bootstrap_ci(
                values, n_bootstrap=n_bootstrap, seed=seed + 5, confidence=confidence
            ).to_dict()
            for role, values in relative.items()
            if values
        }
        if pooled_real_privacy is None:
            statuses = {s for key, s in candidate_privacy.items() if f"/candidate/{dataset}/" in key}
            status_of = "fail" if "fail" in statuses else "unmeasured" if "unmeasured" in statuses else "pass"
        else:
            status_of = pooled_real_privacy["datasets"].get(dataset, {}).get("status", "pass")
            detail["privacy_pooled"] = pooled_real_privacy["datasets"].get(dataset, {}).get("pooled", {})
        detail["candidate_privacy_status"] = status_of
        detail["candidate_privacy_passed"] = status_of == "pass"
        candidate = [
            r for r in fidelity_records if r.get("ok") and r.get("dataset") == dataset and r.get("role") == "candidate"
        ]
        detail["candidate_privacy_unmeasured"] = sorted(
            {n for r in candidate for n in r.get("privacy_unmeasured") or []}
        )
        checks = [c for r in candidate for c in ((r.get("detail") or {}).get("privacy") or {}).get("checks", [])]
        for label, flag in (("shuffled_control", "shuffled_control"), ("underpowered", "underpowered")):
            detail[f"candidate_privacy_{label}"] = sorted(
                {c["name"] for c in checks if (c.get("detail") or {}).get(flag)}
            )
        overlap = next(
            (r["detail"]["holdout_overlap"] for r in candidate if "holdout_overlap" in (r.get("detail") or {})), None
        )
        if overlap is not None:
            detail["holdout_overlap"] = overlap
        if paired.get(dataset):
            ci = paired_bootstrap_ci(
                [-diff for diff in paired[dataset]], n_bootstrap=n_bootstrap, seed=seed + 1, confidence=confidence
            )
            detail["regression"] = ci.to_dict()
            if ci.high > max_reg:
                regressed.append(dataset)
        if discriminator:
            detail["discriminator"] = _discriminator_detail(fidelity_records, dataset, disc_paired, boot)
            regression = detail["discriminator"].get("regression")
            if regression is not None and regression["high"] > max_disc and dataset not in regressed:
                regressed.append(dataset)
        datasets[dataset] = detail
    status: Literal["pass", "fail", "inconclusive"] = "pass"
    reason = "real_holdout_passed" if run.get("real_datasets") else "real_holdout_skipped"
    if privacy_failed:
        status, reason = "fail", "real_holdout_privacy_failed"
    elif privacy_unmeasured:
        status, reason = "inconclusive", "real_holdout_privacy_unmeasured"
    elif regressed:
        status, reason = "inconclusive", "real_holdout_regression"
    elif incomplete:
        status, reason = "inconclusive", "real_holdout_incomplete"
    return GateResult(
        name="real_holdout",
        passed=status == "pass",
        status=status,
        reason=reason,
        detail={
            "datasets": datasets,
            "max_regression": max_reg,
            **({"max_discriminator_regression": max_disc} if discriminator else {}),
            "regressed": regressed,
            "privacy_failed": privacy_failed,
            "privacy_unmeasured": privacy_unmeasured,
            "incomplete": incomplete,
            "skipped": run.get("real_skipped") or {},
            "split": run.get("real_split"),
            "structure": "not_applicable",
            "note": "holdout check: excluded from the mean and per-dataset accuracy gates",
        },
    )


def _privacy_status(record: dict[str, Any]) -> str:
    """Returns a fidelity record's privacy status; records without `privacy_status` have only pass or fail."""
    status = record.get("privacy_status")
    if status in ("pass", "fail", "unmeasured"):
        return str(status)
    return "pass" if record.get("privacy_passed") is True else "fail"


def _sample_completeness(
    speed_records: Sequence[dict[str, Any]],
    fidelity_records: Sequence[dict[str, Any]],
    expected: dict[str, set[str]],
) -> GateResult:
    """Checks raw records first, then duplicates, unexpected cells, and missing cells."""
    raw = [*speed_records, *fidelity_records]
    # Any failed record anywhere blocks acceptance, including cells outside the matrix and
    # failures that a later duplicate success would otherwise overwrite if keyed first.
    failed = [_sample_key(record) for record in raw if not record.get("ok")]
    if failed:
        return GateResult(
            name="sample_completeness",
            passed=False,
            status="fail",
            reason="failed_or_missing_samples",
            detail={"failed": failed},
        )

    expected_keys = expected["speed"] | expected["fidelity"]
    counts: dict[str, int] = defaultdict(int)
    for record in raw:
        counts[_sample_key(record)] += 1

    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        return GateResult(
            name="sample_completeness",
            passed=False,
            status="fail",
            reason="duplicate_sample",
            detail={"duplicates": duplicates},
        )

    present = set(counts)
    unexpected = sorted(present - expected_keys)
    if unexpected:
        return GateResult(
            name="sample_completeness",
            passed=False,
            status="fail",
            reason="unexpected_sample",
            detail={"unexpected": unexpected},
        )

    missing = sorted(expected_keys - present)
    if missing:
        return GateResult(
            name="sample_completeness",
            passed=False,
            status="fail",
            reason="failed_or_missing_samples",
            detail={"missing": missing},
        )

    return GateResult(
        name="sample_completeness",
        passed=True,
        status="pass",
        reason="all_samples_ok",
        detail={"expected_speed": len(expected["speed"]), "expected_fidelity": len(expected["fidelity"])},
    )


def _privacy_guard(
    fidelity_records: Sequence[dict[str, Any]], expected: dict[str, set[str]], policy: dict[str, Any] | None = None
) -> GateResult:
    """Hard privacy guard: every expected candidate fidelity cell must explicitly pass."""
    by_key = {_sample_key(record): record for record in fidelity_records}
    if not _pooled_privacy_policy(policy):
        old_failures = [
            key
            for key in sorted(expected["fidelity"])
            if "/candidate/" in key
            and (
                (record := by_key.get(key)) is None or not record.get("ok") or record.get("privacy_passed") is not True
            )
        ]
        if old_failures:
            return GateResult(
                name="privacy",
                passed=False,
                status="fail",
                reason="privacy_guard_failed",
                detail={"failed": old_failures},
            )
        return GateResult(name="privacy", passed=True, status="pass", reason="privacy_passed")

    failures: list[str] = []
    for key in sorted(expected["fidelity"]):
        if "/candidate/" not in key:
            continue
        record = by_key.get(key)
        if record is None or not record.get("ok"):
            failures.append(key)
            continue
        checks = ((record.get("detail") or {}).get("privacy") or {}).get("checks")
        if checks is None:
            if record.get("privacy_passed") is not True:
                failures.append(key)
            continue
        hard_failed = False
        for check in checks:
            name = str(check.get("name", ""))
            if ".attack" in name or not check.get("measured", True):
                continue
            if not _poolable_guard_check(name) and not check.get("passed"):
                hard_failed = True
        if hard_failed:
            failures.append(key)

    pooled, pooled_failures = _pooled_guard_results(
        fidelity_records,
        control_waiver=_guard_control_policy(policy),
        paired_control=_paired_control_policy(policy),
    )
    failures.extend(pooled_failures)
    if failures:
        return GateResult(
            name="privacy",
            passed=False,
            status="fail",
            reason="privacy_guard_failed",
            detail={"failed": failures, "pooled": pooled},
        )
    return GateResult(name="privacy", passed=True, status="pass", reason="privacy_passed", detail={"pooled": pooled})


def _privacy_attacks_gate(
    fidelity_records: Sequence[dict[str, Any]],
    expected: dict[str, set[str]],
    policy: dict[str, Any] | None = None,
) -> GateResult:
    """Compatibility wrapper: returns the primary (blocking or sole) privacy-attacks gate."""
    return _privacy_attacks_gates(fidelity_records, expected, policy)[0]


def _privacy_attacks_gates(
    fidelity_records: Sequence[dict[str, Any]], expected: dict[str, set[str]], policy: dict[str, Any] | None = None
) -> list[GateResult]:
    """Measured attack failures block; unmeasured attacks are a separate informational gate.

    Unmeasured attacks do not flip `privacy_passed` (phase-1 soft gate). They remain visible via per-attack
    coverage, an unmeasured count, and the informational verdict reason `privacy_attacks_unmeasured`, which
    never counts as a pass of the attack gate and never flips accept/reject on its own.
    """
    detail = _privacy_attack_gate_detail(fidelity_records, expected, policy)
    failed, has_unmeasured = detail["failed"], bool(detail["unmeasured_samples"] or detail["unmeasured_count"])
    gates: list[GateResult] = []
    if failed:
        gates.append(
            GateResult(
                name="privacy_attacks",
                passed=False,
                status="fail",
                reason="privacy_attacks_failed",
                detail=detail,
            )
        )
    elif not has_unmeasured:
        gates.append(
            GateResult(
                name="privacy_attacks", passed=True, status="pass", reason="privacy_attacks_passed", detail=detail
            )
        )
    if has_unmeasured:
        gates.append(
            GateResult(
                name="privacy_attacks",
                passed=True,
                status="inconclusive",
                reason="privacy_attacks_unmeasured",
                detail=detail,
                informational=True,
            )
        )
    return gates


def _privacy_attack_gate_detail(  # noqa: PLR0912
    fidelity_records: Sequence[dict[str, Any]], expected: dict[str, set[str]], policy: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Aggregates measured failures, unmeasured counts, and per-attack coverage across candidate samples."""
    from profiler_bench.runner.scorer import attack_coverage  # noqa: PLC0415

    by_key = {_sample_key(record): record for record in fidelity_records}
    failed: list[str] = []
    unmeasured_keys: list[str] = []
    unmeasured_count = 0
    by_attack: dict[str, dict[str, int | float]] = {}
    for key in sorted(expected["fidelity"]):
        if "/candidate/" not in key:
            continue
        record = by_key.get(key)
        if record is None or not record.get("ok"):
            continue
        attacks = record.get("privacy_attacks") or {}
        coverage = attack_coverage(attacks)
        sample_unmeasured = record.get("privacy_attacks_unmeasured_count")
        if sample_unmeasured is None:
            sample_unmeasured = sum(1 for result in attacks.values() if not result.get("measured"))
        sample_unmeasured = int(sample_unmeasured or 0)
        unmeasured_count += sample_unmeasured
        if not _pooled_privacy_policy(policy) and any(
            result.get("measured") and not result.get("passed") for result in attacks.values()
        ):
            failed.append(key)
        if sample_unmeasured > 0:
            unmeasured_keys.append(key)
        for attack, values in coverage.items():
            aggregate = by_attack.setdefault(attack, {"measured": 0, "unmeasured": 0, "failed": 0, "total": 0})
            for name in ("measured", "unmeasured", "failed", "total"):
                aggregate[name] += int(values[name])
    for values in by_attack.values():
        values["measured_share"] = int(values["measured"]) / int(values["total"])
    pooled: dict[str, Any] = {}
    if _pooled_privacy_policy(policy):
        pooled, failed_groups = _pooled_attack_results(
            fidelity_records,
            paired_control=_paired_control_policy(policy),
            powered_backstop=_powered_backstop_policy(policy),
        )
        failed.extend(failed_groups)
        for values in by_attack.values():
            values["failed"] = 0
        for label in failed_groups:
            attack = label.partition(".attack.")[2].split("[", 1)[0] or "all"
            if attack in by_attack:
                by_attack[attack]["failed"] = int(by_attack[attack]["failed"]) + 1
    return {
        "unmeasured_count": unmeasured_count,
        "unmeasured_samples": unmeasured_keys,
        "coverage": by_attack,
        "failed": failed,
        "pooled": pooled,
    }


def _pooled_privacy_policy(policy: dict[str, Any] | None) -> bool:
    """Whether the recorded policy opts into seed-pooled privacy gates."""
    if policy is None:
        return False
    try:
        return tuple(int(part) for part in str(policy.get("version", "0")).split(".")) >= (3, 3, 0)
    except ValueError:
        return False


def _guard_control_policy(policy: dict[str, Any] | None) -> bool:
    """Whether guard controls and real-holdout privacy use seed-pooled policy 3.4 rules."""
    if policy is None:
        return False
    try:
        return tuple(int(part) for part in str(policy.get("version", "0")).split(".")) >= (3, 4, 0)
    except ValueError:
        return False


def _paired_control_policy(policy: dict[str, Any] | None) -> bool:
    """Whether control waivers require a clearly positive paired seed difference."""
    if policy is None:
        return False
    try:
        return tuple(int(part) for part in str(policy.get("version", "0")).split(".")) >= (3, 5, 0)
    except ValueError:
        return False


def _powered_backstop_policy(policy: dict[str, Any] | None) -> bool:
    """Whether single-seed attack backstops require at least 30 control failures."""
    if policy is None:
        return False
    try:
        return tuple(int(part) for part in str(policy.get("version", "0")).split(".")) >= (3, 6, 0)
    except ValueError:
        return False


def _seed_pool(values: Sequence[float]) -> BootstrapCI:
    """Pools seed estimates by their mean and a deterministic 95% percentile bootstrap over seeds."""
    return paired_bootstrap_ci(values, n_bootstrap=2000, seed=0, confidence=0.95)


def _control_difference(
    candidate: dict[int, dict[str, Any]], control: dict[int, dict[str, Any]], seeds: Sequence[int], field: str
) -> BootstrapCI | None:
    """Returns the paired candidate-minus-control seed interval when every value is comparable."""
    if not seeds or not all(
        candidate[seed].get(field) is not None and control[seed].get(field) is not None for seed in seeds
    ):
        return None
    return _seed_pool([float(candidate[seed][field]) - float(control[seed][field]) for seed in seeds])


def _poolable_guard_check(name: str) -> bool:
    """Whether a privacy check is a seed-pooled excess guard."""
    return name.endswith((".partial_copy_rate_excess", ".match_rate_excess"))


def _pooled_guard_results(
    fidelity_records: Sequence[dict[str, Any]], *, control_waiver: bool, paired_control: bool = False
) -> tuple[dict[str, Any], list[str]]:
    """Pools QI/partial-copy guards and applies an optional seed-aligned baseline waiver."""
    grouped: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for record in fidelity_records:
        if not record.get("ok"):
            continue
        checks = ((record.get("detail") or {}).get("privacy") or {}).get("checks", [])
        for check in checks:
            name = str(check.get("name", ""))
            if _poolable_guard_check(name) and check.get("measured", True):
                grouped[(str(record.get("role")), str(record.get("dataset")), name)][int(record["seed"])] = check

    output: dict[str, Any] = {}
    failed: list[str] = []
    for (role, dataset, name), by_seed in sorted(grouped.items()):
        if role != "candidate":
            continue
        values = [float(check["value"]) for check in by_seed.values()]
        threshold = float(next(iter(by_seed.values()))["threshold"])
        point = _seed_pool(values)
        threshold_fails = point.point > threshold and point.low > 0
        backstop_seeds = sorted(seed for seed, check in by_seed.items() if float(check["value"]) > 3 * threshold)
        backstop = bool(backstop_seeds)
        control_by_seed = grouped.get(("baseline", dataset, name), {})
        shared_seeds = sorted(by_seed.keys() & control_by_seed.keys())
        full_control_coverage = len(shared_seeds) == len(by_seed)
        shared_candidate = (
            _seed_pool([float(by_seed[seed]["value"]) for seed in shared_seeds]) if shared_seeds else None
        )
        control = _seed_pool([float(control_by_seed[seed]["value"]) for seed in shared_seeds]) if shared_seeds else None
        difference = _control_difference(by_seed, control_by_seed, shared_seeds, "value")
        exceeds_control = (
            difference is None or difference.low > 0
            if paired_control
            else control is None or shared_candidate is None or shared_candidate.point > control.point
        )
        backstop_covered = bool(backstop_seeds) and set(backstop_seeds) <= set(shared_seeds)
        backstop_difference = (
            _control_difference(by_seed, control_by_seed, backstop_seeds, "value") if backstop_covered else None
        )
        backstop_exceeds_control = (
            backstop_difference is None or backstop_difference.low > 0 if paired_control else exceeds_control
        )
        if control_waiver:
            threshold_failed = threshold_fails and (not full_control_coverage or exceeds_control)
            backstop_failed = backstop and (not backstop_covered or backstop_exceeds_control)
        else:
            threshold_failed, backstop_failed = threshold_fails, backstop
        group_failed = threshold_failed or backstop_failed
        label = f"{dataset}/{name}"
        output[label] = {
            **point.to_dict(),
            "threshold": threshold,
            "threshold_fails": threshold_fails,
            "control": control.to_dict() if control else None,
            "control_difference": difference.to_dict() if difference else None,
            "control_comparison": (
                "paired candidate-minus-baseline seed difference CI low > 0"
                if paired_control
                else "candidate pooled point > baseline pooled point on measured seed intersection"
            ),
            "control_measured_seeds": shared_seeds,
            "control_covers_candidate": full_control_coverage,
            "exceeds_control": exceeds_control,
            "backstop": backstop,
            "backstop_seeds": backstop_seeds,
            "backstop_covered": backstop_covered,
            "backstop_control_difference": backstop_difference.to_dict() if backstop_difference else None,
            "waived": (threshold_fails or backstop) and not group_failed,
            "failed": group_failed,
            "measured_seeds": len(by_seed),
        }
        if group_failed:
            failed.append(label)
    return output, failed


def _real_holdout_privacy(
    fidelity_records: Sequence[dict[str, Any]], policy: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Evaluates real-holdout privacy from per-check details under the recorded pooled rules."""
    datasets: dict[str, Any] = {}
    failed: list[str] = []
    unmeasured: list[str] = []
    names = sorted({str(record.get("dataset")) for record in fidelity_records})
    for dataset in names:
        records = [record for record in fidelity_records if record.get("dataset") == dataset]
        candidate = [record for record in records if record.get("role") == "candidate" and record.get("ok")]
        paired_control = _paired_control_policy(policy)
        pooled, pooled_failed = _pooled_guard_results(records, control_waiver=True, paired_control=paired_control)
        attacks, attack_failed = _pooled_attack_results(
            records, paired_control=paired_control, powered_backstop=_powered_backstop_policy(policy)
        )
        pooled.update(attacks)
        hard_failed: list[str] = []
        dataset_unmeasured: list[str] = []
        for record in candidate:
            checks = ((record.get("detail") or {}).get("privacy") or {}).get("checks")
            key = _sample_key(record)
            if checks is None:
                status = _privacy_status(record)
                if status == "fail":
                    hard_failed.append(key)
                elif status == "unmeasured":
                    dataset_unmeasured.append(key)
                continue
            if _privacy_status(record) == "unmeasured":
                dataset_unmeasured.append(key)
            for check in checks:
                name = str(check.get("name", ""))
                if (
                    ".attack" not in name
                    and not _poolable_guard_check(name)
                    and check.get("measured", True)
                    and not check.get("passed")
                ):
                    hard_failed.append(f"{key}/{name}")
        dataset_failed = [*hard_failed, *pooled_failed, *attack_failed]
        status = "fail" if dataset_failed else "unmeasured" if dataset_unmeasured else "pass"
        datasets[dataset] = {
            "status": status,
            "pooled": pooled,
            "failed": dataset_failed,
            "unmeasured": dataset_unmeasured,
        }
        failed.extend(dataset_failed)
        unmeasured.extend(dataset_unmeasured)
    return {"datasets": datasets, "failed": sorted(failed), "unmeasured": sorted(unmeasured)}


def _pooled_attack_results(  # noqa: PLR0915
    fidelity_records: Sequence[dict[str, Any]], *, paired_control: bool = False, powered_backstop: bool = False
) -> tuple[dict[str, Any], list[str]]:
    """Returns pooled candidate attack estimates and labels that fail the pooled/control/backstop rules."""
    grouped: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for record in fidelity_records:
        if not record.get("ok"):
            continue
        for name, result in (record.get("privacy_attacks") or {}).items():
            if result.get("measured"):
                grouped[(str(record.get("role")), str(record.get("dataset")), name)][int(record["seed"])] = result

    output: dict[str, Any] = {}
    failed: list[str] = []
    for (role, dataset, name), by_seed in sorted(grouped.items()):
        if role != "candidate":
            continue
        results = list(by_seed.values())
        values = [float(result["value"]) for result in results]
        point = _seed_pool(values)
        control_by_seed = grouped.get(("baseline", dataset, name), {})
        shared_seeds = sorted(by_seed.keys() & control_by_seed.keys())
        full_control_coverage = len(shared_seeds) == len(by_seed)
        membership = name.endswith(".attack.membership_auc")
        backstop_powered_seeds = sorted(
            seed
            for seed, result in by_seed.items()
            if not powered_backstop or _attack_has_backstop_power(result, missing_is_powered=True)
        )
        backstop_seeds = (
            []
            if membership
            else [
                seed
                for seed, result in by_seed.items()
                if seed in backstop_powered_seeds
                and float(result["value"]) > 0.2
                and float(result.get("ci_low") or 0) > 0
            ]
        )
        backstop = bool(backstop_seeds)
        field = "value"
        if membership:
            excess_values = [float(result["excess"]) for result in results if result.get("excess") is not None]
            reference_values = [
                float(result["reference_auc"]) for result in results if result.get("reference_auc") is not None
            ]
            excess = _seed_pool(excess_values) if len(excess_values) == len(results) else None
            reference = _seed_pool(reference_values) if len(reference_values) == len(results) else None
            at_chance = reference is not None and reference.low <= 0.55 and reference.high >= 0.45
            absolute_fails = at_chance and point.low > 0.55
            excess_fails = excess is not None and excess.low > 0.05
            signal = excess if excess_fails and excess is not None else point
            field = "excess" if excess_fails else "value"
            threshold_fails = absolute_fails or excess_fails
            detail = {
                **point.to_dict(),
                "excess": excess.to_dict() if excess else None,
                "reference": reference.to_dict() if reference else None,
                "reference_at_chance": at_chance,
                "absolute_fails": absolute_fails,
                "excess_fails": excess_fails,
            }
        else:
            signal = point
            threshold_fails = point.point > 0.05 and point.low > 0
            detail = {**point.to_dict(), "threshold_fails": threshold_fails}
        difference = _control_difference(by_seed, control_by_seed, shared_seeds, field)
        comparable = difference is not None
        shared_candidate = [float(by_seed[seed][field]) for seed in shared_seeds] if comparable else []
        shared_control = [float(control_by_seed[seed][field]) for seed in shared_seeds] if comparable else []
        control_signal = _seed_pool(shared_control) if shared_control and comparable else None
        candidate_signal = _seed_pool(shared_candidate) if shared_candidate and comparable else signal
        exceeds_control = (
            difference is None or difference.low > 0
            if paired_control
            else control_signal is None or candidate_signal.point > control_signal.point
        )
        threshold_failed = threshold_fails and (not full_control_coverage or exceeds_control)
        powered_control_seeds = {
            seed
            for seed, result in control_by_seed.items()
            if not powered_backstop or _attack_has_backstop_power(result)
        }
        backstop_covered = bool(backstop_seeds) and set(backstop_seeds) <= (set(shared_seeds) & powered_control_seeds)
        backstop_difference = (
            _control_difference(by_seed, control_by_seed, backstop_seeds, field) if backstop_covered else None
        )
        backstop_exceeds_control = (
            backstop_difference is None or backstop_difference.low > 0 if paired_control else exceeds_control
        )
        backstop_failed = backstop and (not backstop_covered or backstop_exceeds_control)
        group_failed = threshold_failed or backstop_failed
        label = f"{dataset}/{name}"
        output[label] = {
            **detail,
            "control": control_signal.to_dict() if control_signal else None,
            "control_difference": difference.to_dict() if difference else None,
            "control_comparison": (
                "paired candidate-minus-baseline seed difference CI low > 0"
                if paired_control
                else "candidate pooled point > baseline pooled point (strict)"
            ),
            "control_measured_seeds": shared_seeds,
            "control_covers_candidate": full_control_coverage,
            "backstop_seeds": sorted(backstop_seeds),
            "backstop_powered_seeds": backstop_powered_seeds,
            "backstop_min_control_failures": 30 if powered_backstop and not membership else None,
            "backstop_covered": backstop_covered,
            "backstop_control_difference": backstop_difference.to_dict() if backstop_difference else None,
            "exceeds_control": exceeds_control,
            "backstop": backstop,
            "failed": group_failed,
            "measured_seeds": len(results),
        }
        if group_failed:
            failed.append(label)
    return output, failed


def _attack_has_backstop_power(result: dict[str, Any], *, missing_is_powered: bool = False) -> bool:
    """Returns whether a risk estimate has at least 30 observed control failures."""
    attacks = result.get("attacks")
    control_rate = result.get("control_rate")
    if attacks is None or control_rate is None:
        return missing_is_powered
    return float(attacks) * (1.0 - float(control_rate)) >= 30


def identical_profiler_builds(run: dict[str, Any]) -> bool:
    """Returns whether baseline and candidate are the same wheel/src content with the same features.

    Same profiler content with different feature sets is a real comparison, not a control.
    """
    baseline = run.get("baseline") or {}
    candidate = run.get("candidate") or {}
    return _same_profiler_content(baseline, candidate) and _feature_list(run, "baseline") == _feature_list(
        run, "candidate"
    )


def _same_profiler_content(baseline: dict[str, Any], candidate: dict[str, Any]) -> bool:
    """True when both builds name the same profiler source hash or wheel digest."""
    if baseline.get("profiler_src_hash") is not None and candidate.get("profiler_src_hash") is not None:
        return baseline.get("profiler_src_hash") == candidate.get("profiler_src_hash")
    if baseline.get("wheel_sha256") is not None and candidate.get("wheel_sha256") is not None:
        return baseline.get("wheel_sha256") == candidate.get("wheel_sha256")
    return False


def _feature_list(run: dict[str, Any], role: str) -> list[str]:
    """Returns the sorted feature names recorded for a build role."""
    keyed = run.get(f"{role}_features")
    if keyed is None:
        keyed = (run.get(role) or {}).get("features")
    return sorted(str(item) for item in (keyed or []))


def _control_guard(run: dict[str, Any]) -> GateResult:
    """Control runs and identical profiler builds can never be accepted."""
    baseline = run.get("baseline") or {}
    candidate = run.get("candidate") or {}
    same_content = _same_profiler_content(baseline, candidate)
    baseline_features = _feature_list(run, "baseline")
    candidate_features = _feature_list(run, "candidate")
    identical = identical_profiler_builds(run)
    if run.get("control") or identical:
        return GateResult(
            name="control",
            passed=False,
            status="inconclusive",
            reason="control",
            detail={
                "control": bool(run.get("control")),
                "same_profiler_content": same_content,
                "same_profiler_src_hash": bool(
                    baseline.get("profiler_src_hash") is not None
                    and baseline.get("profiler_src_hash") == candidate.get("profiler_src_hash")
                ),
                "same_features": baseline_features == candidate_features,
                "baseline_hash": baseline.get("profiler_src_hash") or baseline.get("wheel_sha256"),
                "candidate_hash": candidate.get("profiler_src_hash") or candidate.get("wheel_sha256"),
                "baseline_features": baseline_features,
                "candidate_features": candidate_features,
            },
        )
    return GateResult(name="control", passed=True, status="pass", reason="distinct_builds")


def _accuracy_targets(proposal: dict[str, Any]) -> list[str]:
    """Returns accuracy target datasets from the structured proposal form."""
    targets = proposal.get("targets")
    if not isinstance(targets, dict):
        return []
    datasets = targets.get("datasets") or []
    return [str(dataset) for dataset in datasets]


def _accuracy_gates(
    fidelity_records: Sequence[dict[str, Any]], policy: dict[str, Any], targets: Sequence[str] = ()
) -> list[GateResult]:
    cfg = policy.get("accuracy", {})
    boot = policy.get("bootstrap", {})
    paired = _paired_relative(fidelity_records)
    if not paired:
        gates = [
            GateResult(
                name="accuracy_mean",
                passed=False,
                status="fail",
                reason="no_fidelity_pairs",
            )
        ]
        if targets:
            gates.append(_targeted_accuracy_gate({}, targets, cfg, boot))
        return gates
    per_dataset_means = {dataset: float(sum(diffs) / len(diffs)) for dataset, diffs in paired.items()}
    mean_ci = stratified_dataset_mean_ci(
        paired,
        n_bootstrap=int(boot.get("samples", 2000)),
        seed=int(boot.get("seed", 0)),
        confidence=float(boot.get("confidence", 0.95)),
    )
    min_improvement = float(cfg.get("min_mean_improvement", 0.005))
    ci_floor = float(cfg.get("ci_lower_must_exceed", 0.0))
    gates = [_improvement_gate("accuracy_mean", mean_ci, min_improvement, ci_floor)]
    gates[0].detail["estimand"] = (
        "equally weighted mean across datasets of per-dataset mean paired differences; "
        "stratified bootstrap resamples seeds within each dataset (datasets are fixed strata). "
        "A hierarchical bootstrap that also resamples datasets is an unused alternative."
    )
    gates[0].detail["per_dataset_mean_improvement"] = per_dataset_means
    gates[0].detail["mean_across_datasets"] = float(sum(per_dataset_means.values()) / len(per_dataset_means))

    if targets:
        gates.append(_targeted_accuracy_gate(paired, targets, cfg, boot))

    max_reg = float(cfg.get("max_dataset_regression", 0.01))
    reg_details = {}
    reg_status: Literal["pass", "fail", "inconclusive"] = "pass"
    reg_reason = "no_reconstruction_regression"
    for dataset, diffs in paired.items():
        regressions = [-diff for diff in diffs]
        ci = paired_bootstrap_ci(
            regressions,
            statistic="mean",
            n_bootstrap=int(boot.get("samples", 2000)),
            seed=int(boot.get("seed", 0)) + 1,
            confidence=float(boot.get("confidence", 0.95)),
        )
        reg_details[dataset] = ci.to_dict()
        if ci.high >= max_reg:
            if ci.low < max_reg:
                reg_status = "inconclusive" if reg_status != "fail" else reg_status
                reg_reason = "reconstruction_regression_inconclusive"
            else:
                reg_status = "fail"
                reg_reason = "reconstruction_regression"
    gates.append(
        GateResult(
            name="accuracy_per_dataset",
            passed=reg_status == "pass",
            status=reg_status,
            reason=reg_reason,
            detail={"datasets": reg_details, "max_regression": max_reg},
        )
    )

    structure_paired = _paired_structure(fidelity_records)
    max_struct = float(cfg.get("max_structure_regression", 0.02))
    struct_details = {}
    struct_status: Literal["pass", "fail", "inconclusive"] = "pass"
    struct_reason = "no_structure_regression"
    for dataset, diffs in structure_paired.items():
        regressions = [-diff for diff in diffs]
        ci = paired_bootstrap_ci(
            regressions,
            statistic="mean",
            n_bootstrap=int(boot.get("samples", 2000)),
            seed=int(boot.get("seed", 0)) + 2,
            confidence=float(boot.get("confidence", 0.95)),
        )
        struct_details[dataset] = ci.to_dict()
        if ci.high >= max_struct:
            if ci.low < max_struct:
                struct_status = "inconclusive" if struct_status != "fail" else struct_status
                struct_reason = "structure_regression_inconclusive"
            else:
                struct_status = "fail"
                struct_reason = "structure_regression"
    gates.append(
        GateResult(
            name="structure",
            passed=struct_status == "pass",
            status=struct_status,
            reason=struct_reason,
            detail={"datasets": struct_details, "max_regression": max_struct},
        )
    )
    return gates


def _targeted_accuracy_gate(
    paired: dict[str, list[float]], targets: Sequence[str], cfg: dict[str, Any], boot: dict[str, Any]
) -> GateResult:
    """Requires every declared dataset to clear the targeted point and CI bounds."""
    required = float(cfg.get("min_target_improvement", 0.01))
    ci_floor = float(cfg.get("ci_lower_must_exceed", 0.0))
    details: dict[str, Any] = {}
    status: Literal["pass", "fail", "inconclusive"] = "pass"
    reason = "targets_improved"
    for target in targets:
        diffs = paired.get(target)
        if not diffs:
            status = "fail"
            reason = "target_missing"
            details[target] = {"missing": True}
            continue
        ci = paired_bootstrap_ci(
            diffs,
            statistic="mean",
            n_bootstrap=int(boot.get("samples", 2000)),
            seed=int(boot.get("seed", 0)) + 5,
            confidence=float(boot.get("confidence", 0.95)),
        )
        details[target] = ci.to_dict()
        if ci.low <= ci_floor < ci.high:
            if status != "fail":
                status = "inconclusive"
                reason = "target_improvement_inconclusive"
        elif ci.point < required or ci.low <= ci_floor:
            status = "fail"
            reason = "target_improvement_insufficient"
    return GateResult(
        name="accuracy_targeted",
        passed=status == "pass",
        status=status,
        reason=reason,
        detail={"targets": details, "min_target_improvement": required, "ci_lower_must_exceed": ci_floor},
    )


def _accuracy_regression_gates(fidelity_records: Sequence[dict[str, Any]], policy: dict[str, Any]) -> list[GateResult]:
    """Speed proposals still require reconstruction not to regress."""
    return [gate for gate in _accuracy_gates(fidelity_records, policy) if gate.name != "accuracy_mean"]


def _discriminator_gates(
    fidelity_records: Sequence[dict[str, Any]], policy: dict[str, Any], targets: Sequence[str] = ()
) -> list[GateResult]:
    """Discriminator-first accuracy gates (policy `accuracy_metric: discriminator`).

    Improvement is baseline minus candidate `discriminator_gap`, paired by (dataset, seed). Paths (either accepts):
    `accuracy_mean`, the equally weighted mean over datasets, and `accuracy_targeted`. Guards (each rejects):
    `discriminator_per_dataset` (no dataset's gap worsens beyond `max_dataset_regression`),
    `reconstruction_groups` (no `guard_groups` group of any dataset drops beyond `max_group_regression`), and the
    composite `accuracy_per_dataset` and `structure` gates of the composite policy, unchanged.
    """
    cfg = policy.get("discriminator", {})
    boot = policy.get("bootstrap", {})
    n_bootstrap, seed = int(boot.get("samples", 2000)), int(boot.get("seed", 0))
    confidence = float(boot.get("confidence", 0.95))
    worsened = _paired_field(fidelity_records, "discriminator_gap")
    paired = {dataset: [-diff for diff in diffs] for dataset, diffs in worsened.items()}
    if paired:
        mean_ci = stratified_dataset_mean_ci(paired, n_bootstrap=n_bootstrap, seed=seed, confidence=confidence)
        floor = float(cfg.get("ci_lower_must_exceed", 0.0))
        mean = _improvement_gate("accuracy_mean", mean_ci, float(cfg.get("min_mean_improvement", 0.01)), floor)
        mean.detail |= {
            "metric": "discriminator_gap",
            "estimand": (
                "equally weighted mean across datasets of per-dataset mean paired gap improvements "
                "(baseline minus candidate); stratified bootstrap resamples seeds within each dataset"
            ),
            "per_dataset_mean_improvement": {d: sum(v) / len(v) for d, v in paired.items()},
        }
    else:
        mean = GateResult(name="accuracy_mean", passed=False, status="fail", reason="no_discriminator_pairs")
    gates = [mean]
    if targets:
        gates.append(_discriminator_targeted_gate(fidelity_records, paired, targets, cfg, boot))
    gates.append(
        _ceiling_gate(
            "discriminator_per_dataset",
            worsened,
            float(cfg.get("max_dataset_regression", 0.02)),
            boot,
            seed_offset=6,
            reason="discriminator_regression",
        )
    )
    gates.append(
        _ceiling_gate(
            "reconstruction_groups",
            _paired_groups(fidelity_records, list(cfg.get("guard_groups", ["keys", "foreign_keys", "constraints"]))),
            float(cfg.get("max_group_regression", 0.02)),
            boot,
            seed_offset=7,
            reason="group_regression",
        )
    )
    gates.extend(_accuracy_regression_gates(fidelity_records, policy))
    return gates


def _discriminator_targeted_gate(
    fidelity_records: Sequence[dict[str, Any]],
    paired: dict[str, list[float]],
    targets: Sequence[str],
    cfg: dict[str, Any],
    boot: dict[str, Any],
) -> GateResult:
    """Passes when at least one declared target improves and none gets worse beyond noise.

    A target improves when its mean gap improvement is at least `min_target_improvement` and its CI lower bound
    exceeds `ci_lower_must_exceed`; it is worse when the CI upper bound is below `-noise_floor`. A target whose
    baseline gap is at most `noise_floor` cannot improve: it is marked saturated and only checked for getting worse. Missing
    or worse targets fail; otherwise an improved target passes, a CI straddling the floor is inconclusive, and
    `targets_saturated` or `target_improvement_insufficient` fails.
    """
    required = float(cfg.get("min_target_improvement", 0.02))
    floor = float(cfg.get("ci_lower_must_exceed", 0.0))
    noise = float(cfg.get("noise_floor", 0.005))
    baseline = _role_means(fidelity_records, "discriminator_gap", "baseline")
    details: dict[str, Any] = {}
    outcome: dict[str, list[str]] = defaultdict(list)
    for target in targets:
        diffs = paired.get(target)
        if not diffs:
            details[target] = {"missing": True}
            outcome["missing"].append(target)
            continue
        ci = paired_bootstrap_ci(
            diffs,
            statistic="mean",
            n_bootstrap=int(boot.get("samples", 2000)),
            seed=int(boot.get("seed", 0)) + 5,
            confidence=float(boot.get("confidence", 0.95)),
        )
        saturated = baseline.get(target, 1.0) <= noise
        details[target] = ci.to_dict() | {"baseline_gap": baseline.get(target), "saturated": saturated}
        if ci.high < -noise:
            outcome["worse"].append(target)
        elif saturated:
            outcome["saturated"].append(target)
        elif ci.point >= required and ci.low > floor:
            outcome["improved"].append(target)
        elif ci.low <= floor < ci.high:
            outcome["inconclusive"].append(target)
    status: Literal["pass", "fail", "inconclusive"] = "fail"
    if outcome["missing"]:
        reason = "target_missing"
    elif outcome["worse"]:
        reason = "target_worsened"
    elif outcome["improved"]:
        status, reason = "pass", "targets_improved"
    elif outcome["inconclusive"]:
        status, reason = "inconclusive", "target_improvement_inconclusive"
    elif len(outcome["saturated"]) == len(targets):
        reason = "targets_saturated"
    else:
        reason = "target_improvement_insufficient"
    return GateResult(
        name="accuracy_targeted",
        passed=status == "pass",
        status=status,
        reason=reason,
        detail={
            "metric": "discriminator_gap",
            "targets": details,
            "outcome": dict(outcome),
            "min_target_improvement": required,
            "ci_lower_must_exceed": floor,
            "noise_floor": noise,
        },
    )


def _ceiling_gate(
    name: str,
    regressions: dict[str, list[float]],
    limit: float,
    boot: dict[str, Any],
    *,
    seed_offset: int,
    reason: str,
) -> GateResult:
    """Fails when a key's mean regression CI lies above `limit`; inconclusive when the CI straddles it."""
    details = {}
    status: Literal["pass", "fail", "inconclusive"] = "pass"
    code = f"no_{reason}"
    for key, values in sorted(regressions.items()):
        ci = paired_bootstrap_ci(
            values,
            statistic="mean",
            n_bootstrap=int(boot.get("samples", 2000)),
            seed=int(boot.get("seed", 0)) + seed_offset,
            confidence=float(boot.get("confidence", 0.95)),
        )
        details[key] = ci.to_dict()
        if ci.low > limit:
            status, code = "fail", reason
        elif ci.high > limit and status != "fail":
            status, code = "inconclusive", f"{reason}_inconclusive"
    return GateResult(
        name=name,
        passed=status == "pass",
        status=status,
        reason=code,
        detail={"regressions": details, "max_regression": limit},
    )


def discriminator_summary(fidelity_records: Sequence[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    """Returns, per dataset, both builds' mean discriminator gap, AUC, and log-loss and the paired regression CI."""
    boot = policy.get("bootstrap", {})
    paired = _paired_field(fidelity_records, "discriminator_gap")
    datasets = sorted({str(r["dataset"]) for r in fidelity_records if r.get("kind") == "fidelity" and r.get("ok")})
    return {dataset: _discriminator_detail(fidelity_records, dataset, paired, boot) for dataset in datasets}


def _discriminator_detail(
    fidelity_records: Sequence[dict[str, Any]], dataset: str, paired: dict[str, list[float]], boot: dict[str, Any]
) -> dict[str, Any]:
    rows = [r for r in fidelity_records if r.get("ok") and r.get("dataset") == dataset]
    detail: dict[str, Any] = {}
    for role in ("baseline", "candidate"):
        for field_name in ("discriminator_gap", "discriminator_auc", "discriminator_log_loss"):
            values = [float(r[field_name]) for r in rows if r.get("role") == role and r.get(field_name) is not None]
            if values:
                detail[f"{role}_{field_name.removeprefix('discriminator_')}"] = sum(values) / len(values)
    if paired.get(dataset):
        detail["regression"] = paired_bootstrap_ci(
            paired[dataset],
            n_bootstrap=int(boot.get("samples", 2000)),
            seed=int(boot.get("seed", 0)) + 6,
            confidence=float(boot.get("confidence", 0.95)),
        ).to_dict()
    return detail


def _combine_accuracy(
    gates: Sequence[GateResult], *, targeted: bool
) -> tuple[Verdict, Literal["mean", "targeted"] | None]:
    """Combines unchanged common gates with mean-or-targeted accuracy paths."""
    by_name = {gate.name: gate for gate in gates}
    path_names = {"accuracy_mean", "accuracy_targeted"}
    common = [gate for gate in gates if gate.name not in path_names]
    common_verdict = _combine(common)
    if common_verdict != "accepted":
        return common_verdict, None

    mean = by_name["accuracy_mean"]
    if mean.status == "pass":
        return "accepted", "mean"
    if targeted:
        target = by_name["accuracy_targeted"]
        if target.status == "pass":
            return "accepted", "targeted"
        if target.status == "inconclusive":
            return "inconclusive", None
    if mean.status == "inconclusive":
        return "inconclusive", None
    return "rejected", None


def _reasons(gates: Sequence[GateResult], *, accuracy_path: Literal["mean", "targeted"] | None) -> list[str]:
    """Returns blocking reasons, excluding an unused accuracy path after acceptance."""
    unused_path = (
        "accuracy_targeted" if accuracy_path == "mean" else "accuracy_mean" if accuracy_path == "targeted" else None
    )
    return [gate.reason for gate in gates if gate.status != "pass" and gate.name != unused_path]


def _speed_gates(
    speed_records: Sequence[dict[str, Any]],
    policy: dict[str, Any],
    proposal: dict[str, Any],
) -> list[GateResult]:
    cfg = policy.get("speed", {})
    boot = policy.get("bootstrap", {})
    targets = proposal.get("targets") or []
    if isinstance(targets, dict):
        target_keys = [str(item) for item in targets.get("speed", targets.get("datasets", []))]
    else:
        target_keys = [str(item) for item in targets]

    paired_wall = _paired_metric(speed_records, "wall_s")
    paired_cpu = _paired_metric(speed_records, "cpu_s")
    paired_rss = _paired_metric(speed_records, "peak_rss_bytes")
    if not paired_wall:
        return [GateResult(name="speed_target", passed=False, status="fail", reason="no_speed_pairs")]

    min_imp = float(cfg.get("min_target_improvement", 0.05))
    target_hits = []
    target_detail = {}
    for key, pairs in paired_wall.items():
        case_id = f"{key[0]}@{key[1]}"
        if target_keys and case_id not in target_keys and key[0] not in target_keys:
            continue
        improvements = [(base - cand) / base for base, cand in pairs if base > 0]
        if not improvements:
            continue
        ci = paired_bootstrap_ci(
            improvements,
            statistic="median",
            n_bootstrap=int(boot.get("samples", 2000)),
            seed=int(boot.get("seed", 0)) + 3,
            confidence=float(boot.get("confidence", 0.95)),
        )
        target_detail[case_id] = ci.to_dict()
        if ci.low >= min_imp:
            target_hits.append(case_id)
        elif ci.high > min_imp > ci.low:
            target_hits.append(f"{case_id}:inconclusive")

    if any(not item.endswith(":inconclusive") for item in target_hits):
        target_gate = GateResult(
            name="speed_target",
            passed=True,
            status="pass",
            reason="target_improved",
            detail={"targets": target_detail, "hits": target_hits},
        )
    elif any(item.endswith(":inconclusive") for item in target_hits):
        target_gate = GateResult(
            name="speed_target",
            passed=False,
            status="inconclusive",
            reason="target_improvement_inconclusive",
            detail={"targets": target_detail, "hits": target_hits},
        )
    else:
        target_gate = GateResult(
            name="speed_target",
            passed=False,
            status="fail",
            reason="no_target_improvement",
            detail={"targets": target_detail, "required": min_imp},
        )

    max_wall = float(cfg.get("max_wall_regression", 0.10))
    max_cpu = float(cfg.get("max_cpu_regression", 0.10))
    max_rss_frac = float(cfg.get("max_rss_regression_frac", 0.05))
    max_rss_abs = float(cfg.get("max_rss_regression_abs_mib", 64.0)) * 1024 * 1024

    guard = _regression_guard(
        paired_wall,
        paired_cpu,
        paired_rss,
        max_wall=max_wall,
        max_cpu=max_cpu,
        max_rss_frac=max_rss_frac,
        max_rss_abs=max_rss_abs,
        boot=boot,
    )
    return [target_gate, guard]


def _accuracy_speed_guard(speed_records: Sequence[dict[str, Any]], policy: dict[str, Any]) -> GateResult:
    """Rejects only a large wall-time regression when accuracy runs record one speed pair."""
    cfg = policy.get("speed", {})
    configured = cfg.get("accuracy_max_wall_regression")
    if configured is None:
        return GateResult(
            name="accuracy_speed_guard",
            passed=True,
            status="pass",
            reason="not_configured",
            detail={},
        )
    limit = float(configured)
    regressions = {
        f"{dataset}@{tier}": max((candidate - baseline) / baseline for baseline, candidate in pairs if baseline > 0)
        for (dataset, tier), pairs in _paired_metric(speed_records, "wall_s").items()
        if any(baseline > 0 for baseline, _ in pairs)
    }
    failed = {case: value for case, value in regressions.items() if value > limit}
    return GateResult(
        name="accuracy_speed_guard",
        passed=not failed,
        status="pass" if not failed else "fail",
        reason="no_large_wall_regression" if not failed else "large_wall_regression",
        detail={"max_wall_regression": limit, "regressions": regressions, "failed": failed},
    )


def _regression_guard(
    paired_wall: dict[tuple[str, str], list[tuple[float, float]]],
    paired_cpu: dict[tuple[str, str], list[tuple[float, float]]],
    paired_rss: dict[tuple[str, str], list[tuple[float, float]]],
    *,
    max_wall: float,
    max_cpu: float,
    max_rss_frac: float,
    max_rss_abs: float,
    boot: dict[str, Any],
) -> GateResult:
    detail: dict[str, Any] = {}
    status: Literal["pass", "fail", "inconclusive"] = "pass"
    reason = "no_speed_regression"
    # RSS bound is max(frac * baseline, abs_bytes): compare (cand-base) / max(base, abs/frac) to frac.
    for key, pairs in paired_wall.items():
        case_id = f"{key[0]}@{key[1]}"
        wall_reg = [(cand - base) / base for base, cand in pairs if base > 0]
        cpu_pairs = paired_cpu.get(key, [])
        cpu_reg = [(cand - base) / base for base, cand in cpu_pairs if base > 0]
        rss_pairs = paired_rss.get(key, [])
        rss_reg = []
        for base, cand in rss_pairs:
            if base <= 0:
                continue
            rss_reg.append((cand - base) / max(base, max_rss_abs / max_rss_frac))
        case_detail: dict[str, Any] = {}
        for name, regs, limit in (
            ("wall", wall_reg, max_wall),
            ("cpu", cpu_reg, max_cpu),
            ("rss", rss_reg, max_rss_frac),
        ):
            if not regs:
                continue
            ci = paired_bootstrap_ci(
                regs,
                statistic="median",
                n_bootstrap=int(boot.get("samples", 2000)),
                seed=int(boot.get("seed", 0)) + 4,
                confidence=float(boot.get("confidence", 0.95)),
            )
            case_detail[name] = ci.to_dict()
            if name == "rss":
                case_detail["rss_bound"] = "max(frac * baseline_rss, abs_mib)"
            if ci.high > limit:
                if ci.low < limit:
                    status = "inconclusive" if status != "fail" else status
                    reason = f"{name}_regression_inconclusive"
                else:
                    status = "fail"
                    reason = f"{name}_regression"
        detail[case_id] = case_detail
    return GateResult(
        name="speed_guards",
        passed=status == "pass",
        status=status,
        reason=reason,
        detail=detail,
    )


def _improvement_gate(name: str, ci: BootstrapCI, min_improvement: float, ci_floor: float) -> GateResult:
    detail = {"ci": ci.to_dict(), "min_improvement": min_improvement, "ci_floor": ci_floor}
    if ci.point >= min_improvement and ci.low > ci_floor:
        return GateResult(name=name, passed=True, status="pass", reason="accuracy_improved", detail=detail)
    if ci.crosses_zero() or ci.low <= ci_floor < ci.high:
        return GateResult(
            name=name, passed=False, status="inconclusive", reason="accuracy_crossing_interval", detail=detail
        )
    return GateResult(name=name, passed=False, status="fail", reason="accuracy_insufficient", detail=detail)


def _combine(gates: Sequence[GateResult]) -> Verdict:
    blocking = [gate for gate in gates if not gate.informational]
    if any(gate.status == "fail" for gate in blocking):
        return "rejected"
    if any(gate.status == "inconclusive" for gate in blocking):
        return "inconclusive"
    if all(gate.passed for gate in blocking):
        return "accepted"
    return "inconclusive"


def _sample_key(record: dict[str, Any]) -> str:
    parts = [str(record.get("kind")), str(record.get("role")), str(record.get("dataset")), str(record.get("tier"))]
    if "sample_index" in record:
        parts.append(str(record["sample_index"]))
    if "seed" in record:
        parts.append(f"seed-{record['seed']}")
    return "/".join(parts)


def _paired_relative(records: Sequence[dict[str, Any]]) -> dict[str, list[float]]:
    by: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    for record in records:
        if record.get("kind") != "fidelity" or not record.get("ok"):
            continue
        if record.get("relative_reconstruction") is None:
            continue
        key = (str(record["dataset"]), int(record["seed"]))
        by[key][str(record["role"])] = float(record["relative_reconstruction"])
    paired: dict[str, list[float]] = defaultdict(list)
    for (dataset, _seed), roles in sorted(by.items()):
        if "baseline" in roles and "candidate" in roles:
            paired[dataset].append(roles["candidate"] - roles["baseline"])
    return dict(paired)


def _paired_field(records: Sequence[dict[str, Any]], name: str) -> dict[str, list[float]]:
    """Returns candidate minus baseline of a numeric record field per dataset, paired by seed; nulls are skipped."""
    by: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    for record in records:
        if record.get("kind") != "fidelity" or not record.get("ok") or record.get(name) is None:
            continue
        by[(str(record["dataset"]), int(record["seed"]))][str(record["role"])] = float(record[name])
    paired: dict[str, list[float]] = defaultdict(list)
    for (dataset, _seed), roles in sorted(by.items()):
        if "baseline" in roles and "candidate" in roles:
            paired[dataset].append(roles["candidate"] - roles["baseline"])
    return dict(paired)


def _paired_groups(records: Sequence[dict[str, Any]], groups: Sequence[str]) -> dict[str, list[float]]:
    """Returns baseline minus candidate of each guard group per `dataset:group`, paired by seed."""
    by: dict[tuple[str, int], dict[str, dict[str, float]]] = defaultdict(dict)
    for record in records:
        if record.get("kind") == "fidelity" and record.get("ok"):
            values = record.get("reconstruction_groups") or {}
            by[(str(record["dataset"]), int(record["seed"]))][str(record["role"])] = values
    paired: dict[str, list[float]] = defaultdict(list)
    for (dataset, _seed), roles in sorted(by.items()):
        base, cand = roles.get("baseline"), roles.get("candidate")
        if base is None or cand is None:
            continue
        for group in groups:
            if group in base and group in cand:
                paired[f"{dataset}:{group}"].append(float(base[group]) - float(cand[group]))
    return dict(paired)


def _role_means(records: Sequence[dict[str, Any]], name: str, role: str) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for record in records:
        if record.get("ok") and record.get("role") == role and record.get(name) is not None:
            values[str(record["dataset"])].append(float(record[name]))
    return {dataset: sum(v) / len(v) for dataset, v in values.items()}


def _paired_structure(records: Sequence[dict[str, Any]]) -> dict[str, list[float]]:
    by: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    for record in records:
        if record.get("kind") != "fidelity" or not record.get("ok"):
            continue
        if record.get("structure") is None:
            continue
        key = (str(record["dataset"]), int(record["seed"]))
        by[key][str(record["role"])] = float(record["structure"])
    paired: dict[str, list[float]] = defaultdict(list)
    for (dataset, _seed), roles in sorted(by.items()):
        if "baseline" in roles and "candidate" in roles:
            paired[dataset].append(roles["candidate"] - roles["baseline"])
    return dict(paired)


def _paired_metric(records: Sequence[dict[str, Any]], metric: str) -> dict[tuple[str, str], list[tuple[float, float]]]:
    by: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    for record in records:
        if record.get("kind") != "speed" or not record.get("ok"):
            continue
        if record.get(metric) is None:
            continue
        key = (str(record["dataset"]), str(record["tier"]), int(record["sample_index"]))
        by[key][str(record["role"])] = float(record[metric])
    paired: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for (dataset, tier, _idx), roles in sorted(by.items()):
        if "baseline" in roles and "candidate" in roles:
            paired[(dataset, tier)].append((roles["baseline"], roles["candidate"]))
    return dict(paired)
