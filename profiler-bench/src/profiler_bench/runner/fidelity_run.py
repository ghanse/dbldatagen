"""Fidelity samples on the active Spark session."""

# Compatibility keyword arguments are ignored while callers migrate to the active-session API.
# ruff: noqa: ANN401

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from profiler_bench.runner.measure import rotate_order
from profiler_bench.runner.scorer import FidelityScores, Scorer, attack_status


def paired_seeds(k: int, *, start: int = 0) -> list[int]:
    return list(range(start, start + k))


def run_fidelity_samples(
    *,
    speed_records: Sequence[dict[str, Any]],
    scorer_baseline: Scorer,
    scorer_candidate: Scorer,
    datasets: Sequence[str],
    policy: dict[str, Any],
    samples_dir: Path,
    dataset_seed: int = 0,
    cached_baseline: Mapping[str, Sequence[dict[str, Any]]] | None = None,
    baseline_features: Sequence[str] | None = None,
    candidate_features: Sequence[str] | None = None,
    candidate_privacy: Mapping[str, Any] | None = None,
    **_unused: Any,
) -> list[dict[str, Any]]:
    """Scores every role/dataset/seed in process using the active Spark session."""
    tier = str(policy.get("fidelity_tier", "s"))
    seeds = paired_seeds(int(policy.get("fidelity_seeds", 5)))
    profiles = _representative_profiles(speed_records, datasets, tier)
    scorers = {"baseline": scorer_baseline, "candidate": scorer_candidate}
    features = {
        "baseline": frozenset(baseline_features or ()),
        "candidate": frozenset(candidate_features or ()),
    }
    cached = cached_baseline or {}
    records: list[dict[str, Any]] = []
    for case_index, dataset in enumerate(datasets):
        for role in rotate_order(0, case_index):
            if role == "baseline" and dataset in cached:
                role_records = [dict(record) for record in cached[dataset]]
                for record in role_records:
                    record.setdefault("features", sorted(features[role]))
            elif dataset not in profiles.get(role, {}):
                role_records = [
                    _failed_seed(
                        role,
                        dataset,
                        tier,
                        seed,
                        "MissingProfileError",
                        "missing speed profile",
                        features=features[role],
                    )
                    for seed in seeds
                ]
            else:
                role_records = [
                    score_one_seed(
                        role=role,
                        dataset=dataset,
                        tier=tier,
                        seed=seed,
                        profile=profiles[role][dataset],
                        scorer=scorers[role],
                        dataset_seed=dataset_seed,
                        features=features[role],
                        expected_privacy=candidate_privacy if role == "candidate" else None,
                    )
                    for seed in seeds
                ]
            for record in role_records:
                _write_sample(samples_dir, record)
            records.extend(role_records)
    return records


def score_one_seed(
    *,
    role: str,
    dataset: str,
    tier: str,
    seed: int,
    profile: dict[str, Any],
    scorer: Scorer,
    dataset_seed: int,
    features: Sequence[str] | frozenset[str] | None = None,
    expected_privacy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    feature_list = sorted(features or ())
    try:
        _validate_profile_privacy(profile, expected_privacy)
        scores: FidelityScores = scorer.score(
            profile, dataset=dataset, tier=tier, seed=seed, structure_seed=dataset_seed, sample_seed=dataset_seed
        )
        if scores.ceiling is None or scores.relative_reconstruction is None:
            raise RuntimeError("scorer did not produce ceiling-relative reconstruction")
        applicability = {} if scores.structure is not None else {"structure_status": "not_applicable"}
        if scores.privacy_status is not None:
            applicability["privacy_status"] = scores.privacy_status
        return {
            "kind": "fidelity",
            "role": role,
            "dataset": dataset,
            "tier": tier,
            "seed": seed,
            "features": feature_list,
            "ok": True,
            "reconstruction": scores.reconstruction,
            "structure": scores.structure,
            **applicability,
            "privacy_passed": scores.privacy_passed,
            "privacy_unmeasured": scores.privacy_unmeasured,
            "privacy_attacks": scores.privacy_attacks,
            "privacy_attacks_status": attack_status(scores.privacy_attacks),
            "privacy_attacks_coverage": scores.privacy_attacks_coverage,
            "privacy_attacks_unmeasured_count": scores.privacy_attacks_unmeasured_count,
            "ceiling": scores.ceiling,
            "relative_reconstruction": scores.relative_reconstruction,
            "discriminator_gap": scores.discriminator_gap,
            "discriminator_auc": scores.discriminator_auc,
            "discriminator_log_loss": scores.discriminator_log_loss,
            "reconstruction_groups": scores.reconstruction_groups,
            "detail": scores.detail,
            "timings": scores.timings,
            "metrics_config_hash": scores.metrics_config_hash,
        }
    except Exception as error:
        if _interrupted(error):
            raise KeyboardInterrupt(f"scoring {role}/{dataset}/seed {seed} was interrupted") from error
        return {
            "kind": "fidelity",
            "role": role,
            "dataset": dataset,
            "tier": tier,
            "seed": seed,
            "features": feature_list,
            "ok": False,
            "error_class": type(error).__name__,
            "error": str(error),
        }


def _validate_profile_privacy(profile: Mapping[str, Any], expected: Mapping[str, Any] | None) -> None:
    """Reject unrequested or mismatched DP claims before sampling or scoring the profile."""
    privacy = profile.get("privacy")
    actual = privacy if isinstance(privacy, Mapping) else {}
    actual_dp = actual.get("mode") == "dp"
    expected_dp = expected is not None and expected.get("mode") == "dp"
    if actual_dp != expected_dp:
        raise ValueError("profile privacy.mode does not match the benchmark candidate_privacy request")
    if expected_dp:
        assert expected is not None
        mismatch = any(actual.get(field) != expected.get(field) for field in ("epsilon", "delta"))
        if mismatch:
            raise ValueError("profile epsilon/delta do not match the benchmark candidate_privacy request")


def _interrupted(error: BaseException) -> bool:
    """Returns whether `error` was raised while a KeyboardInterrupt was unwinding, e.g. a task timeout."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, KeyboardInterrupt):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _one_seed(
    *,
    role: str,
    dataset: str,
    tier: str,
    seed: int,
    profile: dict[str, Any],
    scorer: Scorer,
    samples_dir: Path,
    dataset_seed: int,
) -> dict[str, Any]:
    """Scores and writes one seed; retained as the small unit-test seam."""
    record = score_one_seed(
        role=role, dataset=dataset, tier=tier, seed=seed, profile=profile, scorer=scorer, dataset_seed=dataset_seed
    )
    _write_sample(samples_dir, record)
    return record


def _representative_profiles(
    records: Sequence[dict[str, Any]], datasets: Sequence[str], tier: str
) -> dict[str, dict[str, dict[str, Any]]]:
    profiles: dict[str, dict[str, dict[str, Any]]] = {"baseline": {}, "candidate": {}}
    for record in records:
        role, dataset = str(record.get("role")), str(record.get("dataset"))
        if (
            record.get("kind") == "speed"
            and record.get("ok")
            and record.get("tier") == tier
            and dataset in datasets
            and role in profiles
            and isinstance(record.get("profile"), dict)
        ):
            profiles[role].setdefault(dataset, record["profile"])
    return profiles


def _failed_seed(
    role: str,
    dataset: str,
    tier: str,
    seed: int,
    error_class: str,
    error: str,
    features: Sequence[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    return {
        "kind": "fidelity",
        "role": role,
        "dataset": dataset,
        "tier": tier,
        "seed": seed,
        "features": sorted(features or ()),
        "ok": False,
        "error_class": error_class,
        "error": error,
    }


def _write_sample(samples_dir: Path, record: dict[str, Any]) -> None:
    samples_dir.mkdir(parents=True, exist_ok=True)
    path = samples_dir / f"fidelity-{record['role']}-{record['dataset']}-{record['tier']}-seed-{record['seed']}.json"
    path.write_text(json.dumps(record, sort_keys=True, default=str))
