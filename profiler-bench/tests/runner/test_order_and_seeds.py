"""Order rotation and paired fidelity seeds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from profiler_bench.catalog import DATASETS, generate
from profiler_bench.runner import measure
from profiler_bench.runner.fidelity_run import _one_seed, paired_seeds, run_fidelity_samples, score_one_seed
from profiler_bench.runner.identity import BuildIdentity
from profiler_bench.runner.measure import rotate_order
from profiler_bench.runner.scorer import FidelityScores


def test_order_rotates_across_samples() -> None:
    assert rotate_order(0, 0) == ("baseline", "candidate")
    assert rotate_order(1, 0) == ("candidate", "baseline")
    assert rotate_order(0, 1) == ("candidate", "baseline")
    assert rotate_order(1, 1) == ("baseline", "candidate")


def test_paired_seeds_are_shared() -> None:
    assert paired_seeds(5) == [0, 1, 2, 3, 4]
    assert paired_seeds(2, start=10) == [10, 11]


class _BrokenScorer:
    def score(
        self,
        profile: dict[str, Any],
        *,
        dataset: str,
        tier: str,
        seed: int,
        structure_seed: int,
        sample_seed: int,
    ) -> FidelityScores:
        del profile, dataset, tier, seed, structure_seed, sample_seed
        raise ValueError("scoring failed")

    def ceiling(self, dataset: str, tier: str, *, structure_seed: int = 0) -> float:
        del dataset, tier, structure_seed
        raise AssertionError("ceiling must be inside the score failure boundary")


def test_scorer_exception_is_a_failed_sample(tmp_path: Path) -> None:
    record = _one_seed(
        role="baseline",
        dataset="numeric",
        tier="xs",
        seed=0,
        profile={},
        scorer=_BrokenScorer(),
        samples_dir=tmp_path,
        dataset_seed=0,
    )
    assert record == {
        "kind": "fidelity",
        "role": "baseline",
        "dataset": "numeric",
        "tier": "xs",
        "seed": 0,
        "features": [],
        "ok": False,
        "error_class": "ValueError",
        "error": "scoring failed",
    }
    saved = json.loads((tmp_path / "fidelity-baseline-numeric-xs-seed-0.json").read_text())
    assert saved == record


class _InterruptedScorer:
    """Mimics PySpark cleanup that fails while a task-timeout KeyboardInterrupt unwinds."""

    def score(self, profile: dict[str, Any], **_kwargs: object) -> FidelityScores:
        del profile
        try:
            raise KeyboardInterrupt
        finally:
            sockfile.close()  # type: ignore[name-defined]  # noqa: F821

    def ceiling(self, dataset: str, tier: str, *, structure_seed: int = 0) -> float:
        del dataset, tier, structure_seed
        return 1.0


def test_interrupted_scoring_writes_no_failed_sample(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        _one_seed(
            role="baseline",
            dataset="tpcds_sf1",
            tier="s",
            seed=3,
            profile={},
            scorer=_InterruptedScorer(),
            samples_dir=tmp_path,
            dataset_seed=0,
        )
    assert list(tmp_path.iterdir()) == []


def test_fidelity_samples_record_features(tmp_path: Path) -> None:
    records = run_fidelity_samples(
        speed_records=[],
        scorer_baseline=_BrokenScorer(),
        scorer_candidate=_BrokenScorer(),
        datasets=["numeric"],
        policy={"fidelity_tier": "xs", "fidelity_seeds": 1},
        samples_dir=tmp_path,
        baseline_features=[],
        candidate_features=["identifier_statistics", "numeric_fidelity"],
    )
    by_role = {record["role"]: record for record in records}
    assert by_role["baseline"]["features"] == []
    assert by_role["candidate"]["features"] == ["identifier_statistics", "numeric_fidelity"]


def test_speed_samples_record_features(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        measure,
        "_profile_once",
        lambda *_args, **_kwargs: {
            "ok": True,
            "wall_s": 1.0,
            "cpu_s": 0.5,
            "peak_rss_bytes": 1,
            "jvm_rss_bytes": None,
            "profile": {},
            "profile_hash": "hash",
            "profiler_module_file": "module",
            "not_measured": [],
        },
    )
    build = BuildIdentity(
        role="candidate",
        worktree=str(tmp_path),
        commit="abc",
        dirty=False,
        profiler_src_hash="src",
    )
    record = measure._one_sample(
        build=build,
        role="candidate",
        dataset="numeric",
        tier="xs",
        sample_index=0,
        order=("baseline", "candidate"),
        policy={},
        samples_dir=tmp_path,
        dataset_seed=0,
        cache_dir=None,
        features=frozenset({"numeric_fidelity", "identifier_statistics"}),
    )
    assert record["features"] == ["identifier_statistics", "numeric_fidelity"]


def test_non_dp_baseline_uses_legacy_profiler_signature() -> None:
    calls: list[tuple[dict[str, object], object]] = []

    def legacy(tables: dict[str, object], *, features: object = None) -> str:
        calls.append((tables, features))
        return "profile"

    assert measure._run_profiler(legacy, {"t": object()}, frozenset(), None) == "profile"
    assert len(calls) == 1


def test_catalog_dp_units_are_added_to_candidate_policy() -> None:
    manifest = generate(DATASETS["retail"], "xs", 0)[1]
    config = measure._privacy_config({"mode": "dp", "epsilon": 1.0, "delta": 1e-6}, manifest)
    assert config == {
        "mode": "dp",
        "epsilon": 1.0,
        "delta": 1e-6,
        "unit_columns": [
            {"table": "customers", "column": "customer_id"},
            {"table": "orders", "column": "customer_id"},
        ],
        "max_rows_per_unit": 100,
    }


@pytest.mark.parametrize(
    ("profile", "expected", "message"),
    [
        (
            {"privacy": {"mode": "dp", "epsilon": 1.0, "delta": 1e-6}},
            None,
            "privacy.mode",
        ),
        (
            {"privacy": {"mode": "dp", "epsilon": 4.0, "delta": 1e-6}},
            {"mode": "dp", "epsilon": 1.0, "delta": 1e-6},
            "epsilon/delta",
        ),
        (
            {"privacy": {}},
            {"mode": "dp", "epsilon": 1.0, "delta": 1e-6},
            "privacy.mode",
        ),
    ],
)
def test_forged_or_mismatched_dp_claim_is_a_failed_sample(
    profile: dict[str, Any], expected: dict[str, Any] | None, message: str
) -> None:
    record = score_one_seed(
        role="candidate",
        dataset="numeric",
        tier="xs",
        seed=0,
        profile=profile,
        scorer=_BrokenScorer(),
        dataset_seed=0,
        expected_privacy=expected,
    )
    assert record["ok"] is False
    assert record["error_class"] == "ValueError"
    assert message in record["error"]


def test_missing_profile_has_error_class_per_seed(tmp_path: Path) -> None:
    records = run_fidelity_samples(
        speed_records=[],
        scorer_baseline=_BrokenScorer(),
        scorer_candidate=_BrokenScorer(),
        datasets=["numeric"],
        policy={"fidelity_tier": "xs", "fidelity_seeds": 2},
        samples_dir=tmp_path,
    )
    assert [(record["role"], record["seed"], record["error_class"]) for record in records] == [
        ("baseline", 0, "MissingProfileError"),
        ("baseline", 1, "MissingProfileError"),
        ("candidate", 0, "MissingProfileError"),
        ("candidate", 1, "MissingProfileError"),
    ]
    for record in records:
        path = tmp_path / f"fidelity-{record['role']}-numeric-xs-seed-{record['seed']}.json"
        assert json.loads(path.read_text()) == record


class _UnmeasuredScorer(_BrokenScorer):
    def score(
        self,
        profile: dict[str, Any],
        *,
        dataset: str,
        tier: str,
        seed: int,
        structure_seed: int,
        sample_seed: int,
    ) -> FidelityScores:
        del profile, dataset, tier, seed, structure_seed, sample_seed
        return FidelityScores(
            reconstruction=0.8,
            structure=0.7,
            privacy_passed=False,
            ceiling=0.9,
            relative_reconstruction=0.75,
            privacy_unmeasured=["table.synth_table_present"],
            detail={"relative_to_ceiling": 0.75},
            metrics_config_hash="metrics",
        )


def test_unmeasured_privacy_stays_a_successful_sample(tmp_path: Path) -> None:
    record = _one_seed(
        role="baseline",
        dataset="numeric",
        tier="xs",
        seed=0,
        profile={},
        scorer=_UnmeasuredScorer(),
        samples_dir=tmp_path,
        dataset_seed=0,
    )
    assert record["ok"] is True
    assert record["privacy_passed"] is False
    assert record["privacy_unmeasured"] == ["table.synth_table_present"]
