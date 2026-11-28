"""Evaluator refuses mixed local/Databricks fidelity samples."""

from __future__ import annotations

from typing import Any

from profiler_bench.evaluate.gates import evaluate_gates
from profiler_bench.remote.config import BACKEND_DATABRICKS, BACKEND_LOCAL


def _record(backend: str, role: str = "baseline", seed: int = 0) -> dict[str, Any]:
    return {
        "kind": "fidelity",
        "role": role,
        "dataset": "numeric",
        "tier": "s",
        "seed": seed,
        "ok": True,
        "backend": backend,
        "environment": {"backend": backend},
        "reconstruction": 0.8,
        "structure": 0.7,
        "privacy_passed": True,
        "ceiling": 0.9,
        "relative_reconstruction": 0.9,
        "discriminator_gap": 0.2,
        "discriminator_auc": 0.6,
        "discriminator_log_loss": 0.5,
        "reconstruction_groups": {"keys": 1.0, "foreign_keys": 1.0, "constraints": 1.0},
        "privacy_unmeasured": [],
        "metrics_config_hash": "m",
        "detail": {},
    }


def test_evaluator_refuses_backend_mix() -> None:
    policy: dict[str, Any] = {
        "fidelity_seeds": 1,
        "accuracy_metric": "discriminator",
        "accuracy": {"ci_lower_must_exceed": 0.0, "max_dataset_regression": 0.01, "max_structure_regression": 0.02},
        "discriminator": {
            "min_mean_improvement": 0.01,
            "min_target_improvement": 0.02,
            "ci_lower_must_exceed": 0.0,
            "max_dataset_regression": 0.02,
            "max_group_regression": 0.02,
            "guard_groups": ["keys", "foreign_keys", "constraints"],
            "noise_floor": 0.005,
        },
        "privacy": {"hard_guard": True},
        "bootstrap": {"samples": 100, "seed": 0, "confidence": 0.95},
    }
    run: dict[str, Any] = {
        "fidelity_backend": "local",
        "datasets": ["numeric"],
        "speed_tiers": ["s"],
        "fidelity_tier": "s",
        "speed_samples_effective": {"s": 0},
        "policy": policy,
        "control": False,
        "baseline": {"profiler_src_hash": "a"},
        "candidate": {"profiler_src_hash": "b"},
    }
    fidelity = [
        _record(BACKEND_LOCAL, "baseline", 0),
        _record(BACKEND_DATABRICKS, "candidate", 0),
    ]
    verdict = evaluate_gates(
        speed_records=[],
        fidelity_records=fidelity,
        policy=policy,
        proposal={"type": "accuracy", "targets": ["numeric"]},
        run=run,
    )
    gate = next(g for g in verdict["gates"] if g["name"] == "fidelity_backend")
    assert gate["status"] == "fail"
    assert verdict["verdict"] == "rejected"
