"""Sequential epsilon sweep built from ordinary benchmark experiments."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from profiler_bench.runner.experiment import ExperimentConfig, experiment_dir, run_experiment


@dataclass(frozen=True)
class DpSweepConfig:
    experiment_id: str
    baseline_worktree: Path
    candidate_worktree: Path
    policy_path: Path
    epsilons: Sequence[float]
    delta: float
    datasets: Sequence[str] | None = None
    repo_root: Path | None = None
    cache_dir: Path | None = None
    speed_tiers: Sequence[str] | None = None
    suite: str = "synthetic"
    baseline_features: frozenset[str] = frozenset()
    candidate_features: frozenset[str] = frozenset()
    command_line: Sequence[str] | None = None


def sweep_cells(experiment_id: str, epsilons: Sequence[float], delta: float) -> list[dict[str, Any]]:
    """Return the frozen experiment cell for each epsilon, rejecting ambiguous or invalid grids."""
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if not epsilons or any(epsilon <= 0 for epsilon in epsilons) or len(set(epsilons)) != len(epsilons):
        raise ValueError("epsilons must be distinct positive values")
    return [
        {
            "experiment_id": f"{experiment_id}-eps-{format(epsilon, 'g').replace('.', 'p')}",
            "epsilon": float(epsilon),
            "delta": float(delta),
        }
        for epsilon in epsilons
    ]


def run_dp_sweep(config: DpSweepConfig) -> Path:
    """Run one ordinary baseline-vs-DP-candidate experiment per epsilon and write a combined report."""
    cells = sweep_cells(config.experiment_id, config.epsilons, config.delta)
    output = experiment_dir(config.experiment_id, config.repo_root)
    occupied = [
        path
        for path in [output, *(experiment_dir(c["experiment_id"], config.repo_root) for c in cells)]
        if path.exists()
    ]
    if occupied:
        raise FileExistsError(f"sweep output already exists: {occupied[0]}")
    roots = []
    for cell in cells:
        roots.append(
            run_experiment(
                ExperimentConfig(
                    experiment_id=cell["experiment_id"],
                    baseline_worktree=config.baseline_worktree,
                    candidate_worktree=config.candidate_worktree,
                    policy_path=config.policy_path,
                    datasets=config.datasets,
                    repo_root=config.repo_root,
                    cache_dir=config.cache_dir,
                    speed_tiers=config.speed_tiers,
                    suite=config.suite,
                    baseline_features=config.baseline_features,
                    candidate_features=config.candidate_features,
                    candidate_privacy={"mode": "dp", "epsilon": cell["epsilon"], "delta": cell["delta"]},
                    command_line=config.command_line,
                )
            )
        )
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "sweep": {"epsilons": list(config.epsilons), "delta": config.delta},
        "cells": [],
    }
    for cell, root in zip(cells, roots, strict=True):
        samples = [json.loads(path.read_text()) for path in sorted((root / "samples").glob("*.json"))]
        speed = [r for r in samples if r.get("kind") == "speed"]
        fidelity = [r for r in samples if r.get("kind") == "fidelity" and r.get("role") == "candidate"]
        profiles = [r for r in speed if r.get("role") == "candidate" and r.get("ok")]
        baseline_profiles = {
            (r["dataset"], r["tier"], r["sample_index"]): r["profile"]
            for r in speed
            if r.get("role") == "baseline" and r.get("ok")
        }
        for record in profiles:
            _assert_cell_profile(record["profile"], cell)
        report["cells"].append(
            {
                **cell,
                "experiment_dir": str(root),
                "verdict": json.loads((root / "verdict.json").read_text())["verdict"],
                "accuracy_privacy": [
                    {
                        key: record.get(key)
                        for key in (
                            "dataset",
                            "seed",
                            "discriminator_auc",
                            "discriminator_gap",
                            "reconstruction",
                            "relative_reconstruction",
                            "privacy_passed",
                            "privacy_status",
                            "privacy_attacks_status",
                            "privacy_attacks",
                        )
                    }
                    for record in fidelity
                ],
                "speed": [
                    {key: record.get(key) for key in ("role", "dataset", "tier", "sample_index", "wall_s", "cpu_s")}
                    for record in speed
                ],
                "omissions": [
                    {
                        "dataset": record["dataset"],
                        "tier": record["tier"],
                        "sample_index": record["sample_index"],
                        "accounting_omitted": record["profile"]["privacy"]["accounting"].get("omitted", []),
                        "published_fields": _leaf_count(record["profile"]),
                        "baseline_published_fields": _leaf_count(
                            baseline_profiles.get((record["dataset"], record["tier"], record["sample_index"]), {})
                        ),
                    }
                    for record in profiles
                ],
            }
        )
    (output / "sweep.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (output / "REPORT.md").write_text(_markdown(report))
    return output


def _leaf_count(value: Any) -> int:  # noqa: ANN401
    if isinstance(value, dict):
        return sum(_leaf_count(item) for item in value.values())
    if isinstance(value, list):
        return sum(_leaf_count(item) for item in value)
    return int(value is not None)


def _assert_cell_profile(profile: dict[str, Any], cell: dict[str, Any]) -> None:
    privacy = profile.get("privacy")
    accounting = privacy.get("accounting") if isinstance(privacy, dict) else None
    if not isinstance(accounting, dict):
        raise ValueError(f"{cell['experiment_id']} candidate profile has no DP accounting")
    if accounting.get("epsilon") != cell["epsilon"] or accounting.get("delta") != cell["delta"]:
        raise ValueError(f"{cell['experiment_id']} candidate profile accounting does not match its sweep cell")


def _markdown(report: dict[str, Any]) -> str:
    lines = ["# Differential privacy epsilon sweep", "", f"Delta: `{report['sweep']['delta']}`", ""]
    for cell in report["cells"]:
        lines += [f"## ε = {cell['epsilon']:g}", "", f"Verdict: `{cell['verdict']}`", ""]
        lines += ["Full accuracy, privacy guard, attack, speed, and omission records are in `sweep.json`.", ""]
    return "\n".join(lines)
