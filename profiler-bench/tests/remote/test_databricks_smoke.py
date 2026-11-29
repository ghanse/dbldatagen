"""Opt-in end-to-end remote fidelity smoke (xs, 1 seed) against the configured workspace."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from profiler_bench.catalog.real import Unavailable
from profiler_bench.remote.auth import resolve_host_token
from profiler_bench.runner.experiment import ExperimentConfig, run_experiment
from profiler_bench.runner.policy import DEFAULT_POLICY
from profiler_bench.runner.scorer import FakeScorer


REPO = Path(__file__).resolve().parents[3]


@pytest.mark.databricks
def test_remote_fidelity_smoke_xs(tmp_path: Path, catalog_cache: Path) -> None:
    try:
        resolve_host_token()
    except Unavailable as error:
        pytest.skip(f"Databricks credentials unavailable: {error}")

    policy = json.loads(DEFAULT_POLICY.read_text())
    policy["speed_samples"] = {"xs": 1}
    policy["speed_samples_accuracy"] = {"xs": 1}
    policy["fidelity_seeds"] = 1
    policy["fidelity_tier"] = "xs"
    policy["speed_tiers"] = ["xs"]
    policy["remote"] = {
        **dict(policy.get("remote") or {}),
        "max_concurrent_clusters": 2,
        "run_timeout_s": 90 * 60,
        "poll_seconds": 20,
    }
    policy_path = tmp_path / "smoke-remote-policy.json"
    policy_path.write_text(json.dumps(policy))

    experiment_id = f"p1-6i-smoke-{int(time.time())}"
    started = time.monotonic()
    # FakeScorer avoids heavy local scoring logic on the cluster when wheels load; the cell still
    # exercises submit/poll/download. Real scoring is covered by the control run.
    out = run_experiment(
        ExperimentConfig(
            experiment_id=experiment_id,
            baseline_worktree=REPO,
            candidate_worktree=REPO,
            policy_path=policy_path,
            datasets=["numeric"],
            control=True,
            scorer=FakeScorer(),
            repo_root=tmp_path,
            cache_dir=catalog_cache,
            proposal={"type": "accuracy", "proposal_id": experiment_id, "targets": ["numeric"]},
            speed_tiers=["xs"],
            baseline_cache=False,
            fidelity_backend="databricks",
        )
    )
    wall_s = time.monotonic() - started
    run = json.loads((out / "run.json").read_text())
    assert run["fidelity_backend"] == "databricks"
    remote = run.get("remote") or {}
    assert remote.get("cluster_count") == 2
    fidelity = list((out / "samples").glob("fidelity-*.json"))
    assert len(fidelity) == 2
    assert all(json.loads(path.read_text()).get("ok") for path in fidelity)
    # Surface cost for the delivery report.
    print(
        json.dumps(
            {
                "experiment_dir": str(out),
                "wall_s": round(wall_s, 1),
                "cluster_count": remote.get("cluster_count"),
                "cluster_minutes": remote.get("cluster_minutes"),
                "run_id": remote.get("run_id"),
                "profile": os.environ.get("PROFILER_BENCH_DATABRICKS_PROFILE"),
            },
            sort_keys=True,
        )
    )
