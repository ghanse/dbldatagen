"""Orchestrate remote Databricks fidelity: wheels, submit, poll, download."""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from profiler_bench.catalog.real import Unavailable
from profiler_bench.remote.client import DatabricksClient, assert_wave_concurrency, default_client
from profiler_bench.remote.config import (
    BACKEND_DATABRICKS,
    PINNED_SPARK_VERSION,
    PINNED_SPARK_VERSION_LABEL,
    remote_section,
    runs_root,
)
from profiler_bench.remote.jobs import (
    build_cell_task,
    cluster_minutes_from_run,
    submit_payload,
)
from profiler_bench.remote.results import ResultValidationError, download_cell_results, task_failure_records
from profiler_bench.remote.wheels import upload_experiment_wheels
from profiler_bench.runner.fidelity_run import _write_sample, paired_seeds
from profiler_bench.runner.identity import BuildIdentity, HarnessIdentity
from profiler_bench.runner.measure import rotate_order
from profiler_bench.runner.scorer import FakeScorer, Scorer, real_scorer_spec


def run_remote_fidelity(
    *,
    speed_records: Sequence[dict[str, Any]],
    scorer_baseline: Scorer,
    scorer_candidate: Scorer,
    datasets: Sequence[str],
    policy: dict[str, Any],
    samples_dir: Path,
    dataset_seed: int,
    fidelity_spark: dict[str, Any],
    cache_dir: Path | None,
    harness: HarnessIdentity,
    baseline: BuildIdentity,
    candidate: BuildIdentity,
    experiment_id: str,
    baseline_worktree: Path,
    candidate_worktree: Path,
    control: bool,
    cached_baseline: Mapping[str, Sequence[dict[str, Any]]] | None = None,
    client: DatabricksClient | None = None,
    wheel_paths: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs fidelity cells on Databricks and returns `(records, cost_meta)`.

    `wheel_paths` may inject already-uploaded volume paths (tests); otherwise wheels are built
    from each role's worktree and uploaded.
    """
    remote = remote_section(policy)
    workspace = client or default_client()
    workspace.ensure_schema_and_volumes(remote)
    wheels = _resolve_wheels(
        workspace,
        wheel_paths=wheel_paths,
        baseline_worktree=baseline_worktree,
        candidate_worktree=candidate_worktree,
        remote=remote,
        experiment_id=experiment_id,
        control=control,
    )
    tier = str(policy.get("fidelity_tier", "s"))
    seeds = paired_seeds(int(policy.get("fidelity_seeds", 5)))
    samples_dir.mkdir(parents=True, exist_ok=True)
    cells, records = _plan_cells(
        speed_records=speed_records,
        datasets=datasets,
        tier=tier,
        seeds=seeds,
        scorers={"baseline": scorer_baseline, "candidate": scorer_candidate},
        builds={"baseline": baseline, "candidate": candidate},
        cached=cached_baseline or {},
        samples_dir=samples_dir,
        dataset_seed=dataset_seed,
        fidelity_spark=fidelity_spark,
        cache_dir=cache_dir,
        harness=harness,
        experiment_id=experiment_id,
        wheels=wheels,
        remote=remote,
    )
    if not cells:
        return records, _empty_cost(remote)
    _upload_cell_specs(workspace, cells)
    payload = submit_payload(experiment_id=experiment_id, tasks=cells, remote=remote, wheels=wheels)
    assert_wave_concurrency(payload["tasks"], int(remote["max_concurrent_clusters"]))
    run_id = workspace.submit_run(payload)
    run = _poll_run(workspace, run_id, timeout_s=float(remote["run_timeout_s"]), poll_s=float(remote["poll_seconds"]))
    records.extend(
        _collect_results(
            workspace,
            cells=cells,
            run=run,
            remote=remote,
            experiment_id=experiment_id,
            tier=tier,
            seeds=seeds,
            samples_dir=samples_dir,
            builds={"baseline": baseline, "candidate": candidate},
            harness=harness,
        )
    )
    return records, {
        "fidelity_backend": BACKEND_DATABRICKS,
        "compute": remote["compute"],
        "cloud": remote.get("cloud"),
        "run_id": run_id,
        "cluster_count": len(cells),
        "cluster_minutes": cluster_minutes_from_run(run),
        "spark_version": remote["spark_version"],
        "spark_version_label": (
            PINNED_SPARK_VERSION_LABEL
            if remote["spark_version"] == PINNED_SPARK_VERSION
            else remote["spark_version"]
        ),
        "environment_version": remote.get("environment_version"),
        "node_type_id": remote["node_type_id"],
        "policy_id": remote.get("policy_id") or None,
        "max_concurrent_clusters": remote["max_concurrent_clusters"],
        "catalog": remote["catalog"],
        "schema": remote["schema"],
        "runs_volume": runs_root(remote, experiment_id),
    }


def cleanup_remote_artifacts(
    *,
    older_than_days: int,
    client: DatabricksClient | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deletes wheels/results older than `older_than_days` (explicit only; never automatic)."""
    if older_than_days < 1:
        raise ValueError("older_than_days must be >= 1")
    remote = remote_section(policy)
    workspace = client or default_client()
    deleted: list[str] = []
    for volume in (remote["wheels_volume"], remote["runs_volume"]):
        root = f"/Volumes/{remote['catalog']}/{remote['schema']}/{volume}"
        try:
            for path in workspace.list_files(root):
                deleted.append(path)
                workspace.delete_path(path)
        except Exception:
            continue
    return {"deleted": deleted, "older_than_days": older_than_days, "note": "prefix cleanup best-effort"}


def _resolve_wheels(
    workspace: DatabricksClient,
    *,
    wheel_paths: Mapping[str, Sequence[str]] | None,
    baseline_worktree: Path,
    candidate_worktree: Path,
    remote: dict[str, Any],
    experiment_id: str,
    control: bool,
) -> dict[str, list[str]]:
    if wheel_paths is not None:
        return {role: list(paths) for role, paths in wheel_paths.items()}
    return upload_experiment_wheels(
        workspace,
        baseline_worktree=baseline_worktree,
        candidate_worktree=candidate_worktree,
        remote=remote,
        experiment_id=experiment_id,
        control=control,
    )


def _plan_cells(
    *,
    speed_records: Sequence[dict[str, Any]],
    datasets: Sequence[str],
    tier: str,
    seeds: Sequence[int],
    scorers: Mapping[str, Scorer],
    builds: Mapping[str, BuildIdentity],
    cached: Mapping[str, Sequence[dict[str, Any]]],
    samples_dir: Path,
    dataset_seed: int,
    fidelity_spark: dict[str, Any],
    cache_dir: Path | None,
    harness: HarnessIdentity,
    experiment_id: str,
    wheels: Mapping[str, Sequence[str]],
    remote: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    profiles = _representative_profiles(speed_records, datasets, tier)
    cells: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for case_index, dataset in enumerate(datasets):
        for role in rotate_order(0, case_index):
            if role == "baseline" and dataset in cached:
                reused = [dict(record) for record in cached[dataset]]
                for record in reused:
                    _write_sample(samples_dir, record)
                records.extend(reused)
                continue
            if dataset not in profiles.get(role, {}):
                records.extend(
                    task_failure_records(
                        role=role,
                        dataset=dataset,
                        tier=tier,
                        seeds=seeds,
                        error_class="MissingProfileError",
                        error="missing speed profile for fidelity scoring",
                        samples_dir=samples_dir,
                        experiment_id=experiment_id,
                    )
                )
                continue
            cells.append(
                build_cell_task(
                    role=role,
                    dataset=dataset,
                    tier=tier,
                    seeds=seeds,
                    profile=profiles[role][dataset],
                    scorer_spec=_scorer_spec(scorers[role], cache_dir, harness),
                    fidelity_spark=fidelity_spark,
                    dataset_seed=dataset_seed,
                    experiment_id=experiment_id,
                    build=builds[role].to_dict(),
                    harness=harness.to_dict(),
                    wheel_paths=wheels[role],
                    remote=remote,
                )
            )
    return cells, records


def _upload_cell_specs(workspace: DatabricksClient, cells: Sequence[dict[str, Any]]) -> None:
    for cell in cells:
        with tempfile.TemporaryDirectory(prefix="rsi-cell-") as tmp:
            local = Path(tmp) / "cell.json"
            local.write_text(json.dumps(dict(cell["_cell"]), sort_keys=True, default=str))
            workspace.upload_file(local, str(cell["_cell_path"]))


def _collect_results(
    workspace: DatabricksClient,
    *,
    cells: Sequence[dict[str, Any]],
    run: Mapping[str, Any],
    remote: Mapping[str, Any],
    experiment_id: str,
    tier: str,
    seeds: Sequence[int],
    samples_dir: Path,
    builds: Mapping[str, BuildIdentity],
    harness: HarnessIdentity,
) -> list[dict[str, Any]]:
    task_states = {task.get("task_key"): task for task in run.get("tasks") or []}
    records: list[dict[str, Any]] = []
    for cell in cells:
        role = cell["_cell"]["role"]
        dataset = cell["_cell"]["dataset"]
        state = (task_states.get(cell["task_key"]) or {}).get("state") or {}
        if state.get("result_state") != "SUCCESS":
            records.extend(
                task_failure_records(
                    role=role,
                    dataset=dataset,
                    tier=tier,
                    seeds=seeds,
                    error_class="RemoteTaskFailed",
                    error=f"task {cell['task_key']} result_state={state.get('result_state')!r}: {state.get('state_message')}",
                    samples_dir=samples_dir,
                    experiment_id=experiment_id,
                )
            )
            continue
        try:
            records.extend(
                download_cell_results(
                    workspace,
                    remote=remote,
                    experiment_id=experiment_id,
                    role=role,
                    dataset=dataset,
                    tier=tier,
                    seeds=seeds,
                    samples_dir=samples_dir,
                    build_hash=builds[role].profiler_src_hash,
                    harness_hash=harness.harness_hash,
                )
            )
        except ResultValidationError as error:
            records.extend(
                task_failure_records(
                    role=role,
                    dataset=dataset,
                    tier=tier,
                    seeds=seeds,
                    error_class="RemoteResultInvalid",
                    error=str(error),
                    samples_dir=samples_dir,
                    experiment_id=experiment_id,
                )
            )
    return records


def _is_transient_acl_error(error: BaseException) -> bool:
    """True when a workspace call failed due to a temporary IP ACL / 401 / 403 rejection."""
    text = str(error).lower()
    return any(token in text for token in ("http 401", "http 403", "ip access", "ip acl", "rejected the request"))


def _poll_run(client: DatabricksClient, run_id: str, *, timeout_s: float, poll_s: float) -> dict[str, Any]:
    """Polls until the run terminates; backs off on transient IP-ACL 401/403 instead of aborting."""
    deadline = time.monotonic() + timeout_s
    acl_backoff = max(poll_s, 15.0)
    last_life = "UNKNOWN"
    while True:
        try:
            run = client.get_run(run_id)
        except Unavailable as error:
            if not _is_transient_acl_error(error):
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"remote fidelity run {run_id} exceeded timeout ({timeout_s}s) "
                    f"while workspace API was blocked (last state={last_life!r}): {error}"
                ) from error
            time.sleep(acl_backoff)
            acl_backoff = min(acl_backoff * 1.5, 120.0)
            continue
        acl_backoff = max(poll_s, 15.0)
        last_life = str((run.get("state") or {}).get("life_cycle_state") or "")
        if last_life in {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}:
            return run
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"remote fidelity run {run_id} exceeded timeout ({timeout_s}s); last state={last_life!r}"
            )
        time.sleep(poll_s)


def _scorer_spec(scorer: Scorer, cache_dir: Path | None, harness: HarnessIdentity) -> dict[str, Any]:
    if isinstance(scorer, FakeScorer):
        return scorer.to_spec()
    if cache_dir is None:
        raise ValueError("real fidelity scoring requires cache_dir")
    return real_scorer_spec(
        cache_dir=cache_dir,
        harness_hash=harness.harness_hash,
        metrics_config_hash=harness.metrics_config_hash,
    )


def _representative_profiles(
    speed_records: Sequence[dict[str, Any]],
    datasets: Sequence[str],
    tier: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {"baseline": {}, "candidate": {}}
    for record in speed_records:
        if record.get("kind") != "speed" or not record.get("ok"):
            continue
        if record.get("tier") != tier or record.get("dataset") not in datasets:
            continue
        role = str(record["role"])
        dataset = str(record["dataset"])
        if dataset in out[role]:
            continue
        profile = record.get("profile")
        if isinstance(profile, dict):
            out[role][dataset] = profile
    return out


def _empty_cost(remote: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "fidelity_backend": BACKEND_DATABRICKS,
        "compute": remote["compute"],
        "cloud": remote.get("cloud"),
        "run_id": None,
        "cluster_count": 0,
        "cluster_minutes": 0.0,
        "spark_version": remote["spark_version"],
        "spark_version_label": (
            PINNED_SPARK_VERSION_LABEL
            if remote["spark_version"] == PINNED_SPARK_VERSION
            else remote["spark_version"]
        ),
        "node_type_id": remote["node_type_id"],
        "policy_id": remote.get("policy_id") or None,
        "max_concurrent_clusters": remote["max_concurrent_clusters"],
        "catalog": remote["catalog"],
        "schema": remote["schema"],
    }
