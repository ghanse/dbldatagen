"""Download and validate remote fidelity cell results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from profiler_bench.remote.client import DatabricksClient
from profiler_bench.remote.config import BACKEND_DATABRICKS, runs_root
from profiler_bench.runner.fidelity_run import _write_sample


class ResultValidationError(ValueError):
    """Remote fidelity results failed identity or completeness checks."""


def expected_result_paths(
    remote: Mapping[str, Any],
    *,
    experiment_id: str,
    role: str,
    dataset: str,
    tier: str,
    seeds: Sequence[int],
) -> list[str]:
    """Returns volume paths for one cell's per-seed JSON results."""
    base = f"{runs_root(dict(remote), experiment_id)}/{role}/{dataset}"
    return [f"{base}/fidelity-{role}-{dataset}-{tier}-seed-{seed}.json" for seed in seeds]


def validate_record(
    record: Mapping[str, Any],
    *,
    experiment_id: str,
    role: str,
    dataset: str,
    tier: str,
    seed: int,
    build_hash: str | None = None,
    harness_hash: str | None = None,
) -> None:
    """Raises ResultValidationError when a downloaded record fails identity checks."""
    if record.get("kind") != "fidelity":
        raise ResultValidationError(f"kind mismatch: {record.get('kind')!r}")
    if record.get("experiment_id") not in (None, experiment_id) and record.get("experiment_id") != experiment_id:
        raise ResultValidationError(f"experiment_id mismatch: {record.get('experiment_id')!r}")
    if record.get("role") != role:
        raise ResultValidationError(f"role mismatch: expected {role!r}, got {record.get('role')!r}")
    if record.get("dataset") != dataset:
        raise ResultValidationError(f"dataset mismatch: expected {dataset!r}, got {record.get('dataset')!r}")
    if record.get("tier") != tier:
        raise ResultValidationError(f"tier mismatch: expected {tier!r}, got {record.get('tier')!r}")
    if record.get("seed") != seed:
        raise ResultValidationError(f"seed mismatch: expected {seed!r}, got {record.get('seed')!r}")
    backend = record.get("backend")
    raw_env = record.get("environment")
    env: dict[str, Any] = raw_env if isinstance(raw_env, dict) else {}
    if backend not in (None, BACKEND_DATABRICKS) and env.get("backend") != BACKEND_DATABRICKS:
        raise ResultValidationError(f"expected databricks backend, got {backend!r}")
    if build_hash is not None:
        found = (record.get("build") or {}).get("profiler_src_hash")
        if found is not None and found != build_hash:
            raise ResultValidationError(f"build hash mismatch for {role}/{dataset}/{seed}")
    if harness_hash is not None:
        found = (record.get("harness") or {}).get("harness_hash")
        if found is not None and found != harness_hash:
            raise ResultValidationError(f"harness hash mismatch for {role}/{dataset}/{seed}")


def download_cell_results(
    client: DatabricksClient,
    *,
    remote: Mapping[str, Any],
    experiment_id: str,
    role: str,
    dataset: str,
    tier: str,
    seeds: Sequence[int],
    samples_dir: Path,
    build_hash: str | None = None,
    harness_hash: str | None = None,
) -> list[dict[str, Any]]:
    """Downloads one cell's seed results into `samples_dir` after validating identity."""
    import json  # noqa: PLC0415

    records: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    for seed, volume_path in zip(
        seeds,
        expected_result_paths(remote, experiment_id=experiment_id, role=role, dataset=dataset, tier=tier, seeds=seeds),
        strict=True,
    ):
        local = samples_dir / Path(volume_path).name
        try:
            client.download_file(volume_path, local)
        except Exception as error:
            raise ResultValidationError(f"missing result {volume_path}: {error}") from error
        record = json.loads(local.read_text())
        if not isinstance(record, dict):
            raise ResultValidationError(f"result is not an object: {volume_path}")
        validate_record(
            record,
            experiment_id=experiment_id,
            role=role,
            dataset=dataset,
            tier=tier,
            seed=seed,
            build_hash=build_hash,
            harness_hash=harness_hash,
        )
        if seed in seen_seeds:
            raise ResultValidationError(f"duplicate seed {seed} for {role}/{dataset}")
        seen_seeds.add(seed)
        _write_sample(samples_dir, record)
        records.append(record)
    if seen_seeds != set(seeds):
        raise ResultValidationError(f"incomplete seeds for {role}/{dataset}: {sorted(seen_seeds)} != {list(seeds)}")
    return records


def task_failure_records(
    *,
    role: str,
    dataset: str,
    tier: str,
    seeds: Sequence[int],
    error_class: str,
    error: str,
    samples_dir: Path,
    experiment_id: str,
) -> list[dict[str, Any]]:
    """Writes ok=false records for every seed of a failed remote task."""
    records = []
    for seed in seeds:
        record = {
            "kind": "fidelity",
            "role": role,
            "dataset": dataset,
            "tier": tier,
            "seed": seed,
            "ok": False,
            "error_class": error_class,
            "error": error,
            "backend": BACKEND_DATABRICKS,
            "experiment_id": experiment_id,
        }
        _write_sample(samples_dir, record)
        records.append(record)
    return records
