"""Cluster-side fidelity cell entrypoint (installed via the profiler-bench wheel)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import traceback
from pathlib import Path
from typing import Any

from profiler_bench.catalog import REAL_DATASETS
from profiler_bench.remote.config import (
    BACKEND_DATABRICKS,
    REMOTE_REAL_SUBSET_CAP,
    REMOTE_REAL_SUBSET_METHOD,
)
from profiler_bench.remote.environment import package_versions, remote_fidelity_environment
from profiler_bench.runner.fidelity_run import score_one_seed
from profiler_bench.runner.fidelity_worker import _atomic_write_json
from profiler_bench.runner.scorer import scorer_from_spec


def main(argv: list[str] | None = None) -> int:
    """Scores one (role, dataset) cell and writes one atomic JSON result per seed."""
    parser = argparse.ArgumentParser(prog="profiler-bench-fidelity-task")
    parser.add_argument("--cell-json", type=Path, required=True, help="Cell specification on a UC volume.")
    args = parser.parse_args(argv)
    cell = json.loads(Path(args.cell_json).read_text())
    result_dir = Path(str(cell["result_dir"]))
    result_dir.mkdir(parents=True, exist_ok=True)
    try:
        records, reported = _run_cell(cell)
        for record in records:
            _write_seed_result(result_dir, record)
        summary = {
            "ok": all(record.get("ok") for record in records),
            "experiment_id": cell["experiment_id"],
            "role": cell["role"],
            "dataset": cell["dataset"],
            "tier": cell["tier"],
            "seeds": [record.get("seed") for record in records],
            "environment": reported,
            "records": records,
        }
        _atomic_write_json(result_dir / "cell_result.json", summary)
        return 0 if summary["ok"] else 1
    except Exception as error:
        failure = {
            "ok": False,
            "experiment_id": cell.get("experiment_id"),
            "role": cell.get("role"),
            "dataset": cell.get("dataset"),
            "tier": cell.get("tier"),
            "error_class": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        _atomic_write_json(result_dir / "cell_result.json", failure)
        for seed in list(cell.get("seeds") or []):
            record = {
                "kind": "fidelity",
                "role": cell.get("role"),
                "dataset": cell.get("dataset"),
                "tier": cell.get("tier"),
                "seed": seed,
                "ok": False,
                "error_class": type(error).__name__,
                "error": str(error),
                "backend": BACKEND_DATABRICKS,
                "experiment_id": cell.get("experiment_id"),
            }
            _write_seed_result(result_dir, record)
        return 1


def _run_cell(cell: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from pyspark.sql import SparkSession  # noqa: PLC0415

    spark = SparkSession.builder.getOrCreate()
    _configure_remote_spark(spark)
    reported = _reported_environment(spark, cell)
    # Prefer driver-local disk over ephemeral NFS /tmp so pyarrow + Spark file:// agree
    # and fcntl ceiling locks do not stall.
    local_root = Path(os.environ.get("PROFILER_BENCH_REMOTE_TMP", "/local_disk0/rsi-remote"))
    try:
        local_root.mkdir(parents=True, exist_ok=True)
        tmp_context = tempfile.TemporaryDirectory(prefix="rsi-remote-cache-", dir=str(local_root))
    except OSError:
        tmp_context = tempfile.TemporaryDirectory(prefix="rsi-remote-cache-")
    with tmp_context as tmp:
        cache_dir = Path(tmp) / "cache"
        real_root = Path(tmp) / "real"
        cache_dir.mkdir()
        real_root.mkdir()
        os.environ["PROFILER_BENCH_CACHE"] = str(cache_dir)
        if str(cell["dataset"]) in REAL_DATASETS:
            from profiler_bench.remote.real_data import materialize_remote_parts  # noqa: PLC0415

            materialize_remote_parts(REAL_DATASETS[str(cell["dataset"])], spark, real_root)
        scorer_spec = dict(cell["scorer"])
        scorer_spec["cache_dir"] = str(cache_dir)
        scorer_spec["real_root"] = str(real_root)
        scorer = scorer_from_spec(scorer_spec)
        conf_snapshot = _safe_snapshot_spark_conf(spark)
        records: list[dict[str, Any]] = []
        seeds = [int(seed) for seed in cell["seeds"]]
        result_dir = Path(str(cell["result_dir"]))
        result_dir.mkdir(parents=True, exist_ok=True)
        for index, seed in enumerate(seeds):
            record = score_one_seed(
                role=str(cell["role"]),
                dataset=str(cell["dataset"]),
                tier=str(cell["tier"]),
                seed=seed,
                profile=dict(cell["profile"]),
                scorer=scorer,
                dataset_seed=int(cell.get("dataset_seed", 0)),
            )
            record["backend"] = BACKEND_DATABRICKS
            record["environment"] = reported
            record["experiment_id"] = cell["experiment_id"]
            record["build"] = {
                "role": cell["build"].get("role"),
                "commit": cell["build"].get("commit"),
                "profiler_src_hash": cell["build"].get("profiler_src_hash"),
            }
            record["harness"] = {
                "harness_hash": cell["harness"].get("harness_hash"),
                "metrics_config_hash": cell["harness"].get("metrics_config_hash"),
            }
            record["real_subset"] = {"cap": REMOTE_REAL_SUBSET_CAP, "method": REMOTE_REAL_SUBSET_METHOD}
            records.append(record)
            # Write each seed immediately so a mid-cell timeout still leaves partial evidence.
            _write_seed_result(result_dir, record)
            print(
                f"profiler-bench-fidelity-task seed done role={cell.get('role')} "
                f"dataset={cell.get('dataset')} seed={seed} ok={record.get('ok')}",
                flush=True,
            )
            if index + 1 < len(seeds) and conf_snapshot is not None:
                _reset_remote_spark_between_seeds(spark, conf_snapshot)
        return records, reported


def _reset_remote_spark_between_seeds(spark: object, conf_snapshot: dict[str, str]) -> None:
    """Clears caches between seeds without ``listTables`` (UC listing can stall on jobs)."""
    catalog = getattr(spark, "catalog", None)
    if catalog is not None:
        clear = getattr(catalog, "clearCache", None)
        if clear is not None:
            try:
                clear()
            except Exception:
                pass
    conf = getattr(spark, "conf", None)
    if conf is None or not conf_snapshot:
        return
    get_all = getattr(conf, "getAll", None)
    setter = getattr(conf, "set", None)
    unsetter = getattr(conf, "unset", None)
    if get_all is None or setter is None:
        return
    try:
        current = {str(key): str(value) for key, value in dict(get_all).items()}
    except Exception:
        return
    if unsetter is not None:
        for key in set(current) - set(conf_snapshot):
            try:
                unsetter(key)
            except Exception:
                pass
    for key, value in conf_snapshot.items():
        if current.get(key) != value:
            try:
                setter(key, value)
            except Exception:
                pass


def _configure_remote_spark(spark: object) -> None:
    """Applies remote-safe Spark conf (UTC). Local catalog I/O uses ``file://`` paths.

    UC export reads avoid ``DataFrame.toArrow()`` (see ``real_data.read_export_tables``);
    Arrow pyspark conversion stays enabled for local parquet collects so tier-s scoring
    does not crawl.
    """
    conf = getattr(spark, "conf", None)
    if conf is None:
        return
    setter = getattr(conf, "set", None)
    if setter is None:
        return
    try:
        setter("spark.sql.session.timeZone", "UTC")
    except Exception:
        pass


def _safe_snapshot_spark_conf(spark: object) -> dict[str, str] | None:
    """Returns a conf snapshot when available; Spark Connect may not expose getAll."""
    try:
        conf = getattr(spark, "conf", None)
        get_all = getattr(conf, "getAll", None)
        if get_all is None:
            return None
        return {str(key): str(value) for key, value in dict(get_all).items()}
    except Exception:
        return None


def _reported_environment(spark: object, cell: dict[str, Any]) -> dict[str, Any]:
    """Collects environment identity; serverless avoids JVM-only Spark APIs.

    Serverless job environments use Spark Connect (no `sparkContext`). Classic clusters
    report Java/Scala from the JVM when available. Both modes record the actual
    ``spark.version`` the task ran (serverless especially: the runtime is not the pin).
    """
    remote = dict(cell.get("remote") or {})
    compute = str(remote.get("compute") or "classic")
    spark_ver = "missing"
    try:
        spark_ver = str(getattr(spark, "version", None) or "missing")
    except Exception:
        spark_ver = "missing"
    java_ver, scala_ver = _jvm_versions(spark) if compute != "serverless" else ("spark-connect", "spark-connect")
    reported = {
        "python": platform.python_version(),
        "java": java_ver,
        "scala": scala_ver,
        "spark": spark_ver,
        "spark_version_pin": remote.get("spark_version"),
        "compute": compute,
        "environment_version": remote.get("environment_version"),
        **package_versions(),
    }
    # Serverless: identity spark_version is the actual runtime; classic keeps the DBR pin.
    identity_spark = (
        spark_ver
        if compute == "serverless" and spark_ver != "missing"
        else str(remote.get("spark_version") or spark_ver)
    )
    return remote_fidelity_environment(
        spark_version=identity_spark,
        node_type_id=str(remote.get("node_type_id") or ("serverless" if compute == "serverless" else "")),
        spark_conf={"spark.sql.session.timeZone": "UTC"},
        reported=reported,
    )


def _jvm_versions(spark: object) -> tuple[str, str]:
    """Best-effort Java/Scala versions from classic JVM Spark; never raises."""
    try:
        context = getattr(spark, "sparkContext", None)
        if context is None:
            return "unavailable", "unavailable"
        java_ver = str(getattr(context, "javaVersion", lambda: "unavailable")())
        version_info = getattr(getattr(context, "_jsc", None), "version", None)
        scala_ver = str(version_info() if callable(version_info) else version_info or "unavailable")
        return java_ver, scala_ver
    except Exception:
        return "unavailable", "unavailable"


def _write_seed_result(result_dir: Path, record: dict[str, Any]) -> None:
    seed = record["seed"]
    path = result_dir / f"fidelity-{record['role']}-{record['dataset']}-{record['tier']}-seed-{seed}.json"
    _atomic_write_json(path, record)


if __name__ == "__main__":
    raise SystemExit(main())
