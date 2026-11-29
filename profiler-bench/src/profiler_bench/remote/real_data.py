"""Load real datasets from workspace tables on a Databricks cluster."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import SparkSession

from profiler_bench.catalog.real import (
    PARTS,
    SPLIT,
    SPLIT_REPORT,
    RealDataset,
    Unavailable,
    _write,
    part_dir,
    split,
    split_dir,
    split_report,
)
from profiler_bench.catalog.real_datasets import RETAIL_CATALOG
from profiler_bench.catalog.store import spark_fs_path
from profiler_bench.remote.config import REMOTE_REAL_SUBSET_CAP, REMOTE_REAL_SUBSET_METHOD


class _ProbeClient(Protocol):
    def request_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Performs a workspace JSON REST call."""


def source_catalog_schema(source: str) -> tuple[str, str, str]:
    """Splits a three-level UC table name into `(catalog, schema, table)`."""
    parts = source.split(".")
    if len(parts) != 3:
        raise ValueError(f"expected catalog.schema.table source, got {source!r}")
    return parts[0], parts[1], parts[2]


def _retail_missing_reason(catalog: str, detail: str) -> str:
    return (
        f"Unavailable: catalog {catalog!r} is not installed in this workspace "
        f"(Marketplace listing Simulated Retail Customer Data); not installing. ({detail})"
    )


def _probe_failure(kind: str, name: str, error: BaseException) -> str:
    if name == RETAIL_CATALOG or name.startswith(f"{RETAIL_CATALOG}."):
        catalog = RETAIL_CATALOG
        return _retail_missing_reason(catalog, str(error))
    return f"Unavailable: {kind} {name!r} is not readable in this workspace ({error})"


def workspace_skip_reason(dataset: RealDataset, client: _ProbeClient) -> str | None:
    """Returns a skip reason when `dataset` sources are missing in the workspace, else None.

    Used so remote suite runs report datasets like ``simulated_retail`` as unavailable when the
    Marketplace catalog is not installed, instead of failing fidelity cells. Does not install anything.
    """
    catalogs_needed = {source_catalog_schema(table.source)[0] for table in dataset.tables}
    for catalog in sorted(catalogs_needed):
        try:
            client.request_json("GET", f"/api/2.1/unity-catalog/catalogs/{catalog}")
        except (Unavailable, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            return _probe_failure("catalog", catalog, error)
    for table in dataset.tables:
        catalog, schema, name = source_catalog_schema(table.source)
        full = f"{catalog}.{schema}.{name}"
        try:
            client.request_json("GET", f"/api/2.1/unity-catalog/tables/{full}")
        except (Unavailable, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            return _probe_failure("table", full, error)
    return None


def filter_remote_real_datasets(
    ready: Sequence[str],
    skipped: Mapping[str, str],
    reports: Mapping[str, Any],
    *,
    datasets: Mapping[str, RealDataset],
    client: _ProbeClient,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Drops ready datasets whose workspace sources are missing; reasons go into `skipped`."""
    kept: list[str] = []
    out_skipped = dict(skipped)
    out_reports = dict(reports)
    for name in ready:
        dataset = datasets[name]
        reason = workspace_skip_reason(dataset, client)
        if reason is None:
            kept.append(name)
            continue
        out_skipped[name] = reason
        out_reports.pop(name, None)
    return kept, out_skipped, out_reports


def read_export_tables(dataset: RealDataset, spark: SparkSession) -> dict[str, pa.Table]:
    """Reads every declared source table into Arrow (whole export, no warehouse API).

    Avoids ``DataFrame.toArrow()`` / ``toPandas()`` on Databricks job clusters: Arrow
    collect via SocketAuthServer has been observed to hang indefinitely on UC Delta
    tables (even small ones), burning the full job timeout. Spark writes parquet to a
    local temp dir, then pyarrow reads the files — no Arrow socket collect.
    """
    tables: dict[str, pa.Table] = {}
    scratch = Path(tempfile.mkdtemp(prefix="rsi-remote-export-"))
    try:
        for spec in dataset.tables:
            target = scratch / spec.name
            # file:// so Spark writes the driver-local disk, matching pyarrow's local read.
            spark.table(spec.source).write.mode("overwrite").parquet(spark_fs_path(target))
            tables[spec.name] = pq.read_table(target)
        return tables
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def materialize_remote_parts(dataset: RealDataset, spark: SparkSession, root: Path) -> dict[str, Any]:
    """Writes full-export benchmark parts under `root` (no 50k subset) and returns the split report.

    Layout matches `catalog.real.materialize_part` so the existing scorer can load via `real_root`.
    """
    export_tables = read_export_tables(dataset, spark)
    parts = split(dataset, export_tables)
    report = split_report(dataset, export_tables)
    for part_name, tables in parts.items():
        target = part_dir(dataset, "s", part_name, root)
        if target.exists():
            continue
        _write(
            target,
            tables,
            dataset.manifest("s", tables),
            extra_meta={
                "subset_cap": REMOTE_REAL_SUBSET_CAP,
                "subset_method": REMOTE_REAL_SUBSET_METHOD,
                "backend": "databricks",
                "split": SPLIT,
            },
        )
    report_path = split_dir(dataset, root) / SPLIT_REPORT
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "parts": list(PARTS),
        "subset_cap": REMOTE_REAL_SUBSET_CAP,
        "subset_method": REMOTE_REAL_SUBSET_METHOD,
        "split_report": report,
    }
