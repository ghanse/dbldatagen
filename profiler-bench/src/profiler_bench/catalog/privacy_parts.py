"""Privacy parts of synthetic catalog datasets: same-sample profiled / holdout / ceiling.

Catalog generators redraw small dimension tables when the sample seed changes, so a holdout loaded at
`sample_seed + offset` is not exchangeable with the profiled sample (e.g. retail product prices). Real datasets
already avoid that by splitting one export into the three parts of `PARTS`. This module does the same for
synthetic catalog data: generate one pool at `TIERS[tier] * len(PARTS)` rows so each part stays near the tier
size, then apply the root-entity / FK-closure split of `profiler_bench.catalog.real.split`.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
from pyspark.sql import DataFrame, SparkSession

from profiler_bench.catalog.manifest import ForeignKey, Manifest, Table
from profiler_bench.catalog.real import PARTS, SPLIT, split, split_report
from profiler_bench.catalog.registry import DEFAULT_TIER, TIERS, Dataset, generate
from profiler_bench.catalog.store import (
    META_FILE,
    Materialized,
    get,
    is_intact,
    read_instance,
    spark_fs_path,
    write_instance,
)


PARTS_VERSION = 1
SPLIT_REPORT = "split_report.json"


@dataclass(frozen=True)
class _CatalogSplit:
    """Duck type for `real.split`: manifest tables, foreign keys, and optional root entities."""

    tables: tuple[Table, ...]
    foreign_keys: tuple[ForeignKey, ...]
    split_roots: tuple[str, ...] = ()


def pool_rows(tier: str) -> int:
    """Returns the base row count of the pre-split pool so each part is near `TIERS[tier]`."""
    if tier not in TIERS:
        raise KeyError(f"unknown tier {tier!r}; expected one of {sorted(TIERS)}")
    return TIERS[tier] * len(PARTS)


def parts_dir(name: str, tier: str, seed: int, sample_seed: int | None = None, root: Path | None = None) -> Path:
    """Returns the cache directory of the privacy parts of one catalog instance.

    Lives beside the ordinary instance directory (not inside it), so materializing parts does not collide with
    `store.materialize`'s rename into the instance path.
    """
    from profiler_bench.catalog.store import cache_dir  # noqa: PLC0415

    sample = seed if sample_seed is None else sample_seed
    return (
        (root or cache_dir())
        / name
        / tier
        / f"seed-{seed}"
        / f"sample-{sample}"
        / f"privacy-parts-v{PARTS_VERSION}"
        / get(name).fingerprint(tier)
    )


def part_dir(
    name: str, tier: str, part: str, seed: int, sample_seed: int | None = None, root: Path | None = None
) -> Path:
    """Returns the cache directory of one privacy part."""
    return parts_dir(name, tier, seed, sample_seed, root) / part


def materialize_part(
    name: str,
    tier: str = DEFAULT_TIER,
    part: str = "profiled",
    seed: int = 0,
    root: Path | None = None,
    check_hash: bool = True,
    sample_seed: int | None = None,
) -> Materialized:
    """Returns one privacy part of a catalog dataset, generating and splitting the pool when needed.

    Raises:
        KeyError: If `tier` or `part` is unknown.
    """
    if tier not in TIERS or part not in PARTS:
        raise KeyError(f"unknown tier {tier!r} or part {part!r}; expected {sorted(TIERS)} and {list(PARTS)}")
    sample = seed if sample_seed is None else sample_seed
    target = part_dir(name, tier, part, seed, sample, root)
    if (target / META_FILE).exists():
        if is_intact(target, check_hash):
            return read_instance(target)
        shutil.rmtree(target)
    _materialize_all(name, tier, seed, sample, root)
    return read_instance(target)


def load_part(
    name: str,
    tier: str,
    part: str,
    spark: SparkSession,
    seed: int = 0,
    root: Path | None = None,
    check_hash: bool = True,
    sample_seed: int | None = None,
) -> dict[str, DataFrame]:
    """Returns one privacy part as Spark DataFrames, materializing it first if needed."""
    instance = materialize_part(name, tier, part, seed, root, check_hash, sample_seed)
    return {
        t.name: spark.read.option("datetimeRebaseMode", "CORRECTED").parquet(spark_fs_path(instance.table_path(t.name)))
        for t in instance.manifest.tables
    }


def split_catalog(
    manifest: Manifest, tables: Mapping[str, pa.Table], roots: Sequence[str] = ()
) -> dict[str, dict[str, pa.Table]]:
    """Returns the privacy parts of one generated catalog sample (see `real.split`)."""
    return split(_CatalogSplit(manifest.tables, manifest.foreign_keys, tuple(roots)), tables)


def _materialize_all(name: str, tier: str, seed: int, sample_seed: int, root: Path | None) -> None:
    dataset = get(name)
    tables, manifest = _generate_pool(dataset, tier, seed, sample_seed)
    parts = split_catalog(manifest, tables)
    report = split_report(_CatalogSplit(manifest.tables, manifest.foreign_keys), tables)
    base = parts_dir(name, tier, seed, sample_seed, root)
    base.mkdir(parents=True, exist_ok=True)
    (base / SPLIT_REPORT).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for part_name, part_tables in parts.items():
        target = part_dir(name, tier, part_name, seed, sample_seed, root)
        shutil.rmtree(target, ignore_errors=True)
        part_manifest = manifest.model_copy(
            update={"tables": tuple(_with_rows(spec, part_tables[spec.name]) for spec in manifest.tables)}
        )
        _write(target, part_tables, part_manifest, sample_seed)


def _generate_pool(dataset: Dataset, tier: str, seed: int, sample_seed: int) -> tuple[dict[str, pa.Table], Manifest]:
    """Generates the pre-split pool at `pool_rows(tier)` so each part stays near the tier size."""
    return generate(dataset, tier, seed, sample_seed, base_rows=pool_rows(tier))


def _with_rows(spec: Table, table: pa.Table) -> Table:
    return spec.model_copy(update={"row_count": table.num_rows, "files": max(1, min(spec.files, table.num_rows))})


def _write(target: Path, tables: Mapping[str, pa.Table], truth: Manifest, sample_seed: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=".tmp-"))
    try:
        write_instance(
            staging,
            dict(tables),
            truth,
            sample_seed,
            extra_meta={"privacy_parts_version": PARTS_VERSION, "split": SPLIT["version"]},
        )
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
