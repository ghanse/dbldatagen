"""Privacy holdout and stand-in for synthetic catalog datasets.

The profiled part is the ordinary catalog sample (`generate` / `store.materialize` at `TIERS[tier]`), so accuracy
and profiling inputs stay byte-identical to pre-privacy-parts runs. Holdout and ceiling are *additional* samples at
the same size (legacy sample-seed offsets). Sequence-keyed dimension catalogs (e.g. retail `products`) are copied
from the profiled sample, child FK *usage ranks* are aligned to the profiled draw (Zipf permutations otherwise
redraw per sample seed and break exchangeability), and denormalized child columns are repaired — so prices and
catalog popularity stay shared while fact rows are new.
"""

from __future__ import annotations

import errno
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
from pyspark.sql import DataFrame, SparkSession

from profiler_bench.catalog.manifest import ForeignKey, Manifest, Table
from profiler_bench.catalog.real import PARTS
from profiler_bench.catalog.registry import DEFAULT_TIER, TIERS, generate
from profiler_bench.catalog.store import (
    Materialized,
    get,
    is_intact,
    read_instance,
    spark_fs_path,
    write_instance,
)


PARTS_VERSION = 3
# Same offsets as metrics config ≤2.7.0: additional samples, not a split of the profiled rows.
CEILING_SAMPLE_OFFSET = 1
HOLDOUT_SAMPLE_OFFSET = 2
SPLIT_REPORT = "split_report.json"
# Written last into the staging dir before rename so readers never trust a half-published cache entry.
# Concurrent writers on Volume/DBFS-like FS hit ENOTEMPTY/EEXIST on rename; first complete winner wins.
COMPLETE_MARKER = "COMPLETE"
_RENAME_EXISTS_ERRNOS = frozenset({errno.EEXIST, errno.ENOTEMPTY})


@dataclass(frozen=True)
class _CatalogSplit:
    """Duck type kept for tests that still exercise `real.split` on a catalog pool."""

    tables: tuple[Table, ...]
    foreign_keys: tuple[ForeignKey, ...]
    split_roots: tuple[str, ...] = ()


def pool_rows(tier: str) -> int:
    """Returns `TIERS[tier]` — profiled size is unchanged; holdout/ceiling are separate samples."""
    if tier not in TIERS:
        raise KeyError(f"unknown tier {tier!r}; expected one of {sorted(TIERS)}")
    return TIERS[tier]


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
    """Returns one privacy part of a catalog dataset, generating parts when needed.

    Raises:
        KeyError: If `tier` or `part` is unknown.
    """
    if tier not in TIERS or part not in PARTS:
        raise KeyError(f"unknown tier {tier!r} or part {part!r}; expected {sorted(TIERS)} and {list(PARTS)}")
    sample = seed if sample_seed is None else sample_seed
    target = part_dir(name, tier, part, seed, sample, root)
    if _is_published(target):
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
    """Returns the privacy parts of one generated catalog pool via `real.split` (test helper)."""
    from profiler_bench.catalog.real import split  # noqa: PLC0415

    return split(_CatalogSplit(manifest.tables, manifest.foreign_keys, tuple(roots)), tables)


def share_sequence_catalogs(
    manifest: Manifest, profiled: Mapping[str, pa.Table], other: Mapping[str, pa.Table]
) -> dict[str, pa.Table]:
    """Returns `other` with sequence-keyed catalogs, usage ranks, and denormalized copies taken from `profiled`.

    Copying the catalog table alone is not enough: generators redraw Zipf rank permutations per sample seed, so the
    most popular product (and its price mass) differs between profiled and holdout even when `products` bytes match.
    Aligning child FK usage ranks to the profiled draw keeps the stand-in exchangeable for membership inference.
    """
    catalogs = sequence_catalogs(manifest, profiled)
    tables = dict(other)
    for name in catalogs:
        if name in profiled and name in tables and profiled[name].num_rows == tables[name].num_rows:
            tables[name] = profiled[name]
    for fk in manifest.foreign_keys:
        if fk.parent_table not in catalogs or fk.child_table not in tables or fk.child_table not in profiled:
            continue
        if len(fk.child_columns) != 1 or len(fk.parent_columns) != 1:
            tables[fk.child_table] = _overlay_parent_columns(tables[fk.child_table], tables[fk.parent_table], fk)
            continue
        tables[fk.child_table] = _align_parent_usage(
            profiled[fk.child_table], tables[fk.child_table], fk.child_columns[0]
        )
        tables[fk.child_table] = _overlay_parent_columns(tables[fk.child_table], tables[fk.parent_table], fk)
    return tables


def sequence_catalogs(manifest: Manifest, tables: Mapping[str, pa.Table]) -> frozenset[str]:
    """Returns root FK parent catalogs whose primary key is the dense sequence 1..n.

    Only parents that are not themselves children are shared (e.g. retail `products`, not `orders`): fact tables
    with sequential ids must still redraw across the holdout/ceiling sample seeds.
    """
    parents = {fk.parent_table for fk in manifest.foreign_keys}
    children = {fk.child_table for fk in manifest.foreign_keys}
    found: set[str] = set()
    specs = {table.name: table for table in manifest.tables}
    for name in parents - children:
        spec = specs.get(name)
        frame = tables.get(name)
        if spec is None or frame is None or len(spec.primary_key) != 1:
            continue
        values = sorted(frame.column(spec.primary_key[0]).to_pylist())
        if values == list(range(1, len(values) + 1)):
            found.add(name)
    return frozenset(found)


def _materialize_all(name: str, tier: str, seed: int, sample_seed: int, root: Path | None) -> None:
    dataset = get(name)
    profiled_tables, manifest = generate(dataset, tier, seed, sample_seed)
    holdout_tables, _ = generate(dataset, tier, seed, sample_seed + HOLDOUT_SAMPLE_OFFSET)
    ceiling_tables, _ = generate(dataset, tier, seed, sample_seed + CEILING_SAMPLE_OFFSET)
    parts = {
        "profiled": profiled_tables,
        "holdout": share_sequence_catalogs(manifest, profiled_tables, holdout_tables),
        "ceiling": share_sequence_catalogs(manifest, profiled_tables, ceiling_tables),
    }
    report = {
        "profiled": {
            table: {"rows": frame.num_rows, "shared_catalog": False} for table, frame in profiled_tables.items()
        },
        "holdout": _part_report(manifest, profiled_tables, parts["holdout"]),
        "ceiling": _part_report(manifest, profiled_tables, parts["ceiling"]),
        "sequence_catalogs": sorted(sequence_catalogs(manifest, profiled_tables)),
        "holdout_sample_offset": HOLDOUT_SAMPLE_OFFSET,
        "ceiling_sample_offset": CEILING_SAMPLE_OFFSET,
    }
    base = parts_dir(name, tier, seed, sample_seed, root)
    base.mkdir(parents=True, exist_ok=True)
    (base / SPLIT_REPORT).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for part_name, part_tables in parts.items():
        target = part_dir(name, tier, part_name, seed, sample_seed, root)
        if _is_published(target):
            continue
        shutil.rmtree(target, ignore_errors=True)
        part_manifest = manifest.model_copy(
            update={"tables": tuple(_with_rows(spec, part_tables[spec.name]) for spec in manifest.tables)}
        )
        _write(target, part_tables, part_manifest, sample_seed)


def _part_report(
    manifest: Manifest, profiled: Mapping[str, pa.Table], part: Mapping[str, pa.Table]
) -> dict[str, dict[str, object]]:
    catalogs = sequence_catalogs(manifest, profiled)
    return {name: {"rows": frame.num_rows, "shared_catalog": name in catalogs} for name, frame in part.items()}


def _align_parent_usage(profiled_child: pa.Table, other_child: pa.Table, column: str) -> pa.Table:
    """Remaps `other_child[column]` so parent-id usage ranks match `profiled_child` (most-used first)."""
    if column not in profiled_child.column_names or column not in other_child.column_names:
        return other_child
    profiled_rank = _usage_rank(profiled_child.column(column).to_pylist())
    other_rank = _usage_rank(other_child.column(column).to_pylist())
    if not profiled_rank or not other_rank:
        return other_child
    mapping = {other: profiled_rank[index] for index, other in enumerate(other_rank) if index < len(profiled_rank)}
    if not mapping or all(src == dst for src, dst in mapping.items()):
        return other_child
    columns = {name: other_child.column(name).to_pylist() for name in other_child.column_names}
    columns[column] = [mapping.get(value, value) for value in columns[column]]
    return pa.table(columns, schema=other_child.schema)


def _usage_rank(values: Sequence[object]) -> list[object]:
    """Returns distinct values ordered by descending frequency, ties broken by the value itself."""
    counts = Counter(value for value in values if value is not None)
    return sorted(counts, key=lambda value: (-counts[value], value))


def _overlay_parent_columns(child: pa.Table, parent: pa.Table, fk: ForeignKey) -> pa.Table:
    """Copies same-named non-key columns from `parent` onto `child` via the FK, and repairs `line_total`."""
    parent_key = list(fk.parent_columns)
    child_key = list(fk.child_columns)
    skip = set(child_key) | set(parent_key)
    shared = [name for name in child.column_names if name in parent.column_names and name not in skip]
    if not shared and "line_total" not in child.column_names:
        return child
    lookup = {
        _key_tuple(parent, parent_key, i): i for i in range(parent.num_rows) if _key_present(parent, parent_key, i)
    }
    columns: dict[str, list[object]] = {name: child.column(name).to_pylist() for name in child.column_names}
    for row in range(child.num_rows):
        if not _key_present(child, child_key, row):
            continue
        parent_row = lookup.get(_key_tuple(child, child_key, row))
        if parent_row is None:
            continue
        for name in shared:
            columns[name][row] = parent.column(name)[parent_row].as_py()
        if {"line_total", "unit_price", "quantity"} <= set(columns):
            price, qty = columns["unit_price"][row], columns["quantity"][row]
            if price is not None and qty is not None:
                columns["line_total"][row] = _multiply(price, qty)
    return pa.table(columns, schema=child.schema)


def _multiply(price: object, qty: object) -> object:
    """Returns price * qty for ints/floats/Decimals without upsetting the type checker."""
    return price * qty  # type: ignore[operator]


def _key_present(table: pa.Table, columns: Sequence[str], row: int) -> bool:
    return all(table.column(c)[row].is_valid for c in columns)


def _key_tuple(table: pa.Table, columns: Sequence[str], row: int) -> tuple[object, ...]:
    return tuple(table.column(c)[row].as_py() for c in columns)


def _with_rows(spec: Table, table: pa.Table) -> Table:
    return spec.model_copy(update={"row_count": table.num_rows, "files": max(1, min(spec.files, table.num_rows))})


def _is_published(path: Path) -> bool:
    """Returns whether `path` is a fully published privacy-part cache directory."""
    return (path / COMPLETE_MARKER).is_file()


def _write(target: Path, tables: Mapping[str, pa.Table], truth: Manifest, sample_seed: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if _is_published(target):
        return
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=".tmp-"))
    try:
        write_instance(
            staging,
            dict(tables),
            truth,
            sample_seed,
            extra_meta={
                "privacy_parts_version": PARTS_VERSION,
                "holdout_sample_offset": HOLDOUT_SAMPLE_OFFSET,
                "ceiling_sample_offset": CEILING_SAMPLE_OFFSET,
            },
        )
        # Marker last in staging so a published dir is never readable as complete mid-write.
        (staging / COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")
        try:
            staging.rename(target)
        except OSError as exc:
            # Volume/DBFS-like FS: renaming onto a non-empty dir fails; first complete writer wins.
            if exc.errno in _RENAME_EXISTS_ERRNOS and _is_published(target):
                shutil.rmtree(staging, ignore_errors=True)
                return
            raise
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
