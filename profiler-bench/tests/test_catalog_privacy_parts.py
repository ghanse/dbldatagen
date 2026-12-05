"""Catalog privacy parts: profiled equals generate; holdout/ceiling share sequence catalogs."""

import hashlib
import json
import math
import shutil
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
from pytest import MonkeyPatch

from profiler_bench.catalog import privacy_parts as privacy_parts_mod
from profiler_bench.catalog.datasets import DATASETS
from profiler_bench.catalog.manifest import Column, Manifest, Table
from profiler_bench.catalog.privacy_parts import (
    COMPLETE_MARKER,
    HOLDOUT_SAMPLE_OFFSET,
    _complete_writers,
    _is_published,
    materialize_part,
    parts_dir,
    pool_rows,
    sequence_catalogs,
    share_sequence_catalogs,
)
from profiler_bench.catalog.registry import TIERS, generate
from profiler_bench.catalog.store import META_FILE, is_intact, materialize, write_instance


def _table_digest(table: pa.Table) -> str:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def _nan_safe(table: pa.Table) -> pa.Table:
    """Returns `table` with float NaNs replaced so Arrow equality and IPC digests are stable."""
    columns = []
    for column in table.columns:
        if pa.types.is_floating(column.type):
            columns.append(
                pa.array(
                    [None if v is None or (isinstance(v, float) and math.isnan(v)) else v for v in column.to_pylist()],
                    type=column.type,
                )
            )
        else:
            columns.append(column)
    return pa.table(columns, names=table.column_names)


def test_pool_rows_is_tier_size() -> None:
    assert pool_rows("xs") == TIERS["xs"]


def test_profiled_part_bytes_match_generate_for_every_catalog_dataset(tmp_path) -> None:  # noqa: ANN001
    """Profiled privacy part matches the ordinary materialize/generate sample at xs for every catalog dataset.

    Equality uses the catalog's logical table hashes (NaN-safe) and IPC digests after replacing NaN with a sentinel,
    because Arrow's `Table.equals` treats NaN != NaN.
    """
    for name in sorted(DATASETS):
        ordinary = materialize(name, "xs", 0, root=tmp_path / "ordinary", sample_seed=0)
        part = materialize_part(name, "xs", "profiled", seed=0, sample_seed=0, root=tmp_path / "parts")
        assert ordinary.table_hashes == part.table_hashes, name
        for table_name, digest in ordinary.table_hashes.items():
            assert part.table_hashes[table_name] == digest, f"{name}.{table_name}"
            left = _nan_safe(pa.parquet.read_table(ordinary.table_path(table_name)))
            right = _nan_safe(pa.parquet.read_table(part.table_path(table_name)))
            assert left.equals(right), f"{name}.{table_name}"
            assert _table_digest(left) == _table_digest(right), f"{name}.{table_name} digest"


def test_retail_holdout_reuses_profiled_product_prices(tmp_path) -> None:  # noqa: ANN001
    profiled = materialize_part("retail", "xs", "profiled", seed=0, sample_seed=0, root=tmp_path)
    holdout = materialize_part("retail", "xs", "holdout", seed=0, sample_seed=0, root=tmp_path)
    profiled_products = pa.parquet.read_table(profiled.table_path("products"))
    holdout_products = pa.parquet.read_table(holdout.table_path("products"))
    assert profiled_products.equals(holdout_products)
    raw_holdout, _ = generate(DATASETS["retail"], "xs", 0, HOLDOUT_SAMPLE_OFFSET)
    assert not raw_holdout["products"].equals(profiled_products)
    holdout_items = pa.parquet.read_table(holdout.table_path("order_items"))
    prices = dict(
        zip(
            holdout_products.column("product_id").to_pylist(),
            holdout_products.column("unit_price").to_pylist(),
            strict=True,
        )
    )
    for product_id, unit_price in zip(
        holdout_items.column("product_id").to_pylist(),
        holdout_items.column("unit_price").to_pylist(),
        strict=True,
    ):
        assert unit_price == prices[product_id]


def _product_usage_rank(table: pa.Table) -> list[object]:
    counts = Counter(table.column("product_id").to_pylist())
    return sorted(counts, key=lambda pid: (-counts[pid], pid))


def test_retail_holdout_aligns_product_usage_ranks_to_profiled(tmp_path) -> None:  # noqa: ANN001
    """Holdout keeps new fact rows but the Zipf popularity order of products matches the profiled draw."""
    profiled = materialize_part("retail", "xs", "profiled", seed=0, sample_seed=0, root=tmp_path)
    holdout = materialize_part("retail", "xs", "holdout", seed=0, sample_seed=0, root=tmp_path)
    profiled_items = pa.parquet.read_table(profiled.table_path("order_items"))
    holdout_items = pa.parquet.read_table(holdout.table_path("order_items"))
    # Tail frequency ties can reshuffle rare ids; the mass-bearing head must match the profiled draw.
    assert _product_usage_rank(holdout_items)[:20] == _product_usage_rank(profiled_items)[:20]
    raw_holdout, _ = generate(DATASETS["retail"], "xs", 0, HOLDOUT_SAMPLE_OFFSET)
    assert _product_usage_rank(raw_holdout["order_items"])[:20] != _product_usage_rank(profiled_items)[:20]
    assert not holdout_items.equals(profiled_items)


def test_share_sequence_catalogs_detects_retail_products() -> None:
    tables, manifest = generate(DATASETS["retail"], "xs", 0, 0)
    assert sequence_catalogs(manifest, tables) == frozenset({"products"})
    other, _ = generate(DATASETS["retail"], "xs", 0, HOLDOUT_SAMPLE_OFFSET)
    shared = share_sequence_catalogs(manifest, tables, other)
    assert shared["products"].equals(tables["products"])
    assert not other["products"].equals(tables["products"])
    assert _product_usage_rank(shared["order_items"])[:20] == _product_usage_rank(tables["order_items"])[:20]


def test_concurrent_writers_publish_identical_readable_parts(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Several writers race on the same hash; readers see identical content and no exceptions."""
    writers = 6
    barrier = threading.Barrier(writers)
    real_materialize = privacy_parts_mod._materialize_all

    def synced(name: str, tier: str, seed: int, sample_seed: int, root: Path | None) -> None:
        barrier.wait(timeout=120)
        real_materialize(name, tier, seed, sample_seed, root)

    monkeypatch.setattr(privacy_parts_mod, "_materialize_all", synced)
    errors: list[BaseException] = []

    def race() -> None:
        try:
            privacy_parts_mod._materialize_all("strings", "xs", 0, 0, tmp_path)
        except BaseException as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=writers) as pool:
        futures = [pool.submit(race) for _ in range(writers)]
        for future in as_completed(futures, timeout=180):
            future.result()

    assert errors == []
    base = parts_dir("strings", "xs", 0, 0, tmp_path)
    complete = _complete_writers(base)
    assert len(complete) == writers, "each racing writer must keep its own complete subdirectory"
    hashes = []
    for _ in range(writers):
        inst = materialize_part("strings", "xs", "profiled", seed=0, sample_seed=0, root=tmp_path)
        hashes.append(dict(inst.table_hashes))
        assert _is_published(inst.path)
    assert all(item == hashes[0] for item in hashes)
    assert len(_complete_writers(base)) == writers, "complete writer dirs must not be deleted"


def test_reader_ignores_writer_subdir_without_complete_marker(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Readers must not trust a writer subdirectory that never received the COMPLETE marker."""
    good = materialize_part("strings", "xs", "holdout", seed=0, sample_seed=0, root=tmp_path)
    base = parts_dir("strings", "xs", 0, 0, tmp_path)
    incomplete = base / "w-incomplete-no-marker"
    shutil.copytree(good.path.parent, incomplete)
    (incomplete / COMPLETE_MARKER).unlink()
    assert (incomplete / "holdout" / META_FILE).is_file()
    assert not _is_published(incomplete)
    assert not _is_published(incomplete / "holdout")

    # Remove the only complete writer so materialize must regenerate rather than reuse it.
    for writer in _complete_writers(base):
        shutil.rmtree(writer)

    calls = 0
    original = privacy_parts_mod._materialize_all

    def spy(name: str, tier: str, seed: int, sample_seed: int, root: Path | None) -> None:
        nonlocal calls
        calls += 1
        original(name, tier, seed, sample_seed, root)

    monkeypatch.setattr(privacy_parts_mod, "_materialize_all", spy)
    restored = materialize_part("strings", "xs", "holdout", seed=0, sample_seed=0, root=tmp_path)
    assert calls == 1, "incomplete writer without COMPLETE must trigger regeneration"
    assert _is_published(restored.path)
    assert incomplete.is_dir(), "incomplete writer dirs must not be deleted"
    assert not (incomplete / COMPLETE_MARKER).is_file()


def test_failed_integrity_does_not_delete_complete_writer(tmp_path: Path) -> None:
    """Integrity failures leave the published writer in place and publish a fresh sibling copy."""
    first = materialize_part("strings", "xs", "profiled", seed=0, sample_seed=0, root=tmp_path)
    writer = first.path.parent
    assert (writer / COMPLETE_MARKER).is_file()
    meta_path = first.path / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["content_hash"] = "0" * 64
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    assert not is_intact(first.path, False)

    restored = materialize_part("strings", "xs", "profiled", seed=0, sample_seed=0, root=tmp_path, check_hash=False)
    assert (writer / COMPLETE_MARKER).is_file(), "complete writer must not be rmtree'd on integrity failure"
    assert restored.path != first.path
    assert is_intact(restored.path, False)
    assert len(_complete_writers(parts_dir("strings", "xs", 0, 0, tmp_path))) >= 2


def test_is_published_requires_complete_marker(tmp_path: Path) -> None:
    tables = {"t": pa.table({"id": [1, 2, 3]})}
    truth = Manifest(
        dataset="tiny",
        tier="xs",
        structure_seed=0,
        description="publish fixture",
        tables=(Table(name="t", row_count=3, columns=(Column(name="id", type="bigint"),), primary_key=("id",)),),
    )
    writer = tmp_path / "w-fixture"
    target = writer / "profiled"
    target.mkdir(parents=True)
    write_instance(target, tables, truth, sample_seed=0)
    assert (target / META_FILE).is_file()
    assert not _is_published(writer)
    assert not _is_published(target)
    (writer / COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")
    assert _is_published(writer)
    assert _is_published(target)
