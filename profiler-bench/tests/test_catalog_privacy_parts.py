"""Catalog privacy parts: profiled equals generate; holdout/ceiling share sequence catalogs."""

import hashlib
import math
from collections import Counter

import pyarrow as pa

from profiler_bench.catalog.datasets import DATASETS
from profiler_bench.catalog.privacy_parts import (
    HOLDOUT_SAMPLE_OFFSET,
    materialize_part,
    pool_rows,
    sequence_catalogs,
    share_sequence_catalogs,
)
from profiler_bench.catalog.registry import TIERS, generate
from profiler_bench.catalog.store import materialize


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
