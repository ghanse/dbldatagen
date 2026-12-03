"""Catalog privacy parts: same-sample profiled / holdout / ceiling with FK closure."""

from profiler_bench.catalog.datasets import DATASETS
from profiler_bench.catalog.privacy_parts import pool_rows, split_catalog
from profiler_bench.catalog.real import PARTS
from profiler_bench.catalog.registry import TIERS, generate


def test_pool_is_three_tier_sizes() -> None:
    assert pool_rows("xs") == TIERS["xs"] * len(PARTS)


def test_retail_split_shares_products_across_parts_and_keeps_fk_closure() -> None:
    tables, manifest = generate(DATASETS["retail"], "xs", 0, 0, base_rows=pool_rows("xs"))
    parts = split_catalog(manifest, tables)
    assert list(parts) == list(PARTS)
    prices = {
        part: dict(
            zip(
                parts[part]["products"].column("product_id").to_pylist(),
                parts[part]["products"].column("unit_price").to_pylist(),
                strict=True,
            )
        )
        for part in PARTS
    }
    shared = set(prices["profiled"]) & set(prices["holdout"]) & set(prices["ceiling"])
    assert shared, "FK closure should copy some products into every part"
    for product_id in shared:
        assert prices["profiled"][product_id] == prices["holdout"][product_id] == prices["ceiling"][product_id]

    profiled_items = parts["profiled"]["order_items"]
    assert profiled_items.num_rows >= TIERS["xs"] * 0.5
    product_ids = set(parts["profiled"]["products"].column("product_id").to_pylist())
    assert set(profiled_items.column("product_id").to_pylist()) <= product_ids
    order_ids = set(parts["profiled"]["orders"].column("order_id").to_pylist())
    assert set(profiled_items.column("order_id").to_pylist()) <= order_ids


def test_single_table_split_is_near_tier_size() -> None:
    tables, manifest = generate(DATASETS["numeric"], "xs", 0, 0, base_rows=pool_rows("xs"))
    parts = split_catalog(manifest, tables)
    for part in PARTS:
        assert abs(parts[part]["measurements"].num_rows - TIERS["xs"]) < TIERS["xs"] * 0.15
