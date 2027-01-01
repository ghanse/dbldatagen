import json
import os
import socket
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from pyspark.sql import SparkSession

from profiler_bench.catalog import DATASETS, REAL_DATASETS, generate, verify
from profiler_bench.catalog.__main__ import main
from profiler_bench.catalog.manifest import ForeignKey
from profiler_bench.catalog.real import (
    PROFILE_ENV,
    REAL_SUBSET_CAP,
    REAL_SUBSET_METHOD,
    WAREHOUSE_ENV,
    RealDataset,
    RealTable,
    Unavailable,
    instance_dir,
    materialize,
    subset,
)
from profiler_bench.catalog.real_datasets import WANDERBRICKS
from profiler_bench.catalog.store import META_FILE, write_instance
from profiler_bench.fidelity.reconstruction import declared_identifiers, discriminator_identifiers


ENV = (WAREHOUSE_ENV, PROFILE_ENV, "DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_CONFIG_PROFILE")

FIXTURE = RealDataset(
    name="fixture",
    description="Three tables: parents, children with nullable parent keys, and keyless grandchildren.",
    license="none",
    terms="none",
    tables=(
        RealTable("parent", "x.y.parent", 300, "id bigint, label string", ("id",)),
        RealTable("child", "x.y.child", 1_000, "cid bigint, pid bigint", ("cid",)),
        RealTable("grandchild", "x.y.grandchild", 2_000, "cid bigint, value double"),
    ),
    foreign_keys=(
        ForeignKey(child_table="child", child_columns=("pid",), parent_table="parent", parent_columns=("id",)),
        ForeignKey(child_table="grandchild", child_columns=("cid",), parent_table="child", parent_columns=("cid",)),
    ),
)


def _tables(order_seed: int | None = None) -> dict[str, pa.Table]:
    rng = np.random.default_rng(7)
    pid = rng.integers(0, 300, 1_000)
    tables = {
        "parent": pa.table({"id": np.arange(300), "label": [f"p{i}" for i in range(300)]}),
        "child": pa.table({"cid": np.arange(1_000), "pid": pa.array(pid, mask=np.arange(1_000) % 10 == 0)}),
        "grandchild": pa.table({"cid": rng.integers(0, 1_000, 2_000), "value": rng.normal(size=2_000)}),
    }
    if order_seed is None:
        return tables
    shuffle = np.random.default_rng(order_seed)
    return {name: t.take(shuffle.permutation(t.num_rows)) for name, t in tables.items()}


def _rows(table: pa.Table) -> list[tuple[object, ...]]:
    return sorted(zip(*(c.to_pylist() for c in table.columns), strict=True), key=repr)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(tmp_path / "missing.cfg"))


def test_real_manifests_validate() -> None:
    assert not set(REAL_DATASETS) & set(DATASETS)
    for dataset in REAL_DATASETS.values():
        truth = dataset.manifest()
        assert truth.ground_truth == "none"
        assert truth.tier == "full"
        assert sorted(dataset.hashes) == sorted(t.name for t in dataset.tables)
        assert dataset.license and dataset.terms
        for spec, table in zip(dataset.tables, truth.tables, strict=True):
            assert table.row_count == spec.rows
            assert table.privacy_role == spec.privacy_role
            assert spec.sql.startswith(f"SELECT * FROM {spec.source} ORDER BY ")
            assert all(c.distribution is None and not c.formats for c in table.columns)
    assert REAL_DATASETS["tpcds_sf1"].manifest().table("date_dim").privacy_role == "calendar"


def test_person_level_dp_units_are_declared_from_schema_relationships() -> None:
    assert REAL_DATASETS["tpcds_sf1"].manifest().dp_unit_columns == {
        "customer": "c_customer_sk",
        "store_sales": "ss_customer_sk",
        "web_sales": "ws_bill_customer_sk",
    }
    assert REAL_DATASETS["wanderbricks"].manifest().dp_unit_columns["users"] == "user_id"
    assert REAL_DATASETS["simulated_retail"].manifest().dp_unit_columns == {
        "customers": "customer_id",
        "sales": "customer_id",
        "sales_orders": "customer_id",
    }
    assert all(
        REAL_DATASETS[name].manifest().max_rows_per_unit == 100
        for name in ("tpcds_sf1", "wanderbricks", "simulated_retail")
    )


ENTITY_IDS = {
    "tpcds_sf1": {
        "customer": ("c_customer_id", "c_current_cdemo_sk"),
        "customer_address": ("ca_address_id",),
        "date_dim": ("d_date_id",),
        "item": ("i_item_id",),
        "store_sales": ("ss_cdemo_sk",),
        "web_sales": ("ws_bill_cdemo_sk", "ws_ship_cdemo_sk"),
    },
    "wanderbricks": {
        "booking_updates": ("booking_id", "booking_update_id"),
        "payments": ("payment_id", "booking_id"),
    },
    "simulated_retail": {"sales": ("customer_id",), "sales_orders": ("customer_id", "order_number")},
}


def test_entity_ids_are_declared_and_left_out_of_the_discriminator() -> None:
    for dataset in REAL_DATASETS.values():
        truth = dataset.manifest()
        found = {t.name: t.entity_ids for t in truth.tables if t.entity_ids}
        assert found == ENTITY_IDS.get(dataset.name, {}), dataset.name
        for table in truth.tables:
            keys = declared_identifiers(table, truth.foreign_keys)
            assert not keys & set(table.entity_ids), table.name
            assert discriminator_identifiers(table, truth.foreign_keys) == keys | set(table.entity_ids) | set(
                table.free_text
            )
    assert not any(t.entity_ids for d in DATASETS.values() for t in generate(d, "xs", 0)[1].tables)


def test_real_attack_declarations_load_and_exclude_calendar_tables() -> None:
    declared = [
        table for dataset in REAL_DATASETS.values() for table in dataset.manifest().tables if table.quasi_identifiers
    ]
    assert declared
    assert all(table.privacy_role != "calendar" for table in declared)
    for table in declared:
        for qi in table.quasi_identifiers:
            assert len(qi.columns) >= 2
            assert all(table.column(name).privacy == "quasi_identifier" for name in qi.columns)
    assert any(table.inference_secrets for dataset in REAL_DATASETS.values() for table in dataset.manifest().tables)
    assert not any(
        column.privacy == "secret"
        for dataset in REAL_DATASETS.values()
        for table in dataset.manifest().tables
        for column in table.columns
    )


def test_privacy_paths_must_name_columns() -> None:
    table = RealTable("t", "x.y.t", 1, "a struct<b:string>", privacy={"a.c": "free_text"})
    with pytest.raises(ValueError, match=r"a\.c"):
        table.manifest_columns()
    nested = RealTable("t", "x.y.t", 1, "a struct<b:string>", privacy={"a.b": "free_text"})
    assert nested.manifest_columns()[0].fields[0].privacy == "free_text"


def test_export_without_a_warehouse_is_unavailable(offline: None, tmp_path: Path) -> None:
    with pytest.raises(Unavailable, match=WAREHOUSE_ENV):
        materialize(FIXTURE, "full", tmp_path)
    assert not instance_dir(FIXTURE, "full", tmp_path).exists()


def test_export_without_credentials_is_unavailable(
    offline: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(WAREHOUSE_ENV, "w")
    with pytest.raises(Unavailable, match="DATABRICKS_HOST"):
        materialize(FIXTURE, "s", tmp_path)


def test_export_offline_is_unavailable(offline: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv(WAREHOUSE_ENV, "w")
    monkeypatch.setenv("DATABRICKS_HOST", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("DATABRICKS_TOKEN", "t")
    with pytest.raises(Unavailable, match="cannot reach"):
        materialize(FIXTURE, "full", tmp_path)


def test_cli_skips_unavailable_datasets(offline: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["real", "nyctaxi_trips", "--cache-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.startswith(f"skipped nyctaxi_trips: set {WAREHOUSE_ENV}")


def test_subset_is_deterministic_capped_and_closed() -> None:
    first = subset(FIXTURE, _tables(), 200)
    assert all(_rows(first[n]) == _rows(t) for n, t in subset(FIXTURE, _tables(order_seed=3), 200).items())
    assert {n: t.num_rows for n, t in first.items()} != {n: t.num_rows for n, t in _tables().items()}
    # Every table is hash-capped before descendants are restricted by foreign-key closure.
    assert all(table.num_rows <= 200 for table in first.values())
    assert first["parent"].num_rows < _tables()["parent"].num_rows
    parents = set(first["parent"].column("id").to_pylist())
    pids = first["child"].column("pid").to_pylist()
    assert None in pids
    assert {p for p in pids if p is not None} <= parents
    assert set(first["grandchild"].column("cid").to_pylist()) <= set(first["child"].column("cid").to_pylist())
    assert first["grandchild"].num_rows > 0


def test_subset_keeps_small_tables_whole() -> None:
    tables = _tables()
    assert all(_rows(t) == _rows(tables[n]) for n, t in subset(FIXTURE, tables, 10_000).items())


def test_tier_s_derives_from_a_cached_export(offline: None, tmp_path: Path, spark: SparkSession) -> None:
    full = instance_dir(FIXTURE, "full", tmp_path)
    full.mkdir(parents=True)
    write_instance(full, _tables(), FIXTURE.manifest(), 0)
    instance = materialize(FIXTURE, "s", tmp_path)
    assert instance.manifest.ground_truth == "none"
    assert instance.manifest.tier == "s"
    frames = {t.name: spark.read.parquet(str(instance.table_path(t.name))) for t in instance.manifest.tables}
    assert verify(instance.manifest, frames) == []
    assert [t.row_count for t in instance.manifest.tables] == [300, 1_000, 2_000]
    assert materialize(FIXTURE, "s", tmp_path).content_hash == instance.content_hash
    meta = json.loads((instance.path / META_FILE).read_text(encoding="utf-8"))
    assert meta["subset_cap"] == REAL_SUBSET_CAP
    assert meta["subset_method"] == REAL_SUBSET_METHOD


def test_tier_s_rematerializes_when_subset_cap_differs(offline: None, tmp_path: Path) -> None:
    full = instance_dir(FIXTURE, "full", tmp_path)
    full.mkdir(parents=True)
    write_instance(full, _tables(), FIXTURE.manifest(), 0)
    first = materialize(FIXTURE, "s", tmp_path)
    meta_path = first.path / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["subset_cap"] = 1
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    marker = first.path / "stale.marker"
    marker.write_text("stale\n", encoding="utf-8")
    second = materialize(FIXTURE, "s", tmp_path)
    assert not marker.exists()
    restored = json.loads((second.path / META_FILE).read_text(encoding="utf-8"))
    assert restored["subset_cap"] == REAL_SUBSET_CAP
    assert restored["subset_method"] == REAL_SUBSET_METHOD


def test_tier_s_rematerializes_when_subset_meta_missing(offline: None, tmp_path: Path) -> None:
    full = instance_dir(FIXTURE, "full", tmp_path)
    full.mkdir(parents=True)
    write_instance(full, _tables(), FIXTURE.manifest(), 0)
    first = materialize(FIXTURE, "s", tmp_path)
    meta_path = first.path / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("subset_cap", None)
    meta.pop("subset_method", None)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    second = materialize(FIXTURE, "s", tmp_path)
    restored = json.loads((second.path / META_FILE).read_text(encoding="utf-8"))
    assert restored["subset_cap"] == REAL_SUBSET_CAP
    assert restored["subset_method"] == REAL_SUBSET_METHOD


@pytest.mark.network
def test_export_one_table_end_to_end(tmp_path: Path) -> None:
    if not os.environ.get(WAREHOUSE_ENV):
        pytest.skip(f"set {WAREHOUSE_ENV} to run the network test")
    amenities = next(t for t in WANDERBRICKS.tables if t.name == "amenities")
    dataset = RealDataset(
        name="amenities_probe",
        description="One tiny wanderbricks table.",
        license=WANDERBRICKS.license,
        terms=WANDERBRICKS.terms,
        tables=(amenities,),
        hashes={"amenities": WANDERBRICKS.hashes["amenities"]},
    )
    try:
        instance = materialize(dataset, "full", tmp_path)
    except Unavailable as reason:
        pytest.skip(f"no warehouse: {reason}")
    assert instance.table_hashes == dataset.hashes
    assert instance.read_table("amenities").num_rows == amenities.rows


def test_free_text_declarations_are_explicit_and_preserved() -> None:
    expected = {
        "tpcds_sf1": {"item": ("i_item_desc",)},
        "wanderbricks": {
            "customer_support_logs": ("messages.element.message",),
            "destinations": ("description",),
            "properties": ("description",),
            "reviews": ("comment",),
        },
    }
    for dataset in REAL_DATASETS.values():
        assert {t.name: t.free_text for t in dataset.manifest().tables if t.free_text} == expected.get(dataset.name, {})
    for synthetic in DATASETS.values():
        truth = generate(synthetic, "xs", 0)[1]
        assert {t.name: t.free_text for t in truth.tables if t.free_text} == (
            {"contacts": ("comment",)} if synthetic.name == "strings" else {}
        )
