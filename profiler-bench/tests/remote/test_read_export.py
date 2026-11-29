"""Remote export reads must not use Arrow socket collect (hangs on DBR job clusters)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa

from profiler_bench.catalog.real import RealDataset, RealTable
from profiler_bench.remote.real_data import read_export_tables


class _FakeWriter:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self.parquet_paths: list[str] = []

    def mode(self, _mode: str) -> _FakeWriter:
        return self

    def parquet(self, path: str) -> None:
        self.parquet_paths.append(path)
        local = Path(path.removeprefix("file://") if path.startswith("file:") else path)
        table = pa.Table.from_pylist(self._rows)
        local.mkdir(parents=True, exist_ok=True)
        import pyarrow.parquet as pq

        pq.write_table(table, str(local / "part-0.parquet"))


class _FakeFrame:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self.writer = _FakeWriter(rows)

    @property
    def write(self) -> _FakeWriter:
        return self.writer

    def toArrow(self) -> pa.Table:  # pragma: no cover - must not be called
        raise AssertionError("toArrow must not be used for remote export reads")

    def toPandas(self) -> Any:  # pragma: no cover - must not be called
        raise AssertionError("toPandas must not be used for remote export reads")


class _FakeSpark:
    def __init__(self, tables: dict[str, list[dict[str, Any]]]) -> None:
        self._tables = tables
        self.frames: dict[str, _FakeFrame] = {}

    def table(self, source: str) -> _FakeFrame:
        name = source.rsplit(".", 1)[-1]
        frame = _FakeFrame(self._tables[name])
        self.frames[source] = frame
        return frame


def test_spark_fs_path_uses_file_uri() -> None:
    from profiler_bench.catalog.store import spark_fs_path

    uri = spark_fs_path("/tmp/rsi-cache/example.parquet")
    assert uri.startswith("file:")
    assert "rsi-cache/example.parquet" in uri


def test_read_export_tables_writes_parquet_not_toarrow(tmp_path: Path) -> None:
    del tmp_path
    dataset = RealDataset(
        name="tiny",
        description="unit",
        license="test",
        terms="test",
        tables=(
            RealTable("customers", "cat.sch.customers", 2, "id long, name string", ("id",)),
        ),
        hashes={"customers": "0" * 64},
    )
    spark = _FakeSpark({"customers": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]})
    tables = read_export_tables(dataset, spark)  # type: ignore[arg-type]
    assert set(tables) == {"customers"}
    assert tables["customers"].num_rows == 2
    written = spark.frames["cat.sch.customers"].writer.parquet_paths
    assert written
    assert all(path.startswith("file:") for path in written)
