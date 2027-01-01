"""Frozen P1.4 sampler comparison for profiles without relationship conditioning."""

from __future__ import annotations

from typing import Any

import pytest
from pyspark.sql import DataFrame, SparkSession

from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.model import ColumnProfile, DependenceMethod, Profile, Relationship, TableProfile
from profiler_bench.catalog import DATASETS, load
from profiler_bench.sampler import core
from profiler_bench.sampler.report import ReportBuilder


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_unconditioned_sampler_is_byte_identical_to_frozen_p14(
    name: str, spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _without_post_p14_fields(profile_tables(load(name, "xs", 0, spark), detect_pii=False))
    assert all(column.repetition is None for table in profile.tables for column in table.columns)
    assert all(column.numeric is None or column.numeric.top_values is None for column in _columns(profile))
    assert all(relationship.conditioning is None for relationship in profile.relationships or [])
    current = core.sample(profile, spark, seed=41)

    monkeypatch.setattr(core, "_apply_relationships", _frozen_p14_apply_relationships)
    frozen = core.sample(profile, spark, seed=41)

    assert current.report == frozen.report
    assert {table: _bytes(frame) for table, frame in current.tables.items()} == {
        table: _bytes(frame) for table, frame in frozen.tables.items()
    }


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_sampler_without_pair_cells_is_byte_identical_on_every_xs_dataset(
    name: str, spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = profile_tables(load(name, "xs", 0, spark), detect_pii=False)
    assert all(dependency.pair_cells is None for table in profile.tables for dependency in table.dependencies or [])
    current = core.sample(profile, spark, seed=42)

    monkeypatch.setattr(core, "_apply_categorical_dependencies", _frozen_apply_categorical_dependencies)
    frozen = core.sample(profile, spark, seed=42)

    assert current.report == frozen.report
    assert {table: _bytes(frame) for table, frame in current.tables.items()} == {
        table: _bytes(frame) for table, frame in frozen.tables.items()
    }


def _without_post_p14_fields(profile: Profile) -> Profile:
    """Removes default fields the frozen P1.4 sampler predates: repetition and numeric top values."""
    return profile.model_copy(
        update={
            "tables": [
                table.model_copy(update={"columns": [_without_post_p14_column(column) for column in table.columns]})
                for table in profile.tables
            ]
        }
    )


def _without_post_p14_column(column: ColumnProfile) -> ColumnProfile:
    numeric = column.numeric and column.numeric.model_copy(update={"top_values": None})
    children = column.children and [_without_post_p14_column(child) for child in column.children]
    return column.model_copy(update={"repetition": None, "numeric": numeric, "children": children})


def _columns(profile: Profile) -> list[ColumnProfile]:
    pending = [column for table in profile.tables for column in table.columns]
    columns = []
    while pending:
        column = pending.pop()
        columns.append(column)
        pending.extend(column.children or [])
    return columns


def _bytes(frame: DataFrame) -> bytes:
    rows = frame.orderBy("__row_id").collect()
    return (frame.schema.json() + "\n" + "\n".join(repr(row) for row in rows)).encode()


def _frozen_p14_apply_relationships(
    table: TableProfile,
    columns: dict[str, list[Any]],
    parent_values: dict[str, dict[str, list[Any]]],
    table_profiles: dict[str, TableProfile],
    relationships: list[Relationship],
    seed: int,
    report: ReportBuilder,
) -> None:
    """Exact relationship implementation from the P1.4 sampler at 24267e9."""
    del table_profiles
    for relationship in relationships:
        if relationship.child_table != table.name or relationship.parent_table not in parent_values:
            continue
        rng = core._rng(seed, table.name, "fk", ",".join(relationship.child_columns))
        parents = list(
            dict.fromkeys(
                zip(
                    *(parent_values[relationship.parent_table][name] for name in relationship.parent_columns),
                    strict=True,
                )
            )
        )
        non_null = [
            index
            for index, values in enumerate(zip(*(columns[name] for name in relationship.child_columns), strict=True))
            if all(value is not None for value in values)
        ]
        covered = min(len(non_null), round(len(non_null) * relationship.coverage))
        positions = rng.permutation(non_null).tolist()
        covered_positions = positions[:covered]
        uncovered_positions = positions[covered:]
        indexes, fanout_used = core._fanout_indexes(covered, len(parents), relationship, rng)
        if not parents:
            for child_name in relationship.child_columns:
                report.add(f"{table.name}.{child_name}", "unmet", "relationship.parent_key")
            continue
        for child_index, child_name in enumerate(relationship.child_columns):
            for position, parent in zip(covered_positions, indexes, strict=True):
                columns[child_name][position] = parents[parent][child_index]
            path = f"{table.name}.{child_name}"
            report.add(path, "used", "relationship.coverage", "relationship.parent_key")
            if relationship.fan_out:
                report.add(path, "used" if fanout_used else "ignored", "relationship.fan_out")
                if fanout_used:
                    report.add(path, "approximated", "relationship.fan_out.discretized")
        core._exclude_parent_keys(table, columns, relationship, parents, uncovered_positions)


def _frozen_apply_categorical_dependencies(
    table: TableProfile, columns: dict[str, list[Any]], seed: int, report: ReportBuilder
) -> None:
    """Exact categorical dependency implementation before pair cells."""
    for dependency in table.dependencies or []:
        if dependency.method != DependenceMethod.CRAMERS_V:
            continue
        left, right = dependency.columns
        if not columns[left] or not columns[right]:
            continue
        rng = core._rng(seed, table.name, left, right, "cramers_v")
        mapping: dict[Any, Any] = {}
        right_pool = list(dict.fromkeys(columns[right]))
        for index, value in enumerate(dict.fromkeys(columns[left])):
            mapping[value] = right_pool[index % len(right_pool)]
        for index, value in enumerate(columns[left]):
            if rng.random() < dependency.value:
                columns[right][index] = mapping[value]
        report.add(f"{table.name}.{left}", "used", "dependencies.cramers_v")
        report.add(f"{table.name}.{right}", "used", "dependencies.cramers_v")
        report.add(f"{table.name}.{right}", "approximated", "dependencies.cramers_v.mixture")
