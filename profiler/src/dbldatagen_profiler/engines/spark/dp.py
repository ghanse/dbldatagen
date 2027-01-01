"""Differential-privacy profiling path of the Spark engine (`privacy.mode = "dp"`).

`profile_tables` calls `profile_tables_dp` when the privacy policy asks for dp mode. Every published statistic is
noisy, so the profile, and any data sampled from it, is `(epsilon, delta)`-differentially private for one privacy
unit. Neighbouring datasets add or remove one unit: one row of a table without a unit column, or every row of one
unit-column value across the tables that name a unit column.

Contribution bounding: a table with a unit column keeps at most its cap rows per unit value (the `unit_columns`
entry's `max_rows_per_unit`, else the policy's `max_rows_per_unit`), chosen by a hash of the whole row (ties broken by the row's JSON), before anything else runs. The choice depends only on
that unit's own rows, so removing a unit never changes another unit's kept rows. Rows whose unit value is null are
each their own unit. Unit columns are identifiers: none of their literals is published. Caps are public policy
values, never derived from the data. Tables may have different caps (1 for a table with one row per person, 100 for
its child table), and each release's sensitivity uses the caps of the tables it reads. Every release, whatever its
table, is charged to the run's one accountant, so one unit's rows across all tables are covered by the whole-run
`(epsilon, delta)`.

Mechanisms by family. `m` is the most rows one unit adds to a table: that table's cap for a table with a unit column,
else 1. Every count gets discrete Gaussian noise with `sigma = sensitivity / sqrt(2 * rho)`, at least 2
(see `dbldatagen_profiler.dp.accounting`); everything after the noise is post-processing.

- counts: table row count, column null count, boolean true count, and distinct count, each with sensitivity `m`;
  repetition buckets (`identifier_statistics`) count distinct values per occurrence range on a fixed 1, 2, 3-4,
  5-8, ... grid, sensitivity `sqrt(2) * m` (a unit moves at most `m` values out of a bucket and `m` into one).
  Null and true fractions divide the noisy counts; keys are single key-named columns whose noisy null count is
  near 0 and noisy distinct count near the noisy row count.
- distributions: numeric and temporal values, and string and collection lengths, first fill a fixed signed log2
  grid (one bin per octave; bins below `4 * sigma` dropped) whose outermost surviving bins give a DP range; a second
  histogram over that range gives the DP support, and a third over the support (unit bins for integers spanning few
  enough values, published as a histogram) gives quantiles, min, max, mean, and stddev by interpolation. The second
  and third grids have about `8 * sigma` noisy rows per bin (at most 128 bins), sized from the noisy non-null count.
  Exact extremes are never published. Sensitivity `m` per histogram.
- top values: DP partition selection over the column's values (sensitivity `m`; a unit touches at most `m` keys
  with at most `m` rows each); selected values publish their noisy counts. No 90% coverage rule, no distinct-count
  cap, and no k-thinning or wide-level linkage guard: DP replaces them.
- patterns: DP partition selection over fine shape keys of the rows outside the selected top values (and over
  `domain@shape` keys for email-like values, so a domain literal is published only when DP selects it), then
  regexes as in the default path. No language floor and no short-code value check.
- dependencies: Pearson from noisy sums of values clipped to the DP range and scaled to [-1, 1] (n, sums,
  squares, and cross products, each in units of 1/1024; sensitivity `1024 * sqrt(6) * m`); Cramér's V from a
  noisy contingency table over the selected top values plus `other` and null (sensitivity `m`), with pair cells
  read from it and capped by the published marginals; temporal pairs from noisy paired and ordered counts and a
  fixed log grid of lags (sensitivity `sqrt(3) * m`). The pair-cell grid rules do not apply.
- relationships: foreign keys to DP keys, with a noisy count of child key values missing from the parent
  (sensitivity `m_parent + m_child` when both tables share the unit, else the larger) and a noisy fan-out
  histogram on a fixed grid (sensitivity `m_parent + sqrt(2) * m_child`, or the larger of `m_parent` and
  `sqrt(2) * m_child`).

Structural rules stay: no literals for direct identifiers, secrets, free text, or PII-policy columns, and no key
literals; unit, key, and foreign-key columns get literal-free patterns without email domains. Statistics listed in
`OMITTED` are not released in dp mode.

Nothing data-dependent decides which statistics are released or how the budget is split, except charged DP outputs:
columns are classified from their names and the explicit PII policy only (`classify_by_name`), never from a data
sample, and `pii_precision` heuristics are off. Keys, foreign keys, histogram grids, and the statistics a later
family releases may depend on earlier noisy outputs (post-processing); family budgets are fixed before each family
runs, so the guarantee is the requested `(epsilon, delta)` in the worst case.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Context, Decimal
from typing import Any

import pyspark
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window

from dbldatagen_profiler.dp import FAMILIES, Accountant, NoiseSource, Selection
from dbldatagen_profiler.engines.spark import engine, patterns
from dbldatagen_profiler.features import enabled
from dbldatagen_profiler.model import (
    SPEC_VERSION,
    BooleanStats,
    ColumnProfile,
    DependenceMethod,
    Dependency,
    DistinctCount,
    DpAccounting,
    DpRealized,
    DpRelease,
    DpUnit,
    EngineInfo,
    FamilyBudget,
    FanOutStats,
    Histogram,
    KeyCandidate,
    LengthStats,
    LogicalType,
    NumericStats,
    PairCell,
    Pattern,
    PrivacyPolicy,
    Profile,
    Quantile,
    Relationship,
    RepetitionBucket,
    Semantic,
    Sensitivity,
    StringStats,
    TableProfile,
    TemporalPair,
    TemporalStats,
    ValueFrequency,
    ValueTreatment,
)
from dbldatagen_profiler.model.profile import DP_PEARSON_SCALE, dp_sensitivity
from dbldatagen_profiler.pii.detect import classify_by_name
from dbldatagen_profiler.pii.policy import PiiPolicy, profile_statistics_allowed


OMITTED = (
    "numeric top_values (numeric_fidelity)",
    "text composition (text_composition)",
    "relationship conditioning",
    "quasi-identifier sets",
    "composite (two-column) keys",
    "nested child statistics: children carry their schema only, with null_fraction 0",
    "coarse alphanumeric pattern level and short-code value lists",
    "sample-based PII detection: columns are classified by name and the PII policy only",
    "pii_precision heuristics",
)
"""Statistic kinds the dp path does not release yet; recorded in `privacy.accounting.omitted`."""

_ZERO_WIDTH = 2.0**-20
_LOG_OFFSET = 21
_MAX_OCTAVE = 63
_COARSE_BINS = tuple(range(-(_MAX_OCTAVE + _LOG_OFFSET), _MAX_OCTAVE + _LOG_OFFSET + 1))
_RANGE_Z = 4.0
_EDGE_Z = 4.0
_FINE_BINS = 128
_ROWS_PER_BIN_Z = 8.0
_MAX_UNIT_BINS = 64
_LINEAR_MAX_RATIO = 16.0
_FANOUT_MAX = 2**20
_FANOUT_LINEAR = 16
_FANOUT_SPLIT = 2
_LAG_SPLIT = 4
_LAG_MAX_OCTAVE = 62
_PEARSON_SCALE = DP_PEARSON_SCALE
_KEY_Z = 3.0
_ROWS_WEIGHT = 10.0
_MIN_COVERAGE = 0.95
_REPETITION_OCTAVES = 31
_OTHER = "\x00other"
_NULL = "\x00null"
_SHAPE = "F|"
_DOMAIN = "D|"


@dataclass
class _Column:
    """Per-column state collected across the families."""

    schema: T.StructField
    semantic: Semantic | None
    numeric_allowed: bool
    literals_allowed: bool
    nulls: int = 0
    true_count: int | None = None
    distinct: int | None = None
    distinct_sigma: float = 0.0
    null_sigma: float = 0.0
    range: tuple[float, float] | None = None
    numeric: NumericStats | None = None
    temporal: TemporalStats | None = None
    length: LengthStats | None = None
    top_values: list[tuple[str, int]] = field(default_factory=list)
    patterns: list[Pattern] | None = None
    repetition: list[RepetitionBucket] | None = None


@dataclass
class _Table:
    """Per-table state collected across the families."""

    name: str
    frame: DataFrame
    unit: DpUnit
    columns: dict[str, _Column]
    rows: int = 0
    rows_sigma: float = 0.0
    keys: list[str] = field(default_factory=list)
    references: set[str] = field(default_factory=set)
    dependencies: list[Dependency] = field(default_factory=list)
    temporal_pairs: list[TemporalPair] = field(default_factory=list)

    @property
    def m(self) -> int:
        """Most rows one unit contributes to this table."""
        return self.unit.max_rows

    def non_null(self, name: str) -> int:
        """Returns the noisy non-null count of a column."""
        return max(0, self.rows - self.columns[name].nulls)

    def withheld(self, name: str) -> bool:
        """Returns whether a column is a unit, key, or foreign-key column, which publishes no literal statistics."""
        return name == self.unit.column or name in self.keys or name in self.references


@dataclass(frozen=True)
class _Grid:
    """Histogram grid: bin `i` covers `[edges[i], edges[i + 1])`.

    `log` grids are uniform in the `_t` transform; `unit` grids have one bin per integer; grids with `split` have
    unit bins below `linear` (a power of two) and then `split` equal bins per octave.
    """

    edges: tuple[float, ...]
    log: bool = False
    unit: bool = False
    linear: int = 0
    split: int = 0

    @property
    def bins(self) -> int:
        return len(self.edges) - 1


def profile_tables_dp(
    tables: Mapping[str, DataFrame],
    *,
    privacy: PrivacyPolicy,
    detect_pii: bool,
    pii_policy: PiiPolicy | None,
    max_top_values: int,
    features: frozenset[str],
    key: bytes | None,
) -> Profile:
    """Profiles named Spark DataFrames in dp mode; see the module docstring for the mechanisms.

    Args:
        tables: DataFrames keyed by their profile table name.
        privacy: Privacy policy with `mode="dp"`, `epsilon`, and `delta`.
        detect_pii: Whether to detect sensitive semantics; without it, string values and email domains are not
            published and patterns are literal-free, as in the default path.
        pii_policy: Optional PII handling policy.
        max_top_values: Most `string.top_values` per column.
        features: Enabled feature groups. `identifier_statistics` adds repetition; the others (`pii_precision`
            included) change nothing in dp mode.
        key: Optional secret noise key of at least 32 bytes (default `os.urandom(32)`); never written to the profile.

    Returns:
        A strictly validated dp-mode profile.

    Raises:
        ValueError: If the policy is not a dp policy, carries accounting, or names unknown unit tables or columns.
    """
    if not privacy.is_dp or privacy.epsilon is None or privacy.delta is None:
        raise ValueError("profile_tables_dp requires privacy.mode='dp' with epsilon and delta")
    if privacy.accounting is not None:
        raise ValueError("privacy.accounting is written by the profiler; do not pass it in")
    units = _units(tables, privacy)
    noise = NoiseSource(key)
    with _bounded_frames(tables, units) as frames, _utc(frames):
        state = [_table_state(name, frames[name], units[name], detect_pii, pii_policy) for name in tables]
        plan = _Plan(state, privacy, detect_pii, enabled(features, "identifier_statistics"))
        accountant = Accountant(
            privacy.epsilon,
            privacy.delta,
            families=plan.families,
            selections=plan.selections,
            weights=(
                None
                if privacy.budget_weights is None
                else {item.family: item.weight for item in privacy.budget_weights}
            ),
        )
        if not accountant.funded("counts"):
            raise ValueError("privacy.budget_weights must give the counts family a positive weight")
        accountant.split("counts", plan.counts)
        for table in state:
            _release_counts(table, accountant, noise)
            table.keys = _dp_keys(table)
        relationships = _release_relationships(state, accountant, noise)
        _release_distributions(state, accountant, noise)
        _release_top_values(state, accountant, noise, privacy, detect_pii, max_top_values)
        _release_patterns(state, accountant, noise, detect_pii, pii_policy)
        if plan.repetition and accountant.funded("counts"):
            _release_repetition(state, plan.repetition, accountant, noise, pii_policy)
        _release_dependencies(state, accountant, noise, pii_policy)
    tables_out = [_table_profile(table, privacy, pii_policy) for table in state]
    tables_out = engine._suppress_key_literals(tables_out, relationships, max_top_values=max_top_values)
    accounting = DpAccounting(
        epsilon=privacy.epsilon,
        delta=privacy.delta,
        rho=accountant.rho,
        delta_conversion=accountant.delta_conversion,
        delta_selection=accountant.delta_selection,
        families=[
            FamilyBudget(family=family, weight=accountant.weights[family], rho=accountant.family_rho[family])
            for family in FAMILIES
            if family in accountant.family_rho
        ],
        units=list(units.values()),
        releases=[DpRelease(**vars(release)) for release in accountant.releases],
        omitted=[*OMITTED],
        realized=DpRealized(rho=accountant.rho_spent, epsilon=accountant.epsilon_spent, delta=accountant.delta_spent),
    )
    result = Profile(
        spec_version=SPEC_VERSION,
        created_at=datetime.now(timezone.utc),
        engine=EngineInfo(name="pyspark", version=pyspark.__version__),
        privacy=privacy.model_copy(update={"accounting": accounting}),
        tables=tables_out,
        relationships=relationships or None,
        substitution_domains=engine._relationship_domains(relationships) or None,
    )
    return Profile.model_validate(result.model_dump(), context={"strict": True})


def _units(tables: Mapping[str, DataFrame], privacy: PrivacyPolicy) -> dict[str, DpUnit]:
    """Returns each table's privacy unit, checking that unit columns exist and are scalar."""
    caps = privacy.unit_caps()
    unknown = sorted(set(caps) - set(tables))
    if unknown:
        raise ValueError(f"privacy.unit_columns names unknown tables {unknown}")
    units: dict[str, DpUnit] = {}
    for name, frame in tables.items():
        if name not in caps:
            units[name] = DpUnit(table=name)
            continue
        column, cap = caps[name]
        types = {item.name: item.dataType for item in frame.schema.fields}
        if column not in types:
            raise ValueError(f"privacy.unit_columns[{name!r}] names unknown column {column!r}")
        if isinstance(types[column], (T.ArrayType, T.MapType, T.StructType)):
            raise ValueError(f"privacy.unit_columns[{name!r}] must be a scalar column")
        units[name] = DpUnit(table=name, column=column, max_rows=cap)
    return units


@contextmanager
def _bounded_frames(tables: Mapping[str, DataFrame], units: Mapping[str, DpUnit]) -> Iterator[dict[str, DataFrame]]:
    """Yields each table with at most `max_rows` rows per non-null unit value, persisted while profiling."""
    frames: dict[str, DataFrame] = {}
    persisted: list[DataFrame] = []
    try:
        for name, frame in tables.items():
            unit = units[name]
            if unit.column is None:
                frames[name] = frame
                continue
            bounded = bound_contributions(frame, unit.column, unit.max_rows).persist()
            persisted.append(bounded)
            frames[name] = bounded
        yield frames
    finally:
        for frame in persisted:
            frame.unpersist()


def bound_contributions(frame: DataFrame, column: str, max_rows: int) -> DataFrame:
    """Keeps at most `max_rows` rows per non-null value of `column`, chosen deterministically from the row contents.

    Rows are ranked within each unit by `xxhash64` of their hashable columns, then by their JSON text, so the kept
    rows depend only on that unit's rows. Rows with a null unit value are each their own unit and are all kept.
    """
    hashable = [F.col(_quoted(item.name)) for item in frame.schema.fields if not isinstance(item.dataType, T.MapType)]
    whole = F.to_json(F.struct(*(F.col(_quoted(item.name)) for item in frame.schema.fields)))
    rank = F.row_number().over(Window.partitionBy(F.col(_quoted(column))).orderBy(F.xxhash64(*hashable), whole))
    unit = F.col(_quoted(column))
    kept = frame.where(unit.isNotNull()).withColumn("__dp_rank", rank).where(F.col("__dp_rank") <= max_rows)
    return kept.drop("__dp_rank").unionByName(frame.where(unit.isNull()))


def _quoted(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


@contextmanager
def _utc(frames: Mapping[str, DataFrame]) -> Iterator[None]:
    with engine._utc_session_time_zones(frames.values()):
        yield


def _table_state(
    name: str,
    frame: DataFrame,
    unit: DpUnit,
    detect_pii: bool,
    pii_policy: PiiPolicy | None,
) -> _Table:
    """Classifies a table's columns by name and decides, from the structural PII rules, which may carry statistics.

    Classification reads the schema only (`classify_by_name`), never data, so which statistics a column gets, the
    plan, and the budget split depend on the schema and the public policy alone.
    """
    semantics = classify_by_name(frame.schema) if detect_pii else {}
    columns: dict[str, _Column] = {}
    for item in frame.schema.fields:
        semantic = semantics.get(item.name)
        numeric_allowed, literals_allowed = _structural_rules(name, item, semantic, semantics, pii_policy)
        columns[item.name] = _Column(
            schema=item,
            semantic=semantic,
            numeric_allowed=numeric_allowed and item.name != unit.column,
            literals_allowed=literals_allowed and item.name != unit.column,
        )
    return _Table(name=name, frame=frame, unit=unit, columns=columns)


def _structural_rules(
    table: str,
    item: T.StructField,
    semantic: Semantic | None,
    semantics: Mapping[str, Semantic],
    pii_policy: PiiPolicy | None,
) -> tuple[bool, bool]:
    """Returns whether a column may publish numeric or temporal literals, and string values.

    Numeric literals: runs the default path's `_protect_column` on a probe column, so dp mode applies the same
    rule (and raises the same error for a policy that loosens the privacy floor). String values: the default path's
    rule, no values for direct identifiers, secrets, free text, or columns a non-keep PII rule covers.
    """
    probe = ColumnProfile(
        name=item.name,
        logical_type=LogicalType.INT32,
        source_type="probe",
        nullable=True,
        null_fraction=0.0,
        numeric=NumericStats(quantiles=[Quantile(q=0.5, value=0)]),
    )
    protected = engine._protect_column(
        probe,
        table=table,
        path=item.name,
        semantics=semantics,
        pii_policy=pii_policy,
        pii_precision=False,
    )
    numeric_allowed = protected.numeric is not None and protected.numeric.quantiles is not None
    literals_allowed = not (
        semantic is not None and semantic.sensitivity.value in engine._LITERAL_SENSITIVITIES
    ) and not engine._pii_policy_covers(f"{table}.{item.name}", semantic, pii_policy)
    return numeric_allowed, literals_allowed


def _kind(data_type: T.DataType) -> str:
    """Returns the statistic kind of a top-level column type."""
    if isinstance(data_type, T.BooleanType):
        return "boolean"
    if isinstance(data_type, engine._NUMERIC_TYPES):
        return "numeric"
    if isinstance(data_type, engine._temporal_types()):
        return "temporal"
    if isinstance(data_type, engine._string_types()):
        return "string"
    if isinstance(data_type, (T.ArrayType, T.MapType)):
        return "collection"
    return "other"


class _Plan:
    """Schema-level plan: the families a run may release and the statistics of the `counts` family.

    The other families split their budget when they run, from what earlier families published (keys, foreign
    keys, selected top values, DP ranges); adaptive choices on DP outputs are post-processing. The plan's
    `selections` is an upper bound on the partition-selection releases, so the selection delta is never overspent.
    """

    def __init__(self, tables: Sequence[_Table], privacy: PrivacyPolicy, detect_pii: bool, repetition: bool) -> None:
        self.counts: list[tuple[str, float]] = []
        self.repetition: list[tuple[_Table, str]] = []
        families = {"counts"}
        selections = 0
        enumerations = privacy.enumerations != ValueTreatment.SUPPRESSED
        for table in tables:
            self.counts.append((f"{table.name}:rows", _ROWS_WEIGHT))
            for name, column in table.columns.items():
                kind = _kind(column.schema.dataType)
                if column.schema.nullable and not isinstance(column.schema.dataType, T.NullType):
                    self.counts.append((f"{table.name}.{name}:nulls", 1.0))
                if kind == "boolean":
                    self.counts.append((f"{table.name}.{name}:true", 1.0))
                if kind in {"numeric", "temporal", "string"}:
                    self.counts.append((f"{table.name}.{name}:distinct", 1.0))
                if (kind in {"numeric", "temporal"} and column.numeric_allowed) or kind in {"string", "collection"}:
                    families.add("distributions")
                if kind == "string":
                    if detect_pii and enumerations and column.literals_allowed:
                        families.add("top_values")
                        selections += 1
                    if not engine._is_free_text(column.semantic):
                        families.add("patterns")
                        selections += 1
                if (
                    repetition
                    and name != table.unit.column
                    and isinstance(column.schema.dataType, (*engine._string_types(), T.IntegerType, T.LongType))
                ):
                    self.repetition.append((table, name))
                    self.counts.append((f"{table.name}.{name}:repetition", 1.0))
            if _dependency_candidates(table):
                families.add("dependencies")
        if _relationship_candidates(tables, {table.name: _key_name_columns(table) for table in tables}):
            families.add("relationships")
        self.families = families
        self.selections = selections


def _key_name_columns(table: _Table) -> list[str]:
    return [
        name
        for name, column in table.columns.items()
        if engine._single_key_candidate_name(name)
        and _kind(column.schema.dataType) in {"numeric", "temporal", "string"}
    ]


def _dependency_candidates(table: _Table) -> bool:
    kinds = [_kind(column.schema.dataType) for column in table.columns.values()]
    ordered = sum(kind in {"numeric", "temporal"} for kind in kinds)
    categorical = sum(kind in {"string", "boolean"} for kind in kinds)
    return ordered >= 2 or categorical >= 2


def _sensitivity(table: _Table, mechanism: str, parent: _Table | None = None) -> float:
    """Returns a mechanism's L2 sensitivity from the shared mechanism table (`DP_MECHANISMS`)."""
    return dp_sensitivity(mechanism, table.unit, parent.unit if parent is not None else None)


def _gaussian(accountant: Accountant, name: str, table: _Table, mechanism: str, parent: _Table | None = None) -> float:
    """Releases a fixed-domain statistic through the accountant and returns its noise scale."""
    return accountant.gaussian(
        name,
        _sensitivity(table, mechanism, parent),
        table=table.name,
        mechanism=mechanism,
        parent_table=parent.name if parent is not None else None,
    )


def _select(accountant: Accountant, name: str, table: _Table, mechanism: str) -> Selection:
    """Releases a partition-selection statistic; one unit touches at most `m` keys with at most `m` rows each."""
    return accountant.select(
        name, _sensitivity(table, mechanism), table=table.name, mechanism=mechanism, max_keys=table.m, max_count=table.m
    )


def _release(noise: NoiseSource, label: str, sigma: float, values: Sequence[int]) -> list[int]:
    """Adds one discrete Gaussian draw to each count."""
    return [value + draw for value, draw in zip(values, noise.gaussian(label, sigma, len(values)), strict=True)]


# ----------------------------------------------------------------------------------------------------------- counts


def _count_expressions(table: _Table) -> tuple[list[Column], list[tuple[str, str, str]]]:
    """Returns the count aggregates of a table and, per aggregate, its alias, release name, and column."""
    frame = table.frame
    expressions: list[Column] = [F.count(F.lit(1)).alias("rows")]
    names: list[tuple[str, str, str]] = [("rows", f"{table.name}:rows", "")]
    for index, (name, column) in enumerate(table.columns.items()):
        value = frame[_quoted(name)]
        kind = _kind(column.schema.dataType)
        if column.schema.nullable and not isinstance(column.schema.dataType, T.NullType):
            expressions.append(F.count(F.when(value.isNull(), 1)).alias(f"n{index}"))
            names.append((f"n{index}", f"{table.name}.{name}:nulls", name))
        if kind == "boolean":
            expressions.append(F.count(F.when(value, 1)).alias(f"t{index}"))
            names.append((f"t{index}", f"{table.name}.{name}:true", name))
        if kind in {"numeric", "temporal", "string"}:
            expressions.append(F.countDistinct(value).alias(f"d{index}"))
            names.append((f"d{index}", f"{table.name}.{name}:distinct", name))
    return expressions, names


def _release_counts(table: _Table, accountant: Accountant, noise: NoiseSource) -> None:
    """Releases the row count and each column's null, true, and distinct counts, all with sensitivity `m`."""
    frame = table.frame
    expressions, names = _count_expressions(table)
    values: dict[str, Any] = {}
    for start in range(0, len(expressions), engine._AGGREGATE_COLUMNS_PER_CHUNK):
        values.update(
            engine._collect_aggregate(frame, expressions[start : start + engine._AGGREGATE_COLUMNS_PER_CHUNK])
        )
    for alias, release, name in names:
        sigma = _gaussian(accountant, release, table, release.rsplit(":", 1)[1])
        noisy = _release(noise, release, sigma, [int(values[alias])])[0]
        if alias == "rows":
            table.rows, table.rows_sigma = max(0, noisy), sigma
        elif alias.startswith("n"):
            table.columns[name].nulls, table.columns[name].null_sigma = max(0, noisy), sigma
        elif alias.startswith("t"):
            table.columns[name].true_count = max(0, noisy)
        else:
            table.columns[name].distinct, table.columns[name].distinct_sigma = max(0, noisy), sigma
    for name, column in table.columns.items():
        if isinstance(column.schema.dataType, T.NullType):
            column.nulls = table.rows
        column.nulls = min(column.nulls, table.rows)
        if column.distinct is not None:
            column.distinct = min(column.distinct, table.non_null(name))


def _dp_keys(table: _Table) -> list[str]:
    """Returns single-column keys decided from the noisy counts: post-processing, no extra budget.

    A key-named column qualifies when its noisy null count is within `_KEY_Z` standard deviations of 0 and its
    noisy distinct count within `_KEY_Z` standard deviations of the noisy non-null count.
    """
    keys = []
    for name in _key_name_columns(table):
        column = table.columns[name]
        if column.distinct is None or table.rows <= 0:
            continue
        if column.schema.nullable and column.nulls > _KEY_Z * column.null_sigma:
            continue
        spread = math.sqrt(column.distinct_sigma**2 + table.rows_sigma**2 + column.null_sigma**2)
        if column.distinct >= table.non_null(name) - _KEY_Z * spread:
            keys.append(name)
    keys.sort(key=lambda name: (engine._key_priority(table.name, [name]), name))
    return keys[: engine._MAX_KEY_CANDIDATES]


# ----------------------------------------------------------------------------------------------------- relationships


def _relationship_candidates(
    tables: Sequence[_Table], keys: Mapping[str, list[str]]
) -> list[tuple[_Table, str, _Table, str]]:
    """Returns name- and type-matched (child, child column, parent, parent key) candidates, as the default path."""
    shims = {table.name: _shim(table) for table in tables}
    found = []
    for parent in tables:
        for parent_column in keys[parent.name]:
            for child in tables:
                if child is parent:
                    continue
                match = engine._matching_child_columns(shims[child.name], parent.name, [parent_column])
                if match is None:
                    continue
                child_type = child.columns[match[0]].schema.dataType
                if engine._relationship_types_compatible(child_type, parent.columns[parent_column].schema.dataType):
                    found.append((child, match[0], parent, parent_column))
    return sorted(found, key=lambda item: (item[0].name, item[1], item[2].name, item[3]))


def _shim(table: _Table) -> TableProfile:
    """Returns a schema-only table profile for the default path's name matching."""
    return TableProfile(
        name=table.name,
        row_count=0,
        columns=[
            ColumnProfile(name=name, logical_type=LogicalType.NULL, source_type="", nullable=True, null_fraction=0.0)
            for name in table.columns
        ],
    )


def _fanout_grid() -> _Grid:
    edges: list[float] = [float(value) for value in range(_FANOUT_LINEAR + 1)]
    edges += _octave_edges(_FANOUT_LINEAR, _FANOUT_MAX, _FANOUT_SPLIT)[1:]
    return _Grid(tuple(edges), linear=_FANOUT_LINEAR, split=_FANOUT_SPLIT)


def _release_relationships(tables: Sequence[_Table], accountant: Accountant, noise: NoiseSource) -> list[Relationship]:
    """Releases each candidate foreign key's orphan key count and fan-out histogram; keeps those with high coverage."""
    candidates = _relationship_candidates(tables, {table.name: table.keys for table in tables})
    if not accountant.funded("relationships"):
        candidates = []
    labels = [f"{child.name}.{column}->{parent.name}.{key}" for child, column, parent, key in candidates]
    accountant.split(
        "relationships", [item for label in labels for item in ((f"{label}:orphans", 0.3), (f"{label}:fan_out", 0.7))]
    )
    grid = _fanout_grid()
    relationships = []
    for (child, column, parent, key), label in zip(candidates, labels, strict=True):
        child_keys = child.frame.select(F.col(_quoted(column)).alias("k")).where(F.col("k").isNotNull())
        parent_keys = parent.frame.select(F.col(_quoted(key)).alias("k")).where(F.col("k").isNotNull()).distinct()
        orphans = child_keys.distinct().join(parent_keys, "k", "left_anti").count()
        fanout = (
            parent_keys.join(child_keys.groupBy("k").count(), "k", "left")
            .select(_bin(F.coalesce(F.col("count"), F.lit(0)).cast("double"), grid).alias("b"))
            .groupBy("b")
            .count()
            .collect()
        )
        sigma = _gaussian(accountant, f"{label}:orphans", child, "orphans", parent)
        noisy_orphans = max(0, _release(noise, f"{label}:orphans", sigma, [orphans])[0])
        counts = [0] * grid.bins
        for row in fanout:
            counts[int(row["b"])] += int(row["count"])
        fan_sigma = _gaussian(accountant, f"{label}:fan_out", child, "fan_out", parent)
        histogram = _clean(_release(noise, f"{label}:fan_out", fan_sigma, counts), fan_sigma)
        distinct = child.columns[column].distinct or 0
        coverage = 1.0 - min(1.0, noisy_orphans / distinct) if distinct else 0.0
        if coverage < _MIN_COVERAGE or child.non_null(column) <= 0:
            continue
        child.references.add(column)
        parent.references.add(key)
        relationships.append(
            Relationship(
                child_table=child.name,
                child_columns=[column],
                parent_table=parent.name,
                parent_columns=[key],
                coverage=coverage,
                fan_out=_fan_out(histogram, grid),
            )
        )
    return relationships


def _fan_out(counts: list[int], grid: _Grid) -> FanOutStats | None:
    summary = _summary(counts, grid)
    if summary is None:
        return None
    low, high, mean, stddev, quantile = summary
    return FanOutStats(
        min=max(0, math.floor(low)),
        max=max(0, math.ceil(high) - 1),
        mean=max(0.0, mean),
        stddev=stddev,
        quantiles=[Quantile(q=q, value=max(0, round(quantile(q)))) for q in engine._QUANTILE_GRID],
    )


# ----------------------------------------------------------------------------------------------------- distributions


def _t(value: float) -> float:
    """Monotone signed log transform: `sign(x) * (log2|x| + 21)` beyond 2**-20, linear inside (-1, 1)."""
    if abs(value) < _ZERO_WIDTH:
        return value / _ZERO_WIDTH
    return math.copysign(math.log2(abs(value)) + _LOG_OFFSET, value)


def _t_inverse(value: float) -> float:
    if abs(value) < 1:
        return value * _ZERO_WIDTH
    return math.copysign(2.0 ** (abs(value) - _LOG_OFFSET), value)


def _spark_t(value: Column) -> Column:
    magnitude = F.abs(value)
    return F.when(magnitude < _ZERO_WIDTH, value / _ZERO_WIDTH).otherwise(
        F.signum(value) * (F.log2(magnitude) + _LOG_OFFSET)
    )


def _coarse_bin(value: Column) -> Column:
    """Returns the fixed signed-octave bin of a value: 0 near zero, else `sign * (octave + 21)` clamped to +-84."""
    magnitude = F.abs(value)
    octave = F.least(F.greatest(F.floor(F.log2(magnitude)), F.lit(-20)), F.lit(_MAX_OCTAVE))
    return F.when(magnitude < _ZERO_WIDTH, F.lit(0)).otherwise(F.signum(value) * (octave + _LOG_OFFSET)).cast("int")


def _coarse_t_bounds(bin_index: int) -> tuple[float, float]:
    """Returns the `_t` interval of a coarse bin."""
    if bin_index > 0:
        return float(bin_index), float(bin_index + 1)
    if bin_index < 0:
        return float(bin_index - 1), float(bin_index)
    return -1.0, 1.0


def _octave_edges(start: int, stop: int, split: int) -> list[float]:
    """Returns edges from `start` to `stop` (powers of two) with each octave split into `split` equal bins."""
    edges: list[float] = [float(start)]
    low = start
    while low < stop:
        step = low / split
        edges.extend(low + step * part for part in range(1, split + 1))
        low *= 2
    return edges


def _bin(value: Column, grid: _Grid) -> Column:
    """Returns the grid bin of a value, clamping values outside the grid into its outer bins; null stays null."""
    return F.when(value.isNotNull(), _bin_index(value, grid))


def _bin_index(value: Column, grid: _Grid) -> Column:
    last = F.lit(grid.bins - 1)
    if grid.split:
        octave = F.floor(F.log2(value))
        within = F.greatest(F.floor((value / F.pow(F.lit(2.0), octave) - 1.0) * grid.split), F.lit(0))
        offset = grid.linear + grid.split * (octave - int(math.log2(grid.linear))) + within
        index = F.when(value < grid.linear, F.greatest(F.floor(value), F.lit(0))).otherwise(offset)
        return F.least(index, last).cast("int")
    if grid.unit:
        return F.least(F.greatest(F.floor(value - grid.edges[0]), F.lit(0)), last).cast("int")
    low, high = grid.edges[0], grid.edges[-1]
    position = _spark_t(value) if grid.log else value
    index = F.floor((position - low) / (high - low) * grid.bins)
    return F.least(F.greatest(index, F.lit(0)), last).cast("int")


def _clean(noisy: Sequence[int], sigma: float) -> list[int]:
    """Post-processes noisy bin counts: counts below `sigma` become 0, and so do the outermost bins until one
    reaches `_EDGE_Z * sigma`, so noise in empty tail bins does not invent extremes."""
    counts = [count if count >= sigma else 0 for count in noisy]
    strong = [index for index, count in enumerate(counts) if count >= _EDGE_Z * sigma]
    if not strong:
        return [0] * len(counts)
    return [count if strong[0] <= index <= strong[-1] else 0 for index, count in enumerate(counts)]


def _summary(
    counts: Sequence[int], grid: _Grid
) -> tuple[float, float, float, float | None, Callable[[float], float]] | None:
    """Returns (low, high, mean, stddev, quantile function) of a post-processed histogram, or None when empty.

    Low and high are the outer edges of the outermost non-empty bins. Values are interpolated linearly within a bin,
    in `_t` space for log grids.
    """
    total = sum(counts)
    occupied = [index for index, count in enumerate(counts) if count > 0]
    if total <= 0 or not occupied:
        return None
    first, last = occupied[0], occupied[-1]

    def to_x(position: float) -> float:
        return _t_inverse(position) if grid.log else position

    def quantile(q: float) -> float:
        if q <= 0:
            return to_x(grid.edges[first])
        if q >= 1:
            return to_x(grid.edges[last + 1])
        target = q * total
        seen = 0.0
        for index in range(first, last + 1):
            count = counts[index]
            if count and seen + count >= target:
                fraction = (target - seen) / count
                left, right = grid.edges[index], grid.edges[index + 1]
                return to_x(left + fraction * (right - left))
            seen += count
        return to_x(grid.edges[last + 1])

    if grid.unit:
        points = [grid.edges[index] for index in range(grid.bins)]
    else:
        points = [to_x((grid.edges[index] + grid.edges[index + 1]) / 2) for index in range(grid.bins)]
    mean = sum(count * point for count, point in zip(counts, points, strict=True)) / total
    variance = sum(count * (point - mean) ** 2 for count, point in zip(counts, points, strict=True))
    stddev = math.sqrt(variance / (total - 1)) if total > 1 else None
    return to_x(grid.edges[first]), to_x(grid.edges[last + 1]), mean, stddev, quantile


def _value(column: Column, data_type: T.DataType) -> Column:
    """Returns the finite double a distribution uses: the value, epoch days for dates, or epoch seconds."""
    return engine._pearson_value(column, data_type)


def _bins_for(table: _Table, name: str, sigma: float) -> int:
    """Returns a histogram's bin count from the noisy non-null count: about `_ROWS_PER_BIN_Z * sigma` rows per bin,
    between 2 and `_FINE_BINS`. Uses only DP outputs and the public noise scale, so it is post-processing."""
    return max(2, min(_FINE_BINS, math.floor(table.non_null(name) / (_ROWS_PER_BIN_Z * sigma))))


def _grid_between(x_low: float, x_high: float, data_type: T.DataType | None, bins: int) -> _Grid:
    """Returns a grid of `bins` bins over a DP range: unit bins for integral types (dates included) spanning at most
    `min(bins, 64)` values, else bins uniform in value when the range has one sign and spans at most a factor of 16,
    else uniform in the signed log transform `_t`. `data_type=None` never uses unit bins."""
    integral = (T.ByteType, T.ShortType, T.IntegerType, T.LongType, T.DateType)
    if data_type is not None and isinstance(data_type, integral):
        first, last = math.ceil(x_low), math.ceil(x_high) - 1
        if 0 <= last - first < min(bins, _MAX_UNIT_BINS):
            return _Grid(tuple(float(value) for value in range(first, last + 2)), unit=True)
    if x_high <= x_low:
        x_high = x_low + max(abs(x_low) * 1e-9, _ZERO_WIDTH)
    same_sign = x_low >= 0 or x_high <= 0
    ratio = max(abs(x_low), abs(x_high)) / max(min(abs(x_low), abs(x_high)), _ZERO_WIDTH)
    if same_sign and ratio <= _LINEAR_MAX_RATIO:
        step = (x_high - x_low) / bins
        return _Grid((*(x_low + step * index for index in range(bins)), x_high))
    t_low, t_high = _t(x_low), _t(x_high)
    step = (t_high - t_low) / bins
    return _Grid((*(t_low + step * index for index in range(bins)), t_high), log=True)


@dataclass(frozen=True)
class _Ordered:
    """One ordered quantity released by the three-stage histogram: a column's values, or its lengths."""

    name: str
    label: str
    value: Column
    data_type: T.DataType
    weight: float


def _release_distributions(tables: Sequence[_Table], accountant: Accountant, noise: NoiseSource) -> None:
    """Releases DP ranges and histograms for numeric and temporal values, and for string and collection lengths."""
    planned: list[tuple[_Table, _Ordered]] = []
    for table in tables:
        for name, column in table.columns.items():
            kind = _kind(column.schema.dataType)
            value = table.frame[_quoted(name)]
            if kind in {"numeric", "temporal"} and column.numeric_allowed and not table.withheld(name):
                quantity = _Ordered(
                    name, f"{table.name}.{name}", _value(value, column.schema.dataType), column.schema.dataType, 2.0
                )
                planned.append((table, quantity))
            elif kind in {"string", "collection"}:
                size = F.length(value) if kind == "string" else F.size(value)
                length = F.when(value.isNotNull(), size.cast("double"))
                planned.append((table, _Ordered(name, f"{table.name}.{name}:length", length, T.IntegerType(), 1.0)))
    if not accountant.funded("distributions"):
        planned = []
    accountant.split(
        "distributions",
        [
            (f"{quantity.label}:{stage}", quantity.weight * share)
            for _, quantity in planned
            for stage, share in (("range", 0.25), ("support", 0.25), ("shape", 0.5))
        ],
    )
    for table in tables:
        quantities = [quantity for owner, quantity in planned if owner is table]
        if quantities:
            _release_ordered(table, quantities, accountant, noise)


def _grouped_bins(frame: DataFrame, entries: Sequence[Column]) -> dict[int, dict[int, int]]:
    """Counts `(c, b)` items of an exploded array of structs in one job: column position to bin to rows."""
    if not entries:
        return {}
    rows = (
        frame.select(F.explode(F.array(*entries)).alias("e"))
        .select("e.*")
        .where(F.col("b").isNotNull())
        .groupBy("c", "b")
        .count()
        .collect()
    )
    found: dict[int, dict[int, int]] = {}
    for row in rows:
        found.setdefault(int(row["c"]), {})[int(row["b"])] = int(row["count"])
    return found


def _release_ordered(table: _Table, quantities: list[_Ordered], accountant: Accountant, noise: NoiseSource) -> None:
    """Releases three histograms per quantity: fixed octaves (DP range), bins over that range (DP support), and the
    published bins (unit bins for narrow integers) over the support. Later grids use only earlier DP outputs."""
    frame = table.frame
    coarse = _grouped_bins(
        frame, [F.struct(F.lit(i).alias("c"), _coarse_bin(item.value).alias("b")) for i, item in enumerate(quantities)]
    )
    grids: dict[int, _Grid] = {}
    for index, item in enumerate(quantities):
        label = f"{item.label}:range"
        sigma = _gaussian(accountant, label, table, "range")
        counts = coarse.get(index, {})
        noisy = _release(noise, label, sigma, [counts.get(bin_index, 0) for bin_index in _COARSE_BINS])
        surviving = [
            bin_index for bin_index, count in zip(_COARSE_BINS, noisy, strict=True) if count >= _RANGE_Z * sigma
        ]
        if surviving:
            low, high = _coarse_t_bounds(surviving[0])[0], _coarse_t_bounds(surviving[-1])[1]
            bins = _bins_for(
                table, item.name, accountant.preview(f"{item.label}:support", _sensitivity(table, "support"))
            )
            grids[index] = _grid_between(_t_inverse(low), _t_inverse(high), None, bins)
    for stage in ("support", "shape"):
        targets = sorted(grids)
        found = _grouped_bins(
            frame,
            [
                F.struct(F.lit(position).alias("c"), _bin(quantities[index].value, grids[index]).alias("b"))
                for position, index in enumerate(targets)
            ],
        )
        for position, index in enumerate(targets):
            item = quantities[index]
            label = f"{item.label}:{stage}"
            sigma = _gaussian(accountant, label, table, stage)
            grid = grids.pop(index)
            counts = found.get(position, {})
            histogram = _clean(_release(noise, label, sigma, [counts.get(b, 0) for b in range(grid.bins)]), sigma)
            occupied = [b for b, count in enumerate(histogram) if count > 0]
            if not occupied:
                continue
            if stage == "shape":
                _set_result(table.columns[item.name], item, histogram, grid)
                continue
            low, high = grid.edges[occupied[0]], grid.edges[occupied[-1] + 1]
            if grid.log:
                low, high = _t_inverse(low), _t_inverse(high)
            bins = _bins_for(table, item.name, accountant.preview(f"{item.label}:shape", _sensitivity(table, "shape")))
            grids[index] = _grid_between(low, high, item.data_type, bins)


def _set_result(column: _Column, item: _Ordered, counts: list[int], grid: _Grid) -> None:
    if not item.label.endswith(":length"):
        _set_distribution(column, counts, grid)
        return
    summary = _summary(counts, grid)
    if summary is not None:
        low, high, mean, stddev, _ = summary
        column.length = LengthStats(
            min=max(0, math.floor(low)),
            max=max(0, math.ceil(high) - 1),
            mean=max(0.0, mean),
            stddev=stddev,
        )


def _set_distribution(column: _Column, counts: list[int], grid: _Grid) -> None:
    summary = _summary(counts, grid)
    if summary is None:
        return
    low, high, mean, stddev, quantile = summary
    column.range = (low, high)
    data_type = column.schema.dataType
    if isinstance(data_type, engine._temporal_types()):
        positions = engine._QUANTILE_GRID
        column.temporal = TemporalStats(
            min=_encode_temporal(low, data_type),
            max=_encode_temporal(max(low, high - (1 if grid.unit else 0)), data_type),
            quantiles=[Quantile(q=q, value=_encode_temporal(quantile(q), data_type)) for q in positions],
        )
        return
    histogram = None
    quantiles: list[Quantile] | None = None
    if grid.unit:
        occupied = [index for index, count in enumerate(counts) if count > 0]
        first, last = occupied[0], occupied[-1]
        edges = [int(grid.edges[index]) for index in range(first, last + 1)]
        histogram = Histogram(
            edges=[_encode_number(value, data_type) for value in [*edges, edges[-1]]],
            counts=counts[first : last + 1],
        )
        high = float(edges[-1])
    else:
        quantiles = [Quantile(q=q, value=_encode_number(quantile(q), data_type)) for q in engine._NUMERIC_QUANTILE_GRID]
    column.numeric = NumericStats(
        min=_encode_number(low, data_type),
        max=_encode_number(high, data_type),
        mean=engine._finite_float(mean),
        stddev=engine._finite_float(stddev) if stddev is not None else None,
        quantiles=quantiles,
        histogram=histogram,
    )


_INTEGER_LIMITS: dict[type[T.DataType], int] = {T.ByteType: 7, T.ShortType: 15, T.IntegerType: 31, T.LongType: 63}


def _encode_number(value: float, data_type: T.DataType) -> int | float | str:
    """Encodes a post-processed number for the column's logical type, clamped into the type's range."""
    bits = _INTEGER_LIMITS.get(type(data_type))
    if bits is not None:
        number = max(-(2**bits), min(2**bits - 1, round(value)))
        return str(number) if isinstance(data_type, T.LongType) else number
    if isinstance(data_type, T.DecimalType):
        bound = Decimal(10) ** (data_type.precision - data_type.scale) - Decimal(1).scaleb(-data_type.scale)
        exact = Decimal(repr(value)).quantize(Decimal(1).scaleb(-data_type.scale), context=Context(prec=80))
        number = min(bound, max(-bound, exact))
        return format(number, "f")
    if isinstance(data_type, T.FloatType):
        return max(-3.4e38, min(3.4e38, float(f"{value:.12g}")))
    return float(f"{value:.12g}")


def _encode_temporal(value: float, data_type: T.DataType) -> str:
    """Encodes epoch days (dates), seconds of the day (times), or epoch seconds (timestamps) as an ISO literal."""
    if isinstance(data_type, T.DateType):
        days = max(-719_162, min(2_932_896, round(value)))
        return engine._encode_temporal_key(days, data_type)
    if isinstance(data_type, engine._time_types()):
        return engine._encode_temporal_key(max(0, min(86_399_999_999, round(value * 1_000_000))), data_type)
    micros = max(-62_135_596_800_000_000, min(253_402_300_799_000_000, round(value * 1_000_000)))
    return engine._encode_temporal_key(micros, data_type)


# --------------------------------------------------------------------------------------------------- top values


def _release_top_values(
    tables: Sequence[_Table],
    accountant: Accountant,
    noise: NoiseSource,
    privacy: PrivacyPolicy,
    detect_pii: bool,
    max_top_values: int,
) -> None:
    """Selects frequent values by DP partition selection and publishes their noisy counts."""
    if not detect_pii or privacy.enumerations == ValueTreatment.SUPPRESSED or not accountant.funded("top_values"):
        accountant.split("top_values", [])
        return
    targets = [
        (table, name)
        for table in tables
        for name, column in table.columns.items()
        if _kind(column.schema.dataType) == "string" and column.literals_allowed and not table.withheld(name)
    ]
    accountant.split("top_values", [(f"{table.name}.{name}:top_values", 1.0) for table, name in targets])
    for table in tables:
        names = [name for owner, name in targets if owner is table]
        if not names:
            continue
        selections = {
            name: _select(accountant, f"{table.name}.{name}:top_values", table, "top_values") for name in names
        }
        found = _key_counts(
            table.frame,
            [(table.frame[_quoted(name)].cast("string"), selections[name].min_count) for name in names],
        )
        for index, name in enumerate(names):
            selection = selections[name]
            counts = found.get(index, {})
            noisy = noise.keyed(f"{table.name}.{name}:top_values", selection.sigma, sorted(counts))
            chosen = sorted(
                (
                    (value, counts[value] + draw)
                    for value, draw in noisy.items()
                    if counts[value] + draw > selection.threshold
                ),
                key=lambda item: (-item[1], item[0]),
            )[:max_top_values]
            table.columns[name].top_values = chosen


def _key_counts(frame: DataFrame, targets: Sequence[tuple[Column, int]]) -> dict[int, dict[str, int]]:
    """Counts the non-null keys of each expression in one job, keeping keys with at least its minimum count."""
    if not targets:
        return {}
    entries = [F.struct(F.lit(index).alias("c"), key.alias("k")) for index, (key, _) in enumerate(targets)]
    minimums = F.array(*(F.lit(minimum) for _, minimum in targets))
    rows = (
        frame.select(F.explode(F.array(*entries)).alias("e"))
        .select("e.*")
        .where(F.col("k").isNotNull())
        .groupBy("c", "k")
        .count()
        .where(F.col("count") >= F.element_at(minimums, F.col("c") + 1))
        .collect()
    )
    found: dict[int, dict[str, int]] = {}
    for row in rows:
        found.setdefault(int(row["c"]), {})[str(row["k"])] = int(row["count"])
    return found


# ------------------------------------------------------------------------------------------------------ patterns


def _shape_key(value: Column, domains: bool) -> Column:
    """Returns the partition key of a value: `D|domain@signature` for emails when domains may be literal, else
    `F|signature`, or null for values longer than `patterns.MAX_VALUE_LENGTH` or with more than `patterns.MAX_RUNS`
    runs."""
    signature = F.translate(value, *patterns._SIGNATURES[patterns.FINE])
    runs = F.length(F.regexp_replace(signature, patterns._REPEATS, "$1"))
    eligible = (F.length(value) <= patterns.MAX_VALUE_LENGTH) & (runs <= patterns.MAX_RUNS)
    key = F.concat(F.lit(_SHAPE), signature)
    if domains:
        domain = F.substring_index(value, "@", -1)
        email = (F.size(F.split(value, "@")) == 2) & domain.rlike("^[A-Za-z0-9.-]+$")
        key = F.when(email, F.concat(F.lit(_DOMAIN), domain, F.lit("@"), signature)).otherwise(key)
    return F.when(eligible, key)


def _shapes(selected: Mapping[str, int]) -> list[patterns.Shape]:
    """Builds pattern shapes from selected partition keys and their noisy counts."""
    fine: dict[str, int] = {}
    shapes: list[patterns.Shape] = []
    for key, count in sorted(selected.items()):
        if key.startswith(_SHAPE):
            canonical = patterns._canonical(patterns.FINE, key[len(_SHAPE) :])
            fine[canonical] = fine.get(canonical, 0) + count
            continue
        domain, signature = key[len(_DOMAIN) :].split("@", 1)
        lengths_text, _, tokens = patterns._canonical(patterns.FINE, signature).split(";", 2)
        cut = tokens.index("@")
        lengths = tuple(int(n) for n in lengths_text.split(",")[:cut])
        shapes.append(
            patterns.Shape(
                level=patterns.FINE, tokens=tokens[:cut], low=lengths, high=lengths, count=count, domain=domain
            )
        )
    return patterns._merge_keys(patterns.FINE, fine, 1) + shapes


def _release_patterns(
    tables: Sequence[_Table],
    accountant: Accountant,
    noise: NoiseSource,
    detect_pii: bool,
    pii_policy: PiiPolicy | None,
) -> None:
    """Selects shape keys by DP partition selection over rows outside the selected top values, then builds regexes."""
    targets = [
        (table, name)
        for table in tables
        for name, column in table.columns.items()
        if _kind(column.schema.dataType) == "string"
        and not engine._is_free_text(column.semantic)
        and accountant.funded("patterns")
    ]
    accountant.split("patterns", [(f"{table.name}.{name}:patterns", 1.0) for table, name in targets])
    for table in tables:
        names = [name for owner, name in targets if owner is table]
        if not names:
            continue
        expressions = []
        settings = {}
        for name in names:
            column = table.columns[name]
            reference = f"{table.name}.{name}"
            # Unit, key, and foreign-key columns are identifiers: their patterns carry no literal characters and no
            # literal email domain, whatever their name or PII classification.
            withheld = table.withheld(name)
            protected = withheld or engine._literal_free(reference, column.semantic, pii_policy)
            domains = detect_pii and not withheld and not engine._policy_covered(reference, column.semantic, pii_policy)
            settings[name] = (not detect_pii or "." in name or protected, domains)
            value = table.frame[_quoted(name)].cast("string")
            excluded = [item for item, _ in column.top_values]
            if excluded:
                value = F.when(~value.isin(excluded), value)
            selection = _select(accountant, f"{table.name}.{name}:patterns", table, "patterns")
            expressions.append((name, _shape_key(value, domains), selection))
        found = _key_counts(table.frame, [(key, selection.min_count) for _, key, selection in expressions])
        for index, (name, _, selection) in enumerate(expressions):
            counts = found.get(index, {})
            noisy = noise.keyed(f"{table.name}.{name}:patterns", selection.sigma, sorted(counts))
            selected = {
                key: counts[key] + draw for key, draw in noisy.items() if counts[key] + draw > selection.threshold
            }
            non_null = table.non_null(name)
            literal_free, domains = settings[name]
            emitted = (
                patterns.patterns_for(
                    _shapes(selected),
                    max(non_null, sum(selected.values())),
                    1,
                    literal_free=literal_free,
                    domains=domains,
                    language_floor=False,
                )
                if selected and non_null > 0
                else None
            )
            if emitted:
                table.columns[name].patterns = _within_remainder(emitted, table.columns[name], non_null)


def _within_remainder(emitted: list[Pattern], column: _Column, non_null: int) -> list[Pattern]:
    """Scales pattern coverage down so top values and patterns never cover more than every non-null value."""
    top_share = min(1.0, sum(count for _, count in column.top_values) / non_null) if non_null else 1.0
    total = sum(pattern.coverage for pattern in emitted)
    room = max(0.0, 1.0 - top_share)
    scale = min(1.0, room / total) if total > 0 else 0.0
    return [Pattern(regex=pattern.regex, coverage=pattern.coverage * scale) for pattern in emitted if scale > 0]


# ---------------------------------------------------------------------------------------------------- repetition


def _repetition_bucket(occurrences: Column) -> Column:
    """Returns the fixed occurrence bucket: 0 for 1, 1 for 2, 2 for 3-4, 3 for 5-8, ..., capped at 31."""
    return F.least(F.ceil(F.log2(occurrences.cast("double"))), F.lit(_REPETITION_OCTAVES)).cast("int")


def _release_repetition(
    tables: Sequence[_Table],
    planned: Sequence[tuple[_Table, str]],
    accountant: Accountant,
    noise: NoiseSource,
    pii_policy: PiiPolicy | None,
) -> None:
    """Releases distinct-value counts per occurrence bucket (sensitivity `sqrt(2) * m`) for eligible columns."""
    for table in tables:
        names = [
            name
            for owner, name in planned
            if owner is table
            and not table.withheld(name)
            and not table.columns[name].top_values
            and _histogram(table.columns[name]) is None
            and profile_statistics_allowed(pii_policy, f"{table.name}.{name}", table.columns[name].semantic)
        ]
        if not names:
            continue
        entries = F.explode(
            F.array(
                *(
                    F.struct(F.lit(i).alias("p"), table.frame[_quoted(name)].cast("string").alias("v"))
                    for i, name in enumerate(names)
                )
            )
        )
        rows = (
            table.frame.select(entries.alias("e"))
            .select("e.*")
            .where(F.col("v").isNotNull())
            .groupBy("p", "v")
            .count()
            .groupBy("p", _repetition_bucket(F.col("count")).alias("b"))
            .agg(F.count(F.lit(1)).alias("distinct"))
            .collect()
        )
        found: dict[int, dict[int, int]] = {}
        for row in rows:
            found.setdefault(int(row["p"]), {})[int(row["b"])] = int(row["distinct"])
        for index, name in enumerate(names):
            label = f"{table.name}.{name}:repetition"
            sigma = _gaussian(accountant, label, table, "repetition")
            counts = found.get(index, {})
            noisy = _clean(
                _release(noise, label, sigma, [counts.get(item, 0) for item in range(_REPETITION_OCTAVES + 1)]), sigma
            )
            table.columns[name].repetition = _repetition_buckets(noisy)


def _histogram(column: _Column) -> Histogram | None:
    return column.numeric.histogram if column.numeric is not None else None


def _repetition_buckets(counts: Sequence[int]) -> list[RepetitionBucket] | None:
    """Turns noisy per-bucket counts into contiguous buckets from 1; empty ranges merge into the next bucket."""
    buckets: list[RepetitionBucket] = []
    low = 1
    for index, count in enumerate(counts):
        high = 1 << index
        if count > 0:
            buckets.append(RepetitionBucket(min=low, max=high, distinct_count=count))
            low = high + 1
    if not buckets:
        return None
    last = buckets[-1]
    buckets[-1] = RepetitionBucket(min=last.min, max=None, distinct_count=last.distinct_count)
    return buckets


# -------------------------------------------------------------------------------------------------- dependencies


def _release_dependencies(
    tables: Sequence[_Table], accountant: Accountant, noise: NoiseSource, pii_policy: PiiPolicy | None
) -> None:
    """Releases Pearson, Cramér's V, and temporal-pair statistics."""
    funded = accountant.funded("dependencies")
    pearson = {table.name: _pearson_candidates(table) if funded else [] for table in tables}
    cramers = {table.name: _cramers_candidates(table, pii_policy) if funded else [] for table in tables}
    temporal = {table.name: _temporal_candidates(table) if funded else [] for table in tables}
    accountant.split(
        "dependencies",
        [
            *(
                (f"{table.name}:{kind}({left},{right})", 1.0)
                for table in tables
                for kind, pairs in (
                    ("pearson", pearson[table.name]),
                    ("cramers_v", cramers[table.name]),
                    ("temporal_pair", temporal[table.name]),
                )
                for left, right in pairs
            )
        ],
    )
    for table in tables:
        table.dependencies += _release_pearson(table, pearson[table.name], accountant, noise)
        table.dependencies += _release_cramers(table, cramers[table.name], accountant, noise)
        table.temporal_pairs = _release_temporal_pairs(table, temporal[table.name], accountant, noise)


def _pearson_candidates(table: _Table) -> list[tuple[str, str]]:
    return [
        (left, right)
        for left, right, _, _ in engine._pearson_pairs(table.frame)
        if table.columns[left].range is not None and table.columns[right].range is not None
    ]


def _release_pearson(
    table: _Table, pairs: Sequence[tuple[str, str]], accountant: Accountant, noise: NoiseSource
) -> list[Dependency]:
    if not pairs:
        return []
    frame = table.frame
    scale = _PEARSON_SCALE

    def unit(name: str) -> Column:
        low, high = table.columns[name].range or (0.0, 1.0)
        value = _value(frame[_quoted(name)], table.columns[name].schema.dataType)
        width = high - low if high > low else 1.0
        return F.least(F.greatest(F.lit(2.0) * (value - low) / width - 1.0, F.lit(-1.0)), F.lit(1.0))

    expressions = []
    for index, (left, right) in enumerate(pairs):
        u, v = unit(left), unit(right)
        paired = u.isNotNull() & v.isNotNull()

        def total(term: Column, alias: str, paired: Column = paired) -> Column:
            return F.sum(F.when(paired, F.round(term * scale).cast("long"))).alias(alias)

        expressions += [
            total(F.lit(1.0), f"n{index}"),
            total(u, f"u{index}"),
            total(v, f"v{index}"),
            total(u * u, f"uu{index}"),
            total(v * v, f"vv{index}"),
            total(u * v, f"uv{index}"),
        ]
    values = engine._collect_aggregate(frame, expressions)
    found = []
    for index, (left, right) in enumerate(pairs):
        label = f"{table.name}:pearson({left},{right})"
        sigma = _gaussian(accountant, label, table, "pearson")
        raw = [int(values[f"{part}{index}"] or 0) for part in ("n", "u", "v", "uu", "vv", "uv")]
        n, su, sv, suu, svv, suv = (item / scale for item in _release(noise, label, sigma, raw))
        denominator = (n * suu - su * su) * (n * svv - sv * sv)
        if n < 2 or denominator <= 0:
            continue
        value = (n * suv - su * sv) / math.sqrt(denominator)
        value = max(-1.0, min(1.0, value))
        if math.isfinite(value) and abs(value) <= engine._MAX_PEARSON_CORRELATION:
            found.append(Dependency(columns=(left, right), method=DependenceMethod.PEARSON, value=value))
    return found


def _categories(column: _Column) -> list[str] | None:
    if isinstance(column.schema.dataType, T.BooleanType):
        return ["false", "true"] if column.true_count is not None else None
    values = [value for value, _ in column.top_values]
    return values if len(values) >= 2 else None


def _cramers_candidates(table: _Table, pii_policy: PiiPolicy | None) -> list[tuple[str, str]]:
    semantics = {name: column.semantic for name, column in table.columns.items() if column.semantic is not None}
    quasi = {name for name, semantic in semantics.items() if semantic.sensitivity == Sensitivity.QUASI_IDENTIFIER}
    eligible = [
        (index, name, len(categories))
        for index, (name, column) in enumerate(table.columns.items())
        if (categories := _categories(column)) is not None
        and not engine._key_like_name(name)
        and not table.withheld(name)
        and not engine._withheld_from_dependence(name, table.name, semantics, pii_policy)
    ]
    ordered = sorted(
        (right[0] - left[0], left[0], left, right)
        for position, left in enumerate(eligible)
        for right in eligible[position + 1 :]
        if not {left[1], right[1]} <= quasi
    )
    return [
        (left[1], right[1]) if left[2] >= right[2] else (right[1], left[1])
        for _, _, left, right in ordered[: engine._MAX_CRAMERS_PAIRS]
    ]


def _release_cramers(
    table: _Table, pairs: Sequence[tuple[str, str]], accountant: Accountant, noise: NoiseSource
) -> list[Dependency]:
    if not pairs:
        return []
    frame = table.frame

    def category(name: str) -> Column:
        value = frame[_quoted(name)].cast("string")
        categories = _categories(table.columns[name]) or []
        known = (
            value
            if isinstance(table.columns[name].schema.dataType, T.BooleanType)
            else F.when(value.isin(categories), value)
        )
        return F.when(value.isNull(), F.lit(_NULL)).otherwise(F.coalesce(known, F.lit(_OTHER)))

    entries = F.explode(
        F.array(
            *(
                F.struct(F.lit(i).alias("p"), category(left).alias("l"), category(right).alias("r"))
                for i, (left, right) in enumerate(pairs)
            )
        )
    )
    rows = frame.select(entries.alias("e")).select("e.*").groupBy("p", "l", "r").count().collect()
    observed: dict[int, dict[tuple[str, str], int]] = {}
    for row in rows:
        observed.setdefault(int(row["p"]), {})[(row["l"], row["r"])] = int(row["count"])
    measured = []
    tables_by_pair = {}
    for index, (left, right) in enumerate(pairs):
        label = f"{table.name}:cramers_v({left},{right})"
        sigma = _gaussian(accountant, label, table, "cramers_v")
        domain = [
            (a, b)
            for a in [*(_categories(table.columns[left]) or []), _OTHER, _NULL]
            for b in [*(_categories(table.columns[right]) or []), _OTHER, _NULL]
        ]
        counts = observed.get(index, {})
        noisy = _release(noise, label, sigma, [counts.get(cell, 0) for cell in domain])
        cells = {cell: max(0, count) for cell, count in zip(domain, noisy, strict=True)}
        tables_by_pair[index] = cells
        value = engine._cramers_v({cell: count for cell, count in cells.items() if _NULL not in cell and count > 0})
        if value is not None and value >= engine._MIN_CRAMERS_V:
            measured.append((value, index))
    used: set[str] = set()
    chosen = []
    for value, index in sorted(measured, key=lambda item: (-item[0], item[1])):
        if used.isdisjoint(pairs[index]):
            used.update(pairs[index])
            chosen.append((index, value))
    return [
        Dependency(
            columns=pairs[index],
            method=DependenceMethod.CRAMERS_V,
            value=value,
            **_pair_cells(table, pairs[index], tables_by_pair[index]),
        )
        for index, value in sorted(chosen)
    ]


def _pair_cells(table: _Table, pair: tuple[str, str], cells: Mapping[tuple[str, str], int]) -> dict[str, Any]:
    """Returns pair cells between published top values, capped so no cell exceeds a published marginal."""
    left, right = (table.columns[name] for name in pair)
    if not (left.top_values and right.top_values) or not (
        _kind(left.schema.dataType) == _kind(right.schema.dataType) == "string"
    ):
        return {}
    remaining: dict[tuple[int, str], int] = {}
    for side, (name, column) in enumerate(zip(pair, (left, right), strict=True)):
        present = round(table.rows * (1.0 - _null_fraction(table, name)))
        frequencies = _frequencies(column, table.non_null(name))
        for value, frequency in frequencies:
            remaining[(side, value)] = round(present * frequency)
    published = []
    budget = table.rows
    for (a, b), count in sorted(cells.items(), key=lambda item: (-item[1], item[0])):
        if (0, a) not in remaining or (1, b) not in remaining:
            continue
        kept = min(count, remaining[(0, a)], remaining[(1, b)], budget)
        if kept < 1:
            continue
        remaining[(0, a)] -= kept
        remaining[(1, b)] -= kept
        budget -= kept
        published.append(PairCell(left_value=a, right_value=b, count=kept))
    if not published:
        return {}
    return {"pair_cells": published, "pair_residual_count": budget}


def _temporal_candidates(table: _Table) -> list[tuple[str, str]]:
    temporal = [
        (index, name)
        for index, (name, column) in enumerate(table.columns.items())
        if isinstance(column.schema.dataType, engine._temporal_types())
    ]
    ordered = sorted(
        (
            (right_index - left_index, left_index, left, right)
            for left_index, left in temporal
            for right_index, right in temporal
            if left_index < right_index
        ),
        key=lambda item: (item[0], item[1]),
    )[: engine._MAX_TEMPORAL_PAIRS]
    return [(left, right) for _, _, left, right in ordered]


def _lag_grid() -> _Grid:
    return _Grid((0.0, *_octave_edges(1, 2**_LAG_MAX_OCTAVE, _LAG_SPLIT)), linear=1, split=_LAG_SPLIT)


def _release_temporal_pairs(
    table: _Table, pairs: Sequence[tuple[str, str]], accountant: Accountant, noise: NoiseSource
) -> list[TemporalPair]:
    if not pairs:
        return []
    frame = table.frame
    grid = _lag_grid()
    expressions: list[Column] = []
    entries = []
    for index, (left_name, right_name) in enumerate(pairs):
        left, right = frame[_quoted(left_name)], frame[_quoted(right_name)]
        paired = left.isNotNull() & right.isNotNull()
        ordered = paired & (right >= left)
        lag = F.unix_micros(right.cast("timestamp")) - F.unix_micros(left.cast("timestamp"))
        expressions += [F.count(F.when(paired, 1)).alias(f"p{index}"), F.count(F.when(ordered, 1)).alias(f"o{index}")]
        entries.append(F.struct(F.lit(index).alias("c"), F.when(ordered, _bin(lag.cast("double"), grid)).alias("b")))
    totals = engine._collect_aggregate(frame, expressions)
    lags = _grouped_bins(frame, entries)
    found = []
    for index, (left_name, right_name) in enumerate(pairs):
        label = f"{table.name}:temporal_pair({left_name},{right_name})"
        sigma = _gaussian(accountant, label, table, "temporal_pair")
        counts = lags.get(index, {})
        noisy = _release(
            noise,
            label,
            sigma,
            [int(totals[f"p{index}"]), int(totals[f"o{index}"])] + [counts.get(item, 0) for item in range(grid.bins)],
        )
        paired_count = max(0, min(noisy[0], table.rows))
        ordered_count = max(0, min(noisy[1], paired_count))
        summary = _summary(_clean(noisy[2:], sigma), grid)
        if not paired_count or ordered_count / paired_count < engine._MIN_TEMPORAL_ORDERING or summary is None:
            continue
        quantile = summary[4]
        found.append(
            TemporalPair(
                columns=(left_name, right_name),
                paired_count=paired_count,
                ordering_fraction=ordered_count / paired_count,
                lag_quantiles=[Quantile(q=q, value=max(0, round(quantile(q)))) for q in engine._QUANTILE_GRID[1:-1]],
            )
        )
    return found


# -------------------------------------------------------------------------------------------------------- output


def _null_fraction(table: _Table, name: str) -> float:
    column = table.columns[name]
    if not column.schema.nullable:
        return 0.0
    return min(1.0, column.nulls / table.rows) if table.rows else 0.0


def _frequencies(column: _Column, non_null: int) -> list[tuple[str, float]]:
    total = max(non_null, sum(count for _, count in column.top_values), 1)
    return [(value, count / total) for value, count in column.top_values]


def _schema_column(item: T.StructField) -> ColumnProfile:
    """Returns a schema-only column profile, with schema-only children."""
    data_type = item.dataType
    children = None
    if isinstance(data_type, T.StructType):
        children = [_schema_column(child) for child in data_type.fields]
    elif isinstance(data_type, T.ArrayType):
        children = [_schema_column(T.StructField("element", data_type.elementType, data_type.containsNull))]
    elif isinstance(data_type, T.MapType):
        children = [
            _schema_column(T.StructField("key", data_type.keyType, False)),
            _schema_column(T.StructField("value", data_type.valueType, data_type.valueContainsNull)),
        ]
    attributes: dict[str, Any] = {
        "name": item.name,
        "logical_type": engine._logical_type(data_type),
        "source_type": data_type.simpleString(),
        "nullable": item.nullable,
        "null_fraction": 0.0,
        "children": children,
    }
    if isinstance(data_type, T.DecimalType):
        attributes.update(precision=data_type.precision, scale=data_type.scale)
    return ColumnProfile(**attributes)


def _published_semantic(semantic: Semantic | None) -> Semantic | None:
    if semantic is None:
        return None
    return Semantic(pii_class=semantic.pii_class, sensitivity=semantic.sensitivity, confidence=1.0, evidence=[])


def _table_profile(table: _Table, privacy: PrivacyPolicy, pii_policy: PiiPolicy | None) -> TableProfile:
    suppress_extremes = privacy.extremes == ValueTreatment.SUPPRESSED
    columns = []
    for name, column in table.columns.items():
        updates: dict[str, Any] = {"null_fraction": _null_fraction(table, name)}
        kind = _kind(column.schema.dataType)
        if column.distinct is not None:
            floor = max(len(column.top_values), 1 if table.non_null(name) > 0 else 0)
            updates["distinct_count"] = DistinctCount(value=max(column.distinct, floor), exact=False)
        if column.repetition is not None:
            updates["repetition"] = column.repetition
        if kind == "boolean" and column.true_count is not None:
            updates["boolean"] = BooleanStats(true_fraction=min(1.0, column.true_count / max(table.non_null(name), 1)))
        if column.numeric is not None:
            updates["numeric"] = _without_extremes(column.numeric) if suppress_extremes else column.numeric
        if column.temporal is not None:
            updates["temporal"] = _without_extremes(column.temporal) if suppress_extremes else column.temporal
        if kind == "string":
            top_values = [
                ValueFrequency(value=value, frequency=frequency)
                for value, frequency in _frequencies(column, table.non_null(name))
            ]
            updates["string"] = StringStats(
                length=column.length, patterns=column.patterns, top_values=top_values or None
            )
        if kind == "collection" and column.length is not None:
            updates["collection_length"] = column.length
        profile = _schema_column(column.schema).model_copy(update=updates)
        profile = engine._protect_column(
            profile,
            table=table.name,
            path=name,
            semantics={name: column.semantic} if column.semantic is not None else {},
            pii_policy=pii_policy,
            pii_precision=False,
        )
        columns.append(profile.model_copy(update={"semantic": _published_semantic(column.semantic)}))
    primary = KeyCandidate(columns=[table.keys[0]], confidence=1.0) if table.keys else None
    unique = [KeyCandidate(columns=[name], confidence=1.0) for name in table.keys[1:]]
    return TableProfile(
        name=table.name,
        row_count=table.rows,
        columns=columns,
        primary_key=primary,
        unique_keys=unique or None,
        dependencies=table.dependencies or None,
        temporal_pairs=table.temporal_pairs or None,
    )


def _without_extremes(stats: NumericStats | TemporalStats) -> Any:  # noqa: ANN401
    update: dict[str, Any] = {
        "min": None,
        "max": None,
        "quantiles": [q for q in stats.quantiles or [] if 0.0 < q.q < 1.0] or None,
    }
    if isinstance(stats, NumericStats) and stats.histogram is not None:
        update["histogram"] = stats.histogram.model_copy(update={"generalized_outer_edges": True})
    return stats.model_copy(update=update)
