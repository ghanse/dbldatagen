"""Baseline PySpark profiling engine."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
from decimal import Context, Decimal
from fractions import Fraction
from itertools import combinations
from math import isfinite, sqrt
from typing import Any, cast

import pyspark
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window

from dbldatagen_profiler.engines.spark import patterns
from dbldatagen_profiler.engines.spark.composition import with_composition
from dbldatagen_profiler.engines.spark.conditioning import condition_relationships, key_columns
from dbldatagen_profiler.features import enabled, normalize_features
from dbldatagen_profiler.model import (
    BASE_SPEC_VERSION,
    COMPOSITION_SPEC_VERSION,
    BooleanStats,
    ColumnProfile,
    DependenceMethod,
    Dependency,
    DistinctCount,
    EngineInfo,
    FanOutStats,
    Histogram,
    KeyCandidate,
    LengthStats,
    LogicalType,
    NumericStats,
    NumericValueFrequency,
    PairCell,
    Pattern,
    PrivacyPolicy,
    Profile,
    Quantile,
    QuasiIdentifierSet,
    Relationship,
    RepetitionBucket,
    Semantic,
    Sensitivity,
    StringStats,
    SubstitutionDomain,
    TableProfile,
    TemporalPair,
    TemporalStats,
    ValueFrequency,
    ValueTreatment,
    canonicalize_iso_fraction,
)
from dbldatagen_profiler.model.profile import QUANTILE_INTERVALS, interval_holds_k
from dbldatagen_profiler.pii.detect import analyze_table, is_address_component_name, is_address_component_word
from dbldatagen_profiler.pii.policy import PiiAction, PiiPolicy, profile_statistics_allowed


# Spark session is forced to UTC; date_format emits a fixed microsecond fraction so Python
# 3.10 consumers never see Spark's cast-to-string odd-length fractions (e.g. ".79144").
_TIMESTAMP_FORMAT = "yyyy-MM-dd'T'HH:mm:ss.SSSSSS"


_VALUE = "__profile_value"
_NUMERIC_TYPES = (
    T.ByteType,
    T.ShortType,
    T.IntegerType,
    T.LongType,
    T.FloatType,
    T.DoubleType,
    T.DecimalType,
)
_TEMPORAL_TYPES = (T.DateType, T.TimestampType)
_LITERAL_FREE = frozenset({"direct_identifier", "secret", "free_text"})

_INTEGER_BITS: dict[type[T.DataType], int] = {T.ByteType: 7, T.ShortType: 15, T.IntegerType: 31, T.LongType: 63}

# A fixed, deterministic grid gives the sampler useful tail and quartile shape without
# making each aggregate sketch unnecessarily large. Spark documents accuracy as an
# inverse relative-error bound; 10,000 therefore targets 1e-4 rank error.
_QUANTILE_GRID = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
# Numeric columns get a denser grid so piecewise-linear reconstruction keeps mixture modes,
# heavy tails, and wide ranges. Both grids are thinned per column to k rows per interval.
_NUMERIC_QUANTILE_STEPS = 100
_NUMERIC_QUANTILE_GRID = tuple(step / _NUMERIC_QUANTILE_STEPS for step in range(_NUMERIC_QUANTILE_STEPS + 1))
# Tables with more numeric columns than this keep at most every fifth dense knot (a 1/20 grid),
# which bounds profile growth on wide tables to about 1.6x the 11-point grid.
_DENSE_QUANTILE_MAX_COLUMNS = 50
_WIDE_TABLE_QUANTILE_WIDTH = 0.05
_QUANTILE_ACCURACY = 10_000
_HISTOGRAM_MAX_DISTINCT = 64
_NUMERIC_TOP_VALUES_MAX_DISTINCT = 1024
DEFAULT_MAX_TOP_VALUES = 100
_MAX_LITERAL_STRING_COLUMNS = 16
_MIN_CATEGORICAL_COVERAGE_NUMERATOR = 9
_MIN_CATEGORICAL_COVERAGE_DENOMINATOR = 10
_LITERAL_SENSITIVITIES = frozenset({"direct_identifier", "secret", "free_text"})

# Wide categorical levels: levels with 17 to 50 eligible string columns admit top values pairwise; each admitted
# pair, and each Cramér's V pair at its worst-case coupling, may assign at most half of the frozen guard's 0.01
# copy-rate margin to real cells below k. Wider levels keep a product-of-cardinalities budget. The profiler also
# keeps already-emitted k-safe string top_values on low-cardinality categorical FK children into small lookup
# tables (not PKs; allowlisted lookup concept names on both sides; neither side id/key-like; every emitted value
# categorical-shaped; PII floors still clear sensitive columns). Lexical shape alone cannot tell "France" from
# "Alice", so FK vocab stays suppressed unless the whole parent and child key names equal an allowlist entry.
_CATEGORICAL_LOOKUP_CONCEPTS = frozenset(
    {
        "country",
        "region",
        "state",
        "province",
        "currency",
        "language",
        "locale",
        "status",
        "category",
        "type",
        "segment",
        "channel",
        "tier",
        "department",
    }
)
# Category labels only: letters, spaces, and basic punctuation — no digits (so C1042 / A-17 / UUIDs fail closed).
_CATEGORICAL_SHAPED_VALUE = re.compile(r"^(?=.*[A-Za-z])[A-Za-z \-'.&,/]+$")
_NUMERIC_FIDELITY = "numeric_fidelity"
# percentile_approx goes through double, which holds 15 significant decimal digits exactly. With numeric_fidelity,
# wider decimals on the deterministic path take exact nearest-rank quantiles from their sorted values instead.
_DOUBLE_EXACT_DIGITS = 15
_MAX_PAIRWISE_STRING_COLUMNS = 50
_MAX_COPY_RATE_EXCESS = Fraction(1, 100)
_MAX_PAIRWISE_SUB_K_MASS = _MAX_COPY_RATE_EXCESS / 2
_PAIR_COUNT_PAIRS_PER_CHUNK = 300
# Each wide-level candidate is counted against at most this many partners that its marginals cannot prove safe;
# a candidate with more is not admitted. Pair counting per level is bounded by 50 * 49 / 2 + 50 * 16 = 2,025 pairs,
# at most seven 300-pair scans of the cached level frame.
_MAX_PARTNERS_PER_CANDIDATE = 16
_MAX_CRAMERS_PAIRS = 32
_MIN_CRAMERS_V = 0.1
_RESIDUAL = object()

# Spark 4.1 ApproxTopK is exact when every observed distinct value fits in the
# tracked set. Null is an item, so reserve one slot beyond the 64-value ceiling.
_APPROX_TOP_K_VERSION = (4, 1)
_NUMERIC_APPROX_TOP_K_ITEMS = _NUMERIC_TOP_VALUES_MAX_DISTINCT + 1
_APPROX_TOP_K_ITEMS = _HISTOGRAM_MAX_DISTINCT + 1
_FOLD_VALUE_COUNTS_CACHE: dict[int, bool] = {}

# Spark merges floating-point partial sums and percentile_approx sketches in task-completion
# order, so distributed moments and quantiles can vary between runs. Columns with at most this
# many non-null values get them from one task over the input coalesced to a single partition and
# sorted; the cap bounds that single-task sort's time and memory on wide tables.
_DETERMINISTIC_MAX_VALUES = 1_000_000

# Pearson pairs are selected in increasing schema-index distance, then by the
# left index. This puts adjacent columns first and caps wide-table aggregate
# growth deterministically instead of constructing every possible pair.
_MAX_PEARSON_PAIRS = 64
_MAX_TEMPORAL_PAIRS = 64
_MIN_TEMPORAL_ORDERING = 0.99
_MAX_PEARSON_CORRELATION = 0.999

# Keep wide-table aggregate plans small enough for Spark to optimize and codegen
# efficiently. Each chunk is evaluated independently in schema order.
_AGGREGATE_COLUMNS_PER_CHUNK = 25

# Discovery is deliberately name-led and bounded. Exact verification prevents
# documented-but-false identifiers from becoming keys, while the cap prevents
# wide schemas from producing a quadratic number of Spark jobs.
_MAX_KEY_CANDIDATES = 16
_MAX_COMPOSITE_COLUMNS = 2
_UNIQUE_NAME_CANDIDATES = frozenset({"country", "country_code", "email", "session_token", "sku", "uuid", "valid_from"})


def profile_tables(
    tables: Mapping[str, DataFrame],
    *,
    privacy: PrivacyPolicy | None = None,
    detect_pii: bool = True,
    pii_policy: PiiPolicy | None = None,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
    features: Iterable[str] | None = None,
    dp_key: bytes | None = None,
) -> Profile:
    """Profiles named Spark DataFrames.

    Args:
        tables: DataFrames keyed by their profile table name.
        privacy: Optional privacy policy applied to emitted literals. With `mode="dp"` the profile is differentially
            private instead; see `dbldatagen_profiler.engines.spark.dp`.
        detect_pii: Whether to detect sensitive semantics and quasi-identifiers (default true).
        pii_policy: Optional PII handling policy.
        max_top_values: Most `string.top_values` per column (default 100). Only columns with at most this many
            distinct values are eligible, every value needs `privacy.min_value_count` rows, and the values must cover
            at least 90% of the column.
        features: Optional set of feature-group names to enable (see ``dbldatagen_profiler.features``).
        dp_key: Optional secret key (at least 32 bytes) for dp-mode noise, to reproduce a dp profile; the default is
            `os.urandom(32)`. Never written to the profile. Only valid with `privacy.mode="dp"`. Do not reuse a key
            across different datasets: shared noise cancels between profiles and breaks the guarantee.

    Returns:
        A validated profile containing every input table.

    Raises:
        ValueError: If no tables are supplied, `max_top_values` is below 1, a feature name is unknown, or `dp_key` is
            given without dp mode.
    """
    if not tables:
        raise ValueError("at least one table is required")
    if max_top_values < 1:
        raise ValueError("max_top_values must be at least 1")
    features = normalize_features(features)
    numeric_fidelity = enabled(features, _NUMERIC_FIDELITY)
    if pii_policy is not None:
        references = {f"{table}.{path}" for table, frame in tables.items() for path in _schema_paths(frame.schema)}
        pii_policy.validate_columns(references)
    policy = privacy or PrivacyPolicy()
    if policy.is_dp:
        from dbldatagen_profiler.engines.spark.dp import profile_tables_dp  # noqa: PLC0415

        return profile_tables_dp(
            tables,
            privacy=policy,
            detect_pii=detect_pii,
            pii_policy=pii_policy,
            max_top_values=max_top_values,
            features=features,
            key=dp_key,
        )
    if dp_key is not None:
        raise ValueError("dp_key requires privacy.mode='dp'")
    with _utc_session_time_zones(tables.values()):
        pii_precision = enabled(features, "pii_precision")
        analyses = (
            {name: analyze_table(frame, precision=pii_precision) for name, frame in tables.items()}
            if detect_pii
            else {}
        )
        profiled_tables = [
            _profile_table(
                name,
                frame,
                policy,
                analyses.get(name),
                pii_policy,
                emit_string_values=detect_pii,
                emit_numeric_values=numeric_fidelity,
                max_top_values=max_top_values,
                numeric_fidelity=numeric_fidelity,
                pii_precision=pii_precision and detect_pii,
            )
            for name, frame in tables.items()
        ]
        keyed_tables = _discover_keys(tables, profiled_tables)
        relationships = _discover_relationships(tables, keyed_tables, policy)
        published = _suppress_key_literals(
            keyed_tables,
            relationships,
            max_top_values=max_top_values,
        )
        relationships = condition_relationships(tables, published, relationships, policy)
        if enabled(features, "identifier_statistics"):
            keys = _key_references(published, relationships)
            published = [
                _with_repetition(tables[table.name], table, keys[table.name], policy, pii_policy) for table in published
            ]
        if enabled(features, "text_composition"):
            published = [with_composition(tables[table.name], table, policy, pii_policy) for table in published]
        result = Profile(
            spec_version=(
                COMPOSITION_SPEC_VERSION
                if any(column.string and column.string.composition for table in published for column in table.columns)
                else BASE_SPEC_VERSION
            ),
            created_at=datetime.now(timezone.utc),
            engine=EngineInfo(name="pyspark", version=pyspark.__version__),
            privacy=policy,
            tables=published,
            relationships=relationships or None,
            substitution_domains=_relationship_domains(relationships) or None,
        )
        return Profile.model_validate(result.model_dump(), context={"strict": True})


def _relationship_domains(relationships: list[Relationship]) -> list[SubstitutionDomain]:
    """Returns canonical transitive substitution domains for discovered foreign keys."""
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            first, second = sorted((left_root, right_root))
            parent[second] = first

    for relationship in relationships:
        for child, parent_column in zip(relationship.child_columns, relationship.parent_columns, strict=True):
            union(f"{relationship.child_table}.{child}", f"{relationship.parent_table}.{parent_column}")
    groups: dict[str, list[str]] = {}
    for reference in parent:
        groups.setdefault(find(reference), []).append(reference)
    return [
        SubstitutionDomain(name=members[0], columns=members)
        for members in sorted((sorted(members) for members in groups.values()), key=lambda members: members[0])
    ]


def profile_dataframe(
    name: str,
    df: DataFrame,
    *,
    privacy: PrivacyPolicy | None = None,
    detect_pii: bool = True,
    pii_policy: PiiPolicy | None = None,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
    features: Iterable[str] | None = None,
    dp_key: bytes | None = None,
) -> Profile:
    """Profiles one Spark DataFrame.

    Args:
        name: Profile table name.
        df: Spark DataFrame to profile.
        privacy: Optional privacy policy applied to emitted literals.
        detect_pii: Whether to detect sensitive semantics and quasi-identifiers (default true).
        pii_policy: Optional PII handling policy.
        max_top_values: Most `string.top_values` per column; see `profile_tables`.
        features: Optional set of feature-group names to enable (see ``dbldatagen_profiler.features``).
        dp_key: Optional secret dp-mode noise key; see `profile_tables`.

    Returns:
        A validated single-table profile.
    """
    return profile_tables(
        {name: df},
        privacy=privacy,
        detect_pii=detect_pii,
        pii_policy=pii_policy,
        max_top_values=max_top_values,
        features=features,
        dp_key=dp_key,
    )


def _profile_table(
    name: str,
    df: DataFrame,
    privacy: PrivacyPolicy,
    analysis: tuple[dict[str, Any], list[tuple[list[str], float, int]]] | None,
    pii_policy: PiiPolicy | None,
    emit_string_values: bool = True,
    emit_numeric_values: bool = False,
    aggregate_columns_per_chunk: int = _AGGREGATE_COLUMNS_PER_CHUNK,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
    numeric_fidelity: bool = False,
    pii_precision: bool = False,
) -> TableProfile:
    semantics, quasi_sets = analysis or ({}, [])
    pairs = _pearson_pairs(df)
    fields = df.schema.fields
    include_string_counts = emit_string_values and privacy.enumerations != ValueTreatment.SUPPRESSED
    string_targets = [
        (path, expr)
        for path, expr in patterns.string_paths(df.schema)
        if not _is_free_text(semantics.get(".".join(path)))
        and not (pii_precision and _vocabulary_only(path[-1], semantics.get(".".join(path))))
    ]
    count_shapes = (
        patterns.sketch_shape_counts if _fold_value_counts(df.sparkSession) else patterns.collect_shape_counts
    )
    values = _with_value_counts(
        df,
        [(f"c{index}", df[field.name], field.dataType) for index, field in enumerate(fields)],
        _collect_column_aggregates(
            df,
            aggregate_columns_per_chunk,
            include_string_counts=include_string_counts,
            include_numeric_counts=emit_numeric_values,
            max_top_values=max_top_values,
        ),
        privacy,
        include_strings=emit_string_values,
        include_numeric=emit_numeric_values,
        max_top_values=max_top_values,
    )
    support = [values[f"c{index}_non_null"] for index in range(len(fields))]
    values.update(
        _collect_order_sensitive_aggregates(
            df,
            [
                (
                    support[index],
                    *_order_sensitive_expressions(
                        df[field.name],
                        field.dataType,
                        index,
                        _exact_quantile_support(field.dataType, support[index], numeric_fidelity),
                    ),
                )
                for index, field in enumerate(fields)
            ]
            + [
                (
                    max(support[df.columns.index(left_name)], support[df.columns.index(right_name)]),
                    [left, right],
                    _pearson_expressions(left, right, pair_index),
                )
                for pair_index, (left_name, right_name, left, right) in enumerate(pairs)
            ],
        )
    )
    row_count = int(values["__row_count"])
    numeric_columns = sum(isinstance(field.dataType, _NUMERIC_TYPES) for field in df.schema.fields)
    quantile_width = _WIDE_TABLE_QUANTILE_WIDTH if numeric_columns > _DENSE_QUANTILE_MAX_COLUMNS else 0.0
    columns = [
        _column_from_aggregate(
            field,
            values,
            index,
            row_count,
            privacy,
            nested=False,
            df=df,
            quantile_width=quantile_width,
            emit_string_values=emit_string_values,
            emit_numeric_values=emit_numeric_values,
            max_top_values=max_top_values,
            numeric_fidelity=numeric_fidelity,
        )
        for index, field in enumerate(df.schema.fields)
    ]
    protected = [
        _protect_column(
            column,
            table=name,
            path=column.name,
            semantics=semantics,
            pii_policy=pii_policy,
            pii_precision=pii_precision,
        )
        for column in columns
    ]
    targets = [
        (path, expr, levels)
        for path, expr in string_targets
        if (levels := patterns.levels_for(patterns.column_at(protected, path), row_count, privacy.min_value_count))
    ]
    protected = _with_string_patterns(
        name,
        protected,
        row_count,
        privacy,
        semantics if analysis is not None else None,
        pii_policy,
        [(path, expr) for path, expr, _ in targets],
        count_shapes(df, [(expr, levels) for _, expr, levels in targets], privacy.min_value_count),
    )
    quasi = [
        QuasiIdentifierSet(columns=names, unique_fraction=unique, k_anonymity=k) for names, unique, k in quasi_sets
    ]
    dependencies = _dependencies_from_aggregate(pairs, values, privacy)
    temporal_pairs = _temporal_pairs(df, privacy)
    categorical = _cramers_pairs(df, values, name, semantics, pii_policy, quasi_sets, max_top_values)
    dependencies += _cramers_dependencies(
        categorical, _pair_counts(df, categorical), protected, row_count, privacy.min_value_count
    )
    return TableProfile(
        name=name,
        row_count=row_count,
        columns=protected,
        dependencies=dependencies or None,
        quasi_identifier_sets=quasi or None,
        temporal_pairs=temporal_pairs or None,
    )


def _temporal_pairs(df: DataFrame, privacy: PrivacyPolicy) -> list[TemporalPair]:
    """Returns bounded ordered temporal pairs with k-safe interior lag quantiles."""
    temporal = [
        (index, field.name, df[field.name])
        for index, field in enumerate(df.schema.fields)
        if isinstance(field.dataType, _temporal_types())
    ]
    candidates = sorted(
        (
            (right_index - left_index, left_index, left_name, right_name, left, right)
            for left_index, left_name, left in temporal
            for right_index, right_name, right in temporal
            if left_index < right_index
        ),
        key=lambda pair: (pair[0], pair[1]),
    )[:_MAX_TEMPORAL_PAIRS]
    if not candidates:
        return []
    expressions: list[Column] = []
    for index, (_, _, _, _, left, right) in enumerate(candidates):
        paired = left.isNotNull() & right.isNotNull()
        ordered = paired & (right >= left)
        lag = F.when(
            ordered,
            F.unix_micros(right.cast("timestamp")) - F.unix_micros(left.cast("timestamp")),
        )
        expressions.extend(
            [
                F.count(F.when(paired, 1)).alias(f"tp{index}_paired"),
                F.count(F.when(ordered, 1)).alias(f"tp{index}_ordered"),
                F.percentile_approx(lag, list(_QUANTILE_GRID), _QUANTILE_ACCURACY).alias(f"tp{index}_lags"),
            ]
        )
    values = _collect_aggregate(df, expressions)
    result: list[TemporalPair] = []
    for index, (_, _, left_name, right_name, _, _) in enumerate(candidates):
        paired_count = int(values[f"tp{index}_paired"])
        ordered_count = int(values[f"tp{index}_ordered"])
        if not paired_count or ordered_count / paired_count < _MIN_TEMPORAL_ORDERING:
            continue
        raw = values.get(f"tp{index}_lags")
        if not isinstance(raw, list):
            continue
        supported = _supported_quantiles(
            {f"tp{index}_quantiles": raw, f"tp{index}_non_null": ordered_count},
            f"tp{index}",
            privacy,
            _QUANTILE_GRID,
        )
        quantiles = [Quantile(q=q, value=int(value)) for q, value in supported or [] if q not in (0.0, 1.0)]
        if quantiles:
            result.append(
                TemporalPair(
                    columns=(left_name, right_name),
                    paired_count=paired_count,
                    ordering_fraction=ordered_count / paired_count,
                    lag_quantiles=quantiles,
                )
            )
    return result


def _collect_column_aggregates(
    df: DataFrame,
    columns_per_chunk: int = _AGGREGATE_COLUMNS_PER_CHUNK,
    *,
    include_string_counts: bool = False,
    include_numeric_counts: bool = False,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
) -> dict[str, Any]:
    """Collects bounded aggregate plans in schema order, rescanning ``df`` for each chunk.

    The input is deliberately not cached: materializing every table adds memory and
    lifecycle overhead, while measured scans of the catalog's columnar inputs were faster.
    """
    if columns_per_chunk < 1:
        raise ValueError("columns_per_chunk must be positive")

    fold_value_counts = _fold_value_counts(df.sparkSession)
    values: dict[str, Any] = {}
    fields = df.schema.fields
    for start in range(0, len(fields), columns_per_chunk):
        expressions = ([F.count(F.lit(1)).alias("__row_count")] if start == 0 else []) + [
            expression
            for index, field in enumerate(fields[start : start + columns_per_chunk], start=start)
            for expression in _aggregate_expressions(
                df[field.name],
                field.dataType,
                index,
                fold_value_counts=fold_value_counts,
                include_string_counts=include_string_counts,
                include_numeric_counts=include_numeric_counts,
                max_top_values=max_top_values,
            )
        ]
        values.update(_collect_aggregate(df, expressions))
    if not fields:
        values.update(_collect_aggregate(df, [F.count(F.lit(1)).alias("__row_count")]))
    return values


def _pearson_pairs(df: DataFrame) -> list[tuple[str, str, Column, Column]]:
    """Returns a deterministic, bounded set of finite numeric/temporal pairs.

    Numeric columns use their double representation. Dates use UTC epoch days;
    timestamps, timestamp-without-time-zone, and times use UTC epoch seconds.
    Non-finite inputs are converted to null before support and correlation are
    computed. Pairs are ordered by schema distance and then left schema index.
    """
    eligible = [
        (index, field.name, field.dataType, _pearson_value(df[field.name], field.dataType))
        for index, field in enumerate(df.schema.fields)
        if isinstance(field.dataType, (*_NUMERIC_TYPES, *_temporal_types())) and not _key_like_name(field.name)
    ]
    ordered = sorted(
        (
            (right_index - left_index, left_index, left_name, right_name, left, right)
            for left_index, left_name, left_type, left in eligible
            for right_index, right_name, right_type, right in eligible
            if left_index < right_index
            and not (isinstance(left_type, _temporal_types()) and isinstance(right_type, _temporal_types()))
        ),
        key=lambda pair: (pair[0], pair[1]),
    )
    return [
        (left_name, right_name, left, right)
        for _, _, left_name, right_name, left, right in ordered[:_MAX_PEARSON_PAIRS]
    ]


def _key_like_name(name: str) -> bool:
    """Returns whether a top-level column name conventionally denotes a key."""
    normalized = name.casefold()
    return normalized in {"id", "key"} or normalized.endswith(("_id", "_key"))


def _pearson_expressions(left: Column, right: Column, pair_index: int) -> list[Column]:
    paired = left.isNotNull() & right.isNotNull()
    paired_left = F.when(paired, left)
    paired_right = F.when(paired, right)
    denominator = F.stddev_samp(paired_left) * F.stddev_samp(paired_right)
    return [
        F.count(F.when(paired, 1)).alias(f"p{pair_index}_support"),
        F.when(denominator != 0, F.covar_samp(paired_left, paired_right) / denominator).alias(
            f"p{pair_index}_correlation"
        ),
    ]


def _key_candidate_name(name: str) -> bool:
    """Returns whether a name is strong enough to justify exact key verification."""
    normalized = name.casefold()
    return (
        _key_like_name(name)
        or normalized in _UNIQUE_NAME_CANDIDATES
        or normalized.endswith(("_code", "_no", "_number", "_sk"))
    )


def _single_key_candidate_name(name: str) -> bool:
    """Returns whether a name is credible without a second key column."""
    normalized = name.casefold()
    return (
        _key_like_name(name)
        or normalized in (_UNIQUE_NAME_CANDIDATES - {"valid_from"})
        or normalized.endswith(("_code", "_sk"))
    )


def _discover_keys(tables: Mapping[str, DataFrame], profiles: list[TableProfile]) -> list[TableProfile]:
    """Discovers a bounded set of exact, non-null single and two-column keys."""
    discovered = []
    for table in profiles:
        frame = tables[table.name]
        if table.row_count == 0:
            discovered.append(table)
            continue
        scalar_names = {
            field.name
            for field in frame.schema.fields
            if not isinstance(
                field.dataType, (T.ArrayType, T.MapType, T.StructType, *_variant_types(), *_spatial_types())
            )
        }
        singles = [
            column.name
            for column in table.columns
            if column.name in scalar_names
            and _single_key_candidate_name(column.name)
            and column.null_fraction == 0.0
            and column.distinct_count is not None
            and column.distinct_count.exact
            and column.distinct_count.value == table.row_count
        ]
        singles.sort(key=lambda name: (_key_priority(table.name, [name]), name))
        singles = singles[:_MAX_KEY_CANDIDATES]
        verified: list[list[str]] = [[name] for name in singles]
        pool = [
            field.name
            for field in frame.schema.fields
            if field.name in scalar_names and _key_candidate_name(field.name) and field.name not in singles
        ][:_MAX_KEY_CANDIDATES]
        remaining = 0 if verified else _MAX_KEY_CANDIDATES
        candidates = sorted(combinations(pool, _MAX_COMPOSITE_COLUMNS), key=_composite_priority)[:remaining]
        if candidates:
            expressions = []
            for index, names in enumerate(candidates):
                present = F.lit(True)
                for name in names:
                    present = present & frame[name].isNotNull()
                expressions.extend(
                    [
                        F.count(F.when(present, 1)).alias(f"k{index}_present"),
                        F.countDistinct(F.struct(*(frame[name] for name in names))).alias(f"k{index}_distinct"),
                    ]
                )
            values = _collect_aggregate(frame, expressions)
            verified.extend(
                list(names)
                for index, names in enumerate(candidates)
                if int(values[f"k{index}_present"]) == table.row_count
                and int(values[f"k{index}_distinct"]) == table.row_count
            )
        verified.sort(key=lambda names: (_key_priority(table.name, names), len(names), names))
        primary = KeyCandidate(columns=verified[0], confidence=1.0) if verified else None
        unique = [KeyCandidate(columns=names, confidence=1.0) for names in verified[1:]]
        discovered.append(table.model_copy(update={"primary_key": primary, "unique_keys": unique or None}))
    return discovered


def _key_priority(table_name: str, columns: list[str]) -> tuple[int, int]:
    singular = _singular_name(table_name)
    normalized = [name.casefold() for name in columns]
    preferred = {"id", "key", f"{singular}_id", f"{singular}_key"}
    if len(columns) == 1 and normalized[0] in preferred:
        rank = 0
    elif len(columns) == 1 and normalized[0].endswith(("_code", "_sk")):
        rank = 1
    else:
        rank = 2
    return (rank, 0 if len(columns) == 1 else 1)


def _composite_priority(columns: tuple[str, ...]) -> tuple[int, tuple[str, ...]]:
    discriminator = any(
        name.casefold() == "valid_from" or name.casefold().endswith(("_no", "_number")) for name in columns
    )
    return (0 if discriminator else 1, columns)


def _singular_name(name: str) -> str:
    normalized = name.casefold()
    if normalized.endswith("ies"):
        return f"{normalized[:-3]}y"
    return normalized.removesuffix("s")


def _discover_relationships(
    tables: Mapping[str, DataFrame], profiles: list[TableProfile], privacy: PrivacyPolicy
) -> list[Relationship]:
    """Discovers exact, type-compatible inclusion dependencies to verified keys.

    All name-matched child candidates of one parent key are verified in one Spark job.
    """
    by_name = {table.name: table for table in profiles}
    relationships = []
    for parent_name, parent_frame in tables.items():
        parent_profile = by_name[parent_name]
        parent_types = {field.name: field.dataType for field in parent_frame.schema.fields}
        parent_keys = ([parent_profile.primary_key] if parent_profile.primary_key else []) + (
            parent_profile.unique_keys or []
        )
        for parent_key in parent_keys:
            candidates = []
            for child_name, child_frame in tables.items():
                if child_name == parent_name:
                    continue
                child_types = {field.name: field.dataType for field in child_frame.schema.fields}
                child_columns = _matching_child_columns(by_name[child_name], parent_name, parent_key.columns)
                if child_columns is not None and all(
                    _relationship_types_compatible(child_types[child], parent_types[parent])
                    for child, parent in zip(child_columns, parent_key.columns, strict=True)
                ):
                    candidates.append((child_name, child_columns))
            if candidates:
                relationships.extend(
                    _verify_relationships(
                        tables, candidates, parent_name, parent_key.columns, parent_profile.row_count, privacy
                    )
                )
    relationships.sort(key=lambda rel: (rel.child_table, rel.child_columns, rel.parent_table, rel.parent_columns))
    return relationships


def _matching_child_columns(child: TableProfile, parent_table: str, parent_columns: list[str]) -> list[str] | None:
    """Returns child columns whose names tie them to the parent key, ignoring bare generic names like `id`."""
    names = [column.name for column in child.columns]
    generic = {"id", "key"}
    if all(name in names for name in parent_columns) and not all(name.casefold() in generic for name in parent_columns):
        return list(parent_columns)
    if len(parent_columns) != 1:
        return None
    parent_column = parent_columns[0].casefold()
    singular = _singular_name(parent_table)
    identities = {f"{singular}_id", f"{singular}_key"} | ({parent_column} - generic)
    parts = parent_column.split("_")
    if len(parts) > 2:
        identities.add("_".join(parts[1:]))
    identities.update(identity.replace("address", "addr") for identity in tuple(identities))
    match = next(
        (
            name
            for name in names
            if any(name.casefold() == identity or name.casefold().endswith(f"_{identity}") for identity in identities)
        ),
        None,
    )
    return [match] if match is not None else None


def _relationship_types_compatible(child: T.DataType, parent: T.DataType) -> bool:
    if child == parent:
        return True
    integral = (T.ByteType, T.ShortType, T.IntegerType, T.LongType)
    return isinstance(child, integral) and isinstance(parent, integral)


def _verify_relationships(
    tables: Mapping[str, DataFrame],
    candidates: list[tuple[str, list[str]]],
    parent_name: str,
    parent_columns: list[str],
    parent_count: int,
    privacy: PrivacyPolicy,
) -> list[Relationship]:
    """Verifies every candidate for one parent key in one Spark job; keeps exact, non-empty inclusions.

    The parent key is a verified non-null unique key, so it has `parent_count` distinct values.
    """
    keys = [f"__k{index}" for index in range(len(parent_columns))]
    tagged = []
    for index, (child_name, child_columns) in enumerate(candidates):
        child = tables[child_name]
        present = F.lit(True)
        for name in child_columns:
            present = present & child[name].isNotNull()
        tagged.append(child.where(present).select(F.lit(index).alias("cand"), *key_columns(child, child_columns, keys)))
    union = tagged[0]
    for frame in tagged[1:]:
        union = union.unionByName(frame)
    parent = tables[parent_name].select(*key_columns(tables[parent_name], parent_columns, keys), F.lit(1).alias("hit"))
    matched = F.col("hit").isNotNull()
    rows = (
        union.groupBy("cand", *keys)
        .agg(F.count(F.lit(1)).alias("n"))
        .join(parent, keys, "left")
        .groupBy("cand")
        .agg(
            F.sum("n").alias("rows"),
            F.sum(F.when(~matched, F.col("n"))).alias("unmatched"),
            F.count(F.when(matched, 1)).alias("keys"),
            F.min(F.when(matched, F.col("n"))).alias("min"),
            F.max(F.when(matched, F.col("n"))).alias("max"),
            F.sum(F.when(matched, F.col("n") * F.col("n"))).alias("squares"),
        )
        .collect()
    )
    relationships = []
    for row in sorted(rows, key=lambda item: item["cand"]):
        if not row["rows"] or row["unmatched"]:
            continue
        child_name, child_columns = candidates[row["cand"]]
        fan_out = None
        if parent_count >= privacy.min_value_count:
            children = int(row["rows"])
            variance = (
                (int(row["squares"]) - children * children / parent_count) / (parent_count - 1)
                if parent_count > 1
                else None
            )
            fan_out = FanOutStats(
                min=int(row["min"]) if int(row["keys"]) == parent_count else 0,
                max=int(row["max"]),
                mean=children / parent_count,
                stddev=sqrt(max(0.0, variance)) if variance is not None else None,
            )
        relationships.append(
            Relationship(
                child_table=child_name,
                child_columns=child_columns,
                parent_table=parent_name,
                parent_columns=parent_columns,
                coverage=1.0,
                confidence=1.0,
                fan_out=fan_out,
            )
        )
    return relationships


def _suppress_key_literals(
    tables: list[TableProfile],
    relationships: list[Relationship],
    *,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
) -> list[TableProfile]:
    """Removes exact literals from every discovered key and foreign-key column.

    Patterns computed beside removed top values describe only the remainder, so they are removed too.

    Already-emitted k-safe `string.top_values` stay only with affirmative categorical evidence on both sides of a small
    FK lookup: the column must be a discovered FK (not a PK/unique key), its single parent key must
    have `distinct_count <= max_top_values`, both the child and parent key names (lowercased) must
    equal an allowlisted lookup concept (`_CATEGORICAL_LOOKUP_CONCEPTS`) — whole-name match only,
    no token or substring matching — neither name may be id/key-like, and every emitted value must
    be categorical-shaped (letters, spaces, and basic punctuation only — no digits). Names outside
    the allowlist stay suppressed — shape alone cannot tell country labels from person names.
    Direct identifiers, secrets, free text, and PII-policy columns never reach this step with top
    values — `_protect_column` cleared them. Numeric and temporal key literals remain suppressed
    either way; patterns beside kept top values are still dropped.
    """
    references = _key_references(tables, relationships)
    discovered_keys = _discovered_key_columns(tables)
    fk_parents = _foreign_key_parents(relationships)
    by_name = {table.name: table for table in tables}
    result = []
    for table in tables:
        columns = []
        for column in table.columns:
            if column.name not in references[table.name]:
                columns.append(column)
                continue
            updates: dict[str, Any] = {}
            if column.numeric is not None:
                updates["numeric"] = column.numeric.model_copy(
                    update={"min": None, "max": None, "quantiles": None, "histogram": None, "top_values": None}
                )
            if column.temporal is not None:
                updates["temporal"] = column.temporal.model_copy(update={"min": None, "max": None, "quantiles": None})
            if column.string is not None:
                keep_top_values = _keep_categorical_fk_top_values(
                    table.name,
                    column,
                    discovered_keys=discovered_keys,
                    fk_parents=fk_parents,
                    tables_by_name=by_name,
                    max_top_values=max_top_values,
                )
                if keep_top_values:
                    updates["string"] = column.string.model_copy(update={"patterns": None})
                else:
                    patterns_kept = column.string.patterns if column.string.top_values is None else None
                    updates["string"] = column.string.model_copy(update={"top_values": None, "patterns": patterns_kept})
            columns.append(column.model_copy(update=updates) if updates else column)
        by_column = {column.name: column for column in columns}
        dependencies = [
            (
                dependency.model_copy(update={"pair_cells": None, "pair_residual_count": None})
                if dependency.pair_cells is not None
                and any((by_column[name].string or StringStats()).top_values is None for name in dependency.columns)
                else dependency
            )
            for dependency in table.dependencies or []
        ]
        result.append(table.model_copy(update={"columns": columns, "dependencies": dependencies or None}))
    return result


def _discovered_key_columns(tables: list[TableProfile]) -> dict[str, set[str]]:
    """Returns each table's primary-key and unique-key column names."""
    keys: dict[str, set[str]] = {table.name: set() for table in tables}
    for table in tables:
        for key in ([table.primary_key] if table.primary_key else []) + (table.unique_keys or []):
            keys[table.name].update(key.columns)
    return keys


def _foreign_key_parents(relationships: list[Relationship]) -> dict[tuple[str, str], tuple[str, str]]:
    """Maps each single-column FK child `(table, column)` to its `(parent_table, parent_column)`."""
    parents: dict[tuple[str, str], tuple[str, str]] = {}
    for relationship in relationships:
        if len(relationship.child_columns) != 1 or len(relationship.parent_columns) != 1:
            continue
        parents[(relationship.child_table, relationship.child_columns[0])] = (
            relationship.parent_table,
            relationship.parent_columns[0],
        )
    return parents


def _categorical_shaped_value(value: str) -> bool:
    """True when a string is a category label: letters, spaces, and basic punctuation only (no digits)."""
    text = value.strip()
    return bool(text) and _CATEGORICAL_SHAPED_VALUE.fullmatch(text) is not None


def _categorical_lookup_name(name: str) -> bool:
    """True when the whole column name (lowercased) equals an allowlisted lookup concept."""
    return name.casefold() in _CATEGORICAL_LOOKUP_CONCEPTS


def _keep_categorical_fk_top_values(
    table_name: str,
    column: ColumnProfile,
    *,
    discovered_keys: Mapping[str, set[str]],
    fk_parents: Mapping[tuple[str, str], tuple[str, str]],
    tables_by_name: Mapping[str, TableProfile],
    max_top_values: int,
) -> bool:
    """True when the profiler may retain this FK child's already-emitted string top values."""
    top_values = None if column.string is None else column.string.top_values
    parent = fk_parents.get((table_name, column.name))
    if top_values is None or column.name in discovered_keys.get(table_name, ()) or parent is None:
        return False
    parent_table, parent_column_name = parent
    # Affirmative gate: whole parent and child names must equal an allowlisted concept. Shape alone is not enough.
    if not _categorical_lookup_name(parent_column_name) or not _categorical_lookup_name(column.name):
        return False
    if _key_like_name(column.name) or _key_like_name(parent_column_name):
        return False
    parent_profile = tables_by_name.get(parent_table)
    parent_column = (
        None
        if parent_profile is None
        else next((item for item in parent_profile.columns if item.name == parent_column_name), None)
    )
    if (
        parent_column is None
        or parent_column.distinct_count is None
        or parent_column.distinct_count.value > max_top_values
    ):
        return False
    return all(_categorical_shaped_value(item.value) for item in top_values)


def _key_references(tables: list[TableProfile], relationships: list[Relationship]) -> dict[str, set[str]]:
    """Returns each table's key and foreign-key column names."""
    references: dict[str, set[str]] = {table.name: set() for table in tables}
    for table in tables:
        for key in ([table.primary_key] if table.primary_key else []) + (table.unique_keys or []):
            references[table.name].update(key.columns)
    for relationship in relationships:
        references[relationship.child_table].update(relationship.child_columns)
        references[relationship.parent_table].update(relationship.parent_columns)
    return references


def _with_repetition(
    df: DataFrame,
    table: TableProfile,
    keys: set[str],
    privacy: PrivacyPolicy,
    pii_policy: PiiPolicy | None,
) -> TableProfile:
    """Adds `repetition` to a table's eligible columns from one grouped count of value counts.

    Only occurrence counts leave the executors: no value is collected.
    """
    types = {field.name: field.dataType for field in df.schema.fields}
    eligible = [
        column.name
        for column in table.columns
        if _repetition_eligible(column, types[column.name], keys, privacy, f"{table.name}.{column.name}", pii_policy)
    ]
    if not eligible:
        return table
    entries = F.explode(
        F.array(
            *(
                F.struct(F.lit(index).alias("p"), df[name].cast("string").alias("v"))
                for index, name in enumerate(eligible)
            )
        )
    )
    rows = (
        df.select(entries.alias("e"))
        .select("e.*")
        .where(F.col("v").isNotNull())
        .groupBy("p", "v")
        .count()
        .groupBy("p", "count")
        .agg(F.count(F.lit(1)).alias("distinct"))
        .collect()
    )
    found: dict[str, dict[int, int]] = {name: {} for name in eligible}
    for row in rows:
        found[eligible[row["p"]]][int(row["count"])] = int(row["distinct"])
    buckets = {name: _repetition_buckets(counts, privacy.min_value_count) for name, counts in found.items()}
    columns = [
        column.model_copy(update={"repetition": buckets[column.name]}) if buckets.get(column.name) else column
        for column in table.columns
    ]
    return table.model_copy(update={"columns": columns})


def _repetition_eligible(
    column: ColumnProfile,
    data_type: T.DataType,
    keys: set[str],
    privacy: PrivacyPolicy,
    reference: str,
    pii_policy: PiiPolicy | None,
) -> bool:
    """Returns whether a top-level column gets `repetition`.

    Keys are generated from relationships, and columns with `top_values` or a histogram already carry their
    value frequencies, so only other string, int, and bigint columns qualify. Byte and short columns are skipped
    because a sampler that makes values unique by counting upward can overflow them. Columns a PII policy drops or
    suppresses get nothing.
    """
    if column.name in keys or not isinstance(data_type, (*_string_types(), T.IntegerType, T.LongType)):
        return False
    if column.distinct_count is None or column.distinct_count.value < privacy.min_value_count:
        return False
    if (column.string and column.string.top_values) or (
        column.numeric and (column.numeric.top_values or column.numeric.histogram)
    ):
        return False
    return profile_statistics_allowed(pii_policy, reference, column.semantic)


def _repetition_buckets(counts: Mapping[int, int], k: int) -> list[RepetitionBucket] | None:
    """Returns occurrence-count buckets that each cover at least `k` distinct values, or None.

    `counts` maps an occurrence count to the number of distinct values with it. Counts are grouped into
    1, 2, 3-4, 5-8, ... ranges; a range with fewer than `k` values merges upward into the next one, and a
    sparse tail merges into the last full bucket. The first bucket starts at 1 and buckets are contiguous.
    The last bucket is open (no `max`) unless its highest range alone holds at least `k` values, so the
    published maximum never reveals the frequency of fewer than `k` heavy values. None means no bucket
    reaches `k`, or a single bucket wider than one occurrence, which says no more than the distinct count.
    """
    sizes: dict[int, int] = {}
    for occurrences, distinct in counts.items():
        upper = 1 << (occurrences - 1).bit_length()
        sizes[upper] = sizes.get(upper, 0) + distinct
    closed: list[tuple[int, int]] = []
    pending = 0
    for upper in sorted(sizes):
        pending += sizes[upper]
        if pending >= k:
            closed.append((upper, pending))
            pending = 0
    if not closed:
        return None
    if pending:
        closed[-1] = (max(sizes), closed[-1][1] + pending)
    top = max(sizes)
    maximums: list[int | None] = [upper for upper, _ in closed[:-1]]
    maximums.append(top if sizes[top] >= k else None)
    if len(closed) == 1 and maximums[0] != 1:
        return None
    lows = [1, *(upper + 1 for upper, _ in closed[:-1])]
    return [
        RepetitionBucket(min=low, max=high, distinct_count=distinct)
        for low, high, (_, distinct) in zip(lows, maximums, closed, strict=True)
    ]


def _pearson_value(column: Column, data_type: T.DataType) -> Column:
    if isinstance(data_type, T.DateType):
        value = F.datediff(column, F.lit("1970-01-01")).cast("double")
    elif isinstance(data_type, _time_types()):
        value = (F.hour(column) * 3600 + F.minute(column) * 60 + F.second(column)).cast("double")
    elif isinstance(data_type, (*_TEMPORAL_TYPES, *_timestamp_ntz_types())):
        value = column.cast("timestamp").cast("double")
    else:
        value = column.cast("double")
    return F.when(value.isNotNull() & ~F.isnan(value) & (F.abs(value) != float("inf")), value)


def _dependencies_from_aggregate(
    pairs: list[tuple[str, str, Column, Column]],
    values: Mapping[str, Any],
    privacy: PrivacyPolicy,
) -> list[Dependency]:
    dependencies = []
    for index, (left, right, _, _) in enumerate(pairs):
        correlation = _finite_float(values[f"p{index}_correlation"])
        supported = int(values[f"p{index}_support"]) >= privacy.min_value_count
        if supported and correlation is not None and abs(correlation) <= _MAX_PEARSON_CORRELATION:
            dependencies.append(
                Dependency(
                    columns=(left, right), method=DependenceMethod.PEARSON, value=max(-1.0, min(1.0, correlation))
                )
            )
    return dependencies


def _cramers_pairs(
    df: DataFrame,
    values: Mapping[str, Any],
    table: str,
    semantics: Mapping[str, Any],
    pii_policy: PiiPolicy | None,
    quasi_sets: list[tuple[list[str], float, int]],
    max_distinct: int,
) -> list[tuple[str, str]]:
    """Returns a deterministic, bounded set of low-cardinality categorical column pairs.

    Eligible columns are top-level strings and booleans with 2 to `max_distinct` distinct values that are not
    key-like, not detected as direct identifiers, secrets, or free text, and not covered by a non-keep PII rule.
    A pair is skipped when it is a detected two-column quasi-identifier set or both columns are detected
    quasi-identifiers. Each pair puts the column with more distinct values first. Pairs are ordered by schema
    distance and then left schema index.
    """
    quasi_pairs = {frozenset(names) for names, _, _ in quasi_sets if len(names) == 2}
    quasi_columns = {
        path for path, semantic in semantics.items() if semantic.sensitivity == Sensitivity.QUASI_IDENTIFIER
    }
    eligible = [
        (index, field.name, int(values[f"c{index}_distinct"]))
        for index, field in enumerate(df.schema.fields)
        if isinstance(field.dataType, (*_string_types(), T.BooleanType))
        and 2 <= values[f"c{index}_distinct"] <= max_distinct
        and not _key_like_name(field.name)
        and not _withheld_from_dependence(field.name, table, semantics, pii_policy)
    ]
    ordered = sorted(
        (right[0] - left[0], left[0], left, right)
        for position, left in enumerate(eligible)
        for right in eligible[position + 1 :]
        if frozenset((left[1], right[1])) not in quasi_pairs and not {left[1], right[1]} <= quasi_columns
    )
    return [
        (left[1], right[1]) if left[2] >= right[2] else (right[1], left[1])
        for _, _, left, right in ordered[:_MAX_CRAMERS_PAIRS]
    ]


def _withheld_from_dependence(
    name: str, table: str, semantics: Mapping[str, Any], pii_policy: PiiPolicy | None
) -> bool:
    semantic = semantics.get(name)
    if semantic is not None and semantic.sensitivity.value in _LITERAL_SENSITIVITIES:
        return True
    if pii_policy is None:
        return False
    reference = f"{table}.{name}"
    rule = pii_policy.resolve(reference, semantic)[0] if semantic is not None else pii_policy.columns.get(reference)
    return rule is not None and rule.action != PiiAction.KEEP


def _pair_counts(df: DataFrame, pairs: list[tuple[str, str]]) -> list[dict[tuple[str | None, str | None], int]]:
    """Counts each pair's (left, right) cells, nulls included, in one grouped job."""
    if not pairs:
        return []
    entries = F.explode(
        F.array(
            *(
                F.struct(
                    F.lit(index).alias("p"), df[left].cast("string").alias("l"), df[right].cast("string").alias("r")
                )
                for index, (left, right) in enumerate(pairs)
            )
        )
    )
    rows = df.select(entries.alias("e")).select("e.*").groupBy("p", "l", "r").count()
    counts: list[dict[tuple[str | None, str | None], int]] = [{} for _ in pairs]
    for row in rows.collect():
        counts[row["p"]][(row["l"], row["r"])] = row["count"]
    return counts


def _cramers_dependencies(
    pairs: list[tuple[str, str]],
    counts: list[dict[tuple[str | None, str | None], int]],
    columns: list[ColumnProfile],
    row_count: int,
    k: int,
) -> list[Dependency]:
    """Returns the strongest k-safe pairs whose bias-corrected Cramér's V reaches the floor, one pair per column.

    V uses only non-null cells with at least k rows. A pair is emitted only when its worst-case coupled mass on real
    cells below k, under the sampler's view of each column (emitted top values or booleans, a residual bucket, and
    null), stays within `_MAX_PAIRWISE_SUB_K_MASS`.
    """
    by_name = {column.name: column for column in columns}
    measured = []
    for index, cells in enumerate(counts):
        value = _cramers_v({(a, b): n for (a, b), n in cells.items() if a is not None and b is not None and n >= k})
        if value is None or value < _MIN_CRAMERS_V:
            continue
        left, right = (by_name[name] for name in pairs[index])
        if _cramers_sub_k_mass(cells, left, right, row_count, k, Fraction(value)) <= _MAX_PAIRWISE_SUB_K_MASS:
            measured.append((value, index))
    used: set[str] = set()
    chosen = []
    for value, index in sorted(measured, key=lambda item: (-item[0], item[1])):
        if used.isdisjoint(pairs[index]):
            used.update(pairs[index])
            chosen.append((index, value))
    dependencies = []
    for index, value in sorted(chosen):
        left, right = (by_name[name] for name in pairs[index])
        pair_cells = _safe_pair_cells(counts[index], left, right, row_count, k)
        dependencies.append(
            Dependency(
                columns=pairs[index],
                method=DependenceMethod.CRAMERS_V,
                value=value,
                pair_cells=pair_cells[0] if pair_cells is not None else None,
                pair_residual_count=pair_cells[1] if pair_cells is not None else None,
            )
        )
    return dependencies


def _safe_pair_cells(
    counts: Mapping[tuple[str | None, str | None], int],
    left: ColumnProfile,
    right: ColumnProfile,
    row_count: int,
    k: int,
) -> tuple[list[PairCell], int] | None:
    """Returns joint cells only when the complete publication passes the frozen privacy guard."""

    def published(column: ColumnProfile) -> list[str]:
        return [item.value for item in (column.string or StringStats()).top_values or []]

    left_values, right_values = published(left), published(right)
    if not left_values or not right_values:
        return None

    left_axis: list[str | None] = [*left_values]
    right_axis: list[str | None] = [*right_values]
    if any(value is None for value, _ in counts):
        left_axis.append(None)
    if any(value is None for _, value in counts):
        right_axis.append(None)
    if any(0 < counts.get((left_value, right_value), 0) < k for left_value in left_axis for right_value in right_axis):
        return None

    cells = [
        PairCell(left_value=left_value, right_value=right_value, count=count)
        for left_value in left_values
        for right_value in right_values
        if (count := counts.get((left_value, right_value), 0)) >= k
    ]
    if not cells:
        return None

    residual = row_count - sum(cell.count for cell in cells)
    if residual < 0 or 0 < residual < k:
        return None
    for side in (0, 1):
        published_values = {cell.left_value if side == 0 else cell.right_value for cell in cells}
        for value in published_values:
            marginal = sum(count for pair, count in counts.items() if pair[side] == value)
            cell_total = sum(
                cell.count for cell in cells if (cell.left_value if side == 0 else cell.right_value) == value
            )
            if 0 < marginal - cell_total < k:
                return None
    return cells, residual


def _cramers_sub_k_mass(
    cells: Mapping[tuple[str | None, str | None], int],
    left: ColumnProfile,
    right: ColumnProfile,
    row_count: int,
    k: int,
    coupling: Fraction,
) -> Fraction:
    """Bounds a Cramér's V pair's worst-case sampled mass on real cells below k in the sampler's buckets.

    Zero-count cells do not count: mass the coupling moves onto a combination absent from the real data copies nothing.
    """

    def emitted(column: ColumnProfile) -> set[str]:
        if column.boolean is not None:
            return {"true", "false"}
        top_values = column.string.top_values if column.string is not None else None
        return {item.value for item in top_values or []}

    left_values, right_values = emitted(left), emitted(right)

    def bucket(value: str | None, known: set[str]) -> object:
        return value if value is None or value in known else _RESIDUAL

    bucketed: dict[tuple[object, object], int] = {}
    left_counts: dict[object, int] = {}
    right_counts: dict[object, int] = {}
    for (left_value, right_value), count in cells.items():
        cell = (bucket(left_value, left_values), bucket(right_value, right_values))
        bucketed[cell] = bucketed.get(cell, 0) + count
        left_counts[cell[0]] = left_counts.get(cell[0], 0) + count
        right_counts[cell[1]] = right_counts.get(cell[1], 0) + count
    return _sub_k_mass(
        ({name: Fraction(count, row_count) for name, count in left_counts.items()}, _RESIDUAL),
        ({name: Fraction(count, row_count) for name, count in right_counts.items()}, _RESIDUAL),
        bucketed,
        k,
        coupling,
        count_unseen=False,
    )


def _cramers_v(cells: Mapping[tuple[str, str], int]) -> float | None:
    """Returns Bergsma's bias-corrected Cramér's V of a contingency table, or None below a 2x2 table."""
    rows: dict[str, int] = {}
    columns: dict[str, int] = {}
    for (left, right), count in sorted(cells.items()):
        rows[left] = rows.get(left, 0) + count
        columns[right] = columns.get(right, 0) + count
    total = sum(rows.values())
    if len(rows) < 2 or len(columns) < 2 or total < 2:
        return None
    chi2 = sum(
        (cells.get((left, right), 0) - expected) ** 2 / expected
        for left, row in sorted(rows.items())
        for right, column in sorted(columns.items())
        for expected in [row * column / total]
    )
    r, c = len(rows), len(columns)
    phi2 = max(0.0, chi2 / total - (r - 1) * (c - 1) / (total - 1))
    r_corrected = r - (r - 1) ** 2 / (total - 1)
    c_corrected = c - (c - 1) ** 2 / (total - 1)
    denominator = min(r_corrected, c_corrected) - 1
    return min(1.0, (phi2 / denominator) ** 0.5) if denominator > 0 else None


def _with_string_patterns(
    table: str,
    columns: list[ColumnProfile],
    row_count: int,
    privacy: PrivacyPolicy,
    semantics: Mapping[str, Any] | None,
    pii_policy: PiiPolicy | None,
    targets: list[tuple[tuple[str, ...], Column]],
    shape_counts: Mapping[str, Any],
) -> list[ColumnProfile]:
    """Adds privacy-safe `string.patterns` to the string columns in `targets` from their shape-key counts.

    Runs after `_protect_column`, so values in a column's surviving `string.top_values` are excluded from the
    pattern counts: pattern coverage then describes only the remainder that the top values do not cover.

    Without PII detection (`semantics` is None) no column is known to be non-sensitive, so every pattern is
    literal-free. Semantics and PII policy rules are keyed by dotted path, which is ambiguous when a field name
    contains a dot, so such columns are literal-free too. Columns known to be sensitive or covered by a PII policy rule
    get no short-code patterns below `patterns.MIN_LANGUAGE`, and columns covered by a PII policy rule get no literal
    email domains. Free-text columns are not in `targets`. A shape may split once by a run length most of its rows
    share (see `patterns._split_runs`).
    """
    k = privacy.min_value_count
    found: dict[tuple[str, ...], list[Pattern]] = {}
    for index, (path, _) in enumerate(targets):
        column = patterns.column_at(columns, path)
        excluded = patterns.top_value_counts(column, row_count)
        shapes = patterns.shapes_from_counts(shape_counts, index, k, excluded)
        dotted = ".".join(path)
        semantic = (semantics or {}).get(dotted)
        protected = _literal_free(f"{table}.{dotted}", semantic, pii_policy)
        literal_free = semantics is None or any("." in name for name in path) or protected
        emitted = patterns.patterns_for(
            shapes,
            patterns.non_null_count(column, row_count),
            k,
            literal_free=literal_free,
            short_codes=not protected,
            domains=not _policy_covered(f"{table}.{dotted}", semantic, pii_policy),
        )
        if emitted:
            found[path] = emitted
    return patterns.with_patterns(columns, found)


def _vocabulary_only(name: str, semantic: Semantic | None) -> bool:
    """Whether `pii_precision` relaxed this street-component column (e.g. ``ca_street_type``) from an address.

    Such a column may publish only top values in the street suffix and direction vocabulary and gets no patterns,
    so an off-vocabulary value (an address the detection sample missed, or one repeated at least k times) is never
    published; it stays in the unpublished remainder.
    """
    return semantic is None and is_address_component_name(name)


def _is_free_text(semantic: Semantic | None) -> bool:
    """Returns whether a column is detected as free text, which gets no string patterns."""
    return semantic is not None and semantic.sensitivity == Sensitivity.FREE_TEXT


def _literal_free(reference: str, semantic: Semantic | None, pii_policy: PiiPolicy | None) -> bool:
    """Returns whether a column's patterns must be literal-free: it is sensitive or any PII policy rule covers it."""
    if semantic is not None and semantic.sensitivity.value in _LITERAL_FREE:
        return True
    return _policy_covered(reference, semantic, pii_policy)


def _policy_covered(reference: str, semantic: Semantic | None, pii_policy: PiiPolicy | None) -> bool:
    """Returns whether a PII policy rule other than keep covers a column, or the policy names it."""
    if pii_policy is None:
        return False
    if reference in pii_policy.columns:
        return True
    return semantic is not None and pii_policy.resolve(reference, semantic)[0].action != PiiAction.KEEP


def _protect_column(
    column: ColumnProfile,
    *,
    table: str,
    path: str,
    semantics: Mapping[str, Any],
    pii_policy: PiiPolicy | None = None,
    pii_precision: bool = False,
) -> ColumnProfile:
    updates: dict[str, Any] = {}
    semantic = semantics.get(path)
    reference = f"{table}.{path}" if table else path
    rule = (
        pii_policy.resolve(reference, semantic)[0]
        if pii_policy is not None and semantic is not None
        else (pii_policy.columns.get(reference) if pii_policy is not None else None)
    )
    if semantic is not None:
        updates["semantic"] = semantic
        low_confidence = (
            pii_policy is not None
            and semantic.confidence < pii_policy.min_confidence
            and not pii_policy.has_override(reference, semantic)
        )
        if (
            pii_policy is not None
            and semantic.sensitivity.value in {"direct_identifier", "secret"}
            and rule is not None
            and rule.action in {PiiAction.KEEP, PiiAction.PERTURB}
        ):
            raise ValueError(f"PII policy cannot loosen the spec 0.2.0 privacy floor for {reference!r}")
        # Perturb is substitution-time only; profile-time statistics stay on the given data (like keep).
        protect = semantic.sensitivity.value in {"direct_identifier", "secret"} or (
            rule is not None and not low_confidence and rule.action not in {PiiAction.KEEP, PiiAction.PERTURB}
        )
    else:
        protect = rule is not None and rule.action not in {PiiAction.KEEP, PiiAction.PERTURB}
    forbid_literals = (
        semantic is not None and semantic.sensitivity.value in _LITERAL_SENSITIVITIES
    ) or _pii_policy_covers(reference, semantic, pii_policy)
    if protect:
        if column.numeric is not None:
            updates["numeric"] = column.numeric.model_copy(
                update={"min": None, "max": None, "quantiles": None, "histogram": None, "top_values": None}
            )
        if column.temporal is not None:
            updates["temporal"] = column.temporal.model_copy(update={"min": None, "max": None, "quantiles": None})
    if forbid_literals and column.string is not None:
        updates["string"] = column.string.model_copy(update={"top_values": None})
    elif pii_precision and column.string is not None and _vocabulary_only(column.name, semantic):
        kept = [item for item in column.string.top_values or [] if is_address_component_word(item.value)]
        updates["string"] = column.string.model_copy(update={"top_values": kept or None})
    if column.numeric is not None and column.numeric.top_values and (semantic is not None or forbid_literals):
        numeric = updates.get("numeric", column.numeric)
        updates["numeric"] = numeric.model_copy(update={"top_values": None})
    if column.children is not None:
        updates["children"] = [
            _protect_column(
                child,
                table=table,
                path=f"{path}.{child.name}",
                semantics=semantics,
                pii_policy=pii_policy,
                pii_precision=pii_precision,
            )
            for child in column.children
        ]
    return column.model_copy(update=updates) if updates else column


def _pii_policy_covers(reference: str, semantic: Semantic | None, pii_policy: PiiPolicy | None) -> bool:
    """Returns whether a PII policy rule forbids emitting literal values for a path."""
    if pii_policy is None:
        return False
    if reference in pii_policy.columns:
        return True
    return semantic is not None and pii_policy.resolve(reference, semantic)[0].action != PiiAction.KEEP


def _schema_paths(schema: T.StructType) -> Iterator[str]:
    """Yields top-level and nested profile paths from a Spark schema."""

    def descendants(path: str, data_type: T.DataType) -> Iterator[str]:
        yield path
        if isinstance(data_type, T.StructType):
            for field in data_type.fields:
                yield from descendants(f"{path}.{field.name}", field.dataType)
        elif isinstance(data_type, T.ArrayType):
            yield from descendants(f"{path}.element", data_type.elementType)
        elif isinstance(data_type, T.MapType):
            yield from descendants(f"{path}.key", data_type.keyType)
            yield from descendants(f"{path}.value", data_type.valueType)

    for field in schema.fields:
        yield from descendants(field.name, field.dataType)


@contextmanager
def _utc_session_time_zones(frames: Iterable[DataFrame]) -> Iterator[None]:
    """Temporarily configures each input Spark session to use UTC."""
    sessions: list[tuple[SparkSession, str | None]] = []
    seen: set[int] = set()
    key = "spark.sql.session.timeZone"
    try:
        for frame in frames:
            session = frame.sparkSession
            if id(session) in seen:
                continue
            seen.add(id(session))
            sessions.append((session, session.conf.get(key, None)))
            session.conf.set(key, "UTC")
        yield
    finally:
        for session, previous in reversed(sessions):
            if previous is None:
                session.conf.unset(key)
            else:
                session.conf.set(key, previous)


def _aggregate_expressions(
    column: Column,
    data_type: T.DataType,
    index: int,
    *,
    fold_value_counts: bool = False,
    include_string_counts: bool = False,
    include_numeric_counts: bool = False,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
) -> list[Column]:
    prefix = f"c{index}"
    if isinstance(data_type, T.MapType):
        distinct_value = F.to_json(F.sort_array(F.map_entries(column)))
    elif isinstance(data_type, (T.StructType, T.ArrayType)):
        distinct_value = F.to_json(column)
    elif isinstance(data_type, (*_variant_types(), *_spatial_types())):
        distinct_value = column.cast("string")
    else:
        distinct_value = column
    expressions = [
        F.count(column).alias(f"{prefix}_non_null"),
        F.countDistinct(distinct_value).alias(f"{prefix}_distinct"),
    ]
    if isinstance(data_type, _NUMERIC_TYPES):
        expressions.extend([F.min(column).alias(f"{prefix}_min"), F.max(column).alias(f"{prefix}_max")])
        if isinstance(data_type, tuple(_INTEGER_BITS)) and fold_value_counts:
            items = _NUMERIC_APPROX_TOP_K_ITEMS if include_numeric_counts else _APPROX_TOP_K_ITEMS
            expressions.append(_approx_top_k(column.cast("long"), prefix, items))
        elif fold_value_counts and include_numeric_counts:
            expressions.append(_approx_top_k(column, prefix, _NUMERIC_APPROX_TOP_K_ITEMS))
    elif isinstance(data_type, _string_types()):
        length = F.length(column)
        expressions.extend([F.min(length).alias(f"{prefix}_length_min"), F.max(length).alias(f"{prefix}_length_max")])
        if fold_value_counts and include_string_counts:
            expressions.append(_approx_top_k(column, prefix, max_top_values + 1))
    elif isinstance(data_type, _temporal_types()):
        expressions.extend(
            [
                _temporal_extreme_literal(F.min(column), data_type).alias(f"{prefix}_min"),
                _temporal_extreme_literal(F.max(column), data_type).alias(f"{prefix}_max"),
            ]
        )
    elif isinstance(data_type, (T.ArrayType, T.MapType)):
        length = F.size(column)
        expressions.extend([F.min(length).alias(f"{prefix}_length_min"), F.max(length).alias(f"{prefix}_length_max")])
    return expressions


def _approx_top_k(column: Column, prefix: str, items: int) -> Column:
    """Returns the bounded count sketch used for exact low-cardinality values.

    `items` is both the number of returned items and the items tracked; one more than the eligible distinct count
    leaves room for null, so the counts are exact whenever the exact distinct count is eligible.
    """
    return F.call_function("approx_top_k", column, F.lit(items), F.lit(items)).alias(f"{prefix}_top_k")


def _order_sensitive_expressions(
    column: Column,
    data_type: T.DataType,
    index: int,
    exact_quantile_support: int | None = None,
) -> tuple[list[Column], list[Column]]:
    """Returns a column's order-sensitive aggregates and the orderable inputs they are computed from.

    With `exact_quantile_support` (the column's non-null count), numeric quantiles are the exact values at the
    nearest ranks of `_NUMERIC_QUANTILE_GRID` (see `_exact_quantile_ranks`) instead of a double-valued sketch.
    """
    prefix = f"c{index}"
    if isinstance(data_type, _NUMERIC_TYPES):
        approximate = column.cast("double")
        quantiles = (
            F.percentile_approx(column, list(_NUMERIC_QUANTILE_GRID), _QUANTILE_ACCURACY).alias(f"{prefix}_quantiles")
            if exact_quantile_support is None
            else _exact_quantile_values(column, exact_quantile_support).alias(f"{prefix}_exact_quantiles")
        )
        return [column], [
            F.avg(approximate).alias(f"{prefix}_mean"),
            F.stddev_samp(approximate).alias(f"{prefix}_stddev"),
            quantiles,
        ]
    if isinstance(data_type, _string_types()):
        length = F.length(column)
        return [length], [
            F.avg(length).alias(f"{prefix}_length_mean"),
            F.stddev_samp(length).alias(f"{prefix}_length_stddev"),
        ]
    if isinstance(data_type, _temporal_types()):
        key = _temporal_quantile_key(column, data_type)
        return [key], [F.percentile_approx(key, list(_QUANTILE_GRID), _QUANTILE_ACCURACY).alias(f"{prefix}_quantiles")]
    if isinstance(data_type, T.BooleanType):
        return [column], [F.avg(column.cast("double")).alias(f"{prefix}_true_fraction")]
    if isinstance(data_type, (T.ArrayType, T.MapType)):
        length = F.size(column)
        return [length], [
            F.avg(length).alias(f"{prefix}_length_mean"),
            F.stddev_samp(length).alias(f"{prefix}_length_stddev"),
        ]
    return [], []


def _exact_quantile_support(data_type: T.DataType, support: int, numeric_fidelity: bool) -> int | None:
    """Returns the support to compute exact quantiles over, or None to keep the double-valued sketch.

    Only decimals wider than a double's exact digits qualify, and only on the deterministic single-partition path,
    whose bound also caps the single-task sort of their values.
    """
    if (
        numeric_fidelity
        and isinstance(data_type, T.DecimalType)
        and data_type.precision > _DOUBLE_EXACT_DIGITS
        and 0 < support <= _DETERMINISTIC_MAX_VALUES
    ):
        return support
    return None


def _exact_quantile_ranks(support: int) -> list[int]:
    """Returns the 1-based nearest rank `max(1, ceil(q * support))` of every `_NUMERIC_QUANTILE_GRID` point."""
    return [max(1, -(-step * support // _NUMERIC_QUANTILE_STEPS)) for step in range(_NUMERIC_QUANTILE_STEPS + 1)]


def _exact_quantile_values(column: Column, support: int) -> Column:
    """Returns the sorted non-null values at the distinct ranks of `_exact_quantile_ranks`, in rank order."""
    positions = sorted({rank - 1 for rank in _exact_quantile_ranks(support)})
    return F.filter(F.sort_array(F.collect_list(column)), lambda _, position: position.isin(positions))


def _aligned_exact_quantiles(values: Mapping[str, Any], prefix: str, data_type: T.DecimalType) -> list[Any] | None:
    """Expands collected exact quantile values to one value per `_NUMERIC_QUANTILE_GRID` point.

    PySpark can return small decimals with extra trailing zeros (`7.00E-10` for scale 10); they are requantized to the
    column scale, which is exact for values of the column.
    """
    exact = values.get(f"{prefix}_exact_quantiles")
    if exact is None:
        return None
    quantum = Decimal(1).scaleb(-data_type.scale)
    context = Context(prec=data_type.precision)
    ranks = _exact_quantile_ranks(int(values[f"{prefix}_non_null"]))
    by_rank = dict(zip(sorted(set(ranks)), (value.quantize(quantum, context=context) for value in exact), strict=True))
    return [by_rank[rank] for rank in ranks]


def _column_from_aggregate(
    field: T.StructField,
    values: Mapping[str, Any],
    index: int,
    value_count: int,
    privacy: PrivacyPolicy,
    *,
    nested: bool,
    df: DataFrame,
    emit_string_values: bool,
    emit_numeric_values: bool,
    quantile_width: float = 0.0,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
    numeric_fidelity: bool = False,
) -> ColumnProfile:
    prefix = f"c{index}"
    non_null = int(values[f"{prefix}_non_null"])
    logical_type = _logical_type(field.dataType)
    attributes: dict[str, Any] = {
        "name": field.name,
        "logical_type": logical_type,
        "source_type": field.dataType.simpleString(),
        "nullable": field.nullable,
        "null_fraction": (value_count - non_null) / value_count if value_count else 0.0,
        "distinct_count": DistinctCount(value=int(values[f"{prefix}_distinct"]), exact=True),
    }
    if nested:
        attributes["value_count"] = value_count
    if isinstance(field.dataType, T.DecimalType):
        attributes.update(precision=field.dataType.precision, scale=field.dataType.scale)
    if isinstance(field.dataType, _NUMERIC_TYPES):
        attributes["numeric"] = _numeric_stats(field.dataType, values, prefix, privacy, quantile_width)
    elif isinstance(field.dataType, _string_types()):
        attributes["string"] = StringStats(
            length=_length_stats(values, prefix, include_stddev=non_null >= privacy.min_value_count),
            top_values=_top_values(values, prefix, non_null),
        )
    elif isinstance(field.dataType, _temporal_types()):
        attributes["temporal"] = _temporal_stats(field.dataType, values, prefix, privacy)
    elif isinstance(field.dataType, T.BooleanType) and values.get(f"{prefix}_true_fraction") is not None:
        attributes["boolean"] = BooleanStats(true_fraction=values[f"{prefix}_true_fraction"])
    elif isinstance(field.dataType, (T.ArrayType, T.MapType)):
        attributes["collection_length"] = _length_stats(values, prefix, include_stddev=True)
    if isinstance(field.dataType, (T.StructType, T.ArrayType, T.MapType)):
        nested_df = df if nested else df.select(df[field.name].alias(_VALUE))
        attributes["children"] = _profile_children(
            nested_df,
            field,
            privacy,
            emit_string_values,
            emit_numeric_values,
            max_top_values,
            numeric_fidelity,
        )
    return ColumnProfile(**attributes)


def _profile_children(
    df: DataFrame,
    field: T.StructField,
    privacy: PrivacyPolicy,
    emit_string_values: bool,
    emit_numeric_values: bool,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
    numeric_fidelity: bool = False,
) -> list[ColumnProfile]:
    data_type = field.dataType
    value = df[_VALUE]
    if isinstance(data_type, T.StructType):
        fields = [
            (T.StructField(child.name, child.dataType, child.nullable), value.getField(child.name))
            for child in data_type.fields
        ]
        return _profile_nested_fields(
            df,
            fields,
            privacy,
            emit_string_values,
            emit_numeric_values,
            max_top_values,
            numeric_fidelity,
        )
    if isinstance(data_type, T.ArrayType):
        child_df = df.select(F.explode(value).alias(_VALUE))
        return _profile_nested_fields(
            child_df,
            [(T.StructField("element", data_type.elementType, data_type.containsNull), child_df[_VALUE])],
            privacy,
            emit_string_values,
            emit_numeric_values,
            max_top_values,
            numeric_fidelity,
        )
    if not isinstance(data_type, T.MapType):
        raise TypeError(f"unsupported nested Spark data type: {data_type}")
    exploded = df.select(F.explode(value).alias("key", "value"))
    return _profile_nested_fields(
        exploded,
        [
            (T.StructField("key", data_type.keyType, False), F.col("key")),
            (T.StructField("value", data_type.valueType, data_type.valueContainsNull), F.col("value")),
        ],
        privacy,
        emit_string_values,
        emit_numeric_values,
        max_top_values,
        numeric_fidelity,
    )


def _profile_nested_fields(
    df: DataFrame,
    children: list[tuple[T.StructField, Column]],
    privacy: PrivacyPolicy,
    emit_string_values: bool,
    emit_numeric_values: bool = False,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
    numeric_fidelity: bool = False,
) -> list[ColumnProfile]:
    """Profiles sibling nested fields with one aggregate per level when counts can be folded."""
    fold_value_counts = _fold_value_counts(df.sparkSession)
    include_string_counts = emit_string_values and privacy.enumerations != ValueTreatment.SUPPRESSED
    expressions: list[Column] = [F.count(F.lit(1)).alias("__row_count")]
    for index, (field, column) in enumerate(children):
        expressions.extend(
            _aggregate_expressions(
                column,
                field.dataType,
                index,
                fold_value_counts=fold_value_counts,
                include_string_counts=include_string_counts,
                include_numeric_counts=emit_numeric_values,
                max_top_values=max_top_values,
            )
        )
    values = _with_value_counts(
        df,
        [(f"c{index}", column, field.dataType) for index, (field, column) in enumerate(children)],
        _collect_aggregate(df, expressions),
        privacy,
        include_strings=emit_string_values,
        include_numeric=emit_numeric_values,
        max_top_values=max_top_values,
    )
    values.update(
        _collect_order_sensitive_aggregates(
            df,
            [
                (
                    values[f"c{index}_non_null"],
                    *_order_sensitive_expressions(
                        column,
                        field.dataType,
                        index,
                        _exact_quantile_support(field.dataType, values[f"c{index}_non_null"], numeric_fidelity),
                    ),
                )
                for index, (field, column) in enumerate(children)
            ],
        )
    )
    row_count = int(values["__row_count"])
    return [
        _column_from_aggregate(
            field,
            values,
            index,
            row_count,
            privacy,
            nested=True,
            df=df.select(column.alias(_VALUE)),
            emit_string_values=emit_string_values,
            emit_numeric_values=emit_numeric_values,
            max_top_values=max_top_values,
            numeric_fidelity=numeric_fidelity,
        )
        for index, (field, column) in enumerate(children)
    ]


def _collect_aggregate(df: DataFrame, expressions: list[Column]) -> dict[str, Any]:
    """Collects the single row produced by aggregate expressions."""
    row = df.agg(*expressions).first()
    if row is None:
        raise RuntimeError("Spark aggregate returned no row")
    return row.asDict()


def _collect_order_sensitive_aggregates(
    df: DataFrame,
    groups: list[tuple[int, list[Column], list[Column]]],
    max_deterministic_values: int = _DETERMINISTIC_MAX_VALUES,
) -> dict[str, Any]:
    """Collects order-sensitive aggregate groups, each given as (non-null support, inputs, aggregates).

    Groups with support at most ``max_deterministic_values`` share one aggregate over ``df`` coalesced to
    a single partition and sorted by every group's inputs. Rows tied on all inputs feed identical values,
    so the results depend only on the rows, not on how upstream shuffles ordered them. Larger groups share
    one distributed aggregate whose floating-point moments and quantiles may vary slightly between runs.
    """
    small = [group for group in groups if group[0] <= max_deterministic_values]
    large = [group for group in groups if group[0] > max_deterministic_values]
    values: dict[str, Any] = {}
    if any(aggregates for _, _, aggregates in small):
        ordered = df.coalesce(1).sortWithinPartitions(*(key for _, keys, _ in small for key in keys))
        values.update(
            _collect_aggregate(ordered, [aggregate for _, _, aggregates in small for aggregate in aggregates])
        )
    if any(aggregates for _, _, aggregates in large):
        values.update(_collect_aggregate(df, [aggregate for _, _, aggregates in large for aggregate in aggregates]))
    return values


def _session_version_tuple(session: SparkSession) -> tuple[int, ...]:
    """Parses the active Spark runtime version, not the PySpark client version."""
    parts: list[int] = []
    for part in session.version.split("."):
        digits = "".join(character for character in part if character.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _fold_value_counts(session: SparkSession) -> bool:
    """Returns whether this Spark session supports folded approx_top_k counts."""
    cache_key = id(session)
    cached = _FOLD_VALUE_COUNTS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    supported = _session_version_tuple(session) >= _APPROX_TOP_K_VERSION
    _FOLD_VALUE_COUNTS_CACHE[cache_key] = supported
    return supported


def _value_counts_from_top_k(top_k: object) -> list[tuple[Any, int]] | None:
    """Converts an approx_top_k result to value/count pairs, dropping null."""
    if not isinstance(top_k, list):
        return None
    pairs: list[tuple[Any, int]] = []
    for entry in top_k:
        if entry is None:
            continue
        try:
            value, count = entry["item"], entry["count"]
        except (KeyError, TypeError):
            continue
        if value is not None:
            pairs.append((value, int(count)))
    return pairs


def _with_value_counts(
    df: DataFrame,
    columns: list[tuple[str, Column, T.DataType]],
    values: dict[str, Any],
    privacy: PrivacyPolicy,
    *,
    include_strings: bool,
    include_numeric: bool = False,
    max_top_values: int = DEFAULT_MAX_TOP_VALUES,
) -> dict[str, Any]:
    """Adds bounded exact value counts for histogram and frequent-string statistics.

    String columns with at most `max_top_values` exact distinct values get their k-safe values, at most
    `max_top_values` of them, by count and then value.
    """
    eligible = [
        (prefix, column)
        for prefix, column, data_type in columns
        if isinstance(data_type, tuple(_INTEGER_BITS)) and 2 <= values[f"{prefix}_distinct"] <= _HISTOGRAM_MAX_DISTINCT
    ]
    result = dict(values)
    fold_value_counts = _fold_value_counts(df.sparkSession)
    numeric_columns = [
        (prefix, data_type)
        for prefix, _, data_type in columns
        if include_numeric
        and privacy.enumerations != ValueTreatment.SUPPRESSED
        and isinstance(data_type, _NUMERIC_TYPES)
        and 2 <= int(values[f"{prefix}_distinct"]) <= _NUMERIC_TOP_VALUES_MAX_DISTINCT
    ]
    if fold_value_counts:
        numeric_prefixes = {prefix for prefix, _ in numeric_columns}
        eligible_prefixes = {prefix for prefix, _ in eligible}
        folded_prefixes = [
            prefix for prefix, _, _ in columns if prefix in numeric_prefixes or prefix in eligible_prefixes
        ]
        exact_counts: dict[str, list[tuple[Any, int]]] = {}
        for prefix in folded_prefixes:
            pairs = _value_counts_from_top_k(values.get(f"{prefix}_top_k"))
            distinct = int(values[f"{prefix}_distinct"])
            if pairs is not None and len(pairs) == distinct:
                exact_counts[prefix] = pairs
        result.update(
            {
                f"{prefix}_numeric_top_value_counts": exact_counts[prefix]
                for prefix in numeric_prefixes & exact_counts.keys()
            }
        )
        result.update(
            {
                f"{prefix}_value_counts": sorted(
                    ((int(value), count) for value, count in exact_counts[prefix]), key=lambda pair: pair[0]
                )
                for prefix in eligible_prefixes & exact_counts.keys()
            }
        )
    elif eligible:
        entries = F.explode(
            F.array(
                *(F.struct(F.lit(prefix).alias("p"), column.cast("long").alias("v")) for prefix, column in eligible)
            )
        )
        integer_rows = (
            df.select(entries.alias("e")).select("e.*").where(F.col("v").isNotNull()).groupBy("p", "v").count()
        )
        integer_counts: dict[str, list[tuple[int, int]]] = {prefix: [] for prefix, _ in eligible}
        for row in sorted(integer_rows.collect(), key=lambda row: (row["p"], row["v"])):
            integer_counts[row["p"]].append((row["v"], row["count"]))
        result.update({f"{prefix}_value_counts": pairs for prefix, pairs in integer_counts.items()})

    string_columns = [
        (prefix, column)
        for prefix, column, data_type in columns
        if include_strings
        and privacy.enumerations != ValueTreatment.SUPPRESSED
        and isinstance(data_type, _string_types())
        and int(values[f"{prefix}_distinct"]) <= max_top_values
    ]
    if not string_columns:
        return result
    found = _string_top_value_counts(df, string_columns, values, privacy, fold_value_counts, max_top_values)
    if len(string_columns) > _MAX_LITERAL_STRING_COLUMNS:
        pair_counts = None
        checked: dict[str, list[str]] = {}
        if len(string_columns) <= _MAX_PAIRWISE_STRING_COLUMNS:
            partners = eligible + [
                (prefix, column) for prefix, column, data_type in columns if isinstance(data_type, T.BooleanType)
            ]
            marginals = {prefix: result.get(f"{prefix}_value_counts") for prefix, _ in partners}
            checked = {
                prefix: _unproven_partners(prefix, found, values, marginals, privacy.min_value_count)
                for prefix, *_ in _top_value_candidates(found, values)
            }
            found = {
                prefix: pairs
                for prefix, pairs in found.items()
                if len(checked.get(prefix, [])) <= _MAX_PARTNERS_PER_CANDIDATE
            }
            pair_counts = _collect_string_pair_counts(df, string_columns, found, values, dict(partners), checked)
        found = _select_linkage_safe_top_values(
            found,
            values,
            privacy.min_value_count,
            level_string_columns=len(string_columns),
            pair_counts=pair_counts,
            partners=checked,
        )
    result.update({f"{prefix}_top_value_counts": pairs for prefix, pairs in found.items()})
    return result


def _string_top_value_counts(
    df: DataFrame,
    string_columns: list[tuple[str, Column]],
    values: Mapping[str, Any],
    privacy: PrivacyPolicy,
    fold_value_counts: bool,
    max_top_values: int,
) -> dict[str, list[tuple[str, int]]]:
    """Returns each string column's k-safe top values from folded counts or chunked grouped counts.

    Folded columns whose sketch does not hold every distinct value are left out.
    """
    if fold_value_counts:
        folded: dict[str, list[tuple[str, int]]] = {}
        for prefix, _ in string_columns:
            pairs = _value_counts_from_top_k(values.get(f"{prefix}_top_k"))
            if pairs is None or len(pairs) != int(values[f"{prefix}_distinct"]):
                continue
            k_safe = [(str(value), count) for value, count in pairs if count >= privacy.min_value_count]
            k_safe.sort(key=lambda pair: (-pair[1], pair[0]))
            folded[prefix] = k_safe[:max_top_values]
        return folded
    rank = Window.partitionBy("p").orderBy(F.desc("count"), F.asc("v"))
    string_rows: list[Any] = []
    for start in range(0, len(string_columns), _AGGREGATE_COLUMNS_PER_CHUNK):
        chunk = string_columns[start : start + _AGGREGATE_COLUMNS_PER_CHUNK]
        entries = F.explode(
            F.array(*(F.struct(F.lit(prefix).alias("p"), column.alias("v")) for prefix, column in chunk))
        )
        string_counts = (
            df.select(entries.alias("e"))
            .select("e.*")
            .where(F.col("v").isNotNull())
            .groupBy("p", "v")
            .count()
            .where(F.col("count") >= privacy.min_value_count)
        )
        string_rows.extend(
            string_counts.withColumn("rank", F.row_number().over(rank)).where(F.col("rank") <= max_top_values).collect()
        )
    found: dict[str, list[tuple[str, int]]] = {prefix: [] for prefix, _ in string_columns}
    for row in sorted(string_rows, key=lambda row: (row["p"], row["rank"])):
        found[row["p"]].append((row["v"], row["count"]))
    return found


def _select_linkage_safe_top_values(
    found: Mapping[str, list[tuple[str, int]]],
    values: Mapping[str, Any],
    k: int,
    *,
    level_string_columns: int,
    pair_counts: Mapping[tuple[str, str], Mapping[tuple[Any, Any], int]] | None = None,
    partners: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, list[tuple[str, int]]]:
    """Selects a wide level's categorical marginals under the pairwise rule, or the product budget above 50 columns.

    Columns are ranked by emitted cardinality (residual and null buckets included), then by coverage, then by schema
    position. Up to 50 eligible columns, a column is admitted when its pair with every admitted column, and with each
    of its `partners` (the discrete columns the sampler reproduces exactly that its marginals cannot prove safe, see
    `_unproven_partners`), assigns at most `_MAX_PAIRWISE_SUB_K_MASS` independently sampled mass to cells below k.
    Callers drop candidates with more than `_MAX_PARTNERS_PER_CANDIDATE` such partners. Wider levels admit columns
    while the product of their cardinalities stays within `row_count // k`.
    """
    candidates = _top_value_candidates(found, values)
    candidates.sort(key=lambda item: (item[2], -Fraction(item[3], item[4]), int(item[0][1:])))
    if level_string_columns <= _MAX_PAIRWISE_STRING_COLUMNS:
        if pair_counts is None:
            raise ValueError("pair counts are required for wide categorical admission")
        selected: dict[str, list[tuple[str, int]]] = {}
        for prefix, pairs, _, _, _ in candidates:
            if all(
                _pairwise_sub_k_mass(prefix, admitted, found, values, pair_counts, k) <= _MAX_PAIRWISE_SUB_K_MASS
                for admitted in selected
            ) and all(
                _partner_sub_k_mass(prefix, partner, found, values, pair_counts, k) <= _MAX_PAIRWISE_SUB_K_MASS
                for partner in (partners or {}).get(prefix, [])
            ):
                selected[prefix] = pairs
        return selected
    budget = int(values["__row_count"]) // k
    product = 1
    fallback: dict[str, list[tuple[str, int]]] = {}
    for prefix, pairs, cardinality, _, _ in candidates:
        if product * cardinality <= budget:
            fallback[prefix] = pairs
            product *= cardinality
    return fallback


def _top_value_candidates(
    found: Mapping[str, list[tuple[str, int]]], values: Mapping[str, Any]
) -> list[tuple[str, list[tuple[str, int]], int, int, int]]:
    """Returns (prefix, values, emitted cardinality, covered count, non-null count) for columns that emit top values."""
    row_count = int(values["__row_count"])
    candidates = []
    for prefix, pairs in found.items():
        non_null = int(values[f"{prefix}_non_null"])
        if not _meets_top_value_coverage(pairs, non_null):
            continue
        covered = sum(count for _, count in pairs)
        cardinality = len(pairs) + (covered < non_null) + (non_null < row_count)
        candidates.append((prefix, pairs, cardinality, covered, non_null))
    return candidates


def _emitted_bucket_shares(
    prefix: str, found: Mapping[str, list[tuple[str, int]]], values: Mapping[str, Any]
) -> tuple[dict[int, Fraction], int | None]:
    """Returns the sampler's unconditional bucket shares (values, then residual, then null) and the residual bucket."""
    row_count = int(values["__row_count"])
    non_null = int(values[f"{prefix}_non_null"])
    pairs = found[prefix]
    shares = {index: Fraction(count, row_count) for index, (_, count) in enumerate(pairs)}
    emitted = sum(count for _, count in pairs)
    residual = len(pairs) if emitted < non_null else None
    if residual is not None:
        shares[residual] = Fraction(non_null - emitted, row_count)
    if non_null < row_count:
        shares[len(pairs) + (residual is not None)] = Fraction(row_count - non_null, row_count)
    return shares, residual


def _sub_k_mass(
    left: tuple[Mapping[Any, Fraction], Any],
    right: tuple[Mapping[Any, Fraction], Any],
    counts: Mapping[tuple[Any, Any], int],
    k: int,
    coupling: Fraction = Fraction(0),
    *,
    count_unseen: bool = True,
) -> Fraction:
    """Bounds sampled mass on real pair cells below k: `p_a * p_b + coupling * min(p_a, p_b)` per such cell.

    A cell is below k when its real count is below k or when either side is a residual bucket, whose exact joint count
    is hidden while patterns can regenerate a real tail value. Zero-count cells count only with `count_unseen`.
    """
    (left_shares, left_residual), (right_shares, right_residual) = left, right
    return sum(
        (
            left_share * right_share + coupling * min(left_share, right_share)
            for left_bucket, left_share in left_shares.items()
            for right_bucket, right_share in right_shares.items()
            for count in [counts.get((left_bucket, right_bucket), 0)]
            if (count_unseen or count > 0)
            and (left_bucket == left_residual or right_bucket == right_residual or count < k)
        ),
        start=Fraction(0),
    )


def _pairwise_sub_k_mass(
    left: str,
    right: str,
    found: Mapping[str, list[tuple[str, int]]],
    values: Mapping[str, Any],
    pair_counts: Mapping[tuple[str, str], Mapping[tuple[Any, Any], int]],
    k: int,
) -> Fraction:
    """Bounds independently sampled mass on a column pair's real cells below k."""
    if int(left[1:]) > int(right[1:]):
        left, right = right, left
    return _sub_k_mass(
        _emitted_bucket_shares(left, found, values),
        _emitted_bucket_shares(right, found, values),
        pair_counts[(left, right)],
        k,
    )


def _unproven_partners(
    prefix: str,
    found: Mapping[str, list[tuple[str, int]]],
    values: Mapping[str, Any],
    marginals: Mapping[str, list[tuple[int, int]] | None],
    k: int,
) -> list[str]:
    """Returns the partners whose pair with a candidate its marginals cannot prove safe, in schema order.

    A cell holds at least `n_a + n_v - row_count` real rows, so it is certainly k-safe when that reaches k and the
    candidate bucket is not residual. A pair is proven safe when the independently sampled mass on every other cell
    stays within `_MAX_PAIRWISE_SUB_K_MASS`. Partners without exact value counts (booleans, or integers whose counts
    are incomplete) are never proven safe.
    """
    row_count = int(values["__row_count"])
    shares, residual = _emitted_bucket_shares(prefix, found, values)
    unproven = []
    for partner, counts in marginals.items():
        if counts is None:
            unproven.append(partner)
            continue
        null = row_count - int(values[f"{partner}_non_null"])
        partner_counts = [count for _, count in counts] + ([null] if null else [])
        mass = sum(
            (
                share * Fraction(count, row_count)
                for bucket, share in shares.items()
                for count in partner_counts
                if bucket == residual or share * row_count + count - row_count < k
            ),
            start=Fraction(0),
        )
        if mass > _MAX_PAIRWISE_SUB_K_MASS:
            unproven.append(partner)
    return sorted(unproven, key=lambda name: int(name[1:]))


def _partner_sub_k_mass(
    prefix: str,
    partner: str,
    found: Mapping[str, list[tuple[str, int]]],
    values: Mapping[str, Any],
    pair_counts: Mapping[tuple[str, str], Mapping[tuple[Any, Any], int]],
    k: int,
) -> Fraction:
    """Bounds independently sampled mass on a candidate's real cells below k with an exactly reproduced partner."""
    counts = pair_counts[(prefix, partner)]
    row_count = int(values["__row_count"])
    marginal: dict[Any, int] = {}
    for (_, value), count in counts.items():
        marginal[value] = marginal.get(value, 0) + count
    partner_shares = {value: Fraction(count, row_count) for value, count in marginal.items()}
    return _sub_k_mass(_emitted_bucket_shares(prefix, found, values), (partner_shares, _RESIDUAL), counts, k)


def _collect_string_pair_counts(
    df: DataFrame,
    string_columns: list[tuple[str, Column]],
    found: Mapping[str, list[tuple[str, int]]],
    values: Mapping[str, Any],
    partners: Mapping[str, Column] | None = None,
    checked: Mapping[str, Sequence[str]] | None = None,
) -> dict[tuple[str, str], dict[tuple[Any, Any], int]]:
    """Counts a level's pair cells in one stream of 300-pair grouped scans over the cached level frame.

    Pairs are every two top-value candidates, then each candidate with its `checked` partners. Candidates are
    bucketed (values, then residual, then null); partners keep their raw values cast to string.
    """
    columns_by_prefix = dict(string_columns)
    candidates = [prefix for prefix, *_ in _top_value_candidates(found, values)]
    buckets: dict[str, Column] = {}
    for prefix in candidates:
        column = columns_by_prefix[prefix]
        _, residual = _emitted_bucket_shares(prefix, found, values)
        pairs = found[prefix]
        null_bucket = len(pairs) + (residual is not None)
        bucket = F.when(column.isNull(), F.lit(null_bucket))
        for index, (value, _) in enumerate(pairs):
            bucket = bucket.when(column == F.lit(value), F.lit(index))
        buckets[prefix] = bucket.otherwise(F.lit(null_bucket if residual is None else residual))
    plan = [((left, right), buckets[right].cast("string"), True) for left, right in combinations(candidates, 2)]
    plan += [
        ((prefix, partner), (partners or {})[partner].cast("string"), False)
        for prefix in candidates
        for partner in (checked or {}).get(prefix, [])
    ]
    result: dict[tuple[str, str], dict[tuple[Any, Any], int]] = {name: {} for name, _, _ in plan}
    if not plan:
        return result
    cached = df.persist()
    try:
        for start in range(0, len(plan), _PAIR_COUNT_PAIRS_PER_CHUNK):
            chunk = plan[start : start + _PAIR_COUNT_PAIRS_PER_CHUNK]
            entries = F.explode(
                F.array(
                    *(
                        F.struct(F.lit(index).alias("p"), buckets[name[0]].alias("l"), right.alias("r"))
                        for index, (name, right, _) in enumerate(chunk)
                    )
                )
            )
            for row in cached.select(entries.alias("e")).select("e.*").groupBy("p", "l", "r").count().collect():
                name, _, bucketed = chunk[int(row["p"])]
                right_value = int(row["r"]) if bucketed else row["r"]
                result[name][(int(row["l"]), right_value)] = int(row["count"])
    finally:
        cached.unpersist()
    return result


def _meets_top_value_coverage(counts: list[tuple[str, int]] | None, non_null: int) -> bool:
    """Returns whether k-safe counts cover at least 90% of the non-null population."""
    return bool(
        counts
        and non_null > 0
        and sum(count for _, count in counts) * _MIN_CATEGORICAL_COVERAGE_DENOMINATOR
        >= non_null * _MIN_CATEGORICAL_COVERAGE_NUMERATOR
    )


def _top_values(values: Mapping[str, Any], prefix: str, non_null: int) -> list[ValueFrequency] | None:
    """Builds deterministic values only when k-safe atoms cover at least 90% of a categorical column."""
    counts = values.get(f"{prefix}_top_value_counts")
    if not counts or not _meets_top_value_coverage(counts, non_null):
        return None
    return [ValueFrequency(value=value, frequency=count / non_null) for value, count in counts]


def _numeric_stats(
    data_type: T.DataType,
    values: Mapping[str, Any],
    prefix: str,
    privacy: PrivacyPolicy,
    quantile_width: float = 0.0,
) -> NumericStats:
    include_extremes = privacy.extremes != ValueTreatment.SUPPRESSED
    top_values = _numeric_top_values(values, prefix, data_type, privacy)
    histogram = _histogram(values.get(f"{prefix}_value_counts"), data_type, privacy)
    exact = _aligned_exact_quantiles(values, prefix, data_type) if isinstance(data_type, T.DecimalType) else None
    if exact is not None:
        values = {**values, f"{prefix}_quantiles": exact}
    raw_quantiles = (
        None if histogram else _supported_quantiles(values, prefix, privacy, _NUMERIC_QUANTILE_GRID, quantile_width)
    )
    if not _exact_quantile_types(raw_quantiles, data_type):
        raw_quantiles = None
    return NumericStats(
        min=_encode_numeric(values.get(f"{prefix}_min"), data_type) if include_extremes else None,
        max=_encode_numeric(values.get(f"{prefix}_max"), data_type) if include_extremes else None,
        mean=_finite_float(values.get(f"{prefix}_mean")),
        stddev=_finite_float(values.get(f"{prefix}_stddev")),
        quantiles=_quantiles(
            raw_quantiles,
            data_type,
            include_extremes,
            values.get(f"{prefix}_min"),
            values.get(f"{prefix}_max"),
        ),
        histogram=histogram,
        top_values=top_values,
    )


def _numeric_top_values(
    values: Mapping[str, Any], prefix: str, data_type: T.DataType, privacy: PrivacyPolicy
) -> list[NumericValueFrequency] | None:
    """Returns exact, typed atoms when k-safe numeric values cover at least 90% of non-null rows."""
    counts = values.get(f"{prefix}_numeric_top_value_counts")
    non_null = int(values[f"{prefix}_non_null"])
    if not counts or non_null <= 0:
        return None
    minimum, maximum = values.get(f"{prefix}_min"), values.get(f"{prefix}_max")
    suppress_extremes = privacy.extremes == ValueTreatment.SUPPRESSED
    safe = []
    for value, count in counts:
        encoded = _encode_numeric_atom(value, data_type)
        if (
            count >= privacy.min_value_count
            and encoded is not None
            and not (suppress_extremes and value in (minimum, maximum))
        ):
            safe.append((value, encoded, count))
    if sum(count for _, _, count in safe) * _MIN_CATEGORICAL_COVERAGE_DENOMINATOR < (
        non_null * _MIN_CATEGORICAL_COVERAGE_NUMERATOR
    ):
        return None
    safe.sort(key=lambda item: (-item[2], Decimal(str(item[0]))))
    return [NumericValueFrequency(value=encoded, frequency=count / non_null) for _, encoded, count in safe]


def _encode_numeric_atom(value: object, data_type: T.DataType) -> int | float | str | None:
    """Encodes an exact numeric atom without rounding floating-point values like approximate moments."""
    if isinstance(data_type, (T.FloatType, T.DoubleType)):
        atom = float(str(value))
        return atom if isfinite(atom) else None
    return _encode_numeric(value, data_type)


def _histogram(counts: list[tuple[int, int]] | None, data_type: T.DataType, privacy: PrivacyPolicy) -> Histogram | None:
    """Builds a histogram from exact value counts, merging neighbours until every bin holds k rows.

    Bin edges are the lowest value of each bin plus the highest value of the last bin. When extremes are
    suppressed, the outer edges are widened to the nearest round numbers strictly outside the data.
    """
    if not counts:
        return None
    k = privacy.min_value_count
    bins: list[list[int]] = []
    for value, count in counts:
        if bins and bins[-1][2] < k:
            bins[-1][1:] = [value, bins[-1][2] + count]
        else:
            bins.append([value, value, count])
    if len(bins) > 1 and bins[-1][2] < k:
        _, high, count = bins.pop()
        bins[-1][1:] = [high, bins[-1][2] + count]
    if len(bins) < 2:
        return None
    edges = [low for low, _, _ in bins] + [bins[-1][1]]
    suppressed = privacy.extremes == ValueTreatment.SUPPRESSED
    if suppressed:
        step = 10 ** (len(str(edges[-1] - edges[0])) - 1)
        edges[0], edges[-1] = (edges[0] - 1) // step * step, (edges[-1] // step + 1) * step
        bound = 2 ** _INTEGER_BITS[type(data_type)]
        if edges[0] < -bound or edges[-1] >= bound:
            return None
    return Histogram(
        edges=cast("list[int | float | str]", [_encode_numeric(edge, data_type) for edge in edges]),
        counts=[count for _, _, count in bins],
        generalized_outer_edges=suppressed,
    )


def _supported_quantiles(
    values: Mapping[str, Any],
    prefix: str,
    privacy: PrivacyPolicy,
    grid: tuple[float, ...],
    min_width: float = 0.0,
) -> list[tuple[float, Any]] | None:
    """Returns (q, value) pairs of `grid` thinned so every interval covers `min_value_count` non-null rows.

    An interior point is kept when the interval from the last kept point and the interval to q=1 both cover k rows
    and are at least `min_width` wide, so dropping q=0 or q=1 later (suppressed extremes) still leaves k rows beyond
    every remaining point.
    """
    raw = values.get(f"{prefix}_quantiles")
    support = values.get(f"{prefix}_non_null")
    k = privacy.min_value_count
    if not isinstance(raw, list) or not isinstance(support, int) or support < k * QUANTILE_INTERVALS:
        return None
    kept: list[tuple[float, Any]] = []
    last = 0.0
    for q, value in zip(grid, raw, strict=True):
        width = min(q - last, 1.0 - q)
        if q in (0.0, 1.0) or (interval_holds_k(width, support, k) and width >= min_width - 1e-9):
            kept.append((q, value))
            last = q
    return kept


def _exact_quantile_types(pairs: list[tuple[float, Any]] | None, data_type: T.DataType) -> bool:
    if pairs is None:
        return True
    if isinstance(data_type, T.DecimalType):
        return all(isinstance(value, Decimal) and value.as_tuple().exponent == -data_type.scale for _, value in pairs)
    if isinstance(data_type, T.LongType):
        return all(isinstance(value, int) and not isinstance(value, bool) for _, value in pairs)
    return True


def _quantiles(
    pairs: list[tuple[float, Any]] | None,
    data_type: T.DataType,
    include_extremes: bool,
    minimum: object,
    maximum: object,
) -> list[Quantile] | None:
    if pairs is None:
        return None
    if not include_extremes:
        pairs = [(q, value) for q, value in pairs if q not in (0.0, 1.0) and value not in (minimum, maximum)]
    encoded = [Quantile(q=q, value=value) for q, raw in pairs if (value := _encode_numeric(raw, data_type)) is not None]
    return encoded or None


def _encode_numeric(value: object, data_type: T.DataType) -> int | float | str | None:
    if value is None:
        return None
    if isinstance(data_type, (T.LongType, T.DecimalType)):
        return str(value) if not isinstance(value, Decimal) else format(value, "f")
    if isinstance(data_type, (T.FloatType, T.DoubleType)):
        return _finite_float(value)
    if isinstance(value, int | float):
        return value
    raise TypeError(f"unexpected numeric value {value!r}")


def _finite_float(value: object) -> float | None:
    if value is None:
        return None
    result = float(str(value))
    # Distributed floating aggregates can differ in the final machine digits as
    # partition results arrive in a different order. Canonicalize beyond Spark's
    # meaningful precision so repeated profiles serialize byte-identically.
    return float(f"{result:.12g}") if isfinite(result) else None


def _length_stats(values: Mapping[str, Any], prefix: str, *, include_stddev: bool) -> LengthStats:
    return LengthStats(
        min=values.get(f"{prefix}_length_min"),
        max=values.get(f"{prefix}_length_max"),
        mean=_finite_float(values.get(f"{prefix}_length_mean")),
        stddev=_finite_float(values.get(f"{prefix}_length_stddev")) if include_stddev else None,
    )


def _temporal_stats(
    data_type: T.DataType, values: Mapping[str, Any], prefix: str, privacy: PrivacyPolicy
) -> TemporalStats:
    include_extremes = privacy.extremes != ValueTreatment.SUPPRESSED
    raw_quantiles = _supported_quantiles(values, prefix, privacy, _QUANTILE_GRID)
    minimum = _encode_temporal(values.get(f"{prefix}_min"), data_type)
    maximum = _encode_temporal(values.get(f"{prefix}_max"), data_type)
    return TemporalStats(
        min=minimum if include_extremes else None,
        max=maximum if include_extremes else None,
        quantiles=_temporal_quantiles(raw_quantiles, data_type, include_extremes, minimum, maximum),
    )


def _temporal_quantile_key(column: Column, data_type: T.DataType) -> Column:
    """Maps temporal values to exact ordered integer keys for percentile_approx."""
    if isinstance(data_type, T.DateType):
        return F.unix_date(column)
    if isinstance(data_type, _time_types()):
        seconds = F.second(column).cast("decimal(16,6)")
        return (F.hour(column) * 3_600_000_000 + F.minute(column) * 60_000_000 + seconds * 1_000_000).cast("long")
    return F.unix_micros(column.cast("timestamp"))


def _temporal_quantiles(
    pairs: list[tuple[float, Any]] | None,
    data_type: T.DataType,
    include_extremes: bool,
    minimum: str | None,
    maximum: str | None,
) -> list[Quantile] | None:
    if pairs is None:
        return None
    encoded = [(q, _encode_temporal_key(int(value), data_type)) for q, value in pairs]
    if not include_extremes:
        encoded = [(q, value) for q, value in encoded if q not in (0.0, 1.0) and value not in (minimum, maximum)]
    return [Quantile(q=q, value=value) for q, value in encoded] or None


def _encode_temporal_key(value: int, data_type: T.DataType) -> str:
    if isinstance(data_type, T.DateType):
        return (date(1970, 1, 1) + timedelta(days=value)).isoformat()
    if isinstance(data_type, _time_types()):
        hours, remainder = divmod(value, 3_600_000_000)
        minutes, remainder = divmod(remainder, 60_000_000)
        seconds, micros = divmod(remainder, 1_000_000)
        return canonicalize_iso_fraction(time(hours, minutes, seconds, micros).isoformat())
    moment = datetime(1970, 1, 1) + timedelta(microseconds=value)
    timespec = "microseconds" if moment.microsecond else "seconds"
    rendered = canonicalize_iso_fraction(moment.isoformat(timespec=timespec))
    return rendered if isinstance(data_type, _timestamp_ntz_types()) else f"{rendered}Z"


def _temporal_extreme_literal(extreme: Column, data_type: T.DataType) -> Column:
    """Formats a min/max temporal aggregate as a canonical ISO string in the UTC session."""
    if isinstance(data_type, (T.DateType, *_time_types())):
        return extreme.cast("string")
    # Timestamp and timestamp_ntz: always six fractional digits from Spark, then strip .000000
    # in Python so whole-second values keep the existing `...:00Z` form.
    return F.date_format(extreme, _TIMESTAMP_FORMAT)


def _encode_temporal(value: object, data_type: T.DataType) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return _encode_temporal_string(value, data_type)
    if isinstance(data_type, T.DateType) and isinstance(value, date) and not isinstance(value, datetime):
        return value.isoformat()
    if isinstance(data_type, _time_types()) and isinstance(value, time):
        return canonicalize_iso_fraction(value.isoformat())
    if not isinstance(value, datetime):
        raise TypeError(f"unexpected temporal value {value!r}")
    if isinstance(data_type, _timestamp_ntz_types()):
        body = value.replace(tzinfo=None)
        timespec = "microseconds" if body.microsecond else "seconds"
        return canonicalize_iso_fraction(body.isoformat(timespec=timespec))
    utc = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    body = utc.replace(tzinfo=None)
    timespec = "microseconds" if body.microsecond else "seconds"
    return f"{canonicalize_iso_fraction(body.isoformat(timespec=timespec))}Z"


def _encode_temporal_string(value: str, data_type: T.DataType) -> str:
    """Encodes a temporal value rendered in the UTC Spark session.

    Fractional seconds are canonicalized to exactly six digits when non-zero (and omitted
    when zero) so profile literals round-trip through Python 3.10 `fromisoformat`.
    """
    rendered = canonicalize_iso_fraction(value.replace(" ", "T"))
    if isinstance(data_type, (*_timestamp_ntz_types(), T.DateType, *_time_types())):
        return rendered
    return rendered if rendered.endswith("Z") else f"{rendered}Z"


def _logical_type(data_type: T.DataType) -> LogicalType:
    mappings: list[tuple[type[T.DataType], LogicalType]] = [
        (T.NullType, LogicalType.NULL),
        (T.BooleanType, LogicalType.BOOLEAN),
        (T.ByteType, LogicalType.INT8),
        (T.ShortType, LogicalType.INT16),
        (T.IntegerType, LogicalType.INT32),
        (T.LongType, LogicalType.INT64),
        (T.FloatType, LogicalType.FLOAT32),
        (T.DoubleType, LogicalType.FLOAT64),
        (T.DecimalType, LogicalType.DECIMAL),
        (T.StringType, LogicalType.STRING),
        *((kind, LogicalType.STRING) for kind in _bounded_string_types()),
        (T.BinaryType, LogicalType.BINARY),
        (T.DateType, LogicalType.DATE),
        *((kind, LogicalType.TIME) for kind in _time_types()),
        (T.TimestampType, LogicalType.TIMESTAMP),
        *((kind, LogicalType.TIMESTAMP_NTZ) for kind in _timestamp_ntz_types()),
        (T.CalendarIntervalType, LogicalType.INTERVAL),
        *((kind, LogicalType.INTERVAL) for kind in _interval_types()),
        (T.StructType, LogicalType.STRUCT),
        (T.ArrayType, LogicalType.ARRAY),
        (T.MapType, LogicalType.MAP),
        *((kind, LogicalType.VARIANT) for kind in _variant_types()),
        *((kind, LogicalType.VARIANT) for kind in _spatial_types()),
    ]
    for spark_type, logical_type in mappings:
        if isinstance(data_type, spark_type):
            return logical_type
    if isinstance(data_type, T.UserDefinedType):
        return _logical_type(data_type.sqlType())
    raise TypeError(f"unsupported Spark data type: {data_type}")


def _timestamp_ntz_types() -> tuple[type[T.DataType], ...]:
    kind = getattr(T, "TimestampNTZType", None)
    return (kind,) if kind is not None else ()


def _interval_types() -> tuple[type[T.DataType], ...]:
    return tuple(
        kind
        for name in ("DayTimeIntervalType", "YearMonthIntervalType")
        if (kind := getattr(T, name, None)) is not None
    )


def _variant_types() -> tuple[type[T.DataType], ...]:
    kind = getattr(T, "VariantType", None)
    return (kind,) if kind is not None else ()


def _temporal_types() -> tuple[type[T.DataType], ...]:
    return (*_TEMPORAL_TYPES, *_time_types(), *_timestamp_ntz_types())


def _bounded_string_types() -> tuple[type[T.DataType], ...]:
    return tuple(kind for name in ("CharType", "VarcharType") if (kind := getattr(T, name, None)) is not None)


def _string_types() -> tuple[type[T.DataType], ...]:
    return (T.StringType, *_bounded_string_types())


def _time_types() -> tuple[type[T.DataType], ...]:
    kind = getattr(T, "TimeType", None)
    return (kind,) if kind is not None else ()


def _spatial_types() -> tuple[type[T.DataType], ...]:
    return tuple(kind for name in ("GeometryType", "GeographyType") if (kind := getattr(T, name, None)) is not None)
