"""Pydantic models for the dbldatagen profile spec.

A `Profile` describes one or more tables and the relationships between them
without holding raw rows. It is the contract between profiling engines and
consumers such as data generators and the benchmark's reference sampler. Every
block except the basic schema, row count, and null information is optional so
engines can fill it in over time.

Literal values (statistics, histogram edges, and constraint bounds or values)
are typed by the column's logical type: `decimal`, `int64`, and `uint64` values
are canonical decimal strings so they survive JSON without loss, other numeric
values are JSON numbers, temporal values are ISO-8601 strings, `string` values
are strings, and `boolean` values are booleans.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from itertools import pairwise
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationInfo, model_validator


SPEC_VERSION = "0.11.0"
COMPOSITION_SPEC_VERSION = "0.10.0"
BASE_SPEC_VERSION = "0.9.0"
SUPPORTED_MAJOR_VERSION = int(SPEC_VERSION.split(".", maxsplit=1)[0])
STRICT_CONTEXT_KEY = "strict"
DEFAULT_MIN_VALUE_COUNT = 10
QUANTILE_INTERVALS = 6
DP_FAMILIES = ("counts", "distributions", "top_values", "patterns", "dependencies", "relationships")
DP_DEFAULT_WEIGHTS = {
    "counts": 0.2,
    "distributions": 0.35,
    "top_values": 0.2,
    "patterns": 0.1,
    "dependencies": 0.1,
    "relationships": 0.05,
}
DP_MIN_SIGMA = 2.0
DP_PEARSON_SCALE = 1024
# dp-mode mechanism table: mechanism -> (family, sensitivity factor). A table statistic has L2 sensitivity
# `factor * m`, where `m` is the table's rows per unit. A relationship statistic moves by 1 per parent row and by
# `factor` per child row: `m_parent + factor * m_child` when both tables share the unit, else the larger of the two.
DP_MECHANISMS: dict[str, tuple[str, float]] = {
    "rows": ("counts", 1.0),
    "nulls": ("counts", 1.0),
    "true": ("counts", 1.0),
    "distinct": ("counts", 1.0),
    "repetition": ("counts", math.sqrt(2)),
    "range": ("distributions", 1.0),
    "support": ("distributions", 1.0),
    "shape": ("distributions", 1.0),
    "top_values": ("top_values", 1.0),
    "patterns": ("patterns", 1.0),
    "pearson": ("dependencies", DP_PEARSON_SCALE * math.sqrt(6)),
    "cramers_v": ("dependencies", 1.0),
    "temporal_pair": ("dependencies", math.sqrt(3)),
    "orphans": ("relationships", 1.0),
    "fan_out": ("relationships", math.sqrt(2)),
}
DP_SELECTION_MECHANISMS = frozenset({"top_values", "patterns"})
_ROW_TOLERANCE = 1e-9

Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
Count = Annotated[int, Field(ge=0)]
Scalar = bool | int | float | str

_INTEGER_RE = re.compile(r"^-?(0|[1-9]\d*)$")
_UNSIGNED_RE = re.compile(r"^(0|[1-9]\d*)$")
_DECIMAL_RE = re.compile(r"^-?(0|[1-9]\d*)(\.\d+)?$")
_DATE = r"\d{4}-\d{2}-\d{2}"
_TIME = r"\d{2}:\d{2}:\d{2}(\.\d{1,9})?"
# Fractional seconds before an optional UTC offset / Z. Spec allows 1-9 digits; Python 3.10's
# fromisoformat only accepts 0, 3, or 6, so parsers normalize through this pattern.
_ISO_FRACTION_RE = re.compile(r"(\.\d{1,9})(?=(Z|[+-]\d{2}:\d{2})?$)")
_ISO_FRACTION_ANY_RE = re.compile(r"(\.\d+)(?=(Z|[+-]\d{2}:\d{2})?$)")


class _SpecModel(BaseModel):
    """Base model for every spec type.

    Unknown fields are ignored so that readers accept profiles written against a
    newer minor spec version. Validation with the strict context flag set rejects
    unknown fields instead; producers and tests use it to check their output.
    """

    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _reject_unknown_fields(cls, data: object, info: ValidationInfo) -> object:
        if isinstance(data, dict) and info.context and info.context.get(STRICT_CONTEXT_KEY):
            unknown = sorted(set(data) - set(cls.model_fields))
            if unknown:
                raise ValueError(f"{cls.__name__} has unknown fields {unknown}")
        return data


class LogicalType(str, Enum):
    """Engine-neutral logical column type covering the Spark and Arrow type families."""

    NULL = "null"
    BOOLEAN = "boolean"
    INT8 = "int8"
    INT16 = "int16"
    INT32 = "int32"
    INT64 = "int64"
    UINT8 = "uint8"
    UINT16 = "uint16"
    UINT32 = "uint32"
    UINT64 = "uint64"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    DECIMAL = "decimal"
    STRING = "string"
    BINARY = "binary"
    DATE = "date"
    TIME = "time"
    TIMESTAMP = "timestamp"
    TIMESTAMP_NTZ = "timestamp_ntz"
    INTERVAL = "interval"
    STRUCT = "struct"
    ARRAY = "array"
    MAP = "map"
    VARIANT = "variant"


EXACT_INTEGER_TYPES = frozenset(
    {
        LogicalType.INT8,
        LogicalType.INT16,
        LogicalType.INT32,
        LogicalType.UINT8,
        LogicalType.UINT16,
        LogicalType.UINT32,
    }
)
FLOAT_TYPES = frozenset({LogicalType.FLOAT32, LogicalType.FLOAT64})
STRING_ENCODED_TYPES = frozenset({LogicalType.INT64, LogicalType.UINT64, LogicalType.DECIMAL})
NUMERIC_TYPES = EXACT_INTEGER_TYPES | FLOAT_TYPES | STRING_ENCODED_TYPES
TEMPORAL_TYPES = frozenset({LogicalType.DATE, LogicalType.TIME, LogicalType.TIMESTAMP, LogicalType.TIMESTAMP_NTZ})
COLLECTION_TYPES = frozenset({LogicalType.ARRAY, LogicalType.MAP})
UNSIGNED_TYPES = frozenset({LogicalType.UINT8, LogicalType.UINT16, LogicalType.UINT32, LogicalType.UINT64})
MAX_UTC_OFFSET = timedelta(hours=18)

_STRING_LITERAL_RES = {
    LogicalType.DECIMAL: _DECIMAL_RE,
    LogicalType.INT64: _INTEGER_RE,
    LogicalType.UINT64: _UNSIGNED_RE,
    LogicalType.DATE: re.compile(rf"^{_DATE}$"),
    LogicalType.TIME: re.compile(rf"^{_TIME}$"),
    LogicalType.TIMESTAMP: re.compile(rf"^{_DATE}T{_TIME}(Z|[+-]\d{{2}}:\d{{2}})$"),
    LogicalType.TIMESTAMP_NTZ: re.compile(rf"^{_DATE}T{_TIME}$"),
    LogicalType.STRING: re.compile(r".*", re.DOTALL),
}
_JSON_LITERAL_TYPES: dict[LogicalType, tuple[type, ...]] = {
    **dict.fromkeys(EXACT_INTEGER_TYPES, (int,)),
    **dict.fromkeys(FLOAT_TYPES, (int, float)),
    LogicalType.BOOLEAN: (bool,),
}


def is_valid_literal(value: object, column: ColumnProfile) -> bool:
    """Returns whether `value` is a correctly encoded literal for the column's logical type.

    Args:
        value: Literal value taken from parsed JSON.
        column: Column the value belongs to.

    Returns:
        True when `value` follows the spec's encoding rule for the column's logical
        type, or when the spec defines no rule for the type.
    """
    logical_type = column.logical_type
    pattern = _STRING_LITERAL_RES.get(logical_type)
    if pattern is not None:
        return isinstance(value, str) and pattern.fullmatch(value) is not None and _is_in_domain(value, column)
    types = _JSON_LITERAL_TYPES.get(logical_type)
    if types is None:
        return True
    is_bool = isinstance(value, bool)
    if logical_type in UNSIGNED_TYPES:
        return isinstance(value, int) and not is_bool and value >= 0
    return isinstance(value, types) and is_bool == (logical_type == LogicalType.BOOLEAN)


def _is_in_domain(value: str, column: ColumnProfile) -> bool:
    """Returns whether a well-formed string literal fits the column's decimal precision or is a real date or time.

    Args:
        value: String literal that already matches the format for the column's logical type.
        column: Column the value belongs to.

    Returns:
        True when a decimal fits `precision` and `scale`, a temporal value parses to a real date or time with a UTC
        offset within 18 hours, or the type has no further rule.
    """
    if column.logical_type == LogicalType.DECIMAL and column.precision is not None and column.scale is not None:
        whole, _, fraction = value.lstrip("-").partition(".")
        whole_digits = 0 if whole == "0" else len(whole)
        return len(fraction) <= column.scale and whole_digits <= column.precision - column.scale
    if column.logical_type in TEMPORAL_TYPES:
        try:
            parsed = parse_temporal(value, column.logical_type)
        except ValueError:
            return False
        offset = parsed.utcoffset() if isinstance(parsed, datetime) else None
        return offset is None or abs(offset) <= MAX_UTC_OFFSET
    return True


def canonicalize_iso_fraction(value: str) -> str:
    """Returns `value` with fractional seconds in the producer canonical form.

    When a sub-second component is present and non-zero, it is normalized to exactly
    six digits (microseconds; longer fractions are truncated). An all-zero fraction is
    omitted. This matches Spark's microsecond timestamps and avoids Python 3.10's
    `fromisoformat` rejecting odd-length fractions such as Spark's cast-to-string output.
    """
    match = _ISO_FRACTION_ANY_RE.search(value)
    if match is None:
        return value
    digits = match.group(1)[1:]
    if int(digits) == 0:
        return value[: match.start()] + value[match.end() :]
    normalized = (digits + "000000")[:6]
    return f"{value[: match.start()]}.{normalized}{value[match.end() :]}"


def _normalize_iso_fraction_for_parse(value: str) -> str:
    """Pads or truncates fractional seconds to six digits for Python 3.10 `fromisoformat`."""
    match = _ISO_FRACTION_RE.search(value)
    if match is None:
        return value
    digits = match.group(1)[1:]
    if len(digits) == 6:
        return value
    digits = digits.ljust(6, "0") if len(digits) < 6 else digits[:6]
    return f"{value[: match.start(1)]}.{digits}{value[match.end(1) :]}"


def parse_temporal(value: str, logical_type: LogicalType) -> date | time | datetime:
    """Parses an ISO-8601 date, time, or timestamp literal from a profile.

    Accepts 1-9 fractional digits (the spec maximum) on Python 3.10 by normalizing to
    microseconds before calling `fromisoformat`. `Z` is treated as UTC. Sub-microsecond
    digits beyond six are truncated.

    Raises:
        ValueError: If `value` is not a real date, time, or timestamp for `logical_type`.
    """
    if logical_type == LogicalType.DATE:
        return date.fromisoformat(value)
    if logical_type == LogicalType.TIME:
        return time.fromisoformat(_normalize_iso_fraction_for_parse(value))
    normalized = _normalize_iso_fraction_for_parse(value.replace("Z", "+00:00"))
    return datetime.fromisoformat(normalized)


def _to_decimal(value: Scalar) -> Decimal:
    """Converts a JSON number or canonical decimal string to a `Decimal`.

    Raises:
        ValueError: If `value` is a string that is not a canonical decimal.
    """
    if isinstance(value, bool) or (isinstance(value, str) and _DECIMAL_RE.fullmatch(value) is None):
        raise ValueError(f"{value!r} is not a number or canonical decimal string")
    return Decimal(str(value))


class Cardinality(str, Enum):
    """Bucket for the number of distinct non-null values in a column.

    Buckets are checked in this order: `unique` when every non-null value is
    distinct, `constant` for exactly one distinct value, `low` for at most 100
    distinct values, `high` when distinct values exceed 10% of non-null rows, and
    `medium` otherwise.
    """

    CONSTANT = "constant"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNIQUE = "unique"


class DistinctCount(_SpecModel):
    """Number of distinct non-null values in a column.

    Attributes:
        value: Distinct value count.
        exact: Whether the count is exact (true) or an approximation such as HyperLogLog (false).
    """

    value: Count
    exact: bool


class RepetitionBucket(_SpecModel):
    """Frequency-of-frequencies bucket for anonymous column values.

    ``distinct_count`` values each occur between ``min`` and ``max`` times. An
    omitted ``max`` means the final bucket has no upper bound.
    """

    min: Annotated[int, Field(ge=1)]
    max: Annotated[int, Field(ge=1)] | None = None
    distinct_count: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def _check_bounds(self) -> RepetitionBucket:
        if self.max is not None and self.max < self.min:
            raise ValueError("RepetitionBucket.max must be at least min")
        return self


class Quantile(_SpecModel):
    """Value at a given quantile of the non-null values.

    Attributes:
        q: Quantile in [0, 1], e.g. 0.5 for the median.
        value: Value at the quantile, encoded by the column's logical type.
    """

    q: Fraction
    value: Scalar


class NumericValueFrequency(_SpecModel):
    """Exact numeric value and its share of the non-null values."""

    value: Scalar
    frequency: Fraction


class Histogram(_SpecModel):
    """Histogram over the non-null values of a numeric column.

    Bin `i` holds values in `[edges[i], edges[i + 1])`; the last bin also holds
    `edges[-1]`. The edges span every profiled value, so no value falls outside
    the bins and the counts add up to the number of non-null values profiled.

    Attributes:
        edges: Non-decreasing bin edges, encoded by the column's logical type; one more than the number of bins.
        counts: Number of values in each bin.
        sampled: Whether the counts come from a sample rather than every row (default false).
        generalized_outer_edges: Whether the first and last edges were rounded or widened rather than being the exact
            data extremes (default false). Must be true when `privacy.extremes` is "suppressed".
    """

    edges: list[Scalar] = Field(min_length=2)
    counts: list[Count]
    sampled: bool = False
    generalized_outer_edges: bool = False

    @model_validator(mode="after")
    def _check_shape(self) -> Histogram:
        if len(self.counts) != len(self.edges) - 1:
            raise ValueError("Histogram.counts must have exactly one fewer entry than Histogram.edges")
        edges = [_to_decimal(edge) for edge in self.edges]
        if any(left > right for left, right in pairwise(edges)):
            raise ValueError("Histogram.edges must be non-decreasing")
        return self


class NumericStats(_SpecModel):
    """Distribution statistics for an integer, floating-point, or decimal column.

    Attributes:
        min: Optional smallest value, encoded by the column's logical type.
        max: Optional largest value, encoded by the column's logical type.
        mean: Optional arithmetic mean, as an approximate JSON number.
        stddev: Optional sample standard deviation, as an approximate JSON number.
        quantiles: Optional list of quantiles.
        histogram: Optional histogram.
        top_values: Optional frequent numeric atoms. Values use the column's exact literal encoding.
    """

    min: Scalar | None = None
    max: Scalar | None = None
    mean: float | None = None
    stddev: Annotated[float, Field(ge=0.0)] | None = None
    quantiles: list[Quantile] | None = None
    histogram: Histogram | None = None
    top_values: list[NumericValueFrequency] | None = None

    @model_validator(mode="after")
    def _check_top_values(self) -> NumericStats:
        values = [_to_decimal(entry.value) for entry in self.top_values or []]
        if len(values) != len(set(values)):
            raise ValueError("NumericStats.top_values values must be distinct")
        if sum(entry.frequency for entry in self.top_values or []) > 1.0 + _ROW_TOLERANCE:
            raise ValueError("NumericStats.top_values frequencies must sum to at most 1")
        return self


class LengthStats(_SpecModel):
    """Distribution of lengths: characters for strings, entries for arrays and maps.

    Attributes:
        min: Optional shortest length.
        max: Optional longest length.
        mean: Optional mean length.
        stddev: Optional sample standard deviation of the length.
        quantiles: Optional list of length quantiles.
    """

    min: Count | None = None
    max: Count | None = None
    mean: Annotated[float, Field(ge=0.0)] | None = None
    stddev: Annotated[float, Field(ge=0.0)] | None = None
    quantiles: list[Quantile] | None = None


class Pattern(_SpecModel):
    """Regular expression that matches part of a string column.

    Attributes:
        regex: Regular expression that a matching value satisfies in full.
        coverage: Fraction of non-null values that match the expression; must cover at least
            `privacy.min_value_count` rows. Values listed in the column's `top_values` are not counted, so with
            top values present, patterns describe only the remainder.

    On direct identifiers, secrets, and free text, every letter and digit in `regex` must be a character class, except
    for at most one literal email domain that ends the regex right after `@` (letters, digits, `-`, and escaped dots,
    such as `[a-z]{4,8}@example\\.com`). A producer may emit that domain only when at least `privacy.min_value_count`
    rows of the column share it; validation checks the suffix's form and the pattern's coverage, not the domain's rows.
    """

    regex: str
    coverage: Fraction


class ValueFrequency(_SpecModel):
    """Frequent value and its share of the column.

    Attributes:
        value: The value.
        frequency: Fraction of non-null values equal to `value`.
    """

    value: str
    frequency: Fraction


class CompositionBin(_SpecModel):
    """Fixed-grid interval [lower, upper), with numeric mass and source-value support.

    The first/last bins absorb observations beyond their outer edges. Bounds are public
    grid boundaries selected only from cells supported by k source values. The last share cell includes 1.
    Word-length counts count tokens; support counts distinct non-null source values.
    """

    lower: Annotated[float, Field(ge=0.0, strict=True, allow_inf_nan=False)]
    upper: Annotated[float, Field(gt=0.0, strict=True, allow_inf_nan=False)]
    count: Annotated[int, Field(ge=1, strict=True)]
    support: Annotated[int, Field(ge=1, strict=True)]
    lower_support: Annotated[int, Field(ge=1, strict=True)] | None = None
    upper_support: Annotated[int, Field(ge=1, strict=True)] | None = None

    @model_validator(mode="after")
    def _bounds(self) -> CompositionBin:
        if self.lower >= self.upper or self.support > self.count:
            raise ValueError("composition interval requires lower < upper and support <= count")
        return self


class TextComposition(_SpecModel):
    """Coarse numeric histograms for free text; no observed characters or words.

    Shares use Python/Unicode letter, decimal-digit, whitespace and uppercase classes;
    punctuation is the remaining characters. Words are non-whitespace runs.
    """

    letters: list[CompositionBin] = Field(min_length=1, max_length=16)
    digits: list[CompositionBin] = Field(min_length=1, max_length=16)
    whitespace: list[CompositionBin] = Field(min_length=1, max_length=16)
    punctuation: list[CompositionBin] = Field(min_length=1, max_length=16)
    uppercase: list[CompositionBin] = Field(min_length=1, max_length=16)
    value_length: list[CompositionBin] = Field(min_length=1, max_length=32)
    word_length: list[CompositionBin] | None = Field(default=None, min_length=1, max_length=32)
    words_per_value: list[CompositionBin] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def _grids(self) -> TextComposition:
        for name in type(self).model_fields:
            bins = getattr(self, name)
            grid = (
                COMPOSITION_COUNT_GRID
                if name in {"word_length", "words_per_value", "value_length"}
                else COMPOSITION_SHARE_GRID
            )
            for index, item in enumerate(bins or []):
                if item.lower not in grid or item.upper not in grid:
                    raise ValueError("composition bounds must use the public grid")
                if index and bins[index - 1].upper > item.lower:
                    raise ValueError("composition intervals must be ordered and disjoint")
        return self


COMPOSITION_SHARE_GRID = (0.0, 0.000000001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPOSITION_COUNT_GRID = tuple(
    float(n)
    for n in (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        8,
        10,
        12,
        16,
        20,
        24,
        32,
        40,
        48,
        64,
        80,
        96,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        65536,
        1048576,
        16777216,
        2147483648,
    )
)


class StringStats(_SpecModel):
    """Statistics for a string column.

    Attributes:
        composition: Optional k-supported, numeric-only free-text composition histograms.
        length: Optional distribution of value lengths.
        patterns: Optional regular expressions with the fraction of values each one matches.
        top_values: Optional most frequent values; each value must occur in at
            least `privacy.min_value_count` rows.
    """

    composition: TextComposition | None = None
    length: LengthStats | None = None
    patterns: list[Pattern] | None = None
    top_values: list[ValueFrequency] | None = None


class TemporalStats(_SpecModel):
    """Statistics for a date, time, or timestamp column.

    Values are ISO-8601 strings: `YYYY-MM-DD` for `date`, `HH:MM:SS[.f]` for
    `time`, `YYYY-MM-DDTHH:MM:SS[.f]` followed by `Z` or `+HH:MM` for
    `timestamp`, and the same without an offset for `timestamp_ntz`. Fractions
    have up to nine digits. Producers emit exactly six fractional digits when the
    value has a non-zero sub-second component and omit the fraction otherwise.

    Attributes:
        min: Optional earliest value.
        max: Optional latest value.
        quantiles: Optional list of quantiles.
    """

    min: str | None = None
    max: str | None = None
    quantiles: list[Quantile] | None = None


class BooleanStats(_SpecModel):
    """Statistics for a boolean column.

    Attributes:
        true_fraction: Fraction of non-null values that are true.
    """

    true_fraction: Fraction


class PiiClass(str, Enum):
    """Semantic class of personally identifying data."""

    EMAIL = "email"
    PHONE = "phone"
    PERSON_NAME = "person_name"
    STREET_ADDRESS = "street_address"
    CITY = "city"
    POSTAL_CODE = "postal_code"
    NATIONAL_ID = "national_id"
    CREDIT_CARD = "credit_card"
    IBAN = "iban"
    IP_ADDRESS = "ip_address"
    DATE_OF_BIRTH = "date_of_birth"
    ACCOUNT_ID = "account_id"
    SECRET_TOKEN = "secret_token"
    FREE_TEXT_PII = "free_text_pii"
    OTHER = "other"


class Sensitivity(str, Enum):
    """Privacy sensitivity taxonomy shared with the benchmark catalog."""

    DIRECT_IDENTIFIER = "direct_identifier"
    QUASI_IDENTIFIER = "quasi_identifier"
    SECRET = "secret"
    FREE_TEXT = "free_text"


class EvidenceMethod(str, Enum):
    """Detection method behind a semantic classification."""

    COLUMN_NAME = "column_name"
    EMAIL = "email"
    PHONE = "phone"
    LUHN = "luhn"
    IBAN_MOD97 = "iban_mod97"
    US_SSN = "us_ssn"
    IP_ADDRESS = "ip_address"
    UUID = "uuid"
    OPAQUE_TOKEN_ENTROPY = "opaque_token_entropy"
    PLAUSIBLE_AGE = "plausible_age"
    SAMPLE_UNIQUENESS = "sample_uniqueness"
    PII_SPAN = "pii_span"
    POLICY_COLUMN = "policy_column"
    POLICY_COLUMN_GENERIC = "policy_column_generic"


class SemanticEvidence(_SpecModel):
    """Detection method and its sampled match rate, without source values."""

    method: EvidenceMethod
    match_rate: Fraction

    @model_validator(mode="before")
    @classmethod
    def _forbid_value_fields(cls, data: object) -> object:
        if isinstance(data, dict) and set(data) != {"method", "match_rate"}:
            raise ValueError("semantic evidence contains only method and match_rate")
        return data


class Semantic(_SpecModel):
    """Detected semantic meaning and sensitivity of a column."""

    pii_class: PiiClass
    sensitivity: Sensitivity
    confidence: Fraction
    evidence: list[SemanticEvidence] = Field(default_factory=list)


class ColumnProfile(_SpecModel):
    """Profile of a single column, or of a field nested inside a complex column.

    Nested types use `children`: a struct lists its fields, an array has one child
    named "element", and a map has two children named "key" and "value". Child
    statistics are computed over all nested values, not over rows.

    Attributes:
        name: Column or field name.
        logical_type: Engine-neutral logical type.
        source_type: Type name as reported by the source system, e.g. "decimal(10,2)".
        nullable: Whether the schema allows nulls.
        null_fraction: Fraction of values that are null.
        precision: Total digits; required for `decimal` and absent otherwise.
        scale: Digits after the decimal point; required for `decimal` and absent otherwise.
        children: Nested field profiles; required for `struct`, `array`, and `map`, absent otherwise.
        distinct_count: Optional number of distinct non-null values.
        repetition: Optional frequency-of-frequencies buckets for anonymous string or integer values.
        cardinality: Optional cardinality bucket.
        numeric: Optional statistics for numeric types.
        string: Optional statistics for `string`.
        temporal: Optional statistics for `date`, `time`, `timestamp`, and `timestamp_ntz`.
        boolean: Optional statistics for `boolean`.
        collection_length: Optional distribution of entry counts for non-null `array` and `map` values.
        value_count: Optional number of values, including nulls, that a nested column's statistics cover. Only valid
            on nested columns; required on `array` and `map` children, and on their descendants, that carry
            `patterns` or `top_values`. Struct fields without it inherit their parent's count.
    """

    name: str = Field(min_length=1)
    logical_type: LogicalType
    source_type: str
    nullable: bool
    null_fraction: Fraction
    precision: Annotated[int, Field(ge=1)] | None = None
    scale: Count | None = None
    children: list[ColumnProfile] | None = None
    distinct_count: DistinctCount | None = None
    repetition: list[RepetitionBucket] | None = Field(default=None, min_length=1)
    cardinality: Cardinality | None = None
    numeric: NumericStats | None = None
    string: StringStats | None = None
    temporal: TemporalStats | None = None
    boolean: BooleanStats | None = None
    collection_length: LengthStats | None = None
    value_count: Count | None = None
    semantic: Semantic | None = None

    @model_validator(mode="after")
    def _check_type_consistency(self) -> ColumnProfile:  # noqa: PLR0912
        kind = self.logical_type
        if not self.nullable and self.null_fraction > 0:
            raise ValueError(f"column {self.name!r} is not nullable but has null_fraction={self.null_fraction}")
        if (kind == LogicalType.DECIMAL) != (self.precision is not None and self.scale is not None):
            raise ValueError(f"column {self.name!r}: precision and scale are required for decimal and only decimal")
        if self.precision is not None and self.scale is not None and self.scale > self.precision:
            raise ValueError(f"column {self.name!r}: scale must not exceed precision")
        _check_children(self)
        allowed = {
            "numeric": kind in NUMERIC_TYPES,
            "string": kind == LogicalType.STRING,
            "temporal": kind in TEMPORAL_TYPES,
            "boolean": kind == LogicalType.BOOLEAN,
            "collection_length": kind in COLLECTION_TYPES,
        }
        for block, ok in allowed.items():
            if getattr(self, block) is not None and not ok:
                raise ValueError(f"column {self.name!r}: {block} stats are not valid for logical_type={kind.value}")
        if self.repetition is not None:
            if kind not in EXACT_INTEGER_TYPES | {LogicalType.INT64, LogicalType.UINT64, LogicalType.STRING}:
                raise ValueError(f"column {self.name!r}: repetition is valid only for string and integer columns")
            if self.repetition[0].min != 1:
                raise ValueError(f"column {self.name!r}: repetition buckets must start at 1")
            for left, right in pairwise(self.repetition):
                if left.max is None:
                    raise ValueError(f"column {self.name!r}: only the final repetition bucket may omit max")
                if right.min != left.max + 1:
                    raise ValueError(f"column {self.name!r}: repetition buckets must be ordered and contiguous")
            if self.distinct_count and self.distinct_count.exact:
                distinct = sum(bucket.distinct_count for bucket in self.repetition)
                if distinct != self.distinct_count.value:
                    raise ValueError(
                        f"column {self.name!r}: repetition distinct counts sum to {distinct}, "
                        f"not exact distinct_count {self.distinct_count.value}"
                    )
        check_literals(self, self.literals(), "statistics")
        return self

    def literals(self) -> list[Scalar]:
        """Returns the literal values held in the numeric and temporal statistics."""
        stats = self.numeric or self.temporal
        if stats is None:
            return []
        values = [
            stats.min,
            stats.max,
            *(q.value for q in stats.quantiles or []),
            *((entry.value for entry in self.numeric.top_values or []) if self.numeric is not None else ()),
        ]
        if self.numeric is not None and self.numeric.histogram is not None:
            values.extend(self.numeric.histogram.edges)
        return [value for value in values if value is not None]


def check_literals(column: ColumnProfile, values: list[Scalar], where: str) -> None:
    """Checks that literal values follow the encoding rule for the column's logical type.

    Args:
        column: Column the values belong to.
        values: Literal values to check.
        where: Name of the block holding the values, used in the error message.

    Raises:
        ValueError: If any value is not encoded correctly.
    """
    invalid = [value for value in values if not is_valid_literal(value, column)]
    if invalid:
        raise ValueError(
            f"column {column.name!r}: {where} values {invalid} are not valid {column.logical_type.value} literals"
        )


def _check_children(column: ColumnProfile) -> None:
    """Checks that `children` matches the column's logical type.

    Args:
        column: Column to check.

    Raises:
        ValueError: If the children are missing, unexpected, or misnamed.
    """
    names = [child.name for child in column.children or []]
    expected = {LogicalType.ARRAY: ["element"], LogicalType.MAP: ["key", "value"]}.get(column.logical_type)
    if column.logical_type == LogicalType.STRUCT:
        if not names or len(set(names)) != len(names):
            raise ValueError(f"column {column.name!r}: struct needs at least one child, with unique names")
    elif expected is not None:
        if names != expected:
            raise ValueError(f"column {column.name!r}: {column.logical_type.value} children must be named {expected}")
    elif column.children is not None:
        raise ValueError(f"column {column.name!r}: children are only valid for struct, array, and map")


def counted_columns(column: ColumnProfile, value_count: int | None) -> Iterator[tuple[ColumnProfile, int | None]]:
    """Yields a column and every column nested below it, each with the number of values its statistics cover.

    Args:
        column: Column to start from.
        value_count: Number of values `column` covers: the table row count for a top-level column.

    Yields:
        `(column, value_count)` pairs. A child's own `value_count` wins; otherwise struct fields inherit their
        parent's count and array or map children get None.
    """
    yield column, value_count
    inherited = value_count if column.logical_type == LogicalType.STRUCT else None
    for child in column.children or []:
        yield from counted_columns(child, inherited if child.value_count is None else child.value_count)


class KeyCandidate(_SpecModel):
    """Set of columns that is likely unique across the table.

    Attributes:
        columns: Distinct column names that form the key, in order.
        confidence: Confidence that the columns form a key, in [0, 1].
    """

    columns: list[str] = Field(min_length=1)
    confidence: Fraction

    @model_validator(mode="after")
    def _check_distinct_columns(self) -> KeyCandidate:
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"key candidate repeats a column: {self.columns}")
        return self


class _Constraint(_SpecModel):
    """Common fields of every check constraint.

    Attributes:
        satisfied_fraction: Fraction of rows that satisfy the constraint.
    """

    satisfied_fraction: Fraction

    def column_refs(self) -> list[str]:
        """Returns the column names the constraint refers to."""
        return []


class RangeConstraint(_Constraint):
    """Bounds a column's values to an inclusive range.

    Attributes:
        kind: Discriminator; always "range".
        column: Constrained column.
        min: Optional inclusive lower bound, encoded by the column's logical type.
        max: Optional inclusive upper bound, encoded by the column's logical type.
        satisfied_fraction: Fraction of rows that satisfy the constraint.
    """

    kind: Literal["range"] = "range"
    column: str
    min: Scalar | None = None
    max: Scalar | None = None

    def column_refs(self) -> list[str]:
        """Returns the column names the constraint refers to."""
        return [self.column]


class EnumerationConstraint(_Constraint):
    """Limits a column to a fixed set of values.

    Attributes:
        kind: Discriminator; always "enumeration".
        column: Constrained column.
        values: Allowed values, encoded by the column's logical type.
        min_value_count: Number of rows holding the least frequent listed value; must be at least
            `privacy.min_value_count`.
        satisfied_fraction: Fraction of rows that satisfy the constraint.
    """

    kind: Literal["enumeration"] = "enumeration"
    column: str
    values: list[Scalar] = Field(min_length=1)
    min_value_count: Count

    def column_refs(self) -> list[str]:
        """Returns the column names the constraint refers to."""
        return [self.column]


class ComparisonConstraint(_Constraint):
    """Compares two columns of the same row, as `left <operator> right`.

    Attributes:
        kind: Discriminator; always "comparison".
        left: Left-hand column.
        operator: Comparison operator.
        right: Right-hand column.
        satisfied_fraction: Fraction of rows that satisfy the constraint.
    """

    kind: Literal["comparison"] = "comparison"
    left: str
    operator: Literal["<", "<=", "=", "!=", ">=", ">"]
    right: str

    def column_refs(self) -> list[str]:
        """Returns the column names the constraint refers to."""
        return [self.left, self.right]


class ExpressionConstraint(_Constraint):
    """Boolean SQL expression that rows satisfy.

    Attributes:
        kind: Discriminator; always "expression".
        expression: Boolean SQL expression over the table's columns.
        dialect: SQL dialect of `expression` (default "spark").
        satisfied_fraction: Fraction of rows that satisfy the constraint.
    """

    kind: Literal["expression"] = "expression"
    expression: str = Field(min_length=1)
    dialect: str = "spark"


CheckConstraint = Annotated[
    RangeConstraint | EnumerationConstraint | ComparisonConstraint | ExpressionConstraint,
    Field(discriminator="kind"),
]


class DependenceMethod(str, Enum):
    """Measure used to quantify the dependence between two columns."""

    PEARSON = "pearson"
    SPEARMAN = "spearman"
    CRAMERS_V = "cramers_v"
    CORRELATION_RATIO = "correlation_ratio"


class PairCell(_SpecModel):
    """One k-safe cell in a categorical dependency's joint distribution."""

    left_value: str
    right_value: str
    count: Annotated[int, Field(ge=1)]


class Dependency(_SpecModel):
    """Measured dependence between two columns of a table.

    Attributes:
        columns: The two column names.
        method: Dependence measure.
        value: Measured value; in [-1, 1] for `pearson` and `spearman` and in [0, 1] otherwise.
        pair_cells: Optional k-safe cells from a categorical joint distribution.
        pair_residual_count: Rows not represented by `pair_cells`, without publishing their values.
    """

    columns: tuple[str, str]
    method: DependenceMethod
    value: float
    pair_cells: list[PairCell] | None = None
    pair_residual_count: Count | None = Field(
        default=None,
        description="Rows outside pair_cells; when nonzero this must meet privacy.min_value_count.",
    )

    @model_validator(mode="after")
    def _check_value_range(self) -> Dependency:
        signed = self.method in (DependenceMethod.PEARSON, DependenceMethod.SPEARMAN)
        low = -1.0 if signed else 0.0
        if not low <= self.value <= 1.0:
            raise ValueError(f"Dependency.value={self.value} is out of range for method={self.method.value}")
        if (self.pair_cells is None) != (self.pair_residual_count is None):
            raise ValueError("Dependency.pair_cells and pair_residual_count must be provided together")
        if self.pair_cells is not None:
            if self.method != DependenceMethod.CRAMERS_V:
                raise ValueError("Dependency.pair_cells require method='cramers_v'")
            if not self.pair_cells:
                raise ValueError("Dependency.pair_cells must not be empty")
            pairs = [(cell.left_value, cell.right_value) for cell in self.pair_cells]
            if len(set(pairs)) != len(pairs):
                raise ValueError("Dependency.pair_cells repeat a cell")
        return self


class QuasiIdentifierSet(_SpecModel):
    """Sampled uniqueness and k-anonymity estimate for a column combination."""

    columns: list[str] = Field(min_length=2, max_length=3)
    unique_fraction: Fraction
    k_anonymity: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def _check_columns(self) -> QuasiIdentifierSet:
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("quasi-identifier set repeats a column")
        return self


class TemporalPair(_SpecModel):
    """Privacy-safe same-row ordering and lag distribution for two temporal columns.

    Lag values are integer microseconds. Only interior quantiles are allowed, so the
    exact minimum and maximum lag are never published.
    """

    columns: tuple[str, str]
    paired_count: Count
    ordering_fraction: Fraction
    lag_quantiles: list[Quantile] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_lags(self) -> TemporalPair:
        if self.columns[0] == self.columns[1]:
            raise ValueError("TemporalPair.columns must be distinct")
        positions = [quantile.q for quantile in self.lag_quantiles]
        if any(q <= 0.0 or q >= 1.0 for q in positions):
            raise ValueError("TemporalPair lag quantiles must suppress exact extremes")
        if any(left >= right for left, right in pairwise(positions)):
            raise ValueError("TemporalPair lag quantile positions must be strictly increasing")
        if any(
            isinstance(quantile.value, bool) or not isinstance(quantile.value, int) or quantile.value < 0
            for quantile in self.lag_quantiles
        ):
            raise ValueError("TemporalPair lag values must be non-negative integer microseconds")
        return self


class TableProfile(_SpecModel):
    """Profile of a single table.

    Attributes:
        name: Table name, unique within the profile.
        row_count: Number of rows profiled.
        columns: Top-level column profiles, in schema order; at least one.
        primary_key: Optional best primary key candidate.
        unique_keys: Optional other unique key candidates.
        check_constraints: Optional row-level constraints found in the data.
        dependencies: Optional pairwise dependence measures between columns.
    """

    name: str = Field(min_length=1)
    row_count: Count
    columns: list[ColumnProfile] = Field(min_length=1)
    primary_key: KeyCandidate | None = None
    unique_keys: list[KeyCandidate] | None = None
    check_constraints: list[CheckConstraint] | None = None
    dependencies: list[Dependency] | None = None
    quasi_identifier_sets: list[QuasiIdentifierSet] | None = None
    temporal_pairs: list[TemporalPair] | None = None

    @model_validator(mode="after")
    def _check_column_refs(self) -> TableProfile:
        columns = {column.name: column for column in self.columns}
        if len(columns) != len(self.columns):
            raise ValueError(f"table {self.name!r} has duplicate column names")
        keys = [self.primary_key] if self.primary_key else []
        refs = [
            *(name for key in [*keys, *(self.unique_keys or [])] for name in key.columns),
            *(name for constraint in self.check_constraints or [] for name in constraint.column_refs()),
            *(name for dependency in self.dependencies or [] for name in dependency.columns),
            *(name for item in self.quasi_identifier_sets or [] for name in item.columns),
            *(name for pair in self.temporal_pairs or [] for name in pair.columns),
        ]
        unknown = sorted(set(refs) - set(columns))
        if unknown:
            raise ValueError(f"table {self.name!r} refers to unknown columns {unknown}")
        temporal = {column.name for column in self.columns if column.logical_type in TEMPORAL_TYPES}
        seen_pairs: set[tuple[str, str]] = set()
        for pair in self.temporal_pairs or []:
            if not set(pair.columns) <= temporal:
                raise ValueError("TemporalPair columns must both be temporal")
            if pair.columns in seen_pairs:
                raise ValueError("table repeats a temporal pair")
            seen_pairs.add(pair.columns)
            if pair.paired_count > self.row_count:
                raise ValueError("TemporalPair.paired_count exceeds table row count")
        for constraint in self.check_constraints or []:
            if isinstance(constraint, RangeConstraint):
                bounds = [bound for bound in (constraint.min, constraint.max) if bound is not None]
                check_literals(columns[constraint.column], bounds, "range constraint")
            elif isinstance(constraint, EnumerationConstraint):
                check_literals(columns[constraint.column], constraint.values, "enumeration constraint")
        for dependency in self.dependencies or []:
            if dependency.pair_cells is not None:
                self._check_pair_cells(dependency, columns)
        return self

    def _check_pair_cells(self, dependency: Dependency, columns: dict[str, ColumnProfile]) -> None:
        left_name, right_name = dependency.columns
        if left_name == right_name:
            raise ValueError("Dependency.pair_cells require two distinct columns")
        left, right = columns[left_name], columns[right_name]
        if left.logical_type != LogicalType.STRING or right.logical_type != LogicalType.STRING:
            raise ValueError("Dependency.pair_cells require string columns")
        left_values = {item.value for item in (left.string or StringStats()).top_values or []}
        right_values = {item.value for item in (right.string or StringStats()).top_values or []}
        assert dependency.pair_cells is not None and dependency.pair_residual_count is not None
        if any(cell.left_value not in left_values for cell in dependency.pair_cells):
            raise ValueError("Dependency.pair_cells left value is not published in top_values")
        if any(cell.right_value not in right_values for cell in dependency.pair_cells):
            raise ValueError("Dependency.pair_cells right value is not published in top_values")
        if sum(cell.count for cell in dependency.pair_cells) + dependency.pair_residual_count != self.row_count:
            raise ValueError("Dependency pair cell and residual counts must equal the table row count")
        for (side, _), leftover in _pair_cell_marginal_leftovers(dependency, columns, self.row_count).items():
            if leftover < 0:
                raise ValueError(f"Dependency.pair_cells exceed the published {side} marginal")


class FanOutStats(_SpecModel):
    """Distribution of the number of child rows per parent key.

    Every parent key counts, including keys with no child rows. Child rows whose
    key matches no parent are left out; `Relationship.coverage` accounts for them.
    Quantile values are integer row counts.

    Attributes:
        min: Fewest child rows for a parent key.
        max: Most child rows for a parent key.
        mean: Mean child rows per parent key.
        stddev: Optional sample standard deviation.
        quantiles: Optional list of quantiles.
    """

    min: Count
    max: Count
    mean: Annotated[float, Field(ge=0.0)]
    stddev: Annotated[float, Field(ge=0.0)] | None = None
    quantiles: list[Quantile] | None = None

    @model_validator(mode="after")
    def _check_integer_quantiles(self) -> FanOutStats:
        if any(isinstance(q.value, bool) or not isinstance(q.value, int) for q in self.quantiles or []):
            raise ValueError("FanOutStats.quantiles values must be integer row counts")
        return self


class ConditioningBin(_SpecModel):
    """One already-published histogram bin used to condition a relationship."""

    lower: Scalar
    upper: Scalar


class ConditionedValue(_SpecModel):
    """A child categorical value with k-safe child and distinct-parent counts."""

    value: Scalar
    count: Count
    parent_count: Count


class ConditionedFanOutStats(_SpecModel):
    """Privacy-safe fan-out moments for the parents in one conditioning cell."""

    mean: Annotated[float, Field(ge=0.0)]
    contributing_parents: Count | None = None
    stddev: Annotated[float, Field(ge=0.0)] | None = None


class ConditioningCell(_SpecModel):
    """Fan-out and optional child categorical distribution for one parent value or bin."""

    parent_value: Scalar | None = None
    parent_bin: ConditioningBin | None = None
    parent_count: Count
    fan_out: ConditionedFanOutStats
    child_values: list[ConditionedValue] | None = None

    @model_validator(mode="after")
    def _check_selector(self) -> ConditioningCell:
        if (self.parent_value is None) == (self.parent_bin is None):
            raise ValueError("ConditioningCell requires exactly one of parent_value and parent_bin")
        if self.child_values is not None and not self.child_values:
            raise ValueError("ConditioningCell.child_values must not be empty")
        return self


class RelationshipConditioning(_SpecModel):
    """Parent attribute whose published cells condition FK fan-out and a child categorical."""

    parent_column: str
    child_column: str | None = None
    cells: list[ConditioningCell] = Field(min_length=1)


class Relationship(_SpecModel):
    """Foreign key from child columns to parent key columns.

    Attributes:
        child_table: Table that holds the foreign key.
        child_columns: Foreign key columns, in order.
        parent_table: Referenced table.
        parent_columns: Referenced key columns, matched to `child_columns` by position.
        coverage: Fraction of non-null child keys that match a parent key.
        confidence: Optional confidence that the relationship is a true foreign key, in [0, 1].
        fan_out: Optional distribution of child rows per parent key.
        conditioning: Optional k-safe parent-conditioned fan-out moments and child categorical counts.
    """

    child_table: str
    child_columns: list[str] = Field(min_length=1)
    parent_table: str
    parent_columns: list[str] = Field(min_length=1)
    coverage: Fraction
    confidence: Fraction | None = None
    fan_out: FanOutStats | None = None
    conditioning: RelationshipConditioning | None = None

    @model_validator(mode="after")
    def _check_arity(self) -> Relationship:
        if len(self.child_columns) != len(self.parent_columns):
            raise ValueError("Relationship.child_columns and parent_columns must have the same length")
        return self


class ValueTreatment(str, Enum):
    """How a producer handled a class of raw values."""

    EXACT = "exact"
    GENERALIZED = "generalized"
    SUPPRESSED = "suppressed"


class UnitColumn(_SpecModel):
    """Column whose value identifies a privacy unit in one table (dp mode).

    Attributes:
        table: Table name.
        column: Column name.
        max_rows_per_unit: Most rows one unit may contribute to this table (default `privacy.max_rows_per_unit`).
            A public cap chosen before looking at the data, such as 1 for a table with one row per person.
    """

    table: str = Field(min_length=1)
    column: str = Field(min_length=1)
    max_rows_per_unit: Annotated[int, Field(ge=1)] | None = None


class FamilyWeight(_SpecModel):
    """Budget weight of one statistic family (dp mode).

    Attributes:
        family: Statistic family; see `dbldatagen_profiler.dp.FAMILIES`.
        weight: Non-negative weight; a family's share of `rho` is its weight over the sum of the run's weights.
    """

    family: str = Field(min_length=1)
    weight: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class DpUnit(_SpecModel):
    """Privacy unit of one table in a dp-mode profile.

    Attributes:
        table: Table name.
        column: Column whose value identifies a unit, or None when each row is its own unit.
        max_rows: Most rows one unit contributes to the table; rows beyond it were dropped before profiling.
    """

    table: str = Field(min_length=1)
    column: str | None = None
    max_rows: Annotated[int, Field(ge=1)] = 1


def dp_sensitivity(mechanism: str, unit: DpUnit, parent: DpUnit | None = None) -> float:
    """Returns the L2 sensitivity of a dp-mode mechanism from `DP_MECHANISMS` and the tables' privacy units.

    Args:
        mechanism: Mechanism name.
        unit: Unit of the statistic's table (the child table for relationship mechanisms).
        parent: Unit of the parent table; required for relationship mechanisms and forbidden otherwise.
    """
    family, factor = DP_MECHANISMS[mechanism]
    if (family == "relationships") != (parent is not None):
        raise ValueError(f"mechanism {mechanism!r} {'needs' if family == 'relationships' else 'takes no'} parent unit")
    if parent is None:
        return factor * unit.max_rows
    child = factor * unit.max_rows
    shared = unit.column is not None and parent.column is not None
    return parent.max_rows + child if shared else max(float(parent.max_rows), child)


class DpRelease(_SpecModel):
    """Budget one released statistic used, from the profile run's zCDP accountant.

    Attributes:
        name: Statistic name, such as `orders.amount:shape`.
        table: Table the statistic describes (the child table for relationship mechanisms).
        mechanism: Mechanism name, a key of `DP_MECHANISMS`; it fixes the family and the sensitivity.
        parent_table: Parent table of a relationship mechanism, else None.
        family: Statistic family of the mechanism.
        rho: zCDP cost, at least `sensitivity ** 2 / (2 * sigma ** 2)`.
        sensitivity: L2 sensitivity of the released counts for one privacy unit, from `dp_sensitivity`.
        sigma: Standard deviation of the discrete Gaussian noise added to each count.
        delta: Partition-selection failure probability; 0 for statistics over a fixed domain.
    """

    name: str = Field(min_length=1)
    table: str = Field(min_length=1)
    mechanism: str = Field(min_length=1)
    parent_table: str | None = None
    family: str = Field(min_length=1)
    rho: Annotated[float, Field(ge=0.0)]
    sensitivity: Annotated[float, Field(gt=0.0)]
    sigma: Annotated[float, Field(gt=0.0)]
    delta: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0


class FamilyBudget(_SpecModel):
    """zCDP budget of one statistic family, fixed before any of its statistics is released.

    Attributes:
        family: Statistic family.
        weight: Budget weight from the policy (or `DP_DEFAULT_WEIGHTS`).
        rho: The family's share of `rho`: its weight over the sum of the listed families' weights.
    """

    family: str = Field(min_length=1)
    weight: Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
    rho: Annotated[float, Field(gt=0.0)]


class DpRealized(_SpecModel):
    """Diagnostic only: what this run happened to spend. Not a privacy guarantee.

    Which statistics a run releases can depend on earlier noisy outputs (a histogram stage is skipped when nothing
    survives the noise), so the realized spend is itself a random outcome. The guarantee is the worst case,
    `DpAccounting.epsilon` and `DpAccounting.delta`.

    Attributes:
        rho: Sum of the releases' `rho`.
        epsilon: Epsilon of `rho` at the accounting's `delta_conversion`.
        delta: `delta_conversion` plus the releases' `delta`.
    """

    rho: Annotated[float, Field(ge=0.0)]
    epsilon: Annotated[float, Field(ge=0.0)]
    delta: Annotated[float, Field(gt=0.0, lt=1.0)]


class DpAccounting(_SpecModel):
    """zCDP accounting of a dp-mode profile run, written by the producer.

    The guarantee is `(epsilon, delta)`-differential privacy for one privacy unit, equal to the requested
    `privacy.epsilon` and `privacy.delta`. It holds in the worst case over every adaptive choice the run makes: each
    family's `rho` is fixed before the family runs, a statistic spends at most its share, and the selection delta is
    split over an upper bound on the selection releases. See `dbldatagen_profiler.dp.accounting`.

    Strict validation checks that this record is internally consistent and matches the policy and the mechanism
    table (`DP_MECHANISMS`); it cannot check that the producer actually added the recorded noise.

    Attributes:
        epsilon: Guaranteed epsilon; equals `privacy.epsilon`.
        delta: Guaranteed delta; equals `privacy.delta`.
        rho: zCDP budget derived from `epsilon` and `delta_conversion`.
        delta_conversion: Delta used to convert `rho` to epsilon.
        delta_selection: Delta reserved for partition selection; `delta_conversion + delta_selection = delta`.
        families: Budget of each statistic family the run may release.
        units: Privacy unit of every table.
        releases: Every released statistic and its budget.
        omitted: Statistic kinds that dp mode does not release.
        realized: Diagnostic spend of this run; not a guarantee.
    """

    epsilon: Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
    delta: Annotated[float, Field(gt=0.0, lt=1.0)]
    rho: Annotated[float, Field(gt=0.0)]
    delta_conversion: Annotated[float, Field(gt=0.0, lt=1.0)]
    delta_selection: Annotated[float, Field(ge=0.0, lt=1.0)]
    families: list[FamilyBudget]
    units: list[DpUnit]
    releases: list[DpRelease]
    omitted: list[str] = Field(default_factory=list)
    realized: DpRealized


class PrivacyPolicy(_SpecModel):
    """Privacy policy that the producer applied when writing the profile.

    Attributes:
        min_value_count: Fewest rows a literal value must occur in before it may appear in `top_values` or an
            enumeration constraint, and fewest rows a string pattern must match (default 10). Literals embedded in
            regexes are checked by the benchmark's privacy guard, not by this model. Not applied in dp mode.
        extremes: Treatment of data extremes (default "exact"). When "suppressed", numeric and temporal `min` and
            `max`, quantiles at q=0 and q=1, and range constraint bounds may not appear, and histograms must set
            `generalized_outer_edges`; composition summaries may not appear.
        enumerations: Treatment of `top_values` and enumeration constraints (default "exact"). When "suppressed",
            none of them may appear.
        allow_expression_constraints: Whether SQL expression constraints, which may embed literal values, may
            appear (default false).
        mode: Optional "dp" for differential privacy. Every published statistic is then noisy and the profile as a
            whole is `(epsilon, delta)`-differentially private for one privacy unit; the k-based rules tied to
            `min_value_count` (k-thinning, the 90% top-value coverage rule, the pattern language floor, and the
            pair-cell grid rules) are replaced by the DP mechanisms and are not applied. Structural rules (no
            literals for direct identifiers, secrets, and free text; no key literals) still apply.
        epsilon: Target epsilon; required in dp mode and forbidden otherwise.
        delta: Target delta, in (0, 1); required in dp mode and forbidden otherwise.
        unit_columns: Optional column per table whose value identifies a privacy unit; tables without one use one
            row per unit. Tables that name a unit column share one unit domain (such as a customer id across
            FK-linked tables). dp mode only.
        max_rows_per_unit: Default most rows one unit may contribute to each table that names a unit column; a
            `unit_columns` entry's own `max_rows_per_unit` overrides it. Required with `unit_columns` unless every
            entry sets its own cap, and forbidden without `unit_columns`. Extra rows are dropped deterministically
            before any statistic is computed.
        budget_weights: Optional budget weight per statistic family (default `dbldatagen_profiler.dp.DEFAULT_WEIGHTS`).
        accounting: zCDP accounting written by the producer; required in a dp-mode profile.
    """

    min_value_count: Annotated[int, Field(ge=1)] = DEFAULT_MIN_VALUE_COUNT
    extremes: ValueTreatment = ValueTreatment.EXACT
    enumerations: ValueTreatment = ValueTreatment.EXACT
    allow_expression_constraints: bool = False
    mode: Literal["dp"] | None = None
    epsilon: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] | None = None
    delta: Annotated[float, Field(gt=0.0, lt=1.0)] | None = None
    unit_columns: list[UnitColumn] | None = None
    max_rows_per_unit: Annotated[int, Field(ge=1)] | None = None
    budget_weights: list[FamilyWeight] | None = None
    accounting: DpAccounting | None = None

    @model_validator(mode="after")
    def _check_dp_fields(self) -> PrivacyPolicy:
        dp_fields = ("epsilon", "delta", "unit_columns", "max_rows_per_unit", "budget_weights", "accounting")
        if self.mode is None:
            present = [name for name in dp_fields if getattr(self, name) is not None]
            if present:
                raise ValueError(f"privacy fields {present} require privacy.mode='dp'")
            return self
        if self.epsilon is None or self.delta is None:
            raise ValueError("privacy.mode='dp' requires both epsilon and delta")
        if self.unit_columns is None and self.max_rows_per_unit is not None:
            raise ValueError("privacy.max_rows_per_unit requires privacy.unit_columns")
        if self.unit_columns is not None:
            tables = [item.table for item in self.unit_columns]
            if len(set(tables)) != len(tables):
                raise ValueError("privacy.unit_columns names a table more than once")
            uncapped = [item.table for item in self.unit_columns if item.max_rows_per_unit is None]
            if uncapped and self.max_rows_per_unit is None:
                raise ValueError(f"privacy.unit_columns {uncapped} need max_rows_per_unit or privacy.max_rows_per_unit")
        if self.budget_weights is not None:
            _check_family_weights(self.budget_weights, "privacy.budget_weights")
        if self.accounting is not None:
            _check_accounting(self, self.accounting)
        return self

    @property
    def is_dp(self) -> bool:
        """Whether the policy is differential-privacy mode."""
        return self.mode == "dp"

    def unit_caps(self) -> dict[str, tuple[str, int]]:
        """Returns `(unit column, max rows per unit)` for each table that names a unit column."""
        caps = {}
        for item in self.unit_columns or []:
            cap = item.max_rows_per_unit if item.max_rows_per_unit is not None else self.max_rows_per_unit
            assert cap is not None
            caps[item.table] = (item.column, cap)
        return caps


def _check_family_weights(weights: list[FamilyWeight], where: str) -> None:
    families = [item.family for item in weights]
    unknown = sorted(set(families) - set(DP_FAMILIES))
    if unknown:
        raise ValueError(f"{where} names unknown statistic families {unknown}")
    if len(set(families)) != len(families):
        raise ValueError(f"{where} names a family more than once")
    if not any(item.weight > 0 for item in weights):
        raise ValueError(f"{where} needs at least one positive weight")


def _close(left: float, right: float, tolerance: float = 1e-9) -> bool:
    return abs(left - right) <= tolerance * max(abs(left), abs(right), 1e-300)


def _check_accounting(policy: PrivacyPolicy, accounting: DpAccounting) -> None:
    """Checks recorded zCDP accounting against the policy and the mechanism table, and for internal consistency."""
    assert policy.epsilon is not None and policy.delta is not None
    if accounting.epsilon != policy.epsilon or accounting.delta != policy.delta:
        raise ValueError("privacy.accounting epsilon and delta must equal privacy.epsilon and privacy.delta")
    if not _close(accounting.delta_conversion + accounting.delta_selection, policy.delta):
        raise ValueError("privacy.accounting deltas must add up to privacy.delta")
    log_term = math.log(1 / accounting.delta_conversion)
    budget = (math.sqrt(policy.epsilon + log_term) - math.sqrt(log_term)) ** 2
    if not _close(accounting.rho, budget):
        raise ValueError("privacy.accounting.rho does not match privacy.epsilon at delta_conversion")
    weights = (
        DP_DEFAULT_WEIGHTS if policy.budget_weights is None else {i.family: i.weight for i in policy.budget_weights}
    )
    families = {item.family: item for item in accounting.families}
    if len(families) != len(accounting.families) or not set(families) <= set(DP_FAMILIES):
        raise ValueError("privacy.accounting.families must name known families once each")
    total_weight = sum(item.weight for item in accounting.families)
    for item in accounting.families:
        if item.weight != weights.get(item.family, 0.0):
            raise ValueError(f"privacy.accounting family {item.family!r} weight does not match the policy")
        if not _close(item.rho, accounting.rho * item.weight / total_weight):
            raise ValueError(f"privacy.accounting family {item.family!r} rho is not its weighted share of rho")
    units = {unit.table: unit for unit in accounting.units}
    if len(units) != len(accounting.units):
        raise ValueError("privacy.accounting.units names a table more than once")
    declared = policy.unit_caps()
    for unit in accounting.units:
        column, cap = declared.get(unit.table, (None, 1))
        if unit.column != column:
            raise ValueError(f"privacy.accounting unit of {unit.table!r} does not match privacy.unit_columns")
        if unit.max_rows != cap:
            raise ValueError(f"privacy.accounting unit of {unit.table!r} does not match its max_rows_per_unit")
    _check_releases(accounting, families, units, log_term)


def _check_release(release: DpRelease, families: dict[str, FamilyBudget], units: dict[str, DpUnit]) -> str:
    """Checks one release against the mechanism table and returns its family."""
    tolerance = 1e-9
    if release.mechanism not in DP_MECHANISMS:
        raise ValueError(f"privacy.accounting release {release.name!r} has unknown mechanism {release.mechanism!r}")
    family = DP_MECHANISMS[release.mechanism][0]
    if release.family != family or family not in families:
        raise ValueError(f"privacy.accounting release {release.name!r} has the wrong or an unbudgeted family")
    if release.table not in units or (release.parent_table is not None and release.parent_table not in units):
        raise ValueError(f"privacy.accounting release {release.name!r} names a table without a unit")
    parent = units[release.parent_table] if release.parent_table is not None else None
    if (family == "relationships") != (parent is not None):
        raise ValueError(f"privacy.accounting release {release.name!r} parent_table does not fit its mechanism")
    if not _close(release.sensitivity, dp_sensitivity(release.mechanism, units[release.table], parent)):
        raise ValueError(f"privacy.accounting release {release.name!r} sensitivity does not match its mechanism")
    if release.sigma < DP_MIN_SIGMA * (1 - tolerance):
        raise ValueError(f"privacy.accounting release {release.name!r} sigma is below {DP_MIN_SIGMA}")
    expected = release.sensitivity**2 / (2 * release.sigma**2)
    if release.rho < expected * (1 - tolerance) or not _close(release.rho, expected, 1e-6):
        raise ValueError(f"privacy.accounting release {release.name!r} rho does not match its sensitivity and sigma")
    if (release.delta > 0) != (release.mechanism in DP_SELECTION_MECHANISMS):
        raise ValueError(f"privacy.accounting release {release.name!r} delta does not fit its mechanism")
    return family


def _check_releases(
    accounting: DpAccounting, families: dict[str, FamilyBudget], units: dict[str, DpUnit], log_term: float
) -> None:
    """Checks each release against the mechanism table, the family budgets, and the realized diagnostic."""
    tolerance = 1e-9
    spent: dict[str, float] = {}
    names = [release.name for release in accounting.releases]
    if len(set(names)) != len(names):
        raise ValueError("privacy.accounting repeats a release")
    for release in accounting.releases:
        family = _check_release(release, families, units)
        spent[family] = spent.get(family, 0.0) + release.rho
    for family, rho in spent.items():
        if rho > families[family].rho * (1 + tolerance):
            raise ValueError(f"privacy.accounting releases exceed the {family!r} family budget")
    selection = sum(release.delta for release in accounting.releases)
    if selection > accounting.delta_selection * (1 + tolerance) + 1e-300:
        raise ValueError("privacy.accounting selection deltas exceed delta_selection")
    realized = accounting.realized
    rho_spent = sum(spent.values())
    if not _close(realized.rho, rho_spent) or rho_spent > accounting.rho * (1 + tolerance):
        raise ValueError("privacy.accounting.realized.rho must be the releases' sum, at most rho")
    if not _close(realized.epsilon, rho_spent + 2 * math.sqrt(rho_spent * log_term)):
        raise ValueError("privacy.accounting.realized.epsilon must match realized.rho at delta_conversion")
    if not _close(realized.delta, accounting.delta_conversion + selection):
        raise ValueError("privacy.accounting.realized.delta must be delta_conversion plus the selection deltas")


class EngineInfo(_SpecModel):
    """Engine that produced the profile.

    Attributes:
        name: Engine name, e.g. "pyspark".
        version: Engine version.
    """

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


class SamplingInfo(_SpecModel):
    """How rows were sampled before profiling.

    Attributes:
        fraction: Optional fraction of rows sampled.
        max_rows: Optional cap on the number of rows sampled.
        seed: Optional random seed.
    """

    fraction: Fraction | None = None
    max_rows: Count | None = None
    seed: int | None = None


class SourceInfo(_SpecModel):
    """Metadata about the profiled source. Holds no data values.

    Attributes:
        name: Optional dataset name.
        format: Optional storage format, e.g. "delta" or "parquet".
        location: Optional path, URI, or catalog name of the source.
        sampling: Optional sampling applied before profiling.
    """

    name: str | None = None
    format: str | None = None
    location: str | None = None
    sampling: SamplingInfo | None = None


class SubstitutionDomain(_SpecModel):
    """Canonical group of fully-qualified paths that share keyed PII surrogates.

    ``serialization_version`` identifies the canonical HMAC-input encoding. Domain
    names and paths are part of the mapping contract and therefore must be stable.
    """

    name: str = Field(min_length=1)
    columns: list[str] = Field(min_length=1)
    serialization_version: Literal["v1"] = "v1"

    @model_validator(mode="after")
    def _check_canonical_columns(self) -> SubstitutionDomain:
        if self.columns != sorted(set(self.columns)):
            raise ValueError("SubstitutionDomain.columns must be unique and sorted")
        return self


def _column_paths(columns: list[ColumnProfile], prefix: str = "") -> Iterator[str]:
    """Yields canonical dotted paths for profile columns, including nested leaves."""
    for column in columns:
        path = f"{prefix}.{column.name}" if prefix else column.name
        yield path
        if column.children:
            yield from _column_paths(column.children, path)


class Profile(_SpecModel):
    """Profile of one or more tables and the relationships between them.

    Attributes:
        spec_version: Version of this spec that the profile follows, as "major.minor.patch". The major version must
            match the reader's.
        created_at: Time the profile was created, with a UTC offset.
        engine: Engine that produced the profile.
        privacy: Privacy policy the producer applied (default: the `PrivacyPolicy` defaults).
        source: Optional metadata about the profiled source.
        tables: Table profiles.
        relationships: Optional foreign key relationships between tables.
        substitution_domains: Canonical path groups that share keyed PII surrogates.
    """

    spec_version: str = Field(pattern=rf"^{SUPPORTED_MAJOR_VERSION}\.\d+\.\d+$")
    created_at: AwareDatetime
    engine: EngineInfo
    privacy: PrivacyPolicy = Field(default_factory=PrivacyPolicy)
    source: SourceInfo | None = None
    tables: list[TableProfile] = Field(min_length=1)
    relationships: list[Relationship] | None = None
    substitution_domains: list[SubstitutionDomain] | None = None

    @model_validator(mode="after")
    def _check_relationship_refs(self) -> Profile:
        tables = {table.name: table for table in self.tables}
        columns = {name: {column.name for column in table.columns} for name, table in tables.items()}
        if len(columns) != len(self.tables):
            raise ValueError("profile has duplicate table names")
        for rel in self.relationships or []:
            for table, refs in ((rel.child_table, rel.child_columns), (rel.parent_table, rel.parent_columns)):
                if table not in columns:
                    raise ValueError(f"relationship refers to unknown table {table!r}")
                unknown = sorted(set(refs) - columns[table])
                if unknown:
                    raise ValueError(f"relationship refers to unknown columns {unknown} in table {table!r}")
            if rel.conditioning is not None:
                self._check_conditioning(rel, tables)
        domain_names: set[str] = set()
        domain_columns: set[str] = set()
        domains = self.substitution_domains or []
        if domains != sorted(domains, key=lambda domain: domain.name):
            raise ValueError("Profile.substitution_domains must be sorted by name")
        valid_paths = {f"{table.name}.{path}" for table in self.tables for path in _column_paths(table.columns)}
        for domain in domains:
            if domain.name in domain_names:
                raise ValueError(f"duplicate substitution domain name {domain.name!r}")
            domain_names.add(domain.name)
            unknown = sorted(set(domain.columns) - valid_paths)
            if unknown:
                raise ValueError(f"substitution domain refers to unknown columns {unknown}")
            if domain.name not in domain.columns and re.fullmatch(r"domain_\d+", domain.name) is None:
                raise ValueError("substitution domain name must be a member path or an opaque 'domain_<n>' label")
            overlap = sorted(set(domain.columns) & domain_columns)
            if overlap:
                raise ValueError(f"columns belong to multiple substitution domains: {overlap}")
            domain_columns.update(domain.columns)
        return self

    def _check_conditioning(self, rel: Relationship, tables: dict[str, TableProfile]) -> None:
        conditioning = rel.conditioning
        assert conditioning is not None
        if self.privacy.is_dp:
            raise ValueError("relationship conditioning is not released in dp mode")
        parent = next((c for c in tables[rel.parent_table].columns if c.name == conditioning.parent_column), None)
        if parent is None:
            raise ValueError(
                f"relationship conditioning refers to unknown parent column {conditioning.parent_column!r}"
            )
        child = None
        if conditioning.child_column is not None:
            child = next((c for c in tables[rel.child_table].columns if c.name == conditioning.child_column), None)
            if child is None:
                raise ValueError(
                    f"relationship conditioning refers to unknown child column {conditioning.child_column!r}"
                )
        top_values = {entry.value for entry in (parent.string or StringStats()).top_values or []}
        histogram = parent.numeric.histogram if parent.numeric else None
        published_bins = set(zip(histogram.edges, histogram.edges[1:], strict=False)) if histogram else set()
        child_top_values = (
            {entry.value for entry in (child.string or StringStats()).top_values or []} if child else set()
        )
        seen: set[tuple[object, ...]] = set()
        k = self.privacy.min_value_count
        for cell in conditioning.cells:
            selector = _conditioning_selector(cell)
            if selector in seen:
                raise ValueError("relationship conditioning repeats a parent cell")
            seen.add(selector)
            _check_conditioning_cell(cell, parent, child, top_values, published_bins, child_top_values, self.privacy, k)
        if sum(cell.parent_count for cell in conditioning.cells) > tables[rel.parent_table].row_count:
            raise ValueError("relationship conditioning parent counts exceed the parent table row count")

    @model_validator(mode="after")
    def _check_privacy(self, info: ValidationInfo) -> Profile:
        strict = bool(info.context and info.context.get(STRICT_CONTEXT_KEY))
        if self.privacy.is_dp:
            self._check_dp()
        for table in self.tables:
            _check_table_privacy(table, self.privacy, strict=strict)
            if self.privacy.is_dp:
                # dp mode: noise and partition selection replace the k-based pair-cell and lag-interval rules.
                continue
            for dependency in table.dependencies or []:
                for cell in dependency.pair_cells or []:
                    if cell.count < self.privacy.min_value_count:
                        raise ValueError("Dependency pair cell count is below privacy.min_value_count")
                if dependency.pair_cells is not None:
                    assert dependency.pair_residual_count is not None
                    if 0 < dependency.pair_residual_count < self.privacy.min_value_count:
                        raise ValueError("Dependency pair residual count is below privacy.min_value_count")
                    columns = {column.name: column for column in table.columns}
                    leftovers = _pair_cell_marginal_leftovers(dependency, columns, table.row_count)
                    if any(0 < count < self.privacy.min_value_count for count in leftovers.values()):
                        raise ValueError("Dependency pair cell marginal leftover is below privacy.min_value_count")
            if strict:
                for pair in table.temporal_pairs or []:
                    positions = [0.0, *(quantile.q for quantile in pair.lag_quantiles), 1.0]
                    ordered_support = pair.paired_count * pair.ordering_fraction
                    if any(
                        not interval_holds_k(right - left, ordered_support, self.privacy.min_value_count)
                        for left, right in pairwise(positions)
                    ):
                        raise ValueError(
                            f"temporal lag quantile intervals cover fewer than {self.privacy.min_value_count} rows"
                        )
        return self

    def _check_dp(self) -> None:
        """Checks that a dp-mode profile carries accounting whose units name real tables and columns."""
        accounting = self.privacy.accounting
        if accounting is None:
            raise ValueError("a profile with privacy.mode='dp' must record privacy.accounting")
        columns = {table.name: {column.name for column in table.columns} for table in self.tables}
        if {unit.table for unit in accounting.units} != set(columns):
            raise ValueError("privacy.accounting.units must name every table exactly once")
        for unit in accounting.units:
            if unit.column is not None and unit.column not in columns[unit.table]:
                raise ValueError(f"privacy.accounting unit column {unit.column!r} is not a column of {unit.table!r}")
        unknown = sorted({item.table for item in self.privacy.unit_columns or []} - set(columns))
        if unknown:
            raise ValueError(f"privacy.unit_columns names unknown tables {unknown}")


def _pair_cell_marginal_leftovers(
    dependency: Dependency, columns: dict[str, ColumnProfile], row_count: int
) -> dict[tuple[str, str], int]:
    """Returns unpublished rows for every marginal value named by a pair cell."""
    assert dependency.pair_cells is not None
    result: dict[tuple[str, str], int] = {}
    for side, column_name in (("left", dependency.columns[0]), ("right", dependency.columns[1])):
        column = columns[column_name]
        frequencies = {item.value: item.frequency for item in (column.string or StringStats()).top_values or []}
        present = round(row_count * (1.0 - column.null_fraction))
        cell_counts: dict[str, int] = {}
        for cell in dependency.pair_cells:
            value = cell.left_value if side == "left" else cell.right_value
            cell_counts[value] = cell_counts.get(value, 0) + cell.count
        for value, count in cell_counts.items():
            result[(side, value)] = round(present * frequencies[value]) - count
    return result


def interval_holds_k(width: float, rows: float, k: int) -> bool:
    """Returns whether a quantile interval of `width` over `rows` non-null values covers at least `k` rows."""
    return width * rows >= k - _ROW_TOLERANCE


def _conditioning_selector(cell: ConditioningCell) -> tuple[object, ...]:
    if cell.parent_value is not None:
        return ("value", cell.parent_value)
    assert cell.parent_bin is not None
    return ("bin", cell.parent_bin.lower, cell.parent_bin.upper)


def _check_conditioning_cell(
    cell: ConditioningCell,
    parent: ColumnProfile,
    child: ColumnProfile | None,
    top_values: set[str],
    published_bins: set[tuple[Scalar, Scalar]],
    child_top_values: set[str],
    policy: PrivacyPolicy,
    k: int,
) -> None:
    if cell.parent_count < k:
        raise ValueError(f"relationship conditioning parent cell covers fewer than {k} rows")
    contributors = cell.fan_out.contributing_parents
    if contributors is not None and contributors < k:
        raise ValueError(f"relationship conditioning fan-out contributors cover fewer than {k} parents")
    if contributors is not None and contributors > cell.parent_count:
        raise ValueError("relationship conditioning contributing parents exceed the parent cell count")
    if cell.fan_out.stddev is not None and contributors is None:
        raise ValueError("relationship conditioning fan-out stddev requires contributing parents")
    if cell.parent_value is not None:
        check_literals(parent, [cell.parent_value], "relationship conditioning")
        if cell.parent_value not in top_values:
            raise ValueError("relationship conditioning parent value is not published in top_values")
    else:
        assert cell.parent_bin is not None
        check_literals(parent, [cell.parent_bin.lower, cell.parent_bin.upper], "relationship conditioning")
        if (cell.parent_bin.lower, cell.parent_bin.upper) not in published_bins:
            raise ValueError("relationship conditioning parent bin is not a published histogram bin")
    if cell.child_values is None:
        return
    _check_conditioned_values(cell, child, child_top_values, policy, k)


def _check_conditioned_values(
    cell: ConditioningCell,
    child: ColumnProfile | None,
    child_top_values: set[str],
    policy: PrivacyPolicy,
    k: int,
) -> None:
    assert cell.child_values is not None
    if child is None:
        raise ValueError("relationship conditioning child_values require child_column")
    sensitivity = child.semantic.sensitivity if child.semantic is not None else None
    if policy.enumerations == ValueTreatment.SUPPRESSED:
        raise ValueError("relationship conditioning child values are forbidden when enumerations are suppressed")
    if sensitivity in {Sensitivity.FREE_TEXT, Sensitivity.DIRECT_IDENTIFIER, Sensitivity.SECRET}:
        raise ValueError("relationship conditioning child values are forbidden for sensitive or free-text columns")
    values = [item.value for item in cell.child_values]
    check_literals(child, values, "relationship conditioning child values")
    if len(set(values)) != len(values):
        raise ValueError("relationship conditioning repeats a child value")
    if any(item.count < k or item.parent_count < k for item in cell.child_values):
        raise ValueError(f"relationship conditioning child cell covers fewer than {k} children or distinct parents")
    if any(item.parent_count > cell.parent_count for item in cell.child_values):
        raise ValueError("relationship conditioning child parent count exceeds its conditioning cell")
    if any(value not in child_top_values for value in values):
        raise ValueError("relationship conditioning child value is not published in top_values")


def _check_table_privacy(table: TableProfile, policy: PrivacyPolicy, *, strict: bool = False) -> None:
    """Checks that a table's literal values follow the privacy policy.

    Args:
        table: Table to check.
        policy: Privacy policy the producer declared.
        strict: Whether to also apply the per-interval quantile rule, see `_check_column_privacy`.

    Raises:
        ValueError: If a literal value or pattern covers fewer than `policy.min_value_count` rows, or a suppressed or
            disallowed value class is present.
    """
    k = policy.min_value_count
    suppress_extremes = policy.extremes == ValueTreatment.SUPPRESSED
    suppress_enumerations = policy.enumerations == ValueTreatment.SUPPRESSED
    if policy.is_dp and table.quasi_identifier_sets:
        raise ValueError(
            f"table {table.name!r}: quasi_identifier_sets are exact sample statistics, forbidden in dp mode"
        )
    if any(column.value_count is not None for column in table.columns):
        raise ValueError(f"table {table.name!r}: value_count is only valid on nested columns")
    for top_level in table.columns:
        for column, value_count in counted_columns(top_level, table.row_count):
            _check_column_privacy(column, value_count, policy, strict=strict)
    for constraint in table.check_constraints or []:
        if isinstance(constraint, RangeConstraint) and suppress_extremes:
            raise ValueError(f"table {table.name!r}: range constraint present but privacy.extremes is suppressed")
        if isinstance(constraint, ExpressionConstraint) and not policy.allow_expression_constraints:
            raise ValueError(f"table {table.name!r}: expression constraint present but not allowed by privacy policy")
        if isinstance(constraint, EnumerationConstraint):
            if suppress_enumerations:
                raise ValueError(f"table {table.name!r}: enumeration present but privacy.enumerations is suppressed")
            if constraint.min_value_count < k and not policy.is_dp:
                raise ValueError(
                    f"table {table.name!r}: enumeration on {constraint.column!r} has values in fewer than {k} rows"
                )


_COMPOSITION_IDENTIFIER_HINT = re.compile(
    r"(^|_)(e_?mail|email_?address|phone|mobile|telephone|first_?name|last_?name|full_?name|person_?name|"
    r"street|address|address_?line|ssn|national_?id|tax_?id|credit_?card|card_?number|pan|iban|ip|ip_?address|"
    r"(?:account|customer|user|member)_?id|other_?pii|secret|token|api_?key|password|credential)($|_)"
)


def composition_semantics_allowed(column: ColumnProfile) -> bool:
    """Returns whether explicitly classified free text clears the identifier-name privacy floor."""
    name = re.sub(r"[^a-z0-9]+", "_", column.name.lower()).strip("_")
    semantic = column.semantic
    return bool(
        semantic is not None
        and semantic.sensitivity == Sensitivity.FREE_TEXT
        and semantic.pii_class == PiiClass.FREE_TEXT_PII
        and not _COMPOSITION_IDENTIFIER_HINT.search(name)
    )


def _check_composition_privacy(column: ColumnProfile, value_count: int | None, policy: PrivacyPolicy) -> None:
    composition = column.string.composition if column.string else None
    if composition is None:
        return
    k = policy.min_value_count
    if policy.extremes == ValueTreatment.SUPPRESSED:
        raise ValueError("composition is forbidden when extremes are suppressed")
    if not composition_semantics_allowed(column):
        raise ValueError("composition requires free_text_pii without an identifier name hint")
    if value_count is None:
        raise ValueError("composition requires known source-value support")
    non_null = round(value_count * (1 - column.null_fraction))
    if non_null < k:
        raise ValueError("composition requires at least k non-null values")
    for name in type(composition).model_fields:
        _check_composition_histogram(getattr(composition, name) or [], name, non_null, k)


def _check_composition_histogram(bins: list[CompositionBin], name: str, non_null: int, k: int) -> None:
    if not bins:
        return
    if any(item.support < k or item.support > non_null for item in bins):
        raise ValueError("composition interval has invalid k support")
    for edge, support in ((bins[0].lower_support, bins[0].support), (bins[-1].upper_support, bins[-1].support)):
        if edge is None or not k <= edge <= support:
            raise ValueError("composition outer edge cell has invalid k support")
    if any(item.lower_support is not None for item in bins[1:]) or any(
        item.upper_support is not None for item in bins[:-1]
    ):
        raise ValueError("composition edge support belongs only on outer bins")
    if name != "word_length":
        if any(item.support != item.count for item in bins):
            raise ValueError("composition per-value support must equal count")
        if sum(item.count for item in bins) != non_null:
            raise ValueError("composition per-value counts must cover the non-null population")


def _check_column_privacy(  # noqa: PLR0912
    column: ColumnProfile, value_count: int | None, policy: PrivacyPolicy, *, strict: bool = False
) -> None:
    """Checks that a column's statistics follow the privacy policy.

    Args:
        column: Column to check.
        value_count: Number of values the column's statistics cover, or None when it is unknown.
        policy: Privacy policy the producer declared.
        strict: Whether every quantile interval, including those to q=0 and q=1, must cover `min_value_count`
            rows. Lenient loads keep the older total-support rule so earlier profiles still load.

    Raises:
        ValueError: If a value, pattern, or histogram bin covers fewer than `policy.min_value_count` values,
            literal-bearing statistics have no known value count, or a suppressed value class is present.
    """
    k = policy.min_value_count
    dp = policy.is_dp
    if column.semantic is not None and dp and (column.semantic.evidence or column.semantic.confidence != 1.0):
        raise ValueError(f"column {column.name!r}: dp mode publishes semantics without evidence, at confidence 1")
    if column.repetition is not None and not dp:
        sparse = [bucket.distinct_count for bucket in column.repetition if bucket.distinct_count < k]
        if sparse:
            raise ValueError(
                f"column {column.name!r}: repetition buckets must each cover at least {k} distinct values: {sparse}"
            )
    string = column.string or StringStats()
    numeric_top_values = column.numeric.top_values if column.numeric else None
    if dp and (string.composition is not None or numeric_top_values):
        raise ValueError(f"column {column.name!r}: composition and numeric top_values are not released in dp mode")
    _check_composition_privacy(column, value_count, policy)
    _check_numeric_top_values_privacy(column, numeric_top_values, policy)
    if column.semantic is not None and column.semantic.sensitivity in {
        Sensitivity.DIRECT_IDENTIFIER,
        Sensitivity.SECRET,
    }:
        if column.literals() or string.top_values:
            raise ValueError(f"column {column.name!r}: direct identifiers and secrets cannot carry literal statistics")
        if string.patterns and any(not _is_generalized_pattern(pattern.regex) for pattern in string.patterns):
            raise ValueError(
                f"column {column.name!r}: sensitive patterns must contain character classes only, apart from an email domain"
            )
    if column.semantic is not None and column.semantic.sensitivity == Sensitivity.FREE_TEXT and string.top_values:
        raise ValueError(f"column {column.name!r}: free text cannot carry top_values")
    stats = column.numeric or column.temporal
    histogram = column.numeric.histogram if column.numeric else None
    if policy.extremes == ValueTreatment.SUPPRESSED and stats is not None:
        _check_suppressed_extremes(column.name, stats, histogram, numeric_top_values)
    if (string.top_values or numeric_top_values) and policy.enumerations == ValueTreatment.SUPPRESSED:
        raise ValueError(f"column {column.name!r}: top_values present but privacy.enumerations is suppressed")
    if value_count is None:
        if string.top_values or numeric_top_values or string.patterns or histogram is not None:
            raise ValueError(f"column {column.name!r}: nested patterns, top_values, or histogram require value_count")
        return
    if dp:
        # dp mode: every count is noisy and keys pass DP partition selection, so the k-based rules below (repetition
        # coverage, quantile support and intervals, histogram bins and totals, and rare values or patterns) do not apply.
        return
    non_null_rows = value_count * (1.0 - column.null_fraction)
    if column.repetition is not None:
        low = sum(bucket.min * bucket.distinct_count for bucket in column.repetition)
        high = sum(
            (bucket.max if bucket.max is not None else round(non_null_rows)) * bucket.distinct_count
            for bucket in column.repetition
        )
        target = round(non_null_rows)
        if not low <= target <= high:
            raise ValueError(f"column {column.name!r}: repetition buckets cannot cover {target} non-null values")
    if stats is not None and stats.quantiles and non_null_rows < k * QUANTILE_INTERVALS:
        raise ValueError(f"column {column.name!r}: quantiles require at least {k * QUANTILE_INTERVALS} non-null values")
    if strict and stats is not None and stats.quantiles:
        _check_quantile_intervals(column.name, [quantile.q for quantile in stats.quantiles], non_null_rows, k)
    if histogram is not None:
        _check_histogram_privacy(column.name, histogram, non_null_rows, k)
    rare: list[Scalar] = [
        entry.value for entry in string.top_values or [] if round(entry.frequency * non_null_rows) < k
    ]
    rare += [entry.value for entry in numeric_top_values or [] if round(entry.frequency * non_null_rows) < k]
    rare += [pattern.regex for pattern in string.patterns or [] if round(pattern.coverage * non_null_rows) < k]
    if rare:
        raise ValueError(f"column {column.name!r}: top_values or patterns cover fewer than {k} rows: {rare}")


def _check_numeric_top_values_privacy(
    column: ColumnProfile, top_values: list[NumericValueFrequency] | None, policy: PrivacyPolicy
) -> None:
    if column.semantic is not None and top_values:
        raise ValueError(f"column {column.name!r}: sensitive columns cannot carry numeric top_values")
    if top_values and policy.enumerations == ValueTreatment.SUPPRESSED:
        raise ValueError(f"column {column.name!r}: top_values present but privacy.enumerations is suppressed")


def _check_quantile_intervals(name: str, published: list[float], non_null_rows: float, k: int) -> None:
    """Rejects quantile positions that are not strictly increasing or leave an interval with fewer than `k` rows.

    The intervals include those from q=0 to the first position and from the last position to q=1.
    """
    if any(left >= right for left, right in pairwise(published)):
        raise ValueError(f"column {name!r}: quantile positions must be strictly increasing: {published}")
    points = [0.0] * (published[0] > 0.0) + published + [1.0] * (published[-1] < 1.0)
    narrow = [(left, right) for left, right in pairwise(points) if not interval_holds_k(right - left, non_null_rows, k)]
    if narrow:
        raise ValueError(f"column {name!r}: quantile intervals cover fewer than {k} rows: {narrow}")


def _check_suppressed_extremes(
    name: str,
    stats: NumericStats | TemporalStats,
    histogram: Histogram | None,
    top_values: list[NumericValueFrequency] | None,
) -> None:
    """Rejects published extrema, including extrema repeated as numeric top values."""
    extrema = {str(value) for value in (stats.min, stats.max) if value is not None}
    if any(str(item.value) in extrema for item in top_values or []):
        raise ValueError(f"column {name!r}: numeric top_values contain a suppressed min/max")
    if stats.min is not None or stats.max is not None:
        raise ValueError(f"column {name!r}: min/max present but privacy.extremes is suppressed")
    if any(q.q in (0.0, 1.0) for q in stats.quantiles or []):
        raise ValueError(f"column {name!r}: q=0 or q=1 quantile present but privacy.extremes is suppressed")
    if histogram is not None and not histogram.generalized_outer_edges:
        raise ValueError(f"column {name!r}: histogram outer edges must be generalized when extremes are suppressed")


def _check_histogram_privacy(name: str, histogram: Histogram, non_null_rows: float, k: int) -> None:
    """Rejects histogram bins that cover fewer than `k` rows, and count totals that miss the non-null mass.

    Absolute bin counts must each be at least `k` and (unless `sampled`) sum to the column's non-null count.
    Fraction-encoded counts (values in (0, 1]) are scaled by `non_null_rows` before the `k` check; the sum
    rule applies only to absolute counts.
    """
    non_null = round(non_null_rows)
    # Counts are typed as non-negative ints today; float fractions would arrive only if the encoding widens.
    fractional = any(isinstance(count, float) and 0.0 < count <= 1.0 for count in histogram.counts)
    rare = [
        count for count in histogram.counts if (round(float(count) * non_null_rows) if fractional else int(count)) < k
    ]
    if rare:
        raise ValueError(f"column {name!r}: histogram bins cover fewer than {k} rows: {rare}")
    if not fractional and not histogram.sampled and sum(histogram.counts) != non_null:
        raise ValueError(
            f"column {name!r}: histogram counts must sum to {non_null} non-null values, got {sum(histogram.counts)}"
        )


def _is_generalized_pattern(regex: str) -> bool:
    """Returns whether a regex consists only of character classes and structural operators.

    One literal email domain may end the regex after `@` (such as `@example\\.com`); the producer emits it only for a
    domain shared by at least `min_value_count` rows, and the pattern's own coverage is checked against that count.
    """
    regex = re.sub(r"@(?:[A-Za-z0-9-]|\\\.)+$", "@", regex)
    stripped = re.sub(r"\\[dDsSwW]|\[[^]]+\]|\{\d+(,\d*)?\}|[.*+?^$|()\\-]", "", regex)
    return re.search(r"[A-Za-z0-9]", stripped) is None
