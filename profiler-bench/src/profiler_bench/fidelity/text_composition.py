"""Independent REAL-data support audit for numeric free-text histograms."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable, Iterator

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from dbldatagen_profiler.model import ColumnProfile, PrivacyPolicy, TableProfile, ValueTreatment
from dbldatagen_profiler.model.profile import (
    COMPOSITION_COUNT_GRID,
    COMPOSITION_SHARE_GRID,
    CompositionBin,
    TextComposition,
)


_NAMES = tuple(TextComposition.model_fields)
_COUNT_NAMES = frozenset({"word_length", "words_per_value", "value_length"})


def measurements(text: str) -> list[list[float]]:
    """Python implementation independent of the producer's Spark expressions."""
    return _measurement_function(_NAMES)(text)


def _measurement_function(names: tuple[str, ...]) -> Callable[[str], list[list[float]]]:
    """Builds a self-contained executor closure from driver-resolved field names."""

    def measure(text: str) -> list[list[float]]:
        size = max(1, len(text))
        letters = sum(unicodedata.category(char).startswith("L") for char in text)
        digits = sum(unicodedata.category(char) == "Nd" for char in text)
        spaces = sum(char.isspace() for char in text)
        uppercase = sum(unicodedata.category(char) == "Lu" for char in text)
        words = text.split()
        values = {
            "letters": [letters / size],
            "digits": [digits / size],
            "whitespace": [spaces / size],
            "punctuation": [(len(text) - letters - digits - spaces) / size],
            "uppercase": [uppercase / size],
            "value_length": [float(len(text))],
            "word_length": [float(len(word)) for word in words],
            "words_per_value": [float(len(words))],
        }
        return [values[name] for name in names]

    return measure


def _nested_compositions(columns: list[ColumnProfile], prefix: str) -> Iterator[str]:
    for column in columns:
        path = f"{prefix}.{column.name}"
        if column.string and column.string.composition is not None:
            yield path
        yield from _nested_compositions(column.children or [], path)


def composition_violations(
    table: TableProfile, real: DataFrame, k: int, *, privacy: PrivacyPolicy | None = None
) -> dict[str, float]:
    """Audits all REAL values; nested composition and suppressed extremes fail closed."""
    violations = {}
    for column in table.columns:
        for path in _nested_compositions(column.children or [], f"{table.name}.{column.name}"):
            violations[f"{path}.composition nested"] = 1.0
        if column.string is None or column.string.composition is None:
            continue
        prefix = f"{table.name}.{column.name}.composition"
        if privacy is not None and privacy.extremes == ValueTreatment.SUPPRESSED:
            violations[f"{prefix} suppressed extremes"] = 1.0
        elif column.name not in real.columns:
            violations[prefix] = 1.0
        else:
            failed = _audit(column.string.composition, real.select(real[column.name].alias("v")), k)
            if failed:
                violations[prefix] = float(failed)
    return violations


def _audit(raw: TextComposition, frame: DataFrame, k: int) -> int:
    # Reject bypassed model validation, including booleans, numeric strings and unknown keys.
    try:
        composition = TextComposition.model_validate(raw.model_dump(mode="json"), context={"strict": True})
    except (ValueError, TypeError):
        return 1
    measure = F.udf(
        _measurement_function(tuple(_NAMES)),
        T.ArrayType(T.ArrayType(T.DoubleType(), containsNull=False), containsNull=False),
        useArrow=False,
    )
    values = frame.where(F.col("v").isNotNull()).select(measure("v").alias("m"))
    expressions = []
    bins: list[tuple[str, CompositionBin, str]] = []
    edges: list[tuple[int | None, str]] = []
    for index, name in enumerate(_NAMES):
        histogram = getattr(composition, name) or []
        grid = COMPOSITION_COUNT_GRID if name in _COUNT_NAMES else COMPOSITION_SHARE_GRID
        for position, item in enumerate(histogram):
            matches = _matches(
                F.col("m")[index],
                item.lower,
                item.upper,
                closed=name not in _COUNT_NAMES and item.upper == 1,
                open_low=position == 0,
                open_high=position == len(histogram) - 1,
            )
            label = str(len(bins))
            expressions.extend(
                [F.sum(matches).alias(label + "n"), F.sum((matches > 0).cast("long")).alias(label + "s")]
            )
            bins.append((name, item, label))
        if histogram:
            endpoints = (
                (histogram[0].lower, grid[grid.index(histogram[0].lower) + 1], histogram[0].lower_support),
                (grid[grid.index(histogram[-1].upper) - 1], histogram[-1].upper, histogram[-1].upper_support),
            )
            for low, high, support in endpoints:
                label = f"edge{len(edges)}"
                matches = _matches(F.col("m")[index], low, high, closed=name not in _COUNT_NAMES and high == 1)
                expressions.append(F.sum((matches > 0).cast("long")).alias(label))
                edges.append((support, label))
    row = values.agg(*expressions).first()
    if row is None:
        return 1
    failed = sum(
        1
        for name, item, label in bins
        if not math.isfinite(item.lower + item.upper)
        or int(row[label + "s"] or 0) < max(k, item.support)
        or int(row[label + "n"] or 0) != item.count
        or (name != "word_length" and item.support != item.count)
    )
    failed += sum(
        1
        for support, label in edges
        if support is None or support < k or int(row[label] or 0) < k or int(row[label] or 0) != support
    )
    return failed


def _matches(
    values: Column, low: float, high: float, closed: bool, *, open_low: bool = False, open_high: bool = False
) -> Column:
    return F.size(
        F.filter(
            values,
            lambda value: (F.lit(True) if open_low else value >= low)
            & (F.lit(True) if open_high else ((value <= high) if closed else (value < high))),
        )
    )
