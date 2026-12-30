"""Independent REAL-data support audit for numeric free-text histograms."""

from __future__ import annotations

import math
import unicodedata

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from dbldatagen_profiler.model import TableProfile
from dbldatagen_profiler.model.profile import CompositionBin, TextComposition


_NAMES = tuple(TextComposition.model_fields)


def measurements(text: str) -> list[list[float]]:
    """Python implementation independent of the producer's Spark expressions."""
    size = max(1, len(text))
    letters = sum(unicodedata.category(char).startswith("L") for char in text)
    digits = sum(unicodedata.category(char) == "Nd" for char in text)
    spaces = sum(char.isspace() for char in text)
    uppercase = sum(unicodedata.category(char) == "Lu" for char in text)
    values = {
        "letters": [letters / size],
        "digits": [digits / size],
        "whitespace": [spaces / size],
        "punctuation": [(len(text) - letters - digits - spaces) / size],
        "uppercase": [uppercase / size],
        "value_length": [float(len(text))],
        "word_length": [float(len(word)) for word in text.split()],
        "words_per_value": [float(len(text.split()))],
    }
    return [values[name] for name in _NAMES]


def composition_violations(table: TableProfile, real: DataFrame, k: int) -> dict[str, float]:
    """Verifies every interval against all REAL values, never sampled rows or claimed support."""
    violations = {}
    measure = F.udf(
        measurements, T.ArrayType(T.ArrayType(T.DoubleType(), containsNull=False), containsNull=False), useArrow=False
    )
    for column in table.columns:
        if column.string is None or column.string.composition is None:
            continue
        prefix = f"{table.name}.{column.name}.composition"
        if column.name not in real.columns:
            violations[prefix] = 1.0
            continue
        # Reject bypassed model validation, including booleans, numeric strings and unknown keys.
        data = column.string.composition.model_dump(mode="json")
        try:
            composition = TextComposition.model_validate(data, context={"strict": True})
        except (ValueError, TypeError):
            violations[prefix] = 1.0
            continue
        frame = real.select(real[column.name].alias("v")).where(F.col("v").isNotNull())
        values = frame.select(measure("v").alias("m"))
        expressions = []
        bins: list[tuple[str, CompositionBin, str]] = []
        for index, name in enumerate(_NAMES):
            for item in getattr(composition, name) or []:
                closed = name not in {"word_length", "words_per_value", "value_length"} and item.upper == 1
                matches = _matches(F.col("m")[index], item.lower, item.upper, closed)
                label = str(len(bins))
                expressions.extend(
                    [F.sum(matches).alias(label + "n"), F.sum((matches > 0).cast("long")).alias(label + "s")]
                )
                bins.append((name, item, label))
        row = values.agg(*expressions).first()
        if row is None:
            violations[prefix] = 1.0
            continue
        failed = sum(
            1
            for name, item, label in bins
            if not math.isfinite(item.lower + item.upper)
            or int(row[label + "s"] or 0) < max(k, item.support)
            or int(row[label + "n"] or 0) != item.count
        )
        if failed:
            violations[prefix] = float(failed)
    return violations


def _matches(values: Column, low: float, high: float, closed: bool) -> Column:
    return F.size(F.filter(values, lambda value: (value >= low) & ((value <= high) if closed else (value < high))))
