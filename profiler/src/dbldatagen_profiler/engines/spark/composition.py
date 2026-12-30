"""Fixed-grid text aggregates; raw text never leaves Spark."""

from __future__ import annotations

from itertools import pairwise

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from dbldatagen_profiler.model import PrivacyPolicy, Sensitivity, StringStats, TableProfile
from dbldatagen_profiler.model.profile import (
    COMPOSITION_COUNT_GRID,
    COMPOSITION_SHARE_GRID,
    CompositionBin,
    TextComposition,
)


def _measurements(value: Column) -> dict[str, Column]:
    length = F.greatest(F.length(value), F.lit(1))
    letters = F.length(F.regexp_replace(value, r"[^\p{L}]", ""))
    digits = F.length(F.regexp_replace(value, r"[^\p{Nd}]", ""))
    whitespace = F.length(F.regexp_replace(value, r"(?U)[^\s\x1c-\x1f]", ""))
    words = F.filter(F.split(value, r"(?U)[\s\x1c-\x1f]+"), lambda word: F.length(word) > 0)
    return {
        "letters": F.array(letters / length),
        "digits": F.array(digits / length),
        "whitespace": F.array(whitespace / length),
        "punctuation": F.array((F.length(value) - letters - digits - whitespace) / length),
        "uppercase": F.array(F.length(F.regexp_replace(value, r"[^\p{Lu}]", "")) / length),
        "value_length": F.array(F.length(value).cast("double")),
        "word_length": F.transform(words, lambda word: F.length(word).cast("double")),
        "words_per_value": F.array(F.size(words).cast("double")),
    }


def _merge_bins(
    grid: tuple[float, ...], counts: list[int], supports: list[int], k: int, *, disjoint: bool = True
) -> list[CompositionBin]:
    """Merges neighbours using source-value support, never token mass.

    For token lengths the maximum is a conservative union-support lower bound.
    All edges are public grid boundaries, never observed extrema.
    """
    result: list[CompositionBin] = []
    start, mass, support, end = 0, 0, 0, 0
    for index, (count, source_count) in enumerate(zip(counts, supports, strict=True)):
        if count == 0:
            continue
        if mass == 0:
            start = index
        mass += count
        end = index + 1
        support = support + source_count if disjoint else max(support, source_count)
        if support >= k:
            result.append(CompositionBin(lower=grid[start], upper=grid[end], count=mass, support=support))
            mass, support = 0, 0
    if result and mass:
        last = result.pop()
        union = last.support + support if disjoint else max(last.support, support)
        result.append(CompositionBin(lower=last.lower, upper=grid[end], count=last.count + mass, support=union))
    return result


def _bin_size(values: Column, low: float, high: float, closed: bool) -> Column:
    return F.size(F.filter(values, lambda x: (x >= low) & ((x <= high) if closed else (x < high))))


def _composition(df: DataFrame, value: Column, k: int) -> TextComposition | None:
    measurements = _measurements(value)
    expressions = []
    for name, values in measurements.items():
        grid = (
            COMPOSITION_COUNT_GRID
            if name in {"word_length", "words_per_value", "value_length"}
            else COMPOSITION_SHARE_GRID
        )
        for index, (low, high) in enumerate(pairwise(grid)):
            size = _bin_size(
                values, low, high, name not in {"word_length", "words_per_value", "value_length"} and high == 1
            )
            expressions.extend(
                [F.sum(size).alias(f"{name}_{index}_n"), F.sum((size > 0).cast("long")).alias(f"{name}_{index}_s")]
            )
    token_sizes = F.size(measurements["word_length"])
    expressions.extend(
        [F.sum(token_sizes).alias("tokens"), F.sum((token_sizes > 0).cast("long")).alias("word_sources")]
    )
    row = df.where(value.isNotNull()).agg(F.count(F.lit(1)).alias("n"), *expressions).first()
    if row is None or row["n"] < k:
        return None
    result = {}
    for name in measurements:
        grid = (
            COMPOSITION_COUNT_GRID
            if name in {"word_length", "words_per_value", "value_length"}
            else COMPOSITION_SHARE_GRID
        )
        bins = _merge_bins(
            grid,
            [int(row[f"{name}_{i}_n"] or 0) for i in range(len(grid) - 1)],
            [int(row[f"{name}_{i}_s"] or 0) for i in range(len(grid) - 1)],
            k,
            disjoint=name != "word_length",
        )
        if name == "word_length" and not bins and int(row["word_sources"] or 0) >= k:
            occupied = [i for i in range(len(grid) - 1) if row[f"{name}_{i}_n"]]
            bins = [
                CompositionBin(
                    lower=grid[occupied[0]],
                    upper=grid[occupied[-1] + 1],
                    count=int(row["tokens"]),
                    support=int(row["word_sources"]),
                )
            ]
        if bins:
            result[name] = bins
        elif name != "word_length":
            return None
    return TextComposition.model_validate(result, context={"strict": True})


def with_composition(df: DataFrame, table: TableProfile, privacy: PrivacyPolicy) -> TableProfile:
    """Adds aggregates to published top-level free text only, after PII suppression and key handling."""
    columns = []
    for source in table.columns:
        column = source
        if column.string is not None and column.semantic and column.semantic.sensitivity == Sensitivity.FREE_TEXT:
            composition = _composition(df, df[column.name], privacy.min_value_count)
            if composition is not None:
                stats = column.string or StringStats()
                column = column.model_copy(update={"string": stats.model_copy(update={"composition": composition})})
        columns.append(column)
    return table.model_copy(update={"columns": columns})
