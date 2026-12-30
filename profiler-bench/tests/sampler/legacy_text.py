"""Frozen pre-P1.6ae string sampler for byte-compatibility tests (fcdc3e3)."""

from __future__ import annotations

import string

import numpy as np

from dbldatagen_profiler.model import ColumnProfile
from profiler_bench.sampler.core import _draw_length, _pattern_values
from profiler_bench.sampler.report import ReportBuilder


def legacy_string_values(
    column: ColumnProfile, count: int, rng: np.random.Generator, report: ReportBuilder, path: str
) -> list[str]:
    stats = column.string
    result: list[str] = []
    top_values = stats.top_values if stats and stats.top_values else []
    top_counts = [round(count * item.frequency) for item in top_values]
    for item, item_count in zip(top_values, top_counts, strict=True):
        result.extend([item.value] * item_count)
    if top_values:
        report.add(path, "used", "string.top_values")
    remaining = max(0, count - len(result))
    if stats and stats.patterns:
        result.extend(_pattern_values(column, remaining, rng, report, path))
        rng.shuffle(result)
        return result[:count]
    length = stats.length if stats else None
    if length:
        report.add(path, "used", "string.length")
    for _index in range(remaining):
        result.append("".join(rng.choice(list(string.ascii_lowercase), max(_draw_length(length, rng), 1))))
    if remaining:
        report.add(path, "approximated", "string.random_fallback")
    if column.distinct_count and remaining:
        target_other = max(1, min(remaining, column.distinct_count.value - len(top_values)))
        generated = result[len(result) - remaining :]
        pool = list(dict.fromkeys(generated))[:target_other]
        while len(pool) < target_other:
            pool.append(f"synthetic_{len(pool)}")
        result[len(result) - remaining :] = [pool[int(index)] for index in rng.integers(0, len(pool), remaining)]
        report.add(path, "used", "distinct_count")
    rng.shuffle(result)
    return result[:count]
