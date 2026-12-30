"""Composition reconstruction and frozen fallback compatibility."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from pyspark.sql import SparkSession

from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.engines.spark.composition import _composition
from profiler_bench.catalog import DATASETS, load
from profiler_bench.fidelity.text_composition import measurements
from profiler_bench.sampler import core, sample
from profiler_bench.sampler.composition import draw_text

from .legacy_text import legacy_string_values


def test_reconstructs_lengths_words_and_class_shares(spark: SparkSession) -> None:
    text = "Abcdef ghijkl mnopqr 1234 !?."
    frame = spark.createDataFrame([(text,)] * 200, ["comment"])
    composition = _composition(frame, frame.comment, 10)
    assert composition is not None
    rng = np.random.default_rng(7)
    values = [draw_text(composition, rng) for _ in range(4000)]
    repeat = np.random.default_rng(7)
    assert values[:20] == [draw_text(composition, repeat) for _ in range(20)]
    expected = measurements(text)
    actual = [measurements(value) for value in values]
    for index in range(5):
        assert np.mean([row[index][0] for row in actual]) == pytest.approx(expected[index][0], abs=0.08)
    assert np.mean([len(value) for value in values]) == pytest.approx(len(text), abs=4)
    assert np.mean([len(value.split()) for value in values]) == pytest.approx(len(text.split()), abs=1)
    words = [len(word) for value in values for word in value.split()]
    assert np.mean(words) == pytest.approx(np.mean([len(word) for word in text.split()]), abs=1.5)


@pytest.mark.parametrize("letter_count", [50, 100])
@pytest.mark.parametrize("letters", ["abcdefghij", "ABCDEFGHIJ"])
def test_disjoint_letter_digit_populations_do_not_invent_other_classes(
    letters: str, letter_count: int, spark: SparkSession
) -> None:
    frame = spark.createDataFrame([(letters,)] * letter_count + [("1234567890",)] * (200 - letter_count), ["comment"])
    composition = _composition(frame, frame.comment, 10)
    assert composition is not None
    rng = np.random.default_rng(29)
    values = [draw_text(composition, rng, max_length=10) for _ in range(1000)]
    assert all(value.isalpha() or value.isdigit() for value in values)
    assert np.mean([value.isalpha() for value in values]) == pytest.approx(letter_count / 200, abs=0.06)
    expected_upper = letter_count / 200 if letters.isupper() else 0.0
    assert np.mean([sum(c.isupper() for c in value) / len(value) for value in values]) == pytest.approx(
        expected_upper, abs=0.07
    )


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_absent_field_is_byte_identical_on_all_xs(name: str, spark: SparkSession) -> None:
    real = load(name, "xs", seed=0, spark=spark)
    profile = profile_tables(real)
    for table in profile.tables:
        assert all(not column.string or column.string.composition is None for column in table.columns)
    current = sample(profile, spark, seed=17)
    with patch.object(core, "_string_values", legacy_string_values):
        frozen = sample(profile, spark, seed=17)
    assert current.report == frozen.report
    for table_name, frame in current.tables.items():
        assert frame.schema == frozen.tables[table_name].schema
        assert frame.collect() == frozen.tables[table_name].collect()
