"""Explicit prose declarations affect accuracy only, including nested leaves and joins."""

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from dbldatagen_profiler.engines.spark import profile_tables
from profiler_bench.catalog.manifest import Column, ForeignKey, Format, Manifest, Table
from profiler_bench.fidelity import score_privacy, score_reconstruction
from profiler_bench.fidelity.config import load_config


@pytest.fixture(scope="module")
def prose_scores(spark: SparkSession) -> tuple:
    tables = tuple(
        Table(
            name=name,
            primary_key=("id",) if name == "parent" else (),
            columns=(
                Column(name="id", type="bigint"),
                Column(name="body", type="string", privacy="free_text", formats=(Format(regex=".*", share=1.0),)),
                Column(name="name", type="string"),
                Column(name="amount", type="double"),
                Column(
                    name="messages",
                    type="array",
                    element=Column(
                        name="element",
                        type="struct",
                        fields=(
                            Column(name="message", type="string"),
                            Column(name="sender", type="string"),
                        ),
                    ),
                ),
                Column(
                    name="details",
                    type="struct",
                    fields=(Column(name="note", type="string"), Column(name="status", type="string")),
                ),
            ),
            inference_secrets=("body",),
        )
        for name in ("parent", "child")
    )
    manifest = Manifest(
        dataset="prose",
        tier="xs",
        structure_seed=0,
        description="",
        tables=tables,
        foreign_keys=(
            ForeignKey(child_table="child", child_columns=("id",), parent_table="parent", parent_columns=("id",)),
        ),
    )
    declared = manifest.model_copy(
        update={
            "tables": tuple(
                t.model_copy(update={"free_text": ("body", "details.note", "messages.element.message")}) for t in tables
            )
        }
    )
    frame = spark.range(80).select(
        "id",
        F.concat(F.lit("A long prose sentence number "), F.col("id")).alias("body"),
        (F.col("id") % 3).cast("string").alias("name"),
        F.col("id").cast("double").alias("amount"),
        F.array(
            F.struct(F.concat(F.lit("Support message "), F.col("id")).alias("message"), F.lit("agent").alias("sender"))
        ).alias("messages"),
        F.struct(F.concat(F.lit("Nested prose "), F.col("id")).alias("note"), F.lit("open").alias("status")).alias(
            "details"
        ),
    )
    real = dict.fromkeys(("parent", "child"), frame)
    synth = {
        name: f.withColumn("body", F.lit("Changed prose!")).withColumn(
            "details", F.struct(F.lit("Changed nested prose!").alias("note"), F.lit("open").alias("status"))
        )
        for name, f in real.items()
    }
    before = score_reconstruction(real, synth, manifest, seed=0)
    after = score_reconstruction(real, synth, declared, seed=0)
    return real, synth, manifest, declared, before, after


def test_free_text_and_derived_features_leave_accuracy_only(prose_scores: tuple) -> None:
    _, _, _, _, before, after = prose_scores
    for old, new in zip(before.tables, after.tables, strict=True):
        excluded = {"body", "details.note", "messages[].message"}
        assert any(c.path == "body" for c in old.columns)
        assert any(c.path == "messages[].message" for c in old.columns)
        assert {"messages#length", "messages[].sender"} <= {c.path for c in new.columns}
        assert not any(c.path.split("#")[0] in excluded for c in new.columns)
        assert [c for c in old.columns if c.path.split("#")[0] not in excluded] == new.columns
        assert any("body#" in p.columns[0] + p.columns[1] for p in old.pairs)
        assert all(
            "body" not in p.columns[0] + p.columns[1] and "details.note" not in p.columns[0] + p.columns[1]
            for p in new.pairs
        )
        assert old.schema_match == new.schema_match
        assert old.checks == new.checks and old.keys == new.keys and old.foreign_keys == new.foreign_keys
        # body: raw + chars/digits/letters/punctuation/format; nested note: raw + four counts.
        assert old.discriminator.features - new.discriminator.features == 11
    # Joins currently use atomic raw columns: one prose field on each side.
    assert before.joins[0].discriminator.features - after.joins[0].discriminator.features == 2
    assert "body" in after.joins[0].discriminator.excluded


def test_privacy_is_byte_identical_with_free_text_declarations(prose_scores: tuple) -> None:
    real, synth, manifest, declared, _, _ = prose_scores
    profile = profile_tables(real, detect_pii=False)
    # Include holdout/chance so the attack path runs too, even for this small fixture.
    before = score_privacy(real, synth, profile, manifest, holdout=real, chance=synth, seed=0, config=load_config())
    after = score_privacy(real, synth, profile, declared, holdout=real, chance=synth, seed=0, config=load_config())
    assert before.model_dump_json().encode() == after.model_dump_json().encode()
    assert any("body" in c.name for c in after.checks)
