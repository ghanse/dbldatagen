"""JSON-serializable score objects and the weighted aggregation shared by every metric family.

Every score is in [0, 1] with 1 meaning perfect. Each object keeps the per-metric detail it was aggregated from, so a
change in a top-level score can be traced to the column, pair, check, or key that moved.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, SerializerFunctionWrapHandler, model_serializer


Score = float


class _Score(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ColumnScore(_Score):
    """Scores of one leaf column.

    Attributes:
        path: Leaf path, see `frames.Leaf`.
        kind: `numeric`, `categorical`, `string`, `length`, or `missing` when the synth lacks the column or its type.
        metrics: Score per metric: `ks`, `wasserstein`, `tvd`, `format`, `length_ks`, `length_wasserstein`,
            `special_values`, `missing`, `null_fraction`, `distinct`.
        raw: Raw distance or error behind each metric, and the real and synth values it compares.
    """

    path: str
    kind: str
    metrics: dict[str, Score]
    raw: dict[str, float] = {}


class PairScore(_Score):
    """Dependence error of one column pair.

    Attributes:
        columns: The two columns; for `correlation_ratio` the first is the conditioning column.
        measure: `pearson`, `spearman`, `cramers_v`, `correlation_ratio`, or `value_agreement` (two high-cardinality
            string columns; `real` and `synth` are their exact-equality rates).
        declared: Whether the manifest declares the pair; otherwise it was drawn at random.
        real: Measure on the real sample.
        synth: Measure on the synth sample, or None when the synth lacks a column.
        score: 1 - min(1, |real - synth|); for `value_agreement`, also the shared-prefix length distance.
    """

    columns: tuple[str, str]
    measure: str
    declared: bool
    real: float
    synth: float | None
    score: Score


class CheckScore(_Score):
    """Satisfaction of one check constraint or functional dependency on the synth.

    Attributes:
        label: The constraint.
        kind: `check` or `functional_dependency`.
        score: Fraction of synth rows satisfying a check, or the largest fraction of rows that can be kept so a
            functional dependency holds.
    """

    label: str
    kind: Literal["check", "functional_dependency"]
    score: Score


class KeyScore(_Score):
    """Validity of one key on the synth.

    Attributes:
        columns: Key columns.
        kind: `primary` or `unique`.
        score: Distinct non-null keys over rows (primary) or over rows with a non-null key (unique).
    """

    columns: tuple[str, ...]
    kind: Literal["primary", "unique"]
    score: Score


class ForeignKeyScore(_Score):
    """Referential integrity and fan-out of one foreign key.

    Attributes:
        label: The foreign key.
        real_coverage: Fraction of non-null real child keys with a parent.
        synth_coverage: Fraction of non-null synth child keys with a parent.
        fanout_ks: Kolmogorov-Smirnov statistic of child rows per parent key, real vs synth.
        fanout_wasserstein: Normalized Wasserstein-1 distance of the same.
        score: Mean of 1 - |coverage error|, 1 - fanout_ks, and 1 - fanout_wasserstein.
    """

    label: str
    real_coverage: float
    synth_coverage: float
    fanout_ks: float
    fanout_wasserstein: float
    score: Score


class FeatureImportance(_Score):
    """Permutation importance of one discriminator feature.

    Attributes:
        feature_path: Feature path, see `frames.Leaf`; derived features carry a `#` suffix.
        importance: Mean held-out AUC drop when the feature is permuted.
    """

    feature_path: str
    importance: float


class DiscriminatorScore(_Score):
    """Two-sample classifier score.

    Only aggregates are kept: no row values, row identities, or per-row probabilities.

    Attributes:
        auc: Held-out AUC of a gradient-boosted classifier telling synth from real rows.
        log_loss: Held-out log-loss of the same classifier, see `stats.log_loss`.
        rows: Rows per side sampled before the split.
        n_test: Test rows per side after the entity split.
        histogram: Counts of the predicted synth probability in equal-width bins over [0, 1], keyed `real` and
            `synth`.
        features: Feature columns the classifier saw.
        excluded: Top-level columns left out of the features: keys, foreign keys, monotonic, and near-unique
            integer identifiers.
        split_by: Entity columns deciding a row's fold (`+` joins a composite key), see `stats.entity_folds`; empty
            means the row position.
        split_fallback: Sides (`real`, `synth`) whose entities left a fold empty and that split by position.
        score: 1 - |auc - 0.5| * 2.
        importances: Features with the largest permutation importance, largest first, when the configuration asks for
            them (`discriminator.importance_top`) and the AUC reaches `discriminator.importance_min_auc`. A diagnostic
            only: no score or gate reads it. Left out of the serialized score when None.
    """

    auc: float
    log_loss: float
    rows: int
    n_test: int
    histogram: dict[str, list[int]]
    features: int
    excluded: list[str] = []
    split_by: list[str] = []
    split_fallback: list[str] = []
    score: Score
    importances: list[FeatureImportance] | None = None

    @model_serializer(mode="wrap")
    def _drop_absent_importances(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if data.get("importances") is None:
            data.pop("importances", None)
        return data


class JoinDiscriminator(_Score):
    """Discriminator on child rows joined to the non-key columns of their parent along one foreign key.

    Attributes:
        label: The foreign key.
        discriminator: Score of the joined frame, or None when a side lacks the tables or too few rows join.
    """

    label: str
    discriminator: DiscriminatorScore | None = None


class DiscriminatorGap(_Score):
    """Discriminator gap of one dataset against its real-vs-real ceiling.

    Every table and foreign-key join the ceiling scored is a unit with equal weight. A unit the synth lacks counts
    as fully separable (gap 1).

    Attributes:
        gap: Mean of the unit gaps (`stats.log_loss_gap`), or None when the ceiling has no unit. Lower is better.
        auc: Mean held-out AUC over the units the synth has.
        log_loss: Mean held-out log-loss over the same units.
        ceiling_auc: Mean ceiling AUC over every unit.
        units: Gap per unit, keyed by table name or foreign-key label.
    """

    gap: float | None
    auc: float | None
    log_loss: float | None
    ceiling_auc: float | None
    units: dict[str, float]


class TableReconstruction(_Score):
    """Reconstruction scores of one table.

    Attributes:
        name: Table name.
        real_rows: Real row count.
        synth_rows: Synth row count, or 0 when the synth lacks the table.
        schema_match: Columns with the same name and type on both sides over all column names.
        columns: Per-leaf scores.
        pairs: Pairwise dependence errors.
        checks: Constraint satisfaction on the synth.
        keys: Key validity on the synth.
        foreign_keys: Foreign keys whose child is this table.
        discriminator: Two-sample classifier score, when both sides have enough rows.
        groups: Score per reconstruction group present in this table.
        weights: Effective weight of each group in `score`: the configured weights renormalized over the groups present.
            Tables with different groups weight the same group differently, so compare table scores group by group.
        score: Weighted mean of `groups`.
    """

    name: str
    real_rows: int
    synth_rows: int
    schema_match: Score
    columns: list[ColumnScore] = []
    pairs: list[PairScore] = []
    checks: list[CheckScore] = []
    keys: list[KeyScore] = []
    foreign_keys: list[ForeignKeyScore] = []
    discriminator: DiscriminatorScore | None = None
    groups: dict[str, Score]
    weights: dict[str, float]
    score: Score

    def relative_to(self, ceiling: TableReconstruction) -> float:
        """Returns the weighted mean of each group as a fraction of the ceiling's same group, each capped at 1.

        A group the ceiling lacks, or scores 0, counts as is. Capping per group keeps a group above its ceiling from
        masking one below it.
        """
        relative = {
            name: min(1.0, value / ceiling.groups[name]) if ceiling.groups.get(name, 0.0) > 0 else value
            for name, value in self.groups.items()
        }
        return clamp(sum(self.weights[name] * value for name, value in relative.items()))


class ReconstructionScore(_Score):
    """Reconstruction score of one dataset: synthetic data against the real data it imitates.

    Attributes:
        dataset: Catalog dataset name.
        tier: Scale tier.
        seed: Seed of the metric's sampling.
        config_version: Metrics configuration version.
        config_hash: Metrics configuration hash.
        tables: Per-table scores.
        joins: Discriminator per foreign key on child rows joined to their parent.
        score: Mean of the table scores.
    """

    dataset: str
    tier: str
    seed: int
    config_version: str
    config_hash: str
    tables: list[TableReconstruction]
    joins: list[JoinDiscriminator] = []
    score: Score

    def relative_to(self, ceiling: ReconstructionScore) -> float:
        """Returns the mean over tables of each table's score relative to the real-vs-real `ceiling`.

        See `TableReconstruction.relative_to`; a table missing from the ceiling counts with its own score.
        """
        ceilings = {t.name: t for t in ceiling.tables}
        values = [t.relative_to(ceilings[t.name]) if t.name in ceilings else t.score for t in self.tables]
        return mean(values) or 0.0

    def discriminators(self) -> dict[str, DiscriminatorScore | None]:
        """Returns the discriminator of every table and foreign-key join, keyed by table name or join label."""
        return {t.name: t.discriminator for t in self.tables} | {j.label: j.discriminator for j in self.joins}

    def discriminator_gap(self, ceiling: ReconstructionScore) -> DiscriminatorGap:
        """Returns the dataset's discriminator gap against the real-vs-real `ceiling`, see `DiscriminatorGap`."""
        mine = self.discriminators()
        bounds = {unit: d for unit, d in ceiling.discriminators().items() if d is not None}
        units = {unit: _unit_gap(mine.get(unit), bound) for unit, bound in bounds.items()}
        present = [d for unit, d in mine.items() if unit in bounds and d is not None]
        return DiscriminatorGap(
            gap=mean(list(units.values())),
            auc=mean([d.auc for d in present]),
            log_loss=mean([d.log_loss for d in present]),
            ceiling_auc=mean([d.auc for d in bounds.values()]),
            units=units,
        )

    def group_means(self) -> dict[str, float]:
        """Returns each reconstruction group's mean over the tables that have it."""
        names = sorted({name for t in self.tables for name in t.groups})
        return {
            name: sum(v) / len(v) for name in names if (v := [t.groups[name] for t in self.tables if name in t.groups])
        }


class StructureItem(_Score):
    """One planted structure and whether the profile recovered it.

    Attributes:
        target: The planted structure.
        status: `recovered`, `partial`, or `not recovered`.
        credit: Recovery credit in [0, 1].
        note: Why the item was not fully recovered, when known.
    """

    target: str
    status: Literal["recovered", "partial", "not recovered"]
    credit: Score
    note: str | None = None


class StructureCategory(_Score):
    """Recovery of one category of planted structure in one table.

    Attributes:
        recall: Mean credit over planted items.
        precision: Mean credit over the profile's claims that target this category's planted columns, or None when
            the profile makes no such claims or the category has no notion of a claim.
        score: F1 of recall and precision, or the recall when precision is None.
        items: Planted items.
        claims: Number of claims counted in the precision.
        verified_true: Claims about unplanted structure that hold on the real data (left out of precision).
        verified_false: Claims about unplanted structure that do not hold (counted as 0 in precision). Only these
            counts are kept: neither the claimed nor the real values are recorded.
    """

    recall: Score
    precision: Score | None
    score: Score
    items: list[StructureItem]
    claims: int = 0
    verified_true: int = 0
    verified_false: int = 0


class TableStructure(_Score):
    """Structure recovery of one table.

    Attributes:
        name: Table name.
        categories: Categories with planted items.
        weights: Effective weight of each category in `score`, renormalized over the categories present.
        score: Weighted mean of the category scores.
    """

    name: str
    categories: dict[str, StructureCategory]
    weights: dict[str, float]
    score: Score


class StructureScore(_Score):
    """Structure recovery of one dataset: how much of the planted structure the profile states.

    Attributes:
        dataset: Catalog dataset name.
        config_version: Metrics configuration version.
        config_hash: Metrics configuration hash.
        tables: Per-table recovery.
        score: Mean of the table scores.
    """

    dataset: str
    config_version: str
    config_hash: str
    tables: list[TableStructure]
    score: Score


class GuardCheck(_Score):
    """One privacy guard check.

    Attributes:
        name: Check name.
        value: Measured value.
        threshold: Threshold from the configuration.
        passed: Whether the value is on the safe side of the threshold.
        detail: Measured values behind `value`, e.g. the synth and holdout rates.
        measured: False when the check had too few independent baseline rows to be measured; it is then neither
            a pass nor a fail and does not decide `PrivacyScore.passed`.
    """

    name: str
    value: float
    threshold: float
    passed: bool
    detail: dict[str, float] = {}
    measured: bool = True


class PrivacyScore(_Score):
    """Privacy guard of one dataset.

    Attributes:
        dataset: Catalog dataset name.
        config_version: Metrics configuration version.
        config_hash: Metrics configuration hash.
        checks: Every guard check, named `<table>.<check>` or `profile.<check>`.
        passed: Whether `status` is `pass`.
        status: `fail` when a measured check failed; `unmeasured` on a real dataset where no copy, partial-copy, or
            distance-to-closest-record check was measured; `pass` otherwise.
        skipped_calendar_tables: Tables whose manifest `privacy_role` is `calendar`, so row-level copy,
            partial-copy, and DCR checks were skipped.
    """

    dataset: str
    config_version: str
    config_hash: str
    checks: list[GuardCheck]
    passed: bool
    status: Literal["pass", "fail", "unmeasured"] = "pass"
    skipped_calendar_tables: list[str] = []


class OverallScore(_Score):
    """Reconstruction score across datasets.

    Attributes:
        config_hash: Metrics configuration hash shared by every input.
        datasets: Reconstruction score per dataset.
        relative: Score per dataset as a fraction of its ceiling, when a ceiling was given.
        score: Mean over datasets.
        relative_score: Mean of `relative`, when every dataset has a ceiling.
    """

    config_hash: str
    datasets: dict[str, Score]
    relative: dict[str, Score] = {}
    score: Score
    relative_score: Score | None = None


def mean(values: Sequence[float]) -> float | None:
    """Returns the mean of `values`, or None when empty."""
    return sum(values) / len(values) if values else None


def weighted(
    groups: Mapping[str, float | None], weights: Mapping[str, float]
) -> tuple[dict[str, float], dict[str, float], float]:
    """Returns the present groups, their effective weights, and their weighted mean.

    Weights are renormalized over the present groups, so a table without, say, foreign keys spreads that weight over
    the rest; the mean is 1 when no group is present.
    """
    present = {name: value for name, value in groups.items() if value is not None}
    total = sum(weights[name] for name in present)
    if total == 0:
        return present, {}, 1.0
    effective = {name: weights[name] / total for name in present}
    return present, effective, clamp(sum(effective[name] * value for name, value in present.items()))


def _unit_gap(score: DiscriminatorScore | None, ceiling: DiscriminatorScore) -> float:
    return 1.0 if score is None else log_loss_gap(score.log_loss, ceiling.log_loss)


def log_loss_gap(log_loss_value: float, ceiling: float) -> float:
    """Returns normalized separability relative to real-vs-real and the trivial classifier, lower being better.

    With reference `r = min(ceiling, ln 2)`, the gap is `(r - log_loss_value) / r` clipped to [0, 1]: zero when the
    classifier does no better than on two real samples (or than the constant prior), and one at perfect separation.
    Unlike AUC, log-loss keeps moving after the classes become rank-separable.
    """
    trivial = math.log(2)
    reference = min(ceiling, trivial)
    if reference <= 0:
        return 0.0 if log_loss_value >= reference else 1.0
    return min(1.0, max(0.0, (reference - log_loss_value) / reference))


def clamp(value: float) -> float:
    """Returns `value` clamped to [0, 1]."""
    return min(1.0, max(0.0, value))


def overall(
    scores: Sequence[ReconstructionScore], ceilings: Mapping[str, ReconstructionScore] | None = None
) -> OverallScore:
    """Returns the mean reconstruction score across datasets, with each as a fraction of its ceiling when given.

    Raises:
        ValueError: If the scores or ceilings were computed with different metric configurations.
    """
    ceilings = ceilings or {}
    hashes = {s.config_hash for s in [*scores, *ceilings.values()]}
    if len(hashes) != 1:
        raise ValueError("scores use different metric configurations")
    datasets = {s.dataset: s.score for s in scores}
    relative = {s.dataset: s.relative_to(ceilings[s.dataset]) for s in scores if s.dataset in ceilings}
    return OverallScore(
        config_hash=hashes.pop(),
        datasets=datasets,
        relative=relative,
        score=mean(list(datasets.values())) or 0.0,
        relative_score=mean(list(relative.values())) if len(relative) == len(datasets) else None,
    )
