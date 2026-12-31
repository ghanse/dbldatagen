"""Zero-concentrated differential privacy (zCDP) accounting for a dp-mode profile run.

One `Accountant` covers one profile run. It turns the target `(epsilon, delta)` into a zCDP budget `rho`, splits
`rho` across statistic families by weight, and hands every released statistic its Gaussian noise scale. Releases
compose additively in `rho` (Bun and Steinke 2016, Lemma 1.7), including adaptively chosen ones, so a later
family may depend on the noisy output of an earlier one.

Formulas, all from the literature:

- zCDP to (epsilon, delta): `epsilon = rho + 2 * sqrt(rho * ln(1 / delta))` (Bun and Steinke 2016, Proposition 1.3).
  The inverse gives the budget: `rho = (sqrt(epsilon + ln(1 / delta)) - sqrt(ln(1 / delta))) ** 2`.
- Gaussian mechanism: noise with standard deviation `sigma` on a query with L2 sensitivity `sensitivity` satisfies
  `sensitivity ** 2 / (2 * sigma ** 2)`-zCDP (Bun and Steinke 2016, Proposition 1.6). The profiler adds discrete
  Gaussian noise to integer counts, which satisfies the same bound up to a term of `10 * exp(-2 * pi ** 2 * sigma ** 2)`
  per coordinate (Canonne, Kamath and Steinke 2020, "The Discrete Gaussian for Differential Privacy", multivariate
  concentrated-DP theorem); `MIN_SIGMA` makes that term below 1e-33.
- Partition selection: a key is published only when its noisy count exceeds a threshold derived from `delta`
  (Gaussian thresholding; Wilson et al. 2020, "Differentially Private SQL with Bounded User Contribution";
  Desfontaines, Voss, Gipson and Mandayam 2022, "Differentially private partition selection"). A key that exists
  only because of one unit holds at most `max_count` rows of it, and that unit touches at most `max_keys` keys,
  so with the discrete Gaussian's sub-Gaussian tail `P(Y > t) <= exp(-t ** 2 / (2 * sigma ** 2))` (Canonne, Kamath
  and Steinke 2020) the threshold `max_count + sigma * sqrt(2 * ln(max_keys / delta))` publishes any of them with
  probability at most `delta`. The release is then delta-approximate rho-zCDP (Bun and Steinke 2016, Section 8),
  and approximate zCDP composes by adding both `rho` and `delta`.

The run's `delta` is split in two: `SELECTION_DELTA_SHARE` of it is shared equally by an upper bound on the
partition-selection releases (planned from the schema and the policy), and the rest is the conversion `delta` used
to compute `rho`.

The guarantee is the requested `(epsilon, delta)`, in the worst case: every family's budget is fixed before it
runs, and no statistic can spend more than its share, whatever earlier noisy outputs decide. `rho_spent`,
`epsilon_spent`, and `delta_spent` describe what one run happened to spend; they depend on noisy outcomes and are a
diagnostic, not a guarantee.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, inf, isfinite, log, nextafter, sqrt

from dbldatagen_profiler.model.profile import DP_DEFAULT_WEIGHTS, DP_FAMILIES, DP_MECHANISMS, DP_MIN_SIGMA


FAMILIES = DP_FAMILIES
"""Statistic families, in the order a dp-mode run releases them.

- `counts`: table row counts, null counts, boolean true counts, distinct counts, and repetition buckets.
- `distributions`: numeric and temporal histograms (range, then shape), and string and collection lengths.
- `top_values`: partition selection and counts of frequent string values.
- `patterns`: partition selection and counts of string shape keys, including literal email domains.
- `dependencies`: Pearson sufficient statistics, Cramér's V contingency tables, and temporal-pair lags.
- `relationships`: foreign-key orphan counts and fan-out histograms.
"""

DEFAULT_WEIGHTS: Mapping[str, float] = DP_DEFAULT_WEIGHTS
"""Default share of `rho` per family, renormalised over the families a run actually has."""

SELECTION_DELTA_SHARE = 0.5
MIN_SIGMA = DP_MIN_SIGMA
_TOLERANCE = 1e-9


def epsilon_from_rho(rho: float, delta: float) -> float:
    """Returns the epsilon at which a rho-zCDP mechanism is (epsilon, delta)-DP (Bun and Steinke 2016, Prop. 1.3)."""
    if rho < 0 or not 0 < delta < 1:
        raise ValueError("epsilon_from_rho requires rho >= 0 and 0 < delta < 1")
    return rho + 2 * sqrt(rho * log(1 / delta))


def rho_from_epsilon(epsilon: float, delta: float) -> float:
    """Returns the largest rho whose (epsilon, delta) conversion is at most `epsilon`; inverts `epsilon_from_rho`."""
    if not (epsilon > 0 and isfinite(epsilon)) or not 0 < delta < 1:
        raise ValueError("rho_from_epsilon requires epsilon > 0 and 0 < delta < 1")
    term = log(1 / delta)
    return (sqrt(epsilon + term) - sqrt(term)) ** 2


def gaussian_sigma(rho: float, sensitivity: float) -> float:
    """Returns the noise scale `sensitivity / sqrt(2 * rho)` (Bun and Steinke 2016, Prop. 1.6), at least `MIN_SIGMA`."""
    if rho <= 0 or sensitivity <= 0:
        raise ValueError("gaussian_sigma requires rho > 0 and sensitivity > 0")
    return max(MIN_SIGMA, sensitivity / sqrt(2 * rho))


def _cost(sensitivity: float, sigma: float) -> float:
    """Returns `sensitivity ** 2 / (2 * sigma ** 2)` computed exactly and rounded up to the next float.

    The noise sampler uses exactly `Fraction.from_float(sigma) ** 2` as its variance, and the sensitivity is rounded
    up by one unit in the last place first, so float rounding never undercounts the cost.
    """
    exact = Fraction.from_float(nextafter(sensitivity, inf)) ** 2 / (2 * Fraction.from_float(sigma) ** 2)
    value = float(exact)
    return value if Fraction.from_float(value) >= exact else nextafter(value, inf)


def selection_threshold(sigma: float, delta: float, max_keys: int, max_count: float, min_count: int = 1) -> float:
    """Returns the noisy-count threshold of Gaussian partition selection.

    Args:
        sigma: Noise scale of the key counts.
        delta: Probability budget for publishing any key that exists only because of one unit.
        max_keys: Most keys one unit can touch (L0 contribution bound).
        max_count: Most rows one unit adds to one key (L-infinity contribution bound).
        min_count: Keys with fewer true rows are dropped before noise. The threshold rises by `min_count - 1`, so a
            key that one unit moves across that cut is published with probability at most `delta / max_keys`;
            `min_count = 1` is plain Gaussian thresholding.

    Returns:
        `min_count - 1 + max_count + sigma * sqrt(2 * ln(max_keys / delta))`.
    """
    if sigma <= 0 or not 0 < delta < 1 or max_keys < 1 or max_count <= 0 or min_count < 1:
        raise ValueError("selection_threshold requires sigma > 0, 0 < delta < 1, max_keys >= 1, and max_count > 0")
    return min_count - 1 + max_count + sigma * sqrt(2 * log(max_keys / delta))


@dataclass(frozen=True)
class Release:
    """One released statistic and the budget it used.

    Attributes:
        name: Statistic name, such as `orders.amount:shape`.
        table: Table the statistic describes (the child table for relationships).
        mechanism: Mechanism name from `dbldatagen_profiler.model.profile.DP_MECHANISMS`.
        parent_table: Parent table of a relationship statistic, else None.
        family: Statistic family, one of `FAMILIES`.
        rho: zCDP cost, `sensitivity ** 2 / (2 * sigma ** 2)` in exact arithmetic, rounded up.
        sensitivity: L2 sensitivity of the released counts for one privacy unit.
        sigma: Standard deviation of the noise added to each count.
        delta: Partition-selection failure probability (0 for releases over a fixed domain).
    """

    name: str
    table: str
    mechanism: str
    parent_table: str | None
    family: str
    rho: float
    sensitivity: float
    sigma: float
    delta: float = 0.0


@dataclass(frozen=True)
class Selection:
    """Noise scale and thresholds of one partition-selection release."""

    sigma: float
    threshold: float
    min_count: int


class Accountant:
    """Splits one run's zCDP budget across families and statistics, and records what each release spent.

    A family's budget is split once, by `split`, over the statistics it will release; each statistic is then
    released at most once through `gaussian` or `select`. Shares are fixed before any of a family's statistics is
    released, so the run never spends more than `rho`, and a share that is never released stays unspent.

    Args:
        epsilon: Target epsilon, greater than 0.
        delta: Target delta, in (0, 1).
        families: Families the run may release; budget weights are renormalised over them.
        selections: Number of partition-selection releases the run plans; they share `SELECTION_DELTA_SHARE * delta`.
        weights: Optional weight per family (default `DEFAULT_WEIGHTS`); families missing from it get weight 0.

    Raises:
        ValueError: If the inputs are out of range, a family is unknown, or no family has a positive weight.
    """

    def __init__(
        self,
        epsilon: float,
        delta: float,
        *,
        families: Collection[str],
        selections: int,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        unknown = sorted(set(families) - set(FAMILIES))
        if unknown:
            raise ValueError(f"unknown statistic families {unknown}")
        if selections < 0:
            raise ValueError("selections must be non-negative")
        chosen = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.epsilon = epsilon
        self.delta = delta
        self.delta_selection = delta * SELECTION_DELTA_SHARE if selections else 0.0
        self.delta_conversion = delta - self.delta_selection
        self.rho = rho_from_epsilon(epsilon, self.delta_conversion)
        self.weights = {family: float(chosen.get(family, 0.0)) for family in FAMILIES}
        active = {family: self.weights[family] for family in families if self.weights[family] > 0}
        total = sum(active.values())
        if total <= 0:
            raise ValueError("no statistic family has a positive budget weight")
        self.family_rho = {family: self.rho * weight / total for family, weight in active.items()}
        self._selection_delta = self.delta_selection / selections if selections else 0.0
        self._selections_left = selections
        self._shares: dict[str, tuple[str, float]] = {}
        self._split: set[str] = set()
        self.releases: list[Release] = []

    def funded(self, family: str) -> bool:
        """Returns whether a family has budget in this run (it is planned and its weight is positive)."""
        return family in self.family_rho

    def split(self, family: str, items: Sequence[tuple[str, float]]) -> None:
        """Divides a family's budget over named statistics in proportion to their weights.

        Raises:
            ValueError: If the family was already split, has no budget, a name repeats, or a weight is not positive.
        """
        if family in self._split:
            raise ValueError(f"family {family!r} was already split")
        self._split.add(family)
        if not items:
            return
        if not self.funded(family):
            raise ValueError(f"family {family!r} has no budget in this run")
        names = [name for name, _ in items]
        if len(set(names)) != len(names) or any(name in self._shares for name in names):
            raise ValueError(f"family {family!r} repeats a statistic name")
        if any(not weight > 0 for _, weight in items):
            raise ValueError("statistic weights must be positive")
        total = sum(weight for _, weight in items)
        for name, weight in items:
            self._shares[name] = (family, self.family_rho[family] * weight / total)

    def preview(self, name: str, sensitivity: float) -> float:
        """Returns the noise scale `gaussian` would give a statistic, without releasing it.

        The scale depends only on the budget split and the sensitivity, not on the data, so a caller may use it
        (with earlier DP outputs) to shape the statistic's domain before releasing it.
        """
        if name not in self._shares:
            raise ValueError(f"statistic {name!r} has no budget share or was already released")
        return gaussian_sigma(self._shares[name][1], sensitivity)

    def gaussian(
        self, name: str, sensitivity: float, *, table: str, mechanism: str, parent_table: str | None = None
    ) -> float:
        """Releases a statistic over a fixed domain and returns its noise scale."""
        family, share = self._take(name, mechanism)
        sigma = gaussian_sigma(share, sensitivity)
        self._record(
            Release(name, table, mechanism, parent_table, family, _cost(sensitivity, sigma), sensitivity, sigma)
        )
        return sigma

    def select(
        self, name: str, sensitivity: float, *, table: str, mechanism: str, max_keys: int, max_count: float
    ) -> Selection:
        """Releases a partition-selection statistic and returns its noise scale and thresholds.

        Keys with fewer than `ceil(sigma)` true rows are dropped before noise (see `selection_threshold`).

        Raises:
            ValueError: If the run planned no more selection releases.
        """
        if self._selections_left < 1:
            raise ValueError("no partition-selection release is left in this run's plan")
        family, share = self._take(name, mechanism)
        self._selections_left -= 1
        sigma = gaussian_sigma(share, sensitivity)
        min_count = ceil(sigma)
        threshold = selection_threshold(sigma, self._selection_delta, max_keys, max_count, min_count)
        cost = _cost(sensitivity, sigma)
        self._record(Release(name, table, mechanism, None, family, cost, sensitivity, sigma, self._selection_delta))
        return Selection(sigma=sigma, threshold=threshold, min_count=min_count)

    @property
    def rho_spent(self) -> float:
        """Diagnostic: zCDP budget the releases so far happened to spend (not a guarantee)."""
        return sum(release.rho for release in self.releases)

    @property
    def delta_spent(self) -> float:
        """Diagnostic: the conversion delta plus the selection delta spent so far (not a guarantee)."""
        return self.delta_conversion + sum(release.delta for release in self.releases)

    @property
    def epsilon_spent(self) -> float:
        """Diagnostic: epsilon of `rho_spent` at `delta_conversion` (the guarantee is `epsilon`)."""
        return epsilon_from_rho(self.rho_spent, self.delta_conversion)

    def _take(self, name: str, mechanism: str) -> tuple[str, float]:
        if name not in self._shares:
            raise ValueError(f"statistic {name!r} has no budget share or was already released")
        if DP_MECHANISMS[mechanism][0] != self._shares[name][0]:
            raise ValueError(f"mechanism {mechanism!r} does not belong to the family of {name!r}")
        return self._shares.pop(name)

    def _record(self, release: Release) -> None:
        if self.rho_spent + release.rho > self.rho * (1 + _TOLERANCE):
            raise AssertionError("zCDP budget exceeded")
        self.releases.append(release)
