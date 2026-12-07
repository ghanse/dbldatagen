"""Generates string values from a column's published pattern mixture and length distribution."""

from __future__ import annotations

import math
import re
import sre_parse
import string
from dataclasses import dataclass

import numpy as np

from dbldatagen_profiler.model import LengthStats, Pattern, StringStats

from .regex import UnsupportedRegex, class_runs, generate_regex, iter_matches, pattern_alphabet


CANDIDATES = 32
ENUMERATION_LIMIT = 1_000_000
DEFAULT_MAX_LENGTH = 12
_TILT_STEPS = 60
_TILT_BOUND = 60.0


@dataclass(frozen=True)
class _Component:
    regex: str | None
    weight: float
    lengths: np.ndarray
    probabilities: np.ndarray


@dataclass(frozen=True)
class StringMixture:
    """Pattern components plus a residual component for the share no published pattern covers.

    Attributes:
        components: Patterns first, then the residual (regex None) when it has positive weight.
        residual_regex: Class runs of the largest pattern (see `class_runs`) the residual draws from, when it has any.
        alphabet: Characters the residual draws from otherwise: the character classes of the published patterns.
        min_length: Shortest published length; draws below it are avoided.
        max_length: Longest published length; `first_unused` enumerates values up to it.
        unsupported: Published patterns the generator cannot draw; their share moves to the residual.
    """

    components: tuple[_Component, ...]
    residual_regex: str | None
    alphabet: str
    min_length: int
    max_length: int
    unsupported: tuple[str, ...]

    @property
    def residual(self) -> float:
        """Returns the weight of the residual component."""
        return sum(component.weight for component in self.components if component.regex is None)

    def draw(self, rng: np.random.Generator) -> str:
        """Returns one value: picks a component by weight, a target length from it, then a value of that length."""
        weights = np.asarray([component.weight for component in self.components])
        component = self.components[int(rng.choice(len(self.components), p=weights / weights.sum()))]
        target = int(component.lengths[int(rng.choice(len(component.lengths), p=component.probabilities))])
        regex = component.regex if component.regex is not None else self.residual_regex
        if regex is not None:
            try:
                return _closest(regex, target, self.min_length, rng)
            except UnsupportedRegex:
                pass
        return "".join(rng.choice(list(self.alphabet), max(target, 1)))

    def first_unused(self, taken: set[str]) -> str | None:
        """Returns the first value of the patterns, then the residual's class runs, that is not in `taken`.

        The residual's runs count only when the residual has weight. Only values of `min_length` to `max_length`
        characters are enumerated, and only those count toward the bound.

        Enumerates in a fixed order and gives up after `ENUMERATION_LIMIT` candidates; None means no unused value was
        found within that bound.
        """
        regexes = [component.regex for component in self.components if component.regex is not None]
        if self.residual_regex is not None and self.residual > 0:
            regexes.append(self.residual_regex)
        scanned = 0
        for regex in regexes:
            for value in iter_matches(regex, self.min_length, self.max_length):
                if value not in taken:
                    return value
                scanned += 1
                if scanned >= ENUMERATION_LIMIT:
                    return None
        return None


def string_mixture(stats: StringStats, top_share: float) -> StringMixture:
    """Builds the mixture for the values of a column that its top values do not cover.

    Pattern coverage is a share of all non-null values, so within the remainder pattern `i` has weight
    `coverage_i / (1 - top_share)`. The residual's length mean (and variance, when published) is what the overall
    length moments leave after the patterns' own length distributions are taken out.
    """
    remainder = max(1.0 - top_share, 1e-12)
    length = stats.length
    low, high = _bounds(length)
    supported: list[Pattern] = []
    unsupported: list[Pattern] = []
    for pattern in stats.patterns or []:
        (supported if _supported(pattern.regex, high) else unsupported).append(pattern)
    weights = [pattern.coverage / remainder for pattern in supported]
    total = sum(weights)
    if total > 1.0:
        weights = [weight / total for weight in weights]
    residual = max(0.0, 1.0 - sum(weights))
    overall = _length_pmf(low, high, length.mean if length else None, length.stddev if length else None)
    components = []
    for pattern, weight in zip(supported, weights, strict=True):
        components.append(_Component(pattern.regex, weight, *_restrict(overall, _width(pattern.regex))))
    if residual > 1e-9 or not components:
        components.append(_Component(None, max(residual, 1e-9), *_residual_pmf(length, low, high, components)))
    alphabet = "".join(sorted({char for pattern in supported for char in pattern_alphabet(pattern.regex)}))
    largest = max(supported, key=lambda pattern: pattern.coverage, default=None)
    runs = class_runs(largest.regex) if largest is not None else None
    return StringMixture(
        components=tuple(components),
        residual_regex=runs if runs is not None and _supported(runs, high) else None,
        alphabet=alphabet or string.ascii_lowercase,
        min_length=low,
        max_length=max(high, 1),
        unsupported=tuple(pattern.regex for pattern in unsupported),
    )


def _supported(regex: str, max_length: int) -> bool:
    try:
        generate_regex(regex, np.random.default_rng(0), max_length=max(max_length, _width(regex)[0], 1), stretch=True)
    except (UnsupportedRegex, re.error):
        return False
    return True


def _width(regex: str) -> tuple[int, int]:
    low, high = sre_parse.parse(regex).getwidth()
    return int(low), int(min(high, sre_parse.MAXREPEAT))


def _bounds(length: LengthStats | None) -> tuple[int, int]:
    if length is None:
        return 0, DEFAULT_MAX_LENGTH
    low = length.min if length.min is not None else 0
    high = length.max if length.max is not None else max(low, round((length.mean or DEFAULT_MAX_LENGTH) * 2))
    return int(low), int(max(low, high))


def _length_pmf(low: int, high: int, mean: float | None, stddev: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Returns lengths `low..high` and their probabilities.

    With a standard deviation: a normal rounded and clipped to the range. With only a mean: the maximum-entropy
    distribution on the range with that mean. Otherwise uniform.
    """
    lengths = np.arange(low, high + 1)
    if high == low:
        return lengths, np.ones(1)
    if mean is not None and stddev is not None:
        if stddev <= 0:
            return _point(lengths, mean)
        cdf = np.asarray([0.5 * (1 + math.erf((value + 0.5 - mean) / (stddev * math.sqrt(2)))) for value in lengths])
        cdf[-1] = 1.0
        probabilities = np.diff(np.concatenate([[0.0], cdf]))
        return lengths, _normalized(probabilities, lengths, mean)
    if mean is not None:
        return lengths, _tilted(lengths, mean)
    return lengths, np.full(len(lengths), 1 / len(lengths))


def _tilted(lengths: np.ndarray, mean: float) -> np.ndarray:
    if mean <= lengths[0]:
        return _point(lengths, lengths[0])[1]
    if mean >= lengths[-1]:
        return _point(lengths, lengths[-1])[1]
    scaled = (lengths - lengths[0]) / (lengths[-1] - lengths[0])

    def at(slope: float) -> np.ndarray:
        weights = np.exp(slope * scaled - max(slope * scaled[0], slope * scaled[-1]))
        return np.asarray(weights / weights.sum())

    lower, upper = -_TILT_BOUND, _TILT_BOUND
    for _ in range(_TILT_STEPS):
        middle = (lower + upper) / 2
        lower, upper = (middle, upper) if float(at(middle) @ lengths) < mean else (lower, middle)
    return at((lower + upper) / 2)


def _point(lengths: np.ndarray, value: float) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.zeros(len(lengths))
    probabilities[int(np.clip(round(value) - lengths[0], 0, len(lengths) - 1))] = 1.0
    return lengths, probabilities


def _normalized(probabilities: np.ndarray, lengths: np.ndarray, mean: float) -> np.ndarray:
    total = probabilities.sum()
    return np.asarray(probabilities / total) if total > 0 else _point(lengths, mean)[1]


def _restrict(pmf: tuple[np.ndarray, np.ndarray], width: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    lengths, probabilities = pmf
    inside = (lengths >= width[0]) & (lengths <= width[1])
    if probabilities[inside].sum() > 0:
        return lengths[inside], probabilities[inside] / probabilities[inside].sum()
    return np.asarray([min(max(width[0], int(lengths[0])), width[1])]), np.ones(1)


def _residual_pmf(
    length: LengthStats | None, low: int, high: int, components: list[_Component]
) -> tuple[np.ndarray, np.ndarray]:
    if length is None or length.mean is None:
        return _length_pmf(low, high, None, None)
    residual = max(1e-9, 1.0 - sum(component.weight for component in components))
    first = sum(component.weight * float(component.probabilities @ component.lengths) for component in components)
    mean = float(np.clip((length.mean - first) / residual, low, high))
    stddev = None
    if length.stddev is not None:
        second = sum(
            component.weight * float(component.probabilities @ component.lengths**2) for component in components
        )
        variance = (length.stddev**2 + length.mean**2 - second) / residual - mean**2
        stddev = math.sqrt(max(variance, 0.0))
    return _length_pmf(low, high, mean, stddev)


def _closest(regex: str, target: int, low: int, rng: np.random.Generator) -> str:
    """Returns the first of up to `CANDIDATES` draws with the target length, else the closest one of at least `low`."""
    best = ""
    for _ in range(CANDIDATES):
        value = generate_regex(regex, rng, max_length=max(target, 1), stretch=True)
        if not best or (len(value) < low, abs(len(value) - target)) < (len(best) < low, abs(len(best) - target)):
            best = value
        if len(best) == target:
            break
    return best
