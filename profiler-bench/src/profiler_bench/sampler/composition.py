"""Random-character free text from numeric composition histograms."""

from __future__ import annotations

import string
from functools import lru_cache
from itertools import product
from typing import cast

import numpy as np

from dbldatagen_profiler.model.profile import CompositionBin, TextComposition


_CLASSES = (string.ascii_lowercase, string.digits, string.punctuation)


def _draw(bins: list[CompositionBin], rng: np.random.Generator, *, maximum: float, integer: bool = False) -> float:
    weights = np.array([item.count for item in bins], dtype=float)
    item = bins[int(rng.choice(len(bins), p=weights / weights.sum()))]
    low, high = min(maximum, item.lower), min(maximum, item.upper)
    if integer:
        return float(rng.integers(int(low), max(int(low) + 1, int(np.ceil(high)))))
    return float(rng.uniform(low, max(low, high)))


def _allocate(weights: np.ndarray, count: int) -> np.ndarray:
    """Rounds an allocation to exactly count characters, preserving small class shares."""
    if weights.sum() <= 0:
        weights = np.ones(len(weights))
    raw = weights / weights.sum() * count
    result = np.floor(raw).astype(int)
    order = np.argsort(-(raw - result), kind="stable")
    result[order[: count - int(result.sum())]] += 1
    return cast("np.ndarray", result)


CompositionKey = tuple[tuple[tuple[float, float, int], ...], ...]


@lru_cache(maxsize=128)
def _joint_classes(key: CompositionKey) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits a small feasible contingency grid to the published class marginals.

    Conditioning independent draws on feasibility biases unequal populations. Iterative proportional
    fitting restores each marginal on the public interval grid without learning or publishing a joint table.
    """
    indices = np.array(list(product(*(range(len(bins)) for bins in key))), dtype=int)
    lower = np.array([[key[axis][index][0] for axis, index in enumerate(row)] for row in indices])
    upper = np.array([[key[axis][index][1] for axis, index in enumerate(row)] for row in indices])
    positive = (lower.sum(axis=1) <= 1 + 1e-12) & (upper.sum(axis=1) > 1 + 1e-12)
    empty = (upper <= 1e-9).all(axis=1)
    keep = positive | empty
    indices, lower, upper, positive = indices[keep], lower[keep], upper[keep], positive[keep]
    targets = [np.array([item[2] for item in bins], dtype=float) for bins in key]
    targets = [weights / weights.sum() for weights in targets]
    weights = np.ones(len(indices), dtype=float)
    for axis, target in enumerate(targets):
        weights *= target[indices[:, axis]]
    for _ in range(200):
        error = 0.0
        for axis, target in enumerate(targets):
            current = np.bincount(indices[:, axis], weights=weights, minlength=len(target))
            error = max(error, float(np.max(np.abs(current - target))))
            factor = np.divide(target, current, out=np.zeros_like(target), where=current > 0)
            weights *= factor[indices[:, axis]]
        if error < 1e-8:
            break
    # draw_text handles zero-length values before drawing character shares.
    weights = weights[positive]
    if not len(weights) or weights.sum() <= 0:
        raise ValueError("composition has no feasible non-empty character-class mixture")
    return lower[positive], upper[positive], weights / weights.sum()


def _class_shares(composition: TextComposition, rng: np.random.Generator) -> np.ndarray:
    key: CompositionKey = tuple(
        tuple((float(item.lower), float(item.upper), int(item.count)) for item in getattr(composition, name))
        for name in ("letters", "digits", "punctuation", "whitespace")
    )
    lower, upper, weights = _joint_classes(key)
    index = int(rng.choice(len(weights), p=weights))
    low, high = lower[index], upper[index]
    values = rng.uniform(low, high)
    projected = np.clip(values / max(float(values.sum()), 1e-12), low, high)
    gap = 1 - float(projected.sum())
    capacity = high - projected if gap > 0 else projected - low
    if capacity.sum() > 0:
        projected += gap * capacity / capacity.sum()
    return cast("np.ndarray", projected)


def _uppercase_share(composition: TextComposition, letter_share: float, rng: np.random.Generator) -> float:
    """Couples uppercase and letter ranks so digit-only populations cannot consume uppercase mass."""
    if composition.uppercase[-1].upper <= 1e-9:
        return _draw(composition.uppercase, rng, maximum=1)
    if [(b.lower, b.upper, b.count) for b in composition.uppercase] == [
        (b.lower, b.upper, b.count) for b in composition.letters
    ]:
        return letter_share
    total = sum(item.count for item in composition.letters)
    before = 0
    rank = float(rng.random())
    for item in composition.letters:
        if letter_share <= item.upper:
            rank = (before + rank * item.count) / total
            break
        before += item.count
    target = rank * sum(item.count for item in composition.uppercase)
    for item in composition.uppercase:
        if target < item.count:
            return float(rng.uniform(item.lower, item.upper))
        target -= item.count
    return float(composition.uppercase[-1].upper)


def draw_text(composition: TextComposition, rng: np.random.Generator, *, max_length: int | None = None) -> str:
    """Draws marginal class shares and token counts, reconciling them to the sampled total length.

    Independently published marginals need not be jointly feasible. Total length and class counts take
    precedence; token counts are bounded by whitespace, and token lengths are rescaled to the remaining mass.
    All non-whitespace characters are sampled from fixed public ASCII classes.
    """
    length = int(
        _draw(
            composition.value_length,
            rng,
            maximum=(max_length + 1) if max_length is not None else 2147483647,
            integer=True,
        )
    )
    if length <= 0:
        return ""
    shares = _class_shares(composition, rng)
    counts = _allocate(shares, length)
    spaces = int(counts[-1])
    nonspace = length - spaces
    if nonspace == 0:
        return " " * length
    uppercase = min(int(counts[0]), round(_uppercase_share(composition, float(shares[0]), rng) * length))
    characters = []
    for alphabet, count in zip(_CLASSES, counts[:3], strict=True):
        characters.extend(rng.choice(list(alphabet), int(count)).tolist())
    # The first class consists of letters, so uppercase can never affect digits or punctuation.
    characters[:uppercase] = [character.upper() for character in characters[:uppercase]]
    rng.shuffle(characters)
    words = max(
        1, min(nonspace, spaces + 1, int(_draw(composition.words_per_value, rng, maximum=nonspace + 1, integer=True)))
    )
    if composition.word_length:
        weights = np.array(
            [_draw(composition.word_length, rng, maximum=nonspace + 1, integer=True) for _ in range(words)]
        )
    else:
        weights = np.ones(words)
    lengths = 1 + _allocate(weights, nonspace - words)
    separators = np.zeros(words + 1, dtype=int)
    if words > 1:
        separators[1:words] = 1
    for index in rng.integers(0, words + 1, spaces - words + 1):
        separators[index] += 1
    result = [" " * int(separators[0])]
    offset = 0
    for index, size in enumerate(lengths):
        end = offset + int(size)
        result.extend(["".join(characters[offset:end]), " " * int(separators[index + 1])])
        offset = end
    return "".join(result)
