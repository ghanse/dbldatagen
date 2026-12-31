"""Discrete Gaussian noise drawn from a secret key.

Every noise draw comes from a keyed stream: HMAC-SHA256 of the key, a label naming the draw, and a block counter.
The key is `os.urandom(32)` by default; a caller may pass its own key to reproduce a profile of the same data, and
the key is never written to the profile. A key must not be reused across different datasets: the same key draws the
same noise, and comparing two profiles with shared noise cancels it. Seeds derived from public data are never used, so an observer who knows the data and the
code still cannot predict the noise.

Noise is exact discrete Gaussian, sampled with the rejection sampler of Canonne, Kamath and Steinke 2020
("The Discrete Gaussian for Differential Privacy", Section 5): discrete Laplace proposals accepted with
`Bernoulli(exp(-gamma))` trials, all in exact rational arithmetic, so floating-point rounding cannot leak the data.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from fractions import Fraction
from math import floor, isqrt


KEY_BYTES = 32


class KeyedRandom:
    """Deterministic random bits from `HMAC-SHA256(key, label || counter)`."""

    def __init__(self, key: bytes, label: str) -> None:
        self._key = key
        self._prefix = label.encode() + b"\x00"
        self._counter = 0
        self._bits = 0
        self._available = 0

    def getrandbits(self, k: int) -> int:
        """Returns `k` fresh bits from the keyed stream."""
        if k < 0:
            raise ValueError("number of bits must be non-negative")
        while self._available < k:
            block = hmac.new(self._key, self._prefix + self._counter.to_bytes(8, "big"), hashlib.sha256).digest()
            self._counter += 1
            self._bits = (self._bits << 256) | int.from_bytes(block, "big")
            self._available += 256
        self._available -= k
        value = self._bits >> self._available
        self._bits &= (1 << self._available) - 1
        return value

    def randbelow(self, n: int) -> int:
        """Returns a uniform integer in [0, n) by rejection sampling."""
        if n < 1:
            raise ValueError("randbelow requires n >= 1")
        bits = n.bit_length()
        while True:
            value = self.getrandbits(bits)
            if value < n:
                return value


class NoiseSource:
    """Keyed discrete Gaussian noise, one stream per label.

    Args:
        key: Optional secret key of at least `KEY_BYTES` bytes (default `os.urandom(KEY_BYTES)`).

    Raises:
        ValueError: If the key is shorter than `KEY_BYTES` bytes.
    """

    def __init__(self, key: bytes | None = None) -> None:
        if key is not None and len(key) < KEY_BYTES:
            raise ValueError(f"the differential-privacy noise key must have at least {KEY_BYTES} bytes")
        self._key = bytes(key) if key is not None else os.urandom(KEY_BYTES)
        self._labels: set[str] = set()

    def __repr__(self) -> str:
        return "NoiseSource(key=<secret>)"

    def gaussian(self, label: str, sigma: float, size: int) -> list[int]:
        """Returns `size` independent discrete Gaussian draws with scale `sigma` from the stream named `label`.

        Raises:
            ValueError: If `label` was already used; reusing a stream would correlate two releases' noise.
        """
        if label in self._labels:
            raise ValueError(f"noise stream {label!r} was already used")
        self._labels.add(label)
        rng = KeyedRandom(self._key, label)
        sigma2 = _sigma2(sigma)
        return [discrete_gaussian(rng, sigma2) for _ in range(size)]

    def keyed(self, label: str, sigma: float, keys: list[str]) -> dict[str, int]:
        """Returns one discrete Gaussian draw per key, each from its own stream, so the draws do not depend on order.

        Raises:
            ValueError: If `label` was already used.
        """
        if label in self._labels:
            raise ValueError(f"noise stream {label!r} was already used")
        self._labels.add(label)
        sigma2 = _sigma2(sigma)
        return {key: discrete_gaussian(KeyedRandom(self._key, f"{label}\x00{key}"), sigma2) for key in keys}


def _sigma2(sigma: float) -> Fraction:
    """Returns the exact rational variance `Fraction.from_float(sigma) ** 2` that the sampler uses.

    The accountant charges `rho` for this same variance (see `dbldatagen_profiler.dp.accounting._cost`).
    """
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    return Fraction.from_float(sigma) ** 2


def discrete_gaussian(rng: KeyedRandom, sigma2: Fraction) -> int:
    """Returns one exact draw from the discrete Gaussian with variance parameter `sigma2` (CKS20, Algorithm 3)."""
    t = isqrt(floor(sigma2)) + 1
    while True:
        y = _discrete_laplace(rng, t)
        gamma = (abs(y) - sigma2 / t) ** 2 / (2 * sigma2)
        if _bernoulli_exp(rng, gamma):
            return y


def _discrete_laplace(rng: KeyedRandom, t: int) -> int:
    """Returns one draw with probability proportional to `exp(-|x| / t)` (CKS20, Algorithm 2)."""
    while True:
        u = rng.randbelow(t)
        if not _bernoulli_exp(rng, Fraction(u, t)):
            continue
        v = 0
        while _bernoulli_exp(rng, Fraction(1)):
            v += 1
        x = u + t * v
        negative = rng.getrandbits(1) == 1
        if negative and x == 0:
            continue
        return -x if negative else x


def _bernoulli_exp(rng: KeyedRandom, gamma: Fraction) -> bool:
    """Returns True with probability `exp(-gamma)` for rational `gamma >= 0` (CKS20, Algorithm 1)."""
    while gamma > 1:
        if not _bernoulli_exp_unit(rng, Fraction(1)):
            return False
        gamma -= 1
    return _bernoulli_exp_unit(rng, gamma)


def _bernoulli_exp_unit(rng: KeyedRandom, gamma: Fraction) -> bool:
    k = 1
    while rng.randbelow(gamma.denominator * k) < gamma.numerator:
        k += 1
    return k % 2 == 1
