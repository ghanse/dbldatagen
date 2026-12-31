"""Differential-privacy building blocks for the profiler's dp mode: zCDP accounting and keyed discrete Gaussian noise.

Nothing here depends on Spark; the Spark engine's dp path is `dbldatagen_profiler.engines.spark.dp`.
"""

from dbldatagen_profiler.dp.accounting import (
    DEFAULT_WEIGHTS,
    FAMILIES,
    MIN_SIGMA,
    SELECTION_DELTA_SHARE,
    Accountant,
    Release,
    Selection,
    epsilon_from_rho,
    gaussian_sigma,
    rho_from_epsilon,
    selection_threshold,
)
from dbldatagen_profiler.dp.noise import KEY_BYTES, NoiseSource


__all__ = [
    "DEFAULT_WEIGHTS",
    "FAMILIES",
    "KEY_BYTES",
    "MIN_SIGMA",
    "SELECTION_DELTA_SHARE",
    "Accountant",
    "NoiseSource",
    "Release",
    "Selection",
    "epsilon_from_rho",
    "gaussian_sigma",
    "rho_from_epsilon",
    "selection_threshold",
]
