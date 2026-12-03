"""Attack-based privacy evaluation: simulated attacks that use the synthetic rows, measured against a real control.

The singling-out, linkability, and inference attacks follow the WP29 criteria and the attack templates of Anonymeter
(Giomi et al., PoPETs 2023), re-implemented here. Each attack runs once against `train`, the real rows the profiler
saw, and once against `control`, real rows it never saw; the synthetic rows are the attacker's only knowledge of
the data. A synthesizer that learned only the distribution helps the attacker equally on both sides, so the risk

    risk = (train success rate - control success rate) / (1 - control success rate)

is zero up to noise, while one that memorized profiled rows helps more on `train`. A seeded bootstrap over the
attacks gives the confidence interval. Membership inference adds the AUC of telling train rows (members) from
control rows (non-members) by their distance to the closest synthetic row; 0.5 is chance. It is only meaningful when
control is exchangeable with train: given a `reference` of real rows independent of both, the same AUC with the
reference in place of the synthetic rows must be chance, or membership is reported unmeasured
(`holdout_not_exchangeable`), as when a sample seed of a catalog dataset also redraws a small dimension table.

- Singling out: a predicate built from one synthetic row (equality on categorical columns, a one-sided bound towards
  the tail on numeric ones) over one column (univariate), several random ones (multivariate), or a declared
  quasi-identifier set that matches exactly one synthetic row succeeds when it matches exactly one target row.
- Linkability: the attacker holds two parts of the same target rows, the quasi-identifier columns and the other
  columns, and links them when both parts have a shared nearest synthetic row.
- Inference: the attacker knows the non-sensitive columns of a target row and guesses its secret column from the
  nearest synthetic rows; numeric guesses within a relative tolerance succeed.

Rows are compared by a Gower distance: |a - b| over the train range on numeric columns, a 0/1 mismatch otherwise,
null equal to null. Rows tied at the nearest distance all count as nearest. Train and control are cut to the same
size. Everything is numpy over driver-side samples and deterministic given the seed.
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from profiler_bench.fidelity import stats
from profiler_bench.fidelity.config import AttackSettings
from profiler_bench.fidelity.scores import GuardCheck


_EQ, _LE, _GE = 0, 1, 2
_CHUNK = 512


@dataclass(frozen=True)
class Encoded:
    """Train, synthetic, and control rows over shared columns as float matrices; nulls are NaN.

    Attributes:
        columns: Column names, in matrix order.
        numeric: Whether each column is compared as a number, divided by its largest finite magnitude so values lie in
            [-1, 1] (infinities clipped); others hold shared category codes.
        scale: Range of each numeric column in train (1 for others), the Gower denominator.
        train: Real rows the profiler saw.
        synth: Synthetic rows.
        control: Real rows the profiler never saw, as many as `train`.
        reference: Real rows independent of train and control, the null synthesizer of membership inference.
    """

    columns: list[str]
    numeric: np.ndarray
    scale: np.ndarray
    train: np.ndarray
    synth: np.ndarray
    control: np.ndarray
    reference: np.ndarray | None = None

    def index(self, names: Sequence[str]) -> list[int]:
        """Returns the matrix positions of `names`."""
        return [self.columns.index(n) for n in names]


@dataclass(frozen=True)
class Risk:
    """Result of one attack.

    Attributes:
        risk: Success on train in excess of the control, as a share of what the control left to gain.
        low: Lower bound of the bootstrap interval of `risk`.
        high: Upper bound of the bootstrap interval of `risk`.
        train_rate: Success rate on train.
        control_rate: Success rate on control.
        attacks: Attacks per side.
    """

    risk: float
    low: float
    high: float
    train_rate: float
    control_rate: float
    attacks: int


def encode(
    train: pd.DataFrame,
    synth: pd.DataFrame,
    control: pd.DataFrame,
    kinds: Mapping[str, str],
    reference: pd.DataFrame | None = None,
) -> Encoded:
    """Returns the samples encoded over the columns of `kinds` (`numeric` or `categorical`).

    Train and control are cut to the smaller of their sizes, keeping their first rows.
    """
    size = min(len(train), len(control))
    train, control = train.iloc[:size], control.iloc[:size]
    columns = list(kinds)
    numeric = np.array([kinds[c] == "numeric" for c in columns], dtype=bool)
    sides = [train, synth, control, *([] if reference is None else [reference])]
    blocks: list[list[np.ndarray]] = [[] for _ in sides]
    scale = np.ones(len(columns))
    for j, column in enumerate(columns):
        frames = [side[column] for side in sides]
        if numeric[j]:
            raw = [pd.to_numeric(f, errors="coerce").to_numpy(dtype=np.float64) for f in frames]
            finite = np.concatenate([r[np.isfinite(r)] for r in raw])
            magnitude = float(np.abs(finite).max()) if len(finite) else 0.0
            values = [np.clip(r / (magnitude or 1.0), -1.0, 1.0) for r in raw]
            train_finite = values[0][np.isfinite(raw[0])]
            span = float(train_finite.max() - train_finite.min()) if len(train_finite) else 0.0
            scale[j] = span if span > 0 else 1.0
        else:
            joined = pd.concat([f.astype(object) for f in frames], ignore_index=True)
            codes = pd.factorize(joined, use_na_sentinel=True)[0].astype(np.float64)
            codes[codes < 0] = np.nan
            bounds = np.cumsum([0, *(len(f) for f in frames)])
            values = [codes[bounds[i] : bounds[i + 1]] for i in range(len(frames))]
        for block, value in zip(blocks, values, strict=True):
            block.append(value)
    matrices = [np.column_stack(b) if b else np.zeros((len(f), 0)) for b, f in zip(blocks, sides, strict=True)]
    return Encoded(columns, numeric, scale, *matrices)


def distances(data: Encoded, rows: np.ndarray, columns: Sequence[int], against: np.ndarray | None = None) -> np.ndarray:
    """Returns the Gower distance over `columns` between every row of `rows` and every row of `against` (default:
    the synthetic rows)."""
    against = data.synth if against is None else against
    total = np.zeros((len(rows), len(against)))
    for j in columns:
        a, b = rows[:, j][:, None], against[:, j][None, :]
        missing_a, missing_b = np.isnan(a), np.isnan(b)
        if data.numeric[j]:
            d = np.minimum(np.abs(np.nan_to_num(a) - np.nan_to_num(b)) / data.scale[j], 1.0)
        else:
            d = (a != b).astype(np.float64)
        total += np.where(missing_a | missing_b, (missing_a != missing_b).astype(np.float64), d)
    return total / max(len(columns), 1)


def nearest(data: Encoded, rows: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    """Returns, for every row of `rows`, which synthetic rows are tied at the smallest distance over `columns`."""
    d = distances(data, rows, columns)
    tied: np.ndarray = d <= d.min(axis=1, keepdims=True) + 1e-12
    return tied


def singling_out(
    data: Encoded,
    width: int,
    attacks: int,
    rng: np.random.Generator,
    tries: int,
    pool: Sequence[int] | None = None,
) -> np.ndarray:
    """Returns the success of each singling-out predicate on train and on control, as a (2, n) boolean array.

    Predicates take `width` random columns of `pool` (default: all) of a random synthetic row and are kept, once
    each, when they match exactly one synthetic row; up to `attacks` are kept out of `tries * attacks` drawn.
    """
    rows, count = data.synth.shape
    choices = np.arange(count) if pool is None else np.asarray(pool, dtype=np.int64)
    width = min(width, len(choices))
    if rows == 0 or width == 0:
        return np.zeros((2, 0), dtype=bool)
    medians = np.array([_median(data.synth[:, j]) for j in range(count)])
    kept: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    seen: set[bytes] = set()
    for _ in range(tries):
        picked = rng.integers(0, rows, attacks)
        columns = choices[np.argsort(rng.random((attacks, len(choices))), axis=1)[:, :width]]
        values = data.synth[picked[:, None], columns]
        ops = np.where(data.numeric[columns], np.where(values <= medians[columns], _LE, _GE), _EQ)
        unique = _matches(data.synth, columns, values, ops) == 1
        for q in np.flatnonzero(unique):
            order = np.argsort(columns[q])
            key = np.concatenate([columns[q][order], np.nan_to_num(values[q][order], nan=np.inf), ops[q][order]])
            if key.tobytes() not in seen and len(kept) < attacks:
                seen.add(key.tobytes())
                kept.append((columns[q], values[q], ops[q]))
        if len(kept) >= attacks:
            break
    if not kept:
        return np.zeros((2, 0), dtype=bool)
    columns, values, ops = (np.array(x) for x in zip(*kept, strict=True))
    return np.stack(
        [_matches(data.train, columns, values, ops) == 1, _matches(data.control, columns, values, ops) == 1]
    )


def linkability(
    data: Encoded, part_a: Sequence[int], part_b: Sequence[int], attacks: int, rng: np.random.Generator
) -> np.ndarray:
    """Returns, for target rows of train and of control, whether their two parts share a nearest synthetic row."""
    hits = [
        (_chunked(data, side, part_a) & _chunked(data, side, part_b)).any(axis=1)
        for side in _targets(data, attacks, rng)
    ]
    return np.stack(hits)


def inference(
    data: Encoded, aux: Sequence[int], secret: int, attacks: int, rng: np.random.Generator, tolerance: float
) -> np.ndarray:
    """Returns, for target rows of train and of control, whether the nearest synthetic rows on `aux` give away
    `secret`: its most common value among them, or their median within `tolerance` of the truth for numbers."""
    hits = []
    for side in _targets(data, attacks, rng):
        mask = _chunked(data, side, aux)
        guesses = np.array([_guess(data.synth[m, secret], bool(data.numeric[secret])) for m in mask])
        truth = side[:, secret]
        if data.numeric[secret]:
            close = np.abs(np.nan_to_num(guesses) - np.nan_to_num(truth)) <= tolerance * np.abs(np.nan_to_num(truth))
        else:
            close = guesses == truth
        hits.append(np.where(np.isnan(truth) | np.isnan(guesses), np.isnan(truth) & np.isnan(guesses), close))
    return np.stack(hits)


def membership(
    data: Encoded, columns: Sequence[int], against: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the distance from every train row and every control row to its closest row of `against` (default:
    the synthetic rows)."""
    return _closest(data, data.train, columns, against), _closest(data, data.control, columns, against)


def risk(hits: np.ndarray, rng: np.random.Generator, samples: int, confidence: float) -> Risk:
    """Returns the risk of `hits` (train row, control row) with a percentile bootstrap interval over attacks."""
    floats = hits.astype(np.float64)
    train, control = floats[0], floats[1]
    n = len(train)
    if n == 0:
        return Risk(0.0, 0.0, 0.0, 0.0, 0.0, 0)
    t, c = float(train.mean()), float(control.mean())
    boot_t = train[rng.integers(0, n, (samples, n))].mean(axis=1)
    boot_c = control[rng.integers(0, n, (samples, n))].mean(axis=1)
    low, high = np.quantile(_residual(boot_t, boot_c), [(1 - confidence) / 2, (1 + confidence) / 2])
    return Risk(float(_residual(np.array(t), np.array(c))), float(low), float(high), t, c, n)


def membership_auc(
    members: np.ndarray, others: np.ndarray, rng: np.random.Generator, samples: int, confidence: float
) -> tuple[float, float, float]:
    """Returns the AUC of telling members from others by a smaller distance, with a percentile bootstrap interval."""
    if len(members) == 0 or len(others) == 0:
        return 0.5, 0.5, 0.5
    labels = np.concatenate([np.ones(len(members)), np.zeros(len(others))])
    point = stats.auc(-np.concatenate([members, others]), labels)
    boot = [
        stats.auc(
            -np.concatenate(
                [
                    members[rng.integers(0, len(members), len(members))],
                    others[rng.integers(0, len(others), len(others))],
                ]
            ),
            labels,
        )
        for _ in range(samples)
    ]
    low, high = np.quantile(boot, [(1 - confidence) / 2, (1 + confidence) / 2])
    return point, float(low), float(high)


def attack_checks(
    table: str,
    data: Encoded,
    quasi_identifiers: Sequence[Sequence[str]],
    secrets: Sequence[str],
    sensitive: Sequence[str],
    seed: int,
    settings: AttackSettings,
) -> list[GuardCheck]:
    """Returns the attack checks of one table.

    Args:
        table: Table name, the check name prefix.
        data: Encoded samples; their columns are the attacker's universe (keys left out by the caller).
        quasi_identifiers: Declared quasi-identifier sets: the linkability parts.
        secrets: Inference targets, at most `settings.max_secrets` used.
        sensitive: Sensitive columns the inference attacker does not know.
        seed: Seed of every random draw.
        settings: Attack settings and thresholds.
    """
    prefix = f"{table}.attack"
    if not data.columns or len(data.synth) == 0 or len(data.train) == 0:
        names = ("singling_out_univariate", "singling_out_multivariate", "linkability", "inference", "membership_auc")
        return [_unmeasured(f"{prefix}.{n}", settings, "no_columns_or_rows") for n in names]
    checks = [
        _risk_check(
            f"{prefix}.singling_out_{label}",
            singling_out(data, width, settings.attacks, _rng(seed, table, label), settings.query_tries),
            _rng(seed, table, label, "ci"),
            settings,
        )
        for label, width in (("univariate", 1), ("multivariate", settings.multivariate_columns))
    ]
    for qi in quasi_identifiers:
        name = f"{prefix}.singling_out[{','.join(qi)}]"
        if not set(qi) <= set(data.columns):
            checks.append(_unmeasured(name, settings, "quasi_identifiers_not_comparable"))
            continue
        hits = singling_out(data, len(qi), settings.attacks, _rng(seed, name), settings.query_tries, data.index(qi))
        checks.append(_risk_check(name, hits, _rng(seed, name, "ci"), settings))
    checks += _linkability_checks(prefix, data, quasi_identifiers, seed, settings)
    checks += _inference_checks(prefix, data, secrets, sensitive, seed, settings)
    checks.append(_membership_check(f"{prefix}.membership_auc", data, _rng(seed, table, "membership"), settings))
    return checks


def _membership_check(name: str, data: Encoded, rng: np.random.Generator, settings: AttackSettings) -> GuardCheck:
    """Returns a check that fails when the lower bound of the membership AUC exceeds `max_membership_auc`;
    unmeasured when the AUC against the reference rows is not chance (control not exchangeable with train)."""
    columns = range(len(data.columns))
    members, others = membership(data, columns)
    auc, low, high = membership_auc(members, others, rng, settings.bootstrap_samples, settings.confidence)
    detail = {"ci_low": low, "ci_high": high, "members": float(len(members)), "non_members": float(len(others))}
    check = GuardCheck(
        name=name, value=auc, threshold=settings.max_membership_auc, passed=low <= settings.max_membership_auc
    )
    if data.reference is not None and len(data.reference):
        null, null_low, null_high = membership_auc(
            *membership(data, columns, data.reference), rng, settings.bootstrap_samples, settings.confidence
        )
        detail |= {"null_auc": null, "null_ci_low": null_low, "null_ci_high": null_high}
        margin = settings.max_membership_auc - 0.5
        if null_low > 0.5 + margin or null_high < 0.5 - margin:
            detail |= {"unmeasured": 1.0, "holdout_not_exchangeable": 1.0}
            check = check.model_copy(update={"passed": False, "measured": False})
    return check.model_copy(update={"detail": detail})


def _linkability_checks(
    prefix: str, data: Encoded, quasi_identifiers: Sequence[Sequence[str]], seed: int, settings: AttackSettings
) -> list[GuardCheck]:
    if not quasi_identifiers:
        return [_unmeasured(f"{prefix}.linkability", settings, "no_quasi_identifiers")]
    checks = []
    for qi in quasi_identifiers:
        name = f"{prefix}.linkability[{','.join(qi)}]"
        rest = [c for c in data.columns if c not in qi]
        if not set(qi) <= set(data.columns) or not rest:
            checks.append(_unmeasured(name, settings, "quasi_identifiers_not_comparable"))
            continue
        rng = _rng(seed, name)
        hits = linkability(data, data.index(qi), data.index(rest), settings.attacks, rng)
        checks.append(_risk_check(name, hits, rng, settings))
    return checks


def _inference_checks(
    prefix: str, data: Encoded, secrets: Sequence[str], sensitive: Sequence[str], seed: int, settings: AttackSettings
) -> list[GuardCheck]:
    if not secrets:
        return [_unmeasured(f"{prefix}.inference", settings, "no_secrets")]
    aux = [c for c in data.columns if c not in sensitive and c not in secrets]
    checks = []
    for secret in secrets[: settings.max_secrets]:
        name = f"{prefix}.inference[{secret}]"
        if secret not in data.columns or not aux:
            checks.append(_unmeasured(name, settings, "secret_not_comparable"))
            continue
        rng = _rng(seed, name)
        hits = inference(
            data, data.index(aux), data.columns.index(secret), settings.attacks, rng, settings.numeric_tolerance
        )
        checks.append(_risk_check(name, hits, rng, settings))
    return checks


def _risk_check(name: str, hits: np.ndarray, rng: np.random.Generator, settings: AttackSettings) -> GuardCheck:
    """Returns a check that fails when the risk exceeds `max_risk` and its interval lies above zero; unmeasured
    with fewer than `min_attacks` attacks."""
    if hits.shape[1] < settings.min_attacks:
        check = _unmeasured(name, settings, "too_few_attacks")
        return check.model_copy(update={"detail": {**check.detail, "attacks": float(hits.shape[1])}})
    result = risk(hits, rng, settings.bootstrap_samples, settings.confidence)
    return GuardCheck(
        name=name,
        value=result.risk,
        threshold=settings.max_risk,
        passed=not (result.risk > settings.max_risk and result.low > 0),
        detail={
            "ci_low": result.low,
            "ci_high": result.high,
            "train_rate": result.train_rate,
            "control_rate": result.control_rate,
            "attacks": float(result.attacks),
        },
    )


def _unmeasured(name: str, settings: AttackSettings, reason: str) -> GuardCheck:
    """Returns an unmeasured check: the table gives the attack nothing to work with; neither a pass nor a fail."""
    detail = {"unmeasured": 1.0, reason: 1.0}
    return GuardCheck(name=name, value=0.0, threshold=settings.max_risk, passed=False, measured=False, detail=detail)


def _rng(seed: int, *salts: str) -> np.random.Generator:
    return np.random.default_rng([seed, *(zlib.crc32(s.encode()) for s in salts)])


def _residual(train: np.ndarray, control: np.ndarray) -> np.ndarray:
    gain = 1.0 - control
    return np.where(gain > 0, (train - control) / np.where(gain > 0, gain, 1.0), 0.0)


def _median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else 0.0


def _matches(frame: np.ndarray, columns: np.ndarray, values: np.ndarray, ops: np.ndarray) -> np.ndarray:
    """Returns how many rows of `frame` each predicate (one row of `columns`, `values`, `ops`) matches."""
    counts = np.zeros(len(columns), dtype=np.int64)
    for start in range(0, len(columns), _CHUNK):
        part = slice(start, start + _CHUNK)
        match = np.ones((len(columns[part]), len(frame)), dtype=bool)
        for j in range(columns.shape[1]):
            cells = frame[:, columns[part, j]].T
            v, op = values[part, j][:, None], ops[part, j][:, None]
            compare = np.where(op == _EQ, cells == v, np.where(op == _LE, cells <= v, cells >= v))
            match &= np.where(np.isnan(v), np.isnan(cells), compare)
        counts[part] = match.sum(axis=1)
    return counts


def _targets(data: Encoded, attacks: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    size = min(attacks, len(data.train))
    return tuple(side[rng.choice(len(side), size, replace=False)] for side in (data.train, data.control))  # type: ignore[return-value]


def _chunked(data: Encoded, rows: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    return np.vstack([nearest(data, rows[s : s + _CHUNK], columns) for s in range(0, max(len(rows), 1), _CHUNK)])


def _closest(data: Encoded, rows: np.ndarray, columns: Sequence[int], against: np.ndarray | None) -> np.ndarray:
    parts = [distances(data, rows[s : s + _CHUNK], columns, against).min(axis=1) for s in range(0, len(rows), _CHUNK)]
    return np.concatenate(parts) if parts else np.zeros(0)


def _guess(values: np.ndarray, numeric: bool) -> float:
    """Returns the median of `values` (numeric) or its most common value, the smallest on ties; NaN is a value."""
    present = values[~np.isnan(values)]
    if numeric:
        return float(np.median(present)) if len(present) else np.nan
    if len(present) * 2 < len(values):
        return np.nan
    found, counts = np.unique(present, return_counts=True)
    return float(found[np.argmax(counts)]) if len(found) else np.nan
