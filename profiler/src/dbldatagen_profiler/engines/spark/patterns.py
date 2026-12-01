"""Privacy-safe string patterns derived from character-class signatures.

Each value is mapped to a signature: ASCII letters and digits become class tokens and every other character stays as
itself. Runs of one token collapse into a shape (for example `AAA-9999` becomes `A-9`). Each row's shape key (its run
lengths and tokens) is counted by a bounded `approx_top_k` folded into the table's column aggregate, or by one batched
Spark job when the session lacks `approx_top_k`; keys merge into each shape's count and the shortest and longest run at
each position on the driver. Counts that are not exact are dropped. A shape becomes a pattern such as
`[A-Z]{3}-\\d{4}` when it covers at least `k` rows and the pattern's language is too large to single out a value.

Two signature levels are counted: a fine one that keeps upper case, lower case, and digits apart, and a coarse one that
merges them into one alphanumeric class (so mixed tokens such as hex digests form one shape). Per column, the level
whose patterns cover more rows wins; ties go to the fine level.

Literal-free columns (direct identifiers, secrets, free text, or policy-protected columns) never carry a literal
character: punctuation becomes `[^\\w\\s]`, `_` becomes `\\w`, other non-ASCII characters become `.`, and shapes that
contain whitespace are skipped. On other columns, literal characters are kept only as whole runs of a shape, so every
literal occurs in at least `k` rows.
"""

from __future__ import annotations

import math
import re
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from dbldatagen_profiler.model import ColumnProfile, Pattern


MAX_PATTERNS = 5
MAX_RUNS = 24
MAX_VALUE_LENGTH = 256
MIN_LANGUAGE = 1_000_000
SHAPE_KEYS = 4096
FINE = 0
COARSE = 1

_UPPER, _LOWER, _DIGIT, _ALNUM = "A", "a", "9", "x"
_CLASS_SIZES = {_UPPER: 26, _LOWER: 26, _DIGIT: 10, _ALNUM: 10}
_ESCAPED = frozenset(".^$*+?{}[]\\|()")
_PUNCTUATION = frozenset(string.punctuation) - {"_"}
_FLAGS = ("digit", "upper_af", "upper_gz", "lower_af", "lower_gz")
_FLAG_PATTERNS = ("[0-9]", "[A-F]", "[G-Z]", "[a-f]", "[g-z]")
_RUNS = re.compile(r"(?s)(A+|a+|9+|x+|(.)\2*)")
_LETTERS_AND_DIGITS = string.ascii_uppercase + string.ascii_lowercase + string.digits
_SIGNATURES = {
    FINE: (_LETTERS_AND_DIGITS, _UPPER * 26 + _LOWER * 26 + _DIGIT * 10),
    COARSE: (_LETTERS_AND_DIGITS, _ALNUM * 62),
}
_TRANSLATIONS = {level: str.maketrans(source, target) for level, (source, target) in _SIGNATURES.items()}
_SIZE_LOGS = {_UPPER: math.log10(26), _LOWER: math.log10(26), _DIGIT: 1.0, _ALNUM: 1.0}


@dataclass(frozen=True)
class Shape:
    """Counted shape of one column at one signature level.

    Attributes:
        level: `FINE` or `COARSE`.
        tokens: One token per run: a class token or a literal character.
        low: Shortest run at each position.
        high: Longest run at each position.
        count: Rows with this shape.
        flags: Character classes seen in the shape's rows, used to size the coarse alphanumeric class.
    """

    level: int
    tokens: str
    low: tuple[int, ...]
    high: tuple[int, ...]
    count: int
    flags: frozenset[str] = frozenset()


def string_paths(schema: T.StructType) -> list[tuple[tuple[str, ...], Column]]:
    """Returns the field-name path and Spark expression of every string column reachable through structs only."""
    found: list[tuple[tuple[str, ...], Column]] = []

    def walk(fields: Sequence[T.StructField], prefix: tuple[str, ...], parent: Column | None) -> None:
        for field in fields:
            expr = F.col("`" + field.name.replace("`", "``") + "`") if parent is None else parent.getField(field.name)
            path = (*prefix, field.name)
            if isinstance(field.dataType, T.StringType):
                found.append((path, expr))
            elif isinstance(field.dataType, T.StructType):
                walk(field.dataType.fields, path, expr)

    walk(schema.fields, (), None)
    return found


def shape_aggregates(expr: Column, index: int, k: int) -> list[Column]:
    """Returns aggregates that count the shape keys of one string expression, for folding into a table aggregate.

    Each level yields a bounded `approx_top_k` of its shape keys (`s{index}_{level}`) and the number of keyed rows
    (`s{index}_{level}_n`). The counts are exact only when they sum to the keyed rows; see `shapes_from_counts`.
    """
    value = expr.cast("string")
    return [
        aggregate
        for level in (FINE, COARSE)
        for aggregate in (
            F.call_function("approx_top_k", _key(value, level, k), F.lit(SHAPE_KEYS), F.lit(SHAPE_KEYS)).alias(
                f"s{index}_{level}"
            ),
            F.count(_key(value, level, k)).alias(f"s{index}_{level}_n"),
        )
    ]


def collect_shape_counts(df: DataFrame, exprs: Sequence[Column], k: int) -> dict[str, object]:
    """Counts the shape keys of every expression in one Spark job, in the layout of `shape_aggregates`.

    Used when the session has no `approx_top_k`. At most `SHAPE_KEYS` keys are kept per expression and level, with
    the number of keyed rows, so a truncated level fails the same exactness check as an overflowed sketch.
    """
    result: dict[str, object] = {}
    for index in range(len(exprs)):
        for level in (FINE, COARSE):
            result[f"s{index}_{level}"] = []
            result[f"s{index}_{level}_n"] = 0
    if not exprs:
        return result
    entries = [
        F.struct(F.lit(index).alias("c"), F.lit(level).alias("l"), _key(expr.cast("string"), level, k).alias("key"))
        for index, expr in enumerate(exprs)
        for level in (FINE, COARSE)
    ]
    window = Window.partitionBy("c", "l")
    rows = (
        df.select(F.explode(F.array(*entries)).alias("s"))
        .select("s.*")
        .where(F.col("key").isNotNull())
        .groupBy("c", "l", "key")
        .count()
        .withColumn("n", F.sum("count").over(window))
        .withColumn("rank", F.row_number().over(window.orderBy(F.desc("count"), "key")))
        .where(F.col("rank") <= SHAPE_KEYS)
        .collect()
    )
    for row in rows:
        items = result[f"s{row['c']}_{row['l']}"]
        assert isinstance(items, list)
        items.append({"item": row["key"], "count": row["count"]})
        result[f"s{row['c']}_{row['l']}_n"] = row["n"]
    return result


def shapes_from_counts(
    values: Mapping[str, object], index: int, k: int, excluded: Sequence[tuple[str, int]] = ()
) -> list[Shape]:
    """Returns the shapes of one expression from its shape-key counts, without the `excluded` value counts.

    A level is skipped when its counts are not exact (they do not sum to the keyed rows) or an excluded value's
    count is not found under its key, so no shape is built from approximate counts.

    Args:
        values: Aggregate results holding the expression's shape-key counts.
        index: Expression index used in the aggregate aliases.
        k: Fewest rows a shape must cover.
        excluded: Values and their exact counts to leave out, such as the column's emitted top values.

    Returns:
        At most `4 * MAX_PATTERNS` shapes per level with at least `k` rows, by count and then tokens.
    """
    shapes: list[Shape] = []
    for level in (FINE, COARSE):
        counts = _exact_counts(values.get(f"s{index}_{level}"), values.get(f"s{index}_{level}_n"))
        for value, count in excluded:
            key = shape_key(value, level, k)
            if counts is None or key is None:
                continue
            if counts.get(key, 0) < count:
                counts = None
            else:
                counts[key] -= count
        if counts is not None:
            shapes.extend(_merge_keys(level, counts, k))
    return shapes


def shape_key(value: str, level: int, k: int) -> str | None:
    """Returns the shape key that `shape_aggregates` counts for one value, or None when the value is not counted."""
    if len(value) > MAX_VALUE_LENGTH:
        return None
    runs = [match.group(0) for match in _RUNS.finditer(value.translate(_TRANSLATIONS[level]))]
    language = 0.0
    for run in runs:
        language += len(run) * _SIZE_LOGS.get(run[0], 0.0)
    if len(runs) > MAX_RUNS or language < math.log10(max(k, MIN_LANGUAGE)):
        return None
    flags = "".join("1" if re.search(pattern, value) else "0" for pattern in _FLAG_PATTERNS) if level else ""
    return ";".join([",".join(str(len(run)) for run in runs), flags, "".join(run[0] for run in runs)])


def top_value_counts(column: ColumnProfile, row_count: int) -> list[tuple[str, int]]:
    """Returns the values of a column's `string.top_values` with their counts, or an empty list."""
    stats = column.string
    if stats is None or not stats.top_values:
        return []
    non_null = non_null_count(column, row_count)
    return [(item.value, round(item.frequency * non_null)) for item in stats.top_values]


def _key(value: Column, level: int, k: int) -> Column:
    """Returns the shape key of a value at one level (`lengths;flags;tokens`), or null when it is not counted."""
    source, target = _SIGNATURES[level]
    runs = F.regexp_extract_all(F.translate(value, source, target), F.lit(_RUNS.pattern), F.lit(0))
    language = F.aggregate(runs, F.lit(0.0), lambda acc, run: acc + F.length(run) * _size_log(run))
    flags = F.concat(*(F.when(value.rlike(p), "1").otherwise("0") for p in _FLAG_PATTERNS)) if level else F.lit("")
    key = F.concat_ws(
        ";",
        F.array_join(F.transform(runs, lambda run: F.length(run).cast("string")), ","),
        flags,
        F.array_join(F.transform(runs, lambda run: F.substring(run, 1, 1)), ""),
    )
    eligible = (
        (F.length(value) <= MAX_VALUE_LENGTH)
        & (F.size(runs) <= MAX_RUNS)
        & (language >= math.log10(max(k, MIN_LANGUAGE)))
    )
    return F.when(value.isNotNull() & eligible, key)


def _size_log(run: Column) -> Column:
    """Returns log10 of the smallest class size of a run's token; literal runs count as one string."""
    token = F.substring(run, 1, 1)
    return (
        F.when(token.isin(_UPPER, _LOWER), F.lit(math.log10(26)))
        .when(token.isin(_DIGIT, _ALNUM), F.lit(1.0))
        .otherwise(F.lit(0.0))
    )


def _exact_counts(items: object, keyed: object) -> dict[str, int] | None:
    """Returns shape-key counts when they sum to the keyed rows, else None."""
    if not isinstance(items, list) or not isinstance(keyed, int):
        return None
    counts = {entry["item"]: int(entry["count"]) for entry in items if entry is not None and entry["item"] is not None}
    return counts if sum(counts.values()) == keyed else None


def _merge_keys(level: int, counts: Mapping[str, int], k: int) -> list[Shape]:
    """Merges shape-key counts into shapes with the shortest and longest run at each position."""
    merged: dict[str, tuple[int, list[int], list[int], set[int]]] = {}
    for key, count in counts.items():
        if count <= 0:
            continue
        lengths_text, flags, tokens = key.split(";", 2)
        lengths = [int(length) for length in lengths_text.split(",")] if lengths_text else []
        seen = {position for position, bit in enumerate(flags) if bit == "1"}
        if tokens in merged:
            total, low, high, flagged = merged[tokens]
            low = [min(a, b) for a, b in zip(low, lengths, strict=True)]
            high = [max(a, b) for a, b in zip(high, lengths, strict=True)]
            merged[tokens] = (total + count, low, high, flagged | seen)
        else:
            merged[tokens] = (count, lengths, lengths, seen)
    shapes = [
        Shape(
            level=level,
            tokens=tokens,
            low=tuple(low),
            high=tuple(high),
            count=total,
            flags=frozenset(_FLAGS[position] for position in flagged),
        )
        for tokens, (total, low, high, flagged) in merged.items()
        if total >= k
    ]
    return sorted(shapes, key=lambda shape: (-shape.count, shape.tokens))[: 4 * MAX_PATTERNS]


def patterns_for(shapes: Sequence[Shape], non_null: int, k: int, *, literal_free: bool) -> list[Pattern] | None:
    """Returns up to `MAX_PATTERNS` privacy-safe patterns with coverage from the shapes of one column.

    Args:
        shapes: Counted shapes of the column at both levels.
        non_null: Non-null values of the column.
        k: Fewest rows a pattern must match.
        literal_free: Whether the column may not carry literal characters.

    Returns:
        Patterns ordered by coverage, or None when no shape qualifies.
    """
    best: list[tuple[str, int]] = []
    for level in (FINE, COARSE):
        merged: dict[tuple[str, ...], tuple[int, list[tuple[str, int, int, int]]]] = {}
        for shape in (s for s in shapes if s.level == level):
            atoms = _atoms(shape, literal_free=literal_free)
            if atoms is None:
                continue
            key = tuple(a for a, _, _, _ in atoms)
            if key in merged:
                count, previous = merged[key]
                atoms = [
                    (a, size, min(lo, plo), max(hi, phi))
                    for (a, size, lo, hi), (_, _, plo, phi) in zip(atoms, previous, strict=True)
                ]
                merged[key] = (count + shape.count, atoms)
            else:
                merged[key] = (shape.count, atoms)
        candidates = sorted(
            ((_serialize(atoms), count) for count, atoms in merged.values() if count >= k and _large(atoms, k)),
            key=lambda item: (-item[1], item[0]),
        )[:MAX_PATTERNS]
        if sum(c for _, c in candidates) > sum(c for _, c in best):
            best = candidates
    if not best or non_null <= 0:
        return None
    return [Pattern(regex=regex, coverage=count / non_null) for regex, count in best]


def with_patterns(columns: Sequence[ColumnProfile], found: dict[tuple[str, ...], list[Pattern]]) -> list[ColumnProfile]:
    """Returns the columns with `string.patterns` set from `found`, keyed by field-name path."""

    def apply(column: ColumnProfile, path: tuple[str, ...]) -> ColumnProfile:
        updates: dict[str, object] = {}
        if path in found and column.string is not None:
            updates["string"] = column.string.model_copy(update={"patterns": found[path]})
        if column.children is not None:
            updates["children"] = [apply(child, (*path, child.name)) for child in column.children]
        return column.model_copy(update=updates) if updates else column

    return [apply(column, (column.name,)) for column in columns]


def column_at(columns: Sequence[ColumnProfile], path: tuple[str, ...]) -> ColumnProfile:
    """Returns the column profile at a field-name struct path."""
    head, *rest = path
    column = next(c for c in columns if c.name == head)
    for name in rest:
        column = next(c for c in column.children or [] if c.name == name)
    return column


def non_null_count(column: ColumnProfile, row_count: int) -> int:
    """Returns the non-null values of a column from its value count and null fraction."""
    total = column.value_count if column.value_count is not None else row_count
    return round(total * (1.0 - column.null_fraction))


def _atoms(shape: Shape, *, literal_free: bool) -> list[tuple[str, int, int, int]] | None:
    """Returns `(atom, class size, low, high)` per run with equal adjacent atoms joined, or None if ineligible."""
    atoms: list[tuple[str, int, int, int]] = []
    for token, low, high in zip(shape.tokens, shape.low, shape.high, strict=True):
        atom = _atom(token, shape.flags, literal_free=literal_free)
        if atom is None:
            return None
        text, size = atom
        if atoms and atoms[-1][0] == text:
            _, _, plo, phi = atoms[-1]
            atoms[-1] = (text, size, plo + low, phi + high)
        else:
            atoms.append((text, size, low, high))
    return atoms


def _atom(token: str, flags: frozenset[str], *, literal_free: bool) -> tuple[str, int] | None:  # noqa: PLR0911
    """Returns the regex atom and the smallest class size of one signature token, or None when it is ineligible."""
    if token == _UPPER:
        return "[A-Z]", 26
    if token == _LOWER:
        return "[a-z]", 26
    if token == _DIGIT:
        return r"\d", 10
    if token == _ALNUM:
        return _alnum_class(flags)
    if literal_free:
        if token.isspace():
            return None
        if token == "_":
            return r"\w", 1
        if token in _PUNCTUATION:
            return r"[^\w\s]", 1
        return ".", 1
    if token == " ":
        return "[ ]", 1
    if token.isspace() or not token.isprintable():
        return (r"\s", 1) if token.isspace() else None
    return (f"\\{token}" if token in _ESCAPED else token), 1


def _alnum_class(flags: frozenset[str]) -> tuple[str, int]:
    """Returns the narrowest fixed alphanumeric class covering the seen character classes, with its size."""
    parts = [("0-9", 10)] if "digit" in flags else []
    if "upper_gz" in flags:
        parts.append(("A-Z", 26))
    elif "upper_af" in flags:
        parts.append(("A-F", 6))
    if "lower_gz" in flags:
        parts.append(("a-z", 26))
    elif "lower_af" in flags:
        parts.append(("a-f", 6))
    if parts == [("0-9", 10)]:
        return r"\d", 10
    return "[" + "".join(p for p, _ in parts) + "]", sum(n for _, n in parts)


def _large(atoms: Sequence[tuple[str, int, int, int]], k: int) -> bool:
    """Returns whether the pattern's shortest matches alone number at least max(k, `MIN_LANGUAGE`)."""
    return sum(lo * math.log10(size) for _, size, lo, _ in atoms) >= math.log10(max(k, MIN_LANGUAGE))


def _serialize(atoms: Sequence[tuple[str, int, int, int]]) -> str:
    return "".join(atom + _quantifier(lo, hi) for atom, _, lo, hi in atoms)


def _quantifier(low: int, high: int) -> str:
    if low == high:
        return "" if low == 1 else f"{{{low}}}"
    return f"{{{low},{high}}}"
