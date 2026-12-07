"""Small deterministic regex-to-string generator used by the sampler."""

from __future__ import annotations

import re
import sre_parse
import string
from collections.abc import Iterator
from typing import Any

import numpy as np


_WORD = string.ascii_letters + string.digits + "_"
_SPACE = " \t"
_PRINTABLE = string.ascii_letters + string.digits + " _-."


class UnsupportedRegex(ValueError):
    """Indicates that a pattern uses syntax outside the practical subset."""


def generate_regex(pattern: str, rng: np.random.Generator, *, max_length: int = 32, stretch: bool = False) -> str:
    """Generates a full-matching string for the supported regex subset.

    Unbounded repeats emit at most four more than their minimum, or with `stretch` up to the remaining length.
    """
    parsed = sre_parse.parse(pattern)
    for _attempt in range(32):
        value = _emit(parsed, rng, max(1, max_length), stretch)
        if len(value) <= max_length and re.fullmatch(pattern, value) is not None:
            return value
    raise UnsupportedRegex(pattern)


def _emit(tokens: Any, rng: np.random.Generator, budget: int, stretch: bool = False) -> str:  # noqa: ANN401
    result: list[str] = []
    for op, arg in tokens:
        remaining = max(1, budget - sum(map(len, result)))
        if op is sre_parse.LITERAL:
            result.append(chr(arg))
        elif op is sre_parse.NOT_LITERAL:
            result.append("x" if arg != ord("x") else "y")
        elif op is sre_parse.ANY:
            result.append(_pick(_PRINTABLE, rng))
        elif op is sre_parse.IN:
            result.append(_emit_class(arg, rng))
        elif op is sre_parse.CATEGORY:
            result.append(_emit_category(arg, rng))
        elif op is sre_parse.SUBPATTERN:
            result.append(_emit(arg[-1], rng, remaining, stretch))
        elif op is sre_parse.BRANCH:
            branches = arg[1]
            result.append(_emit(branches[int(rng.integers(len(branches)))], rng, remaining, stretch))
        elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
            low, high, child = arg
            unbounded = remaining if stretch else low + 4
            upper = min(high, remaining) if high != sre_parse.MAXREPEAT else min(unbounded, remaining)
            count = low if upper <= low else int(rng.integers(low, upper + 1))
            result.extend(_emit(child, rng, remaining, stretch) for _ in range(count))
        elif op is sre_parse.AT:
            continue
        else:
            raise UnsupportedRegex(f"unsupported regex operation: {op}")
    return "".join(result)


def _emit_class(tokens: Any, rng: np.random.Generator) -> str:  # noqa: ANN401
    return _pick(_class_choices(tokens), rng)


def _class_choices(tokens: Any) -> list[str]:  # noqa: ANN401
    negate = any(op is sre_parse.NEGATE for op, _ in tokens)
    choices: list[str] = []
    for op, arg in tokens:
        if op is sre_parse.LITERAL:
            choices.append(chr(arg))
        elif op is sre_parse.RANGE:
            choices.extend(chr(value) for value in range(arg[0], arg[1] + 1))
        elif op is sre_parse.CATEGORY:
            choices.extend(_category_chars(arg))
    if negate:
        choices = [char for char in _PRINTABLE if char not in choices]
    if not choices:
        raise UnsupportedRegex("empty or unsupported character class")
    return choices


def _category_chars(category: Any) -> str:  # noqa: ANN401
    if category is sre_parse.CATEGORY_DIGIT:
        return string.digits
    if category is sre_parse.CATEGORY_WORD:
        return _WORD
    if category is sre_parse.CATEGORY_SPACE:
        return _SPACE
    if category is sre_parse.CATEGORY_NOT_DIGIT:
        return string.ascii_letters + " _"
    if category is sre_parse.CATEGORY_NOT_WORD:
        return " -.!"
    if category is sre_parse.CATEGORY_NOT_SPACE:
        return string.ascii_letters + string.digits
    raise UnsupportedRegex(f"unsupported category: {category}")


def _emit_category(category: Any, rng: np.random.Generator) -> str:  # noqa: ANN401
    return _pick(_category_chars(category), rng)


def _pick(values: Any, rng: np.random.Generator) -> str:  # noqa: ANN401
    return str(values[int(rng.integers(len(values)))])


def pattern_alphabet(pattern: str) -> str:
    """Returns the characters a pattern's character classes and categories can produce; literals are left out."""
    return "".join(sorted(_alphabet(sre_parse.parse(pattern))))


def _alphabet(tokens: Any) -> set[str]:  # noqa: ANN401
    chars: set[str] = set()
    for op, arg in tokens:
        if op is sre_parse.IN and not any(item is sre_parse.NEGATE for item, _ in arg):
            for item, value in arg:
                if item is sre_parse.RANGE:
                    chars.update(chr(code) for code in range(value[0], value[1] + 1))
                elif item is sre_parse.CATEGORY:
                    chars.update(_category_chars(value))
        elif op is sre_parse.CATEGORY:
            chars.update(_category_chars(arg))
        elif op is sre_parse.SUBPATTERN:
            chars |= _alphabet(arg[-1])
        elif op is sre_parse.BRANCH:
            for branch in arg[1]:
                chars |= _alphabet(branch)
        elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
            chars |= _alphabet(arg[2])
    return {char for char in chars if char.isalnum()}


def class_runs(pattern: str) -> str | None:
    """Returns the pattern's character-class runs with literals dropped and repeat counts freed, or None.

    `[A-Z][a-z]{5,7}` becomes `[A-Z][a-z]+` and `\\d{5}-\\d{4}` becomes `[0-9]+[0-9]+`: the same classes in the
    same order at any length. Groups, alternations, and patterns without classes give None.
    """
    runs: list[str] = []
    tokens: Any = sre_parse.parse(pattern)
    for op, arg in tokens:
        if op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT) and len(arg[2]) == 1:
            atom = _class_text(arg[2][0])
            if atom is None:
                continue
            runs.append(atom + "+")
        elif op is sre_parse.LITERAL or op is sre_parse.AT:
            continue
        elif (atom := _class_text((op, arg))) is not None:
            runs.append(atom)
        else:
            return None
    return "".join(runs) or None


def _class_text(token: Any) -> str | None:  # noqa: ANN401
    if token[0] not in (sre_parse.IN, sre_parse.CATEGORY):
        return None
    chars = _alphabet([token])
    if not chars:
        return None
    return "[" + "".join(re.escape(char) for char in sorted(chars)) + "]"


def iter_matches(pattern: str, max_length: int) -> Iterator[str]:
    """Yields the full matches of the supported regex subset with at most `max_length` characters, in a fixed order.

    The order follows the pattern: earlier branches, shorter repeats, and earlier class characters first.
    """
    compiled = re.compile(pattern)
    tokens: Any = sre_parse.parse(pattern)
    for value in _sequence(list(tokens), max_length):
        if compiled.fullmatch(value):
            yield value


def _sequence(tokens: list[Any], budget: int) -> Iterator[str]:
    if not tokens:
        yield ""
        return
    (op, arg), rest = tokens[0], tokens[1:]
    for head in _token_strings(op, arg, budget):
        for tail in _sequence(rest, budget - len(head)):
            yield head + tail


def _token_strings(op: Any, arg: Any, budget: int) -> Iterator[str]:  # noqa: ANN401
    if op is sre_parse.AT:
        yield ""
        return
    if op is sre_parse.SUBPATTERN:
        yield from _sequence(list(arg[-1]), budget)
        return
    if op is sre_parse.BRANCH:
        for branch in arg[1]:
            yield from _sequence(list(branch), budget)
        return
    if op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
        low, high, child = arg
        for count in range(low, min(high, budget) + 1):
            yield from _sequence(list(child) * count, budget)
        return
    if budget >= 1:
        yield from _char_choices(op, arg)


def _char_choices(op: Any, arg: Any) -> str | list[str]:  # noqa: ANN401
    if op is sre_parse.LITERAL:
        return chr(arg)
    if op is sre_parse.NOT_LITERAL:
        return [char for char in _PRINTABLE if ord(char) != arg]
    if op is sre_parse.ANY:
        return _PRINTABLE
    if op is sre_parse.IN:
        return _class_choices(arg)
    if op is sre_parse.CATEGORY:
        return _category_chars(arg)
    raise UnsupportedRegex(f"unsupported regex operation: {op}")
