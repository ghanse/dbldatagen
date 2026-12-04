"""Tests for privacy-safe string patterns."""

import re
from collections.abc import Callable

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from dbldatagen_profiler.engines.spark import engine as spark_engine
from dbldatagen_profiler.engines.spark import patterns
from dbldatagen_profiler.engines.spark.engine import profile_dataframe
from dbldatagen_profiler.engines.spark.patterns import COARSE, DOMAIN, FINE, MAX_PATTERNS, SHORT, Shape, patterns_for
from dbldatagen_profiler.model import Pattern, PrivacyPolicy, Profile, dump_profile
from dbldatagen_profiler.model.profile import _is_generalized_pattern
from dbldatagen_profiler.pii import PiiAction, PiiPolicy, PiiRule


pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")

DIALECT = re.compile(
    r"(?:(?:\[\^?[^\]]+\]|\\[dDwWsS.^$*+?{}\[\]\\|()]|\.|[^\\\[\]{}()|*+?^$.\s])(?:\{\d+(?:,\d+)?\})?)+"
)


def _strings(profile: Profile, name: str) -> list[Pattern]:
    column = next(c for c in profile.tables[0].columns if c.name == name)
    assert column.string is not None
    return column.string.patterns or []


def test_fine_shape_becomes_class_quantifier_pattern() -> None:
    shapes = [Shape(FINE, "A-9", (3, 1, 4), (3, 1, 4), 40)]

    assert patterns_for(shapes, 50, 10, literal_free=False) == [Pattern(regex=r"[A-Z]{3}-\d{4}", coverage=0.8)]


def test_literals_are_escaped_and_spaces_use_a_class() -> None:
    shapes = [Shape(FINE, "a.a a", (4, 1, 4, 1, 3), (8, 1, 8, 1, 5), 20)]

    (pattern,) = patterns_for(shapes, 20, 10, literal_free=False) or []

    assert pattern.regex == r"[a-z]{4,8}\.[a-z]{4,8}[ ][a-z]{3,5}"
    assert DIALECT.fullmatch(pattern.regex)


def test_literal_free_patterns_keep_only_structural_punctuation_literal() -> None:
    shapes = [
        Shape(FINE, "a.a9@a.a", (4, 1, 4, 2, 1, 4, 1, 3), (6, 1, 6, 2, 1, 7, 1, 4), 30),
        Shape(FINE, "a_a9@a.a", (4, 1, 4, 2, 1, 4, 1, 3), (6, 1, 6, 2, 1, 7, 1, 4), 30),
        Shape(FINE, "a#a9!a", (4, 1, 4, 2, 1, 4), (6, 1, 6, 2, 1, 7), 30),
    ]

    emitted = patterns_for(shapes, 90, 10, literal_free=True) or []

    assert [p.regex for p in emitted] == [
        r"[a-z]{4,6}[^\w\s][a-z]{4,6}\d{2}[^\w\s][a-z]{4,7}",
        r"[a-z]{4,6}\.[a-z]{4,6}\d{2}@[a-z]{4,7}\.[a-z]{3,4}",
        r"[a-z]{4,6}_[a-z]{4,6}\d{2}@[a-z]{4,7}\.[a-z]{3,4}",
    ]
    assert all(_is_generalized_pattern(p.regex) and DIALECT.fullmatch(p.regex) for p in emitted)


@pytest.mark.parametrize("token", sorted("@.-_/:+(),"))
def test_each_structural_character_stays_literal_on_literal_free_columns(token: str) -> None:
    (pattern,) = patterns_for([Shape(FINE, f"9{token}9", (4, 1, 4), (4, 1, 4), 50)], 50, 10, literal_free=True) or []

    assert re.fullmatch(pattern.regex, f"1234{token}5678")
    assert not re.fullmatch(pattern.regex, "1234#5678")
    assert _is_generalized_pattern(pattern.regex)


def test_literal_free_spaces_stay_literal_and_other_whitespace_becomes_a_class() -> None:
    shapes = [
        Shape(FINE, "9 9-9", (3, 1, 3, 1, 4), (3, 1, 3, 1, 4), 50),
        Shape(FINE, "a\ta", (5, 1, 5), (5, 1, 5), 40),
    ]

    emitted = patterns_for(shapes, 90, 10, literal_free=True) or []

    assert [p.regex for p in emitted] == [r"\d{3}[ ]\d{3}-\d{4}", r"[a-z]{5}\s[a-z]{5}"]
    assert all(_is_generalized_pattern(p.regex) for p in emitted)
    assert re.fullmatch(emitted[0].regex, "555 123-4567")


def test_literal_free_us_phone_keeps_parentheses_space_and_dash() -> None:
    shapes = [Shape(FINE, "(9) 9-9", (1, 3, 1, 1, 3, 1, 4), (1, 3, 1, 1, 3, 1, 4), 50)]

    (pattern,) = patterns_for(shapes, 50, 10, literal_free=True) or []

    assert pattern.regex == r"\(\d{3}\)[ ]\d{3}-\d{4}"
    assert re.fullmatch(pattern.regex, "(555) 123-4567")
    assert _is_generalized_pattern(pattern.regex) and DIALECT.fullmatch(pattern.regex)


def test_literal_free_adjacent_punctuation_joins_into_one_run() -> None:
    shapes = [Shape(FINE, "9#!9", (6, 1, 1, 6), (6, 1, 1, 6), 50)]

    assert [p.regex for p in patterns_for(shapes, 50, 10, literal_free=True) or []] == [r"\d{6}[^\w\s]{2}\d{6}"]


def test_shapes_that_map_to_one_pattern_merge() -> None:
    shapes = [
        Shape(FINE, "9#9", (3, 1, 4), (3, 1, 4), 6),
        Shape(FINE, "9!9", (3, 1, 5), (3, 1, 5), 6),
    ]

    (pattern,) = patterns_for(shapes, 12, 10, literal_free=True) or []

    assert (pattern.regex, pattern.coverage) == (r"\d{3}[^\w\s]\d{4,5}", 1.0)


@pytest.mark.parametrize(
    ("shape", "regex"),
    [
        (Shape(FINE, "9", (5,), (5,), 100), r"\d{5}"),
        (Shape(FINE, "A", (3,), (3,), 100), r"[A-Z]{3}"),
        (Shape(FINE, "Aa", (1, 3), (1, 9), 100), r"[A-Z][a-z]{3,9}"),
    ],
)
@pytest.mark.parametrize("literal_free", [False, True])
def test_short_codes_are_emitted_below_the_language_threshold(shape: Shape, regex: str, literal_free: bool) -> None:
    assert patterns_for([shape], 100, 10, literal_free=literal_free) == [Pattern(regex=regex, coverage=1.0)]


@pytest.mark.parametrize(
    "shape",
    [
        Shape(FINE, "9", (5,), (5,), 100),
        Shape(FINE, "A", (2,), (2,), 100),
    ],
)
def test_short_codes_are_not_emitted_on_protected_columns(shape: Shape) -> None:
    assert patterns_for([shape], 100, 10, literal_free=True, short_codes=False) is None


@pytest.mark.parametrize(
    "shape",
    [
        Shape(FINE, "9-9", (2, 1, 2), (2, 1, 2), 100),
        Shape(FINE, "A 9", (2, 1, 3), (2, 1, 3), 100),
    ],
)
@pytest.mark.parametrize("literal_free", [False, True])
def test_small_languages_with_literals_or_separators_are_not_emitted(shape: Shape, literal_free: bool) -> None:
    assert patterns_for([shape], 100, 10, literal_free=literal_free) is None


def test_short_codes_still_need_k_rows_and_k_strings() -> None:
    assert patterns_for([Shape(FINE, "9", (5,), (5,), 9)], 100, 10, literal_free=True) is None
    zips = [Shape(FINE, "9", (5,), (5,), 2 * 10**5)]
    assert patterns_for(zips, 2 * 10**5, 10**5, literal_free=True) is not None
    assert patterns_for(zips, 2 * 10**5, 10**5 + 1, literal_free=True) is None
    assert patterns.shape_key("12345", FINE, 10**5 + 1) is None


@pytest.mark.parametrize("shape", [Shape(FINE, "A", (2,), (2,), 100), Shape(FINE, "9", (4,), (4,), 100)])
def test_short_codes_that_can_be_listed_in_full_are_not_emitted(shape: Shape) -> None:
    assert patterns_for([shape], 100, 10, literal_free=False) is None
    assert patterns.shape_key("CA", FINE, 10) is None
    assert patterns.shape_key("1234", FINE, 10) is None


def test_short_code_keys_are_fine_only_and_skip_empty_values() -> None:
    assert patterns.shape_key("12345", FINE, 10) == "5;;9"
    assert patterns.shape_key("12345", COARSE, 10) is None
    assert patterns.shape_key("CAL", FINE, 10) == "3;;A"
    assert patterns.shape_key("12-34", FINE, 10) is None
    assert patterns.shape_key("", FINE, 10) is None


def test_language_threshold_follows_k_when_k_is_larger() -> None:
    shape = Shape(FINE, "9", (7,), (7,), 10**9)

    assert patterns_for([shape], 10**9, 10**7, literal_free=False) is not None
    assert patterns_for([shape], 10**9, 10**8, literal_free=False) is None


def test_shapes_below_k_rows_are_not_emitted() -> None:
    shapes = [Shape(FINE, "A-9", (3, 1, 4), (3, 1, 4), 9)]

    assert patterns_for(shapes, 100, 10, literal_free=False) is None


def test_coarse_level_wins_only_when_it_covers_more_rows() -> None:
    hex_shapes = [Shape(FINE, "9a9", (2, 1, 3), (2, 1, 3), 3)] * 4 + [
        Shape(COARSE, "x", (32,), (32,), 40, frozenset({"digit", "lower_af"}))
    ]
    tie = [
        Shape(FINE, "A-9", (3, 1, 4), (3, 1, 4), 40),
        Shape(COARSE, "x-x", (3, 1, 4), (3, 1, 4), 40, frozenset({"digit", "upper_gz"})),
    ]

    assert [p.regex for p in patterns_for(hex_shapes, 40, 10, literal_free=True) or []] == ["[0-9a-f]{32}"]
    assert [p.regex for p in patterns_for(tie, 40, 10, literal_free=False) or []] == [r"[A-Z]{3}-\d{4}"]


def test_at_most_max_patterns_are_kept_by_coverage() -> None:
    shapes = [Shape(FINE, f"A{c}9", (3, 1, 4), (3, 1, 4), 10 + i) for i, c in enumerate("-.#:;~=+")]

    emitted = patterns_for(shapes, 200, 10, literal_free=False) or []

    assert len(emitted) == MAX_PATTERNS
    assert [round(p.coverage * 200) for p in emitted] == [17, 16, 15, 14, 13]


@pytest.mark.spark
def test_profile_emits_patterns_that_match_their_coverage(spark: SparkSession) -> None:
    values = [f"{chr(65 + i % 26)}{chr(65 + i // 26 % 26)}Q-{i:04d}" for i in range(60)] + ["rare"] * 5
    df = spark.createDataFrame([(v,) for v in values], "sku string")

    profile = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    (pattern,) = _strings(profile, "sku")

    assert pattern.regex == r"[A-Z]{3}-\d{4}"
    assert pattern.coverage == pytest.approx(60 / 65)
    assert sum(1 for v in values if re.fullmatch(pattern.regex, v)) == 60


@pytest.mark.spark
def test_detected_identifiers_get_literal_free_patterns(spark: SparkSession) -> None:
    rows = [(f"user{i:03d}.name@example.com", f"{i:010d}") for i in range(100)]
    df = spark.createDataFrame(rows, "email string, account_number string")

    profile = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    emitted = _strings(profile, "email")

    assert emitted
    assert all(_is_generalized_pattern(p.regex) and DIALECT.fullmatch(p.regex) for p in emitted)
    assert [p.regex for p in emitted] == [r"[a-z]{4}\d{3}\.[a-z]{4}@example\.com"]
    assert all("user" not in p.regex and "name" not in p.regex for p in emitted)


@pytest.mark.spark
def test_struct_fields_get_patterns_and_profiles_are_deterministic(spark: SparkSession) -> None:
    schema = T.StructType([T.StructField("address", T.StructType([T.StructField("unit", T.StringType())]))])
    df = spark.createDataFrame([((f"{i:04d}-{i % 7:03d}",),) for i in range(500)] + [(None,)] * 20, schema)

    first = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    second = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    (child,) = first.tables[0].columns[0].children or []

    assert child.string is not None
    assert [(p.regex, p.coverage) for p in child.string.patterns or []] == [(r"\d{4}-\d{3}", 1.0)]
    strip = re.compile(r'"created_at":\s*"[^"]+"')
    assert strip.sub("", dump_profile(first)) == strip.sub("", dump_profile(second))


@pytest.mark.spark
def test_patterns_are_literal_free_without_pii_detection(spark: SparkSession) -> None:
    df = spark.createDataFrame([(f"ABC#{i:04d}", f"ABC-{i:04d}") for i in range(100)], "sku string, code string")

    with_detection = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    without_detection = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10), detect_pii=False)

    assert [p.regex for p in _strings(with_detection, "sku")] == [r"[A-Z]{3}#\d{4}"]
    assert [p.regex for p in _strings(without_detection, "sku")] == [r"[A-Z]{3}[^\w\s]\d{4}"]
    assert [p.regex for p in _strings(without_detection, "code")] == [r"[A-Z]{3}-\d{4}"]


@pytest.mark.spark
def test_short_codes_get_patterns_except_on_policy_columns(spark: SparkSession) -> None:
    states = [chr(65 + i // 26) + chr(65 + i % 26) + "X" for i in range(50)]
    rows = [(f"{(i % 100) * 997 % 100000:05d}", states[i % 50]) for i in range(1000)]
    df = spark.createDataFrame(rows, "zip string, state string")
    privacy = PrivacyPolicy(min_value_count=10)

    profile = profile_dataframe("t", df, privacy=privacy, detect_pii=False)
    policy = PiiPolicy(columns={"t.zip": PiiRule(action=PiiAction.KEEP)})
    protected = profile_dataframe("t", df, privacy=privacy, detect_pii=False, pii_policy=policy)

    assert [p.regex for p in _strings(profile, "zip")] == [r"\d{5}"]
    assert [p.regex for p in _strings(profile, "state")] == [r"[A-Z]{3}"]
    assert _strings(protected, "zip") == []
    assert [p.regex for p in _strings(protected, "state")] == [r"[A-Z]{3}"]


@pytest.mark.spark
def test_free_text_and_two_letter_codes_get_no_patterns(spark: SparkSession) -> None:
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    rows = [
        (
            " ".join(words[(i + j) % 6] for j in range(3 + i % 4)) + f" note {i}",
            chr(65 + i % 26) + chr(65 + i // 26 % 2),
            "ok" if i % 50 == 0 else None,
        )
        for i in range(1000)
    ]
    df = spark.createDataFrame(rows, "comment string, state string, short string")

    profile = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    comment = next(c for c in profile.tables[0].columns if c.name == "comment")

    assert comment.semantic is not None and comment.semantic.sensitivity.value == "free_text"
    assert _strings(profile, "comment") == []
    assert _strings(profile, "state") == []


@pytest.mark.spark
def test_dotted_field_names_are_not_read_as_nested_fields(spark: SparkSession) -> None:
    struct = T.StructType
    schema = struct(
        [
            T.StructField("a.b", T.StringType()),
            T.StructField("a", struct([T.StructField("b", T.StringType())])),
            T.StructField("s", struct([T.StructField("x.y", T.StringType())])),
        ]
    )
    rows = [(f"ABC#{i:04d}", (f"{i:04d}#{i % 7:03d}",), (f"abcd#{i:04d}",)) for i in range(100)]
    df = spark.createDataFrame(rows, schema)

    profile = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    dotted, nested, outer = profile.tables[0].columns
    (nested_b,) = nested.children or []
    (outer_xy,) = outer.children or []

    assert [p.regex for p in _strings(profile, "a.b")] == [r"[A-Z]{3}[^\w\s]\d{4}"]
    assert nested_b.string is not None and outer_xy.string is not None
    assert [p.regex for p in nested_b.string.patterns or []] == [r"\d{4}#\d{3}"]
    assert [p.regex for p in outer_xy.string.patterns or []] == [r"[a-z]{4}[^\w\s]\d{4}"]
    assert dotted.name == "a.b" and outer_xy.name == "x.y"


@pytest.mark.spark
def test_patterns_describe_only_values_outside_top_values(spark: SparkSession) -> None:
    top = ["ABC-123456", "DEF-654321", "GHI-111111"]
    values = [v for v in top for _ in range(100)] + [f"{i:08d}" for i in range(20)]
    df = spark.createDataFrame([(v,) for v in values], "ref string")

    profile = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    (column,) = profile.tables[0].columns

    assert column.string is not None
    assert [v.value for v in column.string.top_values or []] == top
    (pattern,) = column.string.patterns or []
    assert pattern.regex == r"\d{8}"
    assert pattern.coverage == pytest.approx(20 / 320)


def test_inexact_or_unmatched_shape_counts_emit_no_shapes() -> None:
    key = patterns._item("ABC-1234", FINE, 10)
    assert key is not None
    exact = {"s0_0": [{"item": key, "count": 40}], "s0_0_n": 40}

    assert [s.count for s in patterns.shapes_from_counts(exact, 0, 10)] == [40]
    assert patterns.shapes_from_counts({**exact, "s0_0_n": 41}, 0, 10) == []
    assert patterns.shapes_from_counts(exact, 0, 10, [("ABC-1234", 41)]) == []
    assert patterns.shapes_from_counts(exact, 0, 10, [("ABC-1234", 35)]) == []


def _short_code_counts(values: dict[str, int], keyed: int | None = None) -> dict[str, object]:
    fine: dict[str, int] = {}
    for value, count in values.items():
        key = patterns._item(value, FINE, 10)
        assert key is not None
        fine[key] = fine.get(key, 0) + count
    return {
        "s0_0": [{"item": key, "count": count} for key, count in fine.items()],
        "s0_0_n": sum(fine.values()),
        "s0_2": [{"item": value, "count": count} for value, count in values.items()],
        "s0_2_n": sum(values.values()) if keyed is None else keyed,
    }


def test_short_code_values_are_counted_only_below_the_language_threshold() -> None:
    assert patterns.shape_key("12345", SHORT, 10) == "12345"
    assert patterns.shape_key("1234567", SHORT, 10) is None
    assert patterns.shape_key("12-34", SHORT, 10) is None
    assert patterns.shape_key("1234", SHORT, 10) is None
    assert patterns.shape_key("12345", SHORT, 10**5 + 1) is None


def test_short_codes_are_kept_only_when_every_value_has_k_rows() -> None:
    safe = _short_code_counts({"12345": 50, "54321": 50})
    rare = _short_code_counts({"12345": 95, "54321": 5})

    assert [s.tokens for s in patterns.shapes_from_counts(safe, 0, 10)] == ["9"]
    assert patterns.shapes_from_counts(rare, 0, 10) == []
    assert patterns.shapes_from_counts({**safe, "s0_2_n": 101}, 0, 10) == []
    assert [s.tokens for s in patterns.shapes_from_counts(rare, 0, 10, [("54321", 5)])] == ["9"]


def test_rare_short_codes_leave_other_shapes_alone() -> None:
    counts = _short_code_counts({"CAL": 5, "NYC": 50})
    large = patterns._item("Springfield", FINE, 10)
    assert large is not None
    counts["s0_0"] = [*counts["s0_0"], {"item": large, "count": 40}]  # type: ignore[misc]
    counts["s0_0_n"] = 95

    shapes = patterns.shapes_from_counts(counts, 0, 10)

    assert [(s.tokens, s.low, s.count) for s in shapes] == [("Aa", (1, 10), 40)]


@pytest.mark.spark
def test_rare_short_codes_fall_back_to_large_shapes(spark: SparkSession) -> None:
    rows = [(f"{i:05d}",) for i in range(200)] + [(f"{i:05d}-{i % 10:04d}",) for i in range(100)]
    df = spark.createDataFrame(rows, "postal_code string")

    profile = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10), detect_pii=False)

    assert [p.regex for p in _strings(profile, "postal_code")] == [r"\d{5}-\d{4}"]


def _email_counts(values: dict[str, int]) -> dict[str, object]:
    fine: dict[str, int] = {}
    coarse: dict[str, int] = {}
    domain: dict[str, int] = {}
    for value, count in values.items():
        fine_key, domain_key = patterns._item(value, FINE, 10), patterns._item(value, DOMAIN, 10)
        coarse_key = patterns._item(value, COARSE, 10)
        assert fine_key is not None and domain_key is not None and coarse_key is not None
        fine[fine_key] = fine.get(fine_key, 0) + count
        coarse[coarse_key] = coarse.get(coarse_key, 0) + count
        domain[domain_key] = domain.get(domain_key, 0) + count
    return {
        "s0_0": [{"item": key, "count": count} for key, count in fine.items()],
        "s0_0_n": sum(fine.values()),
        "s0_1": [{"item": key, "count": count} for key, count in coarse.items()],
        "s0_1_n": sum(coarse.values()),
        "s0_3": [{"item": key, "count": count} for key, count in domain.items()],
        "s0_3_n": sum(domain.values()),
    }


def test_coarse_keys_derive_from_fine_keys_and_flags() -> None:
    for value in ("first.last42@example.com", "ABCdef-12@mail.test", "x_9Y@a-b.io"):
        fine, coarse = patterns.shape_key(value, FINE, 10), patterns.shape_key(value, COARSE, 10)
        domain = patterns.shape_key(value, DOMAIN, 10)
        assert fine is not None and domain is not None
        assert patterns._coarse_key(fine, domain.split("@")[1], 10) == coarse


def test_domain_keys_need_one_at_and_a_host_name() -> None:
    assert patterns.shape_key("first.last42@example.com", DOMAIN, 10) == "example.com@10011@5,1,4,2,1,7,1,3;;a.a9@a.a"
    assert patterns.shape_key("a@b@example.com", DOMAIN, 10) is None
    assert patterns.shape_key("user@exa mple.com", DOMAIN, 10) is None
    assert patterns.shape_key("ABC-1234", DOMAIN, 10) is None


def test_k_safe_domains_get_literal_domain_patterns_and_the_rest_keep_classes() -> None:
    counts = _email_counts(
        {"anna.berg12@example.com": 40, "carl.dahl34@example.com": 20, "eva.ferm56@x.org": 6, "ida.jung78@y.org": 6}
    )

    shapes = patterns.shapes_from_counts(counts, 0, 10)
    emitted = patterns_for(shapes, 72, 10, literal_free=True)

    assert [(p.regex, p.coverage) for p in emitted or []] == [
        (r"[a-z]{4}\.[a-z]{4}\d{2}@example\.com", 60 / 72),
        (r"[a-z]{3}\.[a-z]{4}\d{2}@[a-z]\.[a-z]{3}", 12 / 72),
    ]
    assert all(_is_generalized_pattern(p.regex) for p in emitted or [])


def test_rare_domains_are_never_published() -> None:
    counts = _email_counts({"anna.berg12@example.com": 9, "carl.dahl34@example.org": 9})

    shapes = patterns.shapes_from_counts(counts, 0, 10)
    emitted = patterns_for(shapes, 18, 10, literal_free=True)

    assert [p.regex for p in emitted or []] == [r"[a-z]{4}\.[a-z]{4}\d{2}@[a-z]{7}\.[a-z]{3}"]


def test_inexact_domain_counts_keep_class_only_shapes() -> None:
    counts = {**_email_counts({"anna.berg12@example.com": 40}), "s0_3_n": 41}

    shapes = patterns.shapes_from_counts(counts, 0, 10)

    assert [p.regex for p in patterns_for(shapes, 40, 10, literal_free=True) or []] == [
        r"[a-z]{4}\.[a-z]{4}\d{2}@[a-z]{7}\.[a-z]{3}"
    ]


def test_domain_shapes_fall_back_to_classes_when_disabled_or_too_small() -> None:
    domain = Shape(FINE, "a.a9", (4, 1, 4, 2), (4, 1, 4, 2), 30, domain="example.com")
    small = Shape(FINE, "a.a9", (4, 1, 4, 2), (4, 1, 4, 2), 6, domain="mail.test")
    rest = Shape(FINE, "a.a9@a.a", (4, 1, 4, 2, 1, 4, 1, 4), (4, 1, 4, 2, 1, 4, 1, 4), 5)

    assert [p.regex for p in patterns_for([domain, small, rest], 41, 10, literal_free=True) or []] == [
        r"[a-z]{4}\.[a-z]{4}\d{2}@example\.com",
        r"[a-z]{4}\.[a-z]{4}\d{2}@[a-z]{4}\.[a-z]{4}",
    ]
    assert [p.regex for p in patterns_for([domain], 30, 10, literal_free=True, domains=False) or []] == [
        r"[a-z]{4}\.[a-z]{4}\d{2}@[a-z]{7}\.[a-z]{3}"
    ]


@pytest.mark.spark
def test_email_domains_are_literal_only_when_k_safe_and_not_policy_covered(spark: SparkSession) -> None:
    rows = [(f"user{i:03d}.name@example.com",) for i in range(60)] + [(f"user{i:03d}.name@x{i}.org",) for i in range(5)]
    df = spark.createDataFrame(rows, "email string")
    privacy = PrivacyPolicy(min_value_count=10)

    profile = profile_dataframe("t", df, privacy=privacy)
    policy = PiiPolicy(columns={"t.email": PiiRule(action=PiiAction.KEEP)})
    covered = profile_dataframe("t", df, privacy=privacy, detect_pii=False, pii_policy=policy)

    assert [p.regex for p in _strings(profile, "email")] == [r"[a-z]{4}\d{3}\.[a-z]{4}@example\.com"]
    assert [p.regex for p in _strings(covered, "email")] == [r"[a-z]{4}\d{3}\.[a-z]{4}@[a-z]{7}\.[a-z]{3}"]


@pytest.mark.spark
def test_only_columns_that_can_get_patterns_are_counted(spark: SparkSession) -> None:
    rows = [(f"ABC-{i:06d}", "red" if i % 2 else "blue", f"{i % 90000 + 10000:05d}", None) for i in range(200)]
    df = spark.createDataFrame(rows, "sku string, color string, zip string, empty string")
    profile = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    columns = {c.name: c for c in profile.tables[0].columns}

    assert patterns.levels_for(columns["sku"], 200, 10) == (FINE, COARSE, DOMAIN)
    assert patterns.levels_for(columns["color"], 200, 10) == ()
    assert patterns.levels_for(columns["zip"], 200, 10) == (FINE, COARSE, SHORT, DOMAIN)
    assert patterns.levels_for(columns["empty"], 200, 10) == ()


@pytest.mark.spark
def test_python_shape_keys_match_spark(spark: SparkSession) -> None:
    values = [
        "ABC-1234",
        "0xDEADbeef00112233",
        "__init__99999999",
        "Grüße aus Köln 123456",
        "tab\there 12345678",
        "smile😀ABCDEFGHIJ",
        "x" * 300,
        "",
        "a.b;c,d|1234567",
        "12345",
        "CA",
        "CAL",
        "1234",
        "a" * 300,
        "x-" * 30,
        "Ab1",
        "12-34",
        "first.last42@example.com",
        "a@b@example.com",
        "user@exa mple.com",
        "user@",
    ]
    df = spark.createDataFrame([(v,) for v in values], "v string")
    levels = (FINE, COARSE, SHORT, DOMAIN)
    keys = df.select(*(patterns._key(df["v"], level, 10).alias(f"l{level}") for level in levels)).collect()

    for value, row in zip(values, keys, strict=True):
        assert [row[f"l{level}"] for level in levels] == [patterns._item(value, level, 10) for level in levels]


@pytest.mark.spark
def test_folded_and_fallback_shape_counts_give_the_same_profile(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = [f"{chr(65 + i % 26)}Q-{i:06d}" for i in range(200)] + ["red"] * 50 + ["blue"] * 40
    df = spark.createDataFrame([(v, f"{i:08x}") for i, v in enumerate(values)], "code string, hex string")

    folded = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))
    monkeypatch.setattr(spark_engine, "_fold_value_counts", lambda session: False)
    fallback = profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))

    assert [c.string for c in folded.tables[0].columns] == [c.string for c in fallback.tables[0].columns]
    assert _strings(folded, "code") and _strings(folded, "hex")


@pytest.mark.spark
def test_patterns_add_one_spark_job(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    df = spark.createDataFrame([(f"ABC-{i:06d}", f"{i:010d}") for i in range(100)], "sku string, ref string")
    tracker = spark.sparkContext.statusTracker()

    def jobs(group: str, run: Callable[[], object]) -> int:
        spark.sparkContext.setJobGroup(group, group)
        run()
        spark.sparkContext.setJobGroup("", "")
        return len(tracker.getJobIdsForGroup(group))

    def profile() -> object:
        return profile_dataframe("t", df, privacy=PrivacyPolicy(min_value_count=10))

    one_aggregate = jobs("one-aggregate", lambda: df.agg(F.count(F.lit(1))).collect())
    with_patterns = jobs("with-patterns", profile)
    monkeypatch.setattr(patterns, "sketch_shape_counts", lambda df, targets, k: {})
    assert jobs("without-patterns", profile) == with_patterns - one_aggregate
