"""PII detection precision (feature group ``pii_precision``, rsi-0029)."""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pyspark.sql import DataFrame, SparkSession

from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.model import ColumnProfile, Profile, Semantic, dump_profile, load_profile
from dbldatagen_profiler.model.profile import _is_generalized_pattern
from dbldatagen_profiler.pii.detect import analyze_table


pytestmark = [pytest.mark.spark, pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")]

# Flag-off profile of `_tables` written by the base revision 4d79a87 (before `pii_precision` existed), with the since
# graduated `numeric_fidelity` and `identifier_statistics` groups on, as they now are by default:
#   PYTHONPATH=<4d79a87 checkout>/profiler/src python profiler/tests/engines/test_pii_precision.py <output path>
BASE_PROFILE = Path(__file__).parent / "fixtures" / "pii_precision_base_4d79a87.json"

# The 20 values of TPC-DS customer_address.ca_street_type.
_STREET_TYPES = [
    *("Boulevard", "Pkwy", "Ave", "Ct.", "Cir.", "Way", "Drive", "Avenue", "ST", "Court"),
    *("Parkway", "RD", "Dr.", "Blvd", "Road", "Ln", "Circle", "Lane", "Wy", "Street"),
]
_HOUSE_NAMES = ["Rosewood", "Oakhaven", "Ivycroft", "Fairview", "Hillcrest", "Briarwood"]
_COLORS = ["lace", "snow", "sandy", "powder", "chocolate"]
_FIXED = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _formulation(index: int, rng: random.Random) -> str:
    """A 20-character code like TPC-DS ``i_formulation``: a color word and digits, no whitespace."""
    color = _COLORS[index % len(_COLORS)]
    if index % 2:
        return (color + "0" * 20)[:20]
    ssn = f"{rng.randint(100, 899)}{rng.randint(10, 99)}{rng.randint(1000, 9999)}"
    return (color + ssn + color[0] * 20)[:20]


def _repeated(values: list[str], rows: int) -> list[str]:
    return [values[index % len(values)] for index in range(rows)]


def _semantics(spark: SparkSession, name: str, values: list[str], *, precision: bool) -> Semantic | None:
    frame = spark.createDataFrame([(value,) for value in values], f"{name} string")
    return analyze_table(frame, precision=precision)[0].get(name)


def _classes(spark: SparkSession, name: str, values: list[str]) -> tuple[str | None, str | None]:
    off, on = (_semantics(spark, name, values, precision=flag) for flag in (False, True))
    return (off.pii_class.value if off else None), (on.pii_class.value if on else None)


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("ca_street_type", _repeated(_STREET_TYPES, 240)),
        ("street_suffix", _repeated(["st", "AVE", "Rd.", "blvd"], 200)),
        ("street_dir", _repeated(["N", "S", "E", "W", "NE", "sw", "North"], 210)),
    ],
)
def test_street_suffix_and_direction_columns_are_not_street_addresses(
    spark: SparkSession, name: str, values: list[str]
) -> None:
    assert _classes(spark, name, values) == ("street_address", None)


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("street_dir", _repeated(_HOUSE_NAMES, 240)),
        ("street_type", _repeated(["Ave", "St", "Rd", "Blvd", "Ln", "Ct", "Way", "Dr", "Pl", "Rosewood"], 200)),
    ],
    ids=["house-names", "ten-percent-outside-vocabulary"],
)
def test_component_named_columns_without_component_values_stay_addresses(
    spark: SparkSession, name: str, values: list[str]
) -> None:
    assert _classes(spark, name, values) == ("street_address", "street_address")


@pytest.mark.parametrize(
    ("name", "values", "off_class", "on_class"),
    [
        ("i_formulation", [_formulation(i, random.Random(i)) for i in range(200)], "free_text_pii", "other"),
        ("ssn_code", _repeated(["A123456789B", "C234567890D", "E345678901F"], 120), "free_text_pii", "other"),
        ("phone_code", _repeated(["A4155552671B", "C2125550199D"], 120), "free_text_pii", "other"),
        # Luhn validation ignores the wrapping letters, so this is a card number in both modes.
        ("card_code", _repeated(["X4532015112830366Y", "Z6011111111111117Q"], 120), "credit_card", "credit_card"),
    ],
)
def test_fixed_width_codes_with_pii_spans_are_literal_free_identifiers(
    spark: SparkSession, name: str, values: list[str], off_class: str, on_class: str
) -> None:
    off, on = (_semantics(spark, name, values, precision=flag) for flag in (False, True))
    assert off is not None and off.pii_class.value == off_class
    assert on is not None and on.pii_class.value == on_class and on.sensitivity.value == "direct_identifier"


@pytest.mark.parametrize(
    ("name", "values", "expected"),
    [
        ("ca_street_name", _repeated(["Main", "Oak", "Elm", "Pine", "Hill"], 200), "street_address"),
        ("ca_street_number", [str(100 + index % 7) for index in range(200)], "street_address"),
        ("street", _repeated(["Main", "Oak", "Elm", "Pine"], 200), "street_address"),
        ("address", [f"{index} Main St" for index in range(200)], "street_address"),
        ("street_address", ["1 Main St", "2 Oak Ave"], "street_address"),
        ("street_type", [f"{index % 9} Main St" for index in range(200)], "street_address"),
        ("full_name", ["Alice Example", "Bob Example"] * 50, "person_name"),
        ("first_name", ["Alice", "Bob", "Carol"] * 50, "person_name"),
        ("phone", ["+14155552671", "+12125550199"], "phone"),
        ("email", ["alice@example.com", "bob@example.org"], "email"),
        ("notes", ["contact alice@example.com today", "call +14155552671 tomorrow"], "free_text_pii"),
        (
            "comment",
            [f"order {index} shipped, call 415-555-{1000 + index} if late" for index in range(50)],
            "free_text_pii",
        ),
    ],
)
def test_genuine_personal_data_keeps_its_classification(
    spark: SparkSession, name: str, values: list[str], expected: str | None
) -> None:
    off, on = _classes(spark, name, values)
    assert off == on == expected


def _tables(spark: SparkSession) -> dict[str, DataFrame]:
    rng = random.Random(1)
    address = spark.createDataFrame(
        [
            (index, _STREET_TYPES[index % len(_STREET_TYPES)], _HOUSE_NAMES[index % len(_HOUSE_NAMES)], f"{index} Elm")
            for index in range(400)
        ],
        "ca_address_sk long, ca_street_type string, street_dir string, ca_address string",
    )
    item = spark.createDataFrame(
        [(index, _formulation(index, rng), ["A123456789B", "C234567890D"][index % 2]) for index in range(400)],
        "i_item_sk long, i_formulation string, ssn_code string",
    )
    return {"customer_address": address, "item": item}


def _profile(spark: SparkSession, features: list[str] | None) -> Profile:
    return profile_tables(_tables(spark), features=features).model_copy(update={"created_at": _FIXED})


def _column(profile: Profile, table: str, name: str) -> ColumnProfile:
    found = next(t for t in profile.tables if t.name == table)
    return next(c for c in found.columns if c.name == name)


def _without_runtime(text: str) -> str:
    """Profile JSON with the runtime metadata (engine version, creation time) replaced by fixed values.

    Every other field, including all table and column statistics, is compared exactly.
    """
    data = json.loads(text)
    data["engine"] = {"name": data["engine"]["name"], "version": "<runtime>"}
    data["created_at"] = "<runtime>"
    return json.dumps(data, indent=2)


def test_flag_off_matches_the_base_revision_byte_for_byte(spark: SparkSession) -> None:
    base = _without_runtime(BASE_PROFILE.read_text())
    assert _without_runtime(dump_profile(_profile(spark, None))) == base
    assert _without_runtime(dump_profile(_profile(spark, ["pii_precision"]))) != base


def test_flag_on_publishes_only_safe_statistics_and_validates_strictly(spark: SparkSession) -> None:
    text = dump_profile(_profile(spark, ["pii_precision"]))
    assert text == dump_profile(_profile(spark, ["pii_precision"]))
    on = load_profile(text, strict=True)
    k = on.privacy.min_value_count

    street = _column(on, "customer_address", "ca_street_type")
    assert street.semantic is None and street.string is not None
    published = {value.value: float(value.frequency) * 400 for value in street.string.top_values or []}
    assert set(published) == set(_STREET_TYPES)
    assert all(count >= k - 1e-9 for count in published.values())

    for name in ("street_dir", "ca_address"):
        column = _column(on, "customer_address", name)
        assert column.semantic is not None and column.semantic.pii_class.value == "street_address"
        assert column.string is not None and column.string.top_values is None

    for name in ("i_formulation", "ssn_code"):
        column = _column(on, "item", name)
        assert column.semantic is not None and column.semantic.sensitivity.value == "direct_identifier"
        assert column.string is not None and column.string.top_values is None
        assert not column.literals()
        assert all(_is_generalized_pattern(pattern.regex) for pattern in column.string.patterns or [])
    formulation = _column(on, "item", "i_formulation").string
    assert formulation is not None and formulation.patterns


@pytest.mark.parametrize(
    ("values", "published", "hidden"),
    [
        (["N"] * 950 + ["123 Main St"] * 50, {"N"}, "Main"),
        (["St"] * 500 + ["Ave"] * 470 + ["Rosewood"] * 30, {"St", "Ave"}, "Rosewood"),
    ],
    ids=["five-percent-addresses", "off-vocabulary-value-above-k"],
)
def test_relaxed_component_column_publishes_only_vocabulary_values(
    spark: SparkSession, values: list[str], published: set[str], hidden: str
) -> None:
    frame = spark.createDataFrame(
        [(index, value) for index, value in enumerate(values)], "ca_address_sk long, street_dir string"
    )
    profile = profile_tables({"customer_address": frame}, features=["pii_precision"])
    text = dump_profile(profile)
    column = _column(load_profile(text, strict=True), "customer_address", "street_dir")
    assert column.semantic is None and column.string is not None
    assert {item.value for item in column.string.top_values or []} == published
    assert column.string.patterns is None
    assert hidden not in text


if __name__ == "__main__":
    session = SparkSession.builder.master("local[2]").config("spark.sql.session.timeZone", "UTC").getOrCreate()
    Path(sys.argv[1]).write_text(dump_profile(_profile(session, ["numeric_fidelity", "identifier_statistics"])))
