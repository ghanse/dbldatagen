"""Dataset registry, scale tiers, and in-memory generation."""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import pyarrow as pa

from profiler_bench.catalog import gen, manifest
from profiler_bench.catalog.gen import STRUCTURE, Rng, rng_factory
from profiler_bench.catalog.manifest import Column, ForeignKey, Manifest, Table


TIERS: dict[str, int] = {"xs": 5_000, "r": 25_000, "s": 100_000, "m": 2_000_000}
TIER_FILES: dict[str, int] = {"xs": 1, "r": 2, "s": 4, "m": 16}
DEFAULT_TIER = "s"
FINGERPRINT_PACKAGES = ("numpy", "pandas", "pyarrow", "pyspark")


class Build(NamedTuple):
    """Output of a dataset generator.

    Attributes:
        tables: Generated tables by name.
        truth: Planted structure of every table; `type` and `row_count` are filled in afterwards.
        foreign_keys: Foreign keys between the tables.
    """

    tables: dict[str, pa.Table]
    truth: list[Table]
    foreign_keys: list[ForeignKey]


@dataclass(frozen=True)
class Dataset:
    """Catalog entry.

    Attributes:
        name: Dataset name.
        description: What the dataset exercises.
        build: Generator taking the tier's base row count, the row stream factory (sample seed), and the
            structure stream factory (structure seed). Everything the manifest declares, including
            vocabularies, value rank orders, and generating parameters, comes from the structure streams
            or constants, so the manifest depends only on the structure seed and the tier.
        sizes: Expected row count of each table for a base row count, without generating data.
            Counts are exact for deterministic tables and expectations for random ones.
        dp_unit_columns: Per-table columns sharing one privacy-unit domain.
        max_rows_per_unit: Public contribution cap for those tables.
    """

    name: str
    description: str
    build: Callable[[int, Rng, Rng], Build]
    sizes: Callable[[int], dict[str, float]] | None = None
    dp_unit_columns: dict[str, str] | None = None
    max_rows_per_unit: int | None = None

    def fingerprint(self, tier: str = DEFAULT_TIER) -> str:
        """Returns a hash of the generator source, the shared catalog code, and the library versions.

        The fingerprint is part of the cache key, so editing a generator or upgrading numpy, pandas,
        pyarrow, or pyspark invalidates the cache. Adding a tier does not change xs/s/m fingerprints:
        the hashed registry payload keeps the pre-`r` tier tables, and only new tiers append their own
        `(rows, files)` after that payload.
        """
        if tier not in TIERS:
            raise KeyError(f"unknown tier {tier!r}; expected one of {sorted(TIERS)}")
        sources = [inspect.getsourcefile(self.build), gen.__file__, manifest.__file__]
        digest = hashlib.sha256()
        for source in sources:
            digest.update(Path(str(source)).read_bytes())
        digest.update(_registry_fingerprint_bytes())
        if tier not in _LEGACY_TIERS:
            digest.update(f"tier={tier};rows={TIERS[tier]};files={TIER_FILES[tier]}\n".encode())
        for package in FINGERPRINT_PACKAGES:
            digest.update(f"{package}=={_package_version(package)}\n".encode())
        return digest.hexdigest()[:16]


def generate(
    dataset: Dataset,
    tier: str,
    seed: int,
    sample_seed: int | None = None,
    *,
    base_rows: int | None = None,
) -> tuple[dict[str, pa.Table], Manifest]:
    """Generates a dataset in memory and returns its tables with the completed manifest.

    Args:
        dataset: Catalog entry.
        tier: Scale tier name.
        seed: Structure seed: generating parameters and vocabularies. Also the sample seed when
            `sample_seed` is None.
        sample_seed: Seed for the rows drawn from the structure.
        base_rows: Base row count passed to the generator; defaults to `TIERS[tier]`. Privacy parts
            generate a larger pool (`TIERS[tier] * 3`) then split so each part stays near the tier size.

    Raises:
        KeyError: If `tier` is unknown.
        ValueError: If the declared columns do not match the generated tables, or `base_rows` is not positive.
    """
    if tier not in TIERS:
        raise KeyError(f"unknown tier {tier!r}; expected one of {sorted(TIERS)}")
    if base_rows is not None and base_rows <= 0:
        raise ValueError(f"base_rows must be positive; got {base_rows}")
    rows = seed if sample_seed is None else sample_seed
    build = dataset.build(
        TIERS[tier] if base_rows is None else base_rows,
        rng_factory(rows, dataset.name),
        rng_factory(seed, dataset.name, STRUCTURE),
    )
    if sorted(build.tables) != sorted(t.name for t in build.truth):
        raise ValueError(f"{dataset.name}: declared tables do not match generated tables")
    files = TIER_FILES[tier]
    truth = tuple(_complete(t, build.tables[t.name], files) for t in build.truth)
    result = Manifest(
        dataset=dataset.name,
        tier=tier,
        structure_seed=seed,
        description=dataset.description,
        tables=truth,
        foreign_keys=tuple(build.foreign_keys),
        dp_unit_columns=dict(dataset.dp_unit_columns or {}),
        max_rows_per_unit=dataset.max_rows_per_unit,
    )
    return build.tables, result


def _complete(table: Table, data: pa.Table, files: int) -> Table:
    if [c.name for c in table.columns] != data.column_names:
        raise ValueError(f"{table.name}: declared columns {[c.name for c in table.columns]} != {data.column_names}")
    columns = tuple(_typed(c, data.schema.field(c.name).type) for c in table.columns)
    update = {"row_count": data.num_rows, "columns": columns, "files": min(files, max(1, data.num_rows))}
    return table.model_copy(update=update)


def _typed(column: Column, arrow_type: pa.DataType) -> Column:
    update: dict[str, object] = {"type": spark_type(arrow_type)}
    if pa.types.is_struct(arrow_type):
        names = [arrow_type.field(i).name for i in range(arrow_type.num_fields)]
        if [f.name for f in column.fields] != names:
            raise ValueError(f"{column.name}: declared fields do not match {names}")
        update["fields"] = tuple(_typed(f, arrow_type.field(f.name).type) for f in column.fields)
    elif pa.types.is_map(arrow_type):
        if column.key is None or column.value is None:
            raise ValueError(f"{column.name}: map columns declare key and value")
        update["key"] = _typed(column.key, arrow_type.key_type)
        update["value"] = _typed(column.value, arrow_type.item_type)
    elif pa.types.is_list(arrow_type):
        if column.element is None:
            raise ValueError(f"{column.name}: array columns declare element")
        update["element"] = _typed(column.element, arrow_type.value_type)
    return column.model_copy(update=update)


_SIMPLE_TYPES = {
    pa.bool_(): "boolean",
    pa.int8(): "tinyint",
    pa.int16(): "smallint",
    pa.int32(): "int",
    pa.int64(): "bigint",
    pa.float32(): "float",
    pa.float64(): "double",
    pa.string(): "string",
    pa.binary(): "binary",
    pa.date32(): "date",
}


def spark_type(arrow_type: pa.DataType) -> str:
    """Returns the Spark SQL type string Spark reports when reading `arrow_type` from parquet.

    Raises:
        ValueError: If the type is not used by the catalog.
    """
    if arrow_type in _SIMPLE_TYPES:
        return _SIMPLE_TYPES[arrow_type]
    if pa.types.is_decimal(arrow_type):
        return f"decimal({arrow_type.precision},{arrow_type.scale})"
    if pa.types.is_timestamp(arrow_type):
        return "timestamp" if arrow_type.tz else "timestamp_ntz"
    if pa.types.is_struct(arrow_type):
        fields = ",".join(f"{f.name}:{spark_type(f.type)}" for f in arrow_type)
        return f"struct<{fields}>"
    if pa.types.is_map(arrow_type):
        return f"map<{spark_type(arrow_type.key_type)},{spark_type(arrow_type.item_type)}>"
    if pa.types.is_list(arrow_type):
        return f"array<{spark_type(arrow_type.value_type)}>"
    raise ValueError(f"unsupported Arrow type {arrow_type}")


# fingerprint-payload-end
# Code below is omitted from the registry fingerprint payload so adding tiers / rewiring
# fingerprint() cannot invalidate existing xs/s/m catalog caches.

_LEGACY_TIERS = frozenset({"xs", "s", "m"})
_LEGACY_TIERS_ASSIGN = 'TIERS: dict[str, int] = {"xs": 5_000, "s": 100_000, "m": 2_000_000}'
_LEGACY_TIER_FILES_ASSIGN = 'TIER_FILES: dict[str, int] = {"xs": 1, "s": 4, "m": 16}'
_FINGERPRINT_PAYLOAD_END = "\n# fingerprint-payload-end\n"
_LEGACY_FINGERPRINT_METHOD = '''    def fingerprint(self) -> str:
        """Returns a hash of the generator source, the shared catalog code, and the library versions.

        The fingerprint is part of the cache key, so editing a generator or upgrading numpy, pandas,
        pyarrow, or pyspark invalidates the cache.
        """
        sources = [inspect.getsourcefile(self.build), gen.__file__, manifest.__file__, __file__]
        digest = hashlib.sha256()
        for source in sources:
            digest.update(Path(str(source)).read_bytes())
        for package in FINGERPRINT_PACKAGES:
            digest.update(f"{package}=={version(package)}\\n".encode())
        return digest.hexdigest()[:16]
'''


def _package_version(package: str) -> str:
    """Returns a package version, including DBR's metadata-free built-in PySpark."""
    import importlib  # noqa: PLC0415
    from importlib.metadata import PackageNotFoundError  # noqa: PLC0415

    try:
        return version(package)
    except PackageNotFoundError:
        if package != "pyspark":
            raise
        return str(importlib.import_module("pyspark").__version__)


def _registry_fingerprint_bytes() -> bytes:
    """Returns this module's bytes as hashed for fingerprints (pre-`r` tier tables, legacy method)."""
    import re  # noqa: PLC0415

    text = Path(__file__).read_text(encoding="utf-8")
    if _FINGERPRINT_PAYLOAD_END not in text:
        raise RuntimeError("registry fingerprint marker missing")
    text = text.split(_FINGERPRINT_PAYLOAD_END, 1)[0].rstrip() + "\n"
    text = re.sub(r"^TIERS: dict\[str, int\] = \{.*\}$", _LEGACY_TIERS_ASSIGN, text, count=1, flags=re.M)
    text = re.sub(r"^TIER_FILES: dict\[str, int\] = \{.*\}$", _LEGACY_TIER_FILES_ASSIGN, text, count=1, flags=re.M)
    text = re.sub(
        r"    def fingerprint\(self.*?\n        return digest\.hexdigest\(\)\[:16\]\n\n",
        lambda _match: _LEGACY_FINGERPRINT_METHOD + "\n",
        text,
        count=1,
        flags=re.S,
    )
    return text.encode()
