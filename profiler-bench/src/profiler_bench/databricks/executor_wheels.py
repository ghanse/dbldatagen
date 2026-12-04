"""Executor-side verification for task-scoped wheel artifacts."""

from __future__ import annotations

import hashlib
import importlib
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pandas as pd


def package_hash(archive: str | Path, module_name: str) -> str:
    """Hash one import package exactly as stored in a wheel-compatible archive."""
    prefix = f"{module_name.replace('.', '/')}/"
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive) as wheel:
        members = sorted(name for name in wheel.namelist() if name.startswith(prefix) and not name.endswith("/"))
        if not members:
            raise RuntimeError(f"archive has no package {module_name}: {archive}")
        for name in members:
            digest.update(name.encode())
            digest.update(b"\0")
            digest.update(wheel.read(name))
    return digest.hexdigest()


def _module_archive(module_file: str) -> Path:
    normalized = module_file.replace("\\", "/")
    marker = ".zip/"
    if marker not in normalized:
        raise RuntimeError(f"executor module did not load from a task artifact: {module_file}")
    return Path(normalized.split(marker, 1)[0] + ".zip")


def verify_executor_imports(batches: Iterator[pd.DataFrame], *, expected: dict[str, str]) -> Iterator[pd.DataFrame]:
    """Reload task packages and return their archive hashes from a Spark worker."""
    for _batch in batches:
        rows: list[dict[str, str]] = []
        for module_name, expected_hash in expected.items():
            for loaded in tuple(sys.modules):
                if loaded == module_name or loaded.startswith(f"{module_name}."):
                    del sys.modules[loaded]
            importlib.invalidate_caches()
            module = importlib.import_module(module_name)
            module_file = str(getattr(module, "__file__", ""))
            archive = _module_archive(module_file)
            rows.append(
                {
                    "module": module_name,
                    "expected_hash": expected_hash,
                    "actual_hash": package_hash(archive, module_name),
                    "archive": archive.name,
                }
            )
        yield pd.DataFrame(rows)
