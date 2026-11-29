"""Unit tests for Databricks CLI binary resolution (no workspace calls)."""

from __future__ import annotations

from pathlib import Path

import pytest

from profiler_bench.catalog.real import Unavailable
from profiler_bench.remote import auth


def test_databricks_cli_prefers_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = tmp_path / "databricks"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PROFILER_BENCH_DATABRICKS_CLI", str(fake))
    assert auth.databricks_cli() == str(fake)


def test_databricks_cli_prefers_homebrew_over_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    homebrew = tmp_path / "opt" / "homebrew" / "bin" / "databricks"
    homebrew.parent.mkdir(parents=True)
    homebrew.write_text("#!/bin/sh\n")
    homebrew.chmod(0o755)
    monkeypatch.setattr(auth, "_CLI_CANDIDATES", (str(homebrew),))
    monkeypatch.delenv("PROFILER_BENCH_DATABRICKS_CLI", raising=False)
    monkeypatch.setattr(auth.shutil, "which", lambda _name: "/usr/local/bin/databricks")
    assert auth.databricks_cli() == str(homebrew)


def test_databricks_cli_falls_back_to_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "_CLI_CANDIDATES", ("/nonexistent/databricks",))
    monkeypatch.delenv("PROFILER_BENCH_DATABRICKS_CLI", raising=False)
    monkeypatch.setattr(auth.shutil, "which", lambda _name: "/usr/local/bin/databricks")
    assert auth.databricks_cli() == "/usr/local/bin/databricks"


def test_databricks_cli_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "_CLI_CANDIDATES", ("/nonexistent/databricks",))
    monkeypatch.delenv("PROFILER_BENCH_DATABRICKS_CLI", raising=False)
    monkeypatch.setattr(auth.shutil, "which", lambda _name: None)
    with pytest.raises(Unavailable, match="Databricks CLI"):
        auth.databricks_cli()
