"""Workspace host and token resolution for the remote fidelity client."""

from __future__ import annotations

import configparser
import json
import os
import shutil
import subprocess
from pathlib import Path

from profiler_bench.catalog.real import Unavailable
from profiler_bench.remote.config import PROFILE_ENV


TIMEOUT = 120.0
CLI_ENV = "PROFILER_BENCH_DATABRICKS_CLI"
# Prefer the Homebrew CLI (v1.x has `auth login` / `auth token`). The older
# `/usr/local/bin/databricks` (0.x) does not and must not win via PATH.
_CLI_CANDIDATES = (
    "/opt/homebrew/bin/databricks",
    "/home/linuxbrew/.linuxbrew/bin/databricks",
)


def resolve_host_token() -> tuple[str, str]:
    """Returns `(host, token)` from env or `PROFILER_BENCH_DATABRICKS_PROFILE`.

    Raises:
        Unavailable: If host or token cannot be resolved.
    """
    host, token = os.environ.get("DATABRICKS_HOST"), os.environ.get("DATABRICKS_TOKEN")
    if host and token:
        return _normalize_host(host), token
    profile = os.environ.get(PROFILE_ENV) or os.environ.get("DATABRICKS_CONFIG_PROFILE") or "DEFAULT"
    return _normalize_host(host or _profile_host(profile)), token or _cli_token(profile)


def databricks_cli() -> str:
    """Returns the Databricks CLI binary path used for `auth token`.

    Order: ``PROFILER_BENCH_DATABRICKS_CLI``, then known Homebrew paths, then ``PATH``.
    """
    override = os.environ.get(CLI_ENV)
    if override:
        return override
    for candidate in _CLI_CANDIDATES:
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("databricks")
    if found:
        return found
    raise Unavailable(
        f"set DATABRICKS_TOKEN, or install the Databricks CLI v1+ "
        f"(expected one of {_CLI_CANDIDATES}, or `{CLI_ENV}`)"
    )


def _normalize_host(host: str) -> str:
    host = host.rstrip("/")
    return host if "://" in host else f"https://{host}"


def _profile_host(profile: str) -> str:
    config = configparser.ConfigParser()
    config.read(os.environ.get("DATABRICKS_CONFIG_FILE", Path.home() / ".databrickscfg"))
    if not config.has_option(profile, "host"):
        raise Unavailable(f"set DATABRICKS_HOST and DATABRICKS_TOKEN, or {PROFILE_ENV} to a profile with a host")
    return config.get(profile, "host")


def _cli_token(profile: str) -> str:
    command = [databricks_cli(), "auth", "token", "-p", profile]
    # Stale DATABRICKS_WORKSPACE_ID can make auth token fail against the wrong workspace.
    env = {key: value for key, value in os.environ.items() if key != "DATABRICKS_WORKSPACE_ID"}
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=TIMEOUT, check=False, env=env
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Unavailable(f"set DATABRICKS_TOKEN, or install the databricks CLI ({error})") from error
    if result.returncode != 0:
        reason = (result.stderr.strip().splitlines() or ["no output"])[-1]
        raise Unavailable(f"`databricks auth token` failed for the configured profile: {reason}")
    return str(json.loads(result.stdout)["access_token"])
