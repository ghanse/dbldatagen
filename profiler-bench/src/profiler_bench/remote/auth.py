"""Workspace host and token resolution for the remote fidelity client."""

from __future__ import annotations

import configparser
import json
import os
import subprocess
from pathlib import Path

from profiler_bench.catalog.real import Unavailable
from profiler_bench.remote.config import PROFILE_ENV


TIMEOUT = 120.0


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
    command = ["databricks", "auth", "token", "-p", profile]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Unavailable(f"set DATABRICKS_TOKEN, or install the databricks CLI ({error})") from error
    if result.returncode != 0:
        reason = (result.stderr.strip().splitlines() or ["no output"])[-1]
        raise Unavailable(f"`databricks auth token` failed for the configured profile: {reason}")
    return str(json.loads(result.stdout)["access_token"])
