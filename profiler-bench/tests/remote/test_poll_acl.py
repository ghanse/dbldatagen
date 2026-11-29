"""Polling tolerates temporary IP-ACL 401/403 instead of abandoning the run."""

from __future__ import annotations

from typing import Any

import pytest

from profiler_bench.catalog.real import Unavailable
from profiler_bench.remote.run import _is_transient_acl_error, _poll_run


class _FlakyAclClient:
    def __init__(self, failures: int = 2) -> None:
        self.failures = failures
        self.calls = 0

    def get_run(self, run_id: str) -> dict[str, Any]:
        del run_id
        self.calls += 1
        if self.calls <= self.failures:
            raise Unavailable("https://example rejected the request (HTTP 403): IP access list")
        return {
            "run_id": 1,
            "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"},
            "tasks": [],
        }


def test_is_transient_acl_error_matches_403_bodies() -> None:
    assert _is_transient_acl_error(Unavailable("host rejected the request (HTTP 403): blocked"))
    assert _is_transient_acl_error(Unavailable("HTTP 401: unauthorized"))
    assert not _is_transient_acl_error(Unavailable("host is unavailable (HTTP 500): boom"))


def test_poll_run_retries_through_temporary_403(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("profiler_bench.remote.run.time.sleep", sleeps.append)
    client = _FlakyAclClient(failures=2)
    run = _poll_run(client, "99", timeout_s=60.0, poll_s=0.01)  # type: ignore[arg-type]
    assert run["state"]["life_cycle_state"] == "TERMINATED"
    assert client.calls == 3
    assert sleeps  # backed off at least once on ACL errors
