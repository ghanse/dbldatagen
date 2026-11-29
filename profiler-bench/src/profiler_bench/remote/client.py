"""Databricks workspace client for remote fidelity (REST; no SDK dependency)."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from profiler_bench.catalog.real import Unavailable
from profiler_bench.remote.auth import resolve_host_token
from profiler_bench.remote.config import remote_section, volume_path


TIMEOUT = 120.0


@runtime_checkable
class DatabricksClient(Protocol):
    """Minimal workspace operations used by remote fidelity."""

    def ensure_schema_and_volumes(self, remote: Mapping[str, Any]) -> None:
        """Creates the catalog schema and wheels/runs volumes when absent."""

    def upload_file(self, local_path: Path, volume_path: str) -> None:
        """Uploads a local file to a Unity Catalog volume path."""

    def download_file(self, volume_path: str, local_path: Path) -> None:
        """Downloads a volume file to a local path."""

    def list_files(self, volume_dir: str) -> list[str]:
        """Returns file paths directly under a volume directory."""

    def delete_path(self, volume_path: str) -> None:
        """Deletes a volume file or directory tree."""

    def submit_run(self, payload: dict[str, Any]) -> str:
        """Submits a one-time multi-task job run; returns the run id."""

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Returns the jobs/runs/get payload for `run_id`."""

    def get_run_output(self, run_id: str) -> dict[str, Any]:
        """Returns the jobs/runs/get-output payload for a task run id."""

    def request_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Performs a workspace JSON REST call (used for UC catalog/table probes)."""


@dataclass
class RestDatabricksClient:
    """Workspace REST client using the profile/env credentials."""

    host: str
    token: str = field(repr=False)

    @classmethod
    def from_env(cls) -> RestDatabricksClient:
        """Builds a client from `DATABRICKS_*` or `PROFILER_BENCH_DATABRICKS_PROFILE`."""
        host, token = resolve_host_token()
        return cls(host=host, token=token)

    def ensure_schema_and_volumes(self, remote: Mapping[str, Any]) -> None:
        catalog, schema = str(remote["catalog"]), str(remote["schema"])
        self._ensure_schema(catalog, schema)
        for volume in (str(remote["wheels_volume"]), str(remote["runs_volume"])):
            self._ensure_volume(catalog, schema, volume)

    def upload_file(self, local_path: Path, volume_path: str) -> None:
        data = Path(local_path).read_bytes()
        parent = str(Path(volume_path).parent).replace("\\", "/")
        self._mkdirs_recursive(parent)
        self._put_bytes(f"/api/2.0/fs/files{volume_path}", data, overwrite=True)

    def download_file(self, volume_path: str, local_path: Path) -> None:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(self._get_bytes(f"/api/2.0/fs/files{volume_path}"))

    def list_files(self, volume_dir: str) -> list[str]:
        payload = self._json("GET", f"/api/2.0/fs/directories{volume_dir.rstrip('/')}")
        entries = payload.get("contents") or payload.get("files") or []
        paths: list[str] = []
        for entry in entries:
            name = entry.get("name") or entry.get("path")
            if not name:
                continue
            path = name if str(name).startswith("/") else f"{volume_dir.rstrip('/')}/{name}"
            if entry.get("is_directory") or entry.get("is_dir"):
                continue
            paths.append(path)
        return sorted(paths)

    def delete_path(self, volume_path: str) -> None:
        try:
            self._json("DELETE", f"/api/2.0/fs/directories{volume_path}", params={"recursive": "true"})
        except Unavailable:
            self._json("DELETE", f"/api/2.0/fs/files{volume_path}")

    def submit_run(self, payload: dict[str, Any]) -> str:
        result = self._json("POST", "/api/2.1/jobs/runs/submit", body=payload)
        run_id = result.get("run_id")
        if run_id is None:
            raise Unavailable(f"jobs/runs/submit returned no run_id: {result!r}")
        return str(run_id)

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self._json("GET", "/api/2.1/jobs/runs/get", params={"run_id": str(run_id)})

    def get_run_output(self, run_id: str) -> dict[str, Any]:
        return self._json("GET", "/api/2.1/jobs/runs/get-output", params={"run_id": str(run_id)})

    def request_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        return self._json(method, path, body=dict(body) if body is not None else None, params=params)

    def _ensure_schema(self, catalog: str, schema: str) -> None:
        try:
            self._json("GET", f"/api/2.1/unity-catalog/schemas/{catalog}.{schema}")
        except Unavailable as error:
            if "404" not in str(error) and "does not exist" not in str(error).lower():
                # Fall through to create on missing; re-raise other failures after create attempt.
                pass
            try:
                self._json(
                    "POST",
                    "/api/2.1/unity-catalog/schemas",
                    body={"catalog_name": catalog, "name": schema, "comment": "profiler-bench remote fidelity"},
                )
            except Unavailable as create_error:
                if "already exists" not in str(create_error).lower():
                    raise

    def _ensure_volume(self, catalog: str, schema: str, volume: str) -> None:
        full = f"{catalog}.{schema}.{volume}"
        try:
            self._json("GET", f"/api/2.1/unity-catalog/volumes/{full}")
            return
        except Unavailable:
            pass
        try:
            self._json(
                "POST",
                "/api/2.1/unity-catalog/volumes",
                body={
                    "catalog_name": catalog,
                    "schema_name": schema,
                    "name": volume,
                    "volume_type": "MANAGED",
                    "comment": "profiler-bench remote fidelity",
                },
            )
        except Unavailable as error:
            if "already exists" not in str(error).lower():
                raise

    def _mkdirs_recursive(self, directory: str) -> None:
        """Creates each nested path under an existing volume (Files API forbids a request body)."""
        parts = [part for part in directory.strip("/").split("/") if part]
        # /Volumes/<catalog>/<schema>/<volume>/...
        if len(parts) < 4 or parts[0] != "Volumes":
            raise Unavailable(f"expected a /Volumes/<catalog>/<schema>/<volume>/... path, got {directory!r}")
        for index in range(5, len(parts) + 1):
            self._mkdir("/" + "/".join(parts[:index]))

    def _mkdir(self, directory: str) -> None:
        try:
            self._json("PUT", f"/api/2.0/fs/directories{directory}", body=None)
        except Unavailable as error:
            if "already exists" in str(error).lower() or "RESOURCE_ALREADY_EXISTS" in str(error):
                return
            raise

    def _put_bytes(self, path: str, data: bytes, *, overwrite: bool) -> None:
        url = self.host + path + ("?overwrite=true" if overwrite else "")
        request = urllib.request.Request(
            url,
            data=data,
            method="PUT",
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/octet-stream"},
        )
        self._open(request)

    def _get_bytes(self, path: str) -> bytes:
        request = urllib.request.Request(
            self.host + path,
            method="GET",
            headers={"Authorization": f"Bearer {self.token}"},
        )
        with self._open(request) as response:
            return response.read()

    def _json(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        query = ""
        if params:
            query = "?" + "&".join(f"{key}={urllib.parse.quote(str(value))}" for key, value in params.items())
        request = urllib.request.Request(
            self.host + path + query,
            data=None if body is None else json.dumps(body).encode(),
            method=method,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        with self._open(request) as response:
            raw = response.read()
            if not raw:
                return {}
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise Unavailable(f"expected JSON object from {path}")
            return payload

    def _open(self, request: urllib.request.Request) -> http.client.HTTPResponse:
        try:
            return urllib.request.urlopen(request, timeout=TIMEOUT)  # type: ignore[no-any-return]
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            if error.code in (401, 403):
                raise Unavailable(
                    f"{self.host} rejected the request (HTTP {error.code}): {detail}"
                ) from error
            if error.code == 429 or error.code >= 500:
                raise Unavailable(f"{self.host} is unavailable (HTTP {error.code}): {detail}") from error
            raise Unavailable(
                f"{self.host} {request.get_method()} {request.full_url}: HTTP {error.code}: {detail}"
            ) from error
        except (OSError, http.client.HTTPException) as error:
            raise Unavailable(f"cannot reach {self.host}: {error}") from error


@dataclass
class FakeDatabricksClient:
    """In-memory client for unit tests."""

    files: dict[str, bytes] = field(default_factory=dict)
    runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    submitted: list[dict[str, Any]] = field(default_factory=list)
    schemas: set[str] = field(default_factory=set)
    volumes: set[str] = field(default_factory=set)
    _next_run_id: int = 1
    fail_submit: str | None = None
    auto_complete: bool = True
    task_result_files: dict[str, bytes] = field(default_factory=dict)

    def ensure_schema_and_volumes(self, remote: Mapping[str, Any]) -> None:
        catalog, schema = str(remote["catalog"]), str(remote["schema"])
        self.schemas.add(f"{catalog}.{schema}")
        for volume in (str(remote["wheels_volume"]), str(remote["runs_volume"])):
            self.volumes.add(f"{catalog}.{schema}.{volume}")
            root = volume_path(catalog, schema, volume)
            self.files.setdefault(f"{root}/.keep", b"")

    def upload_file(self, local_path: Path, volume_path: str) -> None:
        self.files[volume_path] = Path(local_path).read_bytes()

    def download_file(self, volume_path: str, local_path: Path) -> None:
        if volume_path not in self.files:
            raise Unavailable(f"missing volume file: {volume_path}")
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(self.files[volume_path])

    def list_files(self, volume_dir: str) -> list[str]:
        prefix = volume_dir.rstrip("/") + "/"
        return sorted(
            path
            for path in self.files
            if path.startswith(prefix) and "/" not in path[len(prefix) :] and not path.endswith("/.keep")
        )

    def delete_path(self, volume_path: str) -> None:
        prefix = volume_path.rstrip("/")
        for path in list(self.files):
            if path == prefix or path.startswith(prefix + "/"):
                del self.files[path]

    def submit_run(self, payload: dict[str, Any]) -> str:
        if self.fail_submit:
            raise Unavailable(self.fail_submit)
        run_id = str(self._next_run_id)
        self._next_run_id += 1
        self.submitted.append(payload)
        tasks = []
        for task in payload.get("tasks", []):
            task_run = {
                "task_key": task["task_key"],
                "state": {
                    "life_cycle_state": "TERMINATED",
                    "result_state": "SUCCESS",
                    "state_message": "",
                },
            }
            tasks.append(task_run)
        self.runs[run_id] = {
            "run_id": int(run_id),
            "state": {
                "life_cycle_state": "TERMINATED" if self.auto_complete else "RUNNING",
                "result_state": "SUCCESS" if self.auto_complete else None,
                "state_message": "",
            },
            "tasks": tasks,
            "start_time": 1_000,
            "end_time": 61_000 if self.auto_complete else 0,
            "setup_duration": 0,
            "execution_duration": 60_000 if self.auto_complete else 0,
            "cleanup_duration": 0,
        }
        for path, data in self.task_result_files.items():
            self.files[path] = data
        return run_id

    def get_run(self, run_id: str) -> dict[str, Any]:
        if run_id not in self.runs:
            raise Unavailable(f"unknown run_id {run_id}")
        return dict(self.runs[run_id])

    def get_run_output(self, run_id: str) -> dict[str, Any]:
        return {"metadata": self.get_run(run_id), "logs": "", "error": None}

    def request_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        del method, path, body, params
        return {}

    def complete(self, run_id: str, *, result_state: str = "SUCCESS") -> None:
        """Marks a previously submitted run terminated (for polling tests)."""
        run = self.runs[run_id]
        run["state"] = {
            "life_cycle_state": "TERMINATED",
            "result_state": result_state,
            "state_message": "",
        }
        run["end_time"] = int(time.time() * 1000)
        for task in run.get("tasks", []):
            task["state"] = {
                "life_cycle_state": "TERMINATED",
                "result_state": result_state,
                "state_message": "",
            }


def default_client() -> DatabricksClient:
    """Returns the REST client for the configured profile."""
    return RestDatabricksClient.from_env()


def default_remote_config(policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Returns remote settings from `policy` (or the pinned defaults)."""
    return remote_section(dict(policy) if policy else None)


def assert_wave_concurrency(tasks: Sequence[Mapping[str, Any]], cap: int) -> None:
    """Raises if task dependency waves ever schedule more than `cap` new clusters at once.

    Tasks without `depends_on` form wave 0. Each later wave's size is the number of tasks whose
    dependencies are all in earlier waves and that are not themselves earlier.
    """
    if cap < 1:
        raise ValueError("max_concurrent_clusters must be >= 1")
    pending = {task["task_key"]: {dep["task_key"] for dep in task.get("depends_on") or []} for task in tasks}
    done: set[str] = set()
    while pending:
        ready = [key for key, deps in pending.items() if deps <= done]
        if not ready:
            raise ValueError("task dependency cycle or missing dependency")
        if len(ready) > cap:
            raise AssertionError(f"wave schedules {len(ready)} clusters; cap is {cap}")
        for key in ready:
            done.add(key)
            del pending[key]
