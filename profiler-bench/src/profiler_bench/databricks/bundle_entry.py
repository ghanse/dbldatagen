"""Minimal bundle shim that dispatches into the immutable harness wheel."""

# Imports from the harness wheel intentionally follow task-scoped activation.
# ruff: noqa: PLC0415

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


TASK_SITE_ENV = "PROFILER_BENCH_TASK_SITE"
INSTALLED_ROLE_ENV = "PROFILER_BENCH_INSTALLED_ROLE"
INSTALLED_PROFILER_SHA_ENV = "PROFILER_BENCH_INSTALLED_PROFILER_SHA256"
TASK_ROOT = Path("/local_disk0/profiler-bench-task-envs")
TASK_PACKAGE_PREFIXES = ("profiler_bench", "dbldatagen_profiler")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _argument(argv: list[str], name: str) -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(name, required=True)
    known, _ = parser.parse_known_args(argv)
    return str(getattr(known, name.removeprefix("--").replace("-", "_")))


def _profiler_wheel(argv: list[str]) -> tuple[str, str, str]:
    command = argv[0] if argv else ""
    if command == "run-fidelity-cell":
        role = _argument(argv, "--cell").split("|", 1)[0]
        prefix = "baseline" if role == "baseline" else "candidate"
        return role, _argument(argv, f"--{prefix}-profiler-wheel"), _argument(
            argv, f"--{prefix}-profiler-wheel-sha256"
        )
    if command == "run-speed-position":
        experiment_id = _argument(argv, "--experiment-id")
        position = int(_argument(argv, "--position"))
        order = (
            ("baseline", "candidate")
            if int(hashlib.sha256(experiment_id.encode()).hexdigest(), 16) % 2 == 0
            else ("candidate", "baseline")
        )
        role = order[position]
        return role, _argument(argv, f"--{role}-profiler-wheel"), _argument(
            argv, f"--{role}-profiler-wheel-sha256"
        )
    return "profiler", _argument(argv, "--profiler-wheel"), _argument(argv, "--profiler-wheel-sha256")


def _activate(wheels: list[tuple[str, str]]) -> tuple[Path, Path]:
    root = TASK_ROOT
    root.mkdir(parents=True, exist_ok=True)
    task_root = Path(tempfile.mkdtemp(prefix="task-", dir=root))
    try:
        environment = task_root / "site"
        local_wheels = task_root / "wheels"
        environment.mkdir()
        local_wheels.mkdir()
        copies = []
        for wheel, expected_sha256 in wheels:
            local = local_wheels / Path(wheel).name
            shutil.copyfile(wheel, local)
            actual_sha256 = _sha256(local)
            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    f"wheel SHA-256 does not match submitted identity: {Path(wheel).name} "
                    f"expected={expected_sha256} actual={actual_sha256}"
                )
            copies.append(str(local))
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--target", str(environment), "--no-deps", *copies],
            check=True,
        )
        sys.path.insert(0, str(environment))
        os.environ[TASK_SITE_ENV] = str(environment)
        importlib.invalidate_caches()
        return task_root, environment
    except BaseException:
        shutil.rmtree(task_root, ignore_errors=True)
        raise


def _verify_shim(wheel_shim_file: str) -> None:
    executed_shim_file = _verify_shim.__code__.co_filename
    if _sha256(executed_shim_file) != _sha256(wheel_shim_file):
        raise RuntimeError("bundle shim differs from the immutable harness wheel")


def _purge_preloaded_task_packages() -> None:
    """Force task imports to resolve from the freshly installed wheel site."""
    for name in tuple(sys.modules):
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in TASK_PACKAGE_PREFIXES):
            del sys.modules[name]


def main(argv: list[str] | None = None) -> int:
    effective = list(sys.argv[1:] if argv is None else argv)
    harness_wheel = _argument(effective, "--harness-wheel")
    harness_sha = _argument(effective, "--harness-wheel-sha256")
    profiler_role, profiler_wheel, profiler_sha = _profiler_wheel(effective)
    task_root, environment = _activate([(harness_wheel, harness_sha), (profiler_wheel, profiler_sha)])
    try:
        os.environ[INSTALLED_ROLE_ENV] = profiler_role
        os.environ[INSTALLED_PROFILER_SHA_ENV] = profiler_sha
        _purge_preloaded_task_packages()
        wheel_shim = importlib.import_module("profiler_bench.databricks.bundle_entry")
        if not Path(str(wheel_shim.__file__)).resolve().is_relative_to(environment.resolve()):
            raise RuntimeError(f"immutable harness shim escaped task environment: {wheel_shim.__file__}")
        _verify_shim(str(wheel_shim.__file__))
        from profiler_bench.databricks.task import main as task_main

        return task_main(effective)
    finally:
        if str(environment) in sys.path:
            sys.path.remove(str(environment))
        os.environ.pop(TASK_SITE_ENV, None)
        os.environ.pop(INSTALLED_ROLE_ENV, None)
        os.environ.pop(INSTALLED_PROFILER_SHA_ENV, None)
        shutil.rmtree(task_root, ignore_errors=True)


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        raise RuntimeError(f"bundle task failed with exit code {exit_code}")
