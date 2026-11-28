"""Build and upload profiler / profiler-bench wheels for a fidelity role."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from profiler_bench.remote.client import DatabricksClient
from profiler_bench.remote.config import wheels_root


PACKAGE_DIRS = (
    ("dbldatagen-profiler", "profiler"),
    ("dbldatagen-profiler-bench", "profiler-bench"),
)


def build_wheels(worktree: Path, out_dir: Path) -> list[Path]:
    """Builds profiler and profiler-bench wheels from `worktree` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.glob("*.whl"):
        existing.unlink()
    for _name, relative in PACKAGE_DIRS:
        package_root = Path(worktree).resolve() / relative
        if not package_root.is_dir():
            raise FileNotFoundError(f"missing package root {package_root}")
        command = ["uv", "build", "--wheel", "--out-dir", str(out_dir), str(package_root)]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"uv build failed for {package_root}: {result.stderr or result.stdout}")
    wheels = sorted(out_dir.glob("*.whl"))
    if len(wheels) < 2:
        raise RuntimeError(
            f"expected profiler and profiler-bench wheels in {out_dir}, found {[p.name for p in wheels]}"
        )
    return wheels


def upload_role_wheels(
    client: DatabricksClient,
    *,
    worktree: Path,
    remote: dict[str, Any],
    experiment_id: str,
    role: str,
) -> list[str]:
    """Builds wheels for `role` and uploads them; returns volume paths of the wheels."""
    root = wheels_root(remote, experiment_id, role)
    with tempfile.TemporaryDirectory(prefix=f"rsi-wheels-{role}-") as tmp:
        wheels = build_wheels(worktree, Path(tmp))
        uploaded: list[str] = []
        for wheel in wheels:
            dest = f"{root}/{wheel.name}"
            client.upload_file(wheel, dest)
            uploaded.append(dest)
        return uploaded


def upload_experiment_wheels(
    client: DatabricksClient,
    *,
    baseline_worktree: Path,
    candidate_worktree: Path,
    remote: dict[str, Any],
    experiment_id: str,
    control: bool,
) -> dict[str, list[str]]:
    """Uploads wheels for baseline and candidate (candidate reuses baseline when control)."""
    baseline = upload_role_wheels(
        client,
        worktree=baseline_worktree,
        remote=remote,
        experiment_id=experiment_id,
        role="baseline",
    )
    if control or Path(candidate_worktree).resolve() == Path(baseline_worktree).resolve():
        # Copy baseline wheel bytes under the candidate role prefix for a stable library path.
        candidate: list[str] = []
        root = wheels_root(remote, experiment_id, "candidate")
        with tempfile.TemporaryDirectory(prefix="rsi-wheels-copy-") as tmp:
            tmp_path = Path(tmp)
            for path in baseline:
                name = Path(path).name
                local = tmp_path / name
                client.download_file(path, local)
                dest = f"{root}/{name}"
                client.upload_file(local, dest)
                candidate.append(dest)
        return {"baseline": baseline, "candidate": candidate}
    return {
        "baseline": baseline,
        "candidate": upload_role_wheels(
            client,
            worktree=candidate_worktree,
            remote=remote,
            experiment_id=experiment_id,
            role="candidate",
        ),
    }


def cleanup_wheels_dir(path: Path) -> None:
    """Removes a temporary local wheel directory if it exists."""
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
