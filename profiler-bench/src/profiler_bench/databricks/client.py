"""Local bundle launcher: build, upload, deploy, run, poll, and download."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, cast


CLI = "/opt/homebrew/bin/databricks"
PROFILE = "gh-workspace-001"
VOLUME_ROOT = "/Volumes/gh_workspace_001/profiler_bench"
TERMINAL = {"TERMINATED", "SKIPPED", "INTERNAL_ERROR", "BLOCKED"}
COMPLETED = {"SUCCESS", "SUCCESS_WITH_FAILURES"}
BENCHMARK_TIMEOUT_S = 28800
DEFAULT_LANES = 3


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("DATABRICKS_WORKSPACE_ID", None)
    return env


def _run(
    command: list[str], *, cwd: Path | None = None, output: bool = False
) -> dict[str, Any] | list[dict[str, Any]] | None:
    completed = subprocess.run(command, cwd=cwd, env=_environment(), check=True, capture_output=output, text=True)
    return cast(dict[str, Any] | list[dict[str, Any]], json.loads(completed.stdout)) if output else None


def build_wheels(worktree: Path, destination: Path) -> dict[str, Path]:
    """Builds profiler and harness wheels with the caller's pinned uv."""
    destination.mkdir(parents=True, exist_ok=True)
    built: dict[str, Path] = {}
    for role, package in (("profiler", "profiler"), ("harness", "profiler-bench")):
        out = destination / role
        out.mkdir()
        _run(["uv", "build", "--wheel", "--out-dir", str(out), str(worktree / package)])
        wheels = list(out.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"expected one {role} wheel, got {wheels}")
        built[role] = wheels[0]
    return built


def wheel_path(wheel: Path) -> str:
    """Returns the immutable, content-addressed Volume path for a wheel."""
    return f"{VOLUME_ROOT}/wheels/sha256/{_sha256(wheel)}/{wheel.name}"


def _upload(local: Path) -> str:
    """Uploads a wheel to its content-addressed path; the CLI skips, never replaces, an existing file."""
    remote = wheel_path(local)
    _run([CLI, "fs", "mkdir", f"dbfs:{remote.rsplit('/', 1)[0]}", "--profile", PROFILE])
    _run([CLI, "fs", "cp", str(local), f"dbfs:{remote}", "--profile", PROFILE])
    return remote


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_new_experiment(experiment_id: str) -> None:
    """Refuses to mix a new run with artifacts already stored under this identity."""
    completed = subprocess.run(
        [CLI, "fs", "ls", f"dbfs:{VOLUME_ROOT}/runs/{experiment_id}", "--profile", PROFILE],
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        raise FileExistsError(f"experiment already exists: {experiment_id}")
    message = f"{completed.stdout}\n{completed.stderr}".lower()
    missing_markers = ("does not exist", "not found", "no such directory")
    if not any(marker in message for marker in missing_markers):
        raise RuntimeError(f"failed to check experiment path: {completed.stderr.strip() or completed.stdout.strip()}")


def bundle_target(lane: int) -> str:
    """Returns the bundle target that owns one lane's cluster, jobs, state, and files."""
    return f"lane-{lane}"


def deploy(bundle_root: Path, lane: int, deploy_id: str, variables: dict[str, str]) -> None:
    """Deploys one lane, syncing sources to a directory no other lane or deploy shares."""
    pairs = {**variables, "deploy_id": deploy_id}
    flags = [flag for name, value in pairs.items() for flag in ("--var", f"{name}={value}")]
    target = bundle_target(lane)
    _run([CLI, "bundle", "validate", "-t", target, "--profile", PROFILE, *flags], cwd=bundle_root)
    _run([CLI, "bundle", "deploy", "-t", target, "--profile", PROFILE, *flags], cwd=bundle_root)


def _lane_job_ids() -> dict[int, set[int]]:
    """Returns deployed benchmark/test job ids grouped by lane."""
    payload = _run([CLI, "jobs", "list", "--profile", PROFILE, "--output", "json"], output=True) or {}
    lanes: dict[int, set[int]] = {lane: set() for lane in range(1, DEFAULT_LANES + 1)}
    jobs = payload.get("jobs", []) if isinstance(payload, dict) else payload
    for job in jobs:
        name = str((job.get("settings") or {}).get("name", ""))
        match = re.search(r"dbldatagen-profiler-(?:benchmark|tests(?:-fast)?)-lane-([1-3])$", name)
        if match is not None:
            lanes[int(match.group(1))].add(int(job["job_id"]))
    return lanes


def busy_lanes() -> set[int]:
    """Returns lanes with an active benchmark or test run."""
    jobs = _lane_job_ids()
    payload = (
        _run(
            [CLI, "jobs", "list-runs", "--active-only", "--profile", PROFILE, "--output", "json"],
            output=True,
        )
        or {}
    )
    runs = payload.get("runs", []) if isinstance(payload, dict) else payload
    active_job_ids = {int(run["job_id"]) for run in runs if run.get("job_id") is not None}
    return {lane for lane, job_ids in jobs.items() if job_ids & active_job_ids}


def select_lane(requested: int | None) -> int:
    """Selects an idle lane, refusing an explicit busy or invalid lane."""
    if requested is not None and requested not in range(1, DEFAULT_LANES + 1):
        raise ValueError(f"lane must be between 1 and {DEFAULT_LANES}: {requested}")
    busy = busy_lanes()
    if requested is not None:
        if requested in busy:
            raise RuntimeError(f"lane {requested} is busy; refusing submission")
        return requested
    available = next((lane for lane in range(1, DEFAULT_LANES + 1) if lane not in busy), None)
    if available is None:
        raise RuntimeError("all benchmark lanes are busy; refusing submission")
    return available


def start(bundle_root: Path, lane: int, job: str, parameters: dict[str, str]) -> int:
    stream = io.StringIO()
    csv.writer(stream, lineterminator="").writerow(f"{name}={value}" for name, value in parameters.items())
    pairs = stream.getvalue()
    completed = subprocess.run(
        [CLI, "bundle", "run", "-t", bundle_target(lane), "--profile", PROFILE, job, "--no-wait", "--params", pairs],
        cwd=bundle_root,
        env=_environment(),
        check=True,
        capture_output=True,
        text=True,
    )
    output = completed.stdout + completed.stderr
    url_match = re.search(r"Run URL:\s*(https?://\S+)", output)
    match = re.search(r"/runs?/(\d+)", output)
    if match is None:
        raise RuntimeError(f"bundle run did not report a run id: {output}")
    run_id = int(match.group(1))
    print(output.strip(), flush=True)
    if url_match is not None:
        print(f"run_url={url_match.group(1)}", flush=True)
    return run_id


def poll(run_id: int, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    transient_since: float | None = None
    while time.monotonic() < deadline:
        try:
            payload = _run([CLI, "jobs", "get-run", str(run_id), "--profile", PROFILE, "--output", "json"], output=True)
            if not isinstance(payload, dict):
                raise RuntimeError(f"jobs get-run returned an invalid payload: {payload!r}")
            transient_since = None
        except subprocess.CalledProcessError:
            transient_since = transient_since or time.monotonic()
            if time.monotonic() - transient_since > 120:
                raise
            time.sleep(15)
            continue
        state = payload.get("state") or {}
        print(
            f"run_id={run_id} lifecycle={state.get('life_cycle_state')} result={state.get('result_state')}", flush=True
        )
        if state.get("life_cycle_state") in TERMINAL:
            if state.get("result_state") not in COMPLETED:
                raise RuntimeError(f"Databricks run {run_id} failed: {state}")
            return payload
        time.sleep(15)
    _run([CLI, "jobs", "cancel-run", str(run_id), "--profile", PROFILE])
    raise TimeoutError(f"Databricks run {run_id} exceeded {timeout_s}s and was cancelled")


def download(experiment_id: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    _run(
        [
            CLI,
            "fs",
            "cp",
            f"dbfs:{VOLUME_ROOT}/runs/{experiment_id}",
            str(destination),
            "--recursive",
            "--overwrite",
            "--profile",
            PROFILE,
        ]
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="profiler-bench-databricks")
    parser.add_argument("job", choices=("benchmark", "tests"))
    parser.add_argument("--baseline-worktree", type=Path, default=Path.cwd())
    parser.add_argument("--candidate-worktree", type=Path, default=Path.cwd())
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--proposal-type", default="accuracy")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--suite", choices=("synthetic", "real", "all"), default="synthetic")
    parser.add_argument("--tier", default="xs")
    parser.add_argument("--seeds", default="0")
    parser.add_argument(
        "--baseline-features",
        default="",
        help="Comma-separated profiler feature groups for the baseline build.",
    )
    parser.add_argument(
        "--candidate-features",
        default="",
        help="Comma-separated profiler feature groups for the candidate build.",
    )
    parser.add_argument("--timeout", type=float, default=BENCHMARK_TIMEOUT_S)
    parser.add_argument("--output", type=Path, default=Path("databricks-results"))
    parser.add_argument("--lane", type=int, default=None, help="lane 1-3; defaults to the first idle lane")
    parser.add_argument("--fast-only", action="store_true", help="tests job only: run the three fast runner shards")
    return parser.parse_args()


def _require_contiguous_seeds(seeds: str) -> None:
    """Reject seed lists that are not exactly 0..n-1 (evaluate keys by count)."""
    values = [int(seed) for seed in seeds.split(",") if seed != ""]
    if values != list(range(len(values))):
        raise ValueError(
            f"seeds must be contiguous 0..n-1 (got {seeds!r}); evaluate expects seed ids range(fidelity_seeds)"
        )


def main() -> int:
    args = _arguments()
    if args.fast_only and args.job != "tests":
        raise ValueError("--fast-only is valid only for the tests job")
    if args.job == "benchmark":
        _require_contiguous_seeds(args.seeds)
    lane = select_lane(args.lane)
    print(f"lane={lane}", flush=True)
    args.experiment_id = args.experiment_id or f"smoke-{time.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    if args.job == "benchmark":
        ensure_new_experiment(args.experiment_id)
    bundle_root = Path(__file__).resolve().parents[3]
    with tempfile.TemporaryDirectory(prefix="profiler-bench-wheels-") as temporary:
        temporary_path = Path(temporary)
        baseline = build_wheels(args.baseline_worktree.resolve(), temporary_path / "baseline")
        candidate = build_wheels(args.candidate_worktree.resolve(), temporary_path / "candidate")
        baseline_profiler = _upload(baseline["profiler"])
        candidate_profiler = _upload(candidate["profiler"])
        harness = _upload(baseline["harness"])
        baseline_sha = _sha256(baseline["profiler"])
        candidate_sha = _sha256(candidate["profiler"])
        harness_sha = _sha256(baseline["harness"])
        deploy(
            bundle_root,
            lane,
            f"{args.experiment_id}-{uuid.uuid4().hex[:8]}",
            {
                "baseline_profiler_wheel": baseline_profiler,
                "candidate_profiler_wheel": candidate_profiler,
                "harness_wheel": harness,
                "baseline_profiler_wheel_sha256": baseline_sha,
                "candidate_profiler_wheel_sha256": candidate_sha,
                "harness_wheel_sha256": harness_sha,
            },
        )
        parameters = (
            {
                "profiler_wheel": candidate_profiler,
                "profiler_wheel_sha256": candidate_sha,
                "harness_wheel": harness,
                "harness_wheel_sha256": harness_sha,
            }
            if args.job == "tests"
            else {
                "experiment_id": args.experiment_id,
                "baseline_profiler_wheel": baseline_profiler,
                "candidate_profiler_wheel": candidate_profiler,
                "harness_wheel": harness,
                "baseline_profiler_wheel_sha256": baseline_sha,
                "candidate_profiler_wheel_sha256": candidate_sha,
                "harness_wheel_sha256": harness_sha,
                "proposal_type": args.proposal_type,
                "datasets": args.datasets,
                "suite": args.suite,
                "tier": args.tier,
                "seeds": args.seeds,
                "baseline_features": args.baseline_features,
                "candidate_features": args.candidate_features,
            }
        )
        job = "tests_fast" if args.fast_only else args.job
        run_id = start(bundle_root, lane, job, parameters)
        result = (poll(run_id, args.timeout).get("state") or {}).get("result_state")
        if args.job == "benchmark":
            download(args.experiment_id, args.output / args.experiment_id)
    if result != "SUCCESS":
        print(f"run_id={run_id} result={result}: some tasks failed; the report marks missing samples", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
