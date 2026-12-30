"""Databricks task isolation and immutable build identity."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import zipfile
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from profiler_bench.catalog import registry
from profiler_bench.databricks import bundle_entry, executor_wheels, task
from profiler_bench.databricks.task import _shared_profile_root, _verify_wheel_hashes, speed_order
from profiler_bench.evaluate.gates import _sample_completeness, expected_sample_keys, identical_profiler_builds


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_wheel_hashes_reject_overwritten_same_name(tmp_path: Path) -> None:
    profiler = tmp_path / "profiler.whl"
    harness = tmp_path / "harness.whl"
    profiler.write_bytes(b"first build")
    harness.write_bytes(b"frozen harness")
    submitted_profiler = _digest(profiler)
    submitted_harness = _digest(harness)
    profiler.write_bytes(b"different build under the same filename")

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _verify_wheel_hashes(str(profiler), submitted_profiler, str(harness), submitted_harness)


def _wheel(path: Path, module_name: str, source: bytes) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{module_name}/__init__.py", source)


def test_package_hash_covers_package_paths_and_contents(tmp_path: Path) -> None:
    first = tmp_path / "first.whl"
    second = tmp_path / "second.whl"
    _wheel(first, "dbldatagen_profiler", b"build = 1")
    _wheel(second, "dbldatagen_profiler", b"build = 2")

    assert executor_wheels.package_hash(first, "dbldatagen_profiler") != executor_wheels.package_hash(
        second, "dbldatagen_profiler"
    )


def test_verify_executor_imports_hashes_the_loaded_archive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    archive = tmp_path / "p17c_probe-abc.zip"
    _wheel(archive, "p17c_probe", b"build = 1")
    monkeypatch.syspath_prepend(str(archive))
    expected = executor_wheels.package_hash(archive, "p17c_probe")

    try:
        frames = list(
            executor_wheels.verify_executor_imports(iter([pd.DataFrame()]), expected={"p17c_probe": expected})
        )
    finally:
        sys.modules.pop("p17c_probe", None)

    assert frames[0].to_dict("records") == [
        {"module": "p17c_probe", "expected_hash": expected, "actual_hash": expected, "archive": archive.name}
    ]


def test_verify_executor_imports_rejects_module_outside_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    package = tmp_path / "p17c_loose" / "__init__.py"
    package.parent.mkdir()
    package.write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        with pytest.raises(RuntimeError, match="did not load from a task artifact"):
            list(executor_wheels.verify_executor_imports(iter([pd.DataFrame()]), expected={"p17c_loose": "x"}))
    finally:
        sys.modules.pop("p17c_loose", None)


class _VerificationFrame:
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = rows

    def mapInPandas(self, function: object, *, schema: str) -> _VerificationFrame:
        assert callable(function)
        assert "actual_hash" in schema
        return self

    def collect(self) -> list[dict[str, str]]:
        return self.rows


class _ClassicSpark:
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.added: list[str] = []
        self.rows = rows
        self.sparkContext = SimpleNamespace(addPyFile=self.added.append)

    def range(self, _count: int) -> _VerificationFrame:
        return _VerificationFrame(self.rows)


def test_ship_task_wheels_reuses_content_addressed_classic_pyfiles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    profiler = tmp_path / "profiler.whl"
    harness = tmp_path / "harness.whl"
    _wheel(profiler, "dbldatagen_profiler", b"profiler")
    _wheel(harness, "profiler_bench", b"harness")
    environment = tmp_path / "site"
    environment.mkdir()
    monkeypatch.setenv(task.TASK_SITE_ENV, str(environment))
    monkeypatch.setattr(task, "EXECUTOR_ARTIFACT_ROOT", tmp_path / "artifacts")
    expected = {
        "dbldatagen_profiler": executor_wheels.package_hash(profiler, "dbldatagen_profiler"),
        "profiler_bench": executor_wheels.package_hash(harness, "profiler_bench"),
    }
    rows = [
        {"module": module, "expected_hash": digest, "actual_hash": digest, "archive": f"{module}.zip"}
        for module, digest in expected.items()
    ]
    spark = _ClassicSpark(rows)

    task._ship_task_wheels(spark, str(profiler), str(harness))

    assert len(spark.added) == 2
    assert all(path.endswith(".zip") for path in spark.added)
    assert _digest(profiler) in Path(spark.added[0]).name
    assert _digest(harness) in Path(spark.added[1]).name

    other_task = _ClassicSpark(rows)
    monkeypatch.setenv(task.TASK_SITE_ENV, str(tmp_path / "other-site"))
    task._ship_task_wheels(other_task, str(profiler), str(harness))

    assert other_task.added == spark.added


def test_ship_task_wheels_separates_distinct_builds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.whl"
    candidate = tmp_path / "candidate.whl"
    harness = tmp_path / "harness.whl"
    _wheel(baseline, "dbldatagen_profiler", b"build = 'baseline'")
    _wheel(candidate, "dbldatagen_profiler", b"build = 'candidate'")
    _wheel(harness, "profiler_bench", b"harness")
    monkeypatch.setenv(task.TASK_SITE_ENV, str(tmp_path / "site"))
    monkeypatch.setattr(task, "EXECUTOR_ARTIFACT_ROOT", tmp_path / "artifacts")
    added: dict[str, list[str]] = {}
    for role, profiler in (("baseline", baseline), ("candidate", candidate)):
        rows = [
            {"module": module, "actual_hash": executor_wheels.package_hash(wheel, module), "archive": ""}
            for module, wheel in (("dbldatagen_profiler", profiler), ("profiler_bench", harness))
        ]
        spark = _ClassicSpark(rows)
        task._ship_task_wheels(spark, str(profiler), str(harness))
        added[role] = spark.added

    assert added["baseline"][0] != added["candidate"][0]
    assert Path(added["baseline"][0]).name == f"dbldatagen_profiler-{_digest(baseline)}.zip"
    assert Path(added["candidate"][0]).name == f"dbldatagen_profiler-{_digest(candidate)}.zip"
    assert added["baseline"][1] == added["candidate"][1]
    for role, profiler in (("baseline", baseline), ("candidate", candidate)):
        assert Path(added[role][0]).read_bytes() == profiler.read_bytes()


class _ConnectSpark:
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.added: tuple[tuple[str, ...], bool] | None = None
        self.rows = rows

    def addArtifacts(self, *paths: str, pyfile: bool) -> None:
        self.added = (paths, pyfile)

    def range(self, _count: int) -> _VerificationFrame:
        return _VerificationFrame(self.rows)


def test_ship_task_wheels_uses_connect_pyfile_artifacts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    profiler = tmp_path / "profiler.whl"
    harness = tmp_path / "harness.whl"
    _wheel(profiler, "dbldatagen_profiler", b"profiler")
    _wheel(harness, "profiler_bench", b"harness")
    environment = tmp_path / "site"
    environment.mkdir()
    monkeypatch.setenv(task.TASK_SITE_ENV, str(environment))
    monkeypatch.setattr(task, "EXECUTOR_ARTIFACT_ROOT", tmp_path / "artifacts")
    expected = {
        "dbldatagen_profiler": executor_wheels.package_hash(profiler, "dbldatagen_profiler"),
        "profiler_bench": executor_wheels.package_hash(harness, "profiler_bench"),
    }
    rows = [
        {"module": module, "actual_hash": digest, "archive": f"{module}.zip"} for module, digest in expected.items()
    ]
    spark = _ConnectSpark(rows)

    task._ship_task_wheels(spark, str(profiler), str(harness))

    assert spark.added is not None
    assert spark.added[1] is True
    assert len(spark.added[0]) == 2


def test_ship_task_wheels_rejects_executor_hash_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    profiler = tmp_path / "profiler.whl"
    harness = tmp_path / "harness.whl"
    _wheel(profiler, "dbldatagen_profiler", b"profiler")
    _wheel(harness, "profiler_bench", b"harness")
    environment = tmp_path / "site"
    environment.mkdir()
    monkeypatch.setenv(task.TASK_SITE_ENV, str(environment))
    monkeypatch.setattr(task, "EXECUTOR_ARTIFACT_ROOT", tmp_path / "artifacts")
    rows = [
        {"module": module, "actual_hash": "wrong", "archive": f"{module}.zip"}
        for module in ("dbldatagen_profiler", "profiler_bench")
    ]

    with pytest.raises(RuntimeError, match="executor package hash mismatch"):
        task._ship_task_wheels(_ClassicSpark(rows), str(profiler), str(harness))


def test_shared_profiles_are_keyed_by_build_hash(tmp_path: Path) -> None:
    first = _shared_profile_root(tmp_path, "baseline", "numeric", "a" * 64)
    second = _shared_profile_root(tmp_path, "baseline", "numeric", "b" * 64)
    flagged = _shared_profile_root(tmp_path, "baseline", "numeric", "a" * 64, {"numeric_fidelity"})

    assert first != second
    assert first != flagged
    assert first.parts[-3:] == ("a" * 64, "_", "numeric")
    assert flagged.parts[-3:] == ("a" * 64, "numeric_fidelity", "numeric")


def test_identical_builds_require_matching_features() -> None:
    digest = "a" * 64
    same_features = {
        "baseline": {"wheel_sha256": digest},
        "candidate": {"wheel_sha256": digest},
        "baseline_features": ["numeric_fidelity"],
        "candidate_features": ["numeric_fidelity"],
    }
    different_features = {
        **same_features,
        "candidate_features": ["identifier_statistics"],
    }
    assert identical_profiler_builds(same_features) is True
    assert identical_profiler_builds(different_features) is False


def test_speed_order_is_stable_and_can_reverse() -> None:
    assert speed_order("experiment-a") == speed_order("experiment-a")
    orders = {tuple(speed_order(f"experiment-{index}")) for index in range(20)}
    assert orders == {("baseline", "candidate"), ("candidate", "baseline")}


def test_installed_profiler_identity_rejects_shim_hash_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    experiment_id = "experiment-a"
    position = speed_order(experiment_id).index("candidate")
    args = argparse.Namespace(
        command="run-speed-position",
        experiment_id=experiment_id,
        position=str(position),
        baseline_profiler_wheel="baseline.whl",
        baseline_profiler_wheel_sha256="a" * 64,
        candidate_profiler_wheel="candidate.whl",
        candidate_profiler_wheel_sha256="b" * 64,
    )
    monkeypatch.setenv(task.INSTALLED_ROLE_ENV, "candidate")
    monkeypatch.setenv(task.INSTALLED_PROFILER_SHA_ENV, "a" * 64)

    with pytest.raises(RuntimeError, match="installed profiler SHA-256 mismatch"):
        task._installed_profiler_identity(args)


def test_installed_profiler_identity_rejects_wrong_speed_position_role(monkeypatch: pytest.MonkeyPatch) -> None:
    experiment_id = "experiment-a"
    expected_role = speed_order(experiment_id)[0]
    installed_role = "candidate" if expected_role == "baseline" else "baseline"
    args = argparse.Namespace(command="run-speed-position", experiment_id=experiment_id, position="0")
    monkeypatch.setenv(task.INSTALLED_ROLE_ENV, installed_role)
    monkeypatch.setenv(task.INSTALLED_PROFILER_SHA_ENV, "a" * 64)

    with pytest.raises(RuntimeError, match="installed profiler role mismatch"):
        task._installed_profiler_identity(args)


def test_bundle_speed_handoff_preserves_full_fidelity_sample_count() -> None:
    args = argparse.Namespace(seeds="", fidelity_seeds="0,1,2,3,4")
    fidelity_seed_count = task._fidelity_seed_count(args)
    run = {
        "datasets": ["edge"],
        "fidelity_tier": "s",
        "speed_tiers": ["s"],
        "speed_samples_effective": {"s": 1},
        "policy": {"fidelity_seeds": fidelity_seed_count},
    }
    expected = expected_sample_keys(run)
    speed = [
        {"kind": "speed", "role": role, "dataset": "edge", "tier": "s", "sample_index": index, "ok": True}
        for role in ("baseline", "candidate")
        for index in range(1)
    ]
    fidelity = [
        {"kind": "fidelity", "role": role, "dataset": "edge", "tier": "s", "seed": seed, "ok": True}
        for role in ("baseline", "candidate")
        for seed in range(5)
    ]

    assert _sample_completeness(speed, fidelity, expected).status == "pass"


class _Conf:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values

    def get(self, key: str) -> str:
        return self.values[key]


def _spark(*, active_jobs: list[int] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        conf=_Conf(
            {
                "spark.databricks.clusterUsageTags.clusterId": "cluster-1",
                "spark.databricks.clusterUsageTags.clusterName": "profiler-bench-lane-2-gh-workspace-001",
                "spark.databricks.job.runId": "42",
            }
        ),
        sparkContext=SimpleNamespace(statusTracker=lambda: SimpleNamespace(getActiveJobsIds=lambda: active_jobs or [])),
    )


def _install_workspace_client(monkeypatch: pytest.MonkeyPatch, runs: list[object]) -> None:
    sdk = SimpleNamespace(
        WorkspaceClient=lambda: SimpleNamespace(jobs=SimpleNamespace(list_runs=lambda **_kwargs: runs))
    )
    monkeypatch.setitem(sys.modules, "databricks.sdk", sdk)


def test_speed_isolation_ignores_current_run(monkeypatch: pytest.MonkeyPatch) -> None:
    current = SimpleNamespace(
        run_id=10,
        tasks=[SimpleNamespace(run_id=42, cluster_instance=SimpleNamespace(cluster_id="cluster-1"))],
    )
    _install_workspace_client(monkeypatch, [current])

    task._assert_speed_isolated(_spark())


def test_lane_identity_records_actual_cluster() -> None:
    assert task._lane_identity(_spark()) == {"lane": 2, "cluster_id": "cluster-1"}


def test_catalog_version_uses_builtin_pyspark_without_distribution_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_package: str) -> str:
        raise PackageNotFoundError(_package)

    monkeypatch.setattr(registry, "version", missing)
    monkeypatch.setattr(importlib, "import_module", lambda _package: SimpleNamespace(__version__="4.1.0"))

    assert registry._package_version("pyspark") == "4.1.0"


def test_speed_isolation_rejects_other_run(monkeypatch: pytest.MonkeyPatch) -> None:
    other = SimpleNamespace(
        run_id=11,
        tasks=[SimpleNamespace(run_id=43, cluster_instance=SimpleNamespace(cluster_id="cluster-1"))],
    )
    _install_workspace_client(monkeypatch, [other])

    with pytest.raises(RuntimeError, match="conflicting runs"):
        task._assert_speed_isolated(_spark())


def test_speed_isolation_ignores_active_run_on_other_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    other_lane = SimpleNamespace(
        run_id=11,
        tasks=[SimpleNamespace(run_id=43, cluster_instance=SimpleNamespace(cluster_id="cluster-2"))],
    )
    _install_workspace_client(monkeypatch, [other_lane])

    task._assert_speed_isolated(_spark())


def test_speed_isolation_rejects_interactive_spark_job(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_workspace_client(monkeypatch, [])

    with pytest.raises(RuntimeError, match="interactive Spark commands"):
        task._assert_speed_isolated(_spark(active_jobs=[7]))


def test_current_run_id_uses_dbutils_java_value(monkeypatch: pytest.MonkeyPatch) -> None:
    class JavaLong:
        def __str__(self) -> str:
            return "RunId(42)"

    current_run = SimpleNamespace(isDefined=lambda: True, get=lambda: JavaLong())
    context = SimpleNamespace(currentRunId=lambda: current_run)
    notebook = SimpleNamespace(getContext=lambda: context)
    dbutils_api = SimpleNamespace(notebook=lambda: notebook)
    entry_point = SimpleNamespace(getDbutils=lambda: dbutils_api)
    dbutils = SimpleNamespace(notebook=SimpleNamespace(entry_point=entry_point))
    shell = SimpleNamespace(user_ns={"dbutils": dbutils})
    monkeypatch.setitem(sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: shell))
    spark = SimpleNamespace(conf=_Conf({}))

    assert task._current_run_id(spark) == (42, "dbutils.currentRunId")


def test_shim_self_check_rejects_changed_bundle_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wheel_shim = tmp_path / "bundle_entry.py"
    wheel_shim.write_text("different")

    with pytest.raises(RuntimeError, match="shim differs"):
        bundle_entry._verify_shim(str(wheel_shim))


def test_purge_preloaded_task_packages_preserves_unrelated_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_task_packages = {
        name: module
        for name, module in sys.modules.items()
        if name == "profiler_bench"
        or name.startswith("profiler_bench.")
        or name == "dbldatagen_profiler"
        or name.startswith("dbldatagen_profiler.")
    }
    preloaded_bench = SimpleNamespace(__file__="/cluster/profiler_bench/__init__.py")
    preloaded_profiler = SimpleNamespace(__file__="/cluster/dbldatagen_profiler/__init__.py")
    unrelated = SimpleNamespace(__file__="/cluster/unrelated.py")
    monkeypatch.setitem(sys.modules, "profiler_bench.preloaded", preloaded_bench)
    monkeypatch.setitem(sys.modules, "dbldatagen_profiler.preloaded", preloaded_profiler)
    monkeypatch.setitem(sys.modules, "unrelated_preloaded", unrelated)

    try:
        bundle_entry._purge_preloaded_task_packages()

        assert "profiler_bench.preloaded" not in sys.modules
        assert "dbldatagen_profiler.preloaded" not in sys.modules
        assert sys.modules["unrelated_preloaded"] is unrelated
    finally:
        sys.modules.update(loaded_task_packages)


def test_activate_copies_wheels_and_prepends_isolated_site(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wheel = tmp_path / "package.whl"
    wheel.write_bytes(b"wheel bytes")
    monkeypatch.setattr(bundle_entry, "TASK_ROOT", tmp_path / "task-envs")

    def make_task_root(**_kwargs: object) -> str:
        path = tmp_path / "task"
        path.mkdir()
        return str(path)

    monkeypatch.setattr(bundle_entry.tempfile, "mkdtemp", make_task_root)
    captured: list[str] = []
    monkeypatch.setattr(
        bundle_entry.subprocess,
        "run",
        lambda command, **_kwargs: captured.extend(command),
    )

    task_root, environment = bundle_entry._activate([(str(wheel), _digest(wheel))])
    try:
        assert sys.path[0] == str(environment)
        assert str(task_root / "wheels" / wheel.name) in captured
        assert str(wheel) not in captured
    finally:
        sys.path.remove(str(environment))


def test_verify_task_wheels_rejects_module_outside_task_site(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    environment = tmp_path / "site"
    environment.mkdir()
    outside = tmp_path / "cluster-library" / "dbldatagen_profiler" / "__init__.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("")
    monkeypatch.setenv(task.TASK_SITE_ENV, str(environment))
    monkeypatch.setattr(task.importlib, "import_module", lambda _name: SimpleNamespace(__file__=str(outside)))

    with pytest.raises(RuntimeError, match="escaped task environment"):
        task._verify_task_wheels("profiler.whl", "harness.whl")


def test_parse_contiguous_seeds_rejects_non_zero_based_ids() -> None:
    assert task.parse_contiguous_seeds("0,1,2") == [0, 1, 2]
    with pytest.raises(ValueError, match=r"contiguous 0\.\.n-1"):
        task.parse_contiguous_seeds("5,6")
    with pytest.raises(ValueError, match=r"contiguous 0\.\.n-1"):
        task.parse_contiguous_seeds("0,2")
    with pytest.raises(ValueError, match=r"contiguous 0\.\.n-1"):
        task.fidelity_cell_lists("synthetic", "temporal", "1,2")


def test_fidelity_cell_lists_match_historical_five_seed_grid() -> None:
    light, heavy = task.fidelity_cell_lists("all", "", "0,1,2,3,4")

    assert {cell.split("|")[1] for cell in heavy} == set(task.HEAVY_DATASETS)
    assert not {cell.split("|")[1] for cell in light} & set(task.HEAVY_DATASETS)
    assert len(light) == 80 and len(heavy) == 20
    assert len(set(light + heavy)) == 100
    assert light[0] == "baseline|edge|0"
    assert light[-1] == "candidate|simulated_retail|4"
    assert heavy[0] == "baseline|tpcds_sf1|0"
    assert heavy[-1] == "candidate|wanderbricks|4"


def test_fidelity_cell_lists_expand_to_ten_seeds() -> None:
    light, heavy = task.fidelity_cell_lists("all", "", "0,1,2,3,4,5,6,7,8,9")

    assert len(light) == 160 and len(heavy) == 40
    assert "baseline|edge|9" in light
    assert "candidate|wanderbricks|9" in heavy
    assert all(int(cell.split("|")[2]) in range(10) for cell in light + heavy)


def test_fidelity_cell_lists_empty_heavy_when_suite_has_none() -> None:
    light, heavy = task.fidelity_cell_lists("synthetic", "", "0,1,2,3,4")

    assert heavy == []
    assert len(light) == 60
    assert {cell.split("|")[1] for cell in light}.isdisjoint(task.HEAVY_DATASETS)


def test_initialize_publishes_fidelity_cell_task_values(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    published: dict[str, object] = {}
    root = tmp_path / "exp"
    monkeypatch.setattr("profiler_bench.databricks.io.experiment_root", lambda _experiment_id: root)
    monkeypatch.setattr(task, "_spark", lambda: SimpleNamespace())
    monkeypatch.setattr(task, "_set_task_value", lambda _spark, key, value: published.update({key: value}))

    assert task._initialize(argparse.Namespace(experiment_id="exp", suite="synthetic", datasets="", seeds="0,1")) == 0
    assert published[task.FIDELITY_CELLS_VALUE] == task.fidelity_cell_lists("synthetic", "", "0,1")[0]
    assert published[task.FIDELITY_HEAVY_CELLS_VALUE] == []
    assert root.is_dir()
