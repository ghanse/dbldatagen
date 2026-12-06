"""Writes summary.json, verdict.json, REPORT.md, and benchmark_entry.json."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any


def write_outputs(
    experiment_dir: Path,
    *,
    run: dict[str, Any],
    speed_records: list[dict[str, Any]],
    fidelity_records: list[dict[str, Any]],
    verdict: dict[str, Any],
    determinism: dict[str, Any] | None = None,
) -> None:
    """Writes the evaluator artifacts under `experiment_dir`."""
    summary = build_summary(run, speed_records, fidelity_records, determinism)
    (experiment_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (experiment_dir / "verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    entry = build_benchmark_entry(run, summary, verdict, experiment_dir)
    (experiment_dir / "benchmark_entry.json").write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n")
    (experiment_dir / "REPORT.md").write_text(render_report(run, summary, verdict, determinism))


def build_summary(
    run: dict[str, Any],
    speed_records: list[dict[str, Any]],
    fidelity_records: list[dict[str, Any]],
    determinism: dict[str, Any] | None,
) -> dict[str, Any]:
    """Aggregates raw samples into summary metrics."""
    speed: dict[str, Any] = {}
    by_case: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in speed_records:
        if record.get("ok"):
            key = (str(record["role"]), str(record["dataset"]), str(record["tier"]))
            by_case[key].append(record)
    for (role, dataset, tier), rows in sorted(by_case.items()):
        speed[f"{role}/{dataset}@{tier}"] = {
            "n": len(rows),
            "wall_s_median": median(float(row["wall_s"]) for row in rows),
            "cpu_s_median": median(float(row["cpu_s"]) for row in rows),
            "peak_rss_bytes_median": median(float(row["peak_rss_bytes"]) for row in rows),
            "profile_hashes": sorted({str(row["profile_hash"]) for row in rows if row.get("profile_hash")}),
        }

    fidelity: dict[str, Any] = {}
    by_fid: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in fidelity_records:
        if record.get("ok"):
            by_fid[(str(record["role"]), str(record["dataset"]))].append(record)
    for (role, dataset), rows in sorted(by_fid.items()):
        fidelity[f"{role}/{dataset}"] = {
            "n": len(rows),
            "reconstruction_mean": sum(float(row["reconstruction"]) for row in rows) / len(rows),
            "relative_mean": sum(float(row["relative_reconstruction"]) for row in rows) / len(rows),
            "structure_mean": (
                "not_applicable"
                if any(row["structure"] is None for row in rows)
                else sum(float(row["structure"]) for row in rows) / len(rows)
            ),
            "privacy_all_passed": all(bool(row["privacy_passed"]) for row in rows),
        }
        for name in ("discriminator_gap", "discriminator_auc", "discriminator_log_loss"):
            values = [float(row[name]) for row in rows if row.get(name) is not None]
            if values:
                fidelity[f"{role}/{dataset}"][f"{name}_mean"] = sum(values) / len(values)
        importances = _importance_summary(rows)
        if importances:
            fidelity[f"{role}/{dataset}"]["discriminator_importances"] = importances
        attacks = _attack_summary(rows)
        if attacks:
            fidelity[f"{role}/{dataset}"]["privacy_attacks"] = attacks
            failed = any(a["failed"] for a in attacks.values())
            unmeasured = any(a["unmeasured"] for a in attacks.values())
            fidelity[f"{role}/{dataset}"]["privacy_attacks_status"] = (
                "fail" if failed else "unmeasured" if unmeasured else "pass"
            )
            fidelity[f"{role}/{dataset}"]["privacy_attacks_unmeasured_count"] = sum(
                int(row.get("privacy_attacks_unmeasured_count") or 0) for row in rows
            )
            fidelity[f"{role}/{dataset}"]["privacy_attacks_coverage"] = _attack_coverage(attacks)

    summary: dict[str, Any] = {
        "experiment_id": run.get("experiment_id"),
        "control": run.get("control"),
        "speed": speed,
        "fidelity": fidelity,
        "failed_speed": sum(1 for row in speed_records if not row.get("ok")),
        "failed_fidelity": sum(1 for row in fidelity_records if not row.get("ok")),
        "profile_determinism": determinism or {},
        "not_measured": run.get("not_measured", []),
    }
    if str(run.get("mode") or "") == "data-volume" or any(
        record.get("subset") is not None for record in fidelity_records
    ):
        summary["input_fractions"] = _input_fraction_summary(fidelity_records)
    return summary


IMPORTANCE_REPORT_DATASETS = 5
IMPORTANCE_REPORT_FEATURES = 5


def _importance_summary(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Returns, per discriminator unit, its top features by permutation importance averaged over the seeds that have it.

    Units are table names and foreign-key join labels; see `DiscriminatorScore.importances`.
    """
    by_unit: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        reconstruction = (row.get("detail") or {}).get("reconstruction") or {}
        units = [(t.get("name"), t.get("discriminator")) for t in reconstruction.get("tables") or []]
        units += [(j.get("label"), j.get("discriminator")) for j in reconstruction.get("joins") or []]
        for unit, discriminator in units:
            for item in (discriminator or {}).get("importances") or []:
                by_unit[str(unit)][str(item["feature_path"])].append(float(item["importance"]))
    summary = {}
    for unit, features in sorted(by_unit.items()):
        means = sorted(((path, sum(v) / len(v)) for path, v in features.items()), key=lambda f: (-f[1], f[0]))
        summary[unit] = [{"feature_path": p, "importance": m} for p, m in means[:IMPORTANCE_REPORT_FEATURES]]
    return summary


def _importance_lines(fidelity: dict[str, Any]) -> list[str]:
    """Returns the REPORT.md lines of the top discriminator features of the datasets with the highest mean AUC."""
    found = [(key, row) for key, row in fidelity.items() if row.get("discriminator_importances")]
    if not found:
        return []
    worst = sorted(found, key=lambda item: (-float(item[1].get("discriminator_auc_mean") or 0.0), item[0]))
    lines = ["", "## Discriminator feature importances (diagnostic; AUC drop when the feature is permuted)", ""]
    for key, row in worst[:IMPORTANCE_REPORT_DATASETS]:
        lines.append(f"- `{key}` (mean AUC {_number(row.get('discriminator_auc_mean'))})")
        for unit, features in row["discriminator_importances"].items():
            top = ", ".join(f"`{f['feature_path']}` {_number(f['importance'])}" for f in features)
            lines.append(f"  - `{unit}`: {top}")
    return lines


def _attack_coverage(attacks: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregates named check counts into measured shares and outcomes per attack type."""
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"measured": 0, "unmeasured": 0, "failed": 0})
    for name, result in attacks.items():
        attack = name.partition(".attack.")[2].split("[", 1)[0] or "all"
        totals[attack]["measured"] += int(result["measured"])
        totals[attack]["unmeasured"] += int(result["unmeasured"])
        totals[attack]["failed"] += int(result["failed"])
    coverage = {}
    for attack, counts in sorted(totals.items()):
        total = counts["measured"] + counts["unmeasured"]
        coverage[attack] = {**counts, "total": total, "measured_share": counts["measured"] / total}
    return coverage


def _attack_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Returns, per simulated attack, over the seeds: how many measured, unmeasured, and failed, and the worst value
    and CI low of the measured ones."""
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for name, result in (row.get("privacy_attacks") or {}).items():
            by_name[name].append(result)
    summary: dict[str, Any] = {}
    for name, results in sorted(by_name.items()):
        measured = [r for r in results if r.get("measured")]
        entry: dict[str, Any] = {
            "n": len(results),
            "measured": len(measured),
            "unmeasured": len(results) - len(measured),
            "failed": sum(1 for r in measured if not r.get("passed")),
            "max_value": max((float(r["value"]) for r in measured), default=None),
            "max_ci_low": max((float(r["ci_low"]) for r in measured if r.get("ci_low") is not None), default=None),
        }
        if any("reference_auc" in r for r in measured):
            entry["max_reference_auc"] = max(
                (float(r["reference_auc"]) for r in measured if r.get("reference_auc") is not None), default=None
            )
            entry["max_excess"] = max(
                (float(r["excess"]) for r in measured if r.get("excess") is not None), default=None
            )
            entry["max_excess_ci_low"] = max(
                (float(r["excess_ci_low"]) for r in measured if r.get("excess_ci_low") is not None), default=None
            )
        summary[name] = entry
    return summary


def _input_fraction_summary(fidelity_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean realized overall input fraction next to each nominal grid ``f``."""
    by_key: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    for record in fidelity_records:
        if not record.get("ok"):
            continue
        subset = record.get("subset") or {}
        raw = subset.get("overall_actual_fraction")
        if raw is None:
            continue
        key = (str(record["role"]), str(record["dataset"]), float(record.get("fraction", 1.0)))
        by_key[key].append(float(raw))
    out: dict[str, Any] = {}
    for (role, dataset, fraction), values in sorted(by_key.items()):
        out[f"{role}/{dataset}@f={fraction:g}"] = {
            "fraction": fraction,
            "overall_actual_fraction_mean": sum(values) / len(values),
            "n": len(values),
        }
    return out


def build_benchmark_entry(
    run: dict[str, Any],
    summary: dict[str, Any],
    verdict: dict[str, Any],
    experiment_dir: Path,
) -> dict[str, Any]:
    """Returns a payload shaped for `rsi_log.py append` with kind `benchmark`."""
    baseline = run.get("baseline", {})
    candidate = run.get("candidate", {})
    harness = run.get("harness", {})
    proposal = {}
    proposal_path = experiment_dir / "proposal.json"
    if proposal_path.is_file():
        proposal = json.loads(proposal_path.read_text())
    relative = experiment_dir.as_posix()
    for depth in (3, 2, 1):
        if len(experiment_dir.parents) <= depth:
            continue
        try:
            relative = str(experiment_dir.relative_to(experiment_dir.parents[depth]))
            break
        except ValueError:
            continue
    return {
        "kind": "benchmark",
        "actor": "worker:omnigent/p1-6-runner",
        "work_item": "P1.6",
        "summary": (
            f"Benchmark {run.get('experiment_id')} verdict={verdict.get('verdict')} "
            f"baseline={baseline.get('commit', '')[:12]} candidate={candidate.get('commit', '')[:12]}"
        ),
        "proposal_id": str(proposal.get("proposal_id", run.get("experiment_id"))),
        "experiment_id": str(run.get("experiment_id")),
        "baseline_commit": str(baseline.get("commit", "unknown")),
        "candidate_commit": str(candidate.get("commit", "unknown")),
        "harness_hash": str(harness.get("harness_hash", "")),
        "policy": str(harness.get("policy_hash", "")),
        "results_path": relative,
        "summary_metrics": {
            "verdict": verdict.get("verdict"),
            "reasons": verdict.get("reasons", []),
            "failed_speed": summary.get("failed_speed"),
            "failed_fidelity": summary.get("failed_fidelity"),
            "fidelity": summary.get("fidelity"),
            "speed": {
                key: {
                    "wall_s_median": value["wall_s_median"],
                    "cpu_s_median": value["cpu_s_median"],
                    "peak_rss_bytes_median": value["peak_rss_bytes_median"],
                }
                for key, value in summary.get("speed", {}).items()
            },
            "n_star": _nstar_both(verdict.get("n_star")),
            "input_fractions": summary.get("input_fractions"),
        },
    }


def _nstar_both(n_star: object) -> dict[str, Any] | None:
    """Returns n* as both grid ``f`` and realized overall input fraction."""
    if not isinstance(n_star, dict):
        return None
    out: dict[str, Any] = {}
    for role, datasets in n_star.items():
        if not isinstance(datasets, dict):
            continue
        out[str(role)] = {}
        for dataset, payload in datasets.items():
            if not isinstance(payload, dict):
                continue
            out[str(role)][str(dataset)] = {
                "n_star": payload.get("n_star"),
                "n_star_overall_actual_fraction": payload.get("n_star_overall_actual_fraction"),
                "curve": [
                    {
                        "fraction": point.get("fraction"),
                        "overall_actual_fraction": point.get("overall_actual_fraction"),
                        "status": point.get("status"),
                        "mean": point.get("mean"),
                    }
                    for point in (payload.get("curve") or [])
                    if isinstance(point, dict)
                ],
            }
    return out or None


def render_report(
    run: dict[str, Any],
    summary: dict[str, Any],
    verdict: dict[str, Any],
    determinism: dict[str, Any] | None,
) -> str:
    """Returns a concise Markdown report for humans."""
    lines = [
        f"# Experiment {run.get('experiment_id')}",
        "",
        f"Verdict: **{verdict.get('verdict')}**",
        "",
        "## Builds",
        "",
        f"- Baseline: `{run.get('baseline', {}).get('commit')}` (`{run.get('baseline', {}).get('worktree')}`)",
        f"- Candidate: `{run.get('candidate', {}).get('commit')}` (`{run.get('candidate', {}).get('worktree')}`)",
        f"- Harness: `{run.get('harness', {}).get('commit')}` hash `{run.get('harness', {}).get('harness_hash', '')[:12]}`",
        f"- Control run: `{run.get('control')}`",
        "",
        "## Measured",
        "",
        "- Driver wall time, process CPU time, and peak RSS for `profile_tables`",
        "- Profile JSON hash (created_at stripped) and cross-sample determinism",
        "- Paired reconstruction / structure / privacy scores at the fidelity tier",
        "",
        "## Not measured",
        "",
    ]
    for item in run.get("not_measured", []):
        lines.append(f"- {item}")
    lines.extend(["", "## Gates", ""])
    for gate in verdict.get("gates", []):
        lines.append(f"- `{gate['name']}`: {gate['status']} ({gate['reason']})")
    if verdict.get("accuracy_metric"):
        lines.extend(["", f"Accuracy metric: `{verdict['accuracy_metric']}`"])
    lines.extend(_discriminator_lines(verdict.get("discriminator")))
    lines.extend(_importance_lines(summary.get("fidelity") or {}))
    n_star = verdict.get("n_star")
    if isinstance(n_star, dict) and n_star:
        lines.extend(["", "## n* (grid f and realized overall input fraction)", ""])
        for role, datasets in sorted(n_star.items()):
            if not isinstance(datasets, dict):
                continue
            for dataset, payload in sorted(datasets.items()):
                if not isinstance(payload, dict):
                    continue
                lines.append(
                    f"- `{role}/{dataset}`: n* grid `f={payload.get('n_star')}` "
                    f"(overall_actual={payload.get('n_star_overall_actual_fraction')})"
                )
                for point in payload.get("curve") or []:
                    if not isinstance(point, dict):
                        continue
                    lines.append(
                        f"  - f={point.get('fraction')} overall_actual={point.get('overall_actual_fraction')} "
                        f"status={point.get('status')} mean={point.get('mean')}"
                    )
    lines.extend(["", "## Summary", "", "```json", json.dumps(summary, indent=2, sort_keys=True), "```", ""])
    if determinism is not None:
        lines.extend(
            [
                "## Profile determinism",
                "",
                f"Deterministic: `{determinism.get('deterministic')}`",
                "",
            ]
        )
    return "\n".join(lines)


def _discriminator_lines(discriminator: object) -> list[str]:
    """Returns the REPORT.md lines of the verdict's per-dataset discriminator summary."""
    if not isinstance(discriminator, dict) or not discriminator:
        return []
    lines = ["", "## Discriminator gap (lower is better; regression = candidate - baseline)", ""]
    for dataset, row in sorted(discriminator.items()):
        regression = row.get("regression") or {}
        lines.append(
            f"- `{dataset}`: gap {_number(row.get('baseline_gap'))} -> {_number(row.get('candidate_gap'))}, "
            f"AUC {_number(row.get('baseline_auc'))} -> {_number(row.get('candidate_auc'))}, "
            f"regression {_number(regression.get('point'))} "
            f"[{_number(regression.get('low'))}, {_number(regression.get('high'))}]"
        )
    return lines


def _number(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, int | float) else "n/a"
