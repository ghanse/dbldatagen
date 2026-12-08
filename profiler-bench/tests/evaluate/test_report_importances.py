"""Discriminator permutation importances in the summary and REPORT.md."""

from __future__ import annotations

from typing import Any

from profiler_bench.evaluate.report import build_summary, render_report


def _record(dataset: str, auc: float, importances: list[dict[str, Any]] | None) -> dict[str, Any]:
    discriminator: dict[str, Any] = {"auc": auc}
    if importances is not None:
        discriminator["importances"] = importances
    return {
        "role": "candidate",
        "dataset": dataset,
        "ok": True,
        "reconstruction": 0.5,
        "relative_reconstruction": 0.5,
        "structure": 0.5,
        "privacy_passed": True,
        "discriminator_auc": auc,
        "detail": {"reconstruction": {"tables": [{"name": "t", "discriminator": discriminator}], "joins": []}},
    }


def test_importances_are_averaged_over_seeds_and_reported_for_the_worst_datasets() -> None:
    rows = [
        _record("bad", 0.9, [{"feature_path": "a", "importance": 0.3}, {"feature_path": "b", "importance": 0.1}]),
        _record("bad", 0.9, [{"feature_path": "a", "importance": 0.1}]),
        _record("good", 0.5, None),
    ]
    summary = build_summary({}, [], rows, None)
    assert summary["fidelity"]["candidate/bad"]["discriminator_importances"] == {
        "t": [{"feature_path": "a", "importance": 0.2}, {"feature_path": "b", "importance": 0.1}]
    }
    assert "discriminator_importances" not in summary["fidelity"]["candidate/good"]
    report = render_report({}, summary, {}, None)
    assert "## Discriminator feature importances" in report
    assert "  - `t`: `a` 0.2000, `b` 0.1000" in report


def test_summary_and_report_are_unchanged_without_importances() -> None:
    rows = [_record("good", 0.5, None)]
    summary = build_summary({}, [], rows, None)
    assert "discriminator_importances" not in summary["fidelity"]["candidate/good"]
    assert "importances" not in render_report({}, summary, {}, None)
