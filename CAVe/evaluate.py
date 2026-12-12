#!/usr/bin/env python3
"""Aggregate predictions into the tables reported in the paper.

Produces

* ``results/main_results.json``      Precision / Recall / F1 / MCC per method
* ``results/stratified.json``        candidate-covered vs. fallback subsets
* ``results/difficulty.json``        simple / medium / complex CDS tiers
* ``results/significance.json``      per-instance Wilcoxon tests, Holm-corrected

The per-instance test pairs the binary decisions of CAVe and of each baseline
on the same test instances, so the sample size is the number of test
instances rather than the number of datasets.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import config
from metrics import holm_correction, scores, summarize_runs


def read_predictions(method: str, split: str) -> list[dict[str, Any]]:
    path = config.PREDICTION_DIR / method / f"{split}.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def available_methods(split: str) -> list[str]:
    methods = []
    for path in sorted(config.PREDICTION_DIR.glob("*")):
        if (path / f"{split}.jsonl").exists():
            methods.append(path.name)
    return methods


def per_run_scores(rows: list[dict[str, Any]]) -> list[dict[str, float]]:
    by_run: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("label") in (0, 1):
            by_run[int(row.get("run", 0))].append(row)
    results = []
    for run in sorted(by_run):
        subset = by_run[run]
        results.append(
            scores(
                [int(row["label"]) for row in subset],
                [int(row["pred"]) for row in subset],
            )
        )
    return results


def subset_rows(rows: list[dict[str, Any]], predicate) -> list[dict[str, Any]]:
    return [row for row in rows if predicate(row) and row.get("label") in (0, 1)]


def evaluate(split: str) -> dict[str, Any]:
    methods = available_methods(split)
    if not methods:
        raise SystemExit(
            f"No predictions found for split '{split}' under {config.PREDICTION_DIR}."
        )

    main: dict[str, Any] = {}
    stratified: dict[str, Any] = {}
    difficulty: dict[str, Any] = {}
    predictions_by_method: dict[str, dict[str, int]] = {}

    for method in methods:
        rows = read_predictions(method, split)
        run_scores = per_run_scores(rows)
        if not run_scores:
            continue
        main[method] = {
            metric: summarize_runs(run_scores, metric)
            for metric in ("precision", "recall", "f1", "mcc", "accuracy")
        }
        main[method]["instances"] = len(
            {row["id"] for row in rows if row.get("label") in (0, 1)}
        )

        covered = subset_rows(rows, lambda row: (row.get("n_pairs") or 0) > 0)
        fallback = subset_rows(rows, lambda row: not (row.get("n_pairs") or 0))
        stratified[method] = {
            "covered_n": len({row["id"] for row in covered}),
            "fallback_n": len({row["id"] for row in fallback}),
            "covered": scores(
                [int(row["label"]) for row in covered],
                [int(row["pred"]) for row in covered],
            )
            if covered
            else None,
            "fallback": scores(
                [int(row["label"]) for row in fallback],
                [int(row["pred"]) for row in fallback],
            )
            if fallback
            else None,
        }

        tiers: dict[str, Any] = {}
        for tier in ("simple", "medium", "complex"):
            subset = subset_rows(rows, lambda row, tier=tier: row.get("tier") == tier)
            tiers[tier] = (
                {
                    "n": len({row["id"] for row in subset}),
                    "f1": scores(
                        [int(row["label"]) for row in subset],
                        [int(row["pred"]) for row in subset],
                    )["f1"],
                }
                if subset
                else None
            )
        unevaluated = subset_rows(rows, lambda row: row.get("tier") is None)
        tiers["uncovered"] = (
            {
                "n": len({row["id"] for row in unevaluated}),
                "f1": scores(
                    [int(row["label"]) for row in unevaluated],
                    [int(row["pred"]) for row in unevaluated],
                )["f1"],
            }
            if unevaluated
            else None
        )
        difficulty[method] = tiers

        predictions_by_method[method] = {
            row["id"]: int(row["pred"])
            for row in rows
            if int(row.get("run", 0)) == 0
        }

    significance: dict[str, Any] = {}
    if "cave" in predictions_by_method:
        reference = predictions_by_method["cave"]
        labels = {
            row["id"]: int(row["label"])
            for row in read_predictions("cave", split)
            if row.get("label") in (0, 1) and int(row.get("run", 0)) == 0
        }
        order = sorted(reference)
        pvalues: list[float] = []
        entries: list[tuple[str, float, float]] = []
        from metrics import exact_wilcoxon_p

        for method in sorted(methods):
            if method == "cave":
                continue
            other = predictions_by_method.get(method, {})
            shared = [key for key in order if key in other]
            if len(shared) < 8:
                continue
            # Paired per-instance correctness difference (1 = CAVe correct and
            # the baseline wrong, -1 = the reverse), which is the standard
            # paired formulation of a detector comparison.
            differences = []
            for key in shared:
                truth = labels.get(key)
                if truth is None:
                    continue
                differences.append(
                    int(reference[key] == truth) - int(other[key] == truth)
                )
            pvalue, statistic = exact_wilcoxon_p(differences)
            pvalues.append(pvalue)
            entries.append((method, pvalue, statistic))
        adjusted = holm_correction(pvalues)
        for (method, pvalue, statistic), adjusted_p in zip(entries, adjusted):
            significance[method] = {
                "p_value": round(pvalue, 6),
                "p_value_holm": adjusted_p,
                "statistic": statistic,
                "n_pairs": len(order),
                "significant_at_0.05": adjusted_p < 0.05,
            }

    return {
        "split": split,
        "methods": methods,
        "main_results": main,
        "stratified": stratified,
        "difficulty": difficulty,
        "significance": significance,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    config.ensure_dirs()
    results = evaluate(args.split)
    output = config.RESULT_DIR / f"evaluation_{args.split}.json"
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
