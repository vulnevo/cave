#!/usr/bin/env python3
"""Turn prediction files into the exact values the paper's tables need.

Reads everything that has been produced so far and writes
``results/paper_tables.json`` plus a human-readable dump, so that the workbook
can be filled from one source of truth instead of from manual transcription.

Nothing here calls the backbone or the model API; it only aggregates files
that already exist.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import config
from metrics import scores

# Reading order of the paper's main table.
METHOD_ORDER = [
    "linevul",
    "pdbert",
    "grace",
    "vul_rag",
    "vul_agent",
    "vul_eval",
    "zero_shot",
    "cot",
    "cave",
]

ABLATION_ORDER = [
    "zero_shot",
    "cot",
    "cave_no_base",
    "cave_no_advance",
    "cave_random_order",
    "cave_flat_context",
    "cave_no_candidate",
    "cave_candidate_context_only",
    "cave",
]

TIERS = ("simple", "medium", "complex")


def read_predictions(method: str, split: str) -> list[dict[str, Any]]:
    path = config.PREDICTION_DIR / method / f"{split}.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.open(encoding="utf-8", errors="replace"):
        line = line.strip()
        if line:
            rows.append(json.loads(line, strict=False))
    return rows


def metric_block(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    rows = [row for row in rows if row.get("label") in (0, 1)]
    if not rows:
        return None
    result = scores([row["label"] for row in rows], [row["pred"] for row in rows])
    return {
        "n": len(rows),
        "positives": sum(row["label"] for row in rows),
        "precision": result["precision"],
        "recall": result["recall"],
        "f1": result["f1"],
        "mcc": result["mcc"],
        "tp": result["tp"],
        "fp": result["fp"],
        "tn": result["tn"],
        "fn": result["fn"],
    }


def method_report(method: str, split: str) -> dict[str, Any] | None:
    rows = read_predictions(method, split)
    if not rows:
        return None
    overall = metric_block(rows)
    if overall is None:
        return None
    covered = [row for row in rows if (row.get("n_pairs") or 0) > 0]
    fallback = [row for row in rows if not (row.get("n_pairs") or 0)]
    return {
        "method": method,
        "overall": overall,
        "covered": metric_block(covered),
        "fallback": metric_block(fallback),
        "tiers": {tier: metric_block([r for r in rows if r.get("tier") == tier]) for tier in TIERS},
        "routes": dict(Counter(row.get("route", "?") for row in rows)),
        "parse_errors": sum(1 for row in rows if row.get("parse_error")),
        "mean_calls": round(sum(row.get("llm_calls", 0) for row in rows) / len(rows), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    tables: dict[str, Any] = {"split": args.split}

    # Table 2 / Table 3 inputs
    stats_path = config.DATA_DIR / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        tables["dataset"] = stats.get("splits", {})
    coverage_path = config.RESULT_DIR / "coverage_report.json"
    if coverage_path.exists():
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        tables["coverage"] = coverage

    # Table 5 / Table 6 / Table 7
    found: dict[str, Any] = {}
    for method in dict.fromkeys(METHOD_ORDER + ABLATION_ORDER):
        report = method_report(method, args.split)
        if report:
            found[method] = report
    tables["methods"] = found
    tables["missing_methods"] = [
        m for m in dict.fromkeys(METHOD_ORDER + ABLATION_ORDER) if m not in found
    ]

    # Table 8
    sensitivity = {}
    for path in sorted(config.RESULT_DIR.glob("sensitivity_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        sensitivity[record["profile"]] = record
    tables["sensitivity"] = sensitivity

    output = config.RESULT_DIR / "paper_tables.json"
    output.write_text(json.dumps(tables, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"split = {args.split}")
    print(f"methods found     : {len(found)}")
    print(f"methods still missing: {', '.join(tables['missing_methods']) or '-'}")
    print()
    print(f"{'method':30s} {'n':>5s} {'P':>7s} {'R':>7s} {'F1':>7s} {'MCC':>7s}")
    for method in dict.fromkeys(METHOD_ORDER + ABLATION_ORDER):
        report = found.get(method)
        if not report:
            print(f"{method:30s} {'--':>5s} {'--':>7s} {'--':>7s} {'--':>7s} {'--':>7s}")
            continue
        o = report["overall"]
        print(
            f"{method:30s} {o['n']:5d} {o['precision']:7.2f} {o['recall']:7.2f} "
            f"{o['f1']:7.2f} {o['mcc']:7.3f}"
        )
    print()
    if sensitivity:
        print(f"{'profile':18s} {'order corr':>11s} {'F1':>7s} {'MCC':>7s}")
        for profile, record in sensitivity.items():
            print(
                f"{profile:18s} {str(record.get('mean_order_correlation')):>11s} "
                f"{str(record.get('f1', '--')):>7s} {str(record.get('mcc', '--')):>7s}"
            )
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
