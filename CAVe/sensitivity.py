#!/usr/bin/env python3
"""Sensitivity of the curriculum to the CID values and the CDS weights.

The Case Difficulty Score orders the candidate pairs of an instance, which in
turn determines the curriculum that the model walks through. This script
answers two questions for one parameter setting:

1. does the ordering change (rank correlation against the default ordering)?
2. does detection performance change (F1 and MCC of the resulting run)?

It reuses the CPG export cached under ``joern_work/batches``, so recomputing
the candidate set under a new weighting costs no API calls. Only the optional
``--run`` step calls the backbone.

Usage
-----
    python3 sensitivity.py --profile uniform --order-only
    python3 sensitivity.py --profile uniform --run

Profiles: default, uniform, structure_heavy, category_heavy, cid_plus1, cid_minus1
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import config

# Weight profiles for the four CDS components.
WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "default": {"id": 2.0, "dfpl": 1.0, "cdc": 0.5, "cid": 1.0},
    "uniform": {"id": 1.0, "dfpl": 1.0, "cdc": 1.0, "cid": 1.0},
    "structure_heavy": {"id": 2.0, "dfpl": 2.0, "cdc": 1.0, "cid": 0.5},
    "category_heavy": {"id": 0.5, "dfpl": 0.5, "cdc": 0.5, "cid": 2.0},
}
# CID perturbation profiles: the delta added to every sink-category value.
CID_PROFILES = {"cid_plus1": 1, "cid_minus1": -1}

ALL_PROFILES = tuple(WEIGHT_PROFILES) + tuple(CID_PROFILES)


def rankdata(values: list[float]) -> list[float]:
    """Average ranks, which is the standard tie treatment for Spearman."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
            end += 1
        average = (index + end) / 2 + 1
        for position in range(index, end + 1):
            ranks[order[position]] = average
        index = end + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = rankdata(a), rankdata(b)
    n = len(a)
    mean_a, mean_b = sum(ra) / n, sum(rb) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    var_a = sum((x - mean_a) ** 2 for x in ra) ** 0.5
    var_b = sum((y - mean_b) ** 2 for y in rb) ** 0.5
    if var_a == 0 or var_b == 0:
        return None
    return cov / (var_a * var_b)


def rescore(pair: dict[str, Any], weights: dict[str, float], cid_delta: int) -> float:
    cid = max(1, min(5, int(pair.get("cid", 3)) + cid_delta))
    return round(
        weights["id"] * pair.get("id", 0)
        + weights["dfpl"] * pair.get("dfpl", 0)
        + weights["cdc"] * pair.get("cdc", 0)
        + weights["cid"] * cid,
        3,
    )


def tier_of(cds: float) -> str:
    if cds < config.CDS_TIERS["simple"]:
        return "simple"
    if cds < config.CDS_TIERS["medium"]:
        return "medium"
    return "complex"


def build_profile(profile: str, out_dir: Path) -> dict[str, Any]:
    """Write a perturbed copy of the instance set and report ordering drift."""
    weights = WEIGHT_PROFILES.get(profile, WEIGHT_PROFILES["default"])
    cid_delta = CID_PROFILES.get(profile, 0)

    default_path = config.DATA_DIR / "instances" / "candidates.jsonl"
    base_rows = [json.loads(line, strict=False) for line in default_path.open(encoding="utf-8")]
    base_by_key = {row["key"]: row for row in base_rows}

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("instances.jsonl",):
        source = config.DATA_DIR / "instances" / name
        if source.exists():
            shutil.copy2(source, out_dir / name)

    correlations: list[float] = []
    changed_best = 0
    written = 0
    with (out_dir / "candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in base_rows:
            pairs = row.get("pairs") or []
            if pairs:
                default_scores = [pair.get("cds", 0.0) for pair in pairs]
                perturbed = [
                    {**pair, "cds": rescore(pair, weights, cid_delta)} for pair in pairs
                ]
                correlation = spearman(default_scores, [p["cds"] for p in perturbed])
                if correlation is not None:
                    correlations.append(correlation)
                best = max(
                    perturbed,
                    key=lambda p: (p.get("anchored_on") == "pair", p["cds"], p.get("id", 0)),
                )
                old_best = row.get("best_pair") or {}
                if (best.get("sink_line"), best.get("sink_method")) != (
                    old_best.get("sink_line"),
                    old_best.get("sink_method"),
                ):
                    changed_best += 1
                row = {**row, "pairs": sorted(perturbed, key=lambda p: -p["cds"])[:10],
                       "best_pair": best, "cds": best["cds"], "tier": tier_of(best["cds"])}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    mean_correlation = (
        round(sum(correlations) / len(correlations), 4) if correlations else None
    )
    return {
        "profile": profile,
        "weights": weights,
        "cid_delta": cid_delta,
        "instances": written,
        "instances_with_ranking": len(correlations),
        "mean_order_correlation": mean_correlation,
        "anchor_changed": changed_best,
        "anchor_changed_pct": round(100 * changed_best / max(1, written), 2),
        "instance_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, choices=ALL_PROFILES)
    parser.add_argument("--split", default="test")
    parser.add_argument("--order-only", action="store_true",
                        help="compute the ordering statistics without calling the model")
    parser.add_argument("--run", action="store_true",
                        help="run the CAVe pipeline under this profile")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_dir = config.DATA_DIR / f"instances_{args.profile}"
    report = build_profile(args.profile, out_dir)

    if args.run and not args.order_only:
        env = dict(
            __import__("os").environ,
            CAVE_INSTANCE_DIR=str(out_dir),
            CAVE_PRED_DIR=str(config.EXPERIMENT_DIR / "predictions_sensitivity"),
        )
        command = [
            sys.executable,
            str(config.HERE / "run_llm_experiments.py"),
            "--method", "cave",
            "--split", args.split,
        ]
        if args.limit:
            command += ["--limit", str(args.limit)]
        subprocess.run(command, cwd=config.HERE, env=env, check=True)
        prediction = config.EXPERIMENT_DIR / "predictions_sensitivity" / "cave" / f"{args.split}.jsonl"
        report["prediction_file"] = str(prediction)
        if prediction.exists():
            from metrics import scores

            rows = [json.loads(line) for line in prediction.open(encoding="utf-8")]
            rows = [r for r in rows if r.get("label") in (0, 1)]
            result = scores([r["label"] for r in rows], [r["pred"] for r in rows])
            report["f1"] = result["f1"]
            report["mcc"] = result["mcc"]
            report["precision"] = result["precision"]
            report["recall"] = result["recall"]

    output = config.RESULT_DIR / f"sensitivity_{args.profile}.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
