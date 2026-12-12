#!/usr/bin/env python3
"""Fill the three values the paper still marks as placeholders.

Reads prediction files that already exist and prints, without calling the API:

  1. Table 6 -- F1 by CDS tier for CAVe, the Zero-Shot/CoT controls and the
     strongest baseline, plus the tier sizes and per-tier positive counts.
  2. The per-instance paired statistics behind RQ1 -- the paired Wilcoxon
     signed-rank p-values against Zero-Shot and CoT, Holm-corrected, and the
     exact sign-test p-value over the discordant instances, which is the test
     that is actually appropriate when the per-instance outcome is binary.
  3. RQ2 auxiliary counts -- how many of the 648 instances CoT flips relative
     to Zero-Shot, and the covered/fallback split of each method.

Usage (from the reposvul_experiment directory):

    python3 fill_missing_tables.py                 # split=test
    python3 fill_missing_tables.py --split test
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import config
from metrics import exact_wilcoxon_p, holm_correction, scores

# Paper ordering: controls, strongest baseline, full pipeline.
TIER_METHODS = ["zero_shot", "cot", "grace", "cave", "cave_candidate_context_only"]
TIERS = ("simple", "medium", "complex")


def read_predictions(method: str, split: str) -> list[dict[str, Any]]:
    path = Path(config.PREDICTION_DIR) / method / f"{split}.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.open(encoding="utf-8", errors="replace"):
        line = line.strip()
        if line:
            rows.append(json.loads(line, strict=False))
    return [row for row in rows if row.get("label") in (0, 1)]


def by_instance(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    keyed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get("id") or row.get("instance_id") or row.get("path") or "")
        if key:
            keyed[key] = row
    return keyed


def sign_test_p(b: int, c: int) -> float:
    """Two-sided exact binomial p-value over the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def tier_table(split: str) -> None:
    print("=" * 78)
    print("Table 6 -- F1 by CDS tier (covered instances only)")
    print("=" * 78)
    header = f"{'method':32s} {'Simple':>8s} {'Medium':>8s} {'Complex':>8s} {'Tier n':>16s}"
    print(header)
    for method in TIER_METHODS:
        rows = read_predictions(method, split)
        if not rows:
            print(f"{method:32s} {'--':>8s} {'--':>8s} {'--':>8s} {'(--)':>16s}")
            continue
        cells: list[str] = []
        sizes: list[str] = []
        for tier in TIERS:
            subset = [r for r in rows if r.get("tier") == tier]
            if not subset:
                cells.append("--")
                sizes.append("--")
                continue
            result = scores([r["label"] for r in subset], [r["pred"] for r in subset])
            cells.append(f"{result['f1']:.2f}")
            positives = sum(r["label"] for r in subset)
            sizes.append(f"{len(subset)}/{positives}v")
        print(f"{method:32s} {cells[0]:>8s} {cells[1]:>8s} {cells[2]:>8s} {' '.join(sizes):>16s}")
    print()
    print("Tier sizes and per-tier positive counts are structural (CDS + labels),")
    print("so they do not change between runs of the detector.")


def paired_tests(split: str) -> None:
    print("=" * 78)
    print("RQ1 -- per-instance paired comparison against the same-backbone controls")
    print("=" * 78)
    cave = by_instance(read_predictions("cave", split))
    if not cave:
        print("no cave predictions found")
        return
    entries = []
    for control in ("zero_shot", "cot"):
        other = by_instance(read_predictions(control, split))
        shared = sorted(set(cave) & set(other))
        if not shared:
            print(f"{control:12s} : no overlapping predictions")
            continue
        diffs = [int(cave[i]["pred"]) - int(other[i]["pred"]) for i in shared]
        b = sum(1 for i in shared if cave[i]["pred"] == 1 and other[i]["pred"] == 0)
        c = sum(1 for i in shared if cave[i]["pred"] == 0 and other[i]["pred"] == 1)
        wilcoxon_p, _ = exact_wilcoxon_p(diffs)
        entries.append((control, len(shared), b, c, wilcoxon_p, sign_test_p(b, c)))
    if not entries:
        return
    holm_wilcoxon = holm_correction([e[4] for e in entries])
    holm_sign = holm_correction([e[5] for e in entries])
    print(f"{'vs':12s} {'n':>5s} {'b':>5s} {'c':>5s} {'p_wilcoxon':>12s} {'Holm':>12s} "
          f"{'p_sign':>12s} {'Holm':>12s}")
    for (control, n, b, c, wp, sp), hw, hs in zip(entries, holm_wilcoxon, holm_sign):
        print(f"{control:12s} {n:5d} {b:5d} {c:5d} {wp:12.2e} {hw:12.2e} {sp:12.2e} {hs:12.2e}")
    print()
    print("b = CAVe correct and the control wrong; c = the reverse.")
    print("The sign test is the right test for a binary per-instance outcome; the")
    print("Wilcoxon value is reported for continuity with the current manuscript.")


def auxiliary_counts(split: str) -> None:
    print()
    print("=" * 78)
    print("Auxiliary counts used in the RQ1/RQ2 text")
    print("=" * 78)
    zero = by_instance(read_predictions("zero_shot", split))
    cot = by_instance(read_predictions("cot", split))
    shared = sorted(set(zero) & set(cot))
    if shared:
        flips = sum(1 for i in shared if zero[i]["pred"] != cot[i]["pred"])
        print(f"instances where CoT changes the Zero-Shot decision: {flips} / {len(shared)}")
    for method in ("cave", "zero_shot", "cot"):
        rows = read_predictions(method, split)
        if not rows:
            continue
        covered = [r for r in rows if (r.get("n_pairs") or 0) > 0]
        fallback = [r for r in rows if not (r.get("n_pairs") or 0)]
        c_res = scores([r["label"] for r in covered], [r["pred"] for r in covered]) if covered else {}
        f_res = scores([r["label"] for r in fallback], [r["pred"] for r in fallback]) if fallback else {}
        print(
            f"{method:10s} covered n={len(covered):4d} "
            f"F1={c_res.get('f1', float('nan')):6.2f} "
            f"tp={c_res.get('tp', 0):3d} fp={c_res.get('fp', 0):4d} | "
            f"fallback n={len(fallback):3d} "
            f"F1={f_res.get('f1', float('nan')):6.2f} "
            f"tp={f_res.get('tp', 0):3d} fp={f_res.get('fp', 0):4d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    tier_table(args.split)
    print()
    paired_tests(args.split)
    auxiliary_counts(args.split)


if __name__ == "__main__":
    main()
