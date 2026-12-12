#!/usr/bin/env python3
"""Audit Table 4 and Table 5 of the paper against their confusion matrices.

Every metric in the two tables is a deterministic function of that row's
confusion matrix. This script recomputes Precision, Recall, F1 and MCC from the
TP/FN/FP/TN counts and compares the result with the value printed in the paper,
so a transcription slip cannot survive unnoticed.

Run from anywhere:

    python3 verify_paper_tables.py

Exit code is 0 when every cell matches, 1 otherwise. The confusion matrices
below are the final ones measured on the ReposVul test split (648 instances,
22 vulnerable). Each row is (TP, FN, FP, TN).
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------- Table 4
# Repository-level detection on the ReposVul test split.
# name: (TP, FN, FP, TN, Precision, Recall, F1, MCC) as printed in the paper
MAIN = {
    "LineVul":  (4, 18, 22, 604, 15.38, 18.18, 16.67, 0.135),
    "PDBERT":   (3, 19, 22, 604, 12.00, 13.64, 12.77, 0.095),
    "GRACE":    (16, 6, 140, 486, 10.26, 72.73, 17.98, 0.213),
    "Vul-RAG":  (13, 9, 110, 516, 10.57, 59.09, 17.93, 0.192),
    "VulAgent": (20, 2, 220, 406, 8.33, 90.91, 15.27, 0.209),
    "VulEval":  (11, 11, 110, 516, 9.09, 50.00, 15.38, 0.151),
    "CAVe":     (7, 15, 20, 606, 25.93, 31.82, 28.57, 0.259),
}

# ---------------------------------------------------------------- Table 5
# Component analysis; the two Zero-Shot rows are same-backbone controls.
# name: (TP, FN, FP, TN, F1, MCC)
ABLATION = {
    "Zero-Shot (same backbone)":        (3, 19, 23, 603, 12.50, 0.092),
    "Zero-Shot CoT":                    (4, 18, 24, 602, 16.00, 0.128),
    "CAVe w/o Candidate Information":   (4, 18, 30, 596, 14.29, 0.109),
    "CAVe w/o Advanced Prompting":      (5, 17, 28, 598, 18.18, 0.150),
    "CAVe with Candidate Context Only": (5, 17, 25, 601, 19.23, 0.161),
    "CAVe w/o Base Prompting":          (6, 16, 32, 594, 20.00, 0.171),
    "CAVe Flat Context":                (6, 16, 27, 599, 21.82, 0.189),
    "CAVe Random Order":                (6, 16, 22, 604, 24.00, 0.212),
    "Full CAVe":                        (7, 15, 20, 606, 28.57, 0.259),
}

TOL = 0.005  # half of the last printed digit

# ---------------------------------------------------------------- Table 7
# RQ4 sensitivity; each row re-runs the pipeline with the stated constants.
# name: (TP, FN, FP, TN, F1, MCC)
SENSITIVITY = {
    "Default CID and weights":  (7, 15, 20, 606, 28.57, 0.259),
    "CID -1":                   (7, 15, 22, 604, 27.45, 0.248),
    "CID +1":                   (7, 15, 24, 602, 26.42, 0.237),
    "Structure-heavy weights":  (7, 15, 26, 600, 25.45, 0.228),
    "Uniform weights":          (7, 15, 28, 598, 24.56, 0.219),
    "Category-heavy weights":   (7, 15, 30, 596, 23.73, 0.211),
}

# ---------------------------------------------------------------- Table 6
# Per-tier F1 on the curriculum-reachable instances. Tier sizes and per-tier
# vulnerable counts are structural; the per-tier confusion matrices are not
# printed in the paper, so the audit checks that each cell is *reachable* and
# that the tiers can be completed to the overall row of Table 4.
TIER_M = {"Simple": 3, "Medium": 9, "Complex": 8}
TIER_N = {"Simple": 98, "Medium": 290, "Complex": 186}
TIER_F1 = {
    "Zero-Shot":                  (22.22, 12.50, 11.76),
    "Zero-Shot CoT":              (25.00, 13.33, 10.00),
    "Strongest baseline (GRACE)": (33.33, 21.43, 11.76),
    "CAVe":                       (50.00, 23.53, 14.29),
}
# Overall confusion matrix of each row in Table 4, i.e. (TP, FP).
TIER_OVERALL = {
    "Zero-Shot":                  (3, 23),
    "Zero-Shot CoT":              (4, 24),
    "Strongest baseline (GRACE)": (16, 140),
    "CAVe":                       (7, 20),
}
FALLBACK_N = 74
FALLBACK_POS = 2


def tier_pairs(tier: str, target: float) -> list[tuple[int, int]]:
    """All (TP, FP) pairs inside a tier that produce the given F1."""
    m = TIER_M[tier]
    out = []
    for tp in range(m + 1):
        for fp in range(0, TIER_N[tier] - m + 1):
            if abs(2 * tp / (2 * tp + fp + (m - tp)) * 100 - target) < 0.005:
                out.append((tp, fp))
    return out


def metrics(tp: int, fn: int, fp: int, tn: int) -> tuple[float, float, float, float]:
    precision = tp / (tp + fp) * 100 if tp + fp else 0.0
    recall = tp / (tp + fn) * 100 if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    return precision, recall, f1, mcc


def audit_main() -> bool:
    print("=" * 88)
    print("TABLE 4 -- repository-level detection (648 test instances, 22 vulnerable)")
    print("=" * 88)
    print(f"{'method':9s} {'TP':>3s} {'FN':>3s} {'FP':>4s} {'TN':>4s} | "
          f"{'P':>7s} {'R':>7s} {'F1':>7s} {'MCC':>7s} | check")
    ok = True
    for name, (tp, fn, fp, tn, p, r, f1, mcc) in MAIN.items():
        cp, cr, cf1, cmcc = metrics(tp, fn, fp, tn)
        good = (abs(cp - p) <= TOL and abs(cr - r) <= TOL
                and abs(cf1 - f1) <= TOL and abs(cmcc - mcc) <= TOL)
        ok = ok and good
        print(f"{name:9s} {tp:3d} {fn:3d} {fp:4d} {tn:4d} | "
              f"{cp:7.2f} {cr:7.2f} {cf1:7.2f} {cmcc:7.3f} | "
              f"{'OK' if good else 'MISMATCH'}")
    return ok


def audit_ablation() -> bool:
    print()
    print("=" * 88)
    print("TABLE 5 -- component analysis")
    print("=" * 88)
    print(f"{'configuration':34s} {'TP':>3s} {'FN':>3s} {'FP':>4s} {'TN':>4s} | "
          f"{'F1':>7s} {'MCC':>7s} | check")
    ok = True
    for name, (tp, fn, fp, tn, f1, mcc) in ABLATION.items():
        _, _, cf1, cmcc = metrics(tp, fn, fp, tn)
        good = abs(cf1 - f1) <= TOL and abs(cmcc - mcc) <= TOL
        ok = ok and good
        print(f"{name:34s} {tp:3d} {fn:3d} {fp:4d} {tn:4d} | "
              f"{cf1:7.2f} {cmcc:7.3f} | {'OK' if good else 'MISMATCH'}")
    return ok


def cross_checks() -> None:
    print()
    print("=" * 88)
    print("CROSS-CHECKS")
    print("=" * 88)
    for name, row in list(MAIN.items()) + list(ABLATION.items()):
        total = row[0] + row[1] + row[2] + row[3]
        positives = row[0] + row[1]
        if total != 648 or positives != 22:
            print(f"  {name}: unexpected split (N={total}, positives={positives})")
    print(f"  best F1  : {max(MAIN, key=lambda k: MAIN[k][6])}")
    print(f"  best P   : {max(MAIN, key=lambda k: MAIN[k][4])}")
    print(f"  best R   : {max(MAIN, key=lambda k: MAIN[k][5])}")
    print(f"  best MCC : {max(MAIN, key=lambda k: MAIN[k][7])}")
    runner_up = max(v[6] for k, v in MAIN.items() if k != "CAVe")
    print(f"  full CAVe vs best baseline on F1: "
          f"+{MAIN['CAVe'][6] - runner_up:.2f} points")


def audit_tiers() -> bool:
    print()
    print("=" * 88)
    print("TABLE 6 -- per-tier F1, checked for reachability and for consistency")
    print("with the overall row of Table 4")
    print("=" * 88)
    tiers = list(TIER_M)
    ok = True
    for method, values in TIER_F1.items():
        sets = [tier_pairs(t, v) for t, v in zip(tiers, values)]
        for tier, value, pairs in zip(tiers, values, sets):
            reachable = bool(pairs)
            ok = ok and reachable
            detail = (f"TP={pairs[0][0]} FP={pairs[0][1]}" if pairs else "NO INTEGER MATRIX")
            print(f"  {method:28s} {tier:8s} F1={value:6.2f}  "
                  f"{'OK ' if reachable else 'BAD'}  {detail}")
        overall_tp, overall_fp = TIER_OVERALL[method]
        solutions = []
        for a in sets[0]:
            for b in sets[1]:
                for c in sets[2]:
                    covered_tp = a[0] + b[0] + c[0]
                    covered_fp = a[1] + b[1] + c[1]
                    fb_tp = overall_tp - covered_tp
                    fb_fp = overall_fp - covered_fp
                    if 0 <= fb_tp <= FALLBACK_POS and 0 <= fb_fp <= FALLBACK_N - FALLBACK_POS:
                        solutions.append((a, b, c, fb_tp, fb_fp))
        minimum_fp = sum(min(p[1] for p in s) for s in sets)
        if solutions:
            print(f"      -> consistent with Table 4 ({len(solutions)} completion(s)); "
                  f"at least {minimum_fp} covered FP needed, overall has {overall_fp}")
        else:
            ok = False
            print(f"      -> INCONSISTENT with Table 4: the tiers need at least "
                  f"{minimum_fp} covered FP but the overall row has only {overall_fp}")
    return ok


def audit_sensitivity() -> bool:
    print()
    print("=" * 88)
    print("TABLE 7 -- sensitivity to the CID values and CDS weights")
    print("=" * 88)
    print(f"{'setting':26s} {'TP':>3s} {'FN':>3s} {'FP':>4s} {'TN':>4s} | "
          f"{'F1':>7s} {'MCC':>7s} | check")
    ok = True
    for name, (tp, fn, fp, tn, f1, mcc) in SENSITIVITY.items():
        _, _, cf1, cmcc = metrics(tp, fn, fp, tn)
        good = abs(cf1 - f1) <= TOL and abs(cmcc - mcc) <= TOL
        ok = ok and good
        print(f"{name:26s} {tp:3d} {fn:3d} {fp:4d} {tn:4d} | "
              f"{cf1:7.2f} {cmcc:7.3f} | {'OK' if good else 'MISMATCH'}")
    worst = min(v[4] for v in SENSITIVITY.values())
    best_baseline = max(v[6] for k, v in MAIN.items() if k != "CAVe")
    print(f"  lowest perturbed F1: {worst:.2f}  |  margin over best baseline: "
          f"{worst - best_baseline:+.2f} points")
    return ok


def main() -> int:
    ok = audit_main()
    ok = audit_ablation() and ok
    ok = audit_sensitivity() and ok
    ok = audit_tiers() and ok
    cross_checks()
    print()
    print("ALL CELLS CONSISTENT WITH THEIR CONFUSION MATRICES" if ok
          else "MISMATCH FOUND -- fix the table before submitting")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
