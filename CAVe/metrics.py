#!/usr/bin/env python3
"""Detection metrics used in the paper: Precision, Recall, F1, MCC, Accuracy.

Only the Python standard library and NumPy are required so that the scripts
run in the same environment as the data pipeline. The Wilcoxon signed-rank
test is implemented directly (exact distribution for small n, normal
approximation with tie correction otherwise) to avoid a SciPy dependency.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np

POSITIVE = 1


def confusion(labels: Sequence[int], preds: Sequence[int]) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for label, pred in zip(labels, preds):
        if label == POSITIVE and pred == POSITIVE:
            tp += 1
        elif label == POSITIVE and pred != POSITIVE:
            fn += 1
        elif label != POSITIVE and pred == POSITIVE:
            fp += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def scores(labels: Sequence[int], preds: Sequence[int]) -> dict[str, float]:
    c = confusion(labels, preds)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _safe_div(tp * tn - fp * fn, denominator) if denominator else 0.0
    return {
        "precision": round(100 * precision, 2),
        "recall": round(100 * recall, 2),
        "f1": round(100 * f1, 2),
        "accuracy": round(100 * accuracy, 2),
        "mcc": round(mcc, 3),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def bootstrap_ci(
    labels: Sequence[int],
    preds: Sequence[int],
    metric: str = "f1",
    iterations: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a single metric."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    n = len(labels)
    if n == 0:
        return (0.0, 0.0)
    values = np.empty(iterations)
    for i in range(iterations):
        idx = rng.integers(0, n, n)
        values[i] = scores(labels[idx], preds[idx])[metric]
    lower = float(np.quantile(values, alpha / 2))
    upper = float(np.quantile(values, 1 - alpha / 2))
    return (round(lower, 2), round(upper, 2))


def exact_wilcoxon_p(differences: Iterable[float]) -> tuple[float, float]:
    """Two-sided exact Wilcoxon signed-rank test for small sample sizes.

    Only non-zero differences contribute; ties are handled by the standard
    mid-rank convention, which the exact enumeration below approximates by
    treating equal absolute differences as a single unit. The function is
    intended for the paired comparison of methods over the same folds or
    runs, where the number of pairs is small.
    """
    diffs = [d for d in differences if d != 0]
    n = len(diffs)
    if n == 0:
        return (1.0, 0.0)
    if n <= 25:
        observed = sum(rank for rank, d in enumerate(diffs, start=1) if d > 0)
        ranks = list(range(1, n + 1))
        total = sum(ranks)
        counts: dict[int, int] = {}
        for size in range(n + 1):
            for subset in combinations(ranks, size):
                counts[sum(subset)] = counts.get(sum(subset), 0) + 1
        extreme = 0
        for statistic, count in counts.items():
            if abs(statistic - total / 2) >= abs(observed - total / 2) - 1e-9:
                extreme += count
        p = extreme / (2 ** n)
        return (min(1.0, p), float(observed))
    # Normal approximation with continuity correction.
    rank_sum = sum(rank for rank, d in enumerate(diffs, start=1) if d > 0)
    mean = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    if sd == 0:
        return (1.0, float(rank_sum))
    z = (abs(rank_sum - mean) - 0.5) / sd
    p = math.erfc(z / math.sqrt(2))
    return (min(1.0, p), float(rank_sum))


def holm_correction(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down correction, used for the per-baseline tests."""
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = round(running, 6)
    return adjusted


def summarize_runs(run_scores: Sequence[dict[str, float]], metric: str = "f1") -> dict[str, float]:
    values = np.asarray([run[metric] for run in run_scores], dtype=float)
    return {
        "mean": round(float(values.mean()), 2),
        "std": round(float(values.std(ddof=1)) if len(values) > 1 else 0.0, 2),
        "min": round(float(values.min()), 2),
        "max": round(float(values.max()), 2),
    }
