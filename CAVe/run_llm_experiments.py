#!/usr/bin/env python3
"""Run CAVe and the LLM-based baselines on the repository-level splits.

Example
-------
export CAVE_API_KEY=...
python run_llm_experiments.py --method cave --split test
python run_llm_experiments.py --method grace --split test

Predictions are written to ``predictions/<method>/<split>.jsonl`` with the
contract consumed by ``evaluate.py``:

    {"id": ..., "pred": 0|1, "score": float, "label": 0|1, ...}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import baselines_llm
import cave_pipeline
import config
from cave_pipeline import CavePipeline
from llm_client import BudgetExceeded, ChatClient
from metrics import confusion, scores


def load_instances(split: str) -> list[dict[str, Any]]:
    base_path = config.INSTANCE_DIR / "instances.jsonl"
    candidate_path = config.INSTANCE_DIR / "candidates.jsonl"
    if not base_path.exists():
        raise SystemExit(
            f"Missing {base_path}. Run run_coverage.py first to render instances."
        )

    candidates: dict[str, dict] = {}
    if candidate_path.exists():
        with candidate_path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    candidates[record["key"]] = record

    instances: list[dict[str, Any]] = []
    with base_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("split") != split:
                continue
            candidate = candidates.get(record["key"], {})
            instances.append(
                {
                    **record,
                    "pairs": candidate.get("pairs", []),
                    "best_pair": candidate.get("best_pair"),
                    "cds": candidate.get("cds"),
                    "tier": candidate.get("tier"),
                    "n_pairs": candidate.get("n_pairs", 0),
                }
            )
    return instances


def normalize_prediction(prediction: dict[str, Any]) -> int:
    value = prediction.get("vulnerable")
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        return int(value.strip().lower() in {"true", "yes", "1", "vulnerable"})
    return int(bool(value))


def run_method(
    method: str,
    split: str,
    limit: int | None,
    runs: int,
    temperature: float,
    variant: str = "full",
) -> dict[str, Any]:
    instances = load_instances(split)
    if limit:
        instances = instances[:limit]
    if not instances:
        raise SystemExit(f"No instances found for split '{split}'.")

    retriever = None
    if method in {"grace", "vul_rag", "vul_eval"}:
        retriever = baselines_llm.LexicalRetriever.from_jsonl(
            config.INSTANCE_DIR / "instances.jsonl", top_k=3
        )
        retriever.entries = [
            entry for entry in retriever.entries if entry and entry.get("code")
        ]
        # Restrict the retrieval pool to the training split.
        train_keys = {
            json.loads(line)["key"]
            for line in (config.INSTANCE_DIR / "instances.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and json.loads(line).get("split") == "train"
        }
        retriever.entries = [
            entry for entry in retriever.entries if entry.get("id") in train_keys
        ]

    client = ChatClient()
    pipeline = CavePipeline(client, variant=variant) if method == "cave" else None

    # The full pipeline keeps the plain method name; ablations get their own
    # directory so that evaluate.py can read them as separate methods.
    label = method if (method != "cave" or variant == "full") else f"cave_{variant}"
    out_dir = config.PREDICTION_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split}.jsonl"

    effective_runs = runs if temperature > 0 else 1
    run_metrics: list[dict[str, float]] = []
    started = time.time()

    with out_path.open("w", encoding="utf-8") as handle:
        for run_index in range(effective_runs):
            labels: list[int] = []
            preds: list[int] = []

            def predict_one(instance: dict[str, Any]) -> dict[str, Any]:
                if pipeline is not None:
                    return pipeline.predict(instance)
                return baselines_llm.LLM_BASELINES[method](
                    instance, client, retriever=retriever
                )

            # Instances are independent, so the expensive part is run
            # concurrently. Results are written as they complete rather than at
            # the end, so an interrupted or budget-stopped run keeps everything
            # it has already paid for.
            written = 0
            stop_reason = None
            with ThreadPoolExecutor(max_workers=client.concurrency) as pool:
                futures = {pool.submit(predict_one, inst): inst for inst in instances}
                for future in as_completed(futures):
                    instance = futures[future]
                    try:
                        prediction = future.result()
                    except BudgetExceeded as exc:
                        stop_reason = str(exc)
                        for pending in futures:
                            pending.cancel()
                        break
                    except Exception as exc:  # keep going, record the failure
                        prediction = {
                            "vulnerable": False,
                            "explanation": f"pipeline error: {exc}",
                            "parse_error": True,
                            "route": "error",
                            "llm_calls": 0,
                        }

                    pred = normalize_prediction(prediction)
                    label = instance.get("label")
                    record = {
                        "id": instance["key"],
                        "run": run_index,
                        "pred": pred,
                        "score": float(prediction.get("confidence") or 0.0),
                        "label": label,
                        "route": prediction.get("route", "single_shot"),
                        "llm_calls": prediction.get("llm_calls", 1),
                        "tier": instance.get("tier"),
                        "cds": instance.get("cds"),
                        "n_pairs": instance.get("n_pairs", 0),
                        "explanation": str(prediction.get("explanation") or "")[:1200],
                        # A response that could not be parsed is recorded rather
                        # than silently counted as a negative prediction.
                        "parse_error": bool(prediction.get("parse_error")),
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    written += 1
                    if label in (0, 1):
                        labels.append(int(label))
                        preds.append(pred)
                    if written % 25 == 0:
                        spend = client.report().get("estimated_cost_cny", 0.0)
                        print(
                            f"  {method} run {run_index + 1} {written}/{len(instances)}  "
                            f"spend≈¥{spend:.2f}",
                            flush=True,
                        )
            if stop_reason:
                print(f"  stopped early: {stop_reason}", file=sys.stderr, flush=True)
            if labels:
                run_metrics.append(scores(labels, preds))

    merged = {
        metric: round(
            sum(run[metric] for run in run_metrics) / max(1, len(run_metrics)), 3
        )
        for metric in ("precision", "recall", "f1", "accuracy")
    }
    report = {
        "method": method,
        "variant": variant if method == "cave" else None,
        "split": split,
        "instances": len(instances),
        "runs": effective_runs,
        "temperature": temperature,
        "elapsed_s": round(time.time() - started, 1),
        "metrics": merged,
        "llm_stats": client.report(),
        "confusion": confusion(
            [row["label"] for row in _read_predictions(out_path) if row["label"] in (0, 1)],
            [row["pred"] for row in _read_predictions(out_path) if row["label"] in (0, 1)],
        ),
        "coverage": {
            "with_candidates": sum(1 for i in instances if i.get("n_pairs")),
            "without_candidates": sum(1 for i in instances if not i.get("n_pairs")),
        },
    }
    (out_dir / f"{split}_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=sorted(baselines_llm.LLM_BASELINES) + ["cave"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--runs", type=int, default=config.RUNS)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument(
        "--workers",
        type=int,
        default=config.CONCURRENCY,
        help="concurrent instances (each instance issues several sequential calls)",
    )
    parser.add_argument(
        "--variant",
        default="full",
        choices=list(cave_pipeline.VARIANTS),
        help="ablation variant, only used with --method cave",
    )
    args = parser.parse_args()

    config.ensure_dirs()
    config.CONCURRENCY = args.workers
    report = run_method(
        args.method, args.split, args.limit, args.runs, args.temperature, args.variant
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
