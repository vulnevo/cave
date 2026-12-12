#!/usr/bin/env python3
"""Build the repository-level ReposVul splits used by the CAVe experiments.

The released ICSE 2024 Challenge-Track archive contains
``random/{train,valid,test}_c_cpp_repository2.jsonl``. Each record is one
repository-level detection instance:

    function   the target function under analysis
    caller     dict {caller function name -> code} for the call relationships
    callee     dict {callee function name -> code} that reach the target
    target     1 for vulnerable, 0 for non-vulnerable
    cve_id / cwe_id / commit_date / commit_message / project / file_name / ...

The protocol used in this study is:

1. keep the C/C++ part;
2. keep instances whose commit date is after ``--min-date``;
3. discard records without recoverable caller or callee context;
4. sample to at most ``--max-instances`` instances;
5. re-split by commit date at 8:1:1 (not the released random split).

The released random split is reported alongside so that the effect of the time
split can be inspected.
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

SPLIT_FILES = ("train", "valid", "test")


def iter_records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_date(value: Any) -> date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:19], fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def as_code_list(value: Any) -> list[str]:
    """ReposVul stores caller/callee context as {name -> code}."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [text for text in (str(item).strip() for item in value.values()) if text]
    if isinstance(value, (list, tuple)):
        return [text for text in (str(item).strip() for item in value) if text]
    return []


def normalize_language(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"c++", "cpp", "cplusplus"}:
        return "C++"
    if text in {"c", "c89", "c99", "c11"}:
        return "C"
    return str(value or "").strip()


def cwe_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ";".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def normalize(record: dict[str, Any], released_split: str) -> dict[str, Any]:
    target = str(record.get("function") or "").strip()
    if not target:
        return {}
    callers = as_code_list(record.get("caller")) + as_code_list(record.get("caller_of_change"))
    callees = as_code_list(record.get("callee")) + as_code_list(record.get("callee_of_change"))
    # De-duplicate while keeping the order stable.
    seen: set[int] = set()
    unique_callers = []
    for block in callers:
        if id(block) not in seen:
            seen.add(id(block))
            unique_callers.append(block)
    unique_callees = []
    for block in callees:
        if id(block) not in seen:
            seen.add(id(block))
            unique_callees.append(block)

    commit_date = str(record.get("commit_date") or "").strip()
    return {
        "id": f"{record.get('cve_id', 'unknown')}::{record.get('function_id') or record.get('file_path') or len(target)}",
        "cve_id": str(record.get("cve_id") or ""),
        "project": str(record.get("project") or ""),
        "commit_id": str(record.get("commit_id") or ""),
        "commit_date": commit_date,
        "released_split": released_split,
        "cwe": cwe_text(record.get("cwe_id")),
        "language": normalize_language(record.get("cve_language") or record.get("file_language")),
        "file_name": str(record.get("file_name") or ""),
        "label": int(record.get("target")) if str(record.get("target")) in {"0", "1"} else None,
        "target": target,
        "callers": unique_callers,
        "callees": unique_callees,
    }


def split_by_time(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    dated = [(parse_date(record["commit_date"]), record) for record in records]
    dated = [(day, record) for day, record in dated if day is not None]
    dated.sort(key=lambda item: (item[0], item[1]["id"]))
    total = len(dated)
    train_end = int(total * 0.8)
    valid_end = int(total * 0.9)
    return {
        "train": [record for _, record in dated[:train_end]],
        "valid": [record for _, record in dated[train_end:valid_end]],
        "test": [record for _, record in dated[valid_end:]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="ReposVul archive or extracted directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--inspect", action="store_true", help="print the schema and exit")
    parser.add_argument("--min-date", default="2020-01-01")
    parser.add_argument("--max-instances", type=int, default=6474)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampling",
        choices=("even", "positive-preserving"),
        default="even",
        help=(
            "even: sample uniformly over commit order down to --max-instances, "
            "which is the default and the setting reported in the paper. "
            "positive-preserving: keep every eligible vulnerable instance and "
            "sample non-vulnerable instances at --neg-per-pos, which keeps the "
            "commit-date time split but yields far more positive test cases."
        ),
    )
    parser.add_argument(
        "--neg-per-pos",
        type=float,
        default=4.0,
        help="negatives per positive when --sampling=positive-preserving",
    )
    parser.add_argument(
        "--require-context",
        default="true",
        help="keep only records with caller or callee context (default: true)",
    )
    args = parser.parse_args()

    source = Path(args.input).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    raw_dir = out / "raw"
    normalized_dir = out / "normalized"
    raw_dir.mkdir(parents=True, exist_ok=True)
    normalized_dir.mkdir(parents=True, exist_ok=True)

    if source.suffix in {".zip", ".gz"} or source.name.endswith((".tar.gz", ".zip")):
        import subprocess

        if source.name.endswith(".zip"):
            with zipfile.ZipFile(source) as archive:
                archive.extractall(raw_dir)
        else:
            subprocess.run(
                f"gzip -dc '{source}' | tar -xf - -C '{raw_dir}'",
                shell=True,
                check=True,
            )
    else:
        raw_dir = source

    files = sorted(path for path in raw_dir.rglob("*.jsonl"))
    if not files:
        raise SystemExit(f"No JSONL files found under {raw_dir}")

    require_context = str(args.require_context).lower() in {"1", "true", "yes"}
    min_date = parse_date(args.min_date)
    stats: dict[str, Any] = {"files": [str(path.relative_to(raw_dir)) for path in files]}
    kept: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()

    for path in files:
        parts = [part for part in path.stem.split("_") if part in SPLIT_FILES]
        released_split = parts[0] if parts else "unknown"
        for record in iter_records(path):
            counters["raw"] += 1
            normalized = normalize(record, released_split)
            if not normalized:
                counters["skipped_no_function"] += 1
                continue
            if normalized["language"] not in {"C", "C++"}:
                counters["skipped_language"] += 1
                continue
            day = parse_date(normalized["commit_date"])
            if day is None or day < min_date:
                counters["skipped_date"] += 1
                continue
            if require_context and not (normalized["callers"] or normalized["callees"]):
                counters["skipped_no_context"] += 1
                continue
            if normalized["label"] is None:
                counters["skipped_no_label"] += 1
                continue
            counters["eligible"] += 1
            kept.append(normalized)

    print(json.dumps(dict(counters), indent=2))
    if args.inspect:
        for path in files:
            first = next(iter(iter_records(path)), None)
            if first is not None:
                print(f"{path.name}: {sorted(first.keys())}")
        return

    if not kept:
        raise SystemExit(
            "No eligible record found. Check the filters printed above and the "
            "record schema."
        )

    kept.sort(key=lambda record: (parse_date(record["commit_date"]), record["id"]))
    if args.sampling == "positive-preserving":
        positives = [record for record in kept if record["label"] == 1]
        negatives = [record for record in kept if record["label"] == 0]
        budget = int(len(positives) * args.neg_per_pos)
        if len(negatives) > budget:
            random.Random(args.seed).shuffle(negatives)
            negatives = negatives[:budget]
        kept = sorted(
            positives + negatives,
            key=lambda record: (parse_date(record["commit_date"]), record["id"]),
        )
        print(
            f"positive-preserving sampling: {len(positives)} positives + "
            f"{len(negatives)} negatives ({args.neg_per_pos}:1)"
        )
    elif args.max_instances and len(kept) > args.max_instances:
        # Sample evenly over commit order so that the time split still covers
        # the full period, then let split_by_time decide the boundaries.
        step = len(kept) / args.max_instances
        indices = sorted({int(index * step) for index in range(args.max_instances)})
        kept = [kept[index] for index in indices]
        kept.sort(key=lambda record: (parse_date(record["commit_date"]), record["id"]))

    splits = split_by_time(kept)
    for name, records in splits.items():
        path = normalized_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{name}: {len(records)} -> {path}")

    summary = {
        "raw": counters["raw"],
        "eligible": counters["eligible"],
        "filters": dict(counters),
        "total": len(kept),
        "splits": {
            name: {
                "instances": len(records),
                "vulnerable": sum(1 for record in records if record["label"] == 1),
                "non_vulnerable": sum(1 for record in records if record["label"] == 0),
                "mean_callers": round(
                    sum(len(record["callers"]) for record in records) / max(1, len(records)), 2
                ),
                "mean_callees": round(
                    sum(len(record["callees"]) for record in records) / max(1, len(records)), 2
                ),
                "date_range": [
                    min((record["commit_date"] for record in records), default=""),
                    max((record["commit_date"] for record in records), default=""),
                ],
            }
            for name, records in splits.items()
        },
    }
    summary["splits"]["total"] = {
        "instances": len(kept),
        "vulnerable": sum(1 for record in kept if record["label"] == 1),
        "non_vulnerable": sum(1 for record in kept if record["label"] == 0),
        "vulnerable_ratio": round(
            100 * sum(1 for record in kept if record["label"] == 1) / max(1, len(kept)), 2
        ),
        "mean_callers": round(
            sum(len(record["callers"]) for record in kept) / max(1, len(kept)), 2
        ),
        "mean_callees": round(
            sum(len(record["callees"]) for record in kept) / max(1, len(kept)), 2
        ),
    }
    languages = Counter(record["language"] for record in kept)
    summary["languages"] = dict(languages)
    summary["top_cwes"] = Counter(record["cwe"] for record in kept).most_common(15)
    (out / "stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
