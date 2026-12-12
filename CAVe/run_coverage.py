#!/usr/bin/env python3
"""Candidate extraction and Case Difficulty Score (CDS) for ReposVul.

Pipeline per evaluation run:

1. render every repository-level instance (callees + target + callers) into
   one C/C++ translation unit,
2. build one Joern CPG for the rendered corpus and export the program
   structure IR (methods, parameters, call sites, control complexity),
3. run the inter-procedural propagation in ``interprocedural.py`` on the IR of
   each instance,
4. compute CDS and the difficulty tier from the hardest candidate pair,
5. write ``results/coverage_report.json`` and
   ``data/instances/candidates.jsonl``.

The source/sink catalog is frozen in ``emstudydataset/cave_rules_v2.json`` and
is never derived from labels.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import random

import config
from data_utils import load_split, normalize_label, render_repository_context
from interprocedural import build_ir, coverage_breakdown, extract_candidates, read_ir_records

JOERN_BIN = Path.home() / "tools" / "joern-cli"
JAVA_HOME = Path.home() / "tools" / "jdk17" / "Contents" / "Home"
EXPORT_SCRIPT = config.CODE_ROOT / "emstudydataset" / "joern_export_ir.sc"
RULES_FILE = config.CODE_ROOT / "emstudydataset" / "cave_rules_v2.json"

SPLITS = ("train", "valid", "test")


def joern_env() -> dict[str, str]:
    environment = dict(os.environ)
    environment["JAVA_HOME"] = str(JAVA_HOME)
    environment["PATH"] = f"{JAVA_HOME / 'bin'}:{JOERN_BIN}:{environment.get('PATH', '')}"
    return environment


def load_rules() -> dict:
    return json.loads(RULES_FILE.read_text(encoding="utf-8"))


def sink_cid_map(rules: dict) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for category in rules["sinks"].values():
        for api in category["apis"]:
            mapping[api] = max(mapping.get(api, 0), int(category["cid"]))
    return mapping


def input_api_set(rules: dict) -> set[str]:
    return set(rules["read_like_apis"]) | set(rules["sources"]["external_apis"])


def operation_sink_map(rules: dict) -> dict[str, dict]:
    """Translate the operation-sink section of the rules file into node keys."""
    mapping: dict[str, dict] = {}
    for entry in rules.get("operation_sinks", {}).values():
        node = entry.get("node")
        if not node:
            continue
        if node == "<operator>.assignment":
            # Handled by the store rule, which inspects the left-hand side.
            continue
        mapping[node] = {
            "cid": int(entry["cid"]),
            "tainted_args": tuple(entry.get("tainted_args", [1])),
            "label": entry.get("reasoning", node),
        }
    return mapping


def store_markers(rules: dict) -> tuple[str, ...]:
    entry = rules.get("operation_sinks", {}).get("memory_store", {})
    return tuple(entry.get("lhs_markers", ["->", "[", "*"]))


def render_instances(
    instance_dir: Path,
    normalized_dir: Path | None = None,
    splits: tuple[str, ...] = SPLITS,
    append_manifest: bool = False,
    sample: int | None = None,
    seed: int = 42,
) -> dict[str, dict]:
    """Write one translation unit per instance and return the manifest."""
    source_dir = instance_dir / "src"
    if source_dir.exists() and not append_manifest:
        shutil.rmtree(source_dir)
    source_dir.mkdir(parents=True)

    normalized_dir = normalized_dir or config.NORMALIZED_DIR
    manifest: dict[str, dict] = {}
    manifest_path = instance_dir / "instances.jsonl"
    mode = "a" if append_manifest and manifest_path.exists() else "w"
    with manifest_path.open(mode, encoding="utf-8") as handle:
        for split in splits:
            try:
                records = load_split(split, root=normalized_dir)
            except SystemExit:
                continue
            if sample and len(records) > sample:
                records = random.Random(seed).sample(records, sample)
            for index, record in enumerate(records):
                name = f"{split}_{index:06d}.c"
                parts = (
                    list(record.get("callees", []))
                    + [record.get("target", "")]
                    + list(record.get("callers", []))
                )
                (source_dir / name).write_text("\n\n".join(parts), encoding="utf-8")
                entry = {
                    "key": record.get("id") or f"{split}_{index:06d}",
                    "file": name,
                    "split": split,
                    "label": normalize_label(record.get("label")),
                    "language": record.get("language", ""),
                    "project": record.get("project", ""),
                    "commit_date": record.get("commit_date", ""),
                    "cwe": record.get("cwe", ""),
                    "n_callers": len(record.get("callers", [])),
                    "n_callees": len(record.get("callees", [])),
                }
                manifest[name] = entry
                handle.write(
                    json.dumps(
                        {**entry, "code": render_repository_context(record)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    return manifest


def iter_batches(instance_dir: Path, work: Path, batch_size: int = 400):
    """Yield ``(file names, IR path)`` for each batch of the rendered corpus.

    A single CPG over several thousand translation units exhausts the frontend,
    and the exported IR of the full corpus does not fit in memory, so the
    corpus is parsed and analysed one batch at a time. Each batch gets its own
    CPG and its own IR file, and the caller consumes the IR before the batch is
    removed.
    """
    work.mkdir(parents=True, exist_ok=True)
    environment = joern_env()
    sources = sorted((instance_dir / "src").glob("*.c"))
    batch_dir = work / "batches"
    for index in range(0, len(sources), batch_size):
        chunk = sources[index : index + batch_size]
        chunk_root = batch_dir / f"batch_{index // batch_size:04d}"
        if chunk_root.exists():
            shutil.rmtree(chunk_root)
        chunk_src = chunk_root / "src"
        chunk_src.mkdir(parents=True)
        for source in chunk:
            shutil.copy2(source, chunk_src / source.name)

        cpg = chunk_root / "cpg.bin"
        subprocess.run(
            ["joern-parse", str(chunk_src), "-o", str(cpg)],
            cwd=chunk_root,
            env=environment,
            check=True,
        )
        chunk_ir = chunk_root / "ir.jsonl"
        environment.update({"CAVE_CPG": str(cpg), "CAVE_OUT": str(chunk_ir)})
        subprocess.run(
            ["joern", "--script", str(EXPORT_SCRIPT)],
            cwd=chunk_root,
            env=environment,
            check=True,
        )
        print(f"exported batch {index // batch_size + 1} ({len(chunk)} files)")
        try:
            yield [source.name for source in chunk], chunk_ir
        finally:
            shutil.rmtree(chunk_root, ignore_errors=True)


def iter_cached_batches(work: Path):
    """Reuse IR files produced by an earlier run with ``--keep-batches``."""
    batch_dir = work / "batches"
    for chunk_root in sorted(batch_dir.glob("batch_*")):
        chunk_ir = chunk_root / "ir.jsonl"
        if not chunk_ir.exists():
            continue
        names = [path.name for path in sorted((chunk_root / "src").glob("*.c"))]
        yield names, chunk_ir


def _keeping_batches(instance_dir: Path, work: Path, batch_size: int, keep: bool):
    """Wrap ``iter_batches`` so that batch directories survive when requested."""
    if not keep:
        yield from iter_batches(instance_dir, work, batch_size)
        return

    work.mkdir(parents=True, exist_ok=True)
    environment = joern_env()
    sources = sorted((instance_dir / "src").glob("*.c"))
    batch_dir = work / "batches"
    for index in range(0, len(sources), batch_size):
        chunk = sources[index : index + batch_size]
        chunk_root = batch_dir / f"batch_{index // batch_size:04d}"
        if chunk_root.exists():
            shutil.rmtree(chunk_root)
        chunk_src = chunk_root / "src"
        chunk_src.mkdir(parents=True)
        for source in chunk:
            shutil.copy2(source, chunk_src / source.name)
        cpg = chunk_root / "cpg.bin"
        subprocess.run(
            ["joern-parse", str(chunk_src), "-o", str(cpg)],
            cwd=chunk_root,
            env=environment,
            check=True,
        )
        environment.update({"CAVE_CPG": str(cpg), "CAVE_OUT": str(chunk_root / "ir.jsonl")})
        subprocess.run(
            ["joern", "--script", str(EXPORT_SCRIPT)],
            cwd=chunk_root,
            env=environment,
            check=True,
        )
        cpg.unlink(missing_ok=True)
        print(f"exported batch {index // batch_size + 1} ({len(chunk)} files)")
        yield [source.name for source in chunk], chunk_root / "ir.jsonl"


def compute_cds(pair: dict) -> float:
    weights = config.CDS_WEIGHTS
    return round(
        weights["id"] * pair.get("id", 0)
        + weights["dfpl"] * pair.get("dfpl", 0)
        + weights["cdc"] * pair.get("cdc", 0)
        + weights["cid"] * pair.get("cid", 3),
        3,
    )


def tier_of(cds: float) -> str:
    if cds < config.CDS_TIERS["simple"]:
        return "simple"
    if cds < config.CDS_TIERS["medium"]:
        return "medium"
    return "complex"


def analyze_files(
    manifest: dict[str, dict], ir_path: Path, file_names: list[str] | None = None
) -> list[dict]:
    """Build the IR and run the propagation for a subset of the manifest."""
    rules = load_rules()
    sink_cid = sink_cid_map(rules)
    input_apis = input_api_set(rules)
    operation_sinks = operation_sink_map(rules)
    markers = store_markers(rules)
    records = read_ir_records(ir_path) if ir_path.exists() else []

    instances: list[dict] = []
    for name, entry in manifest.items():
        if file_names is not None and name not in file_names:
            continue
        ir = build_ir(records, input_apis, sink_cid, name, operation_sinks)
        ir.store_markers = markers
        # Two-level trigger: a candidate is either a source-sink pair whose
        # origin is traced to an entry point of the instance (anchor "pair"),
        # or a sink that consumes a value which is not locally defined but
        # whose entry point lies outside the visible context (anchor "sink").
        pairs = extract_candidates(ir, require_origin=False)
        for pair in pairs:
            pair["cds"] = compute_cds(pair)
        # A traced source-sink pair always carries more structural evidence
        # than a sink that merely consumes a non-local value, so it is preferred
        # as the curriculum anchor regardless of the CDS arithmetic.
        best = (
            max(
                pairs,
                key=lambda pair: (
                    pair.get("anchored_on") == "pair",
                    pair["cds"],
                    pair["id"],
                ),
            )
            if pairs
            else None
        )
        instances.append(
            {
                **entry,
                "n_pairs": len(pairs),
                "cds": best["cds"] if best else None,
                "tier": tier_of(best["cds"]) if best else None,
                "best_pair": best,
                "pairs": sorted(pairs, key=lambda pair: -pair["cds"])[:10],
            }
        )
    return instances


def summarize(instances: list[dict]) -> dict:
    """Aggregate per-instance results into the coverage report."""

    stats: Counter[str] = Counter()
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for instance in instances:
        covered = instance["n_pairs"] > 0
        split = instance["split"]
        stats["total"] += 1
        by_split[split]["total"] += 1
        stats["covered" if covered else "uncovered"] += 1
        by_split[split]["covered" if covered else "uncovered"] += 1
        label = instance["label"]
        if label == 1:
            stats["vul_total"] += 1
            stats["vul_covered" if covered else "vul_uncovered"] += 1
        elif label == 0:
            stats["benign_total"] += 1
            stats["benign_covered" if covered else "benign_uncovered"] += 1

    def pct(part: int, whole: int) -> float:
        return round(100 * part / whole, 2) if whole else 0.0

    covered = [instance for instance in instances if instance["best_pair"]]
    deciles: Counter[str] = Counter()
    for instance in covered:
        deciles[f"id_{min(instance['best_pair']['id'], 4)}"] += 1
    pair_anchored = [
        instance for instance in covered if instance["best_pair"].get("anchored_on") == "pair"
    ]
    sink_anchored = [
        instance for instance in covered if instance["best_pair"].get("anchored_on") == "sink"
    ]

    report = {
        "total": stats["total"],
        "covered": stats["covered"],
        "uncovered": stats["uncovered"],
        "coverage_pct": pct(stats["covered"], stats["total"]),
        "vul_total": stats["vul_total"],
        "vul_covered": stats["vul_covered"],
        "vul_coverage_pct": pct(stats["vul_covered"], stats["vul_total"]),
        "benign_total": stats["benign_total"],
        "benign_covered": stats["benign_covered"],
        "benign_coverage_pct": pct(stats["benign_covered"], stats["benign_total"]),
        "splits": {
            split: {
                "total": counts["total"],
                "covered": counts["covered"],
                "coverage_pct": pct(counts["covered"], counts["total"]),
            }
            for split, counts in sorted(by_split.items())
        },
        "tiers": dict(Counter(instance["tier"] for instance in covered)),
        "inter_procedural_depth": dict(sorted(deciles.items())),
        "mean_inter_procedural_depth": round(
            sum(instance["best_pair"]["id"] for instance in covered) / max(1, len(covered)), 3
        ),
        "mean_dataflow_path_length": round(
            sum(instance["best_pair"]["dfpl"] for instance in covered) / max(1, len(covered)), 3
        ),
        "mean_control_complexity": round(
            sum(instance["best_pair"]["cdc"] for instance in covered) / max(1, len(covered)), 3
        ),
        "covered_with_boundary": sum(
            1 for instance in covered if instance["best_pair"]["id"] >= 1
        ),
        "covered_with_boundary_pct": pct(
            sum(1 for instance in covered if instance["best_pair"]["id"] >= 1),
            len(covered),
        ),
        "anchor_levels": {
            "pair_anchored": len(pair_anchored),
            "pair_anchored_pct": pct(len(pair_anchored), stats["total"]),
            "sink_anchored": len(sink_anchored),
            "sink_anchored_pct": pct(len(sink_anchored), stats["total"]),
        },
        "sink_kinds": dict(
            Counter(instance["best_pair"].get("sink_kind", "?") for instance in covered)
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", default=str(config.INSTANCE_DIR))
    parser.add_argument("--work", default=str(config.JOERN_DIR))
    parser.add_argument("--skip-joern", action="store_true", help="reuse an existing ir.jsonl")
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument(
        "--keep-batches",
        action="store_true",
        help="keep the per-batch IR files so the analysis can be re-run without parsing again",
    )
    parser.add_argument(
        "--reuse-batches",
        action="store_true",
        help="skip Joern and analyse the IR files kept by --keep-batches",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="render only N instances per split (used for diagnostics)",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="report how many instances have a sink hit, a traced pair, or a sink anchor",
    )
    parser.add_argument(
        "--splits",
        default="all",
        help="comma-separated splits to render, or 'all' (default)",
    )
    args = parser.parse_args()

    config.ensure_dirs()
    instance_dir = Path(args.instances).expanduser().resolve()
    work = Path(args.work).expanduser().resolve()

    if not RULES_FILE.exists():
        raise SystemExit(f"Missing frozen catalog: {RULES_FILE}")

    splits = SPLITS if args.splits == "all" else tuple(
        part.strip() for part in args.splits.split(",") if part.strip()
    )
    unknown = [split for split in splits if split not in SPLITS]
    if unknown:
        raise SystemExit(f"Unknown splits: {unknown}")

    manifest = render_instances(instance_dir, splits=splits, sample=args.sample)
    print(f"Rendered {len(manifest)} repository-level instances")
    if args.reuse_batches:
        batch_source = lambda: iter_cached_batches(work)
    else:
        batch_source = lambda: _keeping_batches(
            instance_dir, work, args.batch_size, args.keep_batches
        )

    if args.diagnostics:
        rules = load_rules()
        sink_cid = sink_cid_map(rules)
        input_apis = input_api_set(rules)
        operation_sinks = operation_sink_map(rules)
        markers = store_markers(rules)
        counters: Counter[str] = Counter()
        by_split: dict[str, Counter[str]] = defaultdict(Counter)
        for file_names, ir_path in batch_source():
            records = read_ir_records(ir_path)
            for name in file_names:
                entry = manifest[name]
                ir = build_ir(records, input_apis, sink_cid, name, operation_sinks)
                ir.store_markers = markers
                breakdown = coverage_breakdown(ir)
                for key, value in breakdown.items():
                    if value > 0:
                        counters[key] += 1
                        by_split[entry["split"]][key] += 1
        total = len(manifest)
        report = {
            "instances": total,
            "with_catalog_sink": counters["sinks"],
            "with_catalog_sink_pct": round(100 * counters["sinks"] / total, 2),
            "with_traced_pair": counters["pairs"],
            "with_traced_pair_pct": round(100 * counters["pairs"] / total, 2),
            "with_sink_anchor": counters["candidates_with_sink_anchor"],
            "with_sink_anchor_pct": round(
                100 * counters["candidates_with_sink_anchor"] / total, 2
            ),
            "by_split": {split: dict(counts) for split, counts in sorted(by_split.items())},
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        (config.RESULT_DIR / "coverage_diagnostics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return

    instances: list[dict] = []
    if args.skip_joern:
        instances = analyze_files(manifest, work / "ir.jsonl")
    else:
        for file_names, ir_path in batch_source():
            instances.extend(analyze_files(manifest, ir_path, file_names))

    report = summarize(instances)
    (config.RESULT_DIR / "coverage_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (instance_dir / "candidates.jsonl").open("w", encoding="utf-8") as handle:
        for instance in instances:
            handle.write(json.dumps(instance, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote {config.RESULT_DIR / 'coverage_report.json'}")


if __name__ == "__main__":
    main()
