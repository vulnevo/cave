#!/usr/bin/env python3
"""Offline smoke test for the ReposVul experiment harness.

Runs the whole pipeline on synthetic data without touching the network or
Joern, so that a broken environment is detected before an expensive run:

    python selftest.py
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import config
import metrics
import run_coverage
from cave_pipeline import CavePipeline
from data_utils import write_jsonl


class FakeClient:
    """Deterministic stand-in for the backbone, used to exercise CAVe offline."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt: str, system: str | None = None, **overrides: object) -> str:
        self.calls += 1
        if "context extractor" in (system or ""):
            return json.dumps(
                {
                    "source_sink_summary": "input reaches strcpy",
                    "security_conditions": ["input != NULL"],
                    "progressive_insights": ["bounds are unchecked"],
                }
            )
        if "first stage of a vulnerability analysis curriculum" in prompt:
            return json.dumps(
                {
                    "code": "void f(char *s){char b[8];strcpy(b,s);}",
                    "weakness_pattern": "unbounded copy",
                    "expected_cds": 4.0,
                }
            )
        if "next stage of a vulnerability analysis curriculum" in prompt:
            return json.dumps(
                {
                    "code": "void g(char *s){helper(s);} void helper(char *s){char b[8];strcpy(b,s);}",
                    "weakness_pattern": "unbounded copy across a call",
                    "expected_cds": 7.0,
                }
            )
        return json.dumps(
            {
                "vulnerable": True,
                "location": "strcpy",
                "cwe": "CWE-120",
                "confidence": 0.9,
                "explanation": "attacker-controlled input reaches an unbounded copy",
            }
        )

    def report(self) -> dict:
        return {"calls": self.calls}


def synthetic_record(index: int, split: str) -> dict:
    target = (
        "int handle_request(char *input) {\n"
        "    char buffer[32];\n"
        "    if (input == 0) { return -1; }\n"
        "    strcpy(buffer, input);\n"
        "    return 0;\n"
        "}\n"
    )
    callee = (
        "static char *read_from_peer(int fd) {\n"
        "    static char data[256];\n"
        "    read(fd, data, sizeof(data));\n"
        "    return data;\n"
        "}\n"
    )
    caller = (
        "int serve(int fd) {\n"
        "    char *payload = read_from_peer(fd);\n"
        "    return handle_request(payload);\n"
        "}\n"
    )
    return {
        "id": f"{split}-{index:04d}",
        "project": "demo",
        "commit_date": f"2021-01-{index % 28 + 1:02d}",
        "language": "C",
        "cwe": "CWE-120",
        "label": index % 2,
        "target": target,
        "callers": [caller],
        "callees": [callee],
    }


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="cave-selftest-"))
    try:
        normalized = workspace / "normalized"
        normalized.mkdir(parents=True)
        for split, count in (("train", 8), ("valid", 2), ("test", 4)):
            write_jsonl(
                normalized / f"{split}.jsonl",
                [synthetic_record(index, split) for index in range(count)],
            )

        # 1. Render translation units and the prompt payload.
        instance_dir = workspace / "instances"
        manifest = run_coverage.render_instances(instance_dir, normalized_dir=normalized)
        assert len(manifest) == 14, manifest
        assert (instance_dir / "instances.jsonl").exists()

        # 2. Collect a synthetic Joern IR with one inter-procedural flow.
        #    serve(ext) -> handle_request(payload = ext) -> strcpy(buffer, input)
        ir_path = workspace / "ir.jsonl"
        with ir_path.open("w", encoding="utf-8") as handle:
            for name in list(manifest)[:6]:
                for record in (
                    {"kind": "method", "file": name, "name": "serve", "returns": []},
                    {"kind": "method", "file": name, "name": "handle_request", "returns": []},
                    {"kind": "param", "file": name, "method": "serve", "index": 1, "name": "ext"},
                    {"kind": "param", "file": name, "method": "handle_request", "index": 1, "name": "input"},
                    {
                        "kind": "call",
                        "file": name,
                        "name": "<operator>.assignment",
                        "method": "serve",
                        "cdc": 0,
                        "callee": "<operator>.assignment",
                        "args": [
                            {"index": 1, "code": "payload", "name": "payload", "line": 3},
                            {"index": 2, "code": "ext", "name": "ext", "line": 3},
                        ],
                    },
                    {
                        "kind": "call",
                        "file": name,
                        "name": "handle_request",
                        "method": "serve",
                        "cdc": 0,
                        "callee": "handle_request",
                        "args": [{"index": 1, "code": "payload", "name": "payload", "line": 4}],
                    },
                    {
                        "kind": "call",
                        "file": name,
                        "name": "strcpy",
                        "method": "handle_request",
                        "cdc": 1,
                        "callee": "strcpy",
                        "args": [
                            {"index": 1, "code": "buffer", "name": "buffer", "line": 5},
                            {"index": 2, "code": "input", "name": "input", "line": 5},
                        ],
                    },
                ):
                    handle.write(json.dumps(record) + "\n")
        instances = run_coverage.analyze_files(manifest, ir_path)
        report = run_coverage.summarize(instances)
        assert report["total"] == 14
        assert report["covered"] == 6, report
        assert report["mean_inter_procedural_depth"] == 1.0
        # strcpy is a bounds/length sink (CID=3), so
        # CDS = 2.0*ID + 1.0*DFPL + 0.5*CDC + 1.0*CID = 2 + 2 + 0.5 + 3 = 7.5.
        assert report["tiers"] == {"medium": 6}, report["tiers"]
        assert {instance["tier"] for instance in instances if instance["tier"]} == {
            "medium"
        }, {instance["tier"] for instance in instances}

        # 3. Metrics and the paired significance test.
        labels = [1, 1, 0, 0, 1, 0, 1, 0]
        preds = [1, 1, 0, 1, 1, 0, 0, 0]
        result = metrics.scores(labels, preds)
        assert result["f1"] == 75.0, result
        pvalue, _ = metrics.exact_wilcoxon_p([1, 1, 1, -1, 0, 0])
        assert 0.0 <= pvalue <= 1.0
        assert len(metrics.holm_correction([0.01, 0.04, 0.2])) == 3

        # 4. CAVe end to end in offline mode: curriculum route and fallback.
        covered_instance = next(i for i in instances if i["n_pairs"])
        pipeline = CavePipeline(FakeClient())  # type: ignore[arg-type]
        prediction = pipeline.predict(covered_instance)
        assert prediction["route"] == "curriculum", prediction
        assert prediction["curriculum_size"] == 3, prediction["curriculum_size"]
        # 3 foundation syntheses + 2 advance syntheses + 3 detections
        # + 3 context extractions + 1 final detection = 12 calls.
        assert prediction["llm_calls"] == 12, prediction["llm_calls"]

        uncovered_instance = next(i for i in instances if not i["n_pairs"])
        fallback = CavePipeline(FakeClient()).predict(uncovered_instance)  # type: ignore[arg-type]
        assert fallback["route"] == "fallback", fallback
        assert fallback["curriculum_size"] == 0

        print("selftest OK")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


if __name__ == "__main__":
    main()
