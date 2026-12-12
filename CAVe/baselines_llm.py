#!/usr/bin/env python3
"""The LLM-based repository-level baselines, re-implemented on the shared backbone.

The six baselines used in the paper are LineVul, PDBERT, GRACE, Vul-RAG,
VulAgent and VulEval. LineVul and PDBERT are fine-tuned transformers and live
in ``baselines_ft.py``. The four LLM-based baselines are re-implemented here
so that they use exactly the same backbone, context budget, output parser and
binary decision rule as CAVe, so that the comparison isolates the detection
strategy rather than the backbone.

Every method receives the identical repository-level input (target function
plus caller/callee context), which mirrors the way function-level baselines
are adapted to repository-level detection.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from llm_client import ChatClient, parse_json_object

TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z_0-9]{2,}")

SYSTEM = (
    "You are an expert software security analyst specializing in C/C++ "
    "repository-level vulnerability detection."
)

JSON_CONTRACT = """
Return JSON only:
{
  "vulnerable": true or false,
  "location": "source code location or null",
  "cwe": "CWE identifier or null",
  "confidence": 0.0,
  "explanation": "concise security reasoning"
}
"""

DEFAULT_PROMPT = (
    "Analyze the repository context below and decide whether the target "
    "function contains a security vulnerability. Caller and callee functions "
    "are supplied because attacker-controlled data may cross function "
    "boundaries.\n" + JSON_CONTRACT
)

COT_PROMPT = (
    "Analyze the repository context below and decide whether the target "
    "function contains a security vulnerability. Reason step by step: (1) list "
    "attacker-controlled inputs, (2) list security-sensitive operations, "
    "(3) trace data flow across function boundaries, (4) evaluate the "
    "validation and bounds checks on the path, (5) state the decision.\n"
    + JSON_CONTRACT
)

GRACE_PROMPT = (
    "You are given a code graph summary and in-context demonstrations of "
    "vulnerable and benign repository-level cases. Use the graph structure "
    "(definition-use chains, call chains, control structures) together with "
    "the demonstrations to decide whether the target function is vulnerable.\n"
    + JSON_CONTRACT
)

VUL_RAG_PROMPT = (
    "You are given retrieved vulnerability knowledge from historical CVE "
    "fixes, followed by a repository-level code context. Use the retrieved "
    "knowledge to decide whether the target function is vulnerable.\n"
    + JSON_CONTRACT
)

VUL_EVAL_PROMPT = (
    "You are given the target function together with the vulnerability-related "
    "dependencies retrieved for it. Decide whether the target function is "
    "vulnerable, and justify the decision using the retrieved dependencies.\n"
    + JSON_CONTRACT
)

VULAGENT_LOCALIZE_PROMPT = (
    "You are the localization agent. Identify the security-sensitive "
    "operations and the attacker-controllable inputs in the repository "
    "context, and list the candidate trigger path between them.\n"
    "Return JSON only with the fields \"sinks\", \"sources\", \"trigger_path\"."
)

VULAGENT_HYPOTHESIZE_PROMPT = (
    "You are the hypothesis agent. Given the localization result and the "
    "repository context, state a vulnerability hypothesis and the defensive "
    "checks that would refute it.\n"
    "Return JSON only with the fields \"hypothesis\", \"required_guards\"."
)

VULAGENT_VERIFY_PROMPT = (
    "You are the verification agent. Decide whether the vulnerability "
    "hypothesis holds for the target function after checking the trigger path "
    "and the defensive guards present in the code.\n" + JSON_CONTRACT
)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text or "")]


class LexicalRetriever:
    """Token-overlap retrieval pool built only from the training split."""

    def __init__(self, records: Sequence[dict[str, Any]], top_k: int = 3) -> None:
        self.top_k = top_k
        self.entries: list[dict[str, Any]] = []
        for record in records:
            code = record.get("code") or ""
            if not code:
                continue
            tokens = Counter(tokenize(code))
            self.entries.append(
                {
                    "code": code,
                    "tokens": tokens,
                    "label": record.get("label"),
                    "cwe": record.get("cwe", ""),
                    "id": record.get("key"),
                    "project": record.get("project", ""),
                }
            )

    @classmethod
    def from_jsonl(cls, path: Path, top_k: int = 3) -> "LexicalRetriever":
        records = []
        if path.exists():
            with path.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        return cls(records, top_k=top_k)

    def query(self, code: str, top_k: int | None = None) -> list[dict[str, Any]]:
        top_k = top_k or self.top_k
        if not self.entries:
            return []
        query_tokens = Counter(tokenize(code))
        scored = []
        for entry in self.entries:
            overlap = sum(
                min(count, query_tokens.get(token, 0))
                for token, count in entry["tokens"].items()
            )
            scored.append((overlap, entry))
        scored.sort(key=lambda item: -item[0])
        return [entry for _, entry in scored[:top_k]]


def _finish(client: ChatClient, prompt: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = client.complete(prompt, system=SYSTEM)
    try:
        result = parse_json_object(raw)
    except json.JSONDecodeError:
        result = {"vulnerable": False, "confidence": 0.0, "explanation": raw[:400]}
    result.setdefault("confidence", 0.5)
    result["raw"] = raw
    result["llm_calls"] = 1
    if extra:
        result.update(extra)
    return result


def zero_shot(instance: dict[str, Any], client: ChatClient, **_: Any) -> dict[str, Any]:
    prompt = DEFAULT_PROMPT + f"\n### Repository context\n{instance['code']}\n"
    return _finish(client, prompt)


def cot(instance: dict[str, Any], client: ChatClient, **_: Any) -> dict[str, Any]:
    prompt = COT_PROMPT + f"\n### Repository context\n{instance['code']}\n"
    return _finish(client, prompt)


def grace(
    instance: dict[str, Any],
    client: ChatClient,
    retriever: LexicalRetriever | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Graph-structure context plus similarity-retrieved demonstrations."""
    demonstrations = retriever.query(instance["code"]) if retriever else []
    demo_text = "\n\n".join(
        f"[demonstration label={entry['label']}]\n{entry['code'][:2000]}"
        for entry in demonstrations
    )
    graph = _graph_summary(instance)
    prompt = (
        GRACE_PROMPT
        + f"\n### Code graph summary\n{graph}\n"
        + f"\n### In-context demonstrations\n{demo_text}\n"
        + f"\n### Repository context\n{instance['code']}\n"
    )
    return _finish(client, prompt, {"retrieved": len(demonstrations)})


def vul_rag(
    instance: dict[str, Any],
    client: ChatClient,
    retriever: LexicalRetriever | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Retrieve vulnerability knowledge built from the training split only."""
    demonstrations = retriever.query(instance["code"]) if retriever else []
    knowledge = "\n\n".join(
        f"[CWE={entry.get('cwe') or 'unknown'}] {entry['code'][:1200]}"
        for entry in demonstrations
    )
    prompt = (
        VUL_RAG_PROMPT
        + f"\n### Retrieved vulnerability knowledge\n{knowledge}\n"
        + f"\n### Repository context\n{instance['code']}\n"
    )
    return _finish(client, prompt, {"retrieved": len(demonstrations)})


def vul_eval(
    instance: dict[str, Any],
    client: ChatClient,
    retriever: LexicalRetriever | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Retrieve vulnerability-related dependencies and integrate them."""
    context = _graph_summary(instance)
    demonstrations = retriever.query(instance["code"], top_k=2) if retriever else []
    reference = "\n\n".join(entry["code"][:1200] for entry in demonstrations)
    prompt = (
        VUL_EVAL_PROMPT
        + f"\n### Retrieved vulnerability-related dependencies\n{context}\n"
        + f"\n### Reference cases\n{reference}\n"
        + f"\n### Repository context\n{instance['code']}\n"
    )
    return _finish(client, prompt, {"retrieved": len(demonstrations)})


def vul_agent(instance: dict[str, Any], client: ChatClient, **_: Any) -> dict[str, Any]:
    """Three specialized agents: localization, hypothesis, verification."""
    calls = 0
    localize = client.complete(
        VULAGENT_LOCALIZE_PROMPT + f"\n### Repository context\n{instance['code']}\n",
        system=SYSTEM,
    )
    calls += 1
    hypothesize = client.complete(
        VULAGENT_HYPOTHESIZE_PROMPT
        + f"\n### Localization result\n{localize}\n"
        + f"\n### Repository context\n{instance['code']}\n",
        system=SYSTEM,
    )
    calls += 1
    raw = client.complete(
        VULAGENT_VERIFY_PROMPT
        + f"\n### Localization result\n{localize}\n"
        + f"\n### Hypothesis\n{hypothesize}\n"
        + f"\n### Repository context\n{instance['code']}\n",
        system=SYSTEM,
    )
    calls += 1
    try:
        result = parse_json_object(raw)
    except json.JSONDecodeError:
        result = {"vulnerable": False, "confidence": 0.0, "explanation": raw[:400]}
    result.setdefault("confidence", 0.5)
    result["raw"] = raw
    result["agents"] = {"localization": localize[:1500], "hypothesis": hypothesize[:1500]}
    result["llm_calls"] = calls
    return result


def _graph_summary(instance: dict[str, Any]) -> str:
    pairs = instance.get("pairs") or []
    lines = [
        f"Target file: {instance.get('file', 'unknown')}",
        f"Callers: {instance.get('n_callers', 0)}, callees: {instance.get('n_callees', 0)}",
    ]
    if pairs:
        lines.append("Candidate source-sink flows recovered from the CPG:")
        for pair in pairs[:8]:
            lines.append(
                "  - {src} -> {sink} [{src_method} -> {sink_method}], "
                "ID={id}, DFPL={dfpl}, CDC={cdc}".format(
                    src=(pair.get("src_expr") or "?")[:80],
                    sink=pair.get("sink", "?"),
                    src_method=pair.get("src_method", "?"),
                    sink_method=pair.get("sink_method", "?"),
                    id=pair.get("id", 0),
                    dfpl=pair.get("dfpl", 0),
                    cdc=pair.get("cdc", 0),
                )
            )
    else:
        lines.append("No candidate source-sink flow was recovered from the CPG.")
    return "\n".join(lines)


LLM_BASELINES = {
    "zero_shot": zero_shot,
    "cot": cot,
    "grace": grace,
    "vul_rag": vul_rag,
    "vul_agent": vul_agent,
    "vul_eval": vul_eval,
}
