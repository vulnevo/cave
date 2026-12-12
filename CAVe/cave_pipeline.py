#!/usr/bin/env python3
"""CAVe: candidate-guided curriculum construction and progressive analysis.

The pipeline is training-free. For a repository-level instance it

1. reads the candidate source-sink pairs produced by ``run_coverage.py``
   (empty sets fall back to direct analysis),
2. orders the evidence by the Case Difficulty Score (CDS),
3. synthesizes a foundation curriculum with CAVe-Base and an intermediate
   curriculum with CAVe-Advance,
4. analyzes the curriculum in increasing difficulty order with CAVe-Explore,
   transferring structured reasoning through the ``Ctx`` extractor, and
5. refines the curriculum when an analysis is low-confidence or incoherent.

No ground-truth label or ground-truth CWE annotation is read anywhere in this
module; the only inputs are code, the structural candidate pairs, and the
model output.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
import random
from typing import Any

import config
from llm_client import ChatClient, parse_json_object

DETECT_SYSTEM = (
    "You are an expert software security analyst specializing in C/C++ "
    "repository-level vulnerability detection."
)

DETECT_PROMPT = """Analyze the repository context below and determine whether the target function contains a security vulnerability.

The context is extracted from a real repository. Callee functions may propagate data into the target function; caller functions may supply the target function with data.

Your analysis should:
1. identify potentially attacker-controlled inputs;
2. identify security-sensitive operations;
3. reason about whether data can propagate from the input to the sensitive operation across function boundaries;
4. consider relevant control-flow conditions and validation logic;
5. return a binary vulnerability decision.

Return JSON only, in the following format:
{
  "vulnerable": true or false,
  "location": "source code location or null",
  "cwe": "CWE identifier or null",
  "confidence": 0.0,
  "explanation": "concise security reasoning"
}
"""

CANDIDATE_BLOCK = """### Structural evidence (extracted with a static Code Property Graph)
Curriculum anchor {index} of {count} for this instance (anchor type: {anchor}):
- sink operation: {sink} (sink-category difficulty CID={cid})
- enclosing sink function: {sink_method}
- control-dependency complexity (CDC): {cdc}
- Case Difficulty Score (CDS): {cds}
{provenance}

Use this evidence as a structural hint only. Confirm or reject it from the code.
"""

PROVENANCE_PAIR = """- traced source expression: {source}
- enclosing source function: {src_method}
- method chain traversed by the flow: {chain}
- data-flow path length (DFPL): {dfpl}
- inter-procedural depth (ID, function boundaries crossed): {id}"""

PROVENANCE_SINK = """- the value consumed by this operation is not locally defined, but its entry point
  lies outside the caller/callee context available for this instance, so no
  source-sink chain is reported. Treat the sink category and the guard
  structure as the evidence."""

# Ablation variants reported in the component analysis. ``full`` is the
# complete pipeline; the others remove or perturb exactly one design element so
# that the difference is attributable to that element.
VARIANTS = (
    "full",
    "no_base",
    "no_advance",
    "random_order",
    "flat_context",
    "no_candidate",
    "candidate_context_only",
)

CTX_SYSTEM = "You are a security reasoning context extractor."

CTX_PROMPT = """Given the vulnerability analysis of the current curriculum instance, extract only the reasoning information that can be transferred to a more structurally complex instance.

Return valid JSON with exactly three fields:
{
  "source_sink_summary": "A concise description of how attacker-controlled data reaches the security-sensitive operation.",
  "security_conditions": [
    "Security-relevant condition 1",
    "Security-relevant condition 2"
  ],
  "progressive_insights": [
    "Reasoning insight introduced by the current instance",
    "Reasoning insight that should remain useful for the next instance"
  ]
}

Rules:
- Use only information supported by the current code and analysis.
- Do not introduce the ground-truth vulnerability label.
- Do not invent source or sink relationships.
- Preserve security-relevant control-flow conditions.
- Focus on reusable reasoning rather than surface-level code details.
- Return JSON only.

Current code:
[CODE]

Current analysis:
[ANALYSIS]
"""

SYNTH_BASE_PROMPT = """You are constructing the first stage of a vulnerability analysis curriculum.

Given the structural sketch of one candidate source-sink pair, write a small, self-contained, compilable C or C++ function that:
- preserves the same weakness pattern as the candidate pair;
- reaches the same sink category;
- removes unnecessary structural complexity: no cross-function calls, no indirect dispatch, no nested validation;
- keeps the source-sink flow short and direct;
- is a realistic, plausible code pattern rather than a toy placeholder.

Return JSON only:
{
  "code": "the complete C/C++ function",
  "weakness_pattern": "one sentence describing the preserved weakness",
  "expected_cds": 0.0
}

Candidate pair:
[PAIR]
"""

SYNTH_ADVANCE_PROMPT = """You are constructing the next stage of a vulnerability analysis curriculum.

Starting from the foundation instance, produce a structurally more complex C/C++ snippet that preserves the same weakness pattern but:
{focus}
- stays inside one translation unit so the source-sink flow remains reachable;
- is a plausible repository-level code pattern.

Return JSON only:
{
  "code": "the complete C/C++ code",
  "weakness_pattern": "one sentence describing the preserved weakness",
  "expected_cds": 0.0
}

Foundation instance:
[FOUNDATION]

Target structural sketch (the difficulty the curriculum is bridging towards):
[TARGET]
"""

ADVANCE_FOCUS = [
    "- adds one callee helper function through which the tainted data must pass;",
    "- adds one callee helper function and one conditional guard around the sink;",
    "- adds two helper functions and one validation branch that does not fully sanitize the data;",
    "- adds nested conditionals and a length dependency between the source and the sink;",
]


@dataclass
class CurriculumStep:
    code: str
    cds: float
    origin: str
    analysis: str = ""
    confidence: float = 0.5
    prediction: dict[str, Any] = field(default_factory=dict)


class CavePipeline:
    """Training-free curriculum pipeline."""

    def __init__(
        self,
        client: ChatClient,
        n_foundation: int | None = None,
        n_advance: int | None = None,
        max_refinements: int | None = None,
        variant: str = "full",
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
        self.client = client
        self.variant = variant
        self.n_foundation = n_foundation or config.N_FOUNDATION
        self.n_advance = n_advance or config.N_ADVANCE
        self.max_refinements = (
            max_refinements
            if max_refinements is not None
            else config.MAX_REFINEMENT_ROUNDS
        )
        # The pipeline is shared across worker threads, so the per-instance call
        # counter is thread-local rather than an instance attribute.
        self._local = threading.local()

    @property
    def calls_per_instance(self) -> int:
        return getattr(self._local, "calls", 0)

    @calls_per_instance.setter
    def calls_per_instance(self, value: int) -> None:
        self._local.calls = value

    # ------------------------------------------------------------- detection
    def _detect(self, code: str, context: str = "") -> dict[str, Any]:
        prompt = DETECT_PROMPT
        if context:
            prompt += (
                "\n### Transferred reasoning from easier curriculum stages\n"
                f"{context}\n"
            )
        prompt += f"\n### Repository context\n{code}\n"
        raw = self.client.complete(prompt, system=DETECT_SYSTEM)
        self.calls_per_instance += 1
        try:
            result = parse_json_object(raw)
        except json.JSONDecodeError:
            return {
                "vulnerable": False,
                "location": None,
                "cwe": None,
                "confidence": 0.0,
                "explanation": raw[:500],
                "parse_error": True,
            }
        result.setdefault("confidence", 0.5)
        result["raw"] = raw
        return result

    def _extract_context(self, code: str, analysis: dict[str, Any]) -> str:
        prompt = CTX_PROMPT.replace("[CODE]", code).replace(
            "[ANALYSIS]", analysis.get("raw") or json.dumps(analysis, ensure_ascii=False)
        )
        raw = self.client.complete(prompt, system=CTX_SYSTEM)
        self.calls_per_instance += 1
        try:
            structured = parse_json_object(raw)
        except json.JSONDecodeError:
            return ""
        return json.dumps(structured, ensure_ascii=False, indent=2)

    # ----------------------------------------------------------- curriculum
    def _candidate_block(
        self, pair: dict[str, Any], index: int, count: int
    ) -> str:
        anchored_on = pair.get("anchored_on", "pair")
        if anchored_on == "pair":
            provenance = PROVENANCE_PAIR.format(
                source=(pair.get("src_expr") or "").strip()[:200],
                src_method=pair.get("src_method", ""),
                chain=" -> ".join(pair.get("chain") or []),
                dfpl=pair.get("dfpl", 0),
                id=pair.get("id", 0),
            )
        else:
            provenance = PROVENANCE_SINK
        return CANDIDATE_BLOCK.format(
            index=index,
            count=count,
            anchor=anchored_on,
            sink=pair.get("sink", ""),
            cid=pair.get("cid", 3),
            sink_method=pair.get("sink_method", ""),
            cdc=pair.get("cdc", 0),
            cds=pair.get("cds", 0.0),
            provenance=provenance,
        )

    def _foundation(self, pairs: list[dict[str, Any]]) -> list[CurriculumStep]:
        steps: list[CurriculumStep] = []
        block = self._candidate_block(pairs[0], 1, len(pairs))
        for _ in range(self.n_foundation):
            raw = self.client.complete(
                SYNTH_BASE_PROMPT.replace("[PAIR]", block), system=DETECT_SYSTEM
            )
            self.calls_per_instance += 1
            try:
                payload = parse_json_object(raw)
            except json.JSONDecodeError:
                continue
            code = (payload.get("code") or "").strip()
            if code:
                steps.append(CurriculumStep(code=code, cds=0.0, origin="base"))
        return steps

    def _structure_block(self, instance: dict[str, Any]) -> str:
        """Structural sketch used by the w/o Candidate Information control.

        The control keeps the curriculum machinery but removes the candidate
        source-sink evidence, so the only structural input is the repository
        context itself.
        """
        return (
            "### Structural evidence (candidate information withheld)\n"
            f"- caller functions available: {instance.get('n_callers', 0)}\n"
            f"- callee functions available: {instance.get('n_callees', 0)}\n"
            "- the target function is analysed together with the caller and "
            "callee bodies in the repository context below\n"
        )

    def _foundation_from_structure(self, instance: dict[str, Any]) -> list[CurriculumStep]:
        steps: list[CurriculumStep] = []
        block = self._structure_block(instance)
        for _ in range(self.n_foundation):
            raw = self.client.complete(
                SYNTH_BASE_PROMPT.replace("[PAIR]", block), system=DETECT_SYSTEM
            )
            self.calls_per_instance += 1
            try:
                payload = parse_json_object(raw)
            except json.JSONDecodeError:
                continue
            code = (payload.get("code") or "").strip()
            if code:
                steps.append(CurriculumStep(code=code, cds=0.0, origin="base"))
        return steps

    def _advance(
        self, best_pair: dict[str, Any], foundation: CurriculumStep
    ) -> list[CurriculumStep]:
        return self._advance_from(self._candidate_block(best_pair, 1, 1), foundation)

    def _advance_from(
        self, target_sketch: str, foundation: CurriculumStep
    ) -> list[CurriculumStep]:
        steps: list[CurriculumStep] = []
        previous = foundation.code
        for index in range(self.n_advance):
            focus = ADVANCE_FOCUS[min(index, len(ADVANCE_FOCUS) - 1)]
            prompt = (
                SYNTH_ADVANCE_PROMPT.replace("{focus}", focus)
                .replace("[FOUNDATION]", previous)
                .replace("[TARGET]", target_sketch)
            )
            raw = self.client.complete(prompt, system=DETECT_SYSTEM)
            self.calls_per_instance += 1
            try:
                payload = parse_json_object(raw)
            except json.JSONDecodeError:
                continue
            code = (payload.get("code") or "").strip()
            if not code:
                continue
            steps.append(CurriculumStep(code=code, cds=0.0, origin="advance"))
            previous = code
        return steps

    # ------------------------------------------------------------- exploring
    def _explore(self, steps: list[CurriculumStep], target_code: str) -> dict[str, Any]:
        transferred = ""
        for step in steps:
            prediction = self._detect(step.code, transferred)
            step.analysis = prediction.get("raw", "")
            step.confidence = float(prediction.get("confidence") or 0.0)
            step.prediction = prediction
            transferred = self._extract_context(step.code, prediction)
        return self._detect(target_code, transferred)

    def _incoherent(self, prediction: dict[str, Any]) -> bool:
        if prediction.get("parse_error"):
            return True
        if float(prediction.get("confidence") or 0.0) < 0.60:
            return True
        return len(str(prediction.get("explanation") or "").strip()) < 20

    def _refine(self, steps: list[CurriculumStep]) -> list[CurriculumStep]:
        """Insert one intermediate instance between the last two levels."""
        if len(steps) < 2:
            return steps
        prompt = (
            SYNTH_ADVANCE_PROMPT.replace(
                "{focus}",
                "- targets the midpoint difficulty between the two sketches below;",
            )
            .replace("[FOUNDATION]", steps[-2].code)
            .replace("[TARGET]", steps[-1].code)
        )
        raw = self.client.complete(prompt, system=DETECT_SYSTEM)
        self.calls_per_instance += 1
        try:
            payload = parse_json_object(raw)
        except json.JSONDecodeError:
            return steps
        code = (payload.get("code") or "").strip()
        if not code:
            return steps
        middle = CurriculumStep(code=code, cds=0.0, origin="refinement")
        return steps[:-1] + [middle, steps[-1]]

    # -------------------------------------------------------------- pipeline
    def predict(self, instance: dict[str, Any]) -> dict[str, Any]:
        self.calls_per_instance = 0
        pairs = [pair for pair in (instance.get("pairs") or []) if pair]
        best_pair = instance.get("best_pair") or (pairs[0] if pairs else None)
        code = instance.get("code", "")

        # Candidate-context-only control: the candidate evidence is injected
        # into the detection prompt and no curriculum is built.
        if self.variant == "candidate_context_only":
            if best_pair:
                context = self._candidate_block(best_pair, 1, max(1, len(pairs)))
            else:
                context = "No candidate source-sink evidence was recovered."
            prediction = self._detect(code, context)
            prediction["route"] = "candidate_context"
            prediction["curriculum_size"] = 0
            prediction["llm_calls"] = self.calls_per_instance
            return prediction

        if not best_pair or not instance.get("cds"):
            prediction = self._detect(code)
            prediction["route"] = "fallback"
            prediction["curriculum_size"] = 0
            prediction["llm_calls"] = self.calls_per_instance
            return prediction

        if self.variant == "no_candidate":
            foundation = self._foundation_from_structure(instance)
        else:
            foundation = self._foundation(pairs)
        if not foundation:
            prediction = self._detect(code)
            prediction["route"] = "fallback_synthesis_failed"
            prediction["curriculum_size"] = 0
            prediction["llm_calls"] = self.calls_per_instance
            return prediction

        if self.variant == "no_base":
            # The curriculum starts from the intermediate stage only.
            steps: list[CurriculumStep] = []
            target_sketch = self._candidate_block(best_pair, 1, max(1, len(pairs)))
            seed = foundation[0]
            steps = self._advance_from(target_sketch, seed)
        elif self.variant == "no_advance":
            steps = [foundation[0]]
        else:
            steps = [foundation[0]]
            steps += self._advance(best_pair, foundation[0])
        steps.append(CurriculumStep(code=code, cds=float(instance["cds"]), origin="target"))

        if self.variant == "flat_context":
            # Every curriculum instance is presented in a single prompt, so the
            # ordering and the progressive transfer are both removed while the
            # content and the token budget are kept.
            flat = "\n\n".join(
                f"### Curriculum instance {index + 1}\n{step.code}"
                for index, step in enumerate(steps[:-1])
            )
            final = self._detect(flat + "\n\n### Target function\n" + steps[-1].code)
            final["route"] = "flat_context"
            final["curriculum_size"] = len(steps) - 1
            final["llm_calls"] = self.calls_per_instance
            return final

        if self.variant == "random_order" and len(steps) > 2:
            head, tail = steps[:-1], steps[-1:]
            random.Random(0).shuffle(head)
            steps = head + tail

        final = self._explore(steps[:-1], steps[-1].code)
        refinements = 0
        while self._incoherent(final) and refinements < self.max_refinements:
            steps = self._refine(steps[:-1]) + [steps[-1]]
            final = self._explore(steps[:-1], steps[-1].code)
            refinements += 1

        final["route"] = "curriculum" if self.variant == "full" else f"curriculum_{self.variant}"
        final["curriculum_size"] = len(steps) - 1
        final["refinements"] = refinements
        final["llm_calls"] = self.calls_per_instance
        return final
