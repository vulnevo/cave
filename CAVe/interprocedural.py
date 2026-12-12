#!/usr/bin/env python3
"""Inter-procedural candidate extraction over the Joern IR.

``joern_export_ir.sc`` exports the program structure of one repository-level
instance (methods, parameters, call sites with positional arguments, and the
control-dependency complexity of every call). This module turns that IR into
candidate source-sink pairs and computes the structural features of the Case
Difficulty Score:

* ``id``   - Inter-Procedural Depth: the number of function boundaries
             between the function in which the value enters the instance and
             the function that contains the sink.
* ``dfpl`` - Data-Flow Path Length: the number of resolution steps on the
             reconstructed source-sink chain (assignments plus call hops).
* ``cdc``  - Control-Dependency Complexity of the sink, measured by Joern.
* ``cid``  - Sink-category difficulty, assigned from the frozen catalog.

Why the propagation is implemented here instead of with Joern's data-flow
engine: for standalone C translation units without a compilation database,
Joern resolves calls and argument positions reliably but does not create the
parameter-to-use edges the engine needs, so ``reachableBy`` returns either
nothing or spurious adjacent-argument pairs. The algorithm below uses only
what Joern resolves reliably, and every step is inspectable, which is what the
paper has to report.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

MAX_DEPTH = 6

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")

# Security-sensitive *operations*, as opposed to dangerous library calls. A
# repository-level instance often contains no catalogued API at all, yet its
# vulnerability is still a memory access whose behaviour depends on incoming
# data. These classes turn such operations into sinks and keep the same
# dependency requirement: the operation must consume a value that enters the
# instance from outside.
#
# ``tainted_args`` lists the positional arguments whose expressions carry the
# security-relevant value for that operation.
# The authoritative definition lives in ``cave_rules_v2.json``; the constant
# below is the built-in default used when a rules file is not supplied.
DEFAULT_OPERATION_SINKS: dict[str, dict[str, Any]] = {
    "<operator>.indirectIndexAccess": {
        "cid": 3,
        "tainted_args": (2,),
        "label": "pointer/array index access",
    },
}

# ``<operator>.assignment`` is exported for declarations as well as for stores,
# so a store is recognised from the shape of its left-hand side: a field of a
# pointer, an indexed location, or a dereferenced pointer. These are the
# operations that can write past an allocation, which is the pattern behind the
# memory-safety weaknesses that dominate repository-level C/C++ data.
DEFAULT_STORE_MARKERS = ("->", "[", "*")
STORE_SINK = {"cid": 3, "label": "memory store through a pointer or index"}

C_KEYWORDS = {
    "return", "if", "else", "for", "while", "do", "switch", "case", "break",
    "continue", "sizeof", "const", "static", "unsigned", "signed", "void",
    "char", "short", "int", "long", "float", "double", "struct", "union",
    "enum", "typedef", "extern", "register", "volatile", "goto", "default",
    "NULL", "true", "false", "inline", "size_t", "ssize_t", "wchar_t",
}


def identifiers(code: str) -> set[str]:
    return {token for token in IDENTIFIER.findall(code or "")} - C_KEYWORDS


@dataclass
class Origin:
    """A place where attacker-controlled data enters the analysed instance."""

    id: int
    hops: int
    chain: list[str]
    label: str


@dataclass
class ProgramIR:
    """Structure of one repository-level instance."""

    methods: dict[str, dict[str, Any]] = field(default_factory=dict)
    params: dict[str, dict[int, str]] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    input_apis: set[str] = field(default_factory=set)
    sink_cid: dict[str, int] = field(default_factory=dict)
    operation_sinks: dict[str, dict[str, Any]] = field(
        default_factory=lambda: dict(DEFAULT_OPERATION_SINKS)
    )
    store_markers: tuple[str, ...] = DEFAULT_STORE_MARKERS

    def __post_init__(self) -> None:
        self.by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.call_sites: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.assignments: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for call in self.calls:
            # Internal operator pseudo-methods are not part of the analysis.
            if call.get("file") in ("<empty>", "<includes>"):
                continue
            self.by_method[call["method"]].append(call)
            callee = call.get("callee") or ""
            if callee and not callee.startswith("<operator>"):
                self.call_sites[callee].append(call)
            if call["name"] == "<operator>.assignment":
                args = {arg["index"]: arg for arg in call.get("args", [])}
                lhs = args.get(1, {}).get("name") or ""
                rhs = args.get(2, {}) or {}
                if lhs:
                    self.assignments[call["method"]].append(
                        (lhs, rhs.get("code", ""), rhs.get("name", ""))
                    )

    # ------------------------------------------------------------- accessors
    def parameter_index(self, method: str, name: str) -> int | None:
        for index, parameter in self.params.get(method, {}).items():
            if parameter == name:
                return index
        return None

    def is_user_method(self, name: str) -> bool:
        return name in self.methods and name not in ("<global>", "")

    def argument_at(self, call: dict[str, Any], index: int) -> dict[str, Any] | None:
        for argument in call.get("args", []):
            if argument["index"] == index:
                return argument
        return None

    def calls_matching(self, method: str, name: str) -> list[dict[str, Any]]:
        return [call for call in self.by_method.get(method, []) if call["name"] == name]

    def written_by_input_api(self, method: str, variable: str) -> str | None:
        for call in self.by_method.get(method, []):
            if call["name"] not in self.input_apis:
                continue
            for argument in call.get("args", []):
                if argument.get("name") == variable:
                    return call["name"]
        return None

    def written_by_propagating_call(self, method: str, variable: str) -> str | None:
        """Write-through propagation, e.g. ``strcpy(dst, src)`` with ``src`` incoming.

        When a variable is an argument of a call whose sibling argument already
        carries a value that entered the function, the call writes the incoming
        value into that variable. This is the standard copy pattern
        (``strcpy``, ``memcpy``, ``sprintf``) and it is what lets the chain
        continue through a helper that both consumes and produces data.
        """
        parameters = set(self.params.get(method, {}).values())
        for call in self.by_method.get(method, []):
            names = [argument.get("name") for argument in call.get("args", [])]
            if variable not in names:
                continue
            for other in names:
                if other and other != variable and other in parameters:
                    return call["name"]
        return None

    def assignment_of(self, method: str, variable: str) -> tuple[str, str, str] | None:
        for lhs, rhs_code, rhs_name in self.assignments.get(method, []):
            if lhs == variable:
                return lhs, rhs_code, rhs_name
        return None


def load_ir(
    path: Path,
    input_apis: Iterable[str],
    sink_cid: dict[str, int],
    only_file: str | None = None,
    operation_sinks: dict[str, dict[str, Any]] | None = None,
) -> ProgramIR:
    ir = ProgramIR(
        input_apis=set(input_apis),
        sink_cid=dict(sink_cid),
        operation_sinks=dict(operation_sinks or DEFAULT_OPERATION_SINKS),
    )
    for record in read_ir_records(path):
        if only_file is not None and record.get("file") != only_file:
            continue
        kind = record.get("kind")
        if kind == "method":
            # Joern creates stub methods for library calls and for unresolved
            # operators; they carry no body and must not be treated as
            # user-defined functions.
            if record.get("file") in ("<empty>", "<includes>", ""):
                continue
            ir.methods[record["name"]] = record
            ir.params.setdefault(record["name"], {})
        elif kind == "param":
            if record.get("file") not in ("<empty>", "<includes>"):
                ir.params.setdefault(record["method"], {})[record["index"]] = record["name"]
        elif kind == "call":
            ir.calls.append(record)
    ir.__post_init__()
    return ir


def read_ir_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                # strict=False tolerates control characters that survive in
                # extracted source snippets.
                records.append(json.loads(line, strict=False))
    return records


def build_ir(
    records: Iterable[dict[str, Any]],
    input_apis: Iterable[str],
    sink_cid: dict[str, int],
    file_name: str,
    operation_sinks: dict[str, dict[str, Any]] | None = None,
) -> ProgramIR:
    """Build the IR of a single translation unit from a shared IR export."""
    ir = ProgramIR(
        input_apis=set(input_apis),
        sink_cid=dict(sink_cid),
        operation_sinks=dict(operation_sinks or DEFAULT_OPERATION_SINKS),
    )
    for record in records:
        if record.get("file") != file_name:
            continue
        kind = record.get("kind")
        if kind == "method":
            if record.get("file") in ("<empty>", "<includes>", ""):
                continue
            ir.methods[record["name"]] = record
            ir.params.setdefault(record["name"], {})
        elif kind == "param":
            ir.params.setdefault(record["method"], {})[record["index"]] = record["name"]
        elif kind == "call":
            ir.calls.append(record)
    ir.__post_init__()
    return ir


# ------------------------------------------------------------------ taint
def method_returns_tainted(ir: ProgramIR, method: str, visited: set[str] | None = None) -> bool:
    """Whether a method can return attacker-controlled data."""
    visited = visited or set()
    if method in visited or not ir.is_user_method(method):
        return False
    visited = visited | {method}
    parameters = set(ir.params.get(method, {}).values())

    for code in ir.methods.get(method, {}).get("returns", []):
        for name in identifiers(code):
            if name in parameters:
                return True
            if ir.written_by_input_api(method, name):
                return True
            if ir.written_by_propagating_call(method, name):
                return True
            assignment = ir.assignment_of(method, name)
            if assignment:
                _, rhs_code, rhs_name = assignment
                if rhs_name and rhs_name in ir.input_apis:
                    return True
                if rhs_name and method_returns_tainted(ir, rhs_name, visited):
                    return True
                if identifiers(rhs_code) & ir.input_apis:
                    return True
        if identifiers(code) & ir.input_apis:
            return True
    return False


def trace(
    ir: ProgramIR,
    name: str,
    method: str,
    depth: int = 0,
    hops: int = 0,
    chain: tuple[str, ...] = (),
    visited: frozenset[str] = frozenset(),
) -> list[Origin]:
    """Find the external origins of ``name`` inside ``method``."""
    if depth > MAX_DEPTH or method in visited:
        return []
    visited = visited | {method}
    chain = chain + (method,)
    origins: list[Origin] = []

    index = ir.parameter_index(method, name)
    if index is not None:
        extended: list[Origin] = []
        sites = ir.call_sites.get(method, [])
        for site in sites:
            argument = ir.argument_at(site, index)
            if argument and argument.get("name"):
                extended += trace(
                    ir,
                    argument["name"],
                    site["method"],
                    depth + 1,
                    hops + 1,
                    chain,
                    visited,
                )
        if extended:
            origins += extended
        elif sites:
            # The parameter is demonstrably supplied by a caller, even when the
            # value cannot be traced further back inside this instance, so at
            # least one function boundary is crossed.
            for site in sites:
                origins.append(
                    Origin(
                        depth + 1,
                        hops + 1,
                        list(chain) + [site["method"]],
                        f"argument supplied by caller '{site['method']}'",
                    )
                )
        else:
            # The value enters here from outside the analysed instance.
            origins.append(
                Origin(depth, hops, list(chain), f"parameter '{name}' of {method}")
            )

    writer = ir.written_by_input_api(method, name)
    if writer:
        origins.append(
            Origin(depth, hops + 1, list(chain), f"input API '{writer}' in {method}")
        )

    propagator = ir.written_by_propagating_call(method, name)
    if propagator:
        origins.append(
            Origin(
                depth,
                hops + 1,
                list(chain),
                f"write-through by '{propagator}' in {method}",
            )
        )

    assignment = ir.assignment_of(method, name)
    if assignment:
        _, rhs_code, rhs_name = assignment
        if rhs_name and rhs_name in ir.input_apis:
            origins.append(
                Origin(depth, hops + 1, list(chain), f"input API '{rhs_name}' in {method}")
            )
        elif rhs_name and method_returns_tainted(ir, rhs_name):
            origins.append(
                Origin(
                    depth + 1,
                    hops + 2,
                    list(chain) + [rhs_name],
                    f"tainted return of '{rhs_name}'",
                )
            )
        for callee in identifiers(rhs_code):
            if not callee.startswith("<") and ir.is_user_method(callee):
                if method_returns_tainted(ir, callee):
                    origins.append(
                        Origin(
                            depth + 1,
                            hops + 2,
                            list(chain) + [callee],
                            f"tainted return of '{callee}'",
                        )
                    )
        for callee in identifiers(rhs_code) & ir.input_apis:
            origins.append(
                Origin(depth, hops + 1, list(chain), f"input API '{callee}' in {method}")
            )
        # A local alias of an incoming value stays at the same call depth.
        if rhs_name and ir.parameter_index(method, rhs_name) is not None:
            origins += trace(ir, rhs_name, method, depth, hops + 1, chain, visited)
    return origins


def sink_descriptor(ir: ProgramIR, call: dict[str, Any]) -> dict[str, Any] | None:
    """Classify a call node as a sink, or return ``None``.

    Three sources of sinks are recognised, in this order of specificity:

    1. the frozen API catalog (``strcpy``, ``system``, ``free``, ...);
    2. the operation classes in ``OPERATION_SINKS`` (pointer/array access and
       pointer dereference), where only the index or the dereferenced pointer
       is treated as carrying the security-relevant value;
    3. a memory store, recognised from a left-hand side that dereferences a
       pointer or indexes a pointer/array.
    """
    name = call["name"]
    if name in ir.sink_cid:
        return {
            "cid": ir.sink_cid[name],
            "tainted_args": tuple(arg["index"] for arg in call.get("args", [])),
            "label": name,
            "api": True,
        }
    if name in ir.operation_sinks:
        descriptor = ir.operation_sinks[name]
        return {
            "cid": descriptor["cid"],
            "tainted_args": tuple(descriptor["tainted_args"]),
            "label": descriptor["label"],
            "api": False,
        }
    if name == "<operator>.assignment":
        args = {arg["index"]: arg for arg in call.get("args", [])}
        lhs = args.get(1, {}).get("code", "")
        if any(marker in lhs for marker in ir.store_markers):
            indexes = tuple(
                argument["index"]
                for argument in call.get("args", [])
                if argument["index"] >= 2
            )
            return {
                "cid": STORE_SINK["cid"],
                "tainted_args": indexes,
                "label": STORE_SINK["label"],
                "api": False,
            }
    return None


def sink_hits(ir: ProgramIR) -> list[dict[str, Any]]:
    """Every call node classified as a sink."""
    return [call for call in ir.calls if sink_descriptor(ir, call) is not None]


def extract_candidates(
    ir: ProgramIR, require_origin: bool = True
) -> list[dict[str, Any]]:
    """Return one record per candidate.

    With ``require_origin=True`` a candidate is a source-sink pair whose
    origin was traced to an entry point of the instance. With
    ``require_origin=False`` a sink whose argument depends on an incoming value
    is also a candidate even when the entry point lies outside the visible
    caller/callee context; those records carry ``origin=None`` and are marked
    as ``anchored_on="sink"``.
    """
    candidates: list[dict[str, Any]] = []
    for call in ir.calls:
        descriptor = sink_descriptor(ir, call)
        if descriptor is None:
            continue
        cid = descriptor["cid"]
        best: Origin | None = None
        for argument in call.get("args", []):
            if argument["index"] not in descriptor["tainted_args"]:
                continue
            for name in identifiers(argument.get("code", "")):
                for origin in trace(ir, name, call["method"]):
                    if best is None or origin.id > best.id:
                        best = origin
        if best is None:
            if require_origin:
                continue
            # Sink-anchored candidate: the sink argument is not a constant and
            # is not locally defined, but the entry point is outside the
            # visible context. It still anchors a curriculum, with no
            # inter-procedural credit because the chain cannot be traced.
            if not _sink_has_non_local_argument(ir, call):
                continue
            best = Origin(0, 0, [call["method"]], "unresolved origin")
        candidates.append(
            {
                "sink": descriptor["label"],
                "sink_node": call["name"],
                "cid": cid,
                "sink_method": call["method"],
                "sink_line": call.get("line", -1),
                "cdc": call.get("cdc", 0),
                "id": best.id,
                "dfpl": best.hops,
                "origin": best.label,
                "chain": best.chain,
                "anchored_on": "sink" if best.label == "unresolved origin" else "pair",
                "sink_kind": "api" if descriptor["api"] else "operation",
            }
        )
    # A sink may be reachable from several origins; keep the hardest one.
    hardest: dict[tuple[str, int, int], dict[str, Any]] = {}
    for candidate in candidates:
        key = (candidate["sink"], candidate["sink_line"], candidate["sink_method"])
        previous = hardest.get(key)
        if previous is None or (candidate["id"], candidate["dfpl"]) > (
            previous["id"],
            previous["dfpl"],
        ):
            hardest[key] = candidate
    return sorted(hardest.values(), key=lambda c: (-c["id"], -c["dfpl"], -c["cid"]))


def _sink_has_non_local_argument(ir: ProgramIR, call: dict[str, Any]) -> bool:
    """Whether the sink consumes something that is not a local constant.

    A sink whose only arguments are constants and locally declared buffers is
    not a useful curriculum anchor, so sink-anchored candidates require at
    least one argument that is an identifier which is not a local declaration
    of the enclosing function.
    """
    locals_ = {
        lhs
        for lhs, rhs_code, _ in ir.assignments.get(call["method"], [])
        if "[" in rhs_code or rhs_code.startswith("&")
    }
    for argument in call.get("args", []):
        for name in identifiers(argument.get("code", "")):
            if name not in locals_ and not name.isdigit():
                if name in ir.params.get(call["method"], {}).values():
                    return True
                if ir.assignment_of(call["method"], name):
                    return True
                if ir.written_by_input_api(call["method"], name):
                    return True
    return False


def coverage_breakdown(ir: ProgramIR) -> dict[str, int]:
    """Diagnostic counters used to decide whether a relaxation is worthwhile."""
    hits = sink_hits(ir)
    traced = extract_candidates(ir, require_origin=True)
    anchored = extract_candidates(ir, require_origin=False)
    return {
        "sinks": len(hits),
        "pairs": len(traced),
        "candidates_with_sink_anchor": len(anchored),
    }
