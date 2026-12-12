#!/usr/bin/env python3
"""Shared configuration for the ReposVul (repository-level) CAVe experiments.

Everything that influences a reported number is defined here so that the
experimental protocol is fixed in one place and can be cited from the paper.
Values that depend on the runtime environment (API endpoint, credentials,
model identifier) are read from environment variables and never hard-coded.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
ROOT = CODE_ROOT.parent
EXPERIMENT_DIR = ROOT / "experiment_data" / HERE.name

# ---------------------------------------------------------------- data paths
DATA_DIR = EXPERIMENT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
NORMALIZED_DIR = DATA_DIR / "normalized"
INSTANCE_DIR = DATA_DIR / "instances"
JOERN_DIR = EXPERIMENT_DIR / "joern_work"
PREDICTION_DIR = EXPERIMENT_DIR / "predictions"
RESULT_DIR = EXPERIMENT_DIR / "results"

# Overridable so that the sensitivity analysis can point the whole pipeline at
# a perturbed copy of the instance set without disturbing the main run.
if os.environ.get("CAVE_INSTANCE_DIR"):
    INSTANCE_DIR = Path(os.environ["CAVE_INSTANCE_DIR"])
if os.environ.get("CAVE_PRED_DIR"):
    PREDICTION_DIR = Path(os.environ["CAVE_PRED_DIR"])

# --------------------------------------------------------------- protocol
# The repository-level subset used in this study:
#   C/C++ entries, commit date after MIN_COMMIT_DATE, records with valid
#   caller/callee context, sampled to MAX_INSTANCES, time-split 8:1:1.
MIN_COMMIT_DATE = "2020-01-01"
MAX_INSTANCES = 6474
SPLIT_RATIO = (0.8, 0.1, 0.1)
LANGUAGES = ("C", "C++")

SEED = 42
RUNS = 3

# CDS weights and the difficulty tiers used by the curriculum.
CDS_WEIGHTS = {"id": 2.0, "dfpl": 1.0, "cdc": 0.5, "cid": 1.0}
CDS_TIERS = {"simple": 4.0, "medium": 8.0}

# Curriculum size.
N_FOUNDATION = 3
N_ADVANCE = 2
MAX_REFINEMENT_ROUNDS = 2

# ------------------------------------------------------------------ model
# The backbone is supplied by the caller through the environment so that the
# released scripts contain no credentials and no silent model substitution.
API_BASE = os.environ.get("CAVE_API_BASE", "https://api.deepseek.com/v1")
API_KEY = os.environ.get("CAVE_API_KEY", "")
MODEL_ID = os.environ.get("CAVE_MODEL", "deepseek-v4-flash-0731")

TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = int(os.environ.get("CAVE_MAX_TOKENS", "8192"))
CONTEXT_WINDOW = int(os.environ.get("CAVE_CONTEXT_WINDOW", "128000"))
CONCURRENCY = int(os.environ.get("CAVE_CONCURRENCY", "10"))

# Reasoning control for the backbone. DeepSeek turns thinking mode on by
# default with effort "high", which makes a single detection call emit tens of
# thousands of reasoning tokens before the answer: measured on this task, a
# 2.5 KB repository context cost 24,432 output tokens and 99.6 s with thinking
# on, against 106 output tokens and 1.4 s with it off. The setting is applied
# identically to CAVe and to every LLM-based baseline, so the comparison stays
# like-for-like. Set CAVE_THINKING=enabled and CAVE_REASONING_EFFORT=low for a
# higher-effort robustness run.
THINKING = os.environ.get("CAVE_THINKING", "disabled")
REASONING_EFFORT = os.environ.get("CAVE_REASONING_EFFORT", "")

# Spend guard. Prices are per million tokens, taken from the provider's
# published rate for the peak window so that the estimate is conservative.
# A limit of 0 disables the guard.
PRICE_INPUT_PER_M = float(os.environ.get("CAVE_PRICE_INPUT", "2.0"))
PRICE_OUTPUT_PER_M = float(os.environ.get("CAVE_PRICE_OUTPUT", "8.0"))
MAX_SPEND = float(os.environ.get("CAVE_MAX_SPEND", "0"))

RETRY_ATTEMPTS = 4
RETRY_BACKOFF = 3.0
REQUEST_TIMEOUT = 300

# Deterministic decoding is used for every reported run.
DETERMINISTIC_DECODING = True

# --------------------------------------------------------------- baselines
# The six representative baselines. ``ft`` entries are fine-tuned models,
# ``llm`` entries are re-implemented on the shared backbone.
BASELINES = {
    "linevul": {"type": "ft", "family": "transformer"},
    "pdbert": {"type": "ft", "family": "transformer"},
    "grace": {"type": "llm", "family": "graph + ICL"},
    "vul_rag": {"type": "llm", "family": "retrieval"},
    "vul_agent": {"type": "llm", "family": "multi-agent"},
    "vul_eval": {"type": "llm", "family": "dependency retrieval"},
}

LLM_METHODS = ("zero_shot", "cot", "grace", "vul_rag", "vul_agent", "vul_eval", "cave")
FT_METHODS = ("linevul", "pdbert")


def ensure_dirs() -> None:
    for path in (
        DATA_DIR,
        RAW_DIR,
        NORMALIZED_DIR,
        INSTANCE_DIR,
        JOERN_DIR,
        PREDICTION_DIR,
        RESULT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
