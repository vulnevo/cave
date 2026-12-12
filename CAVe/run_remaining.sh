#!/usr/bin/env bash
# Run the experiments that are still missing from the paper's tables.
#
# Every stage is independent: run only the ones you need. Each stage prints its
# estimate before it starts, and CAVE_MAX_SPEND stops the run if the estimated
# spend reaches the cap, keeping whatever has already been written.
#
#   export CAVE_API_KEY=...
#   bash run_remaining.sh controls      # Zero-Shot + CoT   (~¥8)
#   bash run_remaining.sh baselines     # 4 LLM baselines   (~¥28)
#   bash run_remaining.sh ablations     # 6 CAVe variants   (~¥33)
#   bash run_remaining.sh sensitivity   # 5 CDS settings    (~¥33)
#   bash run_remaining.sh order-only    # free: ordering correlation only
#   bash run_remaining.sh collect       # aggregate everything into one JSON

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLIT="${SPLIT:-test}"
cd "$HERE"

# The scripts need numpy. Prefer an interpreter that actually has it instead
# of assuming the first `python3` on PATH is the right one.
if [ -z "${PYTHON:-}" ]; then
  for candidate in \
      "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" \
      "$(command -v python3 || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -c "import numpy" >/dev/null 2>&1; then
      PYTHON="$candidate"
      break
    fi
  done
fi
if [ -z "${PYTHON:-}" ]; then
  echo "No Python with numpy found. Set PYTHON=/path/to/python3." >&2
  exit 1
fi
echo "python: $PYTHON"

API_ENV="$HERE/../../reposvul_experiment/.secrets/api.env"
if [ -f "$API_ENV" ]; then
  # shellcheck disable=SC1091
  set -a; . "$API_ENV"; set +a
fi

say() { printf '\n=== %s\n' "$1"; }

controls() {
  say "Zero-Shot and CoT controls (the same-backbone reference, ~¥8)"
  for m in zero_shot cot; do
    "$PYTHON" run_llm_experiments.py --method "$m" --split "$SPLIT"
  done
}

baselines() {
  say "LLM baselines: GRACE, Vul-RAG, VulEval, VulAgent (~¥28)"
  for m in grace vul_rag vul_eval vul_agent; do
    "$PYTHON" run_llm_experiments.py --method "$m" --split "$SPLIT"
  done
}

ablations() {
  say "CAVe ablations (~¥33; 6 variants)"
  for v in no_base no_advance random_order flat_context no_candidate candidate_context_only; do
    "$PYTHON" run_llm_experiments.py --method cave --variant "$v" --split "$SPLIT"
  done
}

sensitivity() {
  say "CDS sensitivity (~¥33; order correlation is free, only F1 needs the model)"
  for p in uniform structure_heavy category_heavy cid_plus1 cid_minus1; do
    "$PYTHON" sensitivity.py --profile "$p" --run --split "$SPLIT"
  done
}

order_only() {
  say "Ordering correlation only (no API calls)"
  for p in uniform structure_heavy category_heavy cid_plus1 cid_minus1; do
    "$PYTHON" sensitivity.py --profile "$p" --order-only
  done
}

collect() {
  say "Aggregate every finished method into results/paper_tables.json"
  "$PYTHON" collect_results.py --split "$SPLIT"
}

case "${1:-}" in
  controls) controls ;;
  baselines) baselines ;;
  ablations) ablations ;;
  sensitivity) sensitivity ;;
  order-only) order_only ;;
  collect) collect ;;
  *)
    sed -n '2,20p' "$0"
    exit 1
    ;;
esac
