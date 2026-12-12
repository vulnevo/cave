#!/usr/bin/env bash
# End-to-end ReposVul experiment driver.
#
# Required environment variables for the LLM-based methods:
#   CAVE_API_KEY    backbone credentials
#   CAVE_API_BASE   OpenAI-compatible endpoint (default: DeepSeek)
#   CAVE_MODEL      backbone model identifier
#
# Usage:
#   bash run_all.sh prepare      # normalize ReposVul and build the 8:1:1 split
#   bash run_all.sh coverage     # Joern candidate extraction + CDS
#   bash run_all.sh llm          # CAVe + the four LLM baselines
#   bash run_all.sh ft           # LineVul + PDBERT fine-tuning
#   bash run_all.sh evaluate     # aggregate the tables and the significance tests

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_DIR="$HERE/../../experiment_data/reposvul_experiment"
PYTHON="${PYTHON:-python3}"
STAGE="${1:-all}"

cd "$HERE"

prepare() {
  "$PYTHON" prepare_reposvul.py \
    --input "${REPOSVUL_ARCHIVE:-/tmp/reposvul/reposvul_competition.zip}" \
    --out "$EXPERIMENT_DIR/data" \
    --min-date 2020-01-01 \
    --max-instances 6474 \
    --seed 42
}

coverage() {
  "$PYTHON" run_coverage.py --instances "$EXPERIMENT_DIR/data/instances" --work "$EXPERIMENT_DIR/joern_work"
}

llm() {
  for method in zero_shot cot grace vul_rag vul_agent vul_eval cave; do
    echo "=== $method"
    "$PYTHON" run_llm_experiments.py --method "$method" --split test
  done
}

ft() {
  "$PYTHON" baselines_ft.py --method linevul
  "$PYTHON" baselines_ft.py --method pdbert
}

evaluate() {
  "$PYTHON" evaluate.py --split test
}

case "$STAGE" in
  prepare) prepare ;;
  coverage) coverage ;;
  llm) llm ;;
  ft) ft ;;
  evaluate) evaluate ;;
  all)
    prepare
    coverage
    llm
    ft
    evaluate
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 1
    ;;
esac
