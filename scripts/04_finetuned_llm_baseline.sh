#!/usr/bin/env bash
# Optional: run the fine-tuned-LLM baseline. Needs a GPU for a real base
# model in reasonable time (a free Colab T4 is enough for a 1-3B model
# with LoRA); CPU will work but slowly. Sanity-check first with --dry_run
# (fully offline, no download, runs on CPU in seconds).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

pip install -r requirements-llm.txt --break-system-packages

echo "== Sanity check (offline, tiny random model) =="
python3 -m src.baselines.finetuned_llm \
  --processed-dir data/processed --dry_run --epochs 1 --max-steps 5

echo ""
echo "== Real run (edit --base-model below if you want a different open-weight model) =="
python3 -m src.baselines.finetuned_llm \
  --processed-dir data/processed \
  --hpo-obo data/raw/hp-base.obo --hpo-hpoa data/raw/phenotype.hpoa \
  --base-model meta-llama/Llama-3.2-1B-Instruct \
  --epochs 3 --lora-r 16 --lora-alpha 32 \
  --out results/finetuned_llm.json
