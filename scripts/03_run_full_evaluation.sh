#!/usr/bin/env bash
# Run the full evaluation protocol (Section 6.6): ontology-similarity
# baseline, retrieval-only baseline, and the 3 RareSight ablations, on
# both seen_test and unseen_test, with bootstrap CIs + significance
# testing. Writes results/full_run.json (summary) and
# results/full_run_with_rankings.json (every per-case prediction, for
# your own further analysis / error analysis in the paper).
#
# Retrieval re-ranking (raresight_full) uses a free, open-weight local
# model by default (Qwen2.5-1.5B-Instruct via `transformers`) -- no API key,
# no per-call cost. Needs requirements-llm.txt installed and, ideally, a
# GPU (Colab's free T4 runtime is enough) -- it'll still run on CPU, just
# slowly. To use the Claude API instead for one polished final run, add
# `--llm-backend anthropic` below and set ANTHROPIC_API_KEY.
#
# --proto-max-terms and --n-way are debugging knobs, not required: if
# graph-only/graph+few-shot are scoring far below the training-free
# baselines, try capping prototypes to their most disease-specific terms
# (--proto-max-terms 15) and/or making training episodes harder
# (--n-way 20-30 instead of the default 5) -- see CHANGELOG.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

pip install -r requirements-llm.txt --break-system-packages -q

python3 -m src.eval.evaluate \
  --processed-dir data/processed \
  --hpo-obo data/raw/hp-base.obo \
  --hpo-hpoa data/raw/phenotype.hpoa \
  --genes-to-disease data/raw/genes_to_disease.txt \
  --out results/full_run.json \
  --embed-dim 64 \
  --gnn-epochs 100 \
  --fewshot-episodes 2000 \
  --n-way 5 --k-shot 2 --n-query 2 \
  --n-boot 2000 \
  --seed 0 \
  --llm-backend local

echo ""
echo "Done. results/full_run.json has the summary tables (recall@1/5/10, MRR,"
echo "95% CIs, and the paired-bootstrap significance test) -- this is the file"
echo "to send back so the paper's Results section can be filled in."
