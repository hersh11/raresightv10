#!/usr/bin/env bash
# Build the normalized, disease-level-split case pool from the real data
# downloaded by 01_download_data.sh. Edit/add --source flags as you add
# more downloaded datasets (RareBench subsets, RareArena, GraphRareBench).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python3 -m src.data.preprocess \
  --hpo-obo data/raw/hp-base.obo \
  --hpo-hpoa data/raw/phenotype.hpoa \
  --source phenopacket_directory data/raw/phenopacket_store \
  --seen-test-frac 0.15 \
  --unseen-test-frac 0.15 \
  --min-cases-per-disease 3 \
  --seed 0 \
  --out data/processed

echo ""
echo "If train/seen_test/unseen_test look too small (Phenopacket Store alone"
echo "is only ~4,900 cases across a subset of Mendelian diseases), add more"
echo "--source flags once you've downloaded RareBench / RareArena / GraphRareBench"
echo "(see 'bash scripts/01_download_data.sh --full')."
