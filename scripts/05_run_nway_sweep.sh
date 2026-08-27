#!/usr/bin/env bash
# Fast diagnostic: test whether harder episodic training (larger --n-way)
# closes the gap between RareSight and the training-free baselines, in ONE
# Colab session instead of separate slow reruns.
#
# Why this is the priority experiment right now: --proto-max-terms was
# tested on real data and made things WORSE, not better (see CHANGELOG.md)
# -- so that hypothesis is out. What's untested: the few-shot training log
# from every real run so far shows suspiciously high, flat accuracy on
# random 5-way episodes from episode 0 onward, while the real eval task
# ranks against ~500+ candidates simultaneously. If 5-way episodes are too
# easy to force fine-grained learning, larger n_way should show a visible
# trend improving as n_way grows -- or it won't, which is also a real,
# useful, reportable answer.
#
# This reuses the ontology-similarity/retrieval-only baselines and the
# n_way-independent graph-only ablation ONCE across all values instead of
# recomputing them per value (that was most of the wall-clock time in
# earlier runs) -- so this full sweep should take not much longer than one
# single run did before.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python3 -m src.eval.evaluate \
  --processed-dir data/processed \
  --hpo-obo data/raw/hp-base.obo \
  --hpo-hpoa data/raw/phenotype.hpoa \
  --genes-to-disease data/raw/genes_to_disease.txt \
  --out results/nway_sweep.json \
  --embed-dim 64 \
  --gnn-epochs 100 \
  --fewshot-episodes 2000 \
  --k-shot 2 --n-query 2 \
  --n-boot 2000 \
  --seed 0 \
  --n-way-sweep "5,20,50,100"

echo ""
echo "Done. results/nway_sweep.json has baselines (computed once) plus"
echo "raresight_graph_fewshot_nwayN for N in 5,20,50,100 side by side --"
echo "this is the file to send back. Look at the 'Sweep summary' block"
echo "printed above for the quick read; the JSON has full CIs + significance."
