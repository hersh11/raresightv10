#!/usr/bin/env bash
# Download the real public datasets used by the RareSight pipeline.
# Every URL below was verified working as of the RareSight write-up date;
# GitHub release assets can move between dated tags, so if a hardcoded
# URL 404s, check the linked releases page for the current filename.
#
# Usage: bash scripts/01_download_data.sh [--full]
#   (no flag)  downloads only the HPO ontology + Phenopacket Store, which
#              together are enough to run the full RareSight pipeline on
#              a real (if modest-scale) benchmark end-to-end.
#   --full     also prints the manual steps for RareBench / RareArena /
#              GraphRareBench, which require `pip install datasets` +
#              a Hugging Face account (free) or a `git clone`, so they
#              cannot be one-line curl'd.

set -euo pipefail
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/raw"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "== 1/2: Human Phenotype Ontology (obophenotype/human-phenotype-ontology) =="
echo "Source: https://github.com/obophenotype/human-phenotype-ontology"
# "latest" is a stable redirect maintained by the HPO team; if you need a
# fixed, citable version for the paper, replace 'latest/download' with
# 'download/vYYYY-MM-DD' for a specific tag from the releases page.
curl -L -o hp-base.obo           "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp-base.obo"
curl -L -o phenotype.hpoa        "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/phenotype.hpoa"
curl -L -o genes_to_disease.txt  "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/genes_to_disease.txt"
curl -L -o genes_to_phenotype.txt "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/genes_to_phenotype.txt"
echo "  -> $DATA_DIR/{hp-base.obo, phenotype.hpoa, genes_to_disease.txt, genes_to_phenotype.txt}"

echo ""
echo "== 2/2: GA4GH Phenopacket Store (monarch-initiative/phenopacket-store) =="
echo "Source: https://github.com/monarch-initiative/phenopacket-store"
echo "~4,900 real, individually curated, literature-derived Mendelian-disease"
echo "cases as GA4GH Phenopackets -- this is real case-level data, not simulated."
mkdir -p phenopacket_store
curl -L -o phenopacket_store/all_phenopackets.zip \
  "https://github.com/monarch-initiative/phenopacket-store/releases/latest/download/all_phenopackets.zip"
(cd phenopacket_store && unzip -q -o all_phenopackets.zip)
echo "  -> $DATA_DIR/phenopacket_store/  (parse with: src.data.loaders.load_phenopacket_directory)"

if [[ "${1:-}" == "--full" ]]; then
cat <<'EOF'

== Also needed for the full evaluation protocol (manual steps) ==

RareBench (RAMEDIS / HMS / LIRICAL / MME / ... subsets)
  Source: https://github.com/chenxz1111/RareBench
  Data:   https://huggingface.co/datasets/chenxz/RareBench
  Steps:
    pip install datasets --break-system-packages
    python3 -c "
from datasets import load_dataset
ds = load_dataset('chenxz/RareBench', 'RAMEDIS')  # repeat per subset: HMS, LIRICAL, MME, PUMCH_ADM, ...
ds['test'].to_json('data/raw/rarebench_RAMEDIS.json')
"
  Then: python -m src.data.preprocess --source rarebench_json data/raw/rarebench_RAMEDIS.json ...

RareArena
  Source: https://github.com/zhao-zy15/RareArena
  Data:   https://huggingface.co/datasets/THUMedInfo/RareArena  (CC BY-NC-SA 4.0 -- non-commercial use only)
  Steps:
    git clone https://github.com/zhao-zy15/RareArena data/raw/RareArena
    # check data/raw/RareArena/README.md for the current export format/field
    # names, then point src.data.loaders.load_generic_jsonl at the exported
    # file with --id-field/--hpo-field/--disease-field matching that schema.

GraphRareBench
  Source: https://github.com/GUI0609/GraphRareBench
  Steps:
    git clone https://github.com/GUI0609/GraphRareBench data/raw/GraphRareBench
    # check data/raw/GraphRareBench/README.md for the current schema, then
    # use src.data.loaders.load_generic_jsonl as above.

Orphanet / OMIM cross-references (optional, improves disease-id normalization)
  Orphadata: https://www.orphadata.com/  (free, no registration for most products)
  OMIM API:  https://www.omim.org/api  (free for academic use, requires a registered API key)
EOF
fi

echo ""
echo "Done. Point configs/default.yaml (or the --hpo-obo/--hpo-hpoa/--genes-to-disease"
echo "CLI flags) at data/raw/ instead of data/sample/ to use the full-size files."
