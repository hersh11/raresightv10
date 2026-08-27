# RareSight — reference implementation

A working implementation of the pipeline described in Section 6 of the
RareSight proposal: a heterogeneous phenotype/gene/disease knowledge
graph, a GNN embedding module, an episodic (prototypical-network)
few-shot head, and an LLM-based retrieval re-ranking layer, evaluated
against an ontology-similarity baseline and a retrieval-only baseline
under a strict **disease-level train/seen-test/unseen-test split** with
bootstrap confidence intervals and paired significance testing.

## Read this first

**Nothing in this repo has been run at real scale yet.** Every module has
been unit- and integration-tested end-to-end (`pytest tests/`, all
passing) using real HPO ontology data, so the code is known to be
*correct* — but the numbers you'll see if you run the smoke test are
from a tiny, simulated case pool and exist only to prove the wiring
works, not to demonstrate anything about RareSight's real performance.
**Do not put smoke-test numbers in the paper.** Run the real pipeline
(below) on downloaded benchmark data and send back `results/full_run.json`
— that's what turns the paper's Results section from a placeholder into
real findings.

## Quickstart: verify your environment (2 minutes, no downloads)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v -s
```

All 6 tests should pass in well under a minute on a laptop CPU. If they
don't, fix that before doing anything else — the real run below reuses
every one of these code paths at larger scale.

## Real run: three steps

```bash
# 1. Download real data (HPO ontology + ~4,900 real literature-derived
#    cases from GA4GH Phenopacket Store). Add --full to also print manual
#    steps for RareBench / RareArena / GraphRareBench, which need a
#    Hugging Face account or git clone rather than a one-line curl.
bash scripts/01_download_data.sh --full

# 2. Normalize + build the disease-level train/seen-test/unseen-test split
bash scripts/02_preprocess.sh

# 3. Run every baseline + all 3 RareSight ablations, with bootstrap CIs
#    and significance testing
bash scripts/03_run_full_evaluation.sh
```

Step 3 trains the GNN (link prediction), meta-trains the few-shot head
(episodic prototypical training), and evaluates 5 model variants across
2 test splits — expect anywhere from a few minutes to an hour on a
laptop CPU depending on how much data you loaded in step 1/2 (Phenopacket
Store alone is smaller and faster than Phenopacket Store + RareBench +
RareArena combined).

**Retrieval re-ranking (`raresight_full`) uses a free, open-weight local
model by default** — no API key, no cost. Step 3 installs
`requirements-llm.txt` and runs a small instruction-tuned model
(`Qwen/Qwen2.5-1.5B-Instruct` by default) via `transformers`. It'll run on
CPU but is much faster with a GPU — Colab's free T4 runtime is enough.
If you'd rather use the Claude API for one polished final run instead,
add `--llm-backend anthropic` to the command in
`scripts/03_run_full_evaluation.sh` and set `ANTHROPIC_API_KEY`; see
`src/retrieval/reranker.py` for both paths. Whichever backend you pick,
the run log tells you clearly whether it's actually active or silently
falling back (check for a line starting `WARNING:` near the top of the
log) — always check this before trusting `raresight_full` numbers.

Optional: `bash scripts/04_finetuned_llm_baseline.sh` for the fine-tuned-
LLM baseline (Section 6.6) — this one benefits a lot from a GPU (a free
Colab T4 is enough for a 1-3B model with LoRA).

**If `raresight_graph_only`/`raresight_graph_fewshot` are scoring far below
the two training-free baselines** (this happened on real Phenopacket Store
data — see CHANGELOG.md), the fastest next diagnostic is
`bash scripts/05_run_nway_sweep.sh`, which tests several `--n-way` values
in one run instead of several slow separate ones. `--proto-max-terms` was
already tested this way and made things worse, not better — don't reach
for that one first.

**When it finishes, send me `results/full_run.json`** (and
`results/finetuned_llm.json` if you ran that baseline too) and I'll fill
in the paper's Results, Discussion, and abstract with the real numbers.

## What to check before trusting a run

- `data/processed/train.json` / `seen_test.json` / `unseen_test.json` —
  spot check a few cases; do the HPO terms and disease ids look sane for
  the source you loaded?
- The preprocess script's leakage check runs automatically and will
  raise an `AssertionError` if any disease ends up in both a train-
  adjacent split and `unseen_test` — if you see that error, something in
  a custom loader is wrong; do not proceed until it's fixed.
- If you added RareArena or GraphRareBench, double check the
  `--id-field/--hpo-field/--disease-field` you passed to
  `load_generic_jsonl` actually match that release's schema (see the
  warning in `src/data/loaders.py` — these two benchmarks' export format
  isn't as stable/documented as RareBench's or Phenopacket Store's).

## Repository map

```
configs/default.yaml         hyperparameters (also settable via CLI flags)
data/sample/                 small real HPO files used by the smoke test
data/raw/                    full downloaded data goes here (git-ignored)
data/processed/              output of src/data/preprocess.py
src/ontology/hpo.py          OBO parser, DAG, Information Content, Resnik/BMA similarity
src/data/                    Case schema, dataset loaders, disease-level splitting, simulation
src/graph/                   heterogeneous KG construction + R-GCN-style GNN pretraining
src/fewshot/                 episodic N-way K-shot sampler + prototypical network head
src/retrieval/               TF-IDF evidence index + LLM re-ranking layer
src/baselines/                ontology-similarity, retrieval-only, fine-tuned-LLM (LoRA)
src/model/raresight.py       ties graph + few-shot + retrieval together, ablation flags
src/eval/                    Recall@k / MRR / bootstrap CI / paired significance tests
scripts/                     the 4 shell scripts described above
tests/test_smoke.py          end-to-end pipeline test on real ontology data
results/                     evaluation output lands here
```

## Design decisions not fully specified in the proposal (documented here so the paper can cite them)

1. **No PyTorch Geometric dependency.** The GNN (`src/graph/gnn.py`) is a
   small R-GCN-style stack in plain PyTorch + `torch.sparse`, not PyG.
   This avoids PyG's CUDA-build-toolchain fragility and keeps the
   reference implementation runnable on any machine with just `pip
   install torch`. Swap in a PyG `RGCNConv` stack if you want to scale to
   the full RareArena graph on a GPU — `KnowledgeGraph.edges` is already
   laid out as `(src, relation, dst)` triples in the format PyG's
   `HeteroData` expects.
2. **Full-catalog inference-time ranking rule.** The proposal specifies
   episodic (N-way K-shot) *training*, but full-catalog evaluation
   (ranking a query patient against every candidate disease, not just N
   sampled ones) needs an inference-time rule the episodic setup doesn't
   by itself define. This implementation encodes each candidate disease's
   own curated HPO profile through the same encoder used for patients and
   ranks by embedding distance to that "prototype" — which is what lets
   the model score *any* disease, seen or unseen, the same way Phenomizer-
   style tools do, while still using a learned rather than fixed distance
   function. If you use a different rule, say so explicitly in the paper.
3. **"No-graph" ablation.** `use_graph=False` means: skip GNN message
   passing entirely (a plain untrained embedding lookup), isolating the
   contribution of graph *structure*, rather than e.g. an IC-weighted
   bag-of-terms representation.
4. **Retrieval evidence documents.** `DiseaseTextIndex` builds each
   disease's "document" from its own HPO term names (TF-IDF). If you get
   access to Orphanet free-text summaries or case-report excerpts, pass
   them via `DiseaseTextIndex.build(..., external_text={...})` for a
   richer retrieval signal, per Section 6.4's "ontology definitions
   and/or case-report excerpts."
5. **Fine-tuned-LLM baseline decoding.** The LLM is fine-tuned to
   generate a disease *name* (free text), then matched back to a disease
   id by token-overlap nearest-neighbor against `onto.disease_name` — the
   proposal specifies this as a baseline to implement but not the exact
   decoding-to-id procedure. Flag this simplification explicitly if you
   report this baseline's numbers.

## Licensing note

RareArena is CC BY-NC-SA 4.0 (non-commercial). If you use it, say so in
the paper's data-availability statement and don't use any RareArena-
derived numbers/model in a commercial context.
