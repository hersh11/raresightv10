# RareSight v10

Retrieval-augmented few-shot framework for rare-disease diagnosis from HPO
phenotype profiles. This repository is the final state of the project: the v9
codebase with two bug fixes applied, plus the analysis and experiment code
needed for the remaining write-up.

**Start here:** [`PLAN_3_WEEKS.md`](PLAN_3_WEEKS.md) — what to run, what to
write, and in what order.
**Then:** open [`raresight_v10_experiments.ipynb`](raresight_v10_experiments.ipynb)
in Colab and run the cells top to bottom.

---

## Quick start (Google Colab)

```python
!git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPO>.git
%cd <YOUR-REPO>
!pip install -r requirements.txt -q
!bash scripts/01_download_data.sh
!bash scripts/02_preprocess.sh
```

Then run the experiment cells in the notebook. Nothing needs to be patched or
uploaded — the fixes below are already applied in this tree.

Note that `data/sample/` is **not** bundled here. `phenotype.hpoa` alone is
35 MB, past GitHub's 25 MB browser-upload limit. `scripts/01_download_data.sh`
fetches the same files into `data/raw/`, which is what `configs/default.yaml`
and every command in the notebook already point at.

---

## What the system does, in plain terms

HPO is a public reference listing, for each of roughly 7,000 rare diseases, the
symptoms that disease causes. The file `phenotype.hpoa` **is** that reference,
and every component in this project is derived from it.

A patient arrives as a list of symptom codes. The task is to rank 557 candidate
diseases, best guess first.

**Ontology-similarity baseline** (`src/baselines/ontology_similarity.py`) —
compares the patient's symptom list against each disease's symptom list
directly, weighting rare specific symptoms more heavily than common vague ones
(Resnik information content, best-match-average). Recall@1 ≈ **66%** on
seen_test, **73%** on unseen_test.

**RareSight** (`src/model/raresight.py`) — builds a symptom/disease/gene network
from the same reference, trains a graph network until each symptom is a
64-number vector, then compresses both the patient and each disease into 64
numbers and picks whichever sits closest. Recall@1 ≈ **5–11%**.

**Reranker** (`src/retrieval/reranker.py`) — was intended to add external
evidence. It does not: the "evidence" passed to the language model is the
disease's own symptom names from the same reference, truncated to 300
characters. `add_external_text` exists in `src/retrieval/index.py` but is never
called anywhere in the codebase.

### Why RareSight loses

Both methods read the same reference. The baseline reads it directly; RareSight
summarises every page into 64 numbers and compares summaries. Summarising loses
detail and cannot add any, so RareSight was never going to beat the baseline —
the only open question was how much it loses.

Measured on the v6 run, on the cases where the baseline's top-1 is *wrong*:

| split | baseline R@1 | RareSight rescues | oracle union R@1 | headroom |
|---|---|---|---|---|
| seen_test (n=443) | 65.69% | 6 / 152 | 67.04% | **+1.35 pts** |
| unseen_test (n=1221) | 72.81% | 9 / 332 | 73.55% | **+0.74 pts** |

"Oracle union" is a hypothetical perfect selector that inspects every case and
always picks whichever method is right. Every real fusion rule, reranking layer
and weighted rank combination is bounded above by it. That bound is why no
hyperparameter search closes the gap, and it is the load-bearing result of the
thesis. Reproduce it with `analysis/complementarity.py` (two minutes, CPU only).

---

## Version history, condensed

The nine versions are **not** a straight line. v7 and v8 are parallel branches
off v6; v9 merged them.

| version | change | effect on `graph_only` R@1 |
|---|---|---|
| v1–v5 | hyperparameter tuning, `proto_max_terms`, harder episodes | little or negative |
| **v6** | two real bugs fixed (see below) | 4.51% → **11.5%** |
| v7 *(branch)* | `ceiling_test.py`, `shortlist_source`, episode guards | measured the reranker's 25–40% ceiling |
| v8 *(branch)* | `src/model/fusion.py`, percentile-rank blending | fusion never beat the baseline |
| v9 | merge of v7 + v8, determinism fix | pilot scored 0% (ordering bug, fixed in v10) |
| **v10** | the two fixes below, plus RQ2 and analysis code | — |

The two v6 bugs, both documented inline at the fix site:

1. `src/ontology/hpo.py` — rare, unannotated symptoms fell back to the *root*
   term's information content (≈0, meaning "tells you nothing") instead of the
   maximum. 7,020 of 19,810 terms hit that path. This is also why
   `--proto-max-terms` made results worse rather than better.
2. `src/graph/gnn.py` — negative examples during graph pretraining were drawn
   from all node types at random, so 40–87% of them were wrong by node *type*
   alone. The network could cut its loss substantially by learning "diseases
   are not symptoms" without ever learning which disease a symptom pattern
   points to.

---

## What v10 changes relative to v9

Both fixes are already applied here. `python tools/apply_fixes.py` should report
`0 applied, 4 already present, 0 failed` — it is kept as a verification and
documentation artifact, and it explains each change at length in its docstring.

**Fix 1 — union shortlist ordering** (`src/model/raresight.py`). The
`shortlist_source="union"` shortlist was built as `graph_top(10) + onto_top(10)`.
`rerank()` returns its input order unchanged on model-load failure, generation
failure, or unparseable output — so the strong ontology candidates sat at ranks
11–18, behind ten weak graph candidates. Measured on the v9 pilot
(unseen_test, n=60): `raresight_full` R@1 = 0.0%, R@10 = 16.7%, but
**R@18 = 91.7%**. The answer was in the shortlist nearly always and buried just
below the reported cutoff nearly always. Ontology-first means a dead reranker
degrades to the baseline rather than to zero.

**Fix 2 — reranker instrumentation** (`src/retrieval/reranker.py`). `rerank()`
fell back silently on three separate failure modes, so a run in which the
language model never produced a usable ranking was indistinguishable in
`results/*.json` from one in which it worked perfectly. Adds `RERANK_STATS` and
`rerank_stats_report()`. Report the re-rank rate alongside any `raresight_full`
number.

---

## New in v10

```
PLAN_3_WEEKS.md                   week-by-week plan: runs, writing, compliance
raresight_v10_experiments.ipynb   Colab notebook — run the cells in order
src/eval/rq2_sweep.py             E1: RQ2 early-presentation stress test
analysis/complementarity.py       E2: oracle-union / fusion-ceiling analysis
analysis/plot_rq2.py              RQ2 figure + LaTeX table
tools/apply_fixes.py              documents and verifies the two fixes
tools/test_rq2_logic.py           offline unit tests (~1 s, no GPU, no data)
docs/README_v9.md                 the original v9 README, unchanged
```

### E1 — RQ2 (`src/eval/rq2_sweep.py`)

Answers the one research question in the proposal that no run in v1–v9 executed:
how accuracy degrades as the number of available symptoms shrinks to 2, 3, 4 —
an early, incomplete presentation. No language model, no reranking, CPU is fine.

Two design points worth defending in the viva:

- **The same case set at every k.** Cases with fewer than `max(--term-counts)`
  symptoms are dropped up front. Without this, `Case.truncated()` silently
  leaves short cases untouched, and the k=2 column quietly becomes "k=2 for long
  cases, all symptoms for short ones" — a confound that makes the curve
  uninterpretable.
- **Multiple truncation draws.** Which 2 of a patient's 15 symptoms survive
  matters more than case-resampling noise does. `--repeats` re-draws with
  different seeds and the plot shades the spread. The bootstrap CI comes from
  repeat 0 only, because pooling repeats would violate the independence the
  case-resampling bootstrap assumes — the same patient appears once per repeat.

Training is untouched: the graph network and few-shot head train once on the
full, untruncated training split. RQ2 asks about incomplete presentation at
diagnosis time, not about training under symptom scarcity.

### E2 — complementarity (`analysis/complementarity.py`)

Runs on any `*_with_rankings.json`. Streams the file rather than loading it, so
it handles the 350 MB dumps without exhausting memory. Reports, per split and
per method: the oracle-union bound, rescue counts, a recall-at-depth "burial
check" that catches shortlist-ordering bugs automatically, and three fusion
families reproduced from the saved rankings so you can show the failure is not
specific to the percentile rule in `src/model/fusion.py`.

On that percentile rule: with 557 candidates, adjacent percentile ranks differ
by 1/557 ≈ 0.0018, so a weight of just 0.1 on a near-random second ranking
completely reorders the baseline's top candidates. The swept alpha grid of
0.1–0.9 never had a chance; parity only returns around alpha ≈ 0.995. The
`raresight_fusion_best` = 27.5% figure in the v8 results is fusion asymptoting
toward the pure baseline from below, not a gain over it.

---

## Things that will bite you

- **Always pass `--gnn-epochs 100 --fewshot-episodes 2000`.** Omitting them
  silently falls back to 30/300. That is what made the v9 fusion run look like a
  regression when no code had changed.
- **Never report a `--limit-cases` number.** The n=60 pilot put the baseline at
  53.3% when its true value is 65.9%.
- **If `raresight_full` is identical to `raresight_graph_fewshot`, the reranker
  never ran.** `rerank_stats_report()` now tells you what fraction of cases were
  actually re-ranked.
- **`_write_results` only writes at the very end of a run.** A Colab disconnect
  at hour 5 of a 6-hour run leaves nothing behind. Download results immediately.
- **Restart the runtime after `pip install -r requirements-llm.txt`** if
  anything in that session has already imported `transformers` or `src.*`. This
  is the v4 `Could not import module 'Qwen2ForCausalLM'` failure.

---

## Limitations to raise before your examiners do

1. **`unseen_test` scores higher than `seen_test` for the training-free
   baseline** (72.8% vs 65.7%). Diseases are randomly shuffled in
   `make_disease_level_split`, so this is composition noise — but it means the
   seen/unseen generalization gap the proposal is built around cannot be
   demonstrated with the baselines. It appears only for the trained model.
2. **The baseline is suspiciously strong.** 65–73% Recall@1 for plain Resnik
   best-match-average over 557 candidates is high against published
   phenotype-only numbers. The likely cause is shared provenance: Phenopacket
   Store patient annotations and HPOA disease annotations are curated from
   overlapping publications, so query and reference are not independent. It
   inflates all methods equally, so the relative comparison survives it.
3. **Scope.** The proposal names RareBench, RareArena, GraphRareBench and
   Xcelerate RARE. `scripts/02_preprocess.sh` loads only `phenopacket_directory`.
   Correct the methods section and move the rest to future work.
4. **The retrieval layer never retrieved anything external.** This is the
   mechanism behind the negative result, not an embarrassment — state it plainly.
