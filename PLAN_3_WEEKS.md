# RareSight — three-week plan

## The decision this plan is built on

RareSight scores a candidate disease by embedding that disease's curated HPO
profile (`onto.disease_to_hpo`) and the patient's HPO terms into 64 dimensions
and taking Euclidean distance. The ontology-similarity baseline compares those
same two sets, at full fidelity, with IC-weighted Resnik best-match-average.
The knowledge graph is built from the same `phenotype.hpoa`. The retrieval
index's documents are the HPO term names of the same profile. `add_external_text`
is never called, so there are no case reports and no free text anywhere in the
pipeline. Genes are in the graph but never enter scoring.

Every component is downstream of one file. RareSight is a lossy compression of a
computation the baseline already performs exactly, so it cannot exceed it.

Measured on your v6 run (the best-trained one), on the cases where the baseline's
top-1 is wrong:

| split | baseline R@1 | RareSight rescues | oracle union R@1 | headroom |
|---|---|---|---|---|
| seen_test (n=443) | 65.69% | 6 / 152 | 67.04% | **+1.35 pts** |
| unseen_test (n=1221) | 72.81% | 9 / 332 | 73.55% | **+0.74 pts** |

The oracle union is a magic per-case selector that always picks whichever method
is right. Every fusion rule, reranking layer, and weighted rank combination is
bounded above by it. That bound is why no hyperparameter search will close the
gap, and it is the load-bearing result of the thesis.

**So: stop trying to beat the baseline. Report why it can't be beaten, and
answer the research question nobody has answered yet (RQ2).**

---

## Week 1 — run the experiments, freeze the results

**Day 1–2.** Sections A–C of the notebook, then **E2** (two minutes, CPU) on
your existing v6 `full_run_with_rankings.json`. This confirms the oracle-headroom
number on your own machine and gives you Table 1 of the results chapter.

Then start the **E1 pilot** (~15 min) and confirm the curve slopes downward.

**Day 2–4.** Run **E1 full** (2–4 h). Produces `results/rq2_sweep.json`, the
figure, and a LaTeX table. This is the first genuinely new empirical result in
the project.

**Day 4–5.** Optional: **E3 pilot** (~1 h, needs a T4). The gate cell tells you
whether the full 6–7 h version is worth it. If the reranker degrades the
ontology shortlist, stop there — that is a clean, reportable negative result and
you write it up from the pilot.

**Day 6–7.** Freeze. After this point, no changes to splits, metrics, models, or
hyperparameters. Your proposal already commits to this (week-22 checkpoint);
honouring it is a TRIPOD+AI item and an examiner will look for it. Record the
freeze date and the git commit in `results/environment.json`.

---

## Week 2 — write the results and discussion

Draft in this order. The results chapter is the spine; everything else supports it.

**Results.**
1. Baselines and the full ablation ladder, both splits, with CIs. You have this.
2. The RQ2 degradation curve (E1). New.
3. The complementarity table and oracle-union bound (E2). New, and the most
   important table in the thesis.
4. The fusion families — percentile, RRF, restricted reorder — all bounded by
   the oracle. `analysis/complementarity.py` generates these without a re-run.
5. E3, if you ran it.

**Discussion.** The v9 `CHANGELOG.md` is already most of this. It documents a
genuine debugging narrative with measured effects at each step:

- `information_content()` fell back to the root term's IC (≈0) instead of the
  max, affecting 7,020 of 19,810 terms — and it explains why `--proto-max-terms`
  made things worse rather than better.
- GNN negative sampling drew corrupted destinations from all node types, so
  72.7% of "negatives" were already wrong by node type alone. Fixing it roughly
  doubled `graph_only` R@1 (4.51% → 8.1%).
- Adding the parent→child hierarchy edge doubled it again (8.1% → 11.5%).
- The `n_way` sweep converged toward `graph_only` from below rather than past
  it, which is what ruled out the few-shot head as the bottleneck.

Each of those is a hypothesis, a measurement, and an outcome. That is what a
methods-and-findings chapter is supposed to look like. Two of them were
negative results honestly reported (`proto_max_terms`, thin-episode guard) —
say so explicitly; examiners reward it.

**Frame the headline claim carefully.** Not "our model failed". The claim is:
*a learned embedding trained on the same ontology it is evaluated against
carries no information independent of ontology similarity, so combining the two
is bounded at ontology similarity alone — and we measure that bound rather than
inferring it.* That is consistent with the literature check already in the
changelog: the strong phenotype-only tools (Phenomizer, Exomiser, LIRICAL,
Phrank) are semantic-similarity or likelihood-based, and where deep learning
does hold up (PhenoDP) it is *fused with* IC-weighted similarity rather than
trained to replace it.

---

## Week 3 — compliance, limitations, submission package

**RQ4 is writing, not compute.** Complete the TRIPOD+AI and STARD-AI
self-assessment and the PROBAST+AI appraisal for the final model and each
baseline. Budget two full days; the checklists are longer than they look.

**Limitations you must raise yourself, before the viva.**

1. **`unseen_test` scores higher than `seen_test` for the training-free baseline**
   (72.8% vs 65.7%). Diseases are randomly shuffled in
   `make_disease_level_split`, so this is composition noise — but it means the
   seen/unseen generalization gap your proposal is built around cannot be
   demonstrated with the baselines. It appears only for the trained model. State
   this plainly rather than letting an examiner find it.

2. **The baseline is suspiciously strong.** 65–73% Recall@1 for plain Resnik BMA
   over 557 candidates is high against published phenotype-only numbers. The
   likely cause is shared provenance: Phenopacket Store patient annotations and
   HPOA disease annotations are curated from overlapping publications, so query
   and reference are not independent. This is the first thing a knowledgeable
   examiner will probe. Raise it, and note it inflates *all* methods equally, so
   the *relative* comparison — which is what your conclusion rests on — survives it.

3. **Scope.** The proposal promises RareBench, RareArena, GraphRareBench and
   Xcelerate RARE. `scripts/02_preprocess.sh` loads only
   `phenopacket_directory`. Correct the methods section to match what you ran,
   and move the others to future work.

4. **The retrieval layer never retrieved anything external.** Evidence passed to
   the LLM is HPO term names from the same profile, truncated to 300 characters.
   Say so — it is the mechanism behind the negative result, not an embarrassment.

**Future work, stated concretely** (this is where the "how would you fix it"
question gets answered):
- Give the model an information source the baseline lacks: gene/variant evidence
  from the phenopackets' `interpretations` field, which the loader currently
  discards, or real Orphanet/OMIM free-text descriptions via `add_external_text`.
- Fuse rather than compete, following PhenoDP: use the learned signal only where
  the similarity score is ambiguous (small top-1/top-2 margin), which the
  restricted-reorder analysis in `complementarity.py` is a first probe of.

---

## Things that will bite you

- **Always pass `--gnn-epochs 100 --fewshot-episodes 2000`.** Omitting them
  silently falls back to 30/300. That is what made the v9 fusion run look like a
  regression when no code had changed.
- **Never report a `--limit-cases` number.** Your n=60 pilot put the baseline at
  53.3% when its true value is 65.9%.
- **If `raresight_full` is byte-identical to `raresight_graph_fewshot`, the
  reranker never ran.** After `tools/apply_fixes.py`, `rerank_stats_report()`
  tells you what fraction of cases were actually re-ranked. Report that number
  next to any `raresight_full` result.
- **`_write_results` only writes at the very end of a run.** A Colab disconnect
  at hour 5 of a 6-hour run leaves nothing. Download results immediately.
- **Restart the runtime after `pip install -r requirements-llm.txt`** if anything
  has already imported `transformers` or `src.*` in that session. This is the v4
  `Could not import module 'Qwen2ForCausalLM'` failure.
