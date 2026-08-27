# Changelog

## Update following the first real Phenopacket Store run (results/full_run.json)

Three changes, all in response to what that run's logs showed:

### 1. `src/eval/evaluate.py` — explicit warning when `ANTHROPIC_API_KEY` is unset
The first run's `raresight_full` results were byte-for-byte identical to
`raresight_graph_fewshot` on every case, both splits. Root cause: with no
`ANTHROPIC_API_KEY` set, `src/retrieval/reranker.py`'s `rerank()` silently
falls back to returning the input ranking unchanged, so the retrieval layer
never ran. The script now logs a loud warning at startup if the key isn't
set, so this doesn't happen silently again. To actually exercise retrieval
re-ranking: `pip install anthropic` and `export ANTHROPIC_API_KEY=...`
before running `scripts/03_run_full_evaluation.sh`.

### 2. `src/model/raresight.py` — new `proto_max_terms` config option
The knowledge graph built from that run showed **~50 curated HPO terms per
disease on average** (23,429 phenotype-disease edges / 472 diseases).
Every candidate disease's "prototype" embedding is a mean/attention-pooled
average over its *entire* curated profile — averaging over that many terms
risks diluting exactly the specific signal that should separate one
disease's prototype from another's, and is a plausible contributor to why
`raresight_graph_only`/`raresight_graph_fewshot` scored far below both
training-free baselines. `RareSightConfig(proto_max_terms=K)` now caps each
disease's prototype to its top-K highest-Information-Content (most
disease-specific) terms instead of the full profile. Exposed as
`--proto-max-terms` on `src/eval/evaluate.py`. Try `--proto-max-terms 15`
(or 10, 20) and compare against the uncapped run.

Also fixed in the same pass: disease prototypes were being re-encoded from
scratch for *every single query case* (they don't depend on the query at
all), which was most of RareSight's eval-time cost. They're now computed
once per candidate set and cached — this alone should noticeably speed up
re-runs.

### 3. `src/ontology/hpo.py` — memoized `resnik_pair`
The ontology-similarity baseline took 424.7s (seen_test, n=443) and
1182.4s (unseen_test, n=1221) in the first run — almost entirely repeated
pairwise term-similarity computation. `resnik_pair` is now memoized per
(term, term) pair; the same ontology is reused across the whole run so
this is safe and should cut baseline runtime substantially, which matters
if you want to iterate on `--proto-max-terms` / `--n-way` a few times.

## What to try next

1. Re-run with `--proto-max-terms 15` (everything else the same) and
   compare `raresight_graph_only`/`raresight_graph_fewshot` against the
   first run's numbers.
2. If that helps but doesn't close the gap, also try a larger `--n-way`
   (e.g. 20-30 instead of the default 5) — the first run's few-shot
   training log showed ~70-82% training accuracy on random 5-way episodes
   from the very first logged episode, which is suspiciously high given
   an untrained-to-lightly-trained encoder, and suggests random 5-way
   episodes are too easy to force the model to learn fine-grained
   distinctions between phenotypically similar diseases -- exactly what's
   needed to compete with 557-way ranking at eval time.
3. Once you're ready to test the retrieval layer for real: set
   `ANTHROPIC_API_KEY`, `pip install anthropic`, and re-run. Compare
   `raresight_full` against `raresight_graph_fewshot` -- they should no
   longer be identical.

## Update: free open-weight local model replaces Claude API as the default reranker backend

Retrieval re-ranking now defaults to a **local, open-weight instruction-tuned
model** (`Qwen/Qwen2.5-3B-Instruct`, ungated/Apache 2.0, no HF login needed)
run via `transformers`, instead of requiring the Claude API. No API key, no
per-call cost, ever. The Claude API path still exists (`--llm-backend
anthropic`) if you ever want one polished final run with a stronger hosted
model, but it's no longer required for anything in this codebase to work.

What changed:

- **`src/retrieval/reranker.py`** — rewritten with two backends
  (`backend="local"` default, `backend="anthropic"` optional). The local
  path loads the model once and caches it (reloading per-case across
  thousands of cases would be catastrophic), applies the tokenizer's real
  chat template when available and falls back to plain concatenation
  otherwise, and truncates defensively so an unusually long prompt can't
  overflow the model's context window.
- **Robuster JSON parsing** (`_parse_ranking`) — smaller local models are
  less reliable than a frontier hosted model about emitting *only* JSON;
  parsing now also tries extracting the first `[...]` substring if a
  direct `json.loads` fails (handles markdown fences / stray prose around
  the answer), and cleanly returns `None` (triggering the normal fallback)
  on genuinely unparseable output rather than raising.
- **Graceful degradation, found via testing, not assumed** — the first
  version of this change crashed the whole evaluation run on any model-load
  failure (network issue, gated repo, OOM), because only `ImportError` was
  caught. Fixed to catch any load failure, log it once, and cache the
  failure so a doomed download isn't re-attempted on every single case.
  Generation failures are now also caught per-case so one bad case can't
  kill a multi-hour run. Both are covered by new regression tests
  (`test_reranker_degrades_gracefully_when_model_unavailable`,
  `test_reranker_json_parsing_is_robust` in `tests/test_smoke.py`).
- **`src/model/raresight.py`** — `RareSightConfig` gained `llm_backend`
  (default `"local"`) and `llm_model_name` fields, threaded through to the
  reranker call.
- **`src/eval/evaluate.py`** — new `--llm-backend {local,anthropic}` and
  `--llm-model` CLI flags. The startup log now checks whichever backend
  you selected and warns clearly if it won't actually be active (missing
  `transformers`/`torch`, no GPU, or missing `ANTHROPIC_API_KEY` for the
  anthropic path) — check this line before trusting `raresight_full`.
- **`scripts/03_run_full_evaluation.sh`** — now installs
  `requirements-llm.txt` and passes `--llm-backend local` explicitly.
- **`requirements-llm.txt`** — comment updated: `transformers`/`accelerate`/
  `tokenizers` now power the default reranker, not just the LoRA baseline.

Nothing about `--proto-max-terms` or `--n-way` changed in this update —
those are still the primary levers for the graph-only/graph+few-shot
underperformance issue; this update only fixes `raresight_full` specifically
so it can test retrieval augmentation for real, for free.

## Update: n_way sweep mode (test multiple hyperparameters in one run)

Real evidence so far: `--proto-max-terms 15` was tested on real Phenopacket
Store data and made RareSight WORSE (see above) -- both graph-only and
graph+few-shot dropped, most notably on unseen-test (roughly halved). That
hypothesis is now considered tested and not the answer. The untested
hypothesis is `--n-way`: every real run's few-shot training log shows
suspiciously high, flat training accuracy (~65-90%) on random 5-way
episodes from episode 0 onward, while the real evaluation task ranks each
query against 400-550+ candidate diseases simultaneously. If random 5-way
episodes are too easy to force the model to learn fine-grained
distinctions, that's a plausible root cause independent of anything else
we've changed.

Testing several n_way values used to mean fully separate runs, each paying
the ~20-30 minutes of ontology-similarity/retrieval-only baseline
computation and GNN pretraining again for no reason (none of that depends
on n_way). `src/eval/evaluate.py` now has a sweep mode:

```
python -m src.eval.evaluate --processed-dir data/processed --out results/nway_sweep.json --n-way-sweep "5,20,50,100"
```

or `bash scripts/05_run_nway_sweep.sh`. This computes the ontology
knowledge graph, GNN pretraining, both baselines, and the n_way-independent
`raresight_graph_only` ablation exactly once, then retrains only the
(cheap) few-shot head once per swept value, writing every value's results
side by side in one file (`raresight_graph_fewshot_nway5`,
`_nway20`, etc.), each with its own bootstrap CI and significance test
against the best baseline. Verified end-to-end in this sandbox on real
HPO-ontology-backed data: baselines and graph-only are computed once and
reused correctly, three different n_way values trained and evaluated
independently, total sweep time was comparable to a single previous run
rather than 3x it.

`run()` (the original single-`--n-way` entry point) is unchanged in
behavior -- `evaluate.py` was refactored internally (shared `setup_pipeline`
/ `evaluate_baselines_for_split` / `evaluate_raresight_config` helpers used
by both `run()` and the new `run_sweep()`) but every existing script and
command still works exactly as before.

## Update: smaller default local model (1.5B instead of 3B)

`DEFAULT_LOCAL_MODEL` in `src/retrieval/reranker.py` changed from
`Qwen/Qwen2.5-3B-Instruct` to `Qwen/Qwen2.5-1.5B-Instruct` -- roughly half
the download size and GPU memory footprint. If a Colab session is still
struggling (likely candidates: GPU memory/quota already consumed by an
earlier cell in the same session, e.g. a long LoRA fine-tuning run right
before it; or a stalled download), start a fresh runtime
(Runtime > Disconnect and delete runtime) before running the reranker, and
consider `Qwen/Qwen2.5-0.5B-Instruct` via `--llm-model` if 1.5B is still
too heavy -- quality will drop further, but it should run almost anywhere.

## Update (v5): two fixes from real v3/v4 Colab runs

**v3 finding (good news):** retrieval re-ranking actually worked and helped
-- on seen_test, `raresight_full` (R@1=5.2%) clearly beat
`raresight_graph_fewshot` (R@1=2.7%) once a real model was loaded and run.
It just took ~48 minutes for 443 cases (unbatched generation with the 3B
model, ~6.5s/case), which is almost certainly why the run looked "stuck"
on unseen_test (1,221 cases, ~2.2 hours projected) rather than actually
crashing. Fix: `max_new_tokens` default cut from 300 to 120 -- the model
only ever needs to output a short JSON list of ~10 disease ids, never
anywhere near 300 tokens. Combined with the 1.5B default from the last
update, this should meaningfully cut per-case time. (Batched generation,
processing several cases per forward pass instead of one at a time, would
help far more, but needs a real model to test properly and isn't done yet
-- flag if the smaller model + shorter output still isn't fast enough.)

**v4 finding (real bug, now with an actionable fix):** the regular
`scripts/03_run_full_evaluation.sh` run failed to load the local model
with `ModuleNotFoundError: Could not import module 'Qwen2ForCausalLM'`,
silently falling back. This is a classic Colab gotcha, not a code bug:
`transformers` was upgraded by pip in one cell but had already been
imported (e.g. by `pytest` collecting `src.*` in an earlier cell) --
the newly-installed version isn't visible to the running Python process
until the runtime restarts. `_load_local_model`'s error message now
detects this specific failure signature and tells you exactly what to do
(Runtime > Restart session, then continue from the requirements-llm.txt
install cell onward, without running anything that imports `src.*` or
`transformers` first).

## Update (v6): root-caused the graph/few-shot underperformance -- `n_way` was a dead end

The `n_way` sweep this changelog called "the untested hypothesis" has now
been run (`--n-way-sweep "5,20,50,100"`, both splits, real data). Result:
it is **not sufficient**, and the pattern in the numbers points somewhere
new.

```
seen_test   raresight_graph_only (no training at all):        R@1 = 4.51%
            raresight_graph_fewshot   n_way=5:                 R@1 = 1.58%
                                       n_way=20:                R@1 = 3.84%
                                       n_way=50:                R@1 = 5.19%
                                       n_way=100:               R@1 = 5.42%
            ontology_similarity_baseline:                      R@1 = 65.69%
```

Bigger `n_way` helps a little, with visibly diminishing returns, and tops
out *converging toward* `raresight_graph_only` -- not past it. That's the
tell: `raresight_graph_only` does no episodic training whatsoever (plain
mean-pool over frozen phenotype embeddings), so it can't be suffering from
an easy-training-task problem, and it's *still* ~14x below baseline. The
few-shot head was never the bottleneck; whatever it's built on top of is.
That points at `src/graph/` -- the GNN pretraining that produces the
phenotype embeddings every ablation shares -- not at the few-shot sampler.

Two real bugs found there, both fixed in this update:

### 1. `src/ontology/hpo.py` -- `information_content()` fallback was backwards
The docstring above `_max_ic` said unseen terms should fall back to the
*max* IC (maximally specific/rare). The actual `return` statement fell
back to `self._ic.get("HP:0000001", ...)` -- the **root** term's IC, which
is ~0 (least informative), for any term with no annotation-derived IC of
its own. Measured on the real `data/sample` HPO release: **7,020 / 19,810
terms (35.4%) hit this fallback**, and they skew heavily toward rare,
specific leaf terms (e.g. `HP:0009309` "Triangular shaped middle phalanx
of the 4th finger") -- exactly the terms `--proto-max-terms` should be
*keeping* when it sorts by IC, not discarding as if they were as generic
as the ontology root. This is almost certainly why `--proto-max-terms 15`
made things worse instead of better (see the update above): it was
capping to the "top 15 most specific terms" using an IC score that called
over a third of all terms maximally *un*-specific. Fix is one line:
fall back to the already-computed `self._max_ic` instead of the root's IC.

### 2. `src/graph/gnn.py` -- untyped negative sampling in GNN pretraining
`pretrain_link_prediction` corrupted edges by drawing `neg_dst` uniformly
from *all* KG nodes, regardless of type. Measured on the real
train-scoped KG built from `data/sample`: nodes are 59.4% phenotype,
27.3% disease, 13.3% gene. So for `phenotype_of_disease` /
`gene_causes_disease` edges (dst=disease), **72.7% of "negative" edges
were already wrong just by node type** -- easy for the model to
reject without learning anything about *which* disease. For
`disease_caused_by_gene` (dst=gene) it's 86.7%; for
`disease_has_phenotype` / `phenotype_isa_phenotype` (dst=phenotype),
40.6%. A link-prediction task this easy to "solve" via node-type
clustering gives the GNN little pressure to push phenotypically-similar-
but-distinct diseases apart -- which is exactly the fine-grained,
same-type discrimination R@1-over-400+-diseases needs, and exactly the
same *shape* of problem `n_way` was suspected of (negative/task too easy
to force fine-grained learning), just one stage earlier in the pipeline.
Fix: negatives are now drawn only from nodes of the type each relation's
destination side actually points at (`DST_TYPE_OF_RELATION`, grouped once
per run, resampled within-group every epoch). Both fixes verified against
the real `data/sample` ontology/KG in isolation (no GPU/model run needed
for that part); the training-loop change itself still needs a real run to
confirm it moves R@1, which is what this update is for.

### Not yet applied -- next lever if 1+2 aren't enough
`build_kg.py`'s comment on `phenotype_isa_phenotype` claims "both
directions stored as distinct relations," but the code only ever adds
child->parent edges -- hierarchy information flows bottom-up through the
2-layer GNN and never top-down, unlike the ontology-similarity baseline's
`ancestors()`, which uses the hierarchy in both directions. Left alone
for now so this update isolates two independently-verified bugs rather
than bundling in an architecture change (new relation = new `rel_lin`
head, changes what there is to learn) at the same time. Worth trying next
if 1+2 don't close the gap on their own.

### How to verify
Run `raresight_graph_only` by itself first -- it isolates fix #2 cleanly
(no few-shot training, no retrieval, so nothing else can explain a
change). If R@1 moves meaningfully off ~4.5%/5.4% (seen/unseen), that
confirms the GNN pretraining was the bottleneck. Then re-run
`--proto-max-terms 15` and check it no longer makes things worse than the
uncapped run -- that confirms fix #1. `raresight_graph_fewshot` and
`raresight_full` should benefit from whatever `raresight_graph_only`
gains, since they're built on the same phenotype embeddings, plus
whatever the few-shot head and retrieval add on top.

## Update (v7): `raresight_full` crash on a real Colab run -- `apply_chat_template` return type

First real run of v6 got further than any previous one: the local model
(`Qwen/Qwen2.5-1.5B-Instruct`) actually loaded this time (past the v4
Colab import-order issue), completed `raresight_graph_only` and
`raresight_graph_fewshot` on `seen_test`, then crashed partway into
`raresight_full`:

```
TypeError: ones_like(): argument 'input' (position 1) must be Tensor, not BatchEncoding
  File "src/retrieval/reranker.py", line 149, in _call_local_llm
    attention_mask = torch.ones_like(input_ids)
```

`src/retrieval/reranker.py` -- `_call_local_llm` assumed
`tokenizer.apply_chat_template(..., return_tensors="pt")` always returns
a raw `input_ids` Tensor. On the `transformers` version actually
installed in that Colab session (new enough to warn `torch_dtype` is
deprecated), it returned a `BatchEncoding` instead -- this return type is
version-dependent and isn't something to assume. Fixed to check
`isinstance(templated, torch.Tensor)` and handle both shapes: unwrap
`input_ids`/`attention_mask` from the `BatchEncoding` if that's what came
back, otherwise build `attention_mask` via `ones_like` as before.

Since `_write_results` only writes `results/*.json` once, at the very end
of a full `run()`, the crash meant nothing from that run was saved to
disk -- a full re-run is needed after this fix, there's no partial output
to salvage.

## Update (v8): real results in, applying the held-back is_a-direction fix

First real post-fix numbers (seen_test, n=443):

```
raresight_graph_only:     R@1=0.081 [0.056,0.108]  R@5=0.260  MRR=0.182
raresight_graph_fewshot:  R@1=0.088 [0.063,0.115]  R@5=0.275  MRR=0.188
ontology_similarity_baseline (for reference, prior run): R@1=0.657
```

Real, meaningful movement: `raresight_graph_only` roughly doubled (4.51%
-> 8.1%), and `raresight_graph_fewshot` at the default `n_way=5` (8.8%)
now beats even the old `n_way=100` sweep result (5.42%) -- direct
confirmation the type-constrained-negative-sampling fix was addressing a
real bottleneck, not a red herring. Still far below baseline, so applying
the other fix that was deliberately held back last update:
`phenotype_has_subtype` (parent->child) is now added alongside the
existing `phenotype_isa_phenotype` (child->parent) in
`src/graph/build_kg.py` -- hierarchy information can now flow both
directions through the 2-layer GNN, matching what the file's own comment
always claimed. `RELATIONS` grew from 5 to 6 entries; `gnn.py`'s
`DST_TYPE_OF_RELATION` map (used for type-constrained negative sampling)
updated to match. Verified on real data: `phenotype_isa_phenotype` and
`phenotype_has_subtype` produce identical edge counts (24,336 each, same
pairs, opposite direction) as expected, and every edge in the resulting
463,362-edge graph resolves to a valid destination type.

Given the size of the remaining gap (single-digit-percent R@1 vs a
65%+ baseline), don't assume this is one more bug away from closing --
it's also plausible the rest is genuine model capacity/training budget
(a 2-layer R-GCN with untuned dot-product link prediction is a much
weaker signal than Resnik similarity, which directly encodes the
ontology structure this GNN can only approximate). Worth trying
alongside/after this fix, roughly in order of effort: bump `gnn_epochs`
past 100 and check whether pretraining loss has actually plateaued;
increase `neg_ratio` now that negatives are type-constrained instead of
mostly-free (more hard negatives should matter more than they did
before); and the embedding-collapse check mentioned earlier (pairwise
cosine similarity across a sample of disease prototypes) as a fast way to
tell "still weak signal" from "well-formed but genuinely hard task"
before spending more compute.

## Update (v9): fusion -- stop asking the GNN to replace Resnik similarity, blend them

Real post-v8 numbers came in (seen_test, n=443): `raresight_graph_only`
roughly doubled again (4.51% -> 8.1% -> 11.5%), but `raresight_graph_fewshot`
and `raresight_full` are now flat-or-worse relative to `graph_only` on
`unseen_test` specifically (7.8% -> 4.7% -> 3.9% as retrieval/few-shot get
added) -- the few-shot head and reranker are actively hurting
generalization to genuinely novel diseases, a separate problem from
everything fixed so far. Meanwhile `ontology_similarity_baseline` is
still at 65-73%. Literature check (see chat, not reproduced here) found
that essentially none of the strong phenotype-only tools in this space
(Phenomizer, Exomiser, LIRICAL, Phrank) are learned-embedding-only --
they're semantic-similarity or likelihood-based -- and where deep
learning does hold up (PhenoDP, Genome Medicine 2025) it's fused with
IC-weighted similarity, not competing against it from scratch.

Added `src/model/fusion.py`: combines `ontology_similarity`'s per-candidate
score with a `graph+few-shot` RareSight model's per-candidate distance via
percentile-rank fusion (`fused = alpha * sim_percentile + (1-alpha) *
raresight_percentile`; alpha=1.0 reproduces the baseline exactly, alpha=0.0
reproduces RareSight alone). Percentile rank rather than a raw-score blend
because the two methods' scores aren't on comparable scales (bounded
similarity vs. unbounded embedding distance) and percentile rank sidesteps
having to assume a distribution for either one. Deliberately fuses with
`graph_fewshot`, not `raresight_full` -- fusing with an already-LLM-reranked
list stacks a second hard-to-interpret nonlinearity on top of the blend.

Required two small refactors, both behavior-preserving (verified against
real data -- identical output to the pre-refactor version on a real
disease/candidate-pool check): `ontology_similarity.py` now exposes
`score_diseases()` (raw per-candidate scores) alongside the existing
`rank_diseases_by_ontology_similarity()` which now just calls it and
sorts; `raresight.py` now exposes `RareSight.score()` (raw per-candidate
distances) alongside `rank()`, which now just calls it and sorts. Neither
changed its own output.

Wired into `evaluate.py` as `--fusion-alphas "0.1,0.3,0.5,0.7,0.9"` (or
any comma-separated list): sweeps every value in one run (the expensive
setup/baseline/pretraining/few-shot-training steps happen once regardless
of how many alphas are swept, same pattern as `--n-way-sweep`), reports
each `raresight_fusion_alphaX.XX` plus a `raresight_fusion_best` entry
(whichever alpha scored highest R@1 on that split) with its own
significance test against the best classical baseline. Omit the flag to
skip fusion entirely (default -- adds one extra ontology-similarity
scoring pass per swept alpha per case, so cost scales with sweep size).

Verified end-to-end against real ontology data with a mocked RareSight
model standing in for the torch-dependent half (no GPU in the verification
environment): alpha=1.0 exactly reproduces the pure ontology-similarity
ranking, alpha=0.0 exactly reproduces the pure RareSight ranking,
intermediate alphas interpolate smoothly between the two. What's NOT yet
verified is the actual R@1 with real (non-mocked) RareSight distances --
that needs a real run.

## Update (v10): merged in three independently-developed fixes + a determinism fix

Real fusion numbers came back from a v9 run (undertrained -- see below)
and, separately, real code from a parallel line of work (tracked as "v7"
/ "v7.1" in that branch's own CHANGELOG, not to be confused with this
file's earlier "Update (v7)" entry -- two different things ended up with
the same label). Both are now merged into this tree.

**Process note first:** the v9 fusion run that came back initially looked
like a regression (`raresight_graph_only` down from 11.5% to 5.9%
seen-test) with no code change to explain it. Root cause: the Colab
command for that run omitted `--gnn-epochs 100 --fewshot-episodes 2000`,
silently falling back to evaluate.py's fast-iteration defaults (30 / 300)
-- a third of the GNN training and 1/6th of the few-shot training the
"real" numbers were generated with. Not a code regression, a missing pair
of flags in the run command. Worth naming explicitly because it looked
exactly like the kind of mystery this whole file exists to track down,
and wasn't one.

**Merged from the parallel branch, three fixes:**

1. **NaN guard in `PatientEncoder.forward`** (`src/fewshot/prototypical.py`).
   2 of 557 diseases (`OMIM:601674`, `OMIM:621193`) have zero curated HPO
   terms; attention-pooling an all-masked row is `softmax(all -inf)` =
   NaN. Rows with no valid terms now get a deterministic zero vector
   instead, matching how `HPOntology.best_match_average` already guards
   the same empty-input case. Measured impact on the headline gap: small
   -- `torch.argsort` (ascending) pushes NaN to the end, so this mostly
   just meant those 2 diseases could never be predicted top-1. Fixed
   anyway; it's a real correctness bug independent of its effect size.

2. **Thin-disease episode contamination guard** (`src/fewshot/episodic.py`).
   A training disease with fewer than `k_shot+n_query` cases hit the
   with-replacement sampling path, which could draw the *same* Case
   object as both support and query in one episode -- a distance-based
   classifier scores a query against its own support trivially, no
   matter what the encoder has learned. `require_full_support_query_pool`
   (default `True`) excludes such diseases from episode sampling entirely
   (excludes 90/474 train diseases, only 3.75% of train cases). **Tested
   honestly, real A/B, same seed/data: no measurable effect** (8.35%->8.35%
   seen, 3.77%->3.69% unseen -- indistinguishable from the ~1pt noise floor
   `graph_only`, which can't even be affected by this fix, showed between
   the same two runs). Kept on by default as a real correctness
   improvement to the training signal, but it is NOT the explanation for
   the gap to baseline -- flagging clearly so this doesn't get
   re-discovered as a hypothesis later. Pass `--allow-thin-episode-duplicates`
   to restore the old behavior for comparison.

3. **`shortlist_source` -- the big one.** The retrieval reranker
   (`RareSight.rank()`) only ever reordered the top-`rerank_top_k`
   candidates from RareSight's *own* graph/few-shot ranking. That
   hard-caps retrieval's ceiling -- the best possible R@1 even with a
   perfect reranker -- at whatever Recall@10 the upstream ranker
   achieves. Measured directly with `ceiling_test.py` (no LLM/GPU needed
   -- it's just Recall@10 under each candidate shortlist source, i.e. "how
   often is the right answer even available to be reranked into 1st
   place"):

   | shortlist source | seen-test ceiling | unseen-test ceiling |
   |---|---|---|
   | `graph` (old default) | 39.5% | 25.0% |
   | `ontology` (baseline-seeded) | 83.3% | 91.6% |
   | `union` (both, deduped, ~18 candidates) | 84.2% | 92.2% |

   Added `RareSightConfig.shortlist_source` (`"graph"` / `"ontology"` /
   `"union"`) and `--shortlist-source` CLI flag; `"union"` is the
   recommended setting. Default stays `"graph"` so nothing changes unless
   you opt in. These are oracle ceilings (assume a perfect reranker), not
   a prediction of real performance -- but the old design meant no amount
   of LLM/prompt quality could ever have exceeded ~25-40%, regardless of
   how good the reranker was. This is the single highest-expected-value
   experiment sitting untested right now: run `raresight_full` with
   `--shortlist-source union` for real (100 gnn-epochs / 2000
   fewshot-episodes, both splits) and see how much of the 84-92% ceiling
   the actual LLM reasoning can reach.

**Merge mechanics:** `src/fewshot/episodic.py` and `prototypical.py`
taken as-is (no conflicting changes). `src/model/raresight.py` and
`src/eval/evaluate.py` hand-merged -- this update's `score()`/fusion
plumbing and the parallel branch's `shortlist_source`/episode-pool-guard
touched the same functions from different directions. Verified
post-merge: `RareSightConfig()` still defaults to `shortlist_source=
"graph"` (unchanged behavior unless opted in), and `fusion.py`'s
mocked-model test (see Update v9) still passes unmodified against the
merged `raresight.py`.

**Also added: a determinism fix**, prompted by a real "same --seed,
different result" observation on the parallel branch (e.g.
`raresight_graph_only` 11.51%->9.26% seen-test, same 100/2000
hyperparameters, same seed, same data). `set_seed()` previously only
called `torch.manual_seed`/`torch.cuda.manual_seed_all`, which does not
make `torch.sparse.mm` (used throughout the RGCN layers) or several other
GPU ops bitwise-reproducible. Now also sets `CUBLAS_WORKSPACE_CONFIG`,
`torch.backends.cudnn.deterministic=True`, and
`torch.use_deterministic_algorithms(True, warn_only=True)` --
`warn_only` deliberately, so a used op with no deterministic GPU kernel
in the installed torch/CUDA version produces a warning instead of
crashing the run. Not independently verified end-to-end here (needs a
real GPU run, two seeds, diff the result) -- next real run should confirm
this actually closes the reproducibility gap before trusting small
effect-size comparisons (e.g. fusion alpha differences) against it.

## Update (v11): `--limit-cases` for fast piloting (3-day deadline, ~6-7hr/run)

Added `--limit-cases N`: evaluates on only the first N cases/split instead
of the full set, for a fast directional read before committing to a full
run. Does not touch training (GNN pretraining / few-shot training still
run on the complete train split, same cost as always) -- it only shrinks
the eval loop, which is where the per-case LLM reranking cost lives.
Explicitly not a source of final numbers -- logs a loud reminder of that
when used. See chat for the reasoning on why `raresight_full`'s LLM
reranking (one generation call per case, ~1664 cases across both splits,
larger prompts now that `shortlist_source=union` can mean an ~18-candidate
shortlist instead of 10) is the most likely dominant cost in a 6-7hr run,
and why validating directionally on a subset before the full run is worth
the trade-off under real time pressure.

## Update (v10 repo): two fixes + the RQ2 and complementarity code

This is the consolidated repository. It is the v9 tree with the two fixes
below already applied, plus the analysis code needed to finish the write-up.
`python tools/apply_fixes.py` should report `0 applied, 4 already present` --
it is kept as documentation of exactly what changed and why.

Note on version numbering: the labels in this file drifted. The nine uploaded
codebases are not a straight line -- `raresightv7.zip` (ceiling_test.py,
`shortlist_source`, episode guards) and `raresight_codebase_v8_fusion.zip`
(`src/model/fusion.py`, no `shortlist_source` at all) are two *parallel*
branches off v6, merged in v9. Verified by diffing the trees, not by reading
this changelog. Worth stating in the thesis rather than presenting the
ablations as sequential.

### 1. `src/model/raresight.py` -- union shortlist ordering
`shortlist_source="union"` built the shortlist as `graph_top(10) + onto_top(10)`.
`rerank()` returns its input order unchanged on model-load failure, generation
failure, or unparseable output, so the strong ontology candidates sat at ranks
11-18, behind ten weak graph candidates. Measured on `results/pilot.json`
(unseen_test, n=60): `raresight_full` R@1 = 0.0%, R@10 = 16.7%, but
**R@18 = 91.7%**. The gold answer was inside the shortlist nearly always and
buried just below the reported cutoff nearly always -- the 0.0% was an ordering
artifact, not a model result. Ontology candidates now lead, so the worst case
(reranker does nothing) degrades to the ontology baseline instead of to zero.

### 2. `src/retrieval/reranker.py` -- fallback instrumentation
`rerank()` fell back silently on three separate failure modes. A run where the
LLM never once produced a usable ranking was indistinguishable in
`results/*.json` from one where it worked perfectly -- this is the same class of
failure as the `ANTHROPIC_API_KEY` issue at the top of this file, and it bit
twice. Adds `RERANK_STATS`, `reset_rerank_stats()` and `rerank_stats_report()`,
which reports what fraction of cases were actually re-ranked and warns loudly
below 50%. Report that number next to any `raresight_full` result.

### 3. `src/eval/rq2_sweep.py` -- RQ2, the untested research question
No run in v1-v9 executed the stratified analysis by number of input HPO terms
(2, 3, 4, full) that the proposal commits to in Section 6.6. This module does
it. No LLM, no reranking, CPU is fine. Two things it gets right that a naive
implementation would not: cases with fewer than `max(--term-counts)` terms are
dropped up front, so every point on the curve uses an identical case set
(`Case.truncated()` silently leaves short cases untouched otherwise, which
would quietly turn the k=2 column into "k=2 for long cases, full terms for
short ones"); and `--repeats` re-draws the truncation with different seeds,
because which 2 of a patient's 15 terms survive matters more than
case-resampling noise does. The bootstrap CI comes from repeat 0 only --
pooling repeats would violate the independence the case-resampling bootstrap
assumes, since the same patient appears once per repeat.

### 4. `analysis/complementarity.py` -- the fusion ceiling
Answers the question that decides whether *any* fusion or reranking scheme can
help: on the cases where the ontology baseline's top-1 is wrong, how often is
RareSight's top-1 right? On the v6 run: **6 of 152** (seen_test), **9 of 332**
(unseen_test). The oracle union -- a hypothetical perfect per-case selector --
therefore reaches only 67.04% / 73.55% against baselines of 65.69% / 72.81%.
Every real fusion rule is bounded above by that oracle, which is why the v8
alpha sweep, the n_way sweep, and every reranking variant all failed for the
same underlying reason rather than for separate tunable ones.

The script also reproduces three fusion families directly from saved rankings,
with no re-run needed, showing the failure is not specific to the percentile
rule in `src/model/fusion.py`. On that rule specifically: with 557 candidates,
adjacent percentile ranks differ by 1/557 ~= 0.0018, so a weight of 0.1 on a
near-random second ranking completely reorders the baseline's top candidates.
The swept alpha grid of 0.1-0.9 could never have worked; parity only returns
around alpha ~= 0.995, and `raresight_fusion_best` = 27.5% is fusion
asymptoting toward the pure baseline from below rather than improving on it.

### 5. Repository hygiene
`data/sample/` is no longer bundled -- `phenotype.hpoa` alone is 35 MB, past
GitHub's 25 MB browser-upload limit. `scripts/01_download_data.sh` fetches the
same files into `data/raw/`, which is what `configs/default.yaml` already
points at. `tests/test_smoke.py` now looks in `data/raw/` as well as
`data/sample/` before skipping. The original v9 README is preserved unchanged
at `docs/README_v9.md`.
