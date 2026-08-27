"""
RQ2: how does diagnostic accuracy degrade as the number of available HPO
terms per patient shrinks, simulating an early, incomplete presentation?

This is the one research question in the proposal (Section 6.6, "stratified
analysis by number of input HPO terms (2, 3, 4, full set)") that no run in
v1-v9 ever executed. It is also the cheapest useful experiment in the
codebase: it needs no LLM, no GPU-heavy reranking, and no new data.

Design decisions worth defending in the write-up
------------------------------------------------
1. **Same case set at every k.** Cases with fewer than max(k) terms are
   dropped up front (``--min-terms``), so the k=2 / k=3 / k=4 / full points
   on the curve are computed over an identical set of patients. Without
   this, ``Case.truncated()`` silently leaves short cases untouched and the
   k=2 column quietly becomes "k=2 for long cases, full terms for short
   ones" -- a confound that would make the curve uninterpretable.

2. **Multiple truncation draws.** Which 2 of a patient's 15 terms survive is
   random and matters a lot. ``--repeats`` re-draws with a different seed
   and reports every repeat plus the mean, so the curve carries an honest
   sense of its own sampling noise. The bootstrap CI is computed on repeat 0
   only (pooling repeats would violate the independence the case-resampling
   bootstrap assumes, since the same patient appears once per repeat).

3. **Training is untouched.** The GNN and the few-shot head train once, on
   the full, untruncated train split. Only the *evaluation* cases are
   truncated. RQ2 asks about incomplete presentation at diagnosis time, not
   about training under term scarcity.

Usage
-----
python -m src.eval.rq2_sweep \
    --processed-dir data/processed/ \
    --hpo-obo data/sample/hp-base.obo --hpo-hpoa data/sample/phenotype.hpoa \
    --genes-to-disease data/sample/genes_to_disease.txt \
    --out results/rq2_sweep.json \
    --gnn-epochs 100 --fewshot-episodes 2000 --n-way 100 \
    --term-counts 2,3,4 --repeats 3
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from typing import Dict, List, Optional, Sequence

from ..data.schema import Case
from ..utils.logging_utils import StepTimer, log

# NOTE: everything that pulls in torch (src.eval.evaluate, src.fewshot.prototypical,
# src.model.raresight) is imported lazily inside the functions that need it, so this
# module -- and its pure truncation / summary logic -- can be imported and unit-tested
# in an environment without the full GPU stack installed.


# --------------------------------------------------------------- truncation
def truncate_split(cases: Sequence[Case], n_terms: int, seed: int) -> List[Case]:
    """Draw a fixed-size random subset of each case's HPO terms."""
    rng = random.Random(seed)
    return [c.truncated(n_terms, rng=rng) for c in cases]


def filter_by_min_terms(cases: Sequence[Case], min_terms: int) -> List[Case]:
    return [c for c in cases if len(c.hpo_terms) >= min_terms]


# --------------------------------------------------------------- evaluation
def _eval_all_methods(
    setup,
    cases: List[Case],
    encoder,
    label: str,
    methods: Sequence[str],
    n_boot: int,
    seed: int,
) -> Dict[str, Dict]:
    """Run every requested method on one (already truncated) case list."""
    from ..baselines.ontology_similarity import evaluate_ontology_similarity_baseline
    from ..baselines.retrieval_only import evaluate_retrieval_only_baseline
    from ..model.raresight import RareSightConfig
    from .evaluate import _bootstrap_report, evaluate_raresight_config

    out: Dict[str, Dict] = {}

    if "ontology" in methods:
        with StepTimer(f"[{label}] ontology_similarity"):
            r = evaluate_ontology_similarity_baseline(cases, setup.onto, setup.all_disease_ids)
            out["ontology_similarity_baseline"] = _bootstrap_report(
                "ontology_similarity", r["rankings"], r["gold"], n_boot, seed
            )

    if "retrieval_only" in methods:
        with StepTimer(f"[{label}] retrieval_only"):
            r = evaluate_retrieval_only_baseline(cases, setup.onto, setup.all_disease_ids, index=setup.text_index)
            out["retrieval_only_baseline"] = _bootstrap_report(
                "retrieval_only", r["rankings"], r["gold"], n_boot, seed
            )

    if "graph_only" in methods:
        cfg = RareSightConfig(use_graph=True, use_fewshot=False, use_retrieval=False)
        with StepTimer(f"[{label}] raresight_graph_only"):
            out["raresight_graph_only"] = evaluate_raresight_config(
                setup, cases, cfg, None, "raresight_graph_only", n_boot, seed
            )

    if "graph_fewshot" in methods:
        cfg = RareSightConfig(use_graph=True, use_fewshot=True, use_retrieval=False)
        with StepTimer(f"[{label}] raresight_graph_fewshot"):
            out["raresight_graph_fewshot"] = evaluate_raresight_config(
                setup, cases, cfg, encoder, "raresight_graph_fewshot", n_boot, seed
            )

    return out


def run_rq2(
    processed_dir: str,
    hpo_obo: str,
    hpo_hpoa: str,
    genes_to_disease: Optional[str],
    out_path: str,
    term_counts: Sequence[int] = (2, 3, 4),
    repeats: int = 3,
    methods: Sequence[str] = ("ontology", "graph_only", "graph_fewshot"),
    embed_dim: int = 64,
    gnn_epochs: int = 100,
    fewshot_episodes: int = 2000,
    n_way: int = 100,
    k_shot: int = 2,
    n_query: int = 2,
    n_boot: int = 500,
    seed: int = 0,
    limit_cases: Optional[int] = None,
    min_terms: Optional[int] = None,
) -> Dict:
    from ..fewshot.prototypical import train_prototypical
    from ..utils.seed import set_seed
    from .evaluate import _write_results, setup_pipeline

    set_seed(seed)
    term_counts = sorted(term_counts)
    min_terms = min_terms if min_terms is not None else max(term_counts)

    log(
        f"RQ2 config: term_counts={list(term_counts)} repeats={repeats} methods={list(methods)} "
        f"min_terms={min_terms} gnn_epochs={gnn_epochs} fewshot_episodes={fewshot_episodes} "
        f"n_way={n_way} n_boot={n_boot} seed={seed} limit_cases={limit_cases}"
    )
    if limit_cases:
        log(
            f"*** PILOT MODE: {limit_cases} cases/split. Directional only -- "
            "rerun without --limit-cases for the numbers you report. ***"
        )

    setup = setup_pipeline(processed_dir, hpo_obo, hpo_hpoa, genes_to_disease, embed_dim, gnn_epochs, seed)

    encoder = None
    if "graph_fewshot" in methods:
        with StepTimer("Meta-training few-shot (prototypical) head on FULL train split"):
            encoder = train_prototypical(
                setup.train_cases,
                setup.phenotype_index,
                setup.phenotype_embeds,
                n_way=n_way,
                k_shot=k_shot,
                n_query=n_query,
                episodes=fewshot_episodes,
                seed=seed,
            )

    results: Dict[str, Dict] = {}

    for split_name, all_cases in [("seen_test", setup.seen_cases), ("unseen_test", setup.unseen_cases)]:
        if not all_cases:
            continue

        eligible = filter_by_min_terms(all_cases, min_terms)
        dropped = len(all_cases) - len(eligible)
        if limit_cases:
            eligible = eligible[:limit_cases]
        if not eligible:
            log(f"WARNING: {split_name} has no case with >= {min_terms} HPO terms; skipping split.")
            continue

        term_lens = [len(c.hpo_terms) for c in eligible]
        log(
            f"\n=== {split_name}: {len(eligible)} eligible cases "
            f"({dropped} dropped for having < {min_terms} terms) | "
            f"terms/case median={statistics.median(term_lens)} "
            f"mean={statistics.mean(term_lens):.1f} max={max(term_lens)} ==="
        )

        split_results: Dict[str, Dict] = {
            "_meta": {
                "n_eligible": len(eligible),
                "n_dropped_below_min_terms": dropped,
                "min_terms": min_terms,
                "terms_per_case_median": statistics.median(term_lens),
                "terms_per_case_mean": statistics.mean(term_lens),
                "repeats": repeats,
                "term_counts": list(term_counts),
            }
        }

        # --- full-term reference point (deterministic, no truncation) ---
        log(f"\n--- {split_name} | k=full ---")
        for method_key, report in _eval_all_methods(
            setup, list(eligible), encoder, f"{split_name} k=full", methods, n_boot, seed
        ).items():
            split_results[f"k_full__{method_key}"] = report

        # --- truncated points ---
        for k in term_counts:
            for rep in range(repeats):
                rep_seed = seed * 1000 + rep
                truncated = truncate_split(eligible, k, rep_seed)
                log(f"\n--- {split_name} | k={k} | repeat {rep} (truncation seed {rep_seed}) ---")
                for method_key, report in _eval_all_methods(
                    setup, truncated, encoder, f"{split_name} k={k} r={rep}", methods, n_boot, seed
                ).items():
                    split_results[f"k_{k}__rep{rep}__{method_key}"] = report

        results[split_name] = split_results

    written = _write_results(results, out_path)
    _log_curve(written, term_counts, repeats, methods)
    return written


# ------------------------------------------------------------------ summary
_METHOD_KEYS = {
    "ontology": "ontology_similarity_baseline",
    "retrieval_only": "retrieval_only_baseline",
    "graph_only": "raresight_graph_only",
    "graph_fewshot": "raresight_graph_fewshot",
}


def summarize_curve(results: Dict, term_counts: Sequence[int], repeats: int, methods: Sequence[str]) -> Dict:
    """Collapse the per-repeat entries into one mean R@1 (and R@5, MRR) per (split, method, k)."""
    curve: Dict = {}
    for split, split_results in results.items():
        curve[split] = {}
        for m in methods:
            mk = _METHOD_KEYS[m]
            points = {}
            full = split_results.get(f"k_full__{mk}")
            if full:
                points["full"] = {
                    "recall_at_1_mean": full["recall_at_1"][0],
                    "recall_at_1_repeats": [full["recall_at_1"][0]],
                    "recall_at_1_ci": full["recall_at_1"][1:],
                    "recall_at_5_mean": full["recall_at_5"][0],
                    "mrr_mean": full["mrr"][0],
                }
            for k in term_counts:
                r1s, r5s, mrrs, ci = [], [], [], None
                for rep in range(repeats):
                    entry = split_results.get(f"k_{k}__rep{rep}__{mk}")
                    if not entry:
                        continue
                    r1s.append(entry["recall_at_1"][0])
                    r5s.append(entry["recall_at_5"][0])
                    mrrs.append(entry["mrr"][0])
                    if rep == 0:
                        ci = entry["recall_at_1"][1:]
                if r1s:
                    points[str(k)] = {
                        "recall_at_1_mean": statistics.mean(r1s),
                        "recall_at_1_repeats": r1s,
                        "recall_at_1_ci": ci,
                        "recall_at_5_mean": statistics.mean(r5s),
                        "mrr_mean": statistics.mean(mrrs),
                    }
            curve[split][mk] = points
    return curve


def _log_curve(results: Dict, term_counts, repeats, methods) -> None:
    curve = summarize_curve(results, term_counts, repeats, methods)
    log("\n" + "=" * 72)
    log("RQ2 CURVE -- Recall@1 by number of available HPO terms (mean over repeats)")
    log("=" * 72)
    cols = [str(k) for k in term_counts] + ["full"]
    for split, per_method in curve.items():
        log(f"\n  {split}")
        log("    " + "method".ljust(30) + "".join(f"k={c}".rjust(12) for c in cols))
        for mk, points in per_method.items():
            row = "    " + mk.ljust(30)
            for c in cols:
                p = points.get(c)
                row += (f"{p['recall_at_1_mean']*100:10.2f}%" if p else "         --").rjust(12)
            log(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--hpo-obo", default="data/sample/hp-base.obo")
    ap.add_argument("--hpo-hpoa", default="data/sample/phenotype.hpoa")
    ap.add_argument("--genes-to-disease", default="data/sample/genes_to_disease.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--term-counts", default="2,3,4", help="comma-separated k values to test, e.g. '2,3,4'")
    ap.add_argument("--repeats", type=int, default=3, help="independent truncation draws per k")
    ap.add_argument(
        "--methods",
        default="ontology,graph_only,graph_fewshot",
        help="comma-separated subset of: ontology, retrieval_only, graph_only, graph_fewshot",
    )
    ap.add_argument(
        "--min-terms",
        type=int,
        default=None,
        help="drop eval cases with fewer than this many HPO terms so every k uses the SAME "
             "case set. Defaults to max(--term-counts).",
    )
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--gnn-epochs", type=int, default=100)
    ap.add_argument("--fewshot-episodes", type=int, default=2000)
    ap.add_argument("--n-way", type=int, default=100)
    ap.add_argument("--k-shot", type=int, default=2)
    ap.add_argument("--n-query", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-cases", type=int, default=None, help="pilot only; not for reported numbers")
    args = ap.parse_args()

    term_counts = [int(x.strip()) for x in args.term_counts.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    unknown = [m for m in methods if m not in _METHOD_KEYS]
    if unknown:
        raise SystemExit(f"Unknown method(s) {unknown}. Choose from {list(_METHOD_KEYS)}")

    t0 = time.time()
    run_rq2(
        processed_dir=args.processed_dir,
        hpo_obo=args.hpo_obo,
        hpo_hpoa=args.hpo_hpoa,
        genes_to_disease=args.genes_to_disease,
        out_path=args.out,
        term_counts=term_counts,
        repeats=args.repeats,
        methods=methods,
        embed_dim=args.embed_dim,
        gnn_epochs=args.gnn_epochs,
        fewshot_episodes=args.fewshot_episodes,
        n_way=args.n_way,
        k_shot=args.k_shot,
        n_query=args.n_query,
        n_boot=args.n_boot,
        seed=args.seed,
        limit_cases=args.limit_cases,
        min_terms=args.min_terms,
    )
    log(f"\nTotal RQ2 run time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
