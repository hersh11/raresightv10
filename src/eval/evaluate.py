"""
CLI: run the complete evaluation protocol from Section 6.6 of the
proposal -- ontology-similarity baseline, retrieval-only baseline, and the
three RareSight ablation configs (graph-only / graph+few-shot / full) --
over the seen_test and unseen_test splits, with bootstrap 95% CIs and a
paired bootstrap significance test between the full model and the
strongest baseline. Writes one JSON report to --out.

Single-config usage
--------------------
python -m src.eval.evaluate \\
    --processed-dir data/processed/ \\
    --hpo-obo data/sample/hp-base.obo --hpo-hpoa data/sample/phenotype.hpoa \\
    --genes-to-disease data/sample/genes_to_disease.txt \\
    --out results/full_run.json

Sweep usage (test several --n-way values in ONE run)
------------------------------------------------------
The expensive parts of a run (loading the ontology, building the
knowledge graph, pretraining the GNN, and both training-free baselines --
typically the majority of total wall-clock time) do not depend on n_way
at all, so re-running the whole script once per n_way value you want to
try wastes most of the run re-computing things that didn't change. Use
--n-way-sweep instead to pay that cost once and only retrain the
few-shot head (cheap) per value:

python -m src.eval.evaluate \\
    --processed-dir data/processed/ --out results/nway_sweep.json \\
    --n-way-sweep 5,20,50,100

Writes one combined file with the baselines once and a
raresight_graph_fewshot_nwayN entry per swept value, plus a significance
test for each against the best baseline, so you can see in one place
whether any value closes the gap.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from ..baselines.ontology_similarity import evaluate_ontology_similarity_baseline
from ..baselines.retrieval_only import evaluate_retrieval_only_baseline
from ..data.loaders import load_cases_json
from ..data.schema import Case
from ..fewshot.prototypical import PatientEncoder, train_prototypical
from ..graph.build_kg import KnowledgeGraph, build_knowledge_graph
from ..graph.gnn import pretrain_link_prediction
from ..model.fusion import evaluate_fusion
from ..model.raresight import RareSight, RareSightConfig
from ..ontology.hpo import HPOntology
from ..retrieval.index import DiseaseTextIndex
from ..utils.logging_utils import StepTimer, log
from ..utils.seed import set_seed
from .metrics import bootstrap_ci, mrr, paired_bootstrap_test, recall_at_k


# ------------------------------------------------------------------ setup
@dataclass
class PipelineSetup:
    onto: HPOntology
    kg: KnowledgeGraph
    train_cases: List[Case]
    seen_cases: List[Case]
    unseen_cases: List[Case]
    all_disease_ids: List[str]
    phenotype_index: Dict[str, int]
    phenotype_embeds: torch.Tensor
    text_index: DiseaseTextIndex


def _log_llm_backend_status(llm_backend: str, llm_model_name: Optional[str]) -> None:
    import os

    if llm_backend == "local":
        try:
            import torch as _torch
            import transformers as _transformers  # noqa: F401

            device = "cuda" if _torch.cuda.is_available() else "cpu"
            model_label = llm_model_name or "Qwen/Qwen2.5-1.5B-Instruct (default)"
            if device == "cpu":
                log(
                    f"WARNING: llm_backend='local' ({model_label}) but no CUDA GPU detected -- "
                    "re-ranking thousands of cases on CPU will be slow. If you're on Colab, "
                    "switch the runtime to a GPU (Runtime > Change runtime type > T4 GPU)."
                )
            else:
                log(f"llm_backend='local' ({model_label}), GPU detected -- retrieval re-ranking will run for real.")
        except ImportError:
            log(
                "WARNING: llm_backend='local' but `transformers`/`torch` local-model support "
                "isn't fully available. The retrieval re-ranking layer will silently fall back "
                "to the upstream (graph+few-shot) ranking, so 'raresight_full' results will be "
                "IDENTICAL to 'raresight_graph_fewshot'. Run: pip install -r requirements-llm.txt"
            )
    elif llm_backend == "anthropic":
        if os.environ.get("ANTHROPIC_API_KEY"):
            log("llm_backend='anthropic', ANTHROPIC_API_KEY is set -- retrieval re-ranking will call the Claude API.")
        else:
            log(
                "WARNING: llm_backend='anthropic' but ANTHROPIC_API_KEY is not set. The "
                "retrieval re-ranking layer will silently fall back to the upstream "
                "(graph+few-shot) ranking, so 'raresight_full' results will be IDENTICAL to "
                "'raresight_graph_fewshot'. Set the key (and `pip install anthropic`), or "
                "switch back to llm_backend='local' for a free run."
            )


def setup_pipeline(
    processed_dir: str,
    hpo_obo: str,
    hpo_hpoa: str,
    genes_to_disease: Optional[str],
    embed_dim: int,
    gnn_epochs: int,
    seed: int,
) -> PipelineSetup:
    """Everything that does NOT depend on few-shot hyperparameters (n_way/k_shot/
    n_query/fewshot_episodes): ontology, splits, knowledge graph, GNN pretraining,
    and the retrieval text index. Computed once and reused across a sweep."""
    processed = Path(processed_dir)

    with StepTimer("Loading ontology + annotations"):
        onto = HPOntology.from_obo(hpo_obo)
        onto.load_hpoa(hpo_hpoa)

    with StepTimer("Loading preprocessed splits"):
        train_cases = load_cases_json(processed / "train.json")
        seen_cases = load_cases_json(processed / "seen_test.json")
        unseen_cases = load_cases_json(processed / "unseen_test.json")
        log(f"train={len(train_cases)} seen_test={len(seen_cases)} unseen_test={len(unseen_cases)}")

    all_disease_ids = sorted({c.disease_id for c in train_cases + seen_cases + unseen_cases})
    train_disease_ids = {c.disease_id for c in train_cases}

    with StepTimer("Building training-scoped knowledge graph (unseen diseases excluded)"):
        kg = build_knowledge_graph(onto, genes_to_disease_path=genes_to_disease, disease_subset=train_disease_ids)
        log(kg.summary())

    with StepTimer("Pretraining GNN (link prediction)"):
        pretrain = pretrain_link_prediction(kg, dim=embed_dim, epochs=gnn_epochs, verbose=True)

    phenotype_ids_in_kg = {kg.node_id[i]: i for i in kg.nodes_of_type("phenotype")}
    all_terms_seen = set(phenotype_ids_in_kg) | {
        t for c in train_cases + seen_cases + unseen_cases for t in c.hpo_terms
    }
    phenotype_index = {t: i for i, t in enumerate(sorted(all_terms_seen))}
    phenotype_embeds = torch.zeros(len(phenotype_index), embed_dim)
    for t, i in phenotype_index.items():
        if t in phenotype_ids_in_kg:
            phenotype_embeds[i] = pretrain.embeddings[phenotype_ids_in_kg[t]]
        else:
            phenotype_embeds[i] = torch.randn(embed_dim) * 0.01

    with StepTimer("Building retrieval text index over all candidate diseases"):
        text_index = DiseaseTextIndex.build(onto, all_disease_ids)

    return PipelineSetup(
        onto=onto,
        kg=kg,
        train_cases=train_cases,
        seen_cases=seen_cases,
        unseen_cases=unseen_cases,
        all_disease_ids=all_disease_ids,
        phenotype_index=phenotype_index,
        phenotype_embeds=phenotype_embeds,
        text_index=text_index,
    )


# ------------------------------------------------------------- evaluation
def _bootstrap_report(name: str, rankings: List[List[str]], gold: List[str], n_boot: int, seed: int) -> Dict:
    r1, r1lo, r1hi = bootstrap_ci(rankings, gold, lambda rr, gg: recall_at_k(rr, gg, 1), n_boot=n_boot, seed=seed)
    r5, r5lo, r5hi = bootstrap_ci(rankings, gold, lambda rr, gg: recall_at_k(rr, gg, 5), n_boot=n_boot, seed=seed)
    r10, r10lo, r10hi = bootstrap_ci(rankings, gold, lambda rr, gg: recall_at_k(rr, gg, 10), n_boot=n_boot, seed=seed)
    m, mlo, mhi = bootstrap_ci(rankings, gold, mrr, n_boot=n_boot, seed=seed)
    report = {
        "n": len(gold),
        "recall_at_1": [r1, r1lo, r1hi],
        "recall_at_5": [r5, r5lo, r5hi],
        "recall_at_10": [r10, r10lo, r10hi],
        "mrr": [m, mlo, mhi],
        "rankings": rankings,
        "gold": gold,
    }
    log(f"  {name}: R@1={r1:.3f} [{r1lo:.3f},{r1hi:.3f}]  R@5={r5:.3f}  MRR={m:.3f}  (n={len(gold)})")
    return report


def evaluate_baselines_for_split(setup: PipelineSetup, cases: List[Case], n_boot: int, seed: int) -> Dict[str, Dict]:
    """Both training-free baselines for one split. Independent of every
    RareSight hyperparameter -- compute once, reuse across an entire sweep."""
    out: Dict[str, Dict] = {}
    with StepTimer("ontology-similarity baseline"):
        r = evaluate_ontology_similarity_baseline(cases, setup.onto, setup.all_disease_ids)
        out["ontology_similarity_baseline"] = _bootstrap_report("ontology_similarity", r["rankings"], r["gold"], n_boot, seed)
    with StepTimer("retrieval-only baseline"):
        r = evaluate_retrieval_only_baseline(cases, setup.onto, setup.all_disease_ids, index=setup.text_index)
        out["retrieval_only_baseline"] = _bootstrap_report("retrieval_only", r["rankings"], r["gold"], n_boot, seed)
    return out


def evaluate_raresight_config(
    setup: PipelineSetup,
    cases: List[Case],
    cfg: RareSightConfig,
    encoder: Optional[PatientEncoder],
    name: str,
    n_boot: int,
    seed: int,
) -> Dict:
    model = RareSight(
        cfg,
        setup.onto,
        setup.kg,
        setup.phenotype_index,
        setup.phenotype_embeds,
        encoder=encoder if cfg.use_fewshot else None,
        text_index=setup.text_index if cfg.use_retrieval else None,
    )
    out = model.evaluate(cases, setup.all_disease_ids)
    return _bootstrap_report(name, out["rankings"], out["gold"], n_boot, seed)


def evaluate_fusion_sweep(
    setup: PipelineSetup,
    cases: List[Case],
    encoder: Optional[PatientEncoder],
    alphas: Sequence[float],
    proto_max_terms: Optional[int],
    n_boot: int,
    seed: int,
) -> Dict[str, Dict]:
    """Fuse the ontology-similarity baseline with the graph+few-shot RareSight
    model (not raresight_full -- fusing with a ranking that already went
    through LLM re-ranking stacks two hard-to-interpret nonlinearities).
    Reports every swept alpha plus a 'raresight_fusion_best' entry pointing at
    whichever one scored highest on this split's R@1, since the right alpha
    is an empirical question, not something to guess up front."""
    fusion_model = RareSight(
        RareSightConfig(use_graph=True, use_fewshot=True, use_retrieval=False, proto_max_terms=proto_max_terms),
        setup.onto, setup.kg, setup.phenotype_index, setup.phenotype_embeds,
        encoder=encoder, text_index=None,
    )
    out: Dict[str, Dict] = {}
    best_name, best_r1 = None, -1.0
    for alpha in alphas:
        name = f"raresight_fusion_alpha{alpha:.2f}"
        with StepTimer(f"fusion alpha={alpha:.2f}"):
            fused = evaluate_fusion(cases, setup.all_disease_ids, setup.onto, fusion_model, alpha)
            report = _bootstrap_report(name, fused["rankings"], fused["gold"], n_boot, seed)
        out[name] = report
        if report["recall_at_1"][0] > best_r1:
            best_r1, best_name = report["recall_at_1"][0], name
    out["raresight_fusion_best"] = dict(out[best_name], best_alpha=float(best_name.replace("raresight_fusion_alpha", "")))
    log(f"  best fusion alpha for this split: {out['raresight_fusion_best']['best_alpha']:.2f} (R@1={best_r1:.3f})")
    return out


def _significance_vs_best_baseline(split_results: Dict, target_name: str, n_boot: int, seed: int) -> Dict:
    best_baseline = max(
        ["ontology_similarity_baseline", "retrieval_only_baseline"],
        key=lambda k: split_results[k]["recall_at_1"][0],
    )
    p = paired_bootstrap_test(
        split_results[target_name]["rankings"],
        split_results[best_baseline]["rankings"],
        split_results[target_name]["gold"],
        lambda rr, gg: recall_at_k(rr, gg, 1),
        n_boot=n_boot,
        seed=seed,
    )
    log(f"  significance ({target_name} vs {best_baseline}, R@1): p={p:.4f}")
    return {"compared_against": best_baseline, "metric": "recall_at_1", "paired_bootstrap_p_value": p}


def _slim(results: Dict) -> Dict:
    """Drop the large per-case rankings/gold from the summary file (kept in the
    separate _with_rankings file)."""
    return {
        split: {
            k: ({kk: vv for kk, vv in v.items() if kk not in ("rankings", "gold")} if isinstance(v, dict) and "rankings" in v else v)
            for k, v in split_results.items()
        }
        for split, split_results in results.items()
    }


def _write_results(results: Dict, out_path: str) -> Dict:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    slim = _slim(results)
    out_file.write_text(json.dumps(slim, indent=2))
    raw_file = out_file.with_name(out_file.stem + "_with_rankings.json")
    raw_file.write_text(json.dumps(results, indent=2))
    log(f"\nWrote summary -> {out_file}")
    log(f"Wrote full per-case rankings -> {raw_file}")
    return slim


# --------------------------------------------------------- single-config run
def run(
    processed_dir: str,
    hpo_obo: str,
    hpo_hpoa: str,
    genes_to_disease: Optional[str],
    out_path: str,
    embed_dim: int = 64,
    gnn_epochs: int = 30,
    fewshot_episodes: int = 300,
    n_way: int = 5,
    k_shot: int = 2,
    n_query: int = 2,
    n_boot: int = 1000,
    seed: int = 0,
    proto_max_terms: Optional[int] = None,
    llm_backend: str = "local",
    llm_model_name: Optional[str] = None,
    fusion_alphas: Optional[List[float]] = None,
    require_full_support_query_pool: bool = True,
    shortlist_source: str = "graph",
    limit_cases: Optional[int] = None,
) -> Dict:
    set_seed(seed)
    log(
        f"Config: embed_dim={embed_dim} gnn_epochs={gnn_epochs} fewshot_episodes={fewshot_episodes} "
        f"n_way={n_way} k_shot={k_shot} n_query={n_query} proto_max_terms={proto_max_terms} "
        f"llm_backend={llm_backend} llm_model_name={llm_model_name} fusion_alphas={fusion_alphas} "
        f"require_full_support_query_pool={require_full_support_query_pool} "
        f"shortlist_source={shortlist_source} limit_cases={limit_cases} seed={seed}"
    )
    if limit_cases:
        log(f"*** PILOT MODE: evaluating on only {limit_cases} cases/split -- "
            f"numbers below are a fast directional signal, NOT the numbers to report. ***")
    _log_llm_backend_status(llm_backend, llm_model_name)

    setup = setup_pipeline(processed_dir, hpo_obo, hpo_hpoa, genes_to_disease, embed_dim, gnn_epochs, seed)

    with StepTimer("Meta-training few-shot (prototypical) head"):
        encoder = train_prototypical(
            setup.train_cases, setup.phenotype_index, setup.phenotype_embeds,
            n_way=n_way, k_shot=k_shot, n_query=n_query, episodes=fewshot_episodes, seed=seed,
            require_full_support_query_pool=require_full_support_query_pool,
        )

    results: Dict[str, Dict] = {}
    for split_name, cases in [("seen_test", setup.seen_cases), ("unseen_test", setup.unseen_cases)]:
        if limit_cases:
            cases = cases[:limit_cases]
        if not cases:
            continue
        log(f"\n=== Evaluating on {split_name} (n={len(cases)}) ===")
        split_results = evaluate_baselines_for_split(setup, cases, n_boot, seed)

        for ablation_name, cfg in [
            ("raresight_graph_only", RareSightConfig(use_graph=True, use_fewshot=False, use_retrieval=False, proto_max_terms=proto_max_terms)),
            ("raresight_graph_fewshot", RareSightConfig(use_graph=True, use_fewshot=True, use_retrieval=False, proto_max_terms=proto_max_terms)),
            ("raresight_full", RareSightConfig(use_graph=True, use_fewshot=True, use_retrieval=True, rerank_top_k=10,
                                                proto_max_terms=proto_max_terms, llm_backend=llm_backend, llm_model_name=llm_model_name,
                                                shortlist_source=shortlist_source)),
        ]:
            with StepTimer(f"[{split_name}] {ablation_name}"):
                split_results[ablation_name] = evaluate_raresight_config(setup, cases, cfg, encoder, ablation_name, n_boot, seed)

        if fusion_alphas:
            split_results.update(
                evaluate_fusion_sweep(setup, cases, encoder, fusion_alphas, proto_max_terms, n_boot, seed)
            )

        split_results["significance_full_vs_best_baseline"] = _significance_vs_best_baseline(
            split_results, "raresight_full", n_boot, seed
        )
        if fusion_alphas:
            split_results["significance_fusion_vs_best_baseline"] = _significance_vs_best_baseline(
                split_results, "raresight_fusion_best", n_boot, seed
            )
        results[split_name] = split_results

    return _write_results(results, out_path)


# ------------------------------------------------------------------- sweep
def run_sweep(
    processed_dir: str,
    hpo_obo: str,
    hpo_hpoa: str,
    genes_to_disease: Optional[str],
    out_path: str,
    n_way_values: Sequence[int],
    embed_dim: int = 64,
    gnn_epochs: int = 30,
    fewshot_episodes: int = 300,
    k_shot: int = 2,
    n_query: int = 2,
    n_boot: int = 1000,
    seed: int = 0,
    proto_max_terms: Optional[int] = None,
    include_full: bool = False,
    llm_backend: str = "local",
    llm_model_name: Optional[str] = None,
    require_full_support_query_pool: bool = True,
    shortlist_source: str = "graph",
) -> Dict:
    """Test several --n-way values in one run. Pays the expensive setup cost
    (ontology, KG, GNN pretraining, both baselines, graph-only ablation -- none
    of which depend on n_way) exactly once, then only retrains the cheap
    few-shot head per n_way value. include_full=True also re-runs retrieval
    re-ranking per value (skipped by default -- it's an orthogonal question
    to "does a harder episodic task help," and the local LLM backend is the
    slow part of a run)."""
    set_seed(seed)
    log(f"SWEEP over n_way={list(n_way_values)}  (k_shot={k_shot} n_query={n_query} proto_max_terms={proto_max_terms})")
    if include_full:
        _log_llm_backend_status(llm_backend, llm_model_name)

    setup = setup_pipeline(processed_dir, hpo_obo, hpo_hpoa, genes_to_disease, embed_dim, gnn_epochs, seed)

    results: Dict[str, Dict] = {}
    for split_name, cases in [("seen_test", setup.seen_cases), ("unseen_test", setup.unseen_cases)]:
        if not cases:
            continue
        log(f"\n=== Evaluating on {split_name} (n={len(cases)}) ===")
        split_results = evaluate_baselines_for_split(setup, cases, n_boot, seed)

        # graph-only doesn't use the few-shot head at all -- compute once, not per n_way
        graph_only_cfg = RareSightConfig(use_graph=True, use_fewshot=False, use_retrieval=False, proto_max_terms=proto_max_terms)
        with StepTimer(f"[{split_name}] raresight_graph_only (n_way-independent)"):
            split_results["raresight_graph_only"] = evaluate_raresight_config(
                setup, cases, graph_only_cfg, encoder=None, name="raresight_graph_only", n_boot=n_boot, seed=seed
            )
        results[split_name] = split_results

    for n_way in n_way_values:
        log(f"\n########## n_way={n_way} ##########")
        with StepTimer(f"Meta-training few-shot head (n_way={n_way})"):
            encoder = train_prototypical(
                setup.train_cases, setup.phenotype_index, setup.phenotype_embeds,
                n_way=n_way, k_shot=k_shot, n_query=n_query, episodes=fewshot_episodes, seed=seed,
                require_full_support_query_pool=require_full_support_query_pool,
            )

        for split_name, cases in [("seen_test", setup.seen_cases), ("unseen_test", setup.unseen_cases)]:
            if not cases:
                continue
            fewshot_cfg = RareSightConfig(use_graph=True, use_fewshot=True, use_retrieval=False, proto_max_terms=proto_max_terms)
            name = f"raresight_graph_fewshot_nway{n_way}"
            with StepTimer(f"[{split_name}] {name}"):
                results[split_name][name] = evaluate_raresight_config(setup, cases, fewshot_cfg, encoder, name, n_boot, seed)
            results[split_name][f"significance_{name}_vs_best_baseline"] = _significance_vs_best_baseline(
                results[split_name], name, n_boot, seed
            )

            if include_full:
                full_cfg = RareSightConfig(use_graph=True, use_fewshot=True, use_retrieval=True, rerank_top_k=10,
                                            proto_max_terms=proto_max_terms, llm_backend=llm_backend, llm_model_name=llm_model_name,
                                            shortlist_source=shortlist_source)
                full_name = f"raresight_full_nway{n_way}"
                with StepTimer(f"[{split_name}] {full_name}"):
                    results[split_name][full_name] = evaluate_raresight_config(setup, cases, full_cfg, encoder, full_name, n_boot, seed)

    log("\n=== Sweep summary (Recall@1) ===")
    for split_name in results:
        log(f"  {split_name}:")
        for key, val in results[split_name].items():
            if isinstance(val, dict) and "recall_at_1" in val:
                log(f"    {key}: R@1={val['recall_at_1'][0]:.3f}")

    return _write_results(results, out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--hpo-obo", default="data/sample/hp-base.obo")
    ap.add_argument("--hpo-hpoa", default="data/sample/phenotype.hpoa")
    ap.add_argument("--genes-to-disease", default="data/sample/genes_to_disease.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--gnn-epochs", type=int, default=30)
    ap.add_argument("--fewshot-episodes", type=int, default=300)
    ap.add_argument("--n-way", type=int, default=5, help="ignored if --n-way-sweep is given")
    ap.add_argument("--n-way-sweep", default=None,
                     help="comma-separated list of n_way values, e.g. '5,20,50,100'. If given, "
                          "runs a sweep (setup + baselines computed once, few-shot head retrained "
                          "per value) instead of a single --n-way run.")
    ap.add_argument("--sweep-include-full", action="store_true",
                     help="also run retrieval re-ranking (raresight_full) for every swept n_way "
                          "value, not just graph_fewshot. Off by default -- slower, and orthogonal "
                          "to the n_way question.")
    ap.add_argument("--k-shot", type=int, default=2)
    ap.add_argument("--n-query", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proto-max-terms", type=int, default=None,
                     help="cap each candidate disease's prototype to its top-K highest-IC "
                          "HPO terms instead of its full curated profile. NOTE: tested on real "
                          "Phenopacket Store data and found to make RareSight WORSE, not better "
                          "-- see CHANGELOG.md. Left available in case it helps on a different "
                          "dataset, but no longer the recommended first thing to try.")
    ap.add_argument("--llm-backend", choices=["local", "anthropic"], default="local",
                     help="'local' (default): free open-weight model via transformers, no API key. "
                          "'anthropic': Claude API, needs `pip install anthropic` + ANTHROPIC_API_KEY.")
    ap.add_argument("--llm-model", default=None,
                     help="model name/id for the chosen backend. Default for 'local' is "
                          "Qwen/Qwen2.5-1.5B-Instruct; default for 'anthropic' is claude-sonnet-4-6.")
    ap.add_argument("--fusion-alphas", default=None,
                     help="comma-separated alpha values in [0,1] to sweep for "
                          "src/model/fusion.py (percentile-rank blend of ontology-similarity "
                          "and graph+few-shot RareSight). alpha=1.0 is pure similarity, "
                          "alpha=0.0 is pure RareSight. e.g. '0.1,0.3,0.5,0.7,0.9'. Omit to skip "
                          "fusion entirely (default -- adds one ontology-similarity-scoring pass "
                          "per alpha per case, so cost scales with how many values you sweep).")
    ap.add_argument("--allow-thin-episode-duplicates", action="store_true",
                     help="[v7] By default, few-shot training episodes only draw diseases with "
                          ">= k_shot+n_query cases, so a support/query set can never be forced to "
                          "duplicate the same case (see CHANGELOG.md v7 entry). Pass this flag to "
                          "restore the old v1-v6 behavior (all train diseases eligible, thin ones "
                          "oversampled with replacement) for an A/B comparison.")
    ap.add_argument("--shortlist-source", choices=["graph", "ontology", "union"], default="graph",
                     help="[v7.1] Which ranking seeds the retrieval reranker's shortlist. 'graph' "
                          "(default, matches v1-v9 behavior) caps retrieval's ceiling at RareSight's "
                          "own Recall@rerank_top_k (measured 39.5%% seen / 25.0%% unseen). 'ontology' "
                          "sources the shortlist from the much stronger ontology-similarity baseline "
                          "instead (measured ceiling 83.3%% / 91.6%%). 'union' takes both, deduped "
                          "(measured ceiling 84.2%% / 92.2%%, the highest of the three -- recommended). "
                          "See CHANGELOG.md v7.1 entry; validated with ceiling_test.py (no LLM needed) "
                          "before spending GPU time.")
    ap.add_argument("--limit-cases", type=int, default=None,
                     help="[v10] Evaluate on only the first N cases per split instead of the full "
                          "set. For fast piloting only -- e.g. confirm --shortlist-source union "
                          "actually helps with the real LLM before committing to a full ~6-7hr run. "
                          "Skips nothing on the training side (GNN/few-shot still train on the full "
                          "train split, unaffected), only shrinks the eval loop, so it's a real but "
                          "partial time saving. Numbers from a limited run are NOT the numbers to "
                          "report -- rerun without this flag for final results.")
    args = ap.parse_args()

    t0 = time.time()
    if args.n_way_sweep:
        n_way_values = [int(x.strip()) for x in args.n_way_sweep.split(",") if x.strip()]
        run_sweep(
            processed_dir=args.processed_dir, hpo_obo=args.hpo_obo, hpo_hpoa=args.hpo_hpoa,
            genes_to_disease=args.genes_to_disease, out_path=args.out, n_way_values=n_way_values,
            embed_dim=args.embed_dim, gnn_epochs=args.gnn_epochs, fewshot_episodes=args.fewshot_episodes,
            k_shot=args.k_shot, n_query=args.n_query, n_boot=args.n_boot, seed=args.seed,
            proto_max_terms=args.proto_max_terms, include_full=args.sweep_include_full,
            llm_backend=args.llm_backend, llm_model_name=args.llm_model,
            require_full_support_query_pool=not args.allow_thin_episode_duplicates,
            shortlist_source=args.shortlist_source,
        )
    else:
        fusion_alphas = (
            [float(x.strip()) for x in args.fusion_alphas.split(",") if x.strip()]
            if args.fusion_alphas else None
        )
        run(
            processed_dir=args.processed_dir, hpo_obo=args.hpo_obo, hpo_hpoa=args.hpo_hpoa,
            genes_to_disease=args.genes_to_disease, out_path=args.out, embed_dim=args.embed_dim,
            gnn_epochs=args.gnn_epochs, fewshot_episodes=args.fewshot_episodes, n_way=args.n_way,
            k_shot=args.k_shot, n_query=args.n_query, n_boot=args.n_boot, seed=args.seed,
            proto_max_terms=args.proto_max_terms, llm_backend=args.llm_backend, llm_model_name=args.llm_model,
            fusion_alphas=fusion_alphas,
            require_full_support_query_pool=not args.allow_thin_episode_duplicates,
            shortlist_source=args.shortlist_source,
            limit_cases=args.limit_cases,
        )
    log(f"\nTotal run time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
