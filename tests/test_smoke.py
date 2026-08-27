"""
End-to-end smoke test. Runs the full pipeline (ontology parsing -> KG
construction -> GNN pretraining -> few-shot meta-training -> both
baselines -> all 3 RareSight ablations -> metrics + bootstrap CI +
significance test) at a tiny scale on a *simulated* case pool derived
from the real HPO ontology (see src/data/simulate.py).

This test validates that the code is wired together correctly end to
end; it does NOT produce meaningful research results (too few epochs,
too few diseases, and -- importantly -- simulated cases are subsets of
each disease's own curated HPO terms, so the ontology-similarity
baseline is trivially strong on them; see the module docstring in
src/data/simulate.py). Use this to confirm your environment is set up
correctly before committing to a real, full-scale run on downloaded
benchmark data (scripts/03_run_full_evaluation.sh).

Run with: pytest tests/test_smoke.py -v -s
Expected runtime: under a minute on a laptop CPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines.ontology_similarity import evaluate_ontology_similarity_baseline
from src.baselines.retrieval_only import evaluate_retrieval_only_baseline
from src.data.simulate import simulate_cases_from_hpoa
from src.data.splits import assert_no_leakage, make_disease_level_split
from src.eval.metrics import bootstrap_ci, mrr, paired_bootstrap_test, recall_at_k
from src.fewshot.prototypical import train_prototypical
from src.graph.build_kg import build_knowledge_graph
from src.graph.gnn import pretrain_link_prediction
from src.model.raresight import RareSight, RareSightConfig
from src.ontology.hpo import HPOntology
from src.retrieval.index import DiseaseTextIndex
from src.retrieval.reranker import _parse_ranking, rerank

# [v10] data/sample/ is no longer bundled in the repo: phenotype.hpoa is 35 MB,
# over GitHub's 25 MB browser-upload limit. scripts/01_download_data.sh puts the
# same files in data/raw/, so look there as well before skipping.
def _find_data(filename: str):
    for sub in ("sample", "raw"):
        candidate = ROOT / "data" / sub / filename
        if candidate.exists():
            return candidate
    return ROOT / "data" / "raw" / filename


SAMPLE_OBO = _find_data("hp-base.obo")
SAMPLE_HPOA = _find_data("phenotype.hpoa")
SAMPLE_G2D = _find_data("genes_to_disease.txt")


@pytest.fixture(scope="module")
def onto():
    if not SAMPLE_OBO.exists() or not SAMPLE_HPOA.exists():
        pytest.skip(
            "hp-base.obo / phenotype.hpoa not found in data/raw/ or data/sample/. "
            "Run scripts/01_download_data.sh first."
        )
    o = HPOntology.from_obo(SAMPLE_OBO)
    o.load_hpoa(SAMPLE_HPOA)
    return o


def test_ontology_loads(onto):
    assert onto.num_terms() > 1000, "HPO ontology parsed suspiciously few terms"
    assert onto.num_diseases() > 100, "phenotype.hpoa parsed suspiciously few diseases"
    ic_root = onto.information_content("HP:0000001")
    ic_specific = onto.information_content("HP:0000002")
    assert ic_specific >= ic_root, "a more specific term should never have lower IC than the root"


def test_knowledge_graph_construction(onto):
    diseases = list(onto.disease_to_hpo.keys())[:100]
    kg = build_knowledge_graph(onto, genes_to_disease_path=SAMPLE_G2D, disease_subset=set(diseases))
    assert kg.num_nodes() > 0
    assert len(kg.edges) > 0
    assert len(kg.nodes_of_type("disease")) == len(diseases)


def test_gnn_pretraining_reduces_loss(onto):
    diseases = list(onto.disease_to_hpo.keys())[:100]
    kg = build_knowledge_graph(onto, genes_to_disease_path=SAMPLE_G2D, disease_subset=set(diseases))
    result = pretrain_link_prediction(kg, dim=16, epochs=6, verbose=False)
    assert result.embeddings.shape == (kg.num_nodes(), 16)
    assert result.losses[-1] < result.losses[0], "link-prediction loss should decrease over training"


def test_full_pipeline_end_to_end(onto):
    """The big one: build a tiny simulated benchmark and run every baseline
    and every RareSight ablation over it, exactly as scripts/03_run_full_evaluation.sh
    does at full scale, and check every stage produces well-formed output."""
    disease_subset = list(onto.disease_to_hpo.keys())[:120]
    cases = simulate_cases_from_hpoa(onto, disease_subset=disease_subset, n_per_disease=6, seed=0)
    from collections import Counter

    counts = Counter(c.disease_id for c in cases)
    cases = [c for c in cases if counts[c.disease_id] >= 3]
    assert len(cases) > 50, "smoke-test fixture produced too few cases; check simulate_cases_from_hpoa"

    split = make_disease_level_split(cases, seen_test_frac=0.15, unseen_test_frac=0.15, seed=0)
    assigned = split.assign(cases)
    assert_no_leakage(assigned)  # the actual regression test for the split bug this test suite caught
    train_cases, seen_cases, unseen_cases = assigned["train"], assigned["seen_test"], assigned["unseen_test"]
    assert train_cases and seen_cases and unseen_cases, "every split should be non-empty at this scale"

    all_disease_ids = sorted({c.disease_id for c in cases})
    train_disease_ids = {c.disease_id for c in train_cases}

    kg = build_knowledge_graph(
        onto, genes_to_disease_path=SAMPLE_G2D, disease_subset=train_disease_ids
    )
    pretrain = pretrain_link_prediction(kg, dim=16, epochs=5, verbose=False)

    phenotype_ids_in_kg = {kg.node_id[i]: i for i in kg.nodes_of_type("phenotype")}
    all_terms = set(phenotype_ids_in_kg) | {t for c in cases for t in c.hpo_terms}
    phenotype_index = {t: i for i, t in enumerate(sorted(all_terms))}
    import torch

    phenotype_embeds = torch.zeros(len(phenotype_index), 16)
    for t, i in phenotype_index.items():
        if t in phenotype_ids_in_kg:
            phenotype_embeds[i] = pretrain.embeddings[phenotype_ids_in_kg[t]]

    encoder = train_prototypical(
        train_cases, phenotype_index, phenotype_embeds, n_way=5, k_shot=2, n_query=2, episodes=20, verbose=False
    )
    text_index = DiseaseTextIndex.build(onto, all_disease_ids)

    for split_name, split_cases in [("seen_test", seen_cases), ("unseen_test", unseen_cases)]:
        onto_out = evaluate_ontology_similarity_baseline(split_cases, onto, all_disease_ids)
        retr_out = evaluate_retrieval_only_baseline(split_cases, onto, all_disease_ids, index=text_index)
        for out in (onto_out, retr_out):
            assert len(out["rankings"]) == len(split_cases)
            assert all(set(r) == set(all_disease_ids) for r in out["rankings"]), "ranking must cover every candidate"

        cfg = RareSightConfig(use_graph=True, use_fewshot=True, use_retrieval=False)
        model = RareSight(cfg, onto, kg, phenotype_index, phenotype_embeds, encoder=encoder, text_index=None)
        model_out = model.evaluate(split_cases, all_disease_ids)
        assert len(model_out["rankings"]) == len(split_cases)

        r1 = recall_at_k(model_out["rankings"], model_out["gold"], 1)
        assert 0.0 <= r1 <= 1.0
        point, lo, hi = bootstrap_ci(model_out["rankings"], model_out["gold"], lambda r, g: recall_at_k(r, g, 1), n_boot=50)
        assert lo <= point <= hi, "bootstrap CI should bracket the point estimate"

        p = paired_bootstrap_test(
            model_out["rankings"], onto_out["rankings"], model_out["gold"],
            lambda r, g: recall_at_k(r, g, 1), n_boot=50,
        )
        assert 0.0 <= p <= 1.0


def test_reranker_degrades_gracefully_when_model_unavailable(onto):
    """Regression test for a real bug: model-loading failures (no network, gated
    repo, OOM, ...) used to crash the whole evaluation run. They must instead
    fall back to the unchanged upstream ranking, logged once, not per-case."""
    diseases = list(onto.disease_to_hpo.keys())[:5]
    index = DiseaseTextIndex.build(onto, diseases)
    query_terms = list(onto.disease_to_hpo[diseases[0]])[:5]

    # A model name that cannot possibly load (works whether or not this
    # environment has internet access -- offline it fails on connection,
    # online it 404s, either way _load_local_model must catch it).
    result = rerank(
        query_terms, diseases, onto, index, backend="local", model_name="this-model-does-not-exist/fake-12345"
    )
    assert result == diseases, "failed model load must fall back to the unchanged upstream ranking, not crash"

    # calling again must not crash either (failure should be cached, not re-attempted)
    result2 = rerank(
        query_terms, diseases, onto, index, backend="local", model_name="this-model-does-not-exist/fake-12345"
    )
    assert result2 == diseases


def test_reranker_json_parsing_is_robust():
    """Smaller local models are less reliable than a frontier API model about
    emitting *only* JSON -- this must still work when the model wraps its
    answer in prose or markdown fences, and must fail cleanly (None) on
    genuinely unparseable output rather than raising."""
    candidates = ["OMIM:100", "OMIM:200", "OMIM:300"]
    assert _parse_ranking('["OMIM:200", "OMIM:100", "OMIM:300"]', candidates) == [
        "OMIM:200", "OMIM:100", "OMIM:300",
    ]
    assert _parse_ranking('Sure, here you go:\n```json\n["OMIM:300", "OMIM:100"]\n```', candidates) == [
        "OMIM:300", "OMIM:100", "OMIM:200",
    ]  # dropped candidate gets appended back
    assert _parse_ranking("I cannot help with that.", candidates) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
