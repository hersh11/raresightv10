"""
No-LLM validation: what's the theoretical ceiling on retrieval-reranked
Recall@1 for each shortlist_source, i.e. "if the LLM picked perfectly
among the shortlist it's given, what's the best possible R@1?"

This is just Recall@rerank_top_k for whichever ranking sources the
shortlist -- doesn't need transformers/an LLM at all, so it can be
validated on real data before spending Colab GPU time on the real thing.
"""
import sys
import time

sys.path.insert(0, ".")

from src.eval.evaluate import setup_pipeline
from src.fewshot.prototypical import train_prototypical
from src.model.raresight import RareSight, RareSightConfig
from src.utils.seed import set_seed
from src.utils.logging_utils import log

SEED = 0
set_seed(SEED)
t0 = time.time()

setup = setup_pipeline(
    processed_dir="data/processed", hpo_obo="data/raw/hp-base.obo",
    hpo_hpoa="data/raw/phenotype.hpoa", genes_to_disease="data/raw/genes_to_disease.txt",
    embed_dim=64, gnn_epochs=100, seed=SEED,
)
log(f"Setup done ({time.time()-t0:.1f}s)")

encoder = train_prototypical(
    setup.train_cases, setup.phenotype_index, setup.phenotype_embeds,
    n_way=5, k_shot=2, n_query=2, episodes=2000, seed=SEED,
)
log("Encoder trained")

model = RareSight(
    RareSightConfig(use_graph=True, use_fewshot=True, use_retrieval=False),
    setup.onto, setup.kg, setup.phenotype_index, setup.phenotype_embeds,
    encoder=encoder, text_index=setup.text_index,
)

RER_K = 10
candidates = setup.all_disease_ids

for split_name, cases in [("seen_test", setup.seen_cases), ("unseen_test", setup.unseen_cases)]:
    log(f"\n===== {split_name} (n={len(cases)}) =====")
    hit_graph = hit_onto = hit_union = 0
    union_sizes = []
    t1 = time.time()
    for i, c in enumerate(cases):
        query_z = model._encode_cases([c])
        proto_z = model._disease_prototypes(candidates)
        import torch
        dists = torch.cdist(query_z, proto_z, p=2).squeeze(0)
        order = torch.argsort(dists).tolist()
        graph_ranked = [candidates[j] for j in order]
        onto_ranked = model._ontology_ranking(c, candidates)

        graph_top = graph_ranked[:RER_K]
        onto_top = onto_ranked[:RER_K]
        union_top = list(dict.fromkeys(graph_top + onto_top))
        union_sizes.append(len(union_top))

        gold = c.disease_id
        hit_graph += gold in graph_top
        hit_onto += gold in onto_top
        hit_union += gold in union_top

        if (i + 1) % 300 == 0:
            log(f"  {i+1}/{len(cases)} ({time.time()-t1:.1f}s)")

    n = len(cases)
    log(f"\n  Oracle-ceiling Recall@{RER_K} (== max possible R@1 after a PERFECT rerank):")
    log(f"    shortlist_source='graph'    (current v1-v7 default): {hit_graph/n*100:.1f}%  ({hit_graph}/{n})")
    log(f"    shortlist_source='ontology' (baseline-seeded):        {hit_onto/n*100:.1f}%  ({hit_onto}/{n})")
    log(f"    shortlist_source='union'    (both, deduped, avg size {sum(union_sizes)/len(union_sizes):.1f}): {hit_union/n*100:.1f}%  ({hit_union}/{n})")

log(f"\nTotal time: {time.time()-t0:.1f}s")
