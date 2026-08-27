"""
Retrieval-only baseline (Section 6.6): TF-IDF retrieval over disease text
with no knowledge-graph embedding and no episodic few-shot training. Used
together with the fine-tuned-LLM baseline to reproduce the known
seen/unseen accuracy gap reported in the 2026 meta-analysis (ref. 12)
before evaluating RareSight itself, per the proposal's milestone at Week
11 ("baseline results confirm (or refute) the expected seen/unseen
accuracy gap").
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from ..data.schema import Case
from ..ontology.hpo import HPOntology
from ..retrieval.index import DiseaseTextIndex


def evaluate_retrieval_only_baseline(
    cases: List[Case],
    onto: HPOntology,
    candidate_disease_ids: Sequence[str],
    index: DiseaseTextIndex | None = None,
) -> Dict[str, List[List[str]] | List[str]]:
    index = index or DiseaseTextIndex.build(onto, candidate_disease_ids)
    rankings, gold = [], []
    for c in cases:
        ranked = index.query(c.hpo_terms, onto, top_k=len(candidate_disease_ids))
        rankings.append(ranked)
        gold.append(c.disease_id)
    return {"rankings": rankings, "gold": gold}
