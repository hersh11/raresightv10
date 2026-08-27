"""
Ontology-similarity baseline: ranks candidate diseases by Resnik
best-match-average similarity between the query patient's HPO terms and
each candidate disease's curated HPO terms.

This is the same family of method used by Phenomizer, Exomiser, LIRICAL
and Phen2Gene (Section 5.1), and serves in the proposal's evaluation
protocol (Section 6.6) as (a) a baseline that requires no training data
at all, so it is a useful sanity floor, and (b) part of the internal
validity check for reproducing the seen/unseen generalization gap when
compared against the fine-tuned-LLM baseline.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from ..data.schema import Case
from ..ontology.hpo import HPOntology


def score_diseases(
    query_terms: Sequence[str],
    onto: HPOntology,
    candidate_disease_ids: Sequence[str],
) -> Dict[str, float]:
    """Raw best-match-average similarity score per candidate (higher = more
    similar). Split out from rank_diseases_by_ontology_similarity so callers
    that need the actual numbers -- e.g. src/model/fusion.py -- don't have to
    recompute them from a sorted list."""
    return {
        did: onto.best_match_average(query_terms, onto.disease_to_hpo.get(did, set()))
        for did in candidate_disease_ids
    }


def rank_diseases_by_ontology_similarity(
    query_terms: Sequence[str],
    onto: HPOntology,
    candidate_disease_ids: Sequence[str],
) -> List[str]:
    """Return candidate_disease_ids sorted by descending best-match-average
    similarity to the query's HPO terms."""
    scores = score_diseases(query_terms, onto, candidate_disease_ids)
    return sorted(candidate_disease_ids, key=lambda did: scores[did], reverse=True)


def evaluate_ontology_similarity_baseline(
    cases: List[Case],
    onto: HPOntology,
    candidate_disease_ids: Sequence[str],
) -> Dict[str, List[List[str]] | List[str]]:
    """Run the baseline over a list of eval cases; returns rankings + gold
    labels in the format expected by src/eval/metrics.py."""
    rankings, gold = [], []
    for c in cases:
        ranked = rank_diseases_by_ontology_similarity(c.hpo_terms, onto, candidate_disease_ids)
        rankings.append(ranked)
        gold.append(c.disease_id)
    return {"rankings": rankings, "gold": gold}
