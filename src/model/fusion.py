"""
Score-level fusion of the ontology-similarity baseline with a RareSight
embedding model.

Not part of the original proposal -- added after the graph/few-shot
ablations underperformed the classical baseline by a wide margin even
after fixing the pretraining bugs documented in CHANGELOG.md (Updates
v6-v8). Rationale: PhenoDP (Genome Medicine, 2025) and the strongest
recent phenotype-ranking systems get their gains by treating a learned
graph signal as a complementary feature ALONGSIDE information-content
-weighted similarity, not by trying to replace it outright. This module
does the simplest version of that.

Mechanism: the two signals live on incomparable scales -- ontology
similarity is a bounded, positive "more is better" score; RareSight's
output is an unbounded Euclidean distance where "less is better". Rather
than pick an arbitrary normalization (z-score, min-max) that assumes a
particular distribution, each candidate's raw score is converted to its
PERCENTILE RANK within that query's own candidate set: the best candidate
under a given method always maps to 1.0 and the worst to 0.0, regardless
of the method's native scale. The two percentile-rank vectors are then
combined with a single tunable weight, alpha:

    fused(d) = alpha * ontology_similarity_percentile(d)
             + (1 - alpha) * raresight_percentile(d)

alpha=1.0 reproduces the ontology-similarity baseline's ranking exactly.
alpha=0.0 reproduces the RareSight model's ranking exactly (pre-retrieval;
fusion is intended to combine with graph/graph+fewshot, not raresight_full
-- fusing with a ranking that already includes an LLM reranking pass adds
a second, harder-to-interpret nonlinearity on top of the blend).
Intermediate alpha blends the two. See scripts/06_run_fusion.sh for a
sweep across alpha values.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from ..baselines.ontology_similarity import score_diseases
from ..data.schema import Case
from ..ontology.hpo import HPOntology
from .raresight import RareSight


def _percentile_ranks(
    scores: Dict[str, float], candidate_disease_ids: Sequence[str], higher_is_better: bool
) -> Dict[str, float]:
    """Map each candidate's raw score to [0, 1], where 1.0 is always 'best'
    regardless of the raw score's scale or direction. Tied scores share the
    same (average-rank) percentile, so neither method's arbitrary tie-break
    order silently dominates after fusion."""
    n = len(candidate_disease_ids)
    if n <= 1:
        return {did: 1.0 for did in candidate_disease_ids}
    ordered = sorted(candidate_disease_ids, key=lambda did: scores[did], reverse=higher_is_better)
    pct: Dict[str, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[ordered[j + 1]] == scores[ordered[i]]:
            j += 1
        avg_rank = (i + j) / 2.0  # 0-indexed, 0 = best
        for idx in range(i, j + 1):
            pct[ordered[idx]] = 1.0 - avg_rank / (n - 1)
        i = j + 1
    return pct


def rank_fused(
    case: Case,
    candidate_disease_ids: Sequence[str],
    onto: HPOntology,
    raresight_model: RareSight,
    alpha: float,
) -> List[str]:
    sim_scores = score_diseases(case.hpo_terms, onto, candidate_disease_ids)
    dists = raresight_model.score(case, candidate_disease_ids)
    dist_scores = {did: dists[i].item() for i, did in enumerate(candidate_disease_ids)}

    sim_pct = _percentile_ranks(sim_scores, candidate_disease_ids, higher_is_better=True)
    dist_pct = _percentile_ranks(dist_scores, candidate_disease_ids, higher_is_better=False)

    fused = {did: alpha * sim_pct[did] + (1.0 - alpha) * dist_pct[did] for did in candidate_disease_ids}
    return sorted(candidate_disease_ids, key=lambda did: fused[did], reverse=True)


def evaluate_fusion(
    cases: List[Case],
    candidate_disease_ids: Sequence[str],
    onto: HPOntology,
    raresight_model: RareSight,
    alpha: float,
) -> Dict:
    """Same {'rankings', 'gold'} shape as the other evaluate_* functions in
    src/baselines and src/model, so it slots into the existing
    _bootstrap_report / metrics.py machinery unchanged."""
    rankings, gold = [], []
    for c in cases:
        rankings.append(rank_fused(c, candidate_disease_ids, onto, raresight_model, alpha))
        gold.append(c.disease_id)
    return {"rankings": rankings, "gold": gold}
