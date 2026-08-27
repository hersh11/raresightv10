"""
Episodic (N-way K-shot) sampler over disease-level train-split cases.

Section 6.4, bullet 2 of the proposal: "the model is trained episodically:
each training episode presents a small 'support set' of example patients
for a handful of diseases and a 'query' patient to be matched against
them ... so the model learns a general similarity function rather than
memorizing specific diseases — directly transferable to diseases never
seen in training."
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

from ..data.schema import Case


@dataclass
class Episode:
    support: List[Case]  # length n_way * k_shot
    query: List[Case]  # length n_way * n_query
    way_diseases: List[str]  # the n_way disease ids, in prototype order
    query_labels: List[int]  # index into way_diseases for each query case


def group_by_disease(cases: List[Case], min_cases: int) -> Dict[str, List[Case]]:
    by_disease: Dict[str, List[Case]] = defaultdict(list)
    for c in cases:
        by_disease[c.disease_id].append(c)
    return {d: cs for d, cs in by_disease.items() if len(cs) >= min_cases}


class EpisodeSampler:
    """Samples N-way K-shot episodes from a pool of train-split cases.

    Diseases with too few cases to form a support+query set are handled
    by oversampling with replacement within the disease (common practice
    for rare-disease few-shot benchmarks with only 1-3 cases/disease,
    e.g. RareBench's HMS/MME subsets) rather than being dropped, so the
    episodic head still sees the full training-disease distribution.

    [FIX v7] That oversampling-with-replacement path has a sharp edge:
    if a disease has fewer than k_shot+n_query cases, its query case(s)
    are drawn from the same tiny pool as its support case(s) -- for a
    disease with exactly 1 qualifying case, support and query become the
    literal same Case object every time it's sampled. A distance-based
    classifier scores a query against its own support trivially (dist~0)
    regardless of whether the encoder has learned anything, which is a
    plausible contributor to the suspiciously high episode-0 training
    accuracy noted in CHANGELOG.md's v2 entry.

    `require_full_support_query_pool=True` (default) excludes diseases
    with fewer than k_shot+n_query cases from being selected as an
    episode "way" -- so no episode can ever contain a forced duplicate.
    This does NOT remove those diseases from the graph, from GNN
    pretraining, or from the eval-time candidate catalog -- it only
    narrows which diseases the *meta-training* episodes are drawn from.
    On the real dataset this excludes 90 of 474 train diseases (mostly
    exactly-3-case diseases) but only 3.75% of train cases (263/7004),
    so episode diversity is barely affected. Set to False to restore the
    original (v1-v6) behavior for comparison.
    """

    def __init__(self, cases: List[Case], n_way: int = 5, k_shot: int = 2, n_query: int = 2, seed: int = 0,
                 require_full_support_query_pool: bool = True):
        min_cases = (k_shot + n_query) if require_full_support_query_pool else 1
        self.by_disease = group_by_disease(cases, min_cases=min_cases)
        self.diseases = list(self.by_disease.keys())
        if len(self.diseases) < n_way:
            if require_full_support_query_pool:
                raise ValueError(
                    f"Only {len(self.diseases)} training diseases have >= k_shot+n_query="
                    f"{k_shot + n_query} cases (need >= n_way={n_way}). Lower n_way/k_shot/n_query, "
                    f"add more training data, or pass require_full_support_query_pool=False to "
                    f"restore the old with-replacement-for-thin-diseases behavior."
                )
            raise ValueError(
                f"Only {len(self.diseases)} distinct diseases available in the train split, "
                f"need at least n_way={n_way}. Lower n_way or add more training diseases."
            )
        self.n_way, self.k_shot, self.n_query = n_way, k_shot, n_query
        self.rng = random.Random(seed)

    def _sample_with_replacement_if_needed(self, pool: List[Case], k: int) -> List[Case]:
        if len(pool) >= k:
            return self.rng.sample(pool, k)
        return [self.rng.choice(pool) for _ in range(k)]

    def sample(self) -> Episode:
        way_diseases = self.rng.sample(self.diseases, self.n_way)
        support, query, query_labels = [], [], []
        for way_idx, disease in enumerate(way_diseases):
            pool = self.by_disease[disease]
            picked = self._sample_with_replacement_if_needed(pool, self.k_shot + self.n_query)
            support.extend(picked[: self.k_shot])
            for c in picked[self.k_shot :]:
                query.append(c)
                query_labels.append(way_idx)
        return Episode(support=support, query=query, way_diseases=way_diseases, query_labels=query_labels)

    def __iter__(self):
        while True:
            yield self.sample()
