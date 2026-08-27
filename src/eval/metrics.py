"""
Evaluation metrics matching Section 6.6 of the proposal:
Recall@1/5/10, Mean Reciprocal Rank, bootstrap 95% confidence intervals,
and paired bootstrap / McNemar significance tests for head-to-head model
comparisons.

All functions take ``rankings``: for each case, a list of predicted
disease ids ordered most- to least-likely, and ``gold``: the list of true
disease ids in the same case order.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


def reciprocal_rank(ranked: Sequence[str], gold: str) -> float:
    for i, d in enumerate(ranked):
        if d == gold:
            return 1.0 / (i + 1)
    return 0.0


def hit_at_k(ranked: Sequence[str], gold: str, k: int) -> int:
    return int(gold in ranked[:k])


def recall_at_k(rankings: List[List[str]], gold: List[str], k: int) -> float:
    hits = [hit_at_k(r, g, k) for r, g in zip(rankings, gold)]
    return sum(hits) / len(hits) if hits else 0.0


def mrr(rankings: List[List[str]], gold: List[str]) -> float:
    rrs = [reciprocal_rank(r, g) for r, g in zip(rankings, gold)]
    return sum(rrs) / len(rrs) if rrs else 0.0


@dataclass
class MetricReport:
    n: int
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr: float


def compute_report(rankings: List[List[str]], gold: List[str]) -> MetricReport:
    return MetricReport(
        n=len(gold),
        recall_at_1=recall_at_k(rankings, gold, 1),
        recall_at_5=recall_at_k(rankings, gold, 5),
        recall_at_10=recall_at_k(rankings, gold, 10),
        mrr=mrr(rankings, gold),
    )


def bootstrap_ci(
    rankings: List[List[str]],
    gold: List[str],
    metric_fn,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Case-resampling bootstrap 95% CI for any metric_fn(rankings, gold) -> float."""
    rng = random.Random(seed)
    n = len(gold)
    point = metric_fn(rankings, gold)
    if n == 0:
        return point, point, point
    samples = []
    idxs_all = list(range(n))
    for _ in range(n_boot):
        idxs = [rng.choice(idxs_all) for _ in range(n)]
        r_s = [rankings[i] for i in idxs]
        g_s = [gold[i] for i in idxs]
        samples.append(metric_fn(r_s, g_s))
    samples.sort()
    lo = samples[int((alpha / 2) * n_boot)]
    hi = samples[int((1 - alpha / 2) * n_boot) - 1]
    return point, lo, hi


def paired_bootstrap_test(
    rankings_a: List[List[str]],
    rankings_b: List[List[str]],
    gold: List[str],
    metric_fn,
    n_boot: int = 2000,
    seed: int = 0,
) -> float:
    """
    Paired bootstrap significance test for whether model A's metric exceeds
    model B's on the same case set (Section 6.6: "paired bootstrap or
    McNemar's test for head-to-head comparisons"). Returns a two-sided
    p-value: the fraction of bootstrap resamples in which the sign of
    (A - B) flips relative to the observed difference.
    """
    rng = random.Random(seed)
    n = len(gold)
    observed_diff = metric_fn(rankings_a, gold) - metric_fn(rankings_b, gold)
    idxs_all = list(range(n))
    count = 0
    for _ in range(n_boot):
        idxs = [rng.choice(idxs_all) for _ in range(n)]
        a = metric_fn([rankings_a[i] for i in idxs], [gold[i] for i in idxs])
        b = metric_fn([rankings_b[i] for i in idxs], [gold[i] for i in idxs])
        diff = a - b
        if observed_diff >= 0 and diff <= 0:
            count += 1
        elif observed_diff < 0 and diff >= 0:
            count += 1
    return count / n_boot


def mcnemar_test(rankings_a: List[List[str]], rankings_b: List[List[str]], gold: List[str], k: int = 1) -> Dict:
    """
    McNemar's test on hit@k discordant pairs between two models on the
    same cases. Returns the contingency counts and the chi-square
    statistic with continuity correction (no scipy dependency required).
    """
    b = c = 0  # b: A right/B wrong, c: A wrong/B right
    for ra, rb, g in zip(rankings_a, rankings_b, gold):
        a_hit, b_hit = hit_at_k(ra, g, k), hit_at_k(rb, g, k)
        if a_hit and not b_hit:
            b += 1
        elif b_hit and not a_hit:
            c += 1
    if b + c == 0:
        return {"b": b, "c": c, "chi2": 0.0, "note": "no discordant pairs"}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "chi2": chi2}
