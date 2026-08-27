"""
Offline unit tests for the parts of src/eval/rq2_sweep.py that don't need
torch, a GPU, or the real dataset. Run before spending Colab hours:

    python tools/test_rq2_logic.py

Checks the two things most likely to silently invalidate the RQ2 curve:
the same-case-set guarantee across k, and correct averaging over repeats.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.schema import Case  # noqa: E402
from src.eval.rq2_sweep import (  # noqa: E402
    filter_by_min_terms,
    summarize_curve,
    truncate_split,
)

FAILURES = []


def check(condition: bool, label: str) -> None:
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}")
        FAILURES.append(label)


def make_cases():
    return [
        Case(case_id="c1", hpo_terms=[f"HP:{i:07d}" for i in range(10)], disease_id="OMIM:1"),
        Case(case_id="c2", hpo_terms=[f"HP:{i:07d}" for i in range(5)], disease_id="OMIM:2"),
        Case(case_id="c3", hpo_terms=[f"HP:{i:07d}" for i in range(4)], disease_id="OMIM:3"),
        Case(case_id="c4", hpo_terms=[f"HP:{i:07d}" for i in range(2)], disease_id="OMIM:4"),
        Case(case_id="c5", hpo_terms=["HP:0000001"], disease_id="OMIM:5"),
    ]


print("filter_by_min_terms")
cases = make_cases()
eligible = filter_by_min_terms(cases, 4)
check(len(eligible) == 3, "drops cases with fewer than min_terms (5 -> 3 at min_terms=4)")
check(all(len(c.hpo_terms) >= 4 for c in eligible), "every surviving case has >= min_terms terms")

print("\ntruncate_split -- the same-case-set guarantee")
for k in (2, 3, 4):
    trunc = truncate_split(eligible, k, seed=0)
    check(all(len(c.hpo_terms) == k for c in trunc), f"every case has exactly k={k} terms (no silent pass-through)")
    check([c.disease_id for c in trunc] == [c.disease_id for c in eligible], f"k={k} preserves case order and labels")
    check(len(trunc) == len(eligible), f"k={k} keeps the same number of cases")

unfiltered = truncate_split(cases, 4, seed=0)
check(
    any(len(c.hpo_terms) != 4 for c in unfiltered),
    "WITHOUT filtering, short cases keep more/fewer than k terms -- this is exactly the "
    "confound filter_by_min_terms exists to prevent",
)

print("\ntruncate_split -- repeat draws differ but are reproducible")
a0 = truncate_split(eligible, 2, seed=0)
a0_again = truncate_split(eligible, 2, seed=0)
a1 = truncate_split(eligible, 2, seed=1)
check([c.hpo_terms for c in a0] == [c.hpo_terms for c in a0_again], "same seed reproduces the same draw")
check([c.hpo_terms for c in a0] != [c.hpo_terms for c in a1], "different seeds give a different draw")
check(all(set(t.hpo_terms).issubset(set(o.hpo_terms)) for t, o in zip(a0, eligible)), "truncated terms are a subset of the original")

print("\nsummarize_curve -- averaging over repeats")
fake = {
    "seen_test": {
        "k_full__ontology_similarity_baseline": {"recall_at_1": [0.60, 0.55, 0.65], "recall_at_5": [0.8, 0, 0], "mrr": [0.7, 0, 0]},
        "k_2__rep0__ontology_similarity_baseline": {"recall_at_1": [0.30, 0.25, 0.35], "recall_at_5": [0.5, 0, 0], "mrr": [0.4, 0, 0]},
        "k_2__rep1__ontology_similarity_baseline": {"recall_at_1": [0.40, 0.35, 0.45], "recall_at_5": [0.5, 0, 0], "mrr": [0.4, 0, 0]},
    }
}
curve = summarize_curve(fake, [2], repeats=2, methods=["ontology"])
pt = curve["seen_test"]["ontology_similarity_baseline"]["2"]
check(abs(pt["recall_at_1_mean"] - 0.35) < 1e-9, "mean over repeats is correct (0.30, 0.40 -> 0.35)")
check(pt["recall_at_1_repeats"] == [0.30, 0.40], "individual repeat values are retained for the noise band")
check(pt["recall_at_1_ci"] == [0.25, 0.35], "CI is taken from repeat 0 only, not pooled across repeats")
check(curve["seen_test"]["ontology_similarity_baseline"]["full"]["recall_at_1_mean"] == 0.60, "full-terms point carried through")

print("\n" + ("ALL CHECKS PASSED" if not FAILURES else f"{len(FAILURES)} CHECK(S) FAILED: {FAILURES}"))
sys.exit(1 if FAILURES else 0)
