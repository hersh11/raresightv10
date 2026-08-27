"""
Disease-level split construction and leakage enforcement.

The single most important methodological control in the RareSight
proposal (Sections 3.2, 6.1, 6.3, 6.5) is that splits are assigned at the
*disease* level, not the patient/case level: every disease is assigned
entirely to train, seen-test, or unseen-test, and no component of the
model is ever trained or fine-tuned on unseen-test-split diseases. This
directly targets the data-leakage failure mode documented in 18 of 19
system-dataset pairs reviewed in the 2026 meta-analysis the proposal
cites (ref. 12/13).

``assert_no_leakage`` is meant to be called after every dataset update, as
specified in the proposal's risk register (Section 11), and is also used
as a unit-testable invariant in tests/test_smoke.py.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence

from .schema import Case


@dataclass
class DiseaseLevelSplit:
    train_diseases: set  # train-ONLY diseases (disjoint from seen_test_diseases)
    seen_test_diseases: set  # also contribute cases to train, via a case-level holdout
    unseen_test_diseases: set
    case_holdout_frac: float = 0.3  # fraction of each seen-test disease's cases held out for testing
    seed: int = 0

    def assign(self, cases: Sequence[Case]) -> Dict[str, List[Case]]:
        out = {"train": [], "seen_test": [], "unseen_test": [], "dropped": []}
        rng = random.Random(self.seed)

        by_disease: Dict[str, List[Case]] = {}
        for c in cases:
            by_disease.setdefault(c.disease_id, []).append(c)

        for disease_id, disease_cases in by_disease.items():
            if disease_id in self.unseen_test_diseases:
                out["unseen_test"].extend(disease_cases)
            elif disease_id in self.seen_test_diseases:
                # case-level holdout: some of this disease's cases go to
                # seen_test, the rest stay in train (the model has trained
                # on the disease, but never on these specific cases).
                shuffled = list(disease_cases)
                rng.shuffle(shuffled)
                n_hold = max(1, round(len(shuffled) * self.case_holdout_frac))
                n_hold = min(n_hold, len(shuffled) - 1) if len(shuffled) > 1 else 0
                out["seen_test"].extend(shuffled[:n_hold])
                out["train"].extend(shuffled[n_hold:])
            elif disease_id in self.train_diseases:
                out["train"].extend(disease_cases)
            else:
                out["dropped"].extend(disease_cases)  # disease not assigned to any split
        return out


def make_disease_level_split(
    cases: Sequence[Case],
    seen_test_frac: float = 0.15,
    unseen_test_frac: float = 0.15,
    case_holdout_frac: float = 0.3,
    min_train_cases_per_disease: int = 1,
    seed: int = 0,
) -> DiseaseLevelSplit:
    """
    Partition the set of *diseases* present in ``cases`` into train-only /
    seen-test / unseen-test.

    - Diseases in "seen-test" also contribute cases to "train" (a
      ``case_holdout_frac`` fraction of that disease's cases is held out
      for testing, the rest stay in train) — so the model has seen the
      disease during training, but never the held-out case. This is the
      classic seen-disease generalization setting.
    - Diseases in "unseen-test" have ALL of their cases held out; none of
      their cases are used anywhere in training or pretraining. This is
      the clinically-critical setting the proposal targets (RQ1).
    """
    rng = random.Random(seed)
    diseases = sorted({c.disease_id for c in cases})
    rng.shuffle(diseases)

    n = len(diseases)
    n_unseen = max(1, int(n * unseen_test_frac))
    n_seen_test = max(1, int(n * seen_test_frac))

    unseen_test_diseases = set(diseases[:n_unseen])
    seen_test_pool = set(diseases[n_unseen : n_unseen + n_seen_test])
    train_only_diseases = set(diseases[n_unseen + n_seen_test :])

    return DiseaseLevelSplit(
        train_diseases=train_only_diseases,
        seen_test_diseases=seen_test_pool,
        unseen_test_diseases=unseen_test_diseases,
        case_holdout_frac=case_holdout_frac,
        seed=seed,
    )


def assert_no_leakage(split_cases: Dict[str, List[Case]]) -> None:
    """
    Raise AssertionError if any disease appears in more than one of
    train / seen_test / unseen_test, or if any unseen_test disease's
    cases overlap with train by case_id. Call this after every dataset
    rebuild (proposal Section 11 risk register: "re-verify after every
    dataset update").
    """
    train_d = {c.disease_id for c in split_cases.get("train", [])}
    seen_d = {c.disease_id for c in split_cases.get("seen_test", [])}
    unseen_d = {c.disease_id for c in split_cases.get("unseen_test", [])}

    overlap_train_unseen = train_d & unseen_d
    assert not overlap_train_unseen, (
        f"LEAKAGE: {len(overlap_train_unseen)} disease(s) appear in both train and "
        f"unseen_test: {sorted(list(overlap_train_unseen))[:5]}..."
    )
    overlap_seen_unseen = seen_d & unseen_d
    assert not overlap_seen_unseen, (
        f"LEAKAGE: {len(overlap_seen_unseen)} disease(s) appear in both seen_test and "
        f"unseen_test: {sorted(list(overlap_seen_unseen))[:5]}..."
    )
    train_ids = {c.case_id for c in split_cases.get("train", [])}
    unseen_ids = {c.case_id for c in split_cases.get("unseen_test", [])}
    case_overlap = train_ids & unseen_ids
    assert not case_overlap, f"LEAKAGE: {len(case_overlap)} case_id(s) appear in both train and unseen_test."

    seen_ids = {c.case_id for c in split_cases.get("seen_test", [])}
    train_seen_case_overlap = train_ids & seen_ids
    assert not train_seen_case_overlap, (
        f"LEAKAGE: {len(train_seen_case_overlap)} case_id(s) appear in both train and seen_test "
        f"(the case-level holdout for shared diseases is not being respected)."
    )
