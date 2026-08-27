"""
CLI: build the normalized, disease-level-split case pool used by every
downstream step (baselines, pretraining, few-shot training, evaluation).

Usage examples
--------------
# Combine one or more already-downloaded, already-exported sources into a
# single split (edit --loader/--path/--kwargs per source you have):

python -m src.data.preprocess \\
    --source rarebench_json data/raw/ramedis.json \\
    --source phenopacket_directory data/raw/phenopacket_store/ \\
    --out data/processed/

# Or, to smoke-test the whole pipeline with simulated cases derived from
# real HPO disease annotations instead of a downloaded benchmark:

python -m src.data.preprocess --simulate --out data/processed/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from ..ontology.hpo import HPOntology
from .loaders import LOADER_REGISTRY
from .schema import Case
from .simulate import simulate_cases_from_hpoa
from .splits import assert_no_leakage, make_disease_level_split


def dedupe(cases: List[Case]) -> List[Case]:
    """Drop exact duplicate cases (same disease + identical HPO term set),
    which otherwise inflate apparent performance if the same literature
    case was ingested by more than one source (Section 6.3: quality
    control / deduplication)."""
    seen = set()
    out = []
    for c in cases:
        key = (c.disease_id, tuple(sorted(c.hpo_terms)))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--source",
        nargs=2,
        action="append",
        metavar=("LOADER", "PATH"),
        default=[],
        help=f"one of {list(LOADER_REGISTRY)} plus a file/directory path; repeatable",
    )
    ap.add_argument("--hpo-obo", default="data/sample/hp-base.obo")
    ap.add_argument("--hpo-hpoa", default="data/sample/phenotype.hpoa")
    ap.add_argument("--simulate", action="store_true", help="use simulated cases instead of / in addition to --source")
    ap.add_argument("--simulate-n-diseases", type=int, default=None, help="cap number of diseases when simulating")
    ap.add_argument("--simulate-n-per-disease", type=int, default=1, help="simulated cases generated per disease")
    ap.add_argument("--seen-test-frac", type=float, default=0.15)
    ap.add_argument("--unseen-test-frac", type=float, default=0.15)
    ap.add_argument("--min-cases-per-disease", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    onto = HPOntology.from_obo(args.hpo_obo)
    onto.load_hpoa(args.hpo_hpoa)

    all_cases: List[Case] = []
    for loader_name, path in args.source:
        if loader_name not in LOADER_REGISTRY:
            raise SystemExit(f"Unknown loader '{loader_name}'. Choose from {list(LOADER_REGISTRY)}")
        all_cases.extend(LOADER_REGISTRY[loader_name](path))

    if args.simulate or not all_cases:
        disease_subset = None
        if args.simulate_n_diseases:
            disease_subset = list(onto.disease_to_hpo.keys())[: args.simulate_n_diseases]
        all_cases.extend(
            simulate_cases_from_hpoa(
                onto, disease_subset=disease_subset, n_per_disease=args.simulate_n_per_disease, seed=args.seed
            )
        )

    # keep only cases whose disease and HPO terms are recognized by this ontology release
    all_cases = [c for c in all_cases if any(onto.is_valid_term(t) for t in c.hpo_terms)]
    all_cases = dedupe(all_cases)

    # drop diseases with fewer cases than the minimum needed to form a usable split
    from collections import Counter

    counts = Counter(c.disease_id for c in all_cases)
    all_cases = [c for c in all_cases if counts[c.disease_id] >= args.min_cases_per_disease]

    split = make_disease_level_split(
        all_cases,
        seen_test_frac=args.seen_test_frac,
        unseen_test_frac=args.unseen_test_frac,
        seed=args.seed,
    )
    assigned = split.assign(all_cases)
    assert_no_leakage(assigned)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ["train", "seen_test", "unseen_test", "dropped"]:
        path = out_dir / f"{split_name}.json"
        payload = [
            {
                "case_id": c.case_id,
                "hpo_terms": c.hpo_terms,
                "disease_id": c.disease_id,
                "source": c.source,
                "disease_name": c.disease_name,
            }
            for c in assigned[split_name]
        ]
        path.write_text(json.dumps(payload, indent=2))
        print(f"wrote {len(payload):6d} cases -> {path}")

    n_diseases = len({c.disease_id for c in all_cases})
    print(
        f"\nTotal: {len(all_cases)} cases across {n_diseases} diseases | "
        f"train diseases={len(split.train_diseases)} "
        f"seen_test diseases={len(split.seen_test_diseases)} "
        f"unseen_test diseases={len(split.unseen_test_diseases)}"
    )
    print("Leakage check passed: no disease appears in both a train-adjacent split and unseen_test.")


if __name__ == "__main__":
    main()
