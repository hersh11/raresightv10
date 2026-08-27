"""
Generate simulated patient cases from real HPO disease-phenotype
annotations (phenotype.hpoa).

This mirrors the simulated-patient pretraining strategy used by SHEPHERD
[proposal ref 1] and referenced as a limitation to report explicitly in
Section 9.2 of the proposal ("simulated or literature-derived training
patients ... may not fully capture the heterogeneity of real clinical
presentations"). Use these simulated cases for:

  1. large-scale pretraining of the knowledge-graph embedding module
     (Section 6.5, step 1), and
  2. quick pipeline smoke-testing when a real benchmark is not yet
     downloaded.

Simulated cases must NEVER be substituted for RareBench / RareArena /
Phenopacket Store cases in the final seen/unseen evaluation split — the
evaluation protocol (Section 6.6) requires real, literature- or
clinically-derived cases for reported metrics.
"""
from __future__ import annotations

import random
from typing import List, Optional

from ..ontology.hpo import HPOntology
from .schema import Case


def simulate_cases_from_hpoa(
    onto: HPOntology,
    n_per_disease: int = 1,
    min_terms: int = 2,
    max_terms: int = 8,
    dropout_rate: float = 0.3,
    add_noise_terms: int = 0,
    seed: int = 0,
    disease_subset: Optional[List[str]] = None,
) -> List[Case]:
    """
    For each disease in the ontology's disease_to_hpo table, sample
    ``n_per_disease`` simulated patients by taking a random subset of that
    disease's curated HPO terms (with a random dropout rate, to emulate
    the fact that real patients rarely present with every documented
    feature of their disease) and optionally injecting unrelated "noise"
    phenotype terms (to emulate incidental/comorbid findings).

    This is a data-augmentation / pretraining utility, not a substitute
    for real evaluation cases (see module docstring).
    """
    rng = random.Random(seed)
    all_terms = list(onto.dag.nodes())
    diseases = disease_subset or list(onto.disease_to_hpo.keys())
    cases: List[Case] = []
    for disease_id in diseases:
        terms = list(onto.disease_to_hpo[disease_id])
        if len(terms) < min_terms:
            continue
        for rep in range(n_per_disease):
            keep_n = max(min_terms, int(len(terms) * (1 - dropout_rate)))
            keep_n = min(keep_n, max_terms, len(terms))
            sampled = rng.sample(terms, keep_n)
            if add_noise_terms:
                noise = rng.sample(all_terms, min(add_noise_terms, len(all_terms)))
                sampled = list(set(sampled) | set(noise))
            cases.append(
                Case(
                    case_id=f"sim::{disease_id}::{rep}",
                    hpo_terms=sampled,
                    disease_id=disease_id,
                    source="simulated",
                    disease_name=onto.disease_name.get(disease_id),
                    extra={"n_source_terms": len(terms)},
                )
            )
    return cases
