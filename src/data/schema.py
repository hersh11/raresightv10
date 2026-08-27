"""Shared data structures for patient cases used throughout the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Case:
    """
    A single rare-disease diagnostic case: a set of phenotype (HPO) terms
    paired with a ground-truth disease label.

    This schema is deliberately minimal and format-agnostic so that
    RareBench, RareArena, GA4GH Phenopacket Store, GraphRareBench, and the
    Xcelerate RARE dataset can all be normalized into the same structure by
    the loaders in ``src/data/loaders.py`` (see Table 1 of the proposal).
    """

    case_id: str
    hpo_terms: List[str]
    disease_id: str  # normalized OMIM:xxxxx / ORPHA:xxxx / MONDO:xxxx identifier
    source: str = "unknown"  # e.g. "RareBench-RAMEDIS", "RareArena-RDS", "simulated"
    disease_name: Optional[str] = None
    extra: Dict = field(default_factory=dict)

    def truncated(self, n_terms: int, rng=None) -> "Case":
        """Return a copy with only ``n_terms`` HPO terms, simulating an earlier,
        less-complete presentation (RQ2 / Section 6.3 early-presentation stress test)."""
        import random

        terms = list(self.hpo_terms)
        r = rng or random
        if len(terms) > n_terms:
            terms = r.sample(terms, n_terms)
        return Case(
            case_id=f"{self.case_id}::k{n_terms}",
            hpo_terms=terms,
            disease_id=self.disease_id,
            source=self.source,
            disease_name=self.disease_name,
            extra={**self.extra, "truncated_from": len(self.hpo_terms), "n_terms": n_terms},
        )
