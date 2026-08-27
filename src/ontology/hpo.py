"""
Human Phenotype Ontology (HPO) loader and similarity utilities.

Parses the official hp(-base).obo release and the phenotype.hpoa
disease-phenotype annotation file, builds the phenotype DAG (is_a edges),
computes per-term Information Content (IC) from disease annotation
frequency, and exposes Resnik / best-match-average similarity, which is
the same family of similarity used by Phenomizer / Exomiser / LIRICAL
(Section 5.1 / 6.6 of the RareSight proposal) and forms the ontology
knowledge backbone consumed by ``src/graph/build_kg.py``.

Only the Python standard library, networkx, and numpy are used, so this
module has no heavy dependencies and runs anywhere.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

import networkx as nx


TERM_RE = re.compile(r"^\[Term\]$")
ID_RE = re.compile(r"^id:\s*(HP:\d+)")
NAME_RE = re.compile(r"^name:\s*(.+)$")
ISA_RE = re.compile(r"^is_a:\s*(HP:\d+)")
OBSOLETE_RE = re.compile(r"^is_obsolete:\s*true")
ALT_ID_RE = re.compile(r"^alt_id:\s*(HP:\d+)")


@dataclass
class HPOntology:
    """In-memory HPO term DAG plus disease/gene annotations."""

    dag: nx.DiGraph = field(default_factory=nx.DiGraph)  # edges: child -> parent (is_a)
    name_of: Dict[str, str] = field(default_factory=dict)
    alt_to_primary: Dict[str, str] = field(default_factory=dict)
    disease_to_hpo: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    hpo_to_diseases: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    disease_name: Dict[str, str] = field(default_factory=dict)
    _ancestor_cache: Dict[str, Set[str]] = field(default_factory=dict)
    _ic: Dict[str, float] = field(default_factory=dict)
    _resnik_cache: Dict[tuple, float] = field(default_factory=dict)

    # ---------------------------------------------------------------- parsing
    @classmethod
    def from_obo(cls, obo_path: str | Path) -> "HPOntology":
        """Parse a hp.obo / hp-base.obo file into an HPOntology (terms + is_a DAG only)."""
        onto = cls()
        cur_id: Optional[str] = None
        cur_name: Optional[str] = None
        cur_parents: List[str] = []
        cur_alts: List[str] = []
        obsolete = False

        def flush():
            if cur_id is None or obsolete:
                return
            onto.dag.add_node(cur_id)
            if cur_name:
                onto.name_of[cur_id] = cur_name
            for p in cur_parents:
                onto.dag.add_edge(cur_id, p)
            for alt in cur_alts:
                onto.alt_to_primary[alt] = cur_id

        with open(obo_path, "r", encoding="utf-8", errors="replace") as fh:
            in_term = False
            for line in fh:
                line = line.rstrip("\n")
                if TERM_RE.match(line):
                    flush()
                    cur_id, cur_name, cur_parents, cur_alts, obsolete = None, None, [], [], False
                    in_term = True
                    continue
                if line.startswith("[") and line.endswith("]"):
                    # entering a non-[Term] stanza (Typedef, Instance, ...)
                    flush()
                    cur_id, cur_name, cur_parents, cur_alts, obsolete = None, None, [], [], False
                    in_term = False
                    continue
                if not in_term:
                    continue
                m = ID_RE.match(line)
                if m:
                    cur_id = m.group(1)
                    continue
                m = NAME_RE.match(line)
                if m and cur_name is None:
                    cur_name = m.group(1).strip()
                    continue
                m = ISA_RE.match(line)
                if m:
                    cur_parents.append(m.group(1))
                    continue
                m = ALT_ID_RE.match(line)
                if m:
                    cur_alts.append(m.group(1))
                    continue
                if OBSOLETE_RE.match(line):
                    obsolete = True
                    continue
            flush()
        return onto

    # ------------------------------------------------------------ annotations
    def load_hpoa(self, hpoa_path: str | Path, max_lines: Optional[int] = None) -> None:
        """Load phenotype.hpoa disease<->HPO annotations (tab-separated, HPO-consortium format)."""
        with open(hpoa_path, "r", encoding="utf-8", errors="replace") as fh:
            header = None
            n = 0
            for line in fh:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if header is None:
                    header = cols
                    idx = {c: i for i, c in enumerate(header)}
                    continue
                if len(cols) <= max(idx.get("database_id", 0), idx.get("hpo_id", 0)):
                    continue
                disease_id = cols[idx["database_id"]]
                hpo_id = cols[idx["hpo_id"]]
                qualifier = cols[idx.get("qualifier", -1)] if "qualifier" in idx else ""
                if qualifier == "NOT":
                    continue  # explicit negative annotation, skip
                hpo_id = self.alt_to_primary.get(hpo_id, hpo_id)
                self.disease_to_hpo[disease_id].add(hpo_id)
                self.hpo_to_diseases[hpo_id].add(disease_id)
                if "disease_name" in idx and disease_id not in self.disease_name:
                    self.disease_name[disease_id] = cols[idx["disease_name"]]
                n += 1
                if max_lines and n >= max_lines:
                    break
        self._ancestor_cache.clear()
        self._ic.clear()
        self._resnik_cache.clear()

    # ------------------------------------------------------------- DAG utils
    def ancestors(self, term: str) -> Set[str]:
        """All ancestors of a term, including itself, following is_a edges up to the root."""
        term = self.alt_to_primary.get(term, term)
        if term in self._ancestor_cache:
            return self._ancestor_cache[term]
        if term not in self.dag:
            result: Set[str] = {term}
        else:
            result = nx.descendants(self.dag, term) | {term}  # dag edges point child->parent
        self._ancestor_cache[term] = result
        return result

    def is_valid_term(self, term: str) -> bool:
        term = self.alt_to_primary.get(term, term)
        return term in self.dag

    # ------------------------------------------------------ information content
    def information_content(self, term: str) -> float:
        """
        Information content IC(t) = -log( freq(t) / freq(root) ), where freq(t) is the
        number of diseases annotated to t or any of its descendants (propagated up the
        DAG). This is the standard Resnik-style IC used by Phenomizer/Exomiser-family
        ontology similarity baselines. Requires load_hpoa() to have been called first.
        """
        if not self._ic:
            self._compute_all_ic()
        # FIX (debugging session): this used to fall back to self._ic.get("HP:0000001", 0.0),
        # i.e. the ROOT term's IC (~0, least informative) for any term with no
        # annotation-derived IC. That's backwards from the comment below _max_ic
        # and from every citation of this formula -- an unseen/unannotated term should
        # be treated as maximally specific (high IC), not maximally generic (~0 IC).
        # Verified on the real data/sample HPO release: 7,020 / 19,810 terms (35.4%)
        # hit this fallback, and they skew heavily toward rare, specific leaf terms --
        # exactly the terms proto_max_terms should be *keeping*, not discarding.
        return self._ic.get(term, self._max_ic)

    def _compute_all_ic(self) -> None:
        if not self.hpo_to_diseases:
            raise RuntimeError("Call load_hpoa() before requesting information content.")
        # propagate disease annotations upward: a disease annotated to t is also
        # "annotated" (for frequency purposes) to every ancestor of t.
        term_disease_counts: Dict[str, Set[str]] = defaultdict(set)
        for hpo_id, diseases in self.hpo_to_diseases.items():
            for anc in self.ancestors(hpo_id):
                term_disease_counts[anc] |= diseases
        total_diseases = len(self.disease_to_hpo) or 1
        self._ic = {}
        for term, diseases in term_disease_counts.items():
            freq = max(len(diseases), 1) / total_diseases
            self._ic[term] = -math.log(freq)
        # unseen terms fall back to the max IC (maximally specific / rare)
        self._max_ic = max(self._ic.values()) if self._ic else 0.0

    # -------------------------------------------------------- Resnik similarity
    def resnik_pair(self, t1: str, t2: str) -> float:
        """Resnik similarity between two HPO terms: IC of their most informative common ancestor.

        Memoized per (t1, t2) pair: best-match-average similarity re-evaluates the
        same term pairs enormously often across candidates and cases (measured at
        ~7-20 minutes per split on real Phenopacket Store-scale data before this
        cache was added), and the ontology is static within a run, so caching is safe.
        """
        key = (t1, t2) if t1 <= t2 else (t2, t1)
        cached = self._resnik_cache.get(key)
        if cached is not None:
            return cached
        a1, a2 = self.ancestors(t1), self.ancestors(t2)
        common = a1 & a2
        if not common:
            result = 0.0
        else:
            result = max(self.information_content(t) for t in common)
        self._resnik_cache[key] = result
        return result

    def best_match_average(self, query_terms: Iterable[str], disease_terms: Iterable[str]) -> float:
        """
        Best-Match-Average (BMA) similarity: for each query term, take its best Resnik
        match among the disease's terms, average both directions, symmetric. This is
        the standard Phenomizer-style patient<->disease similarity score used as the
        ontology-similarity baseline (RareSight proposal Section 6.6).
        """
        q = [t for t in query_terms if self.is_valid_term(t)]
        d = [t for t in disease_terms if self.is_valid_term(t)]
        if not q or not d:
            return 0.0
        q2d = sum(max(self.resnik_pair(qt, dt) for dt in d) for qt in q) / len(q)
        d2q = sum(max(self.resnik_pair(dt, qt) for qt in q) for dt in d) / len(d)
        return (q2d + d2q) / 2.0

    # ------------------------------------------------------------- convenience
    def num_terms(self) -> int:
        return self.dag.number_of_nodes()

    def num_diseases(self) -> int:
        return len(self.disease_to_hpo)
