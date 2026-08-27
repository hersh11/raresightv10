"""
Lightweight TF-IDF retrieval index over per-disease "documents" built from
HPO term names (and, if you provide them, case-report excerpts / Orphanet
free-text summaries — see ``add_external_text``).

This backs two things in the proposal:
  * the "retrieval-only (no graph, no few-shot)" baseline (Section 6.6),
    used to reproduce the seen/unseen generalization gap as an internal
    validity check;
  * the evidence retrieval step of the RareSight re-ranking layer
    (Section 6.4 bullet 3), which needs *some* index to pull supporting
    text from before handing candidates + evidence to the LLM re-ranker.

Uses scikit-learn's TfidfVectorizer (already a project dependency) rather
than adding a bespoke BM25 implementation or a new package.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..ontology.hpo import HPOntology


@dataclass
class DiseaseTextIndex:
    disease_ids: List[str] = field(default_factory=list)
    documents: List[str] = field(default_factory=list)
    vectorizer: Optional[TfidfVectorizer] = None
    matrix: Any = None

    @classmethod
    def build(cls, onto: HPOntology, disease_ids: Sequence[str], external_text: Dict[str, str] | None = None) -> "DiseaseTextIndex":
        external_text = external_text or {}
        ids, docs = [], []
        for did in disease_ids:
            terms = onto.disease_to_hpo.get(did, set())
            names = [onto.name_of.get(t, t) for t in terms]
            doc = " ".join(names)
            if did in external_text:
                doc = doc + " " + external_text[did]
            ids.append(did)
            docs.append(doc if doc.strip() else did)
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
        matrix = vec.fit_transform(docs)
        return cls(disease_ids=ids, documents=docs, vectorizer=vec, matrix=matrix)

    def query(self, hpo_terms: Sequence[str], onto: HPOntology, top_k: int = 20) -> List[str]:
        names = [onto.name_of.get(t, t) for t in hpo_terms]
        q_text = " ".join(names)
        q_vec = self.vectorizer.transform([q_text])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        order = sims.argsort()[::-1][:top_k]
        return [self.disease_ids[i] for i in order]

    def query_with_scores(self, hpo_terms: Sequence[str], onto: HPOntology, top_k: int = 20):
        names = [onto.name_of.get(t, t) for t in hpo_terms]
        q_text = " ".join(names)
        q_vec = self.vectorizer.transform([q_text])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        order = sims.argsort()[::-1][:top_k]
        return [(self.disease_ids[i], float(sims[i])) for i in order]

    def document_for(self, disease_id: str) -> str:
        try:
            return self.documents[self.disease_ids.index(disease_id)]
        except ValueError:
            return ""
