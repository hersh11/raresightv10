"""
The full RareSight model (Section 6.4), assembled from three independently
ablatable components so the evaluation protocol in Section 6.6 can run:

    graph-only            use_graph=True,  use_fewshot=False, use_retrieval=False
    graph + few-shot       use_graph=True,  use_fewshot=True,  use_retrieval=False
    full RareSight         use_graph=True,  use_fewshot=True,  use_retrieval=True

At inference time, a candidate disease's "prototype" is the encoder's
embedding of that disease's own curated HPO profile (onto.disease_to_hpo),
rather than an average of labelled training patients — this is what lets
the model rank *any* candidate disease, seen or unseen, the same way
Phenomizer-style tools do, while still benefiting from a learned
(graph + episodically-trained) distance function instead of a fixed IC
formula. Document this design choice if you deviate from it in the
write-up: the proposal specifies the general architecture but not this
exact prototype-construction rule for full-catalog ranking.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from ..data.schema import Case
from ..fewshot.prototypical import PatientEncoder, cases_to_padded_embeddings
from ..graph.build_kg import KnowledgeGraph
from ..ontology.hpo import HPOntology
from ..retrieval.index import DiseaseTextIndex
from ..retrieval.reranker import rerank as llm_rerank


@dataclass
class RareSightConfig:
    use_graph: bool = True
    use_fewshot: bool = True
    use_retrieval: bool = True
    embed_dim: int = 64
    rerank_top_k: int = 10
    # [v7.1, merged] Which ranking the LLM reranker's shortlist is drawn from. The
    # original design ("graph") hard-caps retrieval's ceiling at whatever
    # Recall@rerank_top_k the graph/few-shot ranker achieves -- measured directly
    # (ceiling_test.py) at 39.5% seen / 25.0% unseen, i.e. no amount of LLM
    # reasoning quality could ever exceed that. "ontology" sources the shortlist
    # from the (much stronger, training-free) ontology-similarity baseline
    # instead -- measured ceiling 83.3% seen / 91.6% unseen. "union" takes the
    # top candidates from both rankings (deduped, ~18 candidates typically) so
    # RareSight's own graph signal can still contribute a candidate the baseline
    # missed -- measured ceiling 84.2% seen / 92.2% unseen, the highest of the
    # three and the recommended setting.
    shortlist_source: str = "graph"  # "graph" (v1-v9 default) | "ontology" | "union"
    proto_max_terms: Optional[int] = None  # if set, cap each disease prototype to its
    # top-K highest-Information-Content (most disease-specific) HPO terms instead of
    # its full curated profile. Curated profiles can run 30-80+ terms for well-studied
    # diseases (measured ~50 terms/disease average on Phenopacket Store); averaging
    # over that many terms risks diluting the specific signal that separates one
    # disease's prototype from another's. Try e.g. 15-20 if graph-only/graph+fewshot
    # ablations are underperforming the ontology-similarity baseline by a wide margin.
    llm_backend: str = "local"  # "local" (free open-weight model, default) or "anthropic"
    llm_model_name: Optional[str] = None  # None = backend's default (see src/retrieval/reranker.py)


class RareSight:
    def __init__(
        self,
        config: RareSightConfig,
        onto: HPOntology,
        kg: KnowledgeGraph,
        phenotype_index: Dict[str, int],
        phenotype_embeds: torch.Tensor,
        encoder: Optional[PatientEncoder],
        text_index: Optional[DiseaseTextIndex],
    ):
        self.config = config
        self.onto = onto
        self.kg = kg
        self.phenotype_index = phenotype_index
        self.phenotype_embeds = phenotype_embeds
        self.encoder = encoder
        self.text_index = text_index
        self._proto_cache: Dict[tuple, torch.Tensor] = {}

    # -------------------------------------------------------- case encoding
    def _encode_cases(self, cases: List[Case]) -> torch.Tensor:
        batch, mask = cases_to_padded_embeddings(cases, self.phenotype_index, self.phenotype_embeds)
        if self.config.use_fewshot and self.encoder is not None:
            with torch.no_grad():
                return self.encoder(batch, mask)
        # no few-shot head: mean-pool the (graph or non-graph) phenotype embeddings directly
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
        return (batch * mask.unsqueeze(-1)).sum(dim=1) / denom

    def _disease_terms(self, disease_id: str) -> List[str]:
        terms = list(self.onto.disease_to_hpo.get(disease_id, set()))
        k = self.config.proto_max_terms
        if k is not None and len(terms) > k:
            terms = sorted(terms, key=lambda t: self.onto.information_content(t), reverse=True)[:k]
        return terms

    def _disease_prototypes(self, disease_ids: Sequence[str]) -> torch.Tensor:
        """Encode every candidate disease's prototype once and cache it, keyed by the
        exact candidate set + config -- these do not depend on the query case, so
        recomputing them per case (the original implementation) wasted the large
        majority of RareSight's eval-time compute for no benefit."""
        key = tuple(disease_ids)
        if key in self._proto_cache:
            return self._proto_cache[key]
        proto_cases = [
            Case(case_id=f"proto::{d}", hpo_terms=self._disease_terms(d), disease_id=d) for d in disease_ids
        ]
        z = self._encode_cases(proto_cases)
        self._proto_cache[key] = z
        return z

    # ------------------------------------------------------------- ranking
    def _ontology_ranking(self, case: Case, candidate_disease_ids: Sequence[str]) -> List[str]:
        """Rank candidates by ontology-similarity (Resnik/BMA) to the query case --
        an alternative, much-higher-recall shortlist source for the retrieval
        reranker; see RareSightConfig.shortlist_source and CHANGELOG.md v7.1."""
        scored = [
            (d, self.onto.best_match_average(case.hpo_terms, self.onto.disease_to_hpo.get(d, set())))
            for d in candidate_disease_ids
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [d for d, _ in scored]

    def score(self, case: Case, candidate_disease_ids: Sequence[str]) -> torch.Tensor:
        """Raw Euclidean distance from the query case to every candidate disease's
        prototype embedding (lower = more similar). Split out from rank() so callers
        that need the actual numbers -- e.g. src/model/fusion.py -- don't have to
        re-derive them from a sorted list."""
        query_z = self._encode_cases([case])  # [1, dim]
        proto_z = self._disease_prototypes(candidate_disease_ids)  # [n_candidates, dim]
        return torch.cdist(query_z, proto_z, p=2).squeeze(0)  # [n_candidates]

    def rank(self, case: Case, candidate_disease_ids: Sequence[str]) -> List[str]:
        dists = self.score(case, candidate_disease_ids)
        order = torch.argsort(dists).tolist()
        ranked = [candidate_disease_ids[i] for i in order]

        if self.config.use_retrieval and self.text_index is not None:
            k = self.config.rerank_top_k
            source = self.config.shortlist_source
            if source == "graph":
                shortlist = ranked[:k]
            elif source == "ontology":
                shortlist = self._ontology_ranking(case, candidate_disease_ids)[:k]
            elif source == "union":
                graph_top = ranked[:k]
                onto_top = self._ontology_ranking(case, candidate_disease_ids)[:k]
                # [v10 FIX] Ontology candidates FIRST. rerank() falls back to the input
                # order on model-load failure, generation failure, or unparseable output,
                # so whatever leads this list is what gets reported in the worst case.
                # Graph-first buried the ontology candidates at ranks 11-18: measured
                # R@10=16.7% vs R@18=91.7% on the v9 pilot (unseen_test). Ontology-first
                # means a dead reranker degrades to the baseline, not to zero.
                shortlist = list(dict.fromkeys(onto_top + graph_top))  # dedupe, preserve order
            else:
                raise ValueError(f"Unknown shortlist_source '{source}'. Use 'graph', 'ontology', or 'union'.")

            reranked_shortlist = llm_rerank(
                case.hpo_terms,
                shortlist,
                self.onto,
                self.text_index,
                backend=self.config.llm_backend,
                model_name=self.config.llm_model_name,
            )
            # [v7.1, merged] shortlist may not be ranked[:k] anymore (ontology/union
            # modes), so "everything after the shortlist" must be computed by set
            # membership, not by re-slicing ranked at position k -- slicing here would
            # silently duplicate or drop candidates whenever shortlist_source != "graph".
            remainder = [d for d in ranked if d not in set(reranked_shortlist)]
            ranked = reranked_shortlist + remainder
        return ranked

    def evaluate(self, cases: List[Case], candidate_disease_ids: Sequence[str]) -> Dict:
        rankings, gold = [], []
        for c in cases:
            rankings.append(self.rank(c, candidate_disease_ids))
            gold.append(c.disease_id)
        return {"rankings": rankings, "gold": gold}
