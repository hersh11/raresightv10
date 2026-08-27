"""
Build the heterogeneous phenotype-gene-disease knowledge graph described in
Section 6.4 (first bullet) of the RareSight proposal: nodes are HPO
phenotype terms, diseases, and genes; edges come from the HPO is_a
hierarchy, phenotype.hpoa disease-phenotype annotations, and
genes_to_disease.txt gene-disease associations (Orphanet/OMIM/GenCC/
ClinGen-sourced, as distributed by the official HPO release).

The graph is represented as a set of typed nodes plus (src, relation,
dst) integer-indexed triples, with a helper to export symmetric
per-relation sparse adjacency matrices for the GNN in gnn.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from ..ontology.hpo import HPOntology

RELATIONS = [
    "phenotype_isa_phenotype",
    "phenotype_has_subtype",
    "phenotype_of_disease",
    "disease_has_phenotype",
    "gene_causes_disease",
    "disease_caused_by_gene",
]
REL_INDEX = {r: i for i, r in enumerate(RELATIONS)}


@dataclass
class KnowledgeGraph:
    node_type: List[str] = field(default_factory=list)  # 'phenotype' | 'disease' | 'gene'
    node_name: List[str] = field(default_factory=list)
    node_id: List[str] = field(default_factory=list)  # original HPO:/OMIM:/gene symbol id
    index_of: Dict[Tuple[str, str], int] = field(default_factory=dict)  # (type, id) -> node index
    edges: List[Tuple[int, int, int]] = field(default_factory=list)  # (src, rel_id, dst)

    def _get_or_add(self, ntype: str, nid: str, name: str = "") -> int:
        key = (ntype, nid)
        if key in self.index_of:
            return self.index_of[key]
        idx = len(self.node_type)
        self.node_type.append(ntype)
        self.node_id.append(nid)
        self.node_name.append(name or nid)
        self.index_of[key] = idx
        return idx

    def add_edge(self, src: int, relation: str, dst: int) -> None:
        self.edges.append((src, REL_INDEX[relation], dst))

    def num_nodes(self) -> int:
        return len(self.node_type)

    def nodes_of_type(self, ntype: str) -> List[int]:
        return [i for i, t in enumerate(self.node_type) if t == ntype]

    def summary(self) -> str:
        from collections import Counter

        ntc = Counter(self.node_type)
        rc = Counter(RELATIONS[r] for _, r, _ in self.edges)
        lines = [f"KnowledgeGraph: {self.num_nodes()} nodes, {len(self.edges)} edges"]
        lines += [f"  nodes[{t}] = {c}" for t, c in ntc.items()]
        lines += [f"  edges[{r}] = {c}" for r, c in rc.items()]
        return "\n".join(lines)


def build_knowledge_graph(
    onto: HPOntology,
    genes_to_disease_path: str | Path | None = None,
    disease_subset: set | None = None,
) -> KnowledgeGraph:
    """
    Construct the heterogeneous KG from an already-loaded HPOntology
    (which must have had ``load_hpoa`` called on it) plus an optional
    genes_to_disease.txt file.

    If ``disease_subset`` is given, only diseases in that set (and their
    phenotypes/genes) are included — used to build a KG restricted to the
    training-split diseases only, so no unseen-test disease's edges leak
    into pretraining (Section 6.5: "No component is ever fine-tuned on
    unseen-test-split diseases; this constraint is enforced ...
    programmatically").
    """
    kg = KnowledgeGraph()

    # phenotype-phenotype is_a edges (child -> parent), both directions stored
    # as distinct relations so the GNN can learn asymmetric propagation.
    # FIX (debugging session): this comment was aspirational until now -- only
    # child->parent ("phenotype_isa_phenotype") was ever added, so hierarchy
    # info could only flow bottom-up through the 2-layer GNN, unlike the
    # ontology-similarity baseline's ancestors(), which uses the hierarchy in
    # both directions. "phenotype_has_subtype" (parent->child) now closes that gap.
    for child, parent in onto.dag.edges():
        c_idx = kg._get_or_add("phenotype", child, onto.name_of.get(child, child))
        p_idx = kg._get_or_add("phenotype", parent, onto.name_of.get(parent, parent))
        kg.add_edge(c_idx, "phenotype_isa_phenotype", p_idx)
        kg.add_edge(p_idx, "phenotype_has_subtype", c_idx)

    # phenotype-disease edges
    diseases_included = 0
    for disease_id, hpo_terms in onto.disease_to_hpo.items():
        if disease_subset is not None and disease_id not in disease_subset:
            continue
        d_idx = kg._get_or_add("disease", disease_id, onto.disease_name.get(disease_id, disease_id))
        diseases_included += 1
        for hpo_id in hpo_terms:
            if not onto.is_valid_term(hpo_id):
                continue
            p_idx = kg._get_or_add("phenotype", hpo_id, onto.name_of.get(hpo_id, hpo_id))
            kg.add_edge(p_idx, "phenotype_of_disease", d_idx)
            kg.add_edge(d_idx, "disease_has_phenotype", p_idx)

    # gene-disease edges (optional; requires genes_to_disease.txt)
    if genes_to_disease_path is not None:
        path = Path(genes_to_disease_path)
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            header = fh.readline().rstrip("\n").split("\t")
            idx_gene = header.index("gene_symbol") if "gene_symbol" in header else 1
            idx_disease = header.index("disease_id") if "disease_id" in header else 3
            for line in fh:
                cols = line.rstrip("\n").split("\t")
                if len(cols) <= max(idx_gene, idx_disease):
                    continue
                gene_symbol, disease_id = cols[idx_gene], cols[idx_disease]
                if ("disease", disease_id) not in kg.index_of:
                    continue  # keep gene edges scoped to diseases already in the KG
                g_idx = kg._get_or_add("gene", gene_symbol, gene_symbol)
                d_idx = kg.index_of[("disease", disease_id)]
                kg.add_edge(g_idx, "gene_causes_disease", d_idx)
                kg.add_edge(d_idx, "disease_caused_by_gene", g_idx)

    return kg
