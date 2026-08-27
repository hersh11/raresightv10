"""
Heterogeneous graph neural network for phenotype/gene/disease node
embeddings (Section 6.4, bullet 1: "A heterogeneous graph with phenotype
(HPO), gene, and disease nodes ... A graph neural network learns node
embeddings so that phenotypically similar diseases sit close together in
the embedding space, following the general approach validated by
SHEPHERD").

Implemented as a small relational graph convolution (R-GCN-style) stack in
plain PyTorch + torch.sparse, so it has no PyTorch Geometric / CUDA
build-toolchain dependency and is easy to run anywhere (CPU is fine at
RareBench/GraphRareBench scale; swap to a PyG ``RGCNConv`` stack if you
want to scale to RareArena's full ~50k-patient graph on a GPU — the KG
object in build_kg.py already gives you (src, relation, dst) triples in
the layout PyG's ``HeteroData`` expects).

Pretraining objective: self-supervised link prediction (Section 6.5, step
1) — predict held-out (src, relation, dst) edges from the KG using a
dot-product decoder against sampled negatives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .build_kg import KnowledgeGraph, RELATIONS, REL_INDEX

# FIX (debugging session): the type of node each relation's dst side actually points
# at. Used to keep negative sampling type-constrained -- see pretrain_link_prediction.
DST_TYPE_OF_RELATION = {
    "phenotype_isa_phenotype": "phenotype",
    "phenotype_has_subtype": "phenotype",
    "phenotype_of_disease": "disease",
    "disease_has_phenotype": "phenotype",
    "gene_causes_disease": "disease",
    "disease_caused_by_gene": "gene",
}


def _build_relation_adj(kg: KnowledgeGraph, relation: str, device: str = "cpu") -> torch.Tensor:
    """Row-mean-normalized sparse adjacency for one relation: A[dst, src] so that
    (A @ X) aggregates each destination node's incoming neighbors' features."""
    from .build_kg import REL_INDEX

    rel_id = REL_INDEX[relation]
    pairs = [(d, s) for s, r, d in kg.edges if r == rel_id]
    n = kg.num_nodes()
    if not pairs:
        return torch.sparse_coo_tensor(size=(n, n), device=device)
    rows = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    cols = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    # mean-normalize per destination row
    counts = torch.zeros(n)
    counts.scatter_add_(0, rows, torch.ones(len(rows)))
    counts = counts.clamp(min=1.0)
    vals = 1.0 / counts[rows]
    idx = torch.stack([rows, cols])
    with torch.sparse.check_sparse_tensor_invariants(False):
        return torch.sparse_coo_tensor(idx, vals, size=(n, n), device=device).coalesce()


class RGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, relations: List[str]):
        super().__init__()
        self.relations = relations
        self.rel_lin = nn.ModuleDict({r: nn.Linear(in_dim, out_dim, bias=False) for r in relations})
        self.self_lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adjs: dict) -> torch.Tensor:
        out = self.self_lin(x)
        for r in self.relations:
            adj = adjs[r]
            if adj._nnz() == 0:
                continue
            neigh = torch.sparse.mm(adj, x)
            out = out + self.rel_lin[r](neigh)
        return out


class RareSightGNN(nn.Module):
    """Two-layer R-GCN producing a d-dim embedding per KG node."""

    def __init__(self, num_nodes: int, dim: int = 64, relations: List[str] = None):
        super().__init__()
        relations = relations or RELATIONS
        self.embed = nn.Embedding(num_nodes, dim)
        nn.init.xavier_uniform_(self.embed.weight)
        self.layer1 = RGCNLayer(dim, dim, relations)
        self.layer2 = RGCNLayer(dim, dim, relations)

    def forward(self, adjs: dict) -> torch.Tensor:
        x = self.embed.weight
        x = F.relu(self.layer1(x, adjs))
        x = self.layer2(x, adjs)
        return F.normalize(x, dim=-1)


@dataclass
class PretrainResult:
    embeddings: torch.Tensor  # [num_nodes, dim]
    losses: List[float]


def pretrain_link_prediction(
    kg: KnowledgeGraph,
    dim: int = 64,
    epochs: int = 20,
    lr: float = 1e-2,
    neg_ratio: int = 1,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = True,
) -> PretrainResult:
    """
    Self-supervised link-prediction pretraining (Section 6.5, step 1):
    for each positive (src, relation, dst) triple, score src/dst with a
    dot product on the relation-specific GNN output and push it above a
    randomly corrupted negative with a margin-based BCE loss.
    """
    torch.manual_seed(seed)
    adjs = {r: _build_relation_adj(kg, r, device=device) for r in RELATIONS}
    model = RareSightGNN(kg.num_nodes(), dim=dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    pos_edges = torch.tensor([(s, d) for s, _, d in kg.edges], dtype=torch.long, device=device)
    n_nodes = kg.num_nodes()

    # FIX (debugging session): negatives used to be drawn uniformly from ALL n_nodes
    # nodes regardless of type. On real HPO data, phenotype/disease/gene nodes are
    # ~59%/27%/13% of the graph, so 40-87% of "negative" edges (depending on relation)
    # were already wrong just by node type -- the model could cut loss a long way by
    # learning to separate node *types* without ever learning which specific disease a
    # phenotype pattern points to, which is exactly the signal R@1-over-400+-diseases
    # needs. Negatives are now drawn only from nodes of the type each relation's dst
    # side actually points at, grouped once here (static across epochs) and resampled
    # within-group every epoch.
    nodes_by_type = {
        t: torch.tensor(kg.nodes_of_type(t), dtype=torch.long, device=device)
        for t in ("phenotype", "disease", "gene")
    }
    edge_dst_type = [DST_TYPE_OF_RELATION[RELATIONS[r]] for _, r, _ in kg.edges]
    type_edge_idx = {
        t: torch.tensor([i for i, et in enumerate(edge_dst_type) if et == t], dtype=torch.long, device=device)
        for t in nodes_by_type
    }

    losses = []
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        z = model(adjs)
        src, dst = pos_edges[:, 0], pos_edges[:, 1]
        pos_score = (z[src] * z[dst]).sum(-1)

        neg_src_parts, neg_dst_parts = [], []
        for t, idx in type_edge_idx.items():
            if len(idx) == 0:
                continue
            pool = nodes_by_type[t]
            reps = len(idx) * neg_ratio
            neg_dst_parts.append(pool[torch.randint(0, len(pool), (reps,), device=device)])
            neg_src_parts.append(src[idx].repeat_interleave(neg_ratio))
        neg_dst = torch.cat(neg_dst_parts)
        neg_src = torch.cat(neg_src_parts)
        neg_score = (z[neg_src] * z[neg_dst]).sum(-1)

        labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
        scores = torch.cat([pos_score, neg_score])
        loss = F.binary_cross_entropy_with_logits(scores, labels)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if verbose and (epoch % max(1, epochs // 5) == 0 or epoch == epochs - 1):
            print(f"  [gnn pretrain] epoch {epoch:3d}  loss={loss.item():.4f}")

    with torch.no_grad():
        final_z = model(adjs).detach()
    return PretrainResult(embeddings=final_z, losses=losses)
