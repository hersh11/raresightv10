"""
Prototypical-network few-shot head (Snell et al., 2017 objective, applied
to the rare-disease setting per proposal Section 6.4 bullet 2).

A patient (Case) is encoded as a set of HPO term embeddings pooled into a
single vector by a small permutation-invariant encoder, then classified
by nearest class prototype (mean support embedding) under squared
Euclidean distance. Trained episodically (N-way K-shot) on the
training-split diseases only; the resulting distance function transfers
to disease identities never seen during training, which is the entire
point (RQ1).
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schema import Case
from .episodic import Episode, EpisodeSampler


class PatientEncoder(nn.Module):
    """Pools a variable-size set of phenotype-node embeddings (from the
    pretrained GNN) into a single patient vector via attention-weighted
    mean pooling, then refines with a 2-layer MLP."""

    def __init__(self, phenotype_dim: int, hidden_dim: int = 64, out_dim: int = 64):
        super().__init__()
        self.attn = nn.Linear(phenotype_dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(phenotype_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, term_embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        term_embeds: [batch, max_terms, phenotype_dim] (zero-padded)
        mask:        [batch, max_terms] boolean, True where a real term is present
        returns:     [batch, out_dim]

        [FIX v7] A case/prototype with ZERO valid terms (mask all-False for that
        row -- e.g. a disease with no curated HPO annotations at all; 2 of 557
        diseases in the real dataset hit this) previously produced
        softmax(all -inf) = NaN for that row, silently poisoning any downstream
        ranking/score aggregation that included it as a candidate. The baseline
        already guards this exact case (`if not q or not d: return 0.0` in
        HPOntology.best_match_average) -- this makes the learned encoder equally
        defensive: rows with no valid terms get a deterministic zero pooled
        vector instead of NaN.
        """
        has_any_valid = mask.any(dim=-1, keepdim=True)  # [batch, 1]
        safe_mask = mask | (~has_any_valid)
        attn_logits = self.attn(term_embeds).squeeze(-1)  # [batch, max_terms]
        attn_logits = attn_logits.masked_fill(~safe_mask, float("-inf"))
        attn_weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)  # [batch, max_terms, 1]
        attn_weights = attn_weights * has_any_valid.unsqueeze(-1)
        pooled = (term_embeds * attn_weights).sum(dim=1)  # [batch, phenotype_dim]
        return self.mlp(pooled)


def cases_to_padded_embeddings(
    cases: List[Case], phenotype_index: Dict[str, int], phenotype_embeds: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Look up each case's HPO terms in the pretrained phenotype embedding
    table and zero-pad to a batch tensor, with a boolean mask."""
    dim = phenotype_embeds.shape[1]
    max_terms = max((len(c.hpo_terms) for c in cases), default=1) or 1
    batch = torch.zeros(len(cases), max_terms, dim)
    mask = torch.zeros(len(cases), max_terms, dtype=torch.bool)
    for i, c in enumerate(cases):
        valid_idxs = [phenotype_index[t] for t in c.hpo_terms if t in phenotype_index]
        if not valid_idxs:
            continue
        vecs = phenotype_embeds[valid_idxs]
        batch[i, : len(valid_idxs)] = vecs
        mask[i, : len(valid_idxs)] = True
    return batch, mask


def episode_loss(
    encoder: PatientEncoder,
    episode: Episode,
    phenotype_index: Dict[str, int],
    phenotype_embeds: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Compute the prototypical-network cross-entropy loss and accuracy for one episode."""
    n_way, k_shot = len(episode.way_diseases), len(episode.support) // len(episode.way_diseases)

    supp_x, supp_mask = cases_to_padded_embeddings(episode.support, phenotype_index, phenotype_embeds)
    query_x, query_mask = cases_to_padded_embeddings(episode.query, phenotype_index, phenotype_embeds)

    supp_z = encoder(supp_x, supp_mask).view(n_way, k_shot, -1).mean(dim=1)  # [n_way, out_dim] prototypes
    query_z = encoder(query_x, query_mask)  # [n_query_total, out_dim]

    dists = torch.cdist(query_z, supp_z, p=2) ** 2  # [n_query_total, n_way]
    logits = -dists
    labels = torch.tensor(episode.query_labels, dtype=torch.long)
    loss = F.cross_entropy(logits, labels)
    acc = (logits.argmax(dim=-1) == labels).float().mean().item()
    return loss, acc


def train_prototypical(
    train_cases: List[Case],
    phenotype_index: Dict[str, int],
    phenotype_embeds: torch.Tensor,
    n_way: int = 5,
    k_shot: int = 2,
    n_query: int = 2,
    episodes: int = 200,
    lr: float = 1e-3,
    seed: int = 0,
    verbose: bool = True,
    require_full_support_query_pool: bool = True,
) -> PatientEncoder:
    """Meta-train the PatientEncoder episodically on train-split diseases only
    (Section 6.5, step 2). ``phenotype_embeds`` should come from the
    (frozen) pretrained GNN; only the encoder MLP/attention head is optimized."""
    torch.manual_seed(seed)
    sampler = EpisodeSampler(train_cases, n_way=n_way, k_shot=k_shot, n_query=n_query, seed=seed,
                              require_full_support_query_pool=require_full_support_query_pool)
    encoder = PatientEncoder(phenotype_dim=phenotype_embeds.shape[1])
    opt = torch.optim.Adam(encoder.parameters(), lr=lr)

    running_acc = []
    for step in range(episodes):
        episode = sampler.sample()
        opt.zero_grad()
        loss, acc = episode_loss(encoder, episode, phenotype_index, phenotype_embeds)
        loss.backward()
        opt.step()
        running_acc.append(acc)
        if verbose and (step % max(1, episodes // 5) == 0 or step == episodes - 1):
            recent = sum(running_acc[-20:]) / len(running_acc[-20:])
            print(f"  [fewshot train] episode {step:4d}  loss={loss.item():.4f}  acc(last20)={recent:.3f}")
    return encoder
