"""Pure-PyTorch Sparse Residual GCN Encoder for the Gene Ontology (GO) DAG."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse


def scipy_csr_to_torch_sparse(mat: sparse.csr_matrix) -> torch.Tensor:
    """Convert a scipy CSR matrix into a coalesced PyTorch sparse COO tensor."""
    coo = mat.tocoo()
    indices = np.vstack((coo.row, coo.col)).astype(np.int64)
    values = coo.data.astype(np.float32)
    return torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=coo.shape,
        dtype=torch.float32,
    ).coalesce()


class SparseGCNLayer(nn.Module):
    """Single residual Graph Convolutional layer with LayerNorm and GELU."""

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            agg = torch.sparse.mm(norm_adj.float(), x.float())
        out = self.linear(agg.to(orig_dtype))
        return self.norm(x + self.dropout(F.gelu(out)))


class GOOntologyGNN(nn.Module):
    """Learns ontology-aware GO term embeddings and aspect-level summary queries."""

    def __init__(
        self,
        num_terms: int,
        node_feat_dim: int = 7,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.term_id_emb = nn.Embedding(num_terms, hidden_dim)
        nn.init.normal_(self.term_id_emb.weight, mean=0.0, std=0.02)
        self.feat_proj = nn.Linear(node_feat_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        self.layers = nn.ModuleList(
            [SparseGCNLayer(hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_features: torch.Tensor,
        norm_adj: torch.Tensor,
        aspect_codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_terms = node_features.size(0)
        term_ids = torch.arange(num_terms, device=node_features.device)
        h = self.input_norm(self.term_id_emb(term_ids) + self.feat_proj(node_features))

        for layer in self.layers:
            h = layer(h, norm_adj)

        term_embeddings = self.out_norm(h)

        aspect_tokens = []
        for a in range(3):
            mask = (aspect_codes == a).float().unsqueeze(-1)
            denom = mask.sum(dim=0).clamp(min=1.0)
            aspect_tokens.append((term_embeddings * mask).sum(dim=0) / denom)
        aspect_summary = torch.stack(aspect_tokens, dim=0)
        return term_embeddings, aspect_summary
