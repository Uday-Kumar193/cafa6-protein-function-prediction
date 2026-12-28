"""CAFA-6 Multimodal Architecture: ESM-2 + GNN + Taxonomy + Cross-Attention Fusion."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.go_graph import GOOntologyGNN


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CrossAttentionFusion(nn.Module):
    """Multi-head Cross-Attention fusing sequence, taxonomy, and ontology context tokens."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.2):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, query_tokens: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.cross_attn(query=query_tokens, key=kv_tokens, value=kv_tokens)
        x = self.norm1(query_tokens + attn_out)
        return self.norm2(x + self.ffn(x))


class CAFA6MultimodalNet(nn.Module):
    """End-to-end ESM-2 + GNN + Taxonomy + Cross-Attention Multi-Label Predictor."""

    def __init__(
        self,
        num_terms: int,
        num_taxa: int,
        seq_embed_dim: int = 1280,
        hidden_dim: int = 512,
        taxon_embed_dim: int = 128,
        taxon_dropout: float = 0.15,
        gnn_layers: int = 2,
        gnn_dropout: float = 0.2,
        num_attention_heads: int = 8,
        mlp_dropout: float = 0.3,
        go_node_feat_dim: int = 7,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.taxon_dropout = taxon_dropout

        self.seq_proj = nn.Sequential(
            nn.Linear(seq_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
        )
        self.seq_res1 = ResidualBlock(hidden_dim, dropout=mlp_dropout)
        self.seq_res2 = ResidualBlock(hidden_dim, dropout=mlp_dropout)

        self.taxon_emb = nn.Embedding(num_taxa, taxon_embed_dim, padding_idx=0)
        self.taxon_proj = nn.Sequential(
            nn.Linear(taxon_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(mlp_dropout * 0.5),
        )

        self.go_gnn = GOOntologyGNN(
            num_terms=num_terms,
            node_feat_dim=go_node_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=gnn_layers,
            dropout=gnn_dropout,
        )

        self.fusion = CrossAttentionFusion(
            dim=hidden_dim,
            num_heads=num_attention_heads,
            dropout=mlp_dropout * 0.5,
        )
        self.fused_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
        )

        self.direct_head = nn.Linear(hidden_dim, num_terms)
        self.proto_scale = nn.Parameter(torch.tensor(1.0 / (hidden_dim ** 0.5)))
        self.proto_bias = nn.Parameter(torch.zeros(num_terms))

    @torch.no_grad()
    def init_term_priors(self, term_probs: np.ndarray) -> None:
        """Initialize classifier biases to empirical GO term log-odds for calibrated probabilities."""
        p = np.clip(np.asarray(term_probs, dtype=np.float32), 1e-5, 1.0 - 1e-5)
        log_odds = np.log(p / (1.0 - p))
        half_bias = torch.from_numpy(0.5 * log_odds).to(self.proto_bias.device)
        self.direct_head.bias.copy_(half_bias)
        self.proto_bias.copy_(half_bias)

    def forward(
        self,
        seq_emb: torch.Tensor,
        taxon_idx: torch.Tensor,
        go_node_features: torch.Tensor,
        go_norm_adj: torch.Tensor,
        aspect_codes: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = seq_emb.size(0)
        s = self.seq_res2(self.seq_res1(self.seq_proj(seq_emb)))

        if self.training and self.taxon_dropout > 0.0:
            drop_mask = torch.rand_like(taxon_idx.float()) < self.taxon_dropout
            taxon_idx = torch.where(drop_mask, torch.zeros_like(taxon_idx), taxon_idx)
        t = self.taxon_proj(self.taxon_emb(taxon_idx))

        go_term_embs, aspect_summary = self.go_gnn(go_node_features, go_norm_adj, aspect_codes)
        onto_tokens = aspect_summary.unsqueeze(0).expand(batch_size, -1, -1)

        q_tokens = torch.stack([s, t], dim=1)
        kv_tokens = torch.cat([q_tokens, onto_tokens], dim=1)
        fused_tokens = self.fusion(q_tokens, kv_tokens)
        fused = self.fused_proj(fused_tokens.reshape(batch_size, -1))

        proto_logits = torch.matmul(fused, go_term_embs.T) * self.proto_scale + self.proto_bias
        direct_logits = self.direct_head(fused)
        return proto_logits + direct_logits
