"""Memory-Efficient Cosine k-NN Homology Label Transfer in Sequence Embedding Space.

Implements the DeepGOPlus / NetGO / ATGO+ hybrid homology-transfer paradigm:
blending calibrated Multimodal GNN-Attention predictions with similarity-weighted
label transfer from annotated reference proteins.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse


def l2_normalize_rows(mat: np.ndarray, chunk_size: int = 16384) -> np.ndarray:
    """Convert embeddings to contiguous float32 and L2-normalize rows in chunks."""
    n, d = mat.shape
    out = np.empty((n, d), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = np.asarray(mat[start:end], dtype=np.float32)
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        np.divide(block, np.maximum(norms, 1e-8), out=out[start:end])
    return out


def blend_nn_and_knn(
    nn_probs: np.ndarray,
    knn_probs: np.ndarray,
    max_sim: np.ndarray,
    alpha: float = 0.65,
    min_sim: float = 0.50,
    exact_match_sim: float = 0.995,
    exact_match_alpha: float = 0.96,
) -> np.ndarray:
    """Adaptively fuse neural network probabilities with k-NN homology probabilities.

    - Below `min_sim`: weight = 0.0 (100% Multimodal Neural Network).
    - Between `min_sim` and 1.0: smooth power-gated blend up to `alpha`.
    - Near-exact reference sequence match (`max_sim >= exact_match_sim`): boosts
      experimental annotation transfer up to `exact_match_alpha` while keeping
      neural network contribution for missing/novel annotations.
    """
    if alpha <= 0.0:
        return nn_probs

    span = max(1.0 - min_sim, 1e-6)
    gate = np.clip((max_sim - min_sim) / span, 0.0, 1.0) ** 1.5
    w = (alpha * gate).astype(np.float32)
    if exact_match_alpha > alpha:
        exact_mask = max_sim >= exact_match_sim
        if np.any(exact_mask):
            w = np.where(exact_mask, np.maximum(w, np.float32(exact_match_alpha)), w)

    w_col = w[:, None]
    return (1.0 - w_col) * nn_probs + w_col * knn_probs


class CosineKNNIndex:
    """Fast chunked Cosine k-NN label transfer backed by sparse CSR matrix multiplication."""

    def __init__(
        self,
        ref_embeddings: np.ndarray,
        y_ref_csr: sparse.csr_matrix,
        ref_metadata: Optional[pd.DataFrame] = None,
    ):
        if ref_embeddings.shape[0] != y_ref_csr.shape[0]:
            raise ValueError(
                f"Reference embeddings ({ref_embeddings.shape[0]}) and labels ({y_ref_csr.shape[0]}) row mismatch."
            )
        self.ref_norm = l2_normalize_rows(ref_embeddings)
        self.y_ref_csr = y_ref_csr.tocsr().astype(np.float32)
        self.ref_metadata = ref_metadata
        self.num_ref = self.ref_norm.shape[0]
        self.num_terms = self.y_ref_csr.shape[1]

    def predict_batch(
        self,
        query_embeddings: np.ndarray,
        k: int = 25,
        sim_power: float = 4.0,
        chunk_size: int = 512,
        temperature: float = 0.025,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (knn_probs [N, T], max_cosine_sim [N]) using temperature-scaled softmax homology attention."""
        n_q = query_embeddings.shape[0]
        k_eff = min(max(int(k), 1), self.num_ref)
        q_norm = l2_normalize_rows(query_embeddings)
        inv_temp = 1.0 / max(float(temperature), 1e-4)

        knn_probs = np.zeros((n_q, self.num_terms), dtype=np.float32)
        max_sims = np.zeros(n_q, dtype=np.float32)

        for start in range(0, n_q, chunk_size):
            end = min(start + chunk_size, n_q)
            bs = end - start
            sims = q_norm[start:end] @ self.ref_norm.T  # (bs, N_ref) float32 BLAS sgemm

            if k_eff < self.num_ref:
                top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
                top_sims = np.take_along_axis(sims, top_idx, axis=1)
            else:
                top_idx = np.broadcast_to(np.arange(self.num_ref), (bs, self.num_ref))
                top_sims = sims

            row_max = top_sims.max(axis=1, keepdims=True)
            max_sims[start:end] = row_max.ravel()
            valid_rows = row_max.ravel() > 0.0

            # Adaptive temperature: sharp transfer on exact Swiss-Prot sequence hits, smooth family pooling on novel homologs
            eff_inv_temp = np.where(row_max >= 0.999, 1000.0, inv_temp)
            scaled = (top_sims - row_max) * eff_inv_temp
            weights = np.exp(np.clip(scaled, -60.0, 0.0)).astype(np.float32)
            weights = np.where(top_sims > 0.0, weights, 0.0)
            w_sum = weights.sum(axis=1, keepdims=True)
            np.divide(weights, np.maximum(w_sum, 1e-12), out=weights)

            rows = np.repeat(np.arange(bs, dtype=np.int32), k_eff)
            cols = top_idx.ravel().astype(np.int32)
            vals = weights.ravel()
            w_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(bs, self.num_ref), dtype=np.float32)

            chunk_probs = (w_csr @ self.y_ref_csr).toarray()
            if not np.all(valid_rows):
                chunk_probs[~valid_rows] = 0.0
            knn_probs[start:end] = chunk_probs

        return knn_probs, max_sims

    def retrieve_top_neighbors(self, query_embedding: np.ndarray, top_n: int = 5) -> List[Dict[str, object]]:
        """Retrieve human-readable top-N nearest annotated reference proteins for live UI."""
        q = l2_normalize_rows(np.asarray(query_embedding, dtype=np.float32).reshape(1, -1))[0]
        sims = self.ref_norm @ q
        n_eff = min(max(int(top_n), 1), self.num_ref)
        top_idx = np.argpartition(sims, -n_eff)[-n_eff:]
        top_idx = top_idx[np.argsort(-sims[top_idx])]

        neighbors: List[Dict[str, object]] = []
        for idx in top_idx:
            idx_i = int(idx)
            sim_val = float(sims[idx_i])
            item: Dict[str, object] = {
                "RefIndex": idx_i,
                "CosineSimilarity": round(sim_val, 4),
                "SimilarityPct": f"{max(sim_val, 0.0) * 100.0:.2f}%",
            }
            if self.ref_metadata is not None and idx_i < len(self.ref_metadata):
                row = self.ref_metadata.iloc[idx_i]
                item["EntryID"] = str(row["EntryID"])
                item["TaxonID"] = int(row["TaxonID"])
                item["AnnotatedTerms"] = int(row["num_labels"])
            else:
                item["AnnotatedTerms"] = int(self.y_ref_csr[idx_i].nnz)
            neighbors.append(item)
        return neighbors
