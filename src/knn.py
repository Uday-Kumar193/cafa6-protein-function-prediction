"""Memory-Efficient Cosine k-NN Homology Label Transfer in Sequence Embedding Space.

Supports both full float32 embeddings and ultra-low-RAM int8-quantized shards (~105 MB
for 82,404 x 1,280 reference proteins) so Streamlit Community Cloud (1 GB RAM) runs smoothly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse


def l2_normalize_rows(mat: np.ndarray, chunk_size: int = 16384) -> np.ndarray:
    """Convert embeddings to contiguous float32 and L2-normalize rows in chunks."""
    n, d = mat.shape
    out = np.empty((n, d), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = np.array(mat[start:end], dtype=np.float32, copy=True)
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
    """Adaptively fuse neural network probabilities with k-NN homology probabilities."""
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
    """Fast chunked Cosine k-NN label transfer backed by float32 or int8-quantized storage."""

    def __init__(
        self,
        ref_embeddings: Optional[np.ndarray],
        y_ref_csr: sparse.csr_matrix,
        ref_metadata: Optional[pd.DataFrame] = None,
        *,
        ref_q_int8: Optional[np.ndarray] = None,
        ref_scales: Optional[np.ndarray] = None,
    ):
        self.y_ref_csr = y_ref_csr.tocsr()
        self.ref_metadata = ref_metadata
        self.num_terms = self.y_ref_csr.shape[1]

        if ref_q_int8 is not None and ref_scales is not None:
            if ref_q_int8.shape[0] != self.y_ref_csr.shape[0]:
                raise ValueError("Quantized reference embeddings and labels row mismatch.")
            self.ref_norm: Optional[np.ndarray] = None
            self.ref_q_int8: Optional[np.ndarray] = ref_q_int8
            self.ref_scales: Optional[np.ndarray] = np.asarray(ref_scales, dtype=np.float32)
            self.num_ref = int(ref_q_int8.shape[0])
        elif ref_embeddings is not None:
            if ref_embeddings.shape[0] != self.y_ref_csr.shape[0]:
                raise ValueError(
                    f"Reference embeddings ({ref_embeddings.shape[0]}) and labels ({self.y_ref_csr.shape[0]}) row mismatch."
                )
            self.ref_norm = l2_normalize_rows(ref_embeddings)
            self.ref_q_int8 = None
            self.ref_scales = None
            self.num_ref = int(self.ref_norm.shape[0])
        else:
            raise ValueError("Provide either ref_embeddings or (ref_q_int8, ref_scales).")

    @classmethod
    def from_quantized_shards(
        cls,
        shard_paths: Sequence[Path],
        y_ref_csr: sparse.csr_matrix,
        ref_metadata: Optional[pd.DataFrame] = None,
    ) -> "CosineKNNIndex":
        """Load int8-quantized L2-normalized reference shards (~105 MB RAM total for 82,404 proteins)."""
        q_parts: List[np.ndarray] = []
        s_parts: List[np.ndarray] = []
        for p in shard_paths:
            with np.load(p) as data:
                q_parts.append(data["q"])
                s_parts.append(data["s"].astype(np.float32))
        q_all = np.concatenate(q_parts, axis=0)
        s_all = np.concatenate(s_parts, axis=0)
        n_ref = min(len(q_all), y_ref_csr.shape[0])
        meta = ref_metadata.iloc[:n_ref] if ref_metadata is not None else None
        return cls(None, y_ref_csr[:n_ref], ref_metadata=meta, ref_q_int8=q_all[:n_ref], ref_scales=s_all[:n_ref])

    def _compute_similarities(self, q_norm_batch: np.ndarray, ref_block_size: int = 16384) -> np.ndarray:
        """Compute cosine similarity (bs, num_ref) against float32 or int8 reference bank."""
        if self.ref_norm is not None:
            return q_norm_batch @ self.ref_norm.T

        assert self.ref_q_int8 is not None and self.ref_scales is not None
        bs = q_norm_batch.shape[0]
        sims = np.empty((bs, self.num_ref), dtype=np.float32)
        for r0 in range(0, self.num_ref, ref_block_size):
            r1 = min(r0 + ref_block_size, self.num_ref)
            q_blk = self.ref_q_int8[r0:r1].astype(np.float32)
            raw_dot = q_norm_batch @ q_blk.T
            raw_dot *= self.ref_scales[None, r0:r1]
            sims[:, r0:r1] = raw_dot
        return sims

    def predict_batch(
        self,
        query_embeddings: np.ndarray,
        k: int = 25,
        sim_power: float = 4.0,
        chunk_size: int = 512,
        temperature: float = 0.025,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (knn_probs [N, T], max_cosine_sim [N]) using adaptive temperature-softmax attention."""
        n_q = query_embeddings.shape[0]
        k_eff = min(max(int(k), 1), self.num_ref)
        q_norm = l2_normalize_rows(query_embeddings)
        inv_temp = 1.0 / max(float(temperature), 1e-4)

        knn_probs = np.zeros((n_q, self.num_terms), dtype=np.float32)
        max_sims = np.zeros(n_q, dtype=np.float32)

        for start in range(0, n_q, chunk_size):
            end = min(start + chunk_size, n_q)
            bs = end - start
            sims = self._compute_similarities(q_norm[start:end])

            if k_eff < self.num_ref:
                top_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
                top_sims = np.take_along_axis(sims, top_idx, axis=1)
            else:
                top_idx = np.broadcast_to(np.arange(self.num_ref), (bs, self.num_ref))
                top_sims = sims

            row_max = top_sims.max(axis=1, keepdims=True)
            max_sims[start:end] = row_max.ravel()
            valid_rows = row_max.ravel() > 0.0

            # Adaptive temperature: sharp transfer on exact Swiss-Prot hits (>=0.996 allowing int8 quantization tolerance)
            eff_inv_temp = np.where(row_max >= 0.996, 1000.0, inv_temp)
            scaled = (top_sims - row_max) * eff_inv_temp
            weights = np.exp(np.clip(scaled, -60.0, 0.0)).astype(np.float32)
            weights = np.where(top_sims > 0.0, weights, 0.0)
            w_sum = weights.sum(axis=1, keepdims=True)
            np.divide(weights, np.maximum(w_sum, 1e-12), out=weights)

            rows = np.repeat(np.arange(bs, dtype=np.int32), k_eff)
            cols = top_idx.ravel().astype(np.int32)
            vals = weights.ravel()
            w_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(bs, self.num_ref), dtype=np.float32)

            chunk_probs = (w_csr @ self.y_ref_csr).toarray().astype(np.float32, copy=False)
            if not np.all(valid_rows):
                chunk_probs[~valid_rows] = 0.0
            knn_probs[start:end] = chunk_probs

        return knn_probs, max_sims

    def retrieve_top_neighbors(self, query_embedding: np.ndarray, top_n: int = 5) -> List[Dict[str, object]]:
        """Retrieve human-readable top-N nearest annotated reference proteins for live UI."""
        q = l2_normalize_rows(np.asarray(query_embedding, dtype=np.float32).reshape(1, -1))
        sims = self._compute_similarities(q)[0]
        n_eff = min(max(int(top_n), 1), self.num_ref)
        top_idx = np.argpartition(sims, -n_eff)[-n_eff:]
        top_idx = top_idx[np.argsort(-sims[top_idx])]

        neighbors: List[Dict[str, object]] = []
        for idx in top_idx:
            idx_i = int(idx)
            sim_val = min(float(sims[idx_i]), 1.0)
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
