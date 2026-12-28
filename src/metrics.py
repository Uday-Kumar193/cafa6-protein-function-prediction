"""CAFA-6 Official Evaluation Metrics (IA-Weighted Fmax) & Fast Vectorized True-Path Propagation."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import sparse


def propagate_true_path(
    probs: np.ndarray,
    topo_bottom_up: Sequence[int],
    parent_index_list: Sequence[Sequence[int]],
) -> np.ndarray:
    """Enforce GO hierarchy consistency: score(parent) = max(score(parent), score(child)).

    Operates on row-contiguous transposed view (num_terms, num_samples) to eliminate
    column-stride CPU cache misses (~100x faster on 6,500 GO classes).
    """
    if probs.ndim != 2 or probs.shape[0] == 0:
        return probs.copy()

    if probs.shape[0] <= 32:
        out = probs.copy()
        for child_idx in topo_bottom_up:
            parents = parent_index_list[child_idx]
            if not parents:
                continue
            child_col = out[:, child_idx]
            for p_idx in parents:
                np.maximum(out[:, p_idx], child_col, out=out[:, p_idx])
        return out

    out_t = np.ascontiguousarray(probs.T)
    for child_idx in topo_bottom_up:
        parents = parent_index_list[child_idx]
        if not parents:
            continue
        child_row = out_t[child_idx]
        for p_idx in parents:
            np.maximum(out_t[p_idx], child_row, out=out_t[p_idx])
    return np.ascontiguousarray(out_t.T)


def compute_weighted_fmax(
    y_true: sparse.csr_matrix | np.ndarray,
    y_prob: np.ndarray,
    ia_weights: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute CAFA IA-weighted Fmax across a grid of probability thresholds in one vectorized pass."""
    if thresholds is None:
        thresholds = np.linspace(0.02, 0.96, 48, dtype=np.float32)
    else:
        thresholds = np.asarray(thresholds, dtype=np.float32)

    ia_w = np.asarray(ia_weights, dtype=np.float64)

    if sparse.issparse(y_true):
        y_true_csr = y_true.tocsr()
        true_w_per_prot = np.asarray(y_true_csr.dot(ia_w)).ravel()
    else:
        y_true_csr = sparse.csr_matrix(y_true > 0)
        true_w_per_prot = np.asarray(y_true_csr.dot(ia_w)).ravel()

    valid_mask = true_w_per_prot > 0.0
    n_valid = int(valid_mask.sum())
    if n_valid == 0:
        return {"wfmax": 0.0, "precision": 0.0, "recall": 0.0, "best_threshold": 0.5}

    y_prob_v = np.asarray(y_prob[valid_mask], dtype=np.float32)
    true_w_v = true_w_per_prot[valid_mask]
    y_true_v = y_true_csr[valid_mask]

    n_thresh = len(thresholds)

    # 1. Pre-extract sparse ground-truth positives once -> O(nnz) instead of 48 x dense multiply
    coo = y_true_v.tocoo()
    pos_rows = coo.row.astype(np.int64)
    pos_probs = y_prob_v[pos_rows, coo.col]
    pos_ia = ia_w[coo.col]

    pos_Mask = pos_ia > 0.0
    pos_rows = pos_rows[pos_Mask]
    pos_probs = pos_probs[pos_Mask]
    pos_ia = pos_ia[pos_Mask]

    # 2. Compute predicted IA weight per protein across all thresholds in chunks via histogram cumsum
    nz_ia_cols = np.where(ia_w > 0.0)[0]
    ia_nz = ia_w[nz_ia_cols]
    pred_w_all = np.zeros((n_valid, n_thresh), dtype=np.float64)

    if len(nz_ia_cols) > 0:
        is_uniform = n_thresh > 1 and np.allclose(np.diff(thresholds), thresholds[1] - thresholds[0], atol=1e-6)
        t0 = float(thresholds[0])
        inv_step = (1.0 / float(thresholds[1] - thresholds[0])) if is_uniform else 0.0

        chunk_size = 2048
        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            bs = end - start
            p_chunk = y_prob_v[start:end][:, nz_ia_cols]

            if is_uniform:
                # Add tiny epsilon for float32 boundary consistency with (p_chunk >= tau)
                bins = np.floor((p_chunk - t0 + 1e-7) * inv_step).astype(np.int32)
                np.clip(bins, -1, n_thresh - 1, out=bins)
                # Correct exact boundary comparisons around thresholds
                valid_b = bins >= 0
                if valid_b.any():
                    vr, vc = np.where(valid_b)
                    vb = bins[vr, vc]
                    # Verify against exact float32 threshold comparison
                    too_high = p_chunk[vr, vc] < thresholds[vb]
                    if too_high.any():
                        vb[too_high] -= 1
                    next_ok = (vb + 1 < n_thresh) & (p_chunk[vr, vc] >= thresholds[np.minimum(vb + 1, n_thresh - 1)])
                    if next_ok.any():
                        vb[next_ok] += 1
                    keep = vb >= 0
                    vr, vc, vb = vr[keep], vc[keep], vb[keep]
                else:
                    vr = vc = vb = np.empty(0, dtype=np.int32)
            else:
                bins = np.searchsorted(thresholds, p_chunk, side="right").astype(np.int32) - 1
                vr, vc = np.where(bins >= 0)
                vb = bins[vr, vc]

            if len(vr) > 0:
                flat_idx = vr * n_thresh + vb
                hist = np.bincount(flat_idx, weights=ia_nz[vc], minlength=bs * n_thresh).reshape(bs, n_thresh)
                pred_w_all[start:end] = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1]

    best_f, best_p, best_r, best_tau = -1.0, 0.0, 0.0, 0.5
    for k, tau in enumerate(thresholds):
        pred_w = pred_w_all[:, k]
        has_pred = pred_w > 0.0
        if not has_pred.any():
            continue

        hit = pos_probs >= tau
        if hit.any():
            tp_w = np.bincount(pos_rows[hit], weights=pos_ia[hit], minlength=n_valid)
        else:
            tp_w = np.zeros(n_valid, dtype=np.float64)

        prec = float((tp_w[has_pred] / pred_w[has_pred]).mean())
        rec = float((tp_w / true_w_v).mean())
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

        if f1 > best_f:
            best_f, best_p, best_r, best_tau = f1, prec, rec, float(tau)

    return {
        "wfmax": round(best_f, 5),
        "precision": round(best_p, 5),
        "recall": round(best_r, 5),
        "best_threshold": round(best_tau, 4),
    }


def evaluate_cafa6(
    y_true: sparse.csr_matrix | np.ndarray,
    y_prob: np.ndarray,
    ia_weights: np.ndarray,
    aspect_codes: np.ndarray,
) -> Dict[str, Dict[str, float] | float]:
    """Evaluate CAFA-6 wFmax separately on P (BPO), F (MFO), C (CCO) and macro average."""
    results: Dict[str, Dict[str, float] | float] = {}
    aspect_names = {0: "P", 1: "F", 2: "C"}
    scores = []

    for code, name in aspect_names.items():
        cols = np.where(aspect_codes == code)[0]
        if len(cols) == 0:
            results[name] = {"wfmax": 0.0, "precision": 0.0, "recall": 0.0, "best_threshold": 0.5}
            continue
        res = compute_weighted_fmax(y_true[:, cols], y_prob[:, cols], ia_weights[cols])
        results[name] = res
        scores.append(res["wfmax"])

    results["macro_wfmax"] = round(float(np.mean(scores)) if scores else 0.0, 5)
    return results
