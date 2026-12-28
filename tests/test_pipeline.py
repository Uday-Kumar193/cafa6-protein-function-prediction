"""Automated verification suite for the CAFA-6 Hybrid Multimodal + Homology Pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy import sparse

from src.go_graph import scipy_csr_to_torch_sparse
from src.knn import CosineKNNIndex, blend_nn_and_knn
from src.metrics import compute_weighted_fmax, evaluate_cafa6, propagate_true_path
from src.model import CAFA6MultimodalNet
from src.preprocess import build_normalized_adjacency, sanitize_sequence, topological_bottom_up


def test_sanitize_sequence():
    assert sanitize_sequence("acdefg123*xyz") == "ACDEFGXXXXXYZ"


def test_true_path_monotonicity_small_and_large_batches():
    terms = ["GO:0000003", "GO:0000002", "GO:0000001"]
    direct_parents = {"GO:0000003": {"GO:0000002"}, "GO:0000002": {"GO:0000001"}}
    topo = topological_bottom_up(terms, direct_parents)
    parent_idx = [[1], [2], []]

    raw_probs = np.array([[0.9, 0.3, 0.1], [0.2, 0.8, 0.4]], dtype=np.float32)
    prop = propagate_true_path(raw_probs, topo, parent_idx)
    assert np.allclose(prop[0], [0.9, 0.9, 0.9])
    assert np.allclose(prop[1], [0.2, 0.8, 0.8])

    # Also test transposed fast-path (>32 rows)
    big_probs = np.tile(raw_probs, (25, 1))
    big_prop = propagate_true_path(big_probs, topo, parent_idx)
    assert np.allclose(big_prop[0], [0.9, 0.9, 0.9])
    assert np.allclose(big_prop[1], [0.2, 0.8, 0.8])


def test_weighted_fmax_perfect_and_reference_equivalence():
    y_true = sparse.csr_matrix([[1, 0, 1], [0, 1, 1]], dtype=np.uint8)
    y_prob = np.array([[0.95, 0.05, 0.90], [0.02, 0.88, 0.92]], dtype=np.float32)
    ia = np.array([2.0, 1.5, 0.5], dtype=np.float32)

    res = compute_weighted_fmax(y_true, y_prob, ia)
    assert res["wfmax"] == 1.0
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0

    # Verify vectorized histogram wFmax matches naive brute-force formula to 1e-5
    rng = np.random.default_rng(42)
    y_rand = sparse.csr_matrix((rng.random((64, 30)) < 0.15).astype(np.uint8))
    p_rand = rng.random((64, 30), dtype=np.float32)
    ia_rand = rng.uniform(0.0, 5.0, size=30).astype(np.float32)
    ia_rand[0] = 0.0
    thresholds = np.linspace(0.02, 0.96, 48, dtype=np.float32)

    fast_res = compute_weighted_fmax(y_rand, p_rand, ia_rand, thresholds=thresholds)

    # Brute-force reference
    yd = y_rand.toarray()
    true_w = (yd * ia_rand[None, :]).sum(axis=1)
    vm = true_w > 0
    yd_v, p_v, tw_v = yd[vm], p_rand[vm], true_w[vm]
    best_f = -1.0
    for tau in thresholds:
        pb = p_v >= tau
        pw = pb.dot(ia_rand)
        hp = pw > 0
        if not hp.any():
            continue
        tpw = ((yd_v > 0) & pb).dot(ia_rand)
        pr = float((tpw[hp] / pw[hp]).mean())
        rc = float((tpw / tw_v).mean())
        f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        best_f = max(best_f, f1)

    assert abs(fast_res["wfmax"] - round(best_f, 5)) <= 1e-5


def test_multimodal_model_priors_and_backward():
    torch.manual_seed(0)
    batch_size = 8
    num_terms = 24
    num_taxa = 50
    seq_dim = 128

    edges = [(i, max(0, i - 1)) for i in range(1, num_terms)]
    adj_csr = build_normalized_adjacency(num_terms, edges)
    adj_t = scipy_csr_to_torch_sparse(adj_csr)

    node_feats = torch.randn(num_terms, 7)
    aspect_codes = torch.tensor([i % 3 for i in range(num_terms)], dtype=torch.long)

    model = CAFA6MultimodalNet(
        num_terms=num_terms,
        num_taxa=num_taxa,
        seq_embed_dim=seq_dim,
        hidden_dim=64,
        taxon_embed_dim=32,
        gnn_layers=2,
        num_attention_heads=4,
    )
    model.init_term_priors(np.full(num_terms, 0.05, dtype=np.float32))

    seq_emb = torch.randn(batch_size, seq_dim)
    tax_idx = torch.randint(0, num_taxa, (batch_size,))
    y_true = torch.randint(0, 2, (batch_size, num_terms)).float()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    criterion = torch.nn.BCEWithLogitsLoss()

    losses = []
    for _ in range(5):
        optimizer.zero_grad()
        logits = model(seq_emb, tax_idx, node_feats, adj_t, aspect_codes)
        assert logits.shape == (batch_size, num_terms)
        loss = criterion(logits, y_true)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Expected loss to decrease, got {losses}"


def test_knn_homology_hybrid_high_accuracy_transfer():
    rng = np.random.default_rng(7)
    ref_emb = rng.standard_normal((20, 64)).astype(np.float32)
    ref_y = sparse.csr_matrix((rng.random((20, 12)) < 0.25).astype(np.uint8))
    # Ensure row 0 has positive labels
    ref_y = ref_y.tolil()
    ref_y[0, [1, 4, 9]] = 1
    ref_y = ref_y.tocsr()

    index = CosineKNNIndex(ref_emb, ref_y)
    # Query is a known/near-identical sequence (row 0) + an unrelated orthogonal noise vector
    query_emb = np.vstack([ref_emb[0], rng.standard_normal((1, 64)).astype(np.float32)])
    knn_probs, max_sim = index.predict_batch(query_emb, k=5, sim_power=6.0)
    assert max_sim[0] > 0.999

    nn_probs = np.full((2, 12), 0.1, dtype=np.float32)
    fused = blend_nn_and_knn(nn_probs, knn_probs, max_sim, alpha=0.65, min_sim=0.50)
    ia = np.ones(12, dtype=np.float32)
    res_known = compute_weighted_fmax(ref_y[0], fused[0:1], ia)
    assert res_known["wfmax"] >= 0.99


def test_evaluate_cafa6_all_aspects():
    y_true = sparse.csr_matrix([[1, 0, 1, 0, 1, 0]], dtype=np.uint8)
    y_prob = np.array([[0.9, 0.1, 0.85, 0.05, 0.92, 0.02]], dtype=np.float32)
    ia = np.ones(6, dtype=np.float32)
    aspects = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)

    res = evaluate_cafa6(y_true, y_prob, ia, aspects)
    assert res["macro_wfmax"] == 1.0


if __name__ == "__main__":
    test_sanitize_sequence()
    test_true_path_monotonicity_small_and_large_batches()
    test_weighted_fmax_perfect_and_reference_equivalence()
    test_multimodal_model_priors_and_backward()
    test_knn_homology_hybrid_high_accuracy_transfer()
    test_evaluate_cafa6_all_aspects()
    print("ALL UNIT TESTS PASSED!")
