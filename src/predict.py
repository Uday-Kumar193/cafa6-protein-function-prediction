"""Fold-Ensemble + Cosine k-NN Hybrid Inference & CAFA-6 Submission Generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import sparse
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, *args, **kwargs):
        return it

from src.go_graph import scipy_csr_to_torch_sparse
from src.knn import CosineKNNIndex, blend_nn_and_knn
from src.metrics import propagate_true_path
from src.model import CAFA6MultimodalNet


def load_fold_models_with_meta(
    ckpt_paths: List[Path],
    num_terms: int,
    num_taxa: int,
    seq_embed_dim: int,
    go_node_feat_dim: int,
    model_cfg: dict,
    device: torch.device,
) -> Tuple[List[CAFA6MultimodalNet], float, str]:
    models: List[CAFA6MultimodalNet] = []
    alphas: List[float] = []
    encoder_type = "esm2"

    for p in ckpt_paths:
        ckpt = torch.load(p, map_location=device)
        m = CAFA6MultimodalNet(
            num_terms=num_terms,
            num_taxa=num_taxa,
            seq_embed_dim=seq_embed_dim,
            hidden_dim=int(model_cfg["hidden_dim"]),
            taxon_embed_dim=int(model_cfg["taxon_embed_dim"]),
            taxon_dropout=0.0,
            gnn_layers=int(model_cfg["gnn_layers"]),
            gnn_dropout=float(model_cfg["gnn_dropout"]),
            num_attention_heads=int(model_cfg["num_attention_heads"]),
            mlp_dropout=float(model_cfg["mlp_dropout"]),
            go_node_feat_dim=go_node_feat_dim,
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models.append(m)
        if "knn_alpha" in ckpt:
            alphas.append(float(ckpt["knn_alpha"]))
        if "encoder" in ckpt:
            encoder_type = str(ckpt["encoder"])

    mean_alpha = float(np.mean(alphas)) if alphas else 0.65
    return models, mean_alpha, encoder_type


def load_fold_models(
    ckpt_paths: List[Path],
    num_terms: int,
    num_taxa: int,
    seq_embed_dim: int,
    go_node_feat_dim: int,
    model_cfg: dict,
    device: torch.device,
) -> List[CAFA6MultimodalNet]:
    models, _, _ = load_fold_models_with_meta(
        ckpt_paths, num_terms, num_taxa, seq_embed_dim, go_node_feat_dim, model_cfg, device
    )
    return models


@torch.inference_mode()
def run_inference(cfg: dict, limit: int | None = None, out_file: str | None = None) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc_dir = Path(cfg["paths"]["processed_dir"])
    emb_dir = Path(cfg["paths"]["embeddings_dir"])
    emb_path = emb_dir / "test_embeddings.npy"
    train_emb_path = emb_dir / "train_embeddings.npy"
    models_dir = Path(cfg["paths"]["models_dir"])
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    ckpt_paths = sorted(models_dir.glob("fold_*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No fold checkpoints found in {models_dir}. Run src/train.py first.")
    if not emb_path.exists():
        raise FileNotFoundError(f"Missing {emb_path}. Run `python -m src.extract_esm2 --split test` first.")

    test_emb = np.load(emb_path, mmap_mode="r")
    test_meta = pd.read_csv(proc_dir / "test_metadata.csv")
    test_taxon_idx = np.load(proc_dir / "test_taxon_idx.npy")
    go_adj_csr = sparse.load_npz(proc_dir / "go_adj.npz")
    go_node_features_np = np.load(proc_dir / "go_node_features.npy")
    aspect_codes_np = np.load(proc_dir / "aspect_codes.npy")
    ia_weights = np.load(proc_dir / "ia_weights.npy")
    vocab_payload = json.loads((proc_dir / "vocabs_and_graph.json").read_text())

    terms = vocab_payload["terms"]
    n_test = min(len(test_meta), len(test_emb))
    if limit is not None:
        n_test = min(limit, n_test)

    go_node_features = torch.from_numpy(go_node_features_np).to(device)
    go_norm_adj = scipy_csr_to_torch_sparse(go_adj_csr).to(device)
    aspect_codes = torch.from_numpy(aspect_codes_np).to(device)

    models, ckpt_alpha, _ = load_fold_models_with_meta(
        ckpt_paths=ckpt_paths,
        num_terms=len(terms),
        num_taxa=int(vocab_payload["num_taxa_with_unk"]),
        seq_embed_dim=test_emb.shape[1],
        go_node_feat_dim=go_node_features_np.shape[1],
        model_cfg=cfg["model"],
        device=device,
    )

    inf_cfg = cfg["inference"]
    knn_index = None
    knn_alpha = float(ckpt_alpha if ckpt_alpha > 0.0 else inf_cfg.get("knn_default_alpha", 0.65))
    if inf_cfg.get("use_knn_fusion", True) and train_emb_path.exists() and (proc_dir / "y_train.npz").exists():
        train_emb = np.load(train_emb_path, mmap_mode="r")
        y_train_csr = sparse.load_npz(proc_dir / "y_train.npz")
        n_ref = min(len(train_emb), y_train_csr.shape[0])
        if train_emb.shape[1] == test_emb.shape[1] and n_ref > 0:
            print(f"Building Cosine k-NN Homology Index over {n_ref:,} annotated training proteins...")
            knn_index = CosineKNNIndex(np.asarray(train_emb[:n_ref]), y_train_csr[:n_ref])

    print(f"Loaded {len(models)} fold checkpoint(s) on {device} for {n_test:,} test proteins.")

    batch_size = int(inf_cfg.get("batch_size", 512))
    threshold = float(inf_cfg.get("score_threshold", 0.05))
    max_per_prot = int(inf_cfg.get("max_terms_per_protein", 1500))
    enforce_tp = bool(inf_cfg.get("enforce_true_path", True))
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"
    knn_k = int(inf_cfg.get("knn_k", 25))
    knn_power = float(inf_cfg.get("knn_sim_power", 4.0))
    knn_min_sim = float(inf_cfg.get("knn_min_sim", 0.50))

    # IA-aware ranking multiplier so high-IA specific GO terms aren't dropped behind IA=0 roots on truncation
    ia_rank_mult = (1.0 + 0.20 * (ia_weights / max(float(ia_weights.mean()), 1e-6))).astype(np.float32)

    submission_path = Path(out_file) if out_file else (outputs_dir / "submission.tsv")
    rows_written = 0

    with open(submission_path, "w", encoding="utf-8") as fout:
        for start in tqdm(range(0, n_test, batch_size), desc="Hybrid ensemble inference"):
            end = min(start + batch_size, n_test)
            raw_emb_chunk = np.asarray(test_emb[start:end], dtype=np.float32)
            emb_b = torch.from_numpy(raw_emb_chunk).to(device)
            tax_b = torch.from_numpy(test_taxon_idx[start:end]).to(device)

            prob_sum = np.zeros((end - start, len(terms)), dtype=np.float32)
            for m in models:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    probs = torch.sigmoid(m(emb_b, tax_b, go_node_features, go_norm_adj, aspect_codes))
                prob_sum += probs.float().cpu().numpy()

            avg_probs = prob_sum / len(models)

            if knn_index is not None:
                knn_probs, max_sim = knn_index.predict_batch(
                    raw_emb_chunk, k=knn_k, sim_power=knn_power, chunk_size=batch_size
                )
                avg_probs = blend_nn_and_knn(avg_probs, knn_probs, max_sim, alpha=knn_alpha, min_sim=knn_min_sim)

            if enforce_tp:
                avg_probs = propagate_true_path(
                    avg_probs,
                    vocab_payload["topo_bottom_up"],
                    vocab_payload["parent_index_list"],
                )

            pids = test_meta["EntryID"].iloc[start:end].tolist()
            for row_i, pid in enumerate(pids):
                scores = avg_probs[row_i]
                keep = np.where(scores >= threshold)[0]
                if len(keep) == 0:
                    continue
                if len(keep) > max_per_prot:
                    rank_utility = scores[keep] * ia_rank_mult[keep]
                    top_part = np.argpartition(rank_utility, -max_per_prot)[-max_per_prot:]
                    keep = keep[top_part]
                keep = keep[np.argsort(-scores[keep])]
                lines = [f"{pid}\t{terms[j]}\t{scores[j]:.4f}\n" for j in keep]
                fout.writelines(lines)
                rows_written += len(lines)

    print(f"Wrote {rows_written:,} predictions -> {submission_path}")
    return submission_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CAFA-6 ensemble prediction.")
    parser.add_argument("--config", default="configs/config.json")
    parser.add_argument("--limit", type=int, default=None, help="Limit test proteins for smoke test.")
    parser.add_argument("--out", default=None, help="Output TSV file path.")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    run_inference(cfg, limit=args.limit, out_file=args.out)


if __name__ == "__main__":
    main()
