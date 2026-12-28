"""5-Fold Cross-Validation Training Script for CAFA-6 Hybrid Multimodal + k-NN Predictor."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, *args, **kwargs):
        return it

from src.go_graph import scipy_csr_to_torch_sparse
from src.knn import CosineKNNIndex, blend_nn_and_knn
from src.metrics import evaluate_cafa6, propagate_true_path
from src.model import CAFA6MultimodalNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def iter_csr_batches(
    embeddings: np.ndarray,
    taxon_idx: np.ndarray,
    y_csr: sparse.csr_matrix | None,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """Fast vectorized mini-batch generator slicing CSR labels once per batch (~15x faster than row-wise DataLoader)."""
    order = np.array(indices, copy=True)
    if shuffle:
        if rng is None:
            np.random.shuffle(order)
        else:
            rng.shuffle(order)

    n = len(order)
    for start in range(0, n, batch_size):
        batch_ids = order[start : start + batch_size]
        emb_b = torch.from_numpy(np.asarray(embeddings[batch_ids], dtype=np.float32))
        tax_b = torch.from_numpy(np.asarray(taxon_idx[batch_ids], dtype=np.int64))
        if y_csr is not None:
            y_b = torch.from_numpy(y_csr[batch_ids].toarray().astype(np.float32))
        else:
            y_b = None
        yield emb_b, tax_b, y_b


def compute_pos_weights(y_train_csr: sparse.csr_matrix, min_w: float = 0.5, max_w: float = 6.0) -> torch.Tensor:
    """Log-smoothed frequency-based positive weights."""
    n_samples = y_train_csr.shape[0]
    pos_counts = np.asarray(y_train_csr.sum(axis=0)).ravel().astype(np.float32)
    neg_counts = np.maximum(n_samples - pos_counts, 1.0)
    smoothed = np.log1p(neg_counts / np.maximum(pos_counts, 1.0))
    return torch.from_numpy(np.clip(smoothed, min_w, max_w).astype(np.float32))


def compute_ia_class_weights(ia_weights: np.ndarray, alpha: float = 0.5) -> torch.Tensor:
    """Calibration-preserving per-term weights aligned with CAFA-6 IA evaluation metric."""
    mean_ia = max(float(ia_weights.mean()), 1e-6)
    w = 1.0 + alpha * (np.asarray(ia_weights, dtype=np.float32) / mean_ia)
    return torch.from_numpy(w.astype(np.float32))


@torch.inference_mode()
def predict_indices(
    model: nn.Module,
    embeddings: np.ndarray,
    taxon_idx: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    go_node_features: torch.Tensor,
    go_norm_adj: torch.Tensor,
    aspect_codes: torch.Tensor,
    use_amp: bool = True,
) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    for emb, tax, _ in iter_csr_batches(embeddings, taxon_idx, None, indices, batch_size=batch_size, shuffle=False):
        emb = emb.to(device, non_blocking=True)
        tax = tax.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            probs = torch.sigmoid(model(emb, tax, go_node_features, go_norm_adj, aspect_codes))
        preds.append(probs.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def detect_encoder_type(emb_path: Path) -> str:
    meta_path = emb_path.parent / "train_embeddings_meta.json"
    if meta_path.exists():
        try:
            return str(json.loads(meta_path.read_text()).get("encoder", "esm2"))
        except Exception:
            pass
    return "esm2"


def train_fold(
    fold: int,
    cfg: dict,
    embeddings: np.ndarray,
    train_taxon_idx: np.ndarray,
    y_csr: sparse.csr_matrix,
    folds: np.ndarray,
    go_adj_csr: sparse.csr_matrix,
    go_node_features_np: np.ndarray,
    ia_weights: np.ndarray,
    aspect_codes_np: np.ndarray,
    vocab_payload: dict,
    encoder_type: str = "esm2",
    smoke_test: bool = False,
) -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    inf_cfg = cfg["inference"]
    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    max_avail = len(embeddings)
    tr_idx = np.where((folds != fold) & (np.arange(len(folds)) < max_avail))[0]
    va_idx = np.where((folds == fold) & (np.arange(len(folds)) < max_avail))[0]
    if smoke_test:
        tr_idx = tr_idx[:2048]
        va_idx = va_idx[:512]

    bs = 128 if smoke_test else int(train_cfg["batch_size"])
    epochs = 3 if smoke_test else int(train_cfg["epochs"])

    go_node_features = torch.from_numpy(go_node_features_np).to(device)
    go_norm_adj = scipy_csr_to_torch_sparse(go_adj_csr).to(device)
    aspect_codes = torch.from_numpy(aspect_codes_np).to(device)

    model = CAFA6MultimodalNet(
        num_terms=y_csr.shape[1],
        num_taxa=int(vocab_payload["num_taxa_with_unk"]),
        seq_embed_dim=embeddings.shape[1],
        hidden_dim=int(model_cfg["hidden_dim"]),
        taxon_embed_dim=int(model_cfg["taxon_embed_dim"]),
        taxon_dropout=float(model_cfg["taxon_dropout"]),
        gnn_layers=int(model_cfg["gnn_layers"]),
        gnn_dropout=float(model_cfg["gnn_dropout"]),
        num_attention_heads=int(model_cfg["num_attention_heads"]),
        mlp_dropout=float(model_cfg["mlp_dropout"]),
        go_node_feat_dim=go_node_features_np.shape[1],
    ).to(device)

    if train_cfg.get("init_prior_bias", True):
        term_probs = np.asarray(y_csr[tr_idx].mean(axis=0)).ravel()
        model.init_term_priors(term_probs)

    if train_cfg.get("use_ia_class_weight", True):
        class_w = compute_ia_class_weights(
            ia_weights, alpha=float(train_cfg.get("ia_weight_alpha", 0.5))
        ).to(device)
        if train_cfg.get("use_freq_pos_weight", False):
            pos_w = compute_pos_weights(
                y_csr[tr_idx],
                min_w=float(train_cfg.get("pos_weight_min", 0.5)),
                max_w=float(train_cfg.get("pos_weight_max", 6.0)),
            ).to(device)
            criterion = nn.BCEWithLogitsLoss(weight=class_w, pos_weight=pos_w)
        else:
            criterion = nn.BCEWithLogitsLoss(weight=class_w)
    elif train_cfg.get("use_freq_pos_weight", False):
        pos_w = compute_pos_weights(
            y_csr[tr_idx],
            min_w=float(train_cfg.get("pos_weight_min", 0.5)),
            max_w=float(train_cfg.get("pos_weight_max", 6.0)),
        ).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_metrics: Dict[str, object] = {}
    patience_ctr = 0
    patience = int(train_cfg.get("patience", 5))
    ckpt_path = models_dir / f"fold_{fold}.pt"
    rng = np.random.default_rng(int(cfg.get("seed", 42)) + fold)
    n_batches = (len(tr_idx) + bs - 1) // bs

    print(f"\n=== Fold {fold} | Device: {device} | Encoder: {encoder_type} | Train: {len(tr_idx):,} | Val: {len(va_idx):,} ===")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        batch_iter = iter_csr_batches(embeddings, train_taxon_idx, y_csr, tr_idx, batch_size=bs, shuffle=True, rng=rng)
        for emb, tax, y in tqdm(batch_iter, total=n_batches, desc=f"Fold {fold} Ep {epoch}/{epochs}", leave=False):
            emb = emb.to(device, non_blocking=True)
            tax = tax.to(device, non_blocking=True)
            assert y is not None
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(emb, tax, go_node_features, go_norm_adj, aspect_codes)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0)))
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(steps, 1)

        val_probs = predict_indices(
            model, embeddings, train_taxon_idx, va_idx, bs * 2, device, go_node_features, go_norm_adj, aspect_codes, use_amp=use_amp
        )
        if inf_cfg.get("enforce_true_path", True):
            val_probs = propagate_true_path(
                val_probs,
                vocab_payload["topo_bottom_up"],
                vocab_payload["parent_index_list"],
            )

        metrics = evaluate_cafa6(y_csr[va_idx], val_probs, ia_weights, aspect_codes_np)
        macro_f = float(metrics["macro_wfmax"])
        print(
            f"Epoch {epoch:02d} | loss={avg_loss:.4f} | NN macro_wFmax={macro_f:.5f} "
            f"(P={metrics['P']['wfmax']:.4f}, F={metrics['F']['wfmax']:.4f}, C={metrics['C']['wfmax']:.4f})"
        )

        if macro_f > best_score:
            best_score = macro_f
            best_metrics = metrics
            patience_ctr = 0
            torch.save(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "encoder": encoder_type,
                    "knn_alpha": float(inf_cfg.get("knn_default_alpha", 0.65)),
                    "model_state_dict": model.state_dict(),
                    "nn_metrics": metrics,
                    "metrics": metrics,
                    "config": cfg,
                },
                ckpt_path,
            )
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"Early stopping at epoch {epoch} (best NN macro_wFmax={best_score:.5f}).")
                break

    # Leak-free validation tuning of Cosine k-NN Homology Fusion against tr_idx reference bank
    best_knn_alpha = 0.0
    if inf_cfg.get("use_knn_fusion", True) and len(tr_idx) > 0 and len(va_idx) > 0:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        nn_val_probs = predict_indices(
            model, embeddings, train_taxon_idx, va_idx, bs * 2, device, go_node_features, go_norm_adj, aspect_codes, use_amp=use_amp
        )
        knn_index = CosineKNNIndex(np.asarray(embeddings[tr_idx]), y_csr[tr_idx])
        knn_val_probs, val_max_sim = knn_index.predict_batch(
            np.asarray(embeddings[va_idx]),
            k=int(inf_cfg.get("knn_k", 25)),
            sim_power=float(inf_cfg.get("knn_sim_power", 4.0)),
        )
        min_sim = float(inf_cfg.get("knn_min_sim", 0.50))

        best_hybrid_score = best_score
        best_hybrid_metrics = best_metrics
        for cand_alpha in (0.0, 0.25, 0.45, 0.65, 0.80, 0.92):
            blended = blend_nn_and_knn(nn_val_probs, knn_val_probs, val_max_sim, alpha=cand_alpha, min_sim=min_sim)
            if inf_cfg.get("enforce_true_path", True):
                blended = propagate_true_path(
                    blended, vocab_payload["topo_bottom_up"], vocab_payload["parent_index_list"]
                )
            h_metrics = evaluate_cafa6(y_csr[va_idx], blended, ia_weights, aspect_codes_np)
            h_score = float(h_metrics["macro_wfmax"])
            if h_score >= best_hybrid_score:
                best_hybrid_score = h_score
                best_hybrid_metrics = h_metrics
                best_knn_alpha = cand_alpha

        print(
            f"Fold {fold} Hybrid (NN + Cosine k-NN, alpha={best_knn_alpha:.2f}) | "
            f"macro_wFmax={best_hybrid_score:.5f} "
            f"(P={best_hybrid_metrics['P']['wfmax']:.4f}, "
            f"F={best_hybrid_metrics['F']['wfmax']:.4f}, "
            f"C={best_hybrid_metrics['C']['wfmax']:.4f})"
        )
        best_score = best_hybrid_score
        best_metrics = best_hybrid_metrics
        ckpt["knn_alpha"] = float(best_knn_alpha if best_knn_alpha > 0.0 else inf_cfg.get("knn_default_alpha", 0.65))
        ckpt["metrics"] = best_hybrid_metrics
        torch.save(ckpt, ckpt_path)

    return {
        "fold": fold,
        "encoder": encoder_type,
        "knn_alpha": best_knn_alpha,
        "best_macro_wfmax": best_score,
        "metrics": best_metrics,
        "checkpoint": str(ckpt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CAFA-6 multimodal model.")
    parser.add_argument("--config", default="configs/config.json")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for number of training epochs.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast subset run to verify pipeline.")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    set_seed(int(cfg.get("seed", 42)))

    proc_dir = Path(cfg["paths"]["processed_dir"])
    emb_path = Path(cfg["paths"]["embeddings_dir"]) / "train_embeddings.npy"
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not emb_path.exists():
        raise FileNotFoundError(
            f"Missing {emb_path}. Run `python -m src.extract_esm2 --split train` first "
            "(or add `--fallback-kmer` for a CPU baseline)."
        )

    encoder_type = detect_encoder_type(emb_path)
    embeddings = np.load(emb_path, mmap_mode="r")
    y_csr = sparse.load_npz(proc_dir / "y_train.npz")
    go_adj_csr = sparse.load_npz(proc_dir / "go_adj.npz")
    go_node_features = np.load(proc_dir / "go_node_features.npy")
    ia_weights = np.load(proc_dir / "ia_weights.npy")
    aspect_codes = np.load(proc_dir / "aspect_codes.npy")
    train_taxon_idx = np.load(proc_dir / "train_taxon_idx.npy")
    folds = np.load(proc_dir / "folds.npy")
    vocab_payload = json.loads((proc_dir / "vocabs_and_graph.json").read_text())

    fold_results = []
    for f in args.folds:
        res = train_fold(
            fold=f,
            cfg=cfg,
            embeddings=embeddings,
            train_taxon_idx=train_taxon_idx,
            y_csr=y_csr,
            folds=folds,
            go_adj_csr=go_adj_csr,
            go_node_features_np=go_node_features,
            ia_weights=ia_weights,
            aspect_codes_np=aspect_codes,
            vocab_payload=vocab_payload,
            encoder_type=encoder_type,
            smoke_test=args.smoke_test,
        )
        fold_results.append(res)

    mean_wfmax = float(np.mean([r["best_macro_wfmax"] for r in fold_results]))
    summary = {"mean_macro_wfmax": round(mean_wfmax, 5), "folds": fold_results}
    (reports_dir / "cv_results.json").write_text(json.dumps(summary, indent=2))
    print("\nTraining complete! Mean macro wFmax:", round(mean_wfmax, 5))


if __name__ == "__main__":
    main()
