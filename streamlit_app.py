"""Streamlit UI (Localhost & Streamlit Community Cloud Ready) for CAFA-6 Hybrid Function Prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from scipy import sparse

from src.extract_esm2 import extract_esm2_embeddings, extract_kmer_fallback
from src.go_graph import scipy_csr_to_torch_sparse
from src.knn import CosineKNNIndex, blend_nn_and_knn
from src.metrics import propagate_true_path
from src.predict import load_fold_models_with_meta
from src.preprocess import sanitize_sequence

st.set_page_config(page_title="CAFA-6 Protein Function Predictor", layout="wide")
CONFIG_PATH = Path("configs/config.json")
CLOUD_ASSETS_DIR = Path("cloud_assets")


@st.cache_data
def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def resolve_processed_dir(cfg: dict) -> Path | None:
    """Use local `data/processed/` when populated, else fall back to tracked `cloud_assets/`."""
    local_proc = Path(cfg["paths"]["processed_dir"])
    if (local_proc / "vocabs_and_graph.json").exists():
        return local_proc
    if (CLOUD_ASSETS_DIR / "vocabs_and_graph.json").exists():
        return CLOUD_ASSETS_DIR
    return None


@st.cache_resource
def load_artifacts(cfg: dict):
    """Load GO DAG, vocabularies, trained fold checkpoints, and Cosine k-NN Index (local or Streamlit Cloud)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc_dir = resolve_processed_dir(cfg)
    assert proc_dir is not None
    emb_dir = Path(cfg["paths"]["embeddings_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])

    vocab = json.loads((proc_dir / "vocabs_and_graph.json").read_text())
    go_adj = scipy_csr_to_torch_sparse(sparse.load_npz(proc_dir / "go_adj.npz")).to(device)
    go_feats = torch.from_numpy(np.load(proc_dir / "go_node_features.npy")).to(device)
    aspect_codes = torch.from_numpy(np.load(proc_dir / "aspect_codes.npy")).to(device)
    ia_weights = np.load(proc_dir / "ia_weights.npy")

    ckpt_paths = sorted(models_dir.glob("fold_*.pt"))
    if not ckpt_paths and (CLOUD_ASSETS_DIR / "fold_0_fp16.pt").exists():
        ckpt_paths = [CLOUD_ASSETS_DIR / "fold_0_fp16.pt"]

    models = []
    knn_alpha = float(cfg["inference"].get("knn_default_alpha", 0.65))
    ckpt_encoder = "kmer"
    if ckpt_paths:
        models, knn_alpha, ckpt_encoder = load_fold_models_with_meta(
            ckpt_paths=ckpt_paths,
            num_terms=len(vocab["terms"]),
            num_taxa=int(vocab["num_taxa_with_unk"]),
            seq_embed_dim=int(cfg["esm2"]["embedding_dim"]),
            go_node_feat_dim=int(go_feats.shape[1]),
            model_cfg=cfg["model"],
            device=device,
        )

    knn_index = None
    ref_encoder = None
    train_emb_path = emb_dir / "train_embeddings.npy"
    y_train_path = proc_dir / "y_train.npz"
    emb_meta_path = emb_dir / "train_embeddings_meta.json"

    train_meta = None
    if (proc_dir / "train_metadata.csv").exists():
        train_meta = pd.read_csv(proc_dir / "train_metadata.csv", usecols=["EntryID", "TaxonID", "num_labels"])
    elif (CLOUD_ASSETS_DIR / "train_metadata.csv.gz").exists():
        train_meta = pd.read_csv(CLOUD_ASSETS_DIR / "train_metadata.csv.gz")

    if emb_meta_path.exists():
        try:
            ref_encoder = str(json.loads(emb_meta_path.read_text()).get("encoder"))
        except Exception:
            ref_encoder = None

    cloud_shards = sorted(CLOUD_ASSETS_DIR.glob("ref_emb_shard_*.npz"))
    if train_emb_path.exists() and y_train_path.exists():
        train_emb = np.load(train_emb_path, mmap_mode="r")
        y_train_csr = sparse.load_npz(y_train_path)
        n_ref = min(len(train_emb), y_train_csr.shape[0])
        meta_slice = train_meta.iloc[:n_ref] if train_meta is not None else None
        if n_ref > 0:
            knn_index = CosineKNNIndex(np.asarray(train_emb[:n_ref]), y_train_csr[:n_ref], ref_metadata=meta_slice)
    elif cloud_shards and y_train_path.exists():
        y_train_csr = sparse.load_npz(y_train_path)
        knn_index = CosineKNNIndex.from_quantized_shards(cloud_shards, y_train_csr, ref_metadata=train_meta)
        ref_encoder = "kmer"

    return device, vocab, go_adj, go_feats, aspect_codes, ia_weights, models, knn_alpha, ckpt_encoder, knn_index, ref_encoder


def clean_pasted_fasta(raw_text: str) -> tuple[str, str]:
    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    if not lines:
        return "QueryProtein", ""
    if lines[0].startswith(">"):
        header = lines[0][1:].split()[0]
        parts = header.split("|")
        entry_id = parts[1] if len(parts) >= 2 else header
        seq = "".join(lines[1:])
    else:
        entry_id = "QueryProtein"
        seq = "".join(lines)
    return entry_id, sanitize_sequence(seq)


st.title("CAFA-6 Hybrid Multimodal Protein Function Predictor")
st.caption("ESM-2 / Sequence Encoder + Sparse GO-DAG GCN + Taxonomy Cross-Attention + Cosine k-NN Homology Transfer")

if not CONFIG_PATH.exists():
    st.error("Missing `configs/config.json`. Run Streamlit from your repository root.")
    st.stop()

cfg = load_config()
tab_predict, tab_submission, tab_dataset = st.tabs(
    ["Single-Protein Prediction", "Inspect Submission TSVs", "Dataset Summary"]
)

with tab_predict:
    active_proc_dir = resolve_processed_dir(cfg)
    if active_proc_dir is None:
        st.warning(
            "Preprocessed artifacts not found in `data/processed/` or `cloud_assets/`. "
            "Extract `cafa6-preprocessed-data.zip` into `data/processed/` or run `python -m src.preprocess`."
        )
    else:
        (
            device,
            vocab,
            go_adj,
            go_feats,
            aspect_codes,
            ia_weights,
            models,
            knn_alpha,
            ckpt_encoder,
            knn_index,
            ref_encoder,
        ) = load_artifacts(cfg)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Compute Device", str(device).upper())
        c2.metric("Loaded Fold Checkpoints", len(models))
        c3.metric("Homology Reference Bank", f"{knn_index.num_ref:,} proteins" if knn_index else "Not built")
        c4.metric("Target GO Terms", f"{len(vocab['terms']):,}")

        if not models:
            st.info(
                "No `models/fold_*.pt` checkpoints found yet. Run `python -m src.train --folds 0 --smoke-test` "
                "to create a checkpoint."
            )

        default_enc_idx = 0 if ckpt_encoder == "kmer" else 1
        col_left, col_right = st.columns([2, 1])
        with col_left:
            raw_seq = st.text_area(
                "Protein Sequence (FASTA or raw amino acids)",
                value=">A0A0C5B5G6\nMRWQEMGYIFYPRKLR",
                height=175,
            )
        with col_right:
            taxon_input = st.text_input("NCBI Taxon ID (e.g., 9606 = Human)", value="9606")
            encoder_mode = st.radio(
                "Sequence Encoder",
                options=["CPU k-mer Fallback (Instant)", "ESM-2 650M (Pretrained)"],
                index=default_enc_idx,
            )
            use_knn_ui = st.checkbox(
                "Enable Cosine k-NN Homology Fusion",
                value=bool(knn_index is not None),
                disabled=(knn_index is None),
            )
            threshold = st.slider("Minimum Confidence Score", 0.01, 0.95, 0.20, 0.01)
            aspect_filter = st.multiselect("Subontologies", options=["P", "F", "C"], default=["P", "F", "C"])
            enforce_tp = st.checkbox("Enforce GO True-Path Rule (parent >= child)", value=True)

        selected_enc = "kmer" if encoder_mode.startswith("CPU") else "esm2"
        if models and selected_enc != ckpt_encoder:
            st.warning(
                f"Loaded model checkpoint was trained with `{ckpt_encoder}` embeddings, while `{selected_enc}` "
                "is selected. Switch the Sequence Encoder radio button to match for accurate predictions."
            )

        if st.button("Predict GO Functions", type="primary", width="stretch", disabled=not bool(models)):
            entry_id, seq = clean_pasted_fasta(raw_seq)
            if not seq:
                st.error("Please enter a valid amino acid sequence.")
            else:
                with st.spinner("Computing sequence representation, multimodal GNN attention & homology transfer..."):
                    if selected_enc == "kmer":
                        emb_np = extract_kmer_fallback([seq], out_dim=int(cfg["esm2"]["embedding_dim"]))
                    else:
                        emb_np = extract_esm2_embeddings(
                            [seq],
                            model_name=cfg["esm2"]["model_name"],
                            max_seq_len=int(cfg["esm2"]["max_seq_len"]),
                            window_stride=int(cfg["esm2"]["window_stride"]),
                            batch_size=1,
                            fp16=(device.type == "cuda"),
                        )

                    tax_idx = int(vocab["taxon_to_idx"].get(taxon_input.strip(), 0))
                    emb_t = torch.from_numpy(emb_np.astype(np.float32)).to(device)
                    tax_t = torch.tensor([tax_idx], dtype=torch.long, device=device)

                    prob_sum = np.zeros((1, len(vocab["terms"])), dtype=np.float32)
                    with torch.inference_mode():
                        for m in models:
                            logits = m(emb_t, tax_t, go_feats, go_adj, aspect_codes)
                            prob_sum += torch.sigmoid(logits).cpu().numpy()

                    probs = prob_sum / len(models)

                    neighbors = []
                    knn_applied = False
                    if use_knn_ui and knn_index is not None and (ref_encoder is None or ref_encoder == selected_enc):
                        inf_cfg = cfg["inference"]
                        knn_probs, max_sim = knn_index.predict_batch(
                            emb_np,
                            k=int(inf_cfg.get("knn_k", 25)),
                            sim_power=float(inf_cfg.get("knn_sim_power", 4.0)),
                        )
                        probs = blend_nn_and_knn(
                            probs,
                            knn_probs,
                            max_sim,
                            alpha=knn_alpha,
                            min_sim=float(inf_cfg.get("knn_min_sim", 0.50)),
                        )
                        neighbors = knn_index.retrieve_top_neighbors(emb_np[0], top_n=5)
                        knn_applied = True

                    if enforce_tp:
                        probs = propagate_true_path(
                            probs, vocab["topo_bottom_up"], vocab["parent_index_list"]
                        )

                    scores = probs[0]
                    term_names = vocab.get("term_names")
                    rows = []
                    for i in np.where(scores >= threshold)[0]:
                        asp_i = vocab["term_aspects"][i]
                        if asp_i not in aspect_filter:
                            continue
                        row_dict = {
                            "EntryID": entry_id,
                            "GO_Term": vocab["terms"][i],
                        }
                        if term_names and i < len(term_names):
                            row_dict["GO_Name"] = term_names[i]
                        row_dict["Aspect"] = asp_i
                        row_dict["IA_Weight"] = round(float(ia_weights[i]), 3)
                        row_dict["Confidence"] = round(float(scores[i]), 4)
                        rows.append(row_dict)

                    df = (
                        pd.DataFrame(rows).sort_values(["Confidence", "IA_Weight"], ascending=[False, False])
                        if rows
                        else pd.DataFrame(columns=["EntryID", "GO_Term", "Aspect", "IA_Weight", "Confidence"])
                    )

                tax_status = "Seen in Train" if tax_idx > 0 else "Unseen -> <UNK>"
                mode_label = (
                    f"Hybrid Multimodal GNN + Homology (Top Sim: {neighbors[0]['SimilarityPct']})"
                    if (knn_applied and neighbors)
                    else "Multimodal GNN-Attention"
                )
                st.success(
                    f"Predicted **{len(df):,}** GO terms for `{entry_id}` "
                    f"({len(seq)} aa | Taxon `{taxon_input}`: {tax_status} | Mode: {mode_label})."
                )
                st.dataframe(df, width="stretch", hide_index=True)

                if neighbors:
                    with st.expander("Nearest Annotated Reference Proteins (Homology Evidence)", expanded=True):
                        st.dataframe(pd.DataFrame(neighbors), width="stretch", hide_index=True)

                if not df.empty:
                    tsv_bytes = df[["EntryID", "GO_Term", "Confidence"]].to_csv(
                        sep="\t", index=False, header=False
                    ).encode("utf-8")
                    st.download_button(
                        "Download CAFA-6 TSV",
                        data=tsv_bytes,
                        file_name=f"{entry_id}_predictions.tsv",
                        mime="text/tab-separated-values",
                    )

with tab_submission:
    out_dir = Path(cfg["paths"]["outputs_dir"])
    tsv_files = sorted(out_dir.glob("*.tsv")) if out_dir.exists() else []
    if not tsv_files:
        st.info("Place `submission.tsv` or your `submission_fold*.tsv` files in `outputs/` to inspect them here.")
    else:
        selected_file = st.selectbox("Select TSV file", options=tsv_files, format_func=lambda p: p.name)
        protein_query = st.text_input("Filter by Protein EntryID (e.g., A0A0C5B5G6)", value="")
        max_rows = st.number_input("Max rows to preview", min_value=50, max_value=5000, value=200, step=50)

        preview_df = pd.read_csv(
            selected_file,
            sep="\t",
            header=None,
            names=["EntryID", "GO_Term", "Confidence"],
            nrows=50000,
        )
        if protein_query.strip():
            preview_df = preview_df[preview_df["EntryID"].astype(str) == protein_query.strip()]
        st.dataframe(preview_df.head(int(max_rows)), width="stretch", hide_index=True)

with tab_dataset:
    report_path = Path(cfg["paths"]["reports_dir"]) / "dataset_summary.json"
    if report_path.exists():
        summary = json.loads(report_path.read_text())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Train Proteins", f"{summary['train_proteins']:,}")
        m2.metric("Test Proteins", f"{summary['test_proteins']:,}")
        m3.metric("Target GO Terms", f"{summary['go_ontology']['selected_target_terms']:,}")
        m4.metric("Label Density", f"{summary['go_ontology']['label_density_pct']}%")
        st.json(summary)
    else:
        st.info("Run `src/preprocess.py` to generate `reports/dataset_summary.json`.")
