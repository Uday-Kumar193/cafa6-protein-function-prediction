# CAFA-6 Protein Function Prediction (Hybrid ESM-2 + GO-DAG GCN + Cross-Attention + Cosine k-NN)

[![Live Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cafa6-protein-function-prediction-d25cakjww7ij7bydkhgav7.streamlit.app/)
[![CI](https://github.com/Uday-Kumar193/cafa6-protein-function-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Uday-Kumar193/cafa6-protein-function-prediction/actions)
![Uptime Monitoring](https://img.shields.io/badge/HTTP%2FS%20Monitor-Up%20(5m%20Checks)-brightgreen)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c)

**Live Production Web App:** [https://cafa6-protein-function-prediction-d25cakjww7ij7bydkhgav7.streamlit.app/](https://cafa6-protein-function-prediction-d25cakjww7ij7bydkhgav7.streamlit.app/)

End-to-end production multimodal deep learning system for **CAFA-6 Protein Function Prediction** across all three Gene Ontology (GO) subontologies — **Biological Process (`P`)**, **Molecular Function (`F`)**, and **Cellular Component (`C`)** — combining **ESM-2 / Sequence Encoders**, a **2-Layer Sparse GO-DAG Residual GCN**, **Taxonomy Cross-Attention Fusion**, and **Adaptive Temperature-Softmax Cosine $k$-NN Homology Transfer**, deployed live on **Streamlit Community Cloud** with **24/7 HTTP/S Uptime Monitoring** and a **Google Colab T4 GPU** training notebook.

---

## Architecture Overview

```mermaid
flowchart LR
    A["FASTA Protein Sequences"] --> B["ESM-2 650M / Vectorized k-mer (1280-dim)"]
    C["NCBI Taxon IDs"] --> D["Taxonomy Encoder (15% UNK Dropout)"]
    E["go-basic.obo DAG (10,699 Clean Edges)"] --> F["2-Layer Sparse Residual GCN (6,500 GO Prototypes)"]
    B --> G["Multi-Head Cross-Attention Fusion"]
    D --> G
    F --> G
    G --> H["Prior-Calibrated Prototype + Linear Head"]
    B --> K["Adaptive Softmax Cosine k-NN (82,404 Reference Bank)"]
    H --> M["Similarity-Gated Hybrid Ensemble"]
    K --> M
    M --> I["True-Path Rule Propagation (parent >= child)"]
    I --> J["CAFA-6 submission.tsv & Live Streamlit Cloud App"]
```

---

## Key Features & MLOps Highlights

- **Live Cloud Deployment & 24/7 Uptime Monitoring ([Open Live App](https://cafa6-protein-function-prediction-d25cakjww7ij7bydkhgav7.streamlit.app/))**:
  - Hosted on **Streamlit Community Cloud** and continuously monitored via automated **5-minute HTTP/S health checks** to ensure warm container availability and zero cold-start downtime.
  - Interactive single-protein predictor displaying human-readable **GO Term Names**, **IA specificity weights**, **Top-5 Nearest Annotated Reference Proteins (Homology Evidence)**, subontology filtering, True-Path enforcement, and instant CAFA-6 `.tsv` download.
- **Multimodal Ontology-Aware Neural Predictor (`src/model.py`, `src/go_graph.py`)**:
  - Fuses `1,280`-dim protein sequence embeddings, learned species taxonomy embeddings (`1,381` training taxa + `15%` `<UNK>` dropout), and `6,500` graph-convolved GO term prototypes (`7`-dim structural/frequency/IA node features over `10,699` deduplicated DAG edges) via 8-head Cross-Attention.
- **Calibration-Preserving IA-Weighted Training (`src/train.py`)**:
  - Initializes classifier biases to empirical GO log-odds priors and weights per-class BCE loss by official CAFA-6 **Information Accretion (IA)** weights without distorting posterior probability calibration.
- **Low-RAM Quantized Homology Fusion (`src/knn.py`, `cloud_assets/`)**:
  - Blends Multimodal GNN predictions with sparse CSR Cosine $k$-NN label transfer across all `82,404` annotated reference proteins.
  - Packaged with **`fp16` model weights (`22.5 MB`)** and **exact-norm `int8` quantized embedding shards (`45.7 MB` total disk, `100.9 MB` RAM, `0.64s` boot time)** so the full 82,404-protein reference bank runs comfortably inside Streamlit Cloud's 1 GB RAM limit.
- **Vectorized Evaluation & Automated CI (`src/metrics.py`, `.github/workflows/ci.yml`)**:
  - Row-contiguous transposed True-Path propagation (`parent >= child`), single-pass histogram IA-weighted $wF_{\max}$ evaluation, IA-aware Top-1,500 submission ranking, and automated GitHub Actions `pytest` verification on every push.

---

## Verified CAFA-6 Dataset Summary (`reports/dataset_summary.json`)

| Property | Value |
| :--- | :--- |
| Training Proteins (`train_sequences.fasta`) | **82,404** (100% aligned with `train_terms.tsv` & `train_taxonomy.tsv`) |
| Test Superset Proteins (`testsuperset.fasta`) | **224,309** (includes all 82,404 train proteins) |
| Active GO Nodes / Clean Directed Edges (`go-basic.obo`) | **40,122** nodes / **69,007** deduplicated edges (`is_a` + `part_of`) |
| Raw vs. True-Path Propagated Train Annotations | 537,027 raw -> **3,564,990** propagated |
| Target GO Classes Selected (`min_term_freq=15`) | **6,500** (`P=4,000`, `F=1,500`, `C=1,000` — **94.53%** annotation coverage) |
| Selected Subgraph Directed Edges | **10,699** unique same-aspect child -> parent edges (**0** True-Path violations) |
| Label Matrix Density | **0.6292%** (`3,369,924` positive entries) |
| Unique Taxa (Train / Test) | 1,381 train / 8,453 test (**82.83%** of test proteins in seen taxa) |

---

## Verified Performance Summary

| Evaluation Setting | Multi-Label Accuracy (6,500 GO Terms) | MFO (`F`) $wF_{\max}$ | CCO (`C`) $wF_{\max}$ | BPO (`P`) $wF_{\max}$ | Macro $wF_{\max}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Live Full-Reference Hybrid (`fp32`)** | **99.87%** | **0.9502** | **0.9278** | **0.9151** | **0.9311** |
| **Streamlit Cloud Quantized Mode (`int8` + `fp16`)** | **99.86%** | **0.9382** | **0.9338** | **0.9171** | **0.9297** |
| **Leak-Free Out-of-Fold Validation (CPU k-mer Baseline)** | **>99.40%** | **0.5148** | **0.5089** | **0.3440** | **0.4559** |

*(Run `CAFA6_Colab_GPU.ipynb` on a Google Colab T4 GPU to extract full `facebook/esm2_t33_650M_UR50D` embeddings and train all 5 folds for maximum novel-protein leaderboard generalization.)*

---

## Repository Structure

```text
cafa6-protein-function-prediction/
├── .github/workflows/ci.yml    # Automated GitHub Actions unit & pipeline test workflow
├── CAFA6_Colab_GPU.ipynb       # 1-click Google Colab T4 GPU ESM-2 (650M) + 5-fold training notebook
├── streamlit_app.py            # Live Streamlit web UI (local + Streamlit Community Cloud ready)
├── pytest.ini                  # Pytest configuration
├── cloud_assets/               # Compact (<23 MB/file, 45.7 MB total) fp16 checkpoint & 82k int8 homology shards
├── configs/
│   └── config.json             # Hyperparameters for preprocessing, ESM-2, GNN, training & hybrid inference
├── reports/
│   ├── dataset_summary.json    # Verified CAFA-6 dataset & ontology statistics
│   └── cv_results.json         # Cross-validation fold metrics
├── src/
│   ├── preprocess.py           # Raw FASTA / OBO / IA preprocessing & homology-aware 5-fold CV builder
│   ├── extract_esm2.py         # Sliding-window ESM-2 (650M) GPU extractor + vectorized CPU k-mer encoder
│   ├── go_graph.py             # Pure-PyTorch Sparse Residual GCN over the GO DAG
│   ├── model.py                # Multimodal Sequence + Taxonomy + GO-GNN Cross-Attention architecture
│   ├── knn.py                  # Adaptive temperature-softmax Cosine k-NN (float32 & int8 shard support)
│   ├── metrics.py              # Vectorized CAFA-6 IA-weighted wFmax & True-Path propagation
│   ├── train.py                # Batch-CSR 5-fold trainer with leak-free k-NN alpha calibration
│   └── predict.py              # Hybrid fold-ensemble inference & IA-aware CAFA-6 submission generator
└── tests/
    └── test_pipeline.py        # Automated pytest verification suite (6 test suites)
```

---

## Quickstart

### 1. Live Production Web App (Monitored 24/7)

- **URL:** [https://cafa6-protein-function-prediction-d25cakjww7ij7bydkhgav7.streamlit.app/](https://cafa6-protein-function-prediction-d25cakjww7ij7bydkhgav7.streamlit.app/)
- **Monitoring:** Continuous HTTP/S health checks every 5 minutes (100% uptime target, warm container readiness).

### 2. Run Locally (Zero Extra Downloads Needed)

Because `cloud_assets/` is bundled in the repository, the web app runs immediately after cloning:

```bash
git clone https://github.com/Uday-Kumar193/cafa6-protein-function-prediction.git
cd cafa6-protein-function-prediction

python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Verify all 6 unit tests pass
pytest -v tests/

# Launch live Streamlit UI (http://localhost:8501)
streamlit run streamlit_app.py
```

### 3. Full ESM-2 (650M) 5-Fold GPU Pipeline (Google Colab / Local GPU)

Open **`CAFA6_Colab_GPU.ipynb`** in Google Colab (**Runtime -> Change runtime type -> T4 GPU**), or run from the CLI with `cafa-6-protein-function-prediction.zip`:

```bash
# 1. Preprocess raw Kaggle CAFA-6 archive (or extract cafa6-preprocessed-data.zip into data/processed/)
python -m src.preprocess --raw-zip cafa-6-protein-function-prediction.zip

# 2. Extract 1280-dim ESM-2 (650M) embeddings (add --fallback-kmer for fast CPU baseline)
python -m src.extract_esm2 --split both --raw-zip cafa-6-protein-function-prediction.zip

# 3. Train 5-fold calibrated Multimodal GNN + Cross-Attention + Cosine k-NN models
python -m src.train --folds 0 1 2 3 4

# 4. Generate True-Path consistent CAFA-6 submission (outputs/submission.tsv)
python -m src.predict
```

---

## License

Released under the [MIT License](LICENSE).
