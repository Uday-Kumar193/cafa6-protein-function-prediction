# CAFA-6 Protein Function Prediction (ESM-2 + GNN + Taxonomy + Cross-Attention)

End-to-end multimodal deep learning repository for **CAFA-6 Protein Function Prediction** across all three Gene Ontology (GO) subontologies: **Biological Process (`P`)**, **Molecular Function (`F`)**, and **Cellular Component (`C`)**, complete with a localhost **Streamlit** web UI.

## Architecture Overview

```mermaid
flowchart LR
    A[FASTA Sequences] --> B[ESM-2 650M<br/>1280-dim Sliding Window]
    C[Taxon IDs] --> D[Taxonomy Encoder<br/>UNK Dropout 15%]
    E[go-basic.obo DAG] --> F[2-Layer Sparse Residual GCN<br/>6,500 GO Prototypes]
    B --> G[Multi-Head Cross-Attention Fusion]
    D --> G
    F --> G
    G --> H[Ontology-Prototype + Linear Classifier]
    H --> I[True-Path Rule Propagation<br/>parent >= child]
    I --> J[CAFA-6 submission.tsv]
```

## Verified CAFA-6 Dataset Summary (`reports/dataset_summary.json`)

| Property | Value |
| :--- | :--- |
| Training Proteins (`train_sequences.fasta`) | **82,404** (100% aligned with `train_terms.tsv` & `train_taxonomy.tsv`) |
| Test Superset Proteins (`testsuperset.fasta`) | **224,309** (includes all 82,404 train proteins) |
| Active GO Nodes / Clean Directed Edges (`go-basic.obo`) | **40,122** nodes / **69,007** deduplicated edges (`is_a` + `part_of`) |
| Raw vs. True-Path Propagated Train Annotations | 537,027 raw -> **3,564,990** propagated |
| Target GO Classes Selected (`min_term_freq=15`) | **6,500** (`P=4,000`, `F=1,500`, `C=1,000` - **94.53%** coverage) |
| Label Matrix Density | **0.6292%** |
| Unique Taxa (Train / Test) | 1,381 train / 8,453 test (**82.83%** of test proteins in seen taxa) |

## Quickstart (Local Machine & Streamlit)

```bash
# 1. Create environment & install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Verify all unit tests pass
pytest -v tests/

# 3. Extract `cafa6-preprocessed-data.zip` into `data/processed/`
#    (or re-run: python -m src.preprocess --raw-zip cafa-6-protein-function-prediction.zip)

# 4. Fast 1-minute CPU smoke test (creates models/fold_0.pt for Streamlit)
python -m src.extract_esm2 --split train --fallback-kmer --limit 2000
python -m src.train --folds 0 --smoke-test

# 5. Launch localhost Streamlit UI (http://localhost:8501)
streamlit run streamlit_app.py

# 6. Full GPU pipeline (ESM-2 650M + 5-fold training + ensemble submission)
python -m src.extract_esm2 --split both
python -m src.train --folds 0 1 2 3 4
python -m src.predict
```

## Push to GitHub (`Uday-Kumar193`)

```bash
git init
git add .
git commit -m "Initial commit: CAFA-6 ESM-2 + GNN + Taxonomy + Cross-Attention pipeline"
git branch -M main
git remote add origin https://github.com/Uday-Kumar193/cafa6-protein-function-prediction.git
git push -u origin main
```

Or simply run `push_to_github.bat` (Windows) / `bash push_to_github.sh` (Linux/macOS).
