#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] Preprocessing CAFA-6 Raw Dataset ==="
python -m src.preprocess --config configs/config.json

echo "=== [2/4] Extracting ESM-2 (650M) Sequence Embeddings ==="
python -m src.extract_esm2 --config configs/config.json --split both

echo "=== [3/4] Training 5-Fold Multimodal ESM-2 + GNN + Taxonomy + Cross-Attention Model ==="
python -m src.train --config configs/config.json --folds 0 1 2 3 4

echo "=== [4/4] Running 5-Fold Ensemble Inference & True-Path Post-Processing ==="
python -m src.predict --config configs/config.json

echo "Done! Submission written to outputs/submission.tsv"
