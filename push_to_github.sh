#!/usr/bin/env bash
set -euo pipefail

REPO_NAME="cafa6-protein-function-prediction"
REMOTE_URL="https://github.com/Uday-Kumar193/cafa6-protein-function-prediction.git"

git init
git add .
git commit -m "Initial commit: CAFA-6 ESM-2 + GNN + Taxonomy + Cross-Attention pipeline + Streamlit UI" || true
git branch -M main

if command -v gh >/dev/null 2>&1; then
    echo "GitHub CLI detected! Creating repo and pushing to Uday-Kumar193/$REPO_NAME..."
    gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
else
    echo "Pushing to $REMOTE_URL (make sure you created '$REPO_NAME' on github.com/Uday-Kumar193 first)..."
    git remote remove origin 2>/dev/null || true
    git remote add origin "$REMOTE_URL"
    git push -u origin main
fi
