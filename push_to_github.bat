@echo off
set REPO_NAME=cafa6-protein-function-prediction
set REMOTE_URL=https://github.com/Uday-Kumar193/cafa6-protein-function-prediction.git

git init
git add .
git commit -m "Initial commit: CAFA-6 ESM-2 + GNN + Taxonomy + Cross-Attention pipeline + Streamlit UI"
git branch -M main

where gh >nul 2>nul
if %ERRORLEVEL%==0 (
    echo GitHub CLI detected! Creating repo and pushing to Uday-Kumar193/%REPO_NAME%...
    gh repo create %REPO_NAME% --public --source=. --remote=origin --push
) else (
    echo Make sure you created the empty repo "%REPO_NAME%" at https://github.com/new first!
    git remote remove origin 2>nul
    git remote add origin %REMOTE_URL%
    git push -u origin main
)
pause
