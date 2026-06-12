# run_pipeline.ps1 — Windows equivalent of run_pipeline.sh.
# One-shot: installs deps, runs all 6 pipeline steps, launches dashboard.
# Usage: powershell -ExecutionPolicy Bypass -File run_pipeline.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Use the project venv if present, otherwise whatever python is on PATH
$PY = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $PY)) {
    Write-Host "`n=== Step 0: Creating virtual environment (.venv) ===" -ForegroundColor Cyan
    python -m venv .venv
    & $PY -m pip install --upgrade pip --quiet
    & $PY -m pip install -r requirements.txt --quiet
}

Write-Host "`n=== Step 1/6: Generate synthetic data ===" -ForegroundColor Cyan
& $PY generate_data.py

Write-Host "`n=== Step 2/6: Entity resolution ===" -ForegroundColor Cyan
& $PY entity_resolution.py

Write-Host "`n=== Step 3/6: Build knowledge graph ===" -ForegroundColor Cyan
& $PY build_graph.py

Write-Host "`n=== Step 4/6: GNN anomaly detection ===" -ForegroundColor Cyan
& $PY gnn_model.py

Write-Host "`n=== Step 5/6: Audit trail ===" -ForegroundColor Cyan
& $PY audit_trail.py

Write-Host "`n=== Step 6/6: Evaluate vs ground truth ===" -ForegroundColor Cyan
& $PY evaluate_er.py

Write-Host "`n=== Launching dashboard at http://localhost:8501 ===" -ForegroundColor Green
& $PY -m streamlit run dashboard.py
