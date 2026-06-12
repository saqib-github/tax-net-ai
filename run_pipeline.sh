#!/usr/bin/env bash
# run_pipeline.sh — one-shot: sets up the venv, runs all 6 pipeline steps,
# then launches the Streamlit dashboard.
#
# Usage:  ./run_pipeline.sh            (run everything + dashboard)
#         ./run_pipeline.sh --no-dash  (pipeline only, skip dashboard)

set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"

if [ ! -x "$PY" ]; then
    echo "=== Step 0: Creating virtual environment (.venv) ==="
    if command -v uv >/dev/null 2>&1; then
        uv venv .venv --python 3.12
        uv pip install -r requirements.txt --python .venv/bin/python
    elif [ -x "$HOME/.local/bin/uv" ]; then
        "$HOME/.local/bin/uv" venv .venv --python 3.12
        "$HOME/.local/bin/uv" pip install -r requirements.txt --python .venv/bin/python
    else
        python3 -m venv .venv
        "$PY" -m pip install --upgrade pip
        "$PY" -m pip install -r requirements.txt
    fi
fi

echo ""
echo "=== Step 1/6: Generate synthetic data ==="
"$PY" generate_data.py

echo ""
echo "=== Step 2/6: Entity resolution ==="
"$PY" entity_resolution.py

echo ""
echo "=== Step 3/6: Build knowledge graph ==="
"$PY" build_graph.py

echo ""
echo "=== Step 4/6: GNN anomaly detection ==="
"$PY" gnn_model.py

echo ""
echo "=== Step 5/6: Audit trail ==="
"$PY" audit_trail.py

echo ""
echo "=== Step 6/6: Evaluate vs ground truth ==="
"$PY" evaluate_er.py

if [ "${1:-}" = "--no-dash" ]; then
    echo ""
    echo "✓ Pipeline complete. Launch the dashboard with:"
    echo "    $PY -m streamlit run dashboard.py"
    exit 0
fi

echo ""
echo "=== Launching dashboard at http://localhost:8501 ==="
exec "$PY" -m streamlit run dashboard.py
