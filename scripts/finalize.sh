#!/usr/bin/env bash
# finalize.sh — run AFTER run_all.sh completes (or any time during).
# Aggregates all results/*.json into summary tables, regenerates figures,
# recompiles TeX report.
#
# Usage:  bash scripts/finalize.sh

set -euo pipefail
cd "$(dirname "$0")/.."

# Defaults match the current host (torchpy311 + /home/anaconda3); override
# via env vars on other hosts (e.g. CONDA_ENV=torchpy310 CONDA_EXE=/home/ubuntu/anaconda3/bin/conda).
CONDA_ENV="${CONDA_ENV:-torchpy311}"
CONDA_EXE="${CONDA_EXE:-/home/anaconda3/bin/conda}"
CONDA_BASE="$("$CONDA_EXE" info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

echo "[1/3] aggregate per-seed JSONs → CSVs"
python scripts/aggregate.py

echo "[2/3] generate PDF figures + results_table.tex"
python docs/tex/make_plots.py

echo "[3/3] compile LaTeX report (xelatex × 2)"
cd docs/tex
xelatex -interaction=nonstopmode main.tex > /tmp/xelatex1.log 2>&1 || true
xelatex -interaction=nonstopmode main.tex > /tmp/xelatex2.log 2>&1 || true
cd ../..

echo ""
echo "=== finalize done ==="
ls -lh docs/results/*.csv docs/tex/main.pdf 2>/dev/null
echo ""
echo "Outputs:"
echo "  docs/results/per_run.csv"
echo "  docs/results/summary.csv"
echo "  docs/tex/main.pdf"
