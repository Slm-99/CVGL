#!/usr/bin/env bash
# smoke_all.sh — 2-epoch smoke of every method on University-1652 × seed=42.
# Purpose: validate each method's forward/backward/optim/IO plumbing before
# committing to the full sweep.
#
# Usage:
#   bash scripts/smoke_all.sh
#
# Outputs: logs/smoke_<model>.log, results/smoke_<model>_university_seed42.json
# Checkpoints for smokes end up under checkpoints/smoke_<model>_university_seed42/
# (deleted at the end to keep disk clean).

set -u
cd "$(dirname "$0")/.."
export UAV_DATA_ROOT="${UAV_DATA_ROOT:-$(pwd)/data}"

# Defaults match the current host (torchpy311); override via CONDA_ENV on others.
CONDA_ENV="${CONDA_ENV:-torchpy311}"
source "$(conda info --base 2>/dev/null || echo /home/anaconda3)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV" || { echo "Cannot activate $CONDA_ENV"; exit 1; }

MODELS="${MODELS:-lpn safe fsra dwdr mccg sample4geo camp}"
GPU="${GPU:-0}"

mkdir -p logs results
SUMMARY=logs/smoke_all.log
: > "$SUMMARY"

ok=0
fail=0
fail_list=""
for model in $MODELS; do
    tag="smoke_${model}"
    echo "[$(date '+%T')] smoke  $model" | tee -a "$SUMMARY"
    if python scripts/run_experiment.py \
        --model "$model" \
        --dataset university \
        --seed 42 \
        --smoke \
        --gpu "$GPU" > "logs/${tag}.log" 2>&1
    then
        # quick sanity: a metrics block with drone2sat exists
        if python -c "
import json,sys
d=json.load(open('results/${model}_university_seed42.json'))
sys.exit(0 if d.get('metrics',{}).get('drone2sat') else 1)" ; then
            echo "[$(date '+%T')] OK     $model" | tee -a "$SUMMARY"
            ok=$((ok+1))
        else
            echo "[$(date '+%T')] FAIL   $model  (no metrics)" | tee -a "$SUMMARY"
            fail=$((fail+1)); fail_list="$fail_list $model"
        fi
    else
        echo "[$(date '+%T')] FAIL   $model  (exit!=0, see logs/${tag}.log)" | tee -a "$SUMMARY"
        fail=$((fail+1)); fail_list="$fail_list $model"
    fi
done

echo "" | tee -a "$SUMMARY"
echo "smoke summary: ok=$ok fail=$fail" | tee -a "$SUMMARY"
[[ -n "$fail_list" ]] && echo "failed:$fail_list" | tee -a "$SUMMARY"

# cleanup smoke artifacts so they don't pollute the full sweep
echo "Cleaning smoke artifacts..."
for model in $MODELS; do
    rm -rf "checkpoints/${model}_university_seed42"
    rm -f  "results/${model}_university_seed42.json"
done
echo "done."
