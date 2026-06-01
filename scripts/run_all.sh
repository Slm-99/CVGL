#!/usr/bin/env bash
# run_all.sh — sequential full sweep: 7 methods × 2 datasets × 3 seeds = 42 runs
#
# Usage:
#   bash scripts/run_all.sh                      # fresh or resume (skips already-done)
#   FORCE=1 bash scripts/run_all.sh              # force re-run all
#   MODELS="lpn fsra" bash scripts/run_all.sh           # subset
#   DATASETS="university" bash scripts/run_all.sh       # subset
#   SEEDS="42" bash scripts/run_all.sh                  # subset
#   EPOCHS=40 bash scripts/run_all.sh                   # override epoch count
#
# Logs:
#   logs/<name>.train.log, logs/<name>.test_m{1,2}.log
#   logs/run_all.log   (this script's summary)

set -u
cd "$(dirname "$0")/.."
export UAV_DATA_ROOT="${UAV_DATA_ROOT:-$(pwd)/data}"

# Activate conda env.
# Defaults match the current host (torchpy311 + /home/anaconda3).
# On other hosts override via env vars, e.g.:
#   CONDA_ENV=torchpy310 CONDA_EXE=/home/ubuntu/anaconda3/bin/conda bash scripts/run_all.sh
CONDA_ENV="${CONDA_ENV:-torchpy311}"
# shellcheck disable=SC1091
CONDA_EXE="${CONDA_EXE:-/home/anaconda3/bin/conda}"
CONDA_BASE="$("$CONDA_EXE" info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV" || { echo "Cannot activate $CONDA_ENV"; exit 1; }
echo "[env] using $(which python)"

MODELS="${MODELS:-lpn safe fsra dwdr mccg sample4geo camp}"
DATASETS="${DATASETS:-university sues200}"
SEEDS="${SEEDS:-42 123 2024}"
FORCE="${FORCE:-0}"
EPOCHS_OVERRIDE="${EPOCHS:-}"
GPU="${GPU:-0}"

mkdir -p logs results
SUMMARY=logs/run_all.log

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }

has_metrics() {
    local f="$1"
    [[ -f "$f" ]] && python3 -c "
import json,sys
try:
    d=json.load(open('$f'))
    m=d.get('metrics',{})
    sys.exit(0 if ('drone2sat' in m and 'sat2drone' in m) else 1)
except Exception:
    sys.exit(1)
"
}

total=0
skipped=0
done_=0
failed=0
for model in $MODELS; do
    for dataset in $DATASETS; do
        for seed in $SEEDS; do
            total=$((total+1))
            name="${model}_${dataset}_seed${seed}"
            result="results/${name}.json"

            if [[ "$FORCE" != "1" ]] && has_metrics "$result"; then
                echo "[$(timestamp)] [skip]  $name  (already has metrics)" | tee -a "$SUMMARY"
                skipped=$((skipped+1))
                continue
            fi

            echo "[$(timestamp)] [run]   $name" | tee -a "$SUMMARY"
            cmd=(python scripts/run_experiment.py
                 --model "$model"
                 --dataset "$dataset"
                 --seed "$seed"
                 --gpu "$GPU")
            if [[ -n "$EPOCHS_OVERRIDE" ]]; then
                cmd+=(--epochs "$EPOCHS_OVERRIDE")
            fi

            if "${cmd[@]}" >> "logs/${name}.run.log" 2>&1; then
                echo "[$(timestamp)] [done]  $name" | tee -a "$SUMMARY"
                done_=$((done_+1))
            else
                echo "[$(timestamp)] [FAIL]  $name  (see logs/${name}.run.log)" | tee -a "$SUMMARY"
                failed=$((failed+1))
            fi
        done
    done
done

echo ""                                           | tee -a "$SUMMARY"
echo "[$(timestamp)] total=$total done=$done_ skipped=$skipped failed=$failed" | tee -a "$SUMMARY"
echo "Aggregating…"                               | tee -a "$SUMMARY"
python scripts/aggregate.py | tee -a "$SUMMARY"
