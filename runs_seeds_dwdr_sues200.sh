#!/usr/bin/env bash
# Drive 3 DWDR (Swin-B + DWDR) seed runs on SUES-200 in the main framework.
# Mirrors runs_seeds_mccg_sues200.sh — per-seed train + both-direction test
# + per-height SUES-200 eval (auto-merged by run_experiment.py / test.py).
#
# SUES-200 prep: this expects the official 120 train / 80 test split (see
# ADAPTING.md §2.6.1) — data already prepared under data/SUES-200/.
set -euo pipefail
cd /mnt/my_disk/XmDemo/UAV_Localization
PY=/home/anaconda3/envs/torchpy311/bin/python
export UAV_DATA_ROOT=/mnt/my_disk/XmDemo/UAV_Localization/data
export PATH=/home/anaconda3/envs/torchpy311/bin:$PATH
for SEED in 42 123 2024; do
    NAME="dwdr_sues200_seed${SEED}"
    RESULT="results/${NAME}.json"
    # Skip when both directions AND per-height sidecar are present
    if [ -f "$RESULT" ] && grep -q '"drone2sat"' "$RESULT" && grep -q '"sat2drone"' "$RESULT" && grep -q '"by_height"' "$RESULT"; then
        echo "[skip] seed ${SEED} already has full results in $RESULT"
        continue
    fi
    echo "===== Running dwdr-sues200 seed ${SEED} ====="
    "$PY" -u scripts/run_experiment.py \
        --model dwdr --dataset sues200 --seed "$SEED" \
        --data_root "$UAV_DATA_ROOT" --gpu 0
done
echo "===== Driver done ====="
