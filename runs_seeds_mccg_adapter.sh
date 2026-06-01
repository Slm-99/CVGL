#!/usr/bin/env bash
set -euo pipefail
cd /mnt/my_disk/XmDemo/UAV_Localization
PY=/home/anaconda3/envs/torchpy311/bin/python
export UAV_DATA_ROOT=/mnt/my_disk/XmDemo/UAV_Localization/data
export PATH=/home/anaconda3/envs/torchpy311/bin:$PATH
for SEED in 42 123 2024; do
    NAME="mccg_university_seed${SEED}"
    RESULT="results/${NAME}.json"
    if [ -f "$RESULT" ] && grep -q '"drone2sat"' "$RESULT" && grep -q '"sat2drone"' "$RESULT"; then
        echo "[skip] seed ${SEED} already has full results in $RESULT"
        continue
    fi
    echo "===== Running mccg seed ${SEED} ====="
    "$PY" -u scripts/run_experiment.py \
        --model mccg --dataset university --seed "$SEED" \
        --data_root "$UAV_DATA_ROOT" --gpu 0
done
echo "===== Driver done ====="
