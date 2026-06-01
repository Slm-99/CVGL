#!/usr/bin/env bash
# Sample4Geo on SUES-200 — 3-seed framework run.
# Per-height eval is auto-emitted by test.py (cache/per_height_mode{1,2}.json).
set -euo pipefail
export PATH=/home/anaconda3/envs/torchpy311/bin:$PATH
PY=/home/anaconda3/envs/torchpy311/bin/python

cd /mnt/my_disk/XmDemo/UAV_Localization

for SEED in 42 123 2024; do
    NAME=sample4geo_sues200_seed$SEED
    CKDIR=checkpoints/$NAME
    LAST_CKPT=$CKDIR/net_299.pth
    if [ -f $LAST_CKPT ]; then
        echo "[skip-train] $NAME already trained"
    else
        echo "===== Train seed=$SEED ====="
        $PY train.py --model sample4geo --dataset sues200 \
            --config configs/sample4geo_sues200.yaml --seed $SEED --name $NAME 2>&1 | tee /tmp/s4g_sues_train_seed${SEED}.log
    fi

    echo "===== Eval D2S seed=$SEED ====="
    $PY test.py --model sample4geo --dataset sues200 \
        --checkpoint $LAST_CKPT \
        --test_dir ./data/SUES-200/test \
        --h 384 --w 384 --batchsize 64 --mode 2 2>&1 | tee /tmp/s4g_sues_seed${SEED}_d2s.log
    # archive per-height JSON to results dir
    mkdir -p results/_per_height
    if [ -f cache/per_height_mode2.json ]; then
        cp cache/per_height_mode2.json results/_per_height/sample4geo_sues200_seed${SEED}_d2s_height.json
    fi

    echo "===== Eval S2D seed=$SEED ====="
    $PY test.py --model sample4geo --dataset sues200 \
        --checkpoint $LAST_CKPT \
        --test_dir ./data/SUES-200/test \
        --h 384 --w 384 --batchsize 64 --mode 1 2>&1 | tee /tmp/s4g_sues_seed${SEED}_s2d.log
    if [ -f cache/per_height_mode1.json ]; then
        cp cache/per_height_mode1.json results/_per_height/sample4geo_sues200_seed${SEED}_s2d_height.json
    fi
done

echo "===== DONE ====="
