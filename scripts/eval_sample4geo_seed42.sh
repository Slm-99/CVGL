#!/usr/bin/env bash
# Validate the sample4geo adaptation against the RefPaperMethod baseline.
# Runs test.py for D2S (mode=2) and S2D (mode=1) on University-1652.

set -euo pipefail

PY=/home/anaconda3/envs/torchpy311/bin/python
export PATH=/home/anaconda3/envs/torchpy311/bin:$PATH

CKPT_DIR=/mnt/my_disk/XmDemo/UAV_Localization/checkpoints/sample4geo_university_seed42
CKPT=$CKPT_DIR/net_053.pth

cd /mnt/my_disk/XmDemo/UAV_Localization

if [ ! -f "$CKPT" ]; then
    echo "checkpoint not found: $CKPT"
    ls "$CKPT_DIR" || true
    exit 1
fi

echo "=== D2S (drone -> satellite, mode=2) ==="
$PY test.py --model sample4geo --dataset university \
    --checkpoint "$CKPT" \
    --test_dir ./data/University-Release/test \
    --h 384 --w 384 --batchsize 64 \
    --mode 2 2>&1 | tee /tmp/s4g_seed42_d2s.log

echo
echo "=== S2D (satellite -> drone, mode=1) ==="
$PY test.py --model sample4geo --dataset university \
    --checkpoint "$CKPT" \
    --test_dir ./data/University-Release/test \
    --h 384 --w 384 --batchsize 64 \
    --mode 1 2>&1 | tee /tmp/s4g_seed42_s2d.log
