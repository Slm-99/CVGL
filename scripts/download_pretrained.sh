#!/bin/bash
# download_pretrained.sh
# Downloads all required pretrained weights for baseline models.
# Run this once before training.

set -e
mkdir -p pretrained

echo "========================================"
echo "Downloading pretrained weights"
echo "========================================"

# ── 1. ViT-S/16 (used by 7 models) ───────────────────────────────────────────
VIT_FILE="pretrained/vit_small_p16_224-15ec54c9.pth"
if [ -f "$VIT_FILE" ]; then
    echo "[skip] $VIT_FILE already exists"
else
    echo "[download] ViT-S/16 weights (~82 MB)..."
    wget -q --show-progress \
        "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/vit_small_p16_224-15ec54c9.pth" \
        -O "$VIT_FILE"
    echo "[done] $VIT_FILE"
fi

# ── 2. ResNet-50 (used by LPN) ────────────────────────────────────────────────
RESNET_FILE="pretrained/resnet50-19c8e357.pth"
if [ -f "$RESNET_FILE" ]; then
    echo "[skip] $RESNET_FILE already exists"
else
    echo "[download] ResNet-50 weights (~98 MB)..."
    wget -q --show-progress \
        "https://download.pytorch.org/models/resnet50-19c8e357.pth" \
        -O "$RESNET_FILE"
    echo "[done] $RESNET_FILE"
fi

# ── 3. ConvNeXt-Base via timm (MCCG) ─────────────────────────────────────────
# timm downloads automatically on first use; this just pre-caches it.
echo "[info] ConvNeXt-Base (MCCG) will be auto-downloaded by timm on first run."
echo "       If offline, install timm first: pip install timm"

echo ""
echo "========================================"
echo "All weights ready in ./pretrained/"
ls -lh pretrained/
echo "========================================"
