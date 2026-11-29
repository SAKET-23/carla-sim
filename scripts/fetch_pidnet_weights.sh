#!/usr/bin/env bash
# Fetch the ImageNet-pretrained PIDNet-S weights (upstream Google Drive; links are often dead).
# On failure train from scratch instead: train_segmenter.py --init none. Weights are never committed.
# (Cityscapes-pretrained weights are non-commercial; this script only fetches the ImageNet ones.)
set -euo pipefail
DEST="${1:-/workspace/models/pretrained}"
FILE_ID=1hIBp_8maRr60-B3PF0NVtaA6TYBvO4y-  # PIDNet_S_ImageNet.pth.tar, XuJiacong/PIDNet README
mkdir -p "$DEST"
command -v gdown > /dev/null || pip install gdown
if ! gdown "https://drive.google.com/uc?id=$FILE_ID" -O "$DEST/PIDNet_S_ImageNet.pth.tar" || \
   [ ! -s "$DEST/PIDNet_S_ImageNet.pth.tar" ]; then
  rm -f "$DEST/PIDNet_S_ImageNet.pth.tar"
  echo "fetch_pidnet_weights: download failed (Drive link dead or quota exceeded)." >&2
  echo "Get PIDNet_S_ImageNet.pth.tar manually into $DEST, or run train_segmenter.py --init none." >&2
  exit 1
fi
echo "saved $DEST/PIDNet_S_ImageNet.pth.tar"
