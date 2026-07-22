#!/usr/bin/env bash
# download_data.sh — Pull PIILO + synthetic augmentation into data/raw/
#
# Prerequisites:
#   1. pip install kaggle
#   2. Place your Kaggle API token at ~/.kaggle/kaggle.json  (chmod 600)
#   3. Accept the competition rules at:
#      https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/rules
#
# Usage:
#   bash scripts/download_data.sh [DATA_DIR]
#   DATA_DIR defaults to ./data

set -euo pipefail

DATA_DIR="${1:-./data}"
PIILO_DIR="$DATA_DIR/raw/piilo"
SYNTH_DIR="$DATA_DIR/raw/synthetic"

mkdir -p "$PIILO_DIR" "$SYNTH_DIR"

echo "=== [1/2] Downloading PIILO (real data, CC BY 4.0) ==="
kaggle competitions download \
    -c pii-detection-removal-from-educational-data \
    -p "$PIILO_DIR"
unzip -o "$PIILO_DIR/pii-detection-removal-from-educational-data.zip" -d "$PIILO_DIR"
echo "PIILO downloaded to $PIILO_DIR"

echo ""
echo "=== [2/2] Downloading synthetic augmentation ==="
#Kaggle dataset (same BIO schema as PIILO)
kaggle datasets download \
    -d alejopaullier/pii-external-dataset \
    -p "$SYNTH_DIR"
unzip -o "$SYNTH_DIR/pii-external-dataset.zip" -d "$SYNTH_DIR"
echo "Synthetic data downloaded to $SYNTH_DIR"

echo ""
echo "Done. Verify nothing is staged: git status -- data/"
