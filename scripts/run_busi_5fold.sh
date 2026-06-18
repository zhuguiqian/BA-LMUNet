#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/busi_ba_lmunet.yaml}"

for fold in 0 1 2 3 4; do
  python train.py --config "$CONFIG" --fold "$fold"
done

