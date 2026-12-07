#!/usr/bin/env bash
# X5 B4: retrain the segmenter (run d: --aug strong) or evaluate baseline and run d with confusion and gap report.
# Usage: train_seg.sh train|eval. Refuses while CARLA runs.
# Env: DATA (/workspace/datasets), MODELS (/workspace/models), LOGS (/workspace/logs), REPO (/workspace/carla-sim), X5_DRY=1 (print the plan, run nothing).
set -euo pipefail
# shellcheck disable=SC1090,SC1091
. "$(dirname "$0")/common.sh"

refuse_with_carla
pgrep -f CarlaUE4 && exit 1
CFG=$REPO/configs/perception/segmentation.yaml
mkdir -p "$LOGS"
case "${1:-}" in
  train)
    run python "$REPO/scripts/train_segmenter.py" --config "$CFG" --data "$DATA/seg" --out "$MODELS/seg_d" \
      --aug strong --epochs 120 --init "${SEG_INIT:-none}" 2>&1 | tee "$LOGS/x5_train_seg_d.log"
    ;;
  eval)
    for run_dir in seg_g3 seg_d; do
      for split in test test_wx; do
        run python "$REPO/scripts/train_segmenter.py" --config "$CFG" --data "$DATA/seg" --out "$MODELS/$run_dir" --eval --split "$split"
        run python "$REPO/scripts/seg_gap_report.py" --per-frame "$REPO/results/carla/g3/segmentation/test_town10hd_per_frame_iou.csv" \
          --hist "$DATA/seg/hist_train.json" --confusion "$MODELS/$run_dir/eval_$split.json" \
          --out "$LOGS/x5_gap_${run_dir}_$split.md"
      done
    done
    ;;
  *) die "usage: train_seg.sh train|eval" ;;
esac
