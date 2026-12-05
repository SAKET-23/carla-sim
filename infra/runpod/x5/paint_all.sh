#!/usr/bin/env bash
# X5 B5 step 2: paint the detection dataset with the new segmenter (scores, depth gate) into det_scores, then build the 13-column
# infos and gt database. Refuses while CARLA runs. --mode oracle is deferred to stage 2 (MODE=oracle).
# Env: DATA (/workspace/datasets), MODELS (/workspace/models), LOGS (/workspace/logs), REPO (/workspace/carla-sim), X5_DRY=1 (print the plan, run nothing).
set -euo pipefail
# shellcheck disable=SC1090,SC1091
. "$(dirname "$0")/common.sh"

refuse_with_carla
pgrep -f CarlaUE4 && exit 1
MODE=${MODE:-scores}
SEG_CFG=${SEG_CFG:-$REPO/configs/perception/segmentation_x5.yaml}
OUT=$DATA/det_$MODE
mkdir -p "$LOGS"
run python "$REPO/scripts/paint_dataset.py" --data "$DATA/det" --mode "$MODE" --depth-gate --seg-config "$SEG_CFG" --out "$OUT"
run python "$REPO/scripts/prepare_pcdet.py" --data "$OUT" --num-features 13
