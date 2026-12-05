#!/usr/bin/env bash
# X5 B2: regenerate the detection dataset with images, 50 walkers in the 8-45 m ring and 6 cyclists. Usage: gen_det.sh dryrun|full
#   dryrun: 100 Town03_Opt frames with 20 BEV PNGs (the gate: >= 60 Pedestrian boxes).
#   full: x0/regen_detection.sh (two-server chain, ports 2000/4000, merge, prepare_pcdet) with the new flags, then check_split_stats.
# Env: DATA (/workspace/datasets), MODELS (/workspace/models), LOGS (/workspace/logs), REPO (/workspace/carla-sim), X5_DRY=1 (print the plan, run nothing).
set -euo pipefail
# shellcheck disable=SC1090,SC1091
. "$(dirname "$0")/common.sh"

FLAGS="--images --walkers 50 --walker-radius 8,45 --cyclists 6 --regen-config configs/perception/dataset_regen.yaml"
case "${1:-}" in
  dryrun)
    mkdir -p "$LOGS"
    run "$REPO/infra/runpod/start_carla.sh" --quality "${CARLA_QUALITY:-Low}"
    # shellcheck disable=SC2086
    run python "$REPO/scripts/gen_detection_dataset.py" --towns Town03_Opt --frames-per-town 100 --split train \
      --out "$DATA/det_dryrun" --render-check 20 $FLAGS
    n=$(grep -h Pedestrian "$DATA"/det_dryrun/labels/*.txt 2> /dev/null | wc -l || true)
    n=${n// /}
    [ "$DRY" = 1 ] || { echo "Pedestrian boxes in 100 frames: $n"; [ "$n" -ge 60 ] || die "$n < 60 (raise --walkers to 60 or narrow the ring)"; }
    ;;
  full)
    REGEN_OUT="$DATA/det" REGEN_PARTS="$DATA/det_parts" REGEN_EXTRA_ARGS="$FLAGS" REGEN_DRY="$DRY" \
      bash "$REPO/infra/runpod/x0/regen_detection.sh"
    run python "$REPO/scripts/check_split_stats.py" --stats "$DATA/det/split_stats.txt" \
      --config "$REPO/configs/perception/dataset_regen.yaml"
    ;;
  *) die "usage: gen_det.sh dryrun|full" ;;
esac
