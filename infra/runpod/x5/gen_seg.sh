#!/usr/bin/env bash
# X5 B3: regenerate the segmentation dataset (weather schedule, 50 walkers, 6 cyclists). Usage: gen_seg.sh dryrun|full
# One server on port 2000, towns in chain order. test_wx (300 Town10HD night/rain frames) is NOT generated here:
# gen_seg_dataset.py has no weather-only option yet (open item for the B3 review).
# Env: DATA (/workspace/datasets), MODELS (/workspace/models), LOGS (/workspace/logs), REPO (/workspace/carla-sim), X5_DRY=1 (print the plan, run nothing).
set -euo pipefail
# shellcheck disable=SC1090,SC1091
. "$(dirname "$0")/common.sh"

Q=${CARLA_QUALITY:-Low}
gen() { # TOWN SPLIT FRAMES OUT
  run python "$REPO/scripts/gen_seg_dataset.py" --towns "$1" --frames-per-town "$3" --split "$2" --out "$4" \
    --quality "$Q" --walkers 50 --walker-radius 8,45 --cyclists 6 --regen-config "$REPO/configs/perception/dataset_regen.yaml"
}
case "${1:-}" in
  dryrun) run "$REPO/infra/runpod/start_carla.sh" --quality "$Q"; gen Town03_Opt train 40 "$DATA/seg_dryrun" ;;
  full)
    trap '"$REPO/infra/runpod/stop_carla.sh" --all > /dev/null 2>&1 || true' EXIT
    run "$REPO/infra/runpod/start_carla.sh" --quality "$Q"
    for t in Town01_Opt Town03_Opt Town04_Opt Town05_Opt; do gen "$t" train 1500 "$DATA/seg"; done
    gen Town02_Opt val 800 "$DATA/seg"
    gen Town10HD_Opt test 1000 "$DATA/seg"
    echo "NOTE: test_wx not generated (no weather-only option in gen_seg_dataset.py)"
    ;;
  *) die "usage: gen_seg.sh dryrun|full" ;;
esac
