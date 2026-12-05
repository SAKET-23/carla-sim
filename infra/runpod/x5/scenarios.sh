#!/usr/bin/env bash
# X5 B7: S1 scenario runs on training seeds 0-9 for each condition (thermal off/on, unpainted/painted, LiDAR failure).
# Needs X7 Part A (families, S11 weather) and the run_scenario.py options named below, which do not exist yet: this is the plan
# as a script, to be finished in the B7 pre-check. Env: FAMILY (occluded_pedestrian), SEEDS (0 1 ... 9), CONDITIONS.
# Env: DATA (/workspace/datasets), MODELS (/workspace/models), LOGS (/workspace/logs), REPO (/workspace/carla-sim), X5_DRY=1 (print the plan, run nothing).
set -euo pipefail
# shellcheck disable=SC1090,SC1091
. "$(dirname "$0")/common.sh"

FAMILY=${FAMILY:-occluded_pedestrian}
SEEDS=${SEEDS:-0 1 2 3 4 5 6 7 8 9}
CONDITIONS=${CONDITIONS:-day_nothermal day_thermal night_nothermal night_thermal day_unpainted day_painted lidarfail_day lidarfail_night}
cond_args() { # CONDITION -> run_scenario.py options
  case "$1" in
    day_nothermal) echo "--weather day --thermal off" ;;
    day_thermal) echo "--weather day --thermal on" ;;
    night_nothermal) echo "--weather night --thermal off" ;;
    night_thermal) echo "--weather night --thermal on" ;;
    day_unpainted) echo "--weather day --paint none" ;;
    day_painted) echo "--weather day --paint scores" ;;
    lidarfail_day) echo "--weather day --lidar off --map-sources stereo" ;;
    lidarfail_night) echo "--weather night --lidar off --map-sources stereo" ;;
    *) die "unknown condition: $1" ;;
  esac
}
mkdir -p "$LOGS/x5_scenarios"
for cond in $CONDITIONS; do
  args=$(cond_args "$cond")
  for seed in $SEEDS; do
    # shellcheck disable=SC2086
    run python "$REPO/scripts/run_scenario.py" --backend carla --family "$FAMILY" --seed "$seed" --mode C \
      --out "$LOGS/x5_scenarios/$cond" --record "$LOGS/x5_scenarios/$cond/rec_$seed" $args
  done
done
