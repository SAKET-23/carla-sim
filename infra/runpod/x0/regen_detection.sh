#!/usr/bin/env bash
# X0 A18 / B4: regenerate the G3 detection dataset (the pod volume that held it is gone). Two CARLA servers, one town chain each:
# port 2000 Town01 train, Town03 train, Town02 val; port 4000 Town04 train, Town05 train, Town10HD test (6400 + 800 + 1000 frames).
# Then merge_dataset_parts.py --kind det and prepare_pcdet.py. The data is a fresh draw, not the original frames.
# Env: REGEN_TOWNS (comma list, limits the chain), REGEN_DRY=1 (print the plan, start nothing), REGEN_EXTRA_ARGS (appended to every
# gen_detection_dataset.py call, default empty), REGEN_OUT (/workspace/datasets/det), REGEN_PARTS (/workspace/datasets/det_parts),
# REGEN_REPO (/workspace/carla-sim).
set -euo pipefail

OUT=${REGEN_OUT:-/workspace/datasets/det}
PARTS=${REGEN_PARTS:-/workspace/datasets/det_parts}
REPO=${REGEN_REPO:-/workspace/carla-sim}
DRY=${REGEN_DRY:-0}
read -r -a EXTRA <<< "${REGEN_EXTRA_ARGS:-}"
IFS=, read -r -a ONLY <<< "${REGEN_TOWNS:-}"

# port|town|split|frames, in chain order
CHAIN=(
  "2000|Town01_Opt|train|1600" "2000|Town03_Opt|train|1600" "2000|Town02_Opt|val|800"
  "4000|Town04_Opt|train|1600" "4000|Town05_Opt|train|1600" "4000|Town10HD_Opt|test|1000"
)

wanted() { # TOWN: true when REGEN_TOWNS is empty or lists it
  [ ${#ONLY[@]} -eq 0 ] && return 0
  local t
  for t in "${ONLY[@]}"; do [ "$t" = "$1" ] && return 0; done
  return 1
}

gen_cmd() { # PORT TOWN SPLIT FRAMES -> CMD; own traffic-manager port per server (both default to 8000 and clash); extra args last so they override the defaults (bash 3.2: guard the empty array)
  CMD=(env CARLA_TM_PORT=$(($1 + 6000)) python "$REPO/scripts/gen_detection_dataset.py" --towns "$2" --frames-per-town "$4" --split "$3"
    --out "$PARTS/p$1" --port "$1" --seed 0 --stride 10 --warmup 50 --vehicles 30 --walkers 40
    ${EXTRA[@]+"${EXTRA[@]}"})
}

run_chain() { # PORT: this port's towns, in order
  local row p t s n
  for row in "${CHAIN[@]}"; do
    IFS='|' read -r p t s n <<< "$row"
    if [ "$p" = "$1" ] && wanted "$t"; then
      gen_cmd "$p" "$t" "$s" "$n"
      "${CMD[@]}"
    fi
  done
}

MERGE=(python "$REPO/scripts/merge_dataset_parts.py" --kind det --parts "$PARTS/p2000" "$PARTS/p4000" --out "$OUT")
PREP=(python "$REPO/scripts/prepare_pcdet.py" --data "$OUT")

if [ "$DRY" = 1 ]; then
  for row in "${CHAIN[@]}"; do
    IFS='|' read -r p t s n <<< "$row"
    if wanted "$t"; then gen_cmd "$p" "$t" "$s" "$n"; echo "dry: ${CMD[*]}"; fi
  done
  echo "dry: ${MERGE[*]}"
  echo "dry: ${PREP[*]}"
  exit 0
fi

mkdir -p "$PARTS/p2000" "$PARTS/p4000"
trap '"$REPO/infra/runpod/stop_carla.sh" --all > /dev/null 2>&1 || true' EXIT
for port in 2000 4000; do "$REPO/infra/runpod/start_carla.sh" --quality Low --port "$port"; done
run_chain 2000 & p1=$!
run_chain 4000 & p2=$!
wait "$p1"
wait "$p2"
"${MERGE[@]}"
"${PREP[@]}"
