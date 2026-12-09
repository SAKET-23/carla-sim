#!/usr/bin/env bash
# X0 A13: record one named capture sequence (configs/capture/sequences.yaml) as a rosbag2 under $BAG_ROOT/<name>.
# Usage: capture.sh <sequence> | --list      (run on the pod, repo at /workspace/carla-sim, ROS sourced)
# Starts CARLA, launches the stack for the sequence, records its topics, then writes bag_meta.json and sha256sums.
# Env: BAG_ROOT (/workspace/bags), CARLA_PORT (2000), PYTHON (python3), CAPTURE_STORAGE (rosbag2 storage id),
# CAPTURE_DRY=1 (print the plan, start and write nothing).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
PYTHON=${PYTHON:-python3}
if [ "${1:-}" = --list ]; then exec "$PYTHON" "$ROOT/scripts/bag_meta.py" --list; fi
SEQ=${1:?usage: capture.sh <sequence> | --list}
BAG_ROOT=${BAG_ROOT:-/workspace/bags}
PORT=${CARLA_PORT:-2000}
# mcap vs db3 is to confirm in X0 A14 step 3 (does `ros2 bag record --help` in the pod image list mcap); default mcap
STORAGE=${CAPTURE_STORAGE:-mcap}
BAG=$BAG_ROOT/$SEQ

get() { "$PYTHON" "$ROOT/scripts/bag_meta.py" --sequence "$SEQ" --get "$1"; }
TOWN=$(get town) RIG=$(get rig) SCENARIO=$(get scenario) SEED=$(get seed) WEATHER=$(get weather)
BG_V=$(get bg_vehicles) BG_W=$(get bg_walkers) TICKS=$(get max_ticks) ROUTE=$(get route)
GROUPS_CSV=$(get rig_groups | paste -sd, -)
TOPICS=()
while IFS= read -r t; do TOPICS+=("$t"); done < <(get topics)
# ros2 bag record -e takes a regex: topic names are literal except `*`, which is a glob
REGEX="^($(printf '%s\n' "${TOPICS[@]}" | sed 's/\*/.*/g' | paste -sd'|' -))\$"
ROUTES=$BAG_ROOT/$SEQ.routes.yaml

# an empty rig_groups (rig v1 sequences) is not a valid launch argument: pass it only when set
LAUNCH=(ros2 launch hybrid_av_bringup stack.launch.py sim:=carla "rig:=$RIG" ${GROUPS_CSV:+"rig_groups:=$GROUPS_CSV"} "town:=$TOWN"
  "scenario:=$SCENARIO" "seed:=$SEED" "weather:=$WEATHER" "bg_vehicles:=$BG_V" "bg_walkers:=$BG_W"
  "max_ticks:=$TICKS" "routes:=$ROUTES" foxglove:=false)
RECORD=(ros2 bag record -s "$STORAGE" -o "$BAG" -e "$REGEX")

if [ "${CAPTURE_DRY:-0}" = 1 ]; then
  echo "sequence: $SEQ  town: $TOWN  rig: $RIG  groups: $GROUPS_CSV  storage: $STORAGE"
  echo "route: $ROUTE"
  echo "topics:"
  printf '  %s\n' "${TOPICS[@]}"
  echo "carla: $ROOT/infra/runpod/start_carla.sh --port $PORT --town $TOWN"
  echo "launch: ${LAUNCH[*]}"
  echo "record: ${RECORD[*]}"
  echo "then: bag_meta.py $BAG --sequence $SEQ --storage $STORAGE; sha256sum of every file of $BAG into $BAG_ROOT/$SEQ.sha256"
  exit 0
fi

mkdir -p "$BAG_ROOT"
[ ! -e "$BAG" ] || { echo "capture: $BAG exists" >&2; exit 1; }
if [ "$ROUTE" = null ]; then echo "{}" > "$ROUTES"  # no entry: the simulator plans a spawn-point route on $TOWN
else echo "$ROUTE" | "$PYTHON" -c "import json,sys,yaml; yaml.safe_dump({'$SCENARIO': [json.load(sys.stdin)]}, sys.stdout)" > "$ROUTES"
fi

PIDS=()
cleanup() { for p in ${PIDS[@]+"${PIDS[@]}"}; do kill "$p" 2>/dev/null || true; done; "$ROOT/infra/runpod/stop_carla.sh" --port "$PORT" || true; }
trap cleanup EXIT

"$ROOT/infra/runpod/start_carla.sh" --port "$PORT" --town "$TOWN"
"${RECORD[@]}" > "$BAG_ROOT/$SEQ.record.log" 2>&1 &
PIDS+=($!)
sleep "${CAPTURE_RECORDER_WAIT_S:-5}"
kill -0 "${PIDS[0]}" 2>/dev/null || { echo "capture: recorder died at startup, see $BAG_ROOT/$SEQ.record.log" >&2; exit 1; }
"${LAUNCH[@]}"  # returns when the bridge reaches max_ticks (the launch shuts down with it)
kill -INT "${PIDS[0]}"  # SIGINT lets the recorder finalise the bag
wait "${PIDS[0]}" || true
PIDS=()
[ -f "$BAG/metadata.yaml" ] || { echo "capture: no $BAG/metadata.yaml, the recording failed" >&2; exit 1; }

"$PYTHON" "$ROOT/scripts/bag_meta.py" "$BAG" --sequence "$SEQ" --storage "$STORAGE"
(cd "$BAG" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$BAG_ROOT/$SEQ.sha256"  # beside the bag, not in it
echo "capture: $BAG done"
