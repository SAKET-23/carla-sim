#!/usr/bin/env bash
# X0 A17 / B2: rig and capture-mode checks on the pod. Usage: rig_check.sh [case ...]   (default: all)
# Cases: lidar imu radar_range radar_sign height geolocation semantic (CARLA probes, scripts/rig_check_probe.py) and
# ladder (ticks/s through the ROS bridge per sensor profile, bridge result file with phase_summary per row).
# Writes $OUT_DIR/<case>.json, $OUT_DIR/ladder/<profile>.json, geolocation_pairs.json and table.md. A failing case or row gets
# `error=<reason>` in its file and the run continues (code is never edited on the pod).
# Env: OUT_DIR (/workspace/x0/rig_check), RC_REPO (/workspace/carla-sim), TOWN (Town03_Opt), LADDER_TICKS (200),
# LADDER_TIMEOUT_S (300), RIG_CHECK_DRY=1 (print the plan; start nothing, write nothing).
set -euo pipefail

OUT_DIR=${OUT_DIR:-/workspace/x0/rig_check}
REPO=${RC_REPO:-/workspace/carla-sim}
TOWN=${TOWN:-Town03_Opt}
TICKS=${LADDER_TICKS:-200}
TIMEOUT=${LADDER_TIMEOUT_S:-300}
DRY=${RIG_CHECK_DRY:-0}
PODS=$REPO/infra/runpod
CASES=("$@")
[ ${#CASES[@]} -gt 0 ] || CASES=(lidar imu radar_range radar_sign height geolocation semantic ladder)

# profile|rig|groups ("none" is no group: a sensorless v2 bridge); v2 rows are base plus one group
LADDER=(
  "none|v2|none" "v1_full|v1|" "v2_base|v2|base" "v2_stereo|v2|base,stereo" "v2_labels|v2|base,labels"
  "v2_nav|v2|base,nav" "v2_radars|v2|base,radars" "v2_full|v2|" "slam_capture|slam_capture|"
)

err_json() { python3 -c 'import json,sys; print(json.dumps({"pass": False, "error": sys.argv[1]}))' "$1" > "$2"; }

fresh_carla() { # stop, then start CARLA on $TOWN; nonzero when it does not come up
  "$PODS/stop_carla.sh" > /dev/null 2>&1 || true
  "$PODS/start_carla.sh" --quality Low --town "$TOWN" > "$OUT_DIR/carla.log" 2>&1
}

run_probe() { # CASE
  local f=$OUT_DIR/$1.json
  python3 "$REPO/scripts/rig_check_probe.py" --case "$1" --out "$f" || true
  [ -s "$f" ] || err_json "probe produced no file" "$f"
  if [ "$1" = geolocation ]; then
    python3 -c 'import json,sys; json.dump(json.load(open(sys.argv[1]))["pairs"], open(sys.argv[2], "w"), indent=2)' \
      "$f" "$OUT_DIR/geolocation_pairs.json" 2> /dev/null || true
  fi
}

run_ladder_row() { # PROFILE RIG GROUPS
  local f=$OUT_DIR/ladder/$1.json
  rm -f "$f"
  if ! fresh_carla; then err_json "start_carla failed" "$f"; return 0; fi
  timeout "$TIMEOUT" ros2 launch hybrid_av_bringup stack.launch.py sim:=carla "rig:=$2" ${3:+"rig_groups:=$3"} "town:=$TOWN" \
    "seed:=0" "max_ticks:=$TICKS" "result_path:=$f" foxglove:=false > "$OUT_DIR/ladder/$1.log" 2>&1 || true
  [ -s "$f" ] || err_json "no result file (see ladder/$1.log)" "$f"
}

WS_SETUP=$REPO/ros2_ws/install/setup.bash # the repo workspace (hybrid_av_bringup); the image only has /opt/ros and /opt/kiss_ws

if [ "$DRY" = 1 ]; then
  for c in "${CASES[@]}"; do
    if [ "$c" = ladder ]; then
      for row in "${LADDER[@]}"; do IFS='|' read -r p r g <<< "$row"; echo "dry: ladder $p rig:=$r rig_groups:=$g ticks=$TICKS"; done
    else echo "dry: case $c -> $OUT_DIR/$c.json"; fi
  done
  case " ${CASES[*]} " in *" ladder "*) echo "dry: source $WS_SETUP" ;; esac
  exit 0
fi

case " ${CASES[*]} " in *" ladder "*)
  [ -f "$WS_SETUP" ] || { echo "rig_check: $WS_SETUP missing; colcon build the repo workspace first (cd $REPO/ros2_ws && colcon build)" >&2; exit 2; }
  set +u # ROS setup scripts read unset variables
  # shellcheck disable=SC1090
  . "$WS_SETUP"
  set -u
  ;;
esac

mkdir -p "$OUT_DIR/ladder"
probes=()
for c in "${CASES[@]}"; do [ "$c" = ladder ] || probes+=("$c"); done
if [ ${#probes[@]} -gt 0 ]; then
  if fresh_carla; then
    for c in "${probes[@]}"; do run_probe "$c"; done
  else
    for c in "${probes[@]}"; do err_json "start_carla failed (see carla.log)" "$OUT_DIR/$c.json"; done
  fi
fi
for c in "${CASES[@]}"; do
  [ "$c" = ladder ] || continue
  for row in "${LADDER[@]}"; do IFS='|' read -r p r g <<< "$row"; run_ladder_row "$p" "$r" "$g"; done
done
"$PODS/stop_carla.sh" > /dev/null 2>&1 || true
python3 "$REPO/scripts/rig_check_report.py" --in "$OUT_DIR" --out "$OUT_DIR/table.md"
cat "$OUT_DIR/table.md"
