#!/usr/bin/env bash
# G3: record showcase episodes (rendered chase + bird's-eye cameras) with the expert + calibrated Model 3 flags.
# Usage: record_showcase.sh <carla_port> [tm_port]   (CARLA must already run with rendering, i.e. no -RenderOffScreen off)
# Output: /workspace/runs/showcase/<name>/{chase,bev}/*.jpg, frames.csv, trace.npz, metrics.json
# Cost: cameras + JPEG encode make a tick several times slower than mode A (see run_scenario.py --record); a ~85 s
# route is ~1700 ticks. Encode on the Mac: scripts/make_video.py --run <dir> --out <name>.mp4
set -euo pipefail

PORT=${1:?usage: record_showcase.sh <carla_port> [tm_port]}
export CARLA_PORT=$PORT CARLA_TM_PORT=${2:-$((PORT + 6000))}
REPO=${G3_REPO:-/workspace/carla-sim}
OUT=${SHOWCASE_OUT:-/workspace/runs/showcase}
cd "$REPO"
VEH=(--vehicle configs/vehicle/carla_model3.yaml --longitudinal-map configs/vehicle/carla_model3_longitudinal.yaml
  --reference-config configs/reference/carla_reference.yaml)

rec() { # name, then run_scenario.py args
  local name=$1; shift
  /opt/venv/bin/python scripts/run_scenario.py --backend carla --source expert "${VEH[@]}" \
    --record "$OUT/$name" --record-views chase,bev --out "$OUT/_runs" "$@" || echo "FAILED: $name" >&2
}

rec nominal_route0 --family nominal --route-index 0
rec nominal_route5 --family nominal --route-index 5
rec wet_curve --family wet_curve
rec merge_deadlock --family merge_deadlock
rec town10hd_route0 --family nominal --route-set town10hd --route-index 0
echo "done: $OUT"
