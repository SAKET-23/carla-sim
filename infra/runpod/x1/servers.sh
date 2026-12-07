#!/usr/bin/env bash
# X1 A9: start K CARLA servers on ports 2000+1000*i (TM port = port+6000), wait for readiness, print "2000,3000,...".
# Usage: servers.sh K      Env: MAX_K (3, the B0-measured limit), X1_DRY=1 (print the plan only).
set -euo pipefail
K=${1:?usage: servers.sh K}
MAX_K=${MAX_K:-3}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "$K" in '' | *[!0-9]*) echo "servers: K must be a positive integer, got $K" >&2; exit 1 ;; esac
if [ "$K" -lt 1 ] || [ "$K" -gt "$MAX_K" ]; then echo "servers: K=$K is outside 1..$MAX_K (the measured limit, B0)" >&2; exit 1; fi
PORTS=()
for ((i = 0; i < K; i++)); do
  port=$((2000 + 1000 * i)); PORTS+=("$port")
  if [ "${X1_DRY:-0}" = 1 ]; then echo "dry: start_carla.sh --port $port (CARLA_TM_PORT=$((port + 6000)))"; continue; fi
  bash "$HERE/../start_carla.sh" --port "$port" >&2 # start_carla.sh waits for the client connection and runs CARLA as user carla
done
(IFS=,; echo "${PORTS[*]}")
