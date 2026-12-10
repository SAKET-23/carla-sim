#!/usr/bin/env bash
# _docker_run.sh IMAGE SCRIPT METHOD BAG OUT: run one SLAM program in its container on a ROS 2 bag; results (raw.tum, traj.tum, maps, cpu.txt) land in OUT.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$5"
exec docker run --rm --platform linux/arm64 -v "$(cd "$5" && pwd)":/out -v "$HERE":/opt/slam:ro -v "$(cd "$4" && pwd)":/bag:ro \
  -e RATE="${RATE:-1.0}" "$1" bash "/opt/slam/$2" "$3"
