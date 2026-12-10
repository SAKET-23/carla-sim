#!/usr/bin/env bash
# Usage: run_rtabmap_lidar.sh BAG OUT_DIR (container carla-sim-slam-visual, see Dockerfile.visual)
set -euo pipefail
exec "$(dirname "$0")/_docker_run.sh" carla-sim-slam-visual in_visual.sh rtabmap_lidar "$1" "$2"
