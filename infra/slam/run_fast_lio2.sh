#!/usr/bin/env bash
# Usage: run_fast_lio2.sh BAG OUT_DIR (container carla-sim-slam-lio, see Dockerfile.lio)
set -euo pipefail
exec "$(dirname "$0")/_docker_run.sh" carla-sim-slam-lio in_lio.sh fast_lio2 "$1" "$2"
