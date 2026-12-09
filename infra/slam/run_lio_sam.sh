#!/usr/bin/env bash
# Usage: run_lio_sam.sh BAG OUT_DIR (container carla-sim-slam-lio, see Dockerfile.lio)
set -euo pipefail
exec "$(dirname "$0")/_docker_run.sh" carla-sim-slam-lio in_lio.sh lio_sam "$1" "$2"
