#!/usr/bin/env bash
# KISS-SLAM (MIT; KISS-ICP + MapClosures + pose graph) runs in the project venv (`slam` extra). Usage: run_kiss_slam.sh BAG GT_TUM OUT_DIR
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run python scripts/slam_benchmark.py --method kiss_slam --bag "$1" --gt "$2" --out "$3"
