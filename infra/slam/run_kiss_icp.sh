#!/usr/bin/env bash
# KISS-ICP (MIT) runs in the project venv (`slam` extra, added in A5). Usage: run_kiss_icp.sh BAG GT_TUM OUT_DIR
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run python scripts/slam_benchmark.py --method kiss_icp --bag "$1" --gt "$2" --out "$3"
