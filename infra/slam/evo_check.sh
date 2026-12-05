#!/usr/bin/env bash
# Cross-check eval/ate.py against evo (GPL-3): external CLI in its own Python 3.11 venv, never imported.
# Usage: bash infra/slam/evo_check.sh est.tum gt.tum   (no args: only create .venv-evo)
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ ! -x .venv-evo/bin/evo_ape ]; then
  uv venv --python 3.11 .venv-evo
  VIRTUAL_ENV=.venv-evo uv pip install evo==1.38.2
fi
[ $# -eq 2 ] || exit 0
echo "== evo_ape (trans_part, unaligned)"
.venv-evo/bin/evo_ape tum "$2" "$1" -r trans_part --no_warnings
echo "== evo_rpe (trans_part, 100 m)"
.venv-evo/bin/evo_rpe tum "$2" "$1" -r trans_part -d 100 -u m --all_pairs -t 0.005 --no_warnings
