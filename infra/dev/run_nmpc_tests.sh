#!/usr/bin/env bash
# Run pytest args with acados on the Mac host if it imports there, else in the Humble container.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ACADOS_SOURCE_DIR="${ACADOS_SOURCE_DIR:-$HOME/.local/acados}"
export DYLD_LIBRARY_PATH="$HOME/.local/acados/lib:${DYLD_LIBRARY_PATH:-}"
# generated solvers are compiled with `cc`; the Command Line Tools SDK can be newer than Xcode's ld reads
SDK=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
[ -d "$SDK" ] && export SDKROOT="${SDKROOT:-$SDK}"
if uv run --extra nmpc python -c "import acados_template" 2>/dev/null; then
  exec uv run --extra nmpc pytest "$@"
fi
docker run --rm -v "$PWD":/ws -w /ws carla-sim-ros-dev bash -c '
set -eo pipefail
source /opt/ros/humble/setup.bash
export ACADOS_SOURCE_DIR=$HOME/.local/acados LD_LIBRARY_PATH=$HOME/.local/acados/lib:${LD_LIBRARY_PATH:-}
uv pip install -e . --no-deps
python -m pytest -m ros "$@"
' bash "$@"
