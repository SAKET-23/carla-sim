#!/usr/bin/env bash
# Build and install acados v0.6.1 in-tree at $HOME/.local/acados (outside the repo), then
# install its Python interface into the venv (run from anywhere; Mac host or Humble container).
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC="$HOME/.local/acados"
[ -d "$SRC" ] || git clone https://github.com/acados/acados.git --branch v0.6.1 --recursive "$SRC"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$SRC/build" --target install -j4
[ "$(uname -s)" = Darwin ] && unset VIRTUAL_ENV  # host: the worktree .venv, not an inherited one
uv pip install --no-deps -e "$SRC/interfaces/acados_template"  # its metadata caps casadi<=3.8.1; we keep the pinned 3.8.2
uv pip install cython deprecated wrapt
# t_renderer: the version acados expects, the asset for this platform
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) PLAT=osx-arm64 ;;
  Darwin-x86_64) PLAT=osx-amd64 ;;
  Linux-aarch64) PLAT=linux-arm64 ;;
  Linux-x86_64) PLAT=linux-amd64 ;;
  *) echo "unsupported platform" >&2; exit 1 ;;
esac
TERA=$(grep -Eo "TERA_DEFAULT_VERSION = .[0-9.]+" "$SRC/interfaces/acados_template/acados_template/utils.py" | grep -Eo "[0-9.]+$")
mkdir -p "$SRC/bin"
curl -fsSL -o "$SRC/bin/t_renderer" "https://github.com/acados/tera_renderer/releases/download/v$TERA/t_renderer-v$TERA-$PLAT"
chmod +x "$SRC/bin/t_renderer"
LIBVAR=LD_LIBRARY_PATH; [ "$(uname -s)" = Darwin ] && LIBVAR=DYLD_LIBRARY_PATH
echo "export ACADOS_SOURCE_DIR=$SRC"
echo "export $LIBVAR=$SRC/lib:\${$LIBVAR:-}"
[ "$(uname -s)" = Darwin ] && echo "# if cc fails with 'tapi error': export SDKROOT=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
