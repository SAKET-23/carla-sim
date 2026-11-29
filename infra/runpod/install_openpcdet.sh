#!/usr/bin/env bash
# Build the OpenPCDet training venv on the network volume (image-and-bootstrap.md section 5). Phase G3 only.
# Built on the pod because its CUDA ops must be compiled for the actual GPU architecture.
set -euo pipefail

mkdir -p /workspace/logs
exec > >(tee -a "/workspace/logs/install_openpcdet-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
die() { echo "install_openpcdet: $*" >&2; exit 1; }

VENV=/workspace/venvs/pcdet
SRC=/workspace/venvs/src
# Pinned commits: newest master at implementation time (2026-11-19)
PCDET_COMMIT=233f849829b6ac19afb8af8837a0246890908755
# The pcdet venv is separate from /opt/venv (cu130 torch): OpenPCDet's CUDA ops compile with nvcc 12.9, which
# refuses a cu130 torch. 2.14.1 is not on the cu129 index; 2.13.0 is the newest there (checked 2026-11-29).
TORCH_VER="${TORCH_VER:-2.13.0}"
TORCHVISION_VER="${TORCHVISION_VER:-0.28.0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu129}"
# ECC-28: spconv-cu126 wheels run on any CUDA 12.x runtime; override with SPCONV_PKG
SPCONV_PKG="${SPCONV_PKG:-spconv-cu126}"

export PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"  # login shells lack the CUDA bin dir
command -v nvcc > /dev/null || die "nvcc not found (the image's CUDA devel base provides it)"
mkdir -p "$SRC"

# 1-2. venv (idempotent), torch + torchvision from the cu129 index (matches nvcc 12.9), spconv
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python /usr/bin/python3.10
export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"
unset UV_PROJECT_ENVIRONMENT PYTHONPATH  # carla-sim.env puts /opt/venv (cu130 torch) on PYTHONPATH; it would shadow this venv
printf 'torch==%s+cu129\ntorchvision==%s+cu129\n' "$TORCH_VER" "$TORCHVISION_VER" > "$VENV/torch-constraints.txt"
uv pip install --index-url "$TORCH_INDEX" "torch==$TORCH_VER" "torchvision==$TORCHVISION_VER"
uv pip install "numpy<2" "$SPCONV_PKG"

# 3. OpenPCDet at the pinned commit; setup.py develop was removed in setuptools 80
if [ ! -d "$SRC/OpenPCDet" ]; then
  git clone https://github.com/open-mmlab/OpenPCDet "$SRC/OpenPCDet"
fi
git -C "$SRC/OpenPCDet" checkout "$PCDET_COMMIT"
uv pip install "setuptools<80" wheel
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
[ -n "$CAP" ] || die "cannot read the GPU compute capability (nvidia-smi)"
# re-pin torch so requirements.txt cannot replace the cu129 build
uv pip install -c "$VENV/torch-constraints.txt" --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match \
  -r "$SRC/OpenPCDet/requirements.txt"
python -c "import torch; assert torch.version.cuda.startswith('12.9'), torch.version.cuda"
(cd "$SRC/OpenPCDet" && TORCH_CUDA_ARCH_LIST="$CAP" python setup.py develop)

# 4. smoke test
python -c "import pcdet; from pcdet.ops.iou3d_nms import iou3d_nms_utils; print('pcdet ok')"

echo "OpenPCDet venv ready: $VENV"
