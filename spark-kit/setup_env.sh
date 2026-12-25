#!/usr/bin/env bash
# =============================================================================
# setup_env.sh  -  one-time Python environment for the CVIA'26 SPARK project
#                  on the ULHPC Iris cluster
#
# Run ONCE on the Iris access node (it only downloads and installs):
#     bash setup_env.sh
#
# Creates the micromamba environment "spark" (Python 3.11) with:
#   PyTorch + torchvision (CUDA 12.6 build), Ultralytics (YOLO / RT-DETR),
#   segmentation_models_pytorch, Albumentations, pycocotools + torchmetrics (mAP),
#   OpenCV (headless), pandas, matplotlib, tqdm, tensorboard.
#
# Why these choices
#  - ULHPC supports micromamba for personal environments. The Anaconda3/2020.11
#    module shown on the course slides ships a 2020-era Python, too old for
#    current PyTorch.
#  - Iris GPU nodes are NVIDIA V100s (Volta). CUDA 13 builds of PyTorch no
#    longer support Volta, so a CUDA 12.x wheel index is pinned here.
#    If gpu_test.sbatch reports a driver / CUDA mismatch, rerun with an older
#    build:   TORCH_CUDA=cu118 bash setup_env.sh
# =============================================================================
set -eo pipefail

ENV_NAME="${ENV_NAME:-spark}"
PY_VER="${PY_VER:-3.11}"
TORCH_CUDA="${TORCH_CUDA:-cu126}"          # cu126 (default) | cu128 | cu118
TORCH_INDEX="https://download.pytorch.org/whl/${TORCH_CUDA}"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v micromamba >/dev/null 2>&1; then
  cat <<'EOF'
micromamba is not installed yet. Install it once with the ULHPC-documented
command below, pressing Enter to accept every default:

    "${SHELL}" <(curl -L micro.mamba.pm/install.sh)

Then log out, log back in, and run this script again.
EOF
  exit 1
fi
eval "$(micromamba shell hook --shell bash)"

if micromamba env list | awk '{print $1}' | grep -x "$ENV_NAME" >/dev/null; then
  echo ">> Environment '$ENV_NAME' already exists, reusing it."
else
  echo ">> Creating environment '$ENV_NAME' (Python $PY_VER)"
  micromamba create -y -n "$ENV_NAME" -c conda-forge "python=$PY_VER" pip
fi
micromamba activate "$ENV_NAME"

python -m pip install --upgrade pip wheel

echo ">> Installing PyTorch + torchvision from $TORCH_INDEX (a few GB, takes several minutes)"
python -m pip install torch torchvision --index-url "$TORCH_INDEX"

echo ">> Installing project libraries"
python -m pip install ultralytics segmentation-models-pytorch albumentations \
    pycocotools torchmetrics pandas matplotlib tqdm tensorboard

# Ultralytics pulls opencv-python (needs libGL, often missing on HPC nodes) and
# Albumentations pulls opencv-python-headless. Both install the same "cv2"
# module and clash, so keep only the headless build.
python -m pip uninstall -y opencv-python opencv-python-headless >/dev/null 2>&1 || true
python -m pip install opencv-python-headless

echo ">> Checking imports (the access node has no GPU, that is expected here)"
python - <<'EOF'
import torch, torchvision, cv2, ultralytics, albumentations, pycocotools
import segmentation_models_pytorch as smp
print(f"torch {torch.__version__} (CUDA build {torch.version.cuda}) | torchvision {torchvision.__version__}")
print(f"ultralytics {ultralytics.__version__} | smp {smp.__version__} | "
      f"albumentations {albumentations.__version__} | opencv {cv2.__version__}")
if torch.version.cuda is None or not torch.version.cuda.startswith(("11.", "12.")):
    print("!! WARNING: this torch build is not CUDA 11/12 and will not run on Iris V100s.")
    print("!!          Rerun:  TORCH_CUDA=cu126 bash setup_env.sh")
EOF

micromamba clean --all --yes >/dev/null 2>&1 || true   # frees package cache (space + inodes) in $HOME

echo
echo "Done. Next:  sbatch gpu_test.sbatch   then read the gpu-test-<jobid>.out file it writes."
