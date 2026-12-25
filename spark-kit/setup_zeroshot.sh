#!/usr/bin/env bash
# =============================================================================
# setup_zeroshot.sh  -  adds the zero-shot libraries to the existing "spark" environment
#
# Run ONCE on the Iris access node, from the kit folder (it only downloads and installs):
#     cd ~/spark-kit && bash setup_zeroshot.sh
#
# Installs into the same environment as the YOLO / U-Net baselines, without touching PyTorch:
#   transformers 5.x   Grounding DINO, OWLv2, SAM 2.1, SAM 3, CLIP, SigLIP 2 (SAM 3 needs >= 5.0)
#   scikit-learn       few-shot linear probe in zs_classify.py
#   ultralytics CLIP   tokenizer the YOLOE text prompts need (Ultralytics would otherwise try to install it
#                      at run time, which fails on GPU nodes without internet)
# Then run:  python fetch_zeroshot_weights.py
# =============================================================================
set -eo pipefail

ENV_NAME="${ENV_NAME:-spark}"
export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME' (run setup_env.sh first)"; exit 1; }

echo ">> Checking the existing PyTorch build"
python - <<'EOF'
import sys
import torch
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
print(f"torch {torch.__version__} (CUDA build {torch.version.cuda})")
if v < (2, 6):
    sys.exit("!! transformers 5 needs torch >= 2.6. Upgrade the training env first:\n"
             "   python -m pip install --upgrade 'torch>=2.6' torchvision --index-url https://download.pytorch.org/whl/cu126")
EOF

echo ">> Installing transformers 5.x and scikit-learn (PyTorch is left as it is)"
python -m pip install "transformers>=5.2,<6" scikit-learn

echo ">> Installing the CLIP tokenizer package used by YOLOE text prompts"
python -m pip install ftfy regex
python -m pip install --no-deps "git+https://github.com/ultralytics/CLIP.git"

echo ">> Checking Ultralytics (YOLOE-26 needs >= 8.4.0)"
python - <<'EOF'
import ultralytics
v = tuple(int(x) for x in ultralytics.__version__.split(".")[:2])
print(f"ultralytics {ultralytics.__version__}")
if v < (8, 4):
    raise SystemExit("!! Upgrade first:  python -m pip install --upgrade 'ultralytics>=8.4'")
EOF

echo ">> Checking imports"
python - <<'EOF'
import clip, sklearn, torch, transformers
from transformers import (AutoModelForZeroShotObjectDetection, CLIPModel, Owlv2ForObjectDetection, Sam2Model,
                          Sam3Model)
from ultralytics import YOLOE
import segmentation_models_pytorch as smp   # the U-Net baseline must still import
print(f"transformers {transformers.__version__} | scikit-learn {sklearn.__version__} | smp {smp.__version__} | "
      f"torch {torch.__version__}")
print("imports OK")
EOF

echo
echo "Done. Next, on this access node:  python fetch_zeroshot_weights.py"
echo "(SAM 3 is gated: accept its licence on https://huggingface.co/facebook/sam3 and run 'hf auth login' first.)"
