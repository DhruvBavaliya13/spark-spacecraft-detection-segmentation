#!/usr/bin/env python3
"""
fetch_weights.py  -  run ONCE on the Iris access node (it has internet), from the kit folder:

    cd ~/spark-kit && micromamba activate spark && python fetch_weights.py
    python fetch_weights.py resnet50 efficientnet-b4     # extra encoders, before trying them in train_seg.py

Downloads every pretrained file the training jobs need, so GPU jobs never depend on internet access:
  * YOLO26 weights (small and medium) into this folder, where the sbatch scripts run
  * the font Ultralytics uses for its plots (into ~/.config/Ultralytics)
  * ImageNet encoders for the U-Net (resnet34 plus any named on the command line), into the
    Hugging Face cache in your home
"""
import os
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
failed = []


def step(name, fn):
    try:
        fn()
        print(f"ok      {name}")
    except Exception as e:  # keep going so every problem is reported at once
        failed.append(name)
        print(f"FAILED  {name}: {e!r}")


def yolo(w):
    from ultralytics import YOLO  # pyright: ignore[reportMissingImports]
    YOLO(w)


def font():
    from ultralytics.utils.checks import check_font  # pyright: ignore[reportMissingImports]
    if check_font("Arial.ttf") is None:
        raise RuntimeError("font not found and not downloadable")


def encoder(name):
    import segmentation_models_pytorch as smp  # pyright: ignore[reportMissingImports]
    smp.create_model("unet", encoder_name=name, encoder_weights="imagenet", classes=3)


for w in ("yolo26s.pt", "yolo26m.pt"):
    step(w, lambda w=w: yolo(w))
step("Arial.ttf (plot font)", font)
for enc in dict.fromkeys(["resnet34"] + sys.argv[1:]):
    step(f"{enc} ImageNet encoder", lambda enc=enc: encoder(enc))

if failed:
    sys.exit(f"\n{len(failed)} download(s) failed: {', '.join(failed)}. Check the access node's internet and rerun.")
print("\nAll pretrained weights are cached; training jobs will not need internet.")
