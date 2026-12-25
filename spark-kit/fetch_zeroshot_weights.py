#!/usr/bin/env python3
"""
fetch_zeroshot_weights.py  -  run ONCE on the Iris access node (it has internet), from the kit folder,
                              after setup_zeroshot.sh:

    cd ~/spark-kit && micromamba activate spark && python fetch_zeroshot_weights.py

Downloads every checkpoint the zero-shot jobs use, so the GPU jobs can run with HF_HUB_OFFLINE=1:
  Hugging Face (into ~/.cache/huggingface, or $HF_HOME if you set it):
      Grounding DINO base, OWLv2 base, SAM 2.1 large, SAM 3, CLIP ViT-L/14, SigLIP 2 so400m   (about 12 GB)
  Ultralytics (into this folder, where the sbatch scripts run): yoloe-26l-seg.pt + its MobileCLIP text encoder

SAM 3 is gated. Once: open https://huggingface.co/facebook/sam3 in a browser while logged in to Hugging Face,
accept the licence and wait for the approval e-mail; then on the access node run `hf auth login` and paste a
"read" access token. Everything else downloads without an account. Use --skip sam3 to fetch the rest first.

At the end every processor and config is reloaded with HF_HUB_OFFLINE=1, which is how the GPU jobs will see them.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
from zs_common import HF_MODELS, YOLOE_WEIGHTS  # noqa: E402

FILES = [
    "*.json",
    "*.txt",
    "*.model",
    "*.safetensors",
    "*.bin",
    "*.tiktoken",
    "*.py",
]

def fetch_hf(key, repo):
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo, allow_patterns=FILES)
    if not list(Path(path).glob("*.safetensors")):       # a few repos only have PyTorch .bin weights
        path = snapshot_download(repo, allow_patterns=FILES + ["*.bin"])
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9
    print(f"ok      {key:8s} {repo}  ({size:.1f} GB)", flush=True)


def fetch_yoloe(weights):
    from ultralytics import YOLOE
    m = YOLOE(weights)                                   # downloads the weights into this folder
    m.set_classes(["spacecraft", "solar panel"])         # downloads the MobileCLIP text encoder once
    print(f"ok      yoloe    {weights} + text encoder ({getattr(m.model, 'text_model', '?')})", flush=True)


CHECK = r"""
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoProcessor

FILES = [
    "*.json",
    "*.txt",
    "*.model",
    "*.safetensors",
    "*.bin",
    "*.tiktoken",
    "*.py",
]

bad = 0

for key, repo in [a.split("=", 1) for a in sys.argv[1:]]:
    try:
        path = Path(snapshot_download(
            repo,
            allow_patterns=FILES,
            local_files_only=True
        ))

        AutoConfig.from_pretrained(repo, local_files_only=True)
        AutoProcessor.from_pretrained(repo, local_files_only=True)

        weights = list(path.rglob("*.safetensors"))
        weights += list(path.rglob("*.bin"))

        if not weights:
            raise FileNotFoundError("No model weights found")

        print(f"offline ok  {key:8s} {repo}")

    except Exception as e:
        bad += 1
        print(f"OFFLINE FAILED  {key:8s} {repo}: {e!r}")

sys.exit(1 if bad else 0)
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip", default="", help='comma list of models to skip, e.g. "sam3,siglip2"')
    ap.add_argument("--yoloe", default=YOLOE_WEIGHTS, help="Ultralytics YOLOE weights to fetch")
    args = ap.parse_args()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    failed = []
    for key, repo in HF_MODELS.items():
        if key in skip:
            print(f"skip    {key}")
            continue
        try:
            fetch_hf(key, repo)
        except Exception as e:  # keep going so every problem is reported at once
            failed.append(key)
            msg = repr(e)
            if key == "sam3" and any(w in msg for w in ("401", "403", "Gated", "gated", "access")):
                msg = ("SAM 3 is gated: accept its licence on https://huggingface.co/facebook/sam3, wait for "
                       "approval, run `hf auth login`, then rerun this script. " + msg[:200])
            print(f"FAILED  {key:8s} {repo}: {msg}", flush=True)
    if "yoloe" not in skip:
        try:
            fetch_yoloe(args.yoloe)
        except Exception as e:
            failed.append("yoloe")
            print(f"FAILED  yoloe    {args.yoloe}: {e!r}  (did setup_zeroshot.sh install the CLIP package?)")

    todo = [f"{k}={r}" for k, r in HF_MODELS.items() if k not in skip and k not in failed]
    if todo:
        print("\nChecking that the GPU jobs will find everything without internet ...", flush=True)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if subprocess.run([sys.executable, "-c", CHECK, *todo], env=env).returncode != 0:
            failed.append("offline-check")
    if failed:
        sys.exit(f"\n{len(failed)} problem(s): {', '.join(failed)}. Fix them and rerun (finished downloads are kept).")
    print("\nAll zero-shot weights are cached; the zero-shot jobs will not need internet.")


if __name__ == "__main__":
    main()
