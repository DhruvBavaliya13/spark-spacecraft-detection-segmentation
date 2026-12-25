#!/bin/bash --login
#SBATCH --job-name=gpu-test
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7          # ULHPC rule: 1/4 of a GPU node's 28 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=0-00:15:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
# =============================================================================
# gpu_test.sbatch  -  two-minute check that your environment can train on Iris
#
#     sbatch gpu_test.sbatch          # then:  cat gpu-test-<jobid>.out
#
# Checks: GPU model and driver, PyTorch CUDA build vs this GPU, fp32 and
# mixed-precision matrix multiply, library imports, and whether compute nodes
# can reach the internet (needed to auto-download pretrained weights).
# Every teammate should get "ALL CHECKS PASSED" before training anything.
# =============================================================================
ENV_NAME="${ENV_NAME:-spark}"
export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'. Run setup_env.sh first."; exit 1; }

echo "== Job ${SLURM_JOB_ID} on $(hostname) | cores: ${SLURM_CPUS_PER_TASK} | GPU ids: ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi || { echo "!! nvidia-smi failed: no GPU visible in this job."; exit 1; }

python - <<'EOF' || exit 1
import sys, time
import torch

print(f"\n== python {sys.version.split()[0]} | torch {torch.__version__} | built for CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    print("!! PyTorch cannot use the GPU. Usual cause: the wheel's CUDA version is newer than the")
    print("!! driver supports. Compare 'CUDA Version' in the nvidia-smi table above with the CUDA")
    print("!! build printed here, then rerun setup_env.sh with TORCH_CUDA=cu118 (or cu126).")
    sys.exit(1)

p = torch.cuda.get_device_properties(0)
cap = f"{p.major}{p.minor}"
print(f"== GPU: {p.name} | compute capability {p.major}.{p.minor} | {p.total_memory / 1e9:.1f} GB")
archs = torch.cuda.get_arch_list()
print("== Kernels in this torch build:", " ".join(archs))
if f"sm_{cap}" not in archs and f"compute_{cap}" not in archs:
    print(f"!! This torch build has no kernels for sm_{cap}. Reinstall with TORCH_CUDA=cu126.")
    sys.exit(1)

x = torch.randn(4096, 4096, device="cuda")
for label, ctx in (("fp32", torch.autocast("cuda", enabled=False)),
                   ("mixed precision fp16", torch.autocast("cuda", dtype=torch.float16))):
    with ctx:
        y = x @ x
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(20):
            y = x @ x
        torch.cuda.synchronize()
    tflops = 20 * 2 * 4096 ** 3 / (time.time() - t) / 1e12
    print(f"== matmul {label}: OK, {tflops:.1f} TFLOPS")

import torchvision, cv2, ultralytics, albumentations, pycocotools
import segmentation_models_pytorch as smp
print(f"== imports OK: torchvision {torchvision.__version__}, ultralytics {ultralytics.__version__}, "
      f"smp {smp.__version__}, albumentations {albumentations.__version__}, opencv {cv2.__version__}")
EOF

if python -c "import urllib.request; urllib.request.urlopen('https://github.com', timeout=10)" >/dev/null 2>&1; then
  echo "== Internet from compute node: YES (pretrained weights can download inside training jobs)"
else
  echo "== Internet from compute node: NO (download pretrained weights on the access node before training)"
fi

echo "== ALL CHECKS PASSED"
