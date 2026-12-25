#!/bin/bash --login
#SBATCH --job-name=seg-unet
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7          # ULHPC rule: 1/4 of a GPU node's 28 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=0-12:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
# =============================================================================
# train_seg.sbatch  -  segmentation baseline (U-Net ResNet-34, 640 px), then the final
#                      full-resolution evaluation on the whole validation set.
#     cd ~/spark-kit && sbatch train_seg.sbatch
# Killed by the time limit? Submit the same command again: it resumes from last.pt.
# Variants, e.g.:   OUT=$SCRATCH/CV/runs/seg_unet_r50 EXTRA="--encoder resnet50" sbatch train_seg.sbatch
# =============================================================================
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
OUT="${OUT:-$SCRATCH/CV/runs/seg_unet_r34_640}"
EPOCHS="${EPOCHS:-20}"
EXTRA="${EXTRA:-}"
ENV_NAME="${ENV_NAME:-spark}"

export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1
WORKERS=$((SLURM_CPUS_PER_TASK - 1))

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | GPU ${CUDA_VISIBLE_DEVICES} | out ${OUT}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
python train_seg.py --root "$ROOT" --out "$OUT" --epochs "$EPOCHS" --workers "$WORKERS" --resume $EXTRA || exit 1
python train_seg.py --root "$ROOT" --out "$OUT" --eval-only --full-res --workers "$WORKERS"
echo "== $(date) | done"
