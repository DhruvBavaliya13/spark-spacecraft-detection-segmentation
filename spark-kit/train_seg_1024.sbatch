#!/bin/bash --login
#SBATCH --job-name=seg-1024
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7          # ULHPC rule: 1/4 of a GPU node's 28 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=0-18:00:00          # about 10-11 h of work (the 640 px run took 3.8 h; 1024 px has 2.56x the pixels)
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --dependency=singleton     # submitted twice by accident? the second one waits for the first
# =============================================================================
# train_seg_1024.sbatch  -  segmentation at 1024 px: pretrained U-Net ResNet-34, same settings as the 640 px run
#                           (20 epochs, same loss and augmentation) on the whole original images, then scores on
#                           the validation images and the table.
#     cd $SCRATCH/CV/spark-kit && sbatch train_seg_1024.sbatch
#
# The corrected labels only change the detection boxes. The masks were already right, so this run is final.
# Killed by the time limit? Submit the same command again: training continues from the last epoch.
# =============================================================================
ROOT="${ROOT:-$SCRATCH/CV/spark640}"       # only its index.csv is used: it points to the original images and masks
RUNS="${RUNS:-$SCRATCH/CV/runs}"
OUT="${OUT:-$RUNS/seg_unet_r34_1024}"
OLD="${OLD:-$RUNS/seg_unet_r34_640}"       # the 640 px model, scored again by the same code for the table
SIZE="${SIZE:-1024}"                       # 1024 = whole images
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-8}"                        # 12 at 640 px; 1024 px needs 2.56x the memory
EVAL_BATCH="${EVAL_BATCH:-8}"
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
python train_seg.py --root "$ROOT" --out "$OUT" --native "$SIZE" --epochs "$EPOCHS" --batch "$BATCH" \
    --eval-batch "$EVAL_BATCH" --workers "$WORKERS" --resume $EXTRA || exit 1

echo "== $(date) | scoring at full resolution: all 20,000 validation images, then the 4,000 of val_small"
for SUBSET in val val_small; do
    python train_seg.py --root "$ROOT" --out "$OUT" --eval-only --full-res --subset "$SUBSET" --eval-batch "$EVAL_BATCH" \
        --workers "$WORKERS" || exit 1
    if [ -f "$OLD/best.pt" ] && ! grep -qs iou_foreground "$OLD/eval_${SUBSET}_full.json"; then
        echo "== the 640 px model on the same images, same code"
        python train_seg.py --root "$ROOT" --out "$OLD" --eval-only --full-res --subset "$SUBSET" --eval-batch "$EVAL_BATCH" \
            --workers "$WORKERS"
    fi
done
echo "== $(date) | results table so far (also saved as $RUNS/results_table.md)"
python results_table.py --runs "$RUNS" --index "$ROOT/index.csv" \
    || echo "!! The table failed, the training did not. Run it again: python results_table.py"
echo "== $(date) | done"
