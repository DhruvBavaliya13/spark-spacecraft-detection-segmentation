#!/bin/bash --login
#SBATCH --job-name=zs-finetuned
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7          # ULHPC rule: 1/4 of a GPU node's 28 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=0-03:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
# =============================================================================
# zs_finetuned.sbatch  -  puts the fine-tuned baselines through the SAME evaluators as the zero-shot models,
#                         then writes the comparison tables ($RUNS_ALL/zeroshot_results.md)
#   * YOLO26-s: its preds_val.csv scored class-agnostically and with classes (no new predictions needed)
#   * U-Net R34: predict_seg.py writes its 20,000 validation masks, zs_eval_seg.py scores them (adds foreground IoU)
#     cd ~/spark-kit && sbatch zs_finetuned.sbatch
#   Other runs:  DET_RUN=$SCRATCH/CV/runs/det_yolo26m_640 SEG_RUN=... sbatch zs_finetuned.sbatch
# =============================================================================
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS_ALL="${RUNS_ALL:-$SCRATCH/CV/runs}"
DET_RUN="${DET_RUN:-$RUNS_ALL/det_yolo26s_640}"
SEG_RUN="${SEG_RUN:-$RUNS_ALL/seg_unet_r34_640}"
DET_NAME="${DET_NAME:-YOLO26-s (fine-tuned)}"
SEG_NAME="${SEG_NAME:-U-Net ResNet-34 (fine-tuned)}"
ENV_NAME="${ENV_NAME:-spark}"

export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | GPU ${CUDA_VISIBLE_DEVICES}"
if [ -f "$DET_RUN/preds_val.csv" ]; then
    python zs_eval_det.py --boxes "$DET_RUN/preds_val.csv" --index "$ROOT/index.csv" --subset val \
        --name "$DET_NAME" || exit 1
    python zs_eval_det.py --preds "$DET_RUN/preds_val.csv" --index "$ROOT/index.csv" --subset val \
        --name "$DET_NAME" || exit 1
else
    echo "!! $DET_RUN/preds_val.csv not found: run train_det.sbatch first (or set DET_RUN)"
fi
if [ -f "$SEG_RUN/best.pt" ]; then
    python predict_seg.py --ckpt "$SEG_RUN/best.pt" --index "$ROOT/index.csv" --subset val \
        --out "$SEG_RUN/val_masks" --format index || exit 1
    python zs_eval_seg.py --masks "$SEG_RUN/val_masks" --index "$ROOT/index.csv" --subset val \
        --name "$SEG_NAME" --workers "$SLURM_CPUS_PER_TASK" || exit 1
else
    echo "!! $SEG_RUN/best.pt not found: run train_seg.sbatch first (or set SEG_RUN)"
fi
python zs_report.py --runs "$RUNS_ALL" --out "$RUNS_ALL/zeroshot_results.md"
echo "== $(date) | done"
