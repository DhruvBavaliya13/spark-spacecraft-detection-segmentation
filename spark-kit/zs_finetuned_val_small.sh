#!/bin/bash
# =============================================================================
# zs_finetuned_val_small.sh  -  scores the fine-tuned YOLO26-s and U-Net on val_small (the 4,000 images the
#                               zero-shot runs use), so both sides are compared on the same images.
#                               No GPU: it re-scores predictions zs_finetuned.sbatch already made (a few minutes).
#
#     si -c 7 -t 0:30:00                     # interactive session (not on the access node)
#     cd $SCRATCH/CV/spark-kit && micromamba activate spark && bash zs_finetuned_val_small.sh
#
# The val rows from zs_finetuned.sbatch are kept: the det copy lives in its own folder and the
# segmentation row gets its own name.
# =============================================================================
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS_ALL="${RUNS_ALL:-$SCRATCH/CV/runs}"
DET_RUN="${DET_RUN:-$RUNS_ALL/det_yolo26s_640}"
SEG_RUN="${SEG_RUN:-$RUNS_ALL/seg_unet_r34_640}"
OUT="${OUT:-$RUNS_ALL/zeroshot/finetuned_val_small}"
WORKERS="${SLURM_CPUS_PER_TASK:-4}"

[ -s "$DET_RUN/preds_val.csv" ] || { echo "!! $DET_RUN/preds_val.csv missing (train_det / zs_finetuned first)"; exit 1; }
[ -d "$SEG_RUN/val_masks" ] || { echo "!! $SEG_RUN/val_masks missing: wait for zs_finetuned.sbatch to finish"; exit 1; }
mkdir -p "$OUT"
cp "$DET_RUN/preds_val.csv" "$OUT/preds_val.csv"

echo "== $(date) | YOLO26-s on val_small, class-agnostic and with classes"
python zs_eval_det.py --boxes "$OUT/preds_val.csv" --index "$ROOT/index.csv" --subset val_small \
    --name "YOLO26-s (fine-tuned)" || exit 1
python zs_eval_det.py --preds "$OUT/preds_val.csv" --index "$ROOT/index.csv" --subset val_small \
    --name "YOLO26-s (fine-tuned)" || exit 1

echo "== $(date) | U-Net ResNet-34 on val_small"
python zs_eval_seg.py --masks "$SEG_RUN/val_masks" --index "$ROOT/index.csv" --subset val_small \
    --name "U-Net ResNet-34 (fine-tuned, val_small)" --workers "$WORKERS" || exit 1

python zs_report.py --runs "$RUNS_ALL" --out "$RUNS_ALL/zeroshot_results.md" > /dev/null || exit 1
echo "== $(date) | done. Comparison:"
python zs_compare.py
