#!/bin/bash --login
#SBATCH --job-name=det-1024
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7          # ULHPC rule: 1/4 of a GPU node's 28 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=0-14:00:00          # about 7 h of work (the 640 px run took 2.7 h; 1024 px has 2.56x the pixels)
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --dependency=singleton     # submitted twice by accident? the second one waits for the first
# =============================================================================
# train_det_1024.sbatch  -  detection at 1024 px: pretrained YOLO26-s, same settings as the 640 px run
#                           (30 epochs), then predictions on the 20,000 validation images, scores and the table.
#     cd $SCRATCH/CV/spark-kit && sbatch train_det_1024.sbatch
#
# The run folder follows the labels by itself:
#     labels we started with      ->  $SCRATCH/CV/runs/det_yolo26s_1024
#     after the corrected labels  ->  $SCRATCH/CV/runs/det_yolo26s_1024_v2
# Killed by the time limit? Submit the same command again: training continues from the last epoch.
# =============================================================================
SRC="${SRC:-$SCRATCH/CV/spark640}"         # index.csv and label files from prepare.sbatch
ROOT="${ROOT:-$SCRATCH/CV/spark1024}"      # made here by prep_1024.py: links to the 1024 px originals
RUNS="${RUNS:-$SCRATCH/CV/runs}"
MODEL="${MODEL:-yolo26s.pt}"
IMGSZ="${IMGSZ:-1024}"
EPOCHS="${EPOCHS:-30}"
BATCH="${BATCH:-16}"                       # 32 at 640 px; 1024 px needs 2.56x the memory. YOLO still updates
EXTRA="${EXTRA:-}"                         # the weights every 64 images, so the learning setup is unchanged.
ENV_NAME="${ENV_NAME:-spark}"

export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1           # pretrained weights from fetch_weights.py live here

python prep_1024.py --src "$SRC" --out "$ROOT" || exit 1
eval "$(python prep_1024.py --src "$SRC" --out "$ROOT" --shell)"      # LABEL_TAG, LABEL_MD5, LABELS
NAME="${NAME:-det_$(basename "$MODEL" .pt)_${IMGSZ}${LABEL_TAG}}"
RUN="$RUNS/$NAME"
mkdir -p "$RUN"

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | GPU ${CUDA_VISIBLE_DEVICES} | labels: ${LABELS} | run ${RUN}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# a run stopped after its last epoch, before it could be marked as finished
if [ ! -f "$RUN/train_done" ] && [ -f "$RUN/weights/best.pt" ] \
   && [ "$(tail -n 1 "$RUN/results.csv" 2>/dev/null | cut -d, -f1 | tr -d ' ')" = "$EPOCHS" ]; then
    touch "$RUN/train_done"
fi
OLD_MD5="$(cat "$RUN/labels.md5" 2>/dev/null)"
if [ -n "$OLD_MD5" ] && [ "$OLD_MD5" != "$LABEL_MD5" ]; then
    if [ -f "$RUN/train_done" ]; then
        echo "!! Note: $NAME was trained on other labels than the current ones. It is only re-scored here."
    else
        echo "!! $NAME was started with other labels than the current ones, so it must not be continued."
        echo "   Start a new run with its own name:  NAME=${NAME}_new sbatch train_det_1024.sbatch"
        exit 1
    fi
fi

if [ -f "$RUN/train_done" ]; then
    echo "== Training already finished; going straight to evaluation"
elif [ -f "$RUN/weights/last.pt" ]; then
    echo "== Resuming from $RUN/weights/last.pt"
    yolo detect train resume model="$RUN/weights/last.pt" || exit 1
    touch "$RUN/train_done"
else
    # Ultralytics keeps a cache of the labels it read; never start a run from a cache of other labels
    find "$ROOT/labels" -maxdepth 2 -name '*.cache' -delete
    echo "$LABEL_MD5" > "$RUN/labels.md5"
    # shellcheck disable=SC2086
    yolo detect train data="$ROOT/spark1024.yaml" model="$MODEL" imgsz="$IMGSZ" epochs="$EPOCHS" batch="$BATCH" \
        workers="$SLURM_CPUS_PER_TASK" project="$RUNS" name="$NAME" exist_ok=True seed=0 $EXTRA || exit 1
    touch "$RUN/train_done"
fi

echo "== $(date) | predicting the full validation set with best.pt"
python predict_det.py --weights "$RUN/weights/best.pt" --index "$SRC/index.csv" --subset val --imgsz "$IMGSZ" \
    --out "$RUN/preds_val.csv" --topk 10 --workers "$SLURM_CPUS_PER_TASK" || exit 1
python eval_det.py --preds "$RUN/preds_val.csv" --index "$SRC/index.csv" --topk 1,all --snap none,nearest || exit 1
echo "== $(date) | results table so far (also saved as $RUNS/results_table.md)"
python results_table.py --runs "$RUNS" --index "$SRC/index.csv" \
    || echo "!! The table failed, the training did not. Run it again: python results_table.py"
echo "== $(date) | done"
