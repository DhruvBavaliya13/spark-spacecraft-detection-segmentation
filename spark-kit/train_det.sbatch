#!/bin/bash --login
#SBATCH --job-name=det-yolo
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
# train_det.sbatch  -  detection baseline: Ultralytics YOLO26-s at 640 px, then predictions on the
#                      full validation set (20,000 images) scored by eval_det.py.
#     cd ~/spark-kit && sbatch train_det.sbatch
# Killed by the time limit? Submit the same command again: training resumes from last.pt.
# Variants (one change per run, each in its own folder):
#     NAME=det_yolo26m_640 MODEL=yolo26m.pt sbatch train_det.sbatch
#     NAME=det_yolo26s_noflip EXTRA="fliplr=0" sbatch train_det.sbatch
# =============================================================================
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS="${RUNS:-$SCRATCH/CV/runs}"
MODEL="${MODEL:-yolo26s.pt}"
NAME="${NAME:-det_yolo26s_640}"
EPOCHS="${EPOCHS:-30}"
BATCH="${BATCH:-32}"
EXTRA="${EXTRA:-}"
ENV_NAME="${ENV_NAME:-spark}"

export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1          # pretrained weights from fetch_weights.py live here
RUN="$RUNS/$NAME"

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | GPU ${CUDA_VISIBLE_DEVICES} | run ${RUN}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -f "$RUN/train_done" ]; then
    echo "== Training already finished; going straight to evaluation"
elif [ -f "$RUN/weights/last.pt" ]; then
    echo "== Resuming from $RUN/weights/last.pt"
    yolo detect train resume model="$RUN/weights/last.pt" || exit 1
    touch "$RUN/train_done"
else
    # shellcheck disable=SC2086
    yolo detect train data="$ROOT/spark640.yaml" model="$MODEL" imgsz=640 epochs="$EPOCHS" batch="$BATCH" \
        workers="$SLURM_CPUS_PER_TASK" project="$RUNS" name="$NAME" exist_ok=True seed=0 $EXTRA || exit 1
    touch "$RUN/train_done"
fi

echo "== $(date) | predicting the full validation set with best.pt"
python predict_det.py --weights "$RUN/weights/best.pt" --index "$ROOT/index.csv" --subset val \
    --out "$RUN/preds_val.csv" --topk 10 --workers "$SLURM_CPUS_PER_TASK" || exit 1
python eval_det.py --preds "$RUN/preds_val.csv" --index "$ROOT/index.csv" --topk 1,3,all --snap none,nearest
echo "== $(date) | done"
