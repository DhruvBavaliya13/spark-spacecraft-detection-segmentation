#!/bin/bash --login
#SBATCH --job-name=seg-zoom
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-task=1
#SBATCH --time=0-14:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
# Zoomed-in segmentation, fine-tuned from the 1024 px U-Net. From the spark-kit folder:
#     sbatch train_zoom.sbatch
# Stopped by the time limit? Submit it again: it continues from the last finished epoch.
# CUDA out of memory? Use a smaller BATCH. Another network: EXTRA="--encoder NAME" with its own OUT.
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS="${RUNS:-$SCRATCH/CV/runs}"
FIRST="${FIRST:-$RUNS/seg_unet_r34_1024/best.pt}"
OUT="${OUT:-$RUNS/seg_zoom768}"
export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "${ENV_NAME:-spark}" || { echo "!! Cannot activate the spark environment"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1
for f in spark_data.py train_seg.py seg_zoom.py "$FIRST" "$ROOT/index.csv"; do
    [ -s "$f" ] || { echo "!! Missing $f (submit from \$SCRATCH/CV/spark-kit)"; exit 1; }
done
echo "== $(date) | job $SLURM_JOB_ID on $(hostname) | out $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
python seg_zoom.py --root "$ROOT" --first "$FIRST" --out "$OUT" --batch "${BATCH:-12}" ${EXTRA:-}
RC=$?
echo "== $(date) | finished with exit code $RC"
exit $RC
