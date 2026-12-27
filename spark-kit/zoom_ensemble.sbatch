#!/bin/bash --login
#SBATCH --job-name=zoom-mix
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-task=1
#SBATCH --time=0-08:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
# Averages the trained zoom models (no training). From the spark-kit folder:  sbatch zoom_ensemble.sbatch
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS="${RUNS:-$SCRATCH/CV/runs}"
ZOOMS="${ZOOMS:-$RUNS/seg_zoom768/best.pt $RUNS/seg_zoom768_sx50/best.pt}"      # the current model first
OUT="${OUT:-$RUNS/seg_zoom_mix}"
export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "${ENV_NAME:-spark}" || { echo "!! Cannot activate the spark environment"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1
# shellcheck disable=SC2086
for f in spark_data.py train_seg.py seg_zoom.py zoom_ensemble.py $ZOOMS "$ROOT/index.csv"; do
    [ -s "$f" ] || { echo "!! Missing $f (submit from \$SCRATCH/CV/spark-kit)"; exit 1; }
done
echo "== $(date) | job $SLURM_JOB_ID on $(hostname) | out $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
python zoom_ensemble.py --root "$ROOT" --zoom $ZOOMS --out "$OUT" --batch "${BATCH:-4}" ${EXTRA:-}
RC=$?
echo "== $(date) | finished with exit code $RC"
exit $RC
