#!/bin/bash --login
#SBATCH --job-name=prepare
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=28         # one full regular Iris node (CPU only: no GPU needed here)
#SBATCH --time=0-20:00:00
#SBATCH --partition=batch
#SBATCH --qos=normal
# =============================================================================
# prepare.sbatch  -  builds $SCRATCH/CV/spark640 (640 px images, YOLO labels, PNG masks,
#                    index.csv, label_audit.md). Run once, from your kit folder:
#     cd ~/spark-kit && sbatch prepare.sbatch
# Other paths:   DATA=/path/to/spark-2024-train-val OUT=/path/to/out sbatch prepare.sbatch
# =============================================================================
DATA="${DATA:-$SCRATCH/CV/Dataset/spark-2024-train-val}"
OUT="${OUT:-$SCRATCH/CV/spark640}"
ENV_NAME="${ENV_NAME:-spark}"

export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | ${SLURM_CPUS_PER_TASK} cores"
python prepare_data.py --data "$DATA" --out "$OUT" --workers "$SLURM_CPUS_PER_TASK"
rc=$?
echo "== $(date) | finished with exit code $rc"
exit $rc
