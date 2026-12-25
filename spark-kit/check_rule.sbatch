#!/bin/bash --login
#SBATCH --job-name=check-rule
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-task=1
#SBATCH --time=0-02:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
# Finds the labels and formula behind the Codabench segmentation score. No training, nothing is overwritten.
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS="${RUNS:-$SCRATCH/CV/runs}"
WORK="${WORK:-$RUNS/check_rule}"
export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "${ENV_NAME:-spark}" || { echo "!! Cannot activate the spark environment"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1
for f in submission.py predict_seg.py seg_zoom.py "$RUNS/seg_unet_r34_1024/best.pt" "$RUNS/seg_zoom768/best.pt"; do
    [ -s "$f" ] || { echo "!! Missing $f"; exit 1; }
done
P=(python predict_seg.py --index "$ROOT/index.csv" --subset val_small --format index --workers 6)
"${P[@]}" --ckpt "$RUNS/seg_unet_r34_1024/best.pt" --out "$WORK/px1024" || exit 1
"${P[@]}" --ckpt "$RUNS/seg_zoom768/best.pt" --tta --out "$WORK/zoom768" || exit 1
python check_rule.py --index "$ROOT/index.csv" --work "$WORK" --converter submission.py \
       --preds "$WORK/px1024" "$WORK/zoom768" --codabench 0.8985 0.9092
echo "== $(date) | finished with exit code $?"
