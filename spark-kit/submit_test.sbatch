#!/bin/bash --login
#SBATCH --job-name=codabench
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7          # ULHPC rule: 1/4 of a GPU node's 28 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=0-02:00:00          # ~15 min of work; a short limit also lets it start before a maintenance window
#SBATCH --partition=gpu
#SBATCH --qos=normal
# =============================================================================
# submit_test.sbatch  -  Codabench submission from the two fine-tuned baselines
#   YOLO26-s on the detection test set       -> detection.csv (top box per image, 8-px snapping)
#   U-Net ResNet-34 on the segmentation set  -> masks -> the course's submission.py -> <id>_layer.npz
#   -> submission.zip with the files at its top level, checked before you upload it.
#
#     cd ~/spark-kit && sbatch submit_test.sbatch
#
# Needs the course's submission.py in ~/spark-kit (Codabench competition page).
# Test sets: found under $SCRATCH/CV/Dataset as folders or the course .zip files (unzipped the first time);
#            elsewhere:   DET_TEST=/path/to/... SEG_TEST=/path/to/... sbatch submit_test.sbatch
# Re-running with the same NAME reuses predictions made with the same settings; FORCE=1 redoes them.
# Variants (one change each, under their own NAME, after checking them on validation):
#     NAME=seg_tta SEG_EXTRA="--tta" sbatch submit_test.sbatch
#     NAME=det_m DET_WEIGHTS=$SCRATCH/CV/runs/det_yolo26m_640/weights/best.pt sbatch submit_test.sbatch
# The course submission.py needs colour masks (default); MASK_FORMAT=index only for other converters:
#     MASK_FORMAT=index sbatch submit_test.sbatch
# =============================================================================
NAME="${NAME:-baseline}"
RUNS="${RUNS:-$SCRATCH/CV/runs}"
DET_WEIGHTS="${DET_WEIGHTS:-$RUNS/det_yolo26s_640/weights/best.pt}"
SEG_CKPT="${SEG_CKPT:-$RUNS/seg_unet_r34_640/best.pt}"
SEG_IMGSZ="${SEG_IMGSZ:-640}"
SEG_EXTRA="${SEG_EXTRA:-}"
MASK_FORMAT="${MASK_FORMAT:-colour}"    # colour = black/red/blue like the given masks ; index = 0/1/2
DET_TEST="${DET_TEST:-}"
SEG_TEST="${SEG_TEST:-}"
CONVERTER="${CONVERTER:-$SLURM_SUBMIT_DIR/submission.py}"
OUT="${OUT:-$SCRATCH/CV/submissions/$NAME}"
FORCE="${FORCE:-0}"
ENV_NAME="${ENV_NAME:-spark}"
export DET_WEIGHTS SEG_CKPT SEG_EXTRA MASK_FORMAT          # recorded in manifest.json

export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1
WORKERS=$((SLURM_CPUS_PER_TASK - 1))
mkdir -p "$OUT"

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | GPU ${CUDA_VISIBLE_DEVICES} | out ${OUT}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for f in "$DET_WEIGHTS" "$SEG_CKPT"; do
  [ -s "$f" ] || { echo "!! Missing $f (set DET_WEIGHTS / SEG_CKPT)"; exit 1; }
done
[ -s "$CONVERTER" ] || echo "!! $CONVERTER not found: predictions run now, the export waits for it (see the end)."

DET_ARGS=(); [ -n "$DET_TEST" ] && DET_ARGS=(--path "$DET_TEST")
SEG_ARGS=(); [ -n "$SEG_TEST" ] && SEG_ARGS=(--path "$SEG_TEST")
DET_DIR=$(python make_submission.py find-test --kind detection "${DET_ARGS[@]}") || exit 1
SEG_DIR=$(python make_submission.py find-test --kind segmentation "${SEG_ARGS[@]}") || exit 1

echo "== $(date) | 1/3 detection: $DET_WEIGHTS on $DET_DIR"
DET_PARAMS="$DET_WEIGHTS|$DET_DIR"
if [ "$FORCE" = 1 ] || [ ! -s "$OUT/preds_test_det.csv" ] || [ "$(cat "$OUT/.det_params" 2>/dev/null)" != "$DET_PARAMS" ]; then
  rm -f "$OUT/preds_test_det.csv" "$OUT/.det_params"
  python predict_det.py --weights "$DET_WEIGHTS" --images "$DET_DIR" --out "$OUT/preds_test_det.csv" \
         --workers "$SLURM_CPUS_PER_TASK" || exit 1
  echo "$DET_PARAMS" > "$OUT/.det_params"
else
  echo "   reusing $OUT/preds_test_det.csv"
fi

echo "== $(date) | 2/3 segmentation: $SEG_CKPT on $SEG_DIR"
SEG_PARAMS="$SEG_CKPT|$SEG_DIR|$SEG_IMGSZ|$MASK_FORMAT|$SEG_EXTRA"
N_IMG=$(python make_submission.py count --folder "$SEG_DIR")
N_MASK=$(find "$OUT/masks" -type f -name '*.png' 2>/dev/null | wc -l)
if [ "$FORCE" = 1 ] || [ "$N_MASK" -lt "$N_IMG" ] || [ "$(cat "$OUT/masks/.params" 2>/dev/null)" != "$SEG_PARAMS" ]; then
  rm -rf "$OUT/masks"
  # shellcheck disable=SC2086
  python predict_seg.py --ckpt "$SEG_CKPT" --images "$SEG_DIR" --out "$OUT/masks" --imgsz "$SEG_IMGSZ" \
         --format "$MASK_FORMAT" --workers "$WORKERS" $SEG_EXTRA || exit 1
  echo "$SEG_PARAMS" > "$OUT/masks/.params"
else
  echo "   reusing $N_MASK masks in $OUT/masks"
fi

echo "== $(date) | 3/3 detection.csv, conversion to .npz, zip and checks"
CMD=(python make_submission.py export --det-preds "$OUT/preds_test_det.csv" --det-images "$DET_DIR"
     --seg-masks "$OUT/masks" --seg-images "$SEG_DIR" --converter "$CONVERTER" --out "$OUT")
{
  echo '#!/bin/bash'
  echo "# re-runs only the export step (CPU, ~5 min), e.g. inside: si -c 4 -t 0:30:00"
  echo 'export PATH="$HOME/.local/bin:$PATH"; eval "$(micromamba shell hook --shell bash)"'
  echo "micromamba activate $ENV_NAME && cd $(printf '%q' "$SLURM_SUBMIT_DIR") || exit 1"
  printf 'export DET_WEIGHTS=%q SEG_CKPT=%q SEG_EXTRA=%q MASK_FORMAT=%q\n' \
         "$DET_WEIGHTS" "$SEG_CKPT" "$SEG_EXTRA" "$MASK_FORMAT"
  printf '%q ' "${CMD[@]}"; echo
} > "$OUT/export_cmd.sh"
if [ -s "$CONVERTER" ]; then
  "${CMD[@]}"; RC=$?
else
  echo "!! Copy the course's submission.py to $SLURM_SUBMIT_DIR, then finish on a CPU node:"
  echo "     si -c 4 -t 0:30:00"
  echo "     bash $OUT/export_cmd.sh"
  RC=3
fi
echo "== $(date) | finished with exit code $RC"
exit $RC
