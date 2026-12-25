#!/bin/bash --login
#SBATCH --job-name=zs-submit
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7          # ULHPC rule: 1/4 of a GPU node's 28 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=0-08:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
# =============================================================================
# zs_submit_test.sbatch  -  Codabench submission.zip from the ZERO-SHOT models (nothing trained on SPARK)
#
#     cd ~/spark-kit && sbatch zs_submit_test.sbatch
#
#   Task 1 detection.csv : zero-shot detector (text prompt) -> boxes, CLIP/SigLIP class on every box,
#                          best box x class score per image (zs_detect.py + zs_classify.py --boxes)
#   Task 2 .npz masks    : zero-shot segmenter, body + panel prompts (zs_segment.py)
#   Export               : make_submission.py export, unchanged: same detection.csv rules, same official
#                          submission.py, same pixel-by-pixel checks as the fine-tuned submission
#
# Defaults = the kit's default zero-shot runs. Use the best rows of your validation table instead
# (python zs_compare.py prints this command filled in), e.g.:
#     DET_MODEL=owlv2 DET_PROMPTS="satellite" CLS_MODEL=siglip2 SEG_METHOD=gdino_sam2 sbatch zs_submit_test.sbatch
# 5-minute check on ~40 images first (no zip is made; the results are reused by the full run):
#     LIMIT=40 sbatch zs_submit_test.sbatch
# A job stopped by its time limit continues where it stopped when submitted again with the same settings.
# Changed settings redo only the part they affect; FORCE=1 redoes everything.
# =============================================================================
NAME="${NAME:-zeroshot}"
DET_MODEL="${DET_MODEL:-gdino}"            # gdino | owlv2 | yoloe | sam3
DET_PROMPTS="${DET_PROMPTS:-spacecraft}"
DET_EXTRA="${DET_EXTRA:-}"                 # extra zs_detect.py options, e.g. "--amp"
CLS_MODEL="${CLS_MODEL:-clip}"             # clip | siglip2
CLS_NAMES="${CLS_NAMES:-readable}"         # raw | readable (zs_class_names.json)
CLS_EXTRA="${CLS_EXTRA:-}"
SEG_METHOD="${SEG_METHOD:-sam3}"           # sam3 | gdino_sam2 | yoloe   (gtbox_sam2 needs labels: not allowed)
OBJ_PROMPT="${OBJ_PROMPT:-spacecraft}"
PANEL_PROMPT="${PANEL_PROMPT:-solar panel}"
SEG_EXTRA="${SEG_EXTRA:-}"                 # e.g. "--amp" or "--panel-thr 0.2"
DET_TEST="${DET_TEST:-}"
SEG_TEST="${SEG_TEST:-}"
CONVERTER="${CONVERTER:-$SLURM_SUBMIT_DIR/submission.py}"
OUT="${OUT:-$SCRATCH/CV/submissions/$NAME}"
LIMIT="${LIMIT:-0}"
FORCE="${FORCE:-0}"
ENV_NAME="${ENV_NAME:-spark}"

if [ "$SEG_METHOD" = "gtbox_sam2" ]; then
  echo "!! SEG_METHOD=gtbox_sam2 prompts SAM 2 with the ground-truth boxes: the test set has none. Use sam3, gdino_sam2 or yoloe."
  exit 1
fi
export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1          # YOLOE weights + text encoder live here (fetch_zeroshot_weights.py)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for f in zs_detect.py zs_classify.py zs_segment.py zs_common.py zs_testset.py make_submission.py; do
  [ -s "$f" ] || { echo "!! $f not found in $SLURM_SUBMIT_DIR (copy the zero-shot and Codabench kits here)"; exit 1; }
done
ZS="$OUT/zs"
mkdir -p "$ZS"
WORKERS=$((SLURM_CPUS_PER_TASK - 1))
LIM=(); [ "$LIMIT" != 0 ] && LIM=(--limit "$LIMIT")
if [ "$FORCE" = 1 ]; then rm -rf "$ZS"; mkdir -p "$ZS"; fi

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | GPU ${CUDA_VISIBLE_DEVICES} | out ${OUT}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "   detection: $DET_MODEL '$DET_PROMPTS' + $CLS_MODEL ($CLS_NAMES names) | segmentation: $SEG_METHOD '$OBJ_PROMPT' / '$PANEL_PROMPT'"
[ -s "$CONVERTER" ] || echo "!! $CONVERTER not found: predictions run now, the export waits for it (see the end)."

DET_ARGS=(); [ -n "$DET_TEST" ] && DET_ARGS=(--path "$DET_TEST")
SEG_ARGS=(); [ -n "$SEG_TEST" ] && SEG_ARGS=(--path "$SEG_TEST")
DET_DIR=$(python make_submission.py find-test --kind detection "${DET_ARGS[@]}") || exit 1
SEG_DIR=$(python make_submission.py find-test --kind segmentation "${SEG_ARGS[@]}") || exit 1
N_DET=$(python zs_testset.py index --images "$DET_DIR" --out "$ZS/index_det.csv") || exit 1
N_SEG=$(python zs_testset.py index --images "$SEG_DIR" --out "$ZS/index_seg.csv") || exit 1

# ------------------------------------------------------------------ 1/4 zero-shot boxes on the detection test set
echo "== $(date) | 1/4 boxes: $DET_MODEL '$DET_PROMPTS' on $N_DET images in $DET_DIR"
DET_PARAMS="$DET_MODEL|$DET_PROMPTS|$DET_EXTRA|$DET_DIR"
if [ "$(cat "$ZS/.det_params" 2>/dev/null)" != "$DET_PARAMS" ]; then
  rm -f "$ZS/boxes.csv" "$ZS/boxes.csv.done" "$ZS/boxes.csv.json" "$ZS/.cls_params"
  echo "$DET_PARAMS" > "$ZS/.det_params"
fi
# shellcheck disable=SC2086
python zs_detect.py --model "$DET_MODEL" --prompts "$DET_PROMPTS" --index "$ZS/index_det.csv" --subset val \
    --out "$ZS/boxes.csv" "${LIM[@]}" $DET_EXTRA || exit 1

# ------------------------------------------------------------------ 2/4 zero-shot class for every box
echo "== $(date) | 2/4 classes: $CLS_MODEL ($CLS_NAMES names) on every box"
# shellcheck disable=SC2086
python zs_classify.py --model "$CLS_MODEL" --names "$CLS_NAMES" --index "$ZS/index_det.csv" --subset val \
    --boxes "$ZS/boxes.csv" --out "$OUT/preds_test_det.csv" $CLS_EXTRA || exit 1

# ------------------------------------------------------------------ 3/4 zero-shot masks on the segmentation test set
echo "== $(date) | 3/4 masks: $SEG_METHOD '$OBJ_PROMPT' / '$PANEL_PROMPT' on $N_SEG images in $SEG_DIR"
SEG_PARAMS="$SEG_METHOD|$OBJ_PROMPT|$PANEL_PROMPT|$SEG_EXTRA|$SEG_DIR"
if [ "$(cat "$ZS/.seg_params" 2>/dev/null)" != "$SEG_PARAMS" ]; then
  rm -rf "$ZS/masks_index"
  echo "$SEG_PARAMS" > "$ZS/.seg_params"
fi
# shellcheck disable=SC2086
python zs_segment.py --method "$SEG_METHOD" --object-prompt "$OBJ_PROMPT" --panel-prompt "$PANEL_PROMPT" \
    --index "$ZS/index_seg.csv" --subset val --out "$ZS/masks_index" "${LIM[@]}" $SEG_EXTRA || exit 1

if [ "$LIMIT" != 0 ]; then
  python - "$OUT/preds_test_det.csv" "$ZS/masks_index" <<'EOF'
import sys, collections, pathlib
import pandas as pd
p = pd.read_csv(sys.argv[1]).sort_values("score", ascending=False).drop_duplicates("img_path")
side = ((p.x1 - p.x0) * (p.y1 - p.y0)) ** 0.5
print(f"   check: {len(p)} images with a box | median box side {side.median():.0f} px (validation labels ~299) | "
      f"median det score {p.det_score.median():.3f} | median class prob {p.cls_prob.median():.3f}")
print("   classes of the best box:", dict(collections.Counter(p.cls).most_common()))
print("   masks written:", len(list(pathlib.Path(sys.argv[2]).rglob("*.png"))))
EOF
  echo "== $(date) | LIMIT=$LIMIT check done, no zip made. Full run: sbatch zs_submit_test.sbatch (same settings)"
  exit 0
fi

# ------------------------------------------------------------------ 4/4 colour masks, then the unchanged export
echo "== $(date) | 4/4 colour masks, detection.csv, conversion to .npz, zip and checks"
python zs_testset.py colour --index "$ZS/index_seg.csv" --masks "$ZS/masks_index" --out "$OUT/masks" \
    --workers "$WORKERS" || exit 1
# recorded in manifest.json and submissions_log.csv by make_submission.py
export DET_WEIGHTS="zero-shot $DET_MODEL '$DET_PROMPTS' + $CLS_MODEL ($CLS_NAMES names)"
export SEG_CKPT="zero-shot $SEG_METHOD '$OBJ_PROMPT' / '$PANEL_PROMPT'"
export SEG_EXTRA MASK_FORMAT=colour
CMD=(python make_submission.py export --det-preds "$OUT/preds_test_det.csv" --det-images "$DET_DIR"
     --seg-masks "$OUT/masks" --seg-images "$SEG_DIR" --converter "$CONVERTER" --out "$OUT")
SETTINGS=$(python -c 'import json,sys; k=sys.argv[1::2]; v=sys.argv[2::2]; print(json.dumps(dict(zip(k,v))))' \
  det_model "$DET_MODEL" det_prompts "$DET_PROMPTS" det_extra "$DET_EXTRA" cls_model "$CLS_MODEL" \
  cls_names "$CLS_NAMES" cls_extra "$CLS_EXTRA" seg_method "$SEG_METHOD" object_prompt "$OBJ_PROMPT" \
  panel_prompt "$PANEL_PROMPT" seg_extra "$SEG_EXTRA")
{
  echo '#!/bin/bash'
  echo "# re-runs only the export step (CPU, ~5 min), e.g. inside: si -c 4 -t 0:30:00"
  echo 'export PATH="$HOME/.local/bin:$PATH"; eval "$(micromamba shell hook --shell bash)"'
  echo "micromamba activate $ENV_NAME && cd $(printf '%q' "$SLURM_SUBMIT_DIR") || exit 1"
  printf 'export DET_WEIGHTS=%q SEG_CKPT=%q SEG_EXTRA=%q MASK_FORMAT=colour\n' "$DET_WEIGHTS" "$SEG_CKPT" "$SEG_EXTRA"
  printf '%q ' "${CMD[@]}"; echo
  printf 'python zs_testset.py note --out %q --settings %q\n' "$OUT" "$SETTINGS"
} > "$OUT/export_cmd.sh"
if [ -s "$CONVERTER" ]; then
  "${CMD[@]}"; RC=$?
  python zs_testset.py note --out "$OUT" --settings "$SETTINGS" || true
else
  echo "!! $CONVERTER is missing. Copy the course's submission.py into $SLURM_SUBMIT_DIR, then run: bash $OUT/export_cmd.sh"
  RC=1
fi
echo "== $(date) | done (exit $RC)"
exit $RC
