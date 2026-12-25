#!/bin/bash --login
#SBATCH --job-name=zs-det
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
# zs_det.sbatch  -  zero-shot detection baseline (text prompt -> boxes, no SPARK training)
#   1. zs_detect.py     boxes for every image of the subset
#   2. zs_eval_det.py   class-agnostic mAP: did the model find the spacecraft, and how tight is the box?
#   3. zs_classify.py   a zero-shot class (CLIP) for every box, then the full 10-class mAP
#     cd ~/spark-kit && sbatch zs_det.sbatch                    Grounding DINO, prompt "spacecraft", all 20,000 val
#     MODEL=owlv2 sbatch zs_det.sbatch                          (also: yoloe, sam3)
#   Prompt ablation on the 4,000-image val_small, without the classification step:
#     MODEL=gdino PROMPTS="satellite" SUBSET=val_small CLS_MODEL=none sbatch zs_det.sbatch
# Killed by the time limit? Submit the same command again: it continues where it stopped.
# =============================================================================
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS="${RUNS:-$SCRATCH/CV/runs/zeroshot}"
MODEL="${MODEL:-gdino}"                    # gdino | owlv2 | yoloe | sam3
PROMPTS="${PROMPTS:-spacecraft}"           # comma-separated phrases
SUBSET="${SUBSET:-val}"                    # val (20,000) | val_small (4,000)
CLS_MODEL="${CLS_MODEL:-clip}"             # clip | siglip2 | none
NAMES="${NAMES:-readable}"                 # class-name set in zs_class_names.json
TAG="$(printf '%s' "$PROMPTS" | tr -c 'A-Za-z0-9' '_')"
NAME="${NAME:-det_${MODEL}_${TAG}_${SUBSET}}"
EXTRA="${EXTRA:-}"                         # more zs_detect.py options, e.g. "--amp" or "--batch 4"
ENV_NAME="${ENV_NAME:-spark}"
case "$MODEL" in
    gdino) LABEL="Grounding DINO-B" ;;   owlv2) LABEL="OWLv2-B/16" ;;
    yoloe) LABEL="YOLOE-26-L" ;;         sam3) LABEL="SAM 3" ;;   *) LABEL="$MODEL" ;;
esac

export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1          # YOLOE weights + text encoder from fetch_zeroshot_weights.py live here
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # every checkpoint was cached on the access node
RUN="$RUNS/$NAME"
mkdir -p "$RUN"

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | GPU ${CUDA_VISIBLE_DEVICES} | run ${RUN}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
python zs_detect.py --model "$MODEL" --prompts "$PROMPTS" --index "$ROOT/index.csv" --subset "$SUBSET" \
    --out "$RUN/boxes.csv" $EXTRA || exit 1
python zs_eval_det.py --boxes "$RUN/boxes.csv" --index "$ROOT/index.csv" --subset "$SUBSET" \
    --name "$LABEL '$PROMPTS' (zero-shot)" || exit 1
if [ "$CLS_MODEL" != "none" ]; then
    echo "== $(date) | classifying every box with $CLS_MODEL"
    python zs_classify.py --model "$CLS_MODEL" --names "$NAMES" --index "$ROOT/index.csv" --subset "$SUBSET" \
        --boxes "$RUN/boxes.csv" --out "$RUN/boxes_${CLS_MODEL}.csv" || exit 1
    python zs_eval_det.py --preds "$RUN/boxes_${CLS_MODEL}.csv" --index "$ROOT/index.csv" --subset "$SUBSET" \
        --name "$LABEL '$PROMPTS' + $CLS_MODEL $NAMES names (zero-shot)" || exit 1
fi
echo "== $(date) | done"
