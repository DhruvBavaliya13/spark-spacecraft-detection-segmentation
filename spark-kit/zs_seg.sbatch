#!/bin/bash --login
#SBATCH --job-name=zs-seg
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
# zs_seg.sbatch  -  zero-shot body / solar-panel segmentation, scored at full resolution like the U-Net
#     cd ~/spark-kit && sbatch zs_seg.sbatch                     SAM 3, prompts "spacecraft" / "solar panel"
#     METHOD=gdino_sam2 sbatch zs_seg.sbatch                     Grounding DINO boxes -> SAM 2.1 masks
#     METHOD=yoloe sbatch zs_seg.sbatch                          YOLOE-26-L-seg
#     METHOD=gtbox_sam2 sbatch zs_seg.sbatch                     reference: SAM 2.1 from the ground-truth box
#   Prompt ablation on val_small:
#     METHOD=sam3 PANEL_PROMPT="solar array" SUBSET=val_small sbatch zs_seg.sbatch
# Killed by the time limit? Submit the same command again: masks already written are skipped.
# =============================================================================
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS="${RUNS:-$SCRATCH/CV/runs/zeroshot}"
METHOD="${METHOD:-sam3}"                   # sam3 | gdino_sam2 | yoloe | gtbox_sam2
OBJ_PROMPT="${OBJ_PROMPT:-spacecraft}"
PANEL_PROMPT="${PANEL_PROMPT:-solar panel}"
SUBSET="${SUBSET:-val}"
TAG="$(printf '%s_%s' "$OBJ_PROMPT" "$PANEL_PROMPT" | tr -c 'A-Za-z0-9' '_')"
NAME="${NAME:-seg_${METHOD}_${TAG}_${SUBSET}}"
EXTRA="${EXTRA:-}"                         # more zs_segment.py options, e.g. "--amp" or "--panel-thr 0.2"
ENV_NAME="${ENV_NAME:-spark}"
case "$METHOD" in
    sam3) LABEL="SAM 3 '$OBJ_PROMPT' / '$PANEL_PROMPT' (zero-shot)" ;;
    gdino_sam2) LABEL="Grounding DINO-B + SAM 2.1-L '$OBJ_PROMPT' / '$PANEL_PROMPT' (zero-shot)" ;;
    yoloe) LABEL="YOLOE-26-L-seg '$OBJ_PROMPT' / '$PANEL_PROMPT' (zero-shot)" ;;
    gtbox_sam2) LABEL="SAM 2.1-L from the ground-truth box (reference, foreground only)" ;;
    *) LABEL="$METHOD" ;;
esac

export PATH="$HOME/.local/bin:$PATH"
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME" || { echo "!! Cannot activate env '$ENV_NAME'"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN="$RUNS/$NAME"
mkdir -p "$RUN"

echo "== $(date) | job ${SLURM_JOB_ID} on $(hostname) | GPU ${CUDA_VISIBLE_DEVICES} | run ${RUN}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
python zs_segment.py --method "$METHOD" --object-prompt "$OBJ_PROMPT" --panel-prompt "$PANEL_PROMPT" \
    --index "$ROOT/index.csv" --subset "$SUBSET" --out "$RUN/masks" $EXTRA || exit 1
python zs_eval_seg.py --masks "$RUN/masks" --index "$ROOT/index.csv" --subset "$SUBSET" \
    --name "$LABEL" --workers "$SLURM_CPUS_PER_TASK" || exit 1
echo "== $(date) | done"
