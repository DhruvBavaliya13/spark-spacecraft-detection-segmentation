#!/bin/bash --login
#SBATCH --job-name=zs-cls
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7          # ULHPC rule: 1/4 of a GPU node's 28 cores per GPU
#SBATCH --gpus-per-task=1
#SBATCH --time=0-04:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
# =============================================================================
# zs_cls.sbatch  -  zero-shot classification of the ground-truth crops (10 classes), plus a few-shot linear
#                   probe on frozen embeddings (k labelled train images per class)
#     cd ~/spark-kit && sbatch zs_cls.sbatch                     CLIP ViT-L/14, readable mission names
#     MODEL=siglip2 sbatch zs_cls.sbatch
#     NAMES=raw sbatch zs_cls.sbatch                             the dataset's own names ("Proba3ocs", ...)
# =============================================================================
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
RUNS="${RUNS:-$SCRATCH/CV/runs/zeroshot}"
MODEL="${MODEL:-clip}"                     # clip | siglip2
NAMES="${NAMES:-readable}"                 # raw | readable (zs_class_names.json)
SUBSET="${SUBSET:-val}"
FEWSHOT="${FEWSHOT-1,10,100}"              # FEWSHOT="" skips the linear probe
NAME="${NAME:-cls_${MODEL}_${NAMES}_${SUBSET}}"
EXTRA="${EXTRA:-}"
ENV_NAME="${ENV_NAME:-spark}"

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
python zs_classify.py --model "$MODEL" --names "$NAMES" --index "$ROOT/index.csv" --subset "$SUBSET" \
    --fewshot "$FEWSHOT" --name "$MODEL, $NAMES names (zero-shot)" --out "$RUN/cls.csv" $EXTRA || exit 1
echo "== $(date) | done"
