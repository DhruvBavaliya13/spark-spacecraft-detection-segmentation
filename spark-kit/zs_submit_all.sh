#!/bin/bash
# =============================================================================
# zs_submit_all.sh  -  submits the whole zero-shot study. Run from the kit folder on the access node:
#     bash zs_submit_all.sh ablation      prompt ablation on val_small (4,000 images): 16 short detection jobs
#     bash zs_submit_all.sh final         full validation set (20,000): 4 detectors, 4 segmenters, 2 classifiers
#     bash zs_submit_all.sh finetuned     YOLO26-s and U-Net through the same evaluators + the report
#     bash zs_submit_all.sh all           everything above (the report job waits for all the others)
# Add DRY=1 in front to only print the sbatch commands.
# If your QOS limits how many GPU jobs you may queue, run the parts one after another.
# =============================================================================
set -e
cd "$(dirname "$0")"
PART="${1:-}"
IDS=""

submit() {   # submit VAR=value ... script.sbatch
    if [ -n "$DRY" ]; then
        echo "env ${*:1:$#-1} sbatch ${*: -1}"
        return
    fi
    local id
    id=$(env "${@:1:$#-1}" sbatch --parsable "${@: -1}")
    echo "submitted $id: $*"
    IDS="$IDS:$id"
}

ablation() {
    for m in gdino owlv2 yoloe sam3; do
        for p in "spacecraft" "satellite" "space probe" "spacecraft with solar panels"; do
            submit MODEL="$m" PROMPTS="$p" SUBSET=val_small CLS_MODEL=none zs_det.sbatch
        done
    done
    for p in "solar panel" "solar array"; do
        submit METHOD=sam3 PANEL_PROMPT="$p" SUBSET=val_small zs_seg.sbatch
    done
}

final() {
    for m in gdino owlv2 yoloe sam3; do
        submit MODEL="$m" SUBSET=val zs_det.sbatch
    done
    for meth in sam3 gdino_sam2 yoloe gtbox_sam2; do
        submit METHOD="$meth" SUBSET=val zs_seg.sbatch
    done
    for m in clip siglip2; do
        submit MODEL="$m" NAMES=readable zs_cls.sbatch
    done
    submit MODEL=clip NAMES=raw FEWSHOT="" zs_cls.sbatch
}

case "$PART" in
    ablation) ablation ;;
    final) final ;;
    finetuned) submit zs_finetuned.sbatch ;;
    all)
        ablation
        final
        if [ -z "$DRY" ]; then
            id=$(sbatch --parsable --dependency="afterany$IDS" zs_finetuned.sbatch)
            echo "submitted $id: zs_finetuned.sbatch (starts after all the others, then writes the report)"
        else
            echo "sbatch --dependency=afterany:<all ids> zs_finetuned.sbatch"
        fi
        ;;
    *) echo "usage: bash zs_submit_all.sh ablation|final|finetuned|all   (DRY=1 to only print)"; exit 1 ;;
esac
