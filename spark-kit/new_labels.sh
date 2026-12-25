#!/bin/bash
# =============================================================================
# new_labels.sh  -  run this once, when you have the corrected detection labels
#
#   1. Put the zip on Iris as   $SCRATCH/CV/Dataset/corrected_ground_truth_labels.zip
#   2. On the access node:      cd $SCRATCH/CV/spark-kit && bash new_labels.sh
#
# It shows what would change and asks before doing anything. After a "y" it
#   - puts the corrected boxes into spark640 (2 minutes, with a backup); the 1024 px data uses the same label files
#   - starts two detection trainings on the corrected labels, each in a new folder:
#         640 px  -> runs/det_yolo26s_640_v2   (about 3 h)
#         1024 px -> runs/det_yolo26s_1024_v2  (about 7 h)
# The masks were already right, so segmentation is not trained again.
#
# Do not rerun prepare.sbatch for this and do not edit train.csv / val.csv by hand.
# Labels somewhere else:   bash new_labels.sh /path/to/labels.zip      (a folder or a .csv works too)
# Go back to the old ones: python apply_new_labels.py --root $SCRATCH/CV/spark640 --undo
# =============================================================================
cd "$(dirname "$0")" || exit 1
ROOT="${ROOT:-$SCRATCH/CV/spark640}"
DATASET="${DATASET:-$SCRATCH/CV/Dataset}"

NEW="$1"
if [ -z "$NEW" ]; then                     # newest file or folder that looks like the corrected labels
    NEW=$(find "$DATASET" . -maxdepth 1 -iname '*correct*label*' ! -name '*.md' ! -name 'spark-kit*' \
               -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -n 1 | cut -d' ' -f2-)
fi
if [ -z "$NEW" ] || [ ! -e "$NEW" ]; then
    echo "!! No corrected labels found${1:+ at $1}."
    echo "   Copy corrected_ground_truth_labels.zip to $DATASET and run this again."
    exit 1
fi

if ! python -c "import pandas, cv2" 2>/dev/null; then
    export PATH="$HOME/.local/bin:$PATH"
    eval "$(micromamba shell hook --shell bash)"
    micromamba activate "${ENV_NAME:-spark}" || { echo "!! Cannot activate the spark environment"; exit 1; }
fi

echo "== Corrected labels: $NEW"
echo "== Checking them (nothing is changed yet) ..."
python apply_new_labels.py --new "$NEW" --root "$ROOT" --dry-run || exit 1
echo
read -r -p "Apply these labels and start the two detection trainings? Type y or n: " ANSWER
case "$ANSWER" in
    y|Y|yes|YES) ;;
    *) echo "Nothing was changed."; exit 0 ;;
esac

state() { python prep_1024.py --src "$ROOT" --out "$SCRATCH/CV/spark1024" --shell; }      # LABEL_TAG, LABEL_MD5, LABELS
eval "$(state)"; BEFORE="$LABEL_MD5"
python apply_new_labels.py --new "$NEW" --root "$ROOT" || exit 1
eval "$(state)"
if [ "$LABEL_MD5" = "$BEFORE" ]; then
    echo "== These labels were already in use, so nothing was started."
    echo "   Detection on the labels in use ($LABELS):  sbatch train_det_1024.sbatch"
    exit 0
fi
echo "== Labels in use now: $LABELS. Starting the trainings:"
NAME="det_yolo26s_640$LABEL_TAG" sbatch --job-name="det-640$LABEL_TAG" train_det.sbatch
sbatch --job-name="det-1024$LABEL_TAG" train_det_1024.sbatch
echo "== When both are done, the new table is in $SCRATCH/CV/runs/results_table.md"
