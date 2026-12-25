# 1024 px training kit

Same models and settings as the 640 px runs, now on the original 1024 px images. Copy the files into
`$SCRATCH/CV/spark-kit` on Iris. They replace `train_seg.py`, `predict_seg.py`, `predict_det.py` and
`apply_new_labels.py` (the new versions still work for the 640 px models).

## Step 1. Now: start both trainings

Drag `spark-kit-1024.zip` into `CV/spark-kit` in VS Code, then in the Iris terminal:

```bash
cd $SCRATCH/CV/spark-kit
unzip -o spark-kit-1024.zip
sbatch train_det_1024.sbatch
sbatch train_seg_1024.sbatch
squeue -u $USER
```

| Job | What it trains | Time on one V100 (estimate) | Run folder in `$SCRATCH/CV/runs` |
|---|---|---|---|
| `det-1024` | YOLO26-s, 30 epochs | about 7 h | `det_yolo26s_1024` |
| `seg-1024` | U-Net ResNet-34, 20 epochs | about 10-11 h | `seg_unet_r34_1024` |

There is no preparation step: the detection job links to the original images by itself in a few seconds.

**After about an hour**, check that both are learning. Each line is one finished epoch:

```bash
cut -d, -f1,8,9 $SCRATCH/CV/runs/det_yolo26s_1024/results.csv     # epoch, mAP50, mAP50-95
cut -d, -f1,5,6,7 $SCRATCH/CV/runs/seg_unet_r34_1024/log.csv      # epoch, mIoU, body, panel
```

After epoch 1 the 640 px runs were at mAP50-95 0.917 and mIoU 0.867, so expect numbers in that area.

**If a job stops at its time limit**, submit the same command again. It continues from the last epoch.

## Step 2. When both jobs are done: the table

```bash
cat $SCRATCH/CV/runs/results_table.md
```

It compares zero-shot, 640 px and 1024 px for every part, scored on the same images by the same code. If only one
job was done when it was written, run `si -c 4 -t 0:30:00`, then `micromamba activate spark`, then
`python results_table.py` in spark-kit.

## Step 3. When the corrected labels are there

Put the zip on Iris as `$SCRATCH/CV/Dataset/corrected_ground_truth_labels.zip`, then on the access node:

```bash
cd $SCRATCH/CV/spark-kit
bash new_labels.sh
```

It first shows what would change and asks. After `y` it puts the new boxes into `spark640` (with a backup; the
1024 px data uses the same label files) and starts two detection trainings, each in a new folder, so no old result
is overwritten:

| Job | Run folder | Time (estimate) |
|---|---|---|
| `det-640_v2` | `det_yolo26s_640_v2` | about 3 h |
| `det-1024_v2` | `det_yolo26s_1024_v2` | about 7 h |

Both resolutions are retrained so the 640 / 1024 comparison is on the same labels. Segmentation is not trained
again: the masks were already right. The table is rewritten at the end, with every model (zero-shot too) re-scored on the
corrected boxes.

- Don't rerun `prepare.sbatch` and don't edit `train.csv` / `val.csv`: `new_labels.sh` does all of it.
- If its report says **Change needed** under "Snapping", send that report to Claude before the next Codabench upload.
- Undo: `python apply_new_labels.py --root $SCRATCH/CV/spark640 --undo`

## Step 4. Codabench upload with the 1024 px models

Only if they beat 640 px in the table:

```bash
cd $SCRATCH/CV/spark-kit
NAME=px1024 DET_WEIGHTS=$SCRATCH/CV/runs/det_yolo26s_1024/weights/best.pt SEG_CKPT=$SCRATCH/CV/runs/seg_unet_r34_1024/best.pt sbatch submit_test.sbatch
```

After the corrected labels, use `det_yolo26s_1024_v2` in that command. `predict_det.py` and `predict_seg.py` read
the 1024 px size from the model files.

## What is the same and what changed, compared with 640 px

| | 640 px runs | 1024 px runs |
|---|---|---|
| Images | 640 px copies | the original 1024 px images |
| Detection | YOLO26-s, COCO weights, 30 epochs, batch 32 | same, batch 16 (YOLO still updates every 64 images) |
| Segmentation | U-Net ResNet-34, ImageNet weights, 20 epochs, batch 12 | same, batch 8 |
| Augmentation, loss, optimizer | | same |
| Scoring | 1024 px boxes and masks, 20,000 validation images | same |

Batches are smaller because 1024 px needs 2.56 times the GPU memory. If the detection batch still doesn't fit,
Ultralytics halves it by itself (version 8.4.13 or newer).

## Files

| File | What it does |
|---|---|
| `train_det_1024.sbatch`, `train_seg_1024.sbatch` | the two GPU jobs |
| `prep_1024.py` | the 1024 px dataset for YOLO, made of links (run by the detection job) |
| `results_table.py` | the comparison table |
| `new_labels.sh`, `apply_new_labels.py` | switch to the corrected labels |
| `train_seg.py`, `predict_seg.py`, `predict_det.py` | updated versions of the kit's scripts |
