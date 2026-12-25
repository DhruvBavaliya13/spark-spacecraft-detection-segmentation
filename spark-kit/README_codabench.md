# Codabench submission (SPARK, CVIA'26)

## What Codabench wants

One `submission.zip` per upload, with the files at the top of the zip (not a zipped folder):

| File | Task | Content |
|---|---|---|
| `detection.csv` | 1, detection | header `filename,class,bbox`; one row per detection test image, e.g. `test_00000_img.jpg,VenusExpress,"(100, 200, 300, 400)"`. Class names are case-sensitive; box is `(x_min, y_min, x_max, y_max)` |
| `test_00000_layer.npz`, ... | 2, segmentation | one per segmentation test image (`test_00000_img.jpg`), made from mask images by the course's `submission.py` |

Limit: 4 submissions per day, 200 in total.

## What this kit submits

| Task | Model | Export | Validation (20,000 images) |
|---|---|---|---|
| Detection | YOLO26-s, 640 px (`det_yolo26s_640/weights/best.pt`) | highest-scoring box per image, original pixels, x-first, snapped to the 8-px grid for the 8 grid classes (not Cheops, LisaPathfinder), whole pixels | mAP50-95 0.966, top-1 IoU 0.971, class accuracy 99.98% |
| Segmentation | U-Net ResNet-34, 640 px (`seg_unet_r34_640/best.pt`) | masks at 1024 x 1024, black/red/blue PNG like the given masks, converted by `submission.py` | mIoU 0.945 pooled, 0.863 per image |

Codabench scores the hidden test labels and may define its metrics differently, so expect similar, not
identical, numbers.

## How the course's submission.py works

It reads every `.jpg` in the input folder, thresholds each R, G, B channel at half its maximum and saves a
boolean array (H, W, 3) under the key `data`: red = body, blue = panel. So it needs colour masks
(the default `MASK_FORMAT=colour`). It only looks at `.jpg` names but opens files by content, so the kit
passes your lossless PNG masks under a `.jpg` name: no JPEG noise reaches the thresholding.

## One-time setup

1. Unzip this kit into `~/spark-kit` on Iris, next to `predict_det.py`, `predict_seg.py` and `spark_data.py`.
2. Download `submission.py` from the Codabench competition (Files / starting kit) and copy it to Iris:
   `rsync -avP -e "ssh -p 8022" ~/Downloads/submission.py <your-login>@access-iris.uni.lu:spark-kit/`
3. Test sets: the job looks in `$SCRATCH/CV/Dataset` for `spark-2024-detection-test` and
   `spark-2024-segmentation-test`, as folders or as the course .zip files (unzipped next to the zip on the
   first run). Anywhere else: `DET_TEST=/path/... SEG_TEST=/path/... sbatch submit_test.sbatch`.

## Run

```bash
cd ~/spark-kit && sbatch submit_test.sbatch
squeue -u $USER
tail -40 codabench-<jobid>.out          # ends with CHECK PASSED and the command to download the zip
```

About 15 minutes on one V100. Output in `$SCRATCH/CV/submissions/baseline/`: `submission.zip`,
`manifest.json` (what went in), `preds_test_det.csv`, `masks/`. Every export also adds a row to
`$SCRATCH/CV/submissions/submissions_log.csv`; write the Codabench score in its last column.

If `submission.py` is missing, the job still makes the predictions and then prints how to finish with
`bash $SCRATCH/CV/submissions/baseline/export_cmd.sh` on a CPU node (`si -c 4 -t 0:30:00`).

## Upload

```bash
rsync -avP -e "ssh -p 8022" <your-login>@access-iris.uni.lu:$SCRATCH/CV/submissions/baseline/submission.zip ~/Downloads/
python3 make_submission.py check ~/Downloads/submission.zip      # optional, on your Mac; needs only numpy
```

Codabench, the competition, **My Submissions**, upload `submission.zip`, wait until the status is
Finished. If it says Failed, open its error log. Don't re-zip the file on the Mac: Finder's Compress adds
`__MACOSX/` and `.DS_Store` entries.

## What the checks cover

- `detection.csv`: exact header, one row per test image and nothing else, official class names
  (case-sensitive), every box parses as `(x0, y0, x1, y1)` with x0 < x1, y0 < y1, inside the image.
- Masks: one `.npz` per segmentation test image, named `<id>_layer.npz`, image-sized. Every `.npz` is
  decoded again and compared pixel by pixel with the mask it came from, so a converter expecting another
  encoding is caught here and not on the leaderboard.
- The zip: files at the top level, no folders, no macOS files, readable (CRC test).
- Sanity numbers printed for you: predicted class counts (the test set is probably balanced), median box
  size (~300 px expected), body/panel pixel shares (training data: 3.5% / 1.1%).

## If the check fails

| Message | Fix |
|---|---|
| `The converter failed` / `wrong number of bands` | masks were made with `MASK_FORMAT=index`; the course's `submission.py` needs colour masks (the default). Rerun without it |
| `body and panel merge` | the converter only keeps spacecraft vs background: send Claude `submission.py` before uploading |
| `No ... test set found` / `Several ... test folders` | set `DET_TEST` / `SEG_TEST` to the folder or the .zip |
| `images have no mask` / `missing` | the masks or predictions were made on a different folder: rerun with `FORCE=1` |

## Submission rules for the team

- The first upload is the baseline: a format test and the reference score.
- Decide every change on the 20,000 validation images first; submit only clear gains, one change per
  submission (its own `NAME`), and note each score in `submissions_log.csv`. With 4 a day, tuning on the
  leaderboard would only fit its noise.
