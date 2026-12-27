# Project history

What we did, in order: why we did it, what we learned, and what went wrong. All dates are from 2026. Scores are explained
in the [README](../README.md#the-task), and every table is in [RESULTS.md](RESULTS.md).

**About the commits:** the first commits of this repository are grouped by project step. They were made when the repository was
published on 25 December, so their dates are not the dates of the work. The real dates are on this page. Later work has its own
commits.

| Step | Date | Main result |
|---|---|---|
| [1. Set up the cluster](#step-1-set-up-the-cluster-2-november) | 2 Nov | working GPU environment |
| [2. Look at the data](#step-2-look-at-the-data-first-2-november) | 2 Nov | box order and mask colours are clear |
| [3. Prepare and audit](#step-3-prepare-the-data-and-audit-every-label-3-november) | 3 Nov | box rule for each spacecraft, wrong LisaPathfinder boxes found |
| [4. Baselines at 640 px](#step-4-baselines-at-640-px-3-november) | 3 Nov | detection 0.968, segmentation 0.863 per image |
| [5. Codabench export](#step-5-codabench-export-26-29-november) | 26-29 Nov | hidden test set 0.9132 |
| [6. Zero-shot comparison](#step-6-literature-review-and-zero-shot-comparison-24-november---2-december) | 24 Nov - 2 Dec | hidden test set 0.3194 |
| [7. Training at 1024 px](#step-7-train-at-full-resolution-1024-px-10-22-december) | 10-22 Dec | hidden test set 0.927 |
| [8. Diagnosis](#step-8-find-out-where-points-are-lost-22-25-december) | 22-25 Dec | small panels are the problem |
| [9. Zoom stage](#step-9-zoom-in-then-segment-again-23-25-december) | 23-25 Dec | hidden test set 0.9323, then 0.9401 |
| [10. Corrected boxes](#step-10-correct-the-lisapathfinder-boxes-24-26-december) | 24-26 Dec | hidden test set 0.9449 |
| [11. Larger zoom, combined models](#step-11-zoom-in-further-and-combine-models-26-december) | 26 Dec | best segmentation on validation, 0.918 per image; no Codabench score yet |

## Step 1. Set up the cluster (2 November)

**Why.** All training runs on Iris, the cluster of the University of Luxembourg. Its GPU nodes have NVIDIA V100 cards.
The newest builds of PyTorch (CUDA 13) no longer support these cards, so the right version has to be chosen on purpose.

**What we did.** [setup_env.sh](../spark-kit/setup_env.sh) creates a micromamba environment called `spark` with a CUDA 12.6
build of PyTorch. [gpu_test.sbatch](../spark-kit/gpu_test.sbatch) is a short job that checks the GPU, a matrix
multiplication in full and mixed precision, and all imports.

**Result.** The test job passed on 2 November. Every training run of the project uses one V100.

## Step 2. Look at the data first (2 November)

**Why.** Some mistakes give no error message. If the box coordinates are read in the wrong order, training still runs, but
the model learns nonsense.

**What we did.** [eda.py](../spark-kit/eda.py) counts the files, reads every row, and compares boxes with masks.

**What we learned** ([data summary](../results/eda/summary.md)):

- No image or mask is missing, and no image is in both training and validation data.
- Boxes are stored as (x_min, y_min, x_max, y_max). Read that way, they overlap the masks with IoU 0.938. The other way
  gives only 0.150 ([picture](../figures/bbox_order_check.jpg)).
- 95.4% of the pixels are background, 3.5% body and 1.1% solar panel.
- The masks are JPEG files. Compression blurs the colours at the edges, so we give each pixel the nearest label colour.

## Step 3. Prepare the data and audit every label (3 November)

**Why.** Loading 1024 px images is slow, and YOLO needs its own label format. We also wanted to know exactly how the boxes
were drawn, because mAP50-95 rewards very tight matches.

**What we did.** [prepare_data.py](../spark-kit/prepare_data.py) writes 640 px copies, YOLO label files, lossless PNG masks
and `index.csv`, a table with one row per image that all other scripts use. It also compares all 80,000 boxes with their
masks. [inspect_labels.py](../spark-kit/inspect_labels.py) draws the images where they disagree most.

**What we learned** ([label audit](../results/label_audit.md)):

- 8 of the 10 spacecraft have boxes on an 8-pixel grid, with about 4 px of padding.
- Cheops boxes have 8-9 px of padding and no grid.
- LisaPathfinder boxes are tight, but many are wrong. Most of the wrong ones are only tiny dots on a much larger spacecraft
  ([picture](../figures/lisa_label_errors.jpg)). We came back to this in step 10.

**What went wrong.** The first preparation jobs were far too slow. Two of them ran into their time limits, and the next one
needed 175 minutes. The last job, with an updated script, wrote all 80,000 images again in 4.7 minutes. The logs that are
left don't say what made the earlier runs so slow.

## Step 4. Baselines at 640 px (3 November)

**Why.** Before trying anything special, we wanted two simple models with trustworthy scores.

**What we did.** Both models were pretrained and then fine-tuned on SPARK:

- **Detection:** YOLO26-s, pretrained on COCO, 30 epochs, batch 32, 2.7 hours
  ([train_det.sbatch](../spark-kit/train_det.sbatch)).
- **Segmentation:** a U-Net with a ResNet-34 encoder, pretrained on ImageNet, 20 epochs, batch 12, 3.9 hours including a
  check after every epoch ([train_seg.py](../spark-kit/train_seg.py)). The loss is cross-entropy plus Dice over body and
  panel, because the background covers about 95% of the pixels. The optimizer is AdamW.

**Result.** Detection reaches mAP50-95 0.968, with the right name in 99.98% of the images. Segmentation reaches mIoU 0.863
per image and 0.945 with all pixels pooled.

**What we learned.**

- Rounding our boxes to the 8-pixel grid, where the labels follow it, adds about 0.4 points (0.9637 to 0.9677).
- The gap between the two segmentation scores comes mostly from thin panels that are missed completely. In the pooled score
  they hardly count, because they have few pixels. In the score per image they cost a lot.

## Step 5. Codabench export (26-29 November)

**Why.** An upload in the wrong format wastes one of the 4 submissions per day. A wrong mask colour might not even give an
error, only a bad score.

**What we did.** [make_submission.py](../spark-kit/make_submission.py) builds `submission.zip` and checks it before the
upload: every row, every class name, and every mask, pixel by pixel, after the course's converter.
[submit_test.sbatch](../spark-kit/submit_test.sbatch) runs prediction, export and checks as one job.

**What went wrong.** On 28 November the first export produced no masks at all. The course's converter only reads files
that end in `.jpg`, and ours ended in `.png`. The check noticed it at once: 4,000 masks were missing. Now the same lossless
PNG content gets a `.jpg` name, which the converter opens without problems. The next export, on 29 November, passed every
check.

**Result.** First score on the hidden test set: 0.9132.

## Step 6. Literature review and zero-shot comparison (24 November - 2 December)

**Why.** Large general models can find or outline objects from a text prompt, without any training on our data. If that
were good enough, all our training would not be needed.

**What we did.** We read recent work on this question ([papers](#papers-that-guided-the-work)) and tested
Grounding DINO, OWLv2, YOLOE and SAM 3 for finding the spacecraft, CLIP for naming it, and SAM 3 and Grounding DINO with
SAM 2.1 for the masks. All were scored on the same 4,000 validation images as our own models, by the same code
([guide](../spark-kit/README_zeroshot.md)).

**What we learned** ([tables](../results/zeroshot_results.md)):

- **Finding works.** Grounding DINO reaches mAP50-95 0.863 when names are ignored, against 0.967 for our YOLO26-s.
- **Naming fails.** CLIP is right in 21% of the images, and guessing would give 10%. Detection with names drops to 0.117.
- **The outline is good, the parts are not.** SAM 3 separates the whole spacecraft from the background almost as well as our
  U-Net (IoU 0.9599 against 0.9715), but it mixes up body and panel (mIoU 0.5865 against 0.9448).
- **It is slow.** For the 20,000 detection test images, SAM 3 needed about 3 hours 20 minutes on one V100. Our 640 px
  detector needed about 2 minutes (from the job logs).

**Result.** On the hidden test set the zero-shot system scores 0.3194, against 0.9132 for the fine-tuned models.

## Step 7. Train at full resolution, 1024 px (10-22 December)

**Why.** Thin panels almost disappear when a 1024 px image is reduced to 640 px.

**What we did.** Same models, same settings, only larger images. The scripts were ready on 15 December, and both trainings
ran on 18 December: 6.2 hours for detection (batch 16) and 9.8 hours for segmentation (batch 8).
[prep_1024.py](../spark-kit/prep_1024.py) links to the original images instead of copying them.
[results_table.py](../spark-kit/results_table.py) scores both sizes with the same code.

**Result** ([table](../results/results_table.md)). Detection rises from 0.968 to 0.971 and segmentation from 0.863 to 0.879 per
image. Hidden test set: 0.927.

**What went wrong.** The first upload with the new models, on 22 December, was built wrongly. The old prediction scripts
were still in place, and they silently reduced the images to 640 px before the 1024 px models saw them. The format check
passed, because the files themselves were fine. The log gives it away: it says `imgsz 640`, and one test image got no box
at all. The upload was built again the same day with the new scripts.

**What we learned.** A format check can't tell whether the predictions make sense. Since then we check the input size in
the log. The new scripts read it from the model file.

## Step 8. Find out where points are lost (22-25 December)

**Why.** Before building something new, we wanted to know which errors cost the most.

**What we did.**

- [seg_diagnose.py](../spark-kit/seg_diagnose.py) splits the lost points of the segmentation score by type of error.
- [check_rule.py](../spark-kit/check_rule.py) tests another suspicion: maybe we read the mask colours differently from the
  course, and train on slightly wrong labels.
- [check_edges.py](../spark-kit/check_edges.py) asks how much of the loss is only thin edges.

**What we learned.**

- The 1024 px model loses 12.06 points: 4.48 from wrong panel outlines, 4.22 from panels missed completely, 2.75 from body
  outlines and 0.61 from invented panels.
- Small panels are the problem. The model misses 92% of the panels with 1-20 pixels and 52% of those with 101-500 pixels,
  but only 0.2% of those with more than 2,000.
- Our way of reading the masks was not wrong ([test result](../results/check_rule.txt)). No combination of labels and formula
  gives the Codabench scores exactly, and the closest ones use our labels and a mean per image. So the labels stayed as they
  are.
- Most errors that are left after the first zoom model (step 9) are thin edges. If errors within 1 px of a true edge were
  forgiven, its score on 4,000 validation images would rise from 0.897 to 0.971.

**What went wrong.** The job for `check_rule.py` made the predictions, but the script itself was not in the folder yet. The
last line of the log still says "exit code 0", because the job file prints the exit code of the wrong command. The error is
only visible a few lines above. The test itself ran a few minutes later.

## Step 9. Zoom in, then segment again (23-25 December)

**Why.** Step 8 showed that small panels cost the most. If the spacecraft fills more of the image, its panels have more
pixels.

**What we did.** [seg_zoom.py](../spark-kit/seg_zoom.py) adds a second model:

1. The 1024 px U-Net from step 7 finds the spacecraft. It is not trained any further.
2. A square around the spacecraft is cut out and enlarged to 768 px.
3. A second U-Net segments the square.
4. Both results are mixed: 70% second model, 30% first model. Outside the square, the first model's result stays.

The loss follows the score per image. Images with a panel of 1-500 pixels are drawn 3 times as often, and those with
501-2,000 pixels twice as often. The mix of 70/30 was chosen on 4,000 of the validation images. For the final prediction,
each model also sees the image flipped (horizontally, vertically and both), and the four results are averaged.

**Result.**

| Second model | Epochs | Validation, per image, with flips | Hidden test set, final score |
|---|---|---|---|
| ResNet-34 (23 December) | 10 | 0.8957 | 0.9323 |
| SE-ResNeXt50 (24-25 December) | 15 | 0.9108 | 0.9401 |

**What we learned.**

- Zooming in helps. With the ResNet-34 zoom model, panels missed completely fell from 1,688 to 1,449, and invented panels
  from 243 to 69.
- A stronger encoder helps more. It brought +1.5 points of segmentation on validation and +1.6 on the hidden test set, so the
  gain carried over to new images.
- Choosing the settings on validation images hardly changed the score. Without those 4,000 images, the best model scores
  0.9103 instead of 0.9108.
- With the ResNet-34 zoom model, Smart1 (0.79) and Proba3 (0.87) stay the hardest spacecraft.

## Step 10. Correct the LisaPathfinder boxes (24-26 December)

**Why.** LisaPathfinder is the weakest class of the detector (box AP50-95 0.901 at 1024 px), and the audit in step 3 showed
why: many of its boxes are wrong. In December the course published its own corrected label file. We did not use that file:
the boxes here are our own correction, made from the masks. **They are not the course's official labels.**

**What we did.** [fix_lisa_boxes.py](../spark-kit/fix_lisa_boxes.py) replaces a box only if it clearly disagrees with its mask
(IoU under 0.90). The new box is the tight box around the mask, which is the rule the good boxes of this spacecraft already
follow. [apply_new_labels.py](../spark-kit/apply_new_labels.py) writes the new boxes into the training data and keeps a backup.
It also deletes YOLO's label cache: otherwise, some versions of the library would quietly train on the old boxes again.

**Result** ([report](../results/corrected_boxes_report.md)):

- 1,187 boxes changed: 905 for training and 282 for validation.
- Tiny dot boxes fell from 13.9% to 0% of this class. The overlap of its boxes with the masks rose from 0.851 to 0.996.
- Two new detectors started on 25 December at 15:35 and finished the same evening. On the corrected validation boxes, the
  640 px one reaches mAP50-95 0.977 and the 1024 px one 0.982 ([table](RESULTS.md#8-detector-on-corrected-boxes)).
- The old and the new 640 px detector differ only in their training boxes. The new one scores 0.4 points higher (0.9729 to
  0.9772). The whole gain comes from LisaPathfinder: its box AP50-95 rises from 0.948 to 0.998.
- **It also helps on the hidden test set.** On 26 December we uploaded the same segmentation as in our 0.9401 upload, together
  with the new 1024 px detector. Detection rose from 0.9554 to 0.965, and the final score to 0.9449.

**What went wrong.** The first try to apply the new boxes, on 24 December, stopped while it was still writing its backup.
Nothing had been changed, but the backup folder was there and looked like a finished step. The next training job noticed that
the labels were still the original ones. It trained nothing and only scored the old detector again. The second try, on
25 December, worked.

**What we still don't know:**

- We can't see which boxes the hidden test set uses. The gain suggests that its LisaPathfinder boxes are mostly right.
- The old 1024 px detector has not been scored on the corrected boxes, so on the validation images we know the gain only at
  640 px.

**Two versions of the box labels.** Detection scores on the original boxes and on the corrected boxes can't be compared. We
never mix them in one table, and we always say which boxes were used.

## Step 11. Zoom in further and combine models (26 December)

**Why.** The SE-ResNeXt50 zoom model from step 9 was still getting better in its last epoch. And the errors that were left, small
panels and thin edges, need more pixels.

**What we did.**

- [seg_zoom.py](../spark-kit/seg_zoom.py) got a new option, `--init`, to continue from an earlier zoom model. We trained the
  SE-ResNeXt50 model for 12 more epochs, with the square enlarged to 1024 px instead of 768 px (batch 6, learning rate 1.5e-4,
  11 hours 20 minutes for the whole job).
- [zoom_ensemble.py](../spark-kit/zoom_ensemble.py) averages several zoom models and zoom sizes without any training. It chooses
  the best combination on 4,000 validation images and checks it on the other 16,000. We ran it twice: with the two models of
  step 9, and with both SE-ResNeXt50 models.

**Result** ([tables](RESULTS.md#6-zoom-models)).

| SE-ResNeXt50 zoom model, with flips | Validation, per image | Hidden test set, final score |
|---|---|---|
| Zoom to 768 px (step 9) | 0.9108 | 0.9449, with the new detector |
| Zoom to 1024 px | 0.9179 | not scored yet |

**What we learned.**

- A larger zoom helps again: +0.7 points on the validation images. Panels missed completely fall from 1,084 to 921. The biggest
  change is in panels of 21-100 pixels: the model now misses 42.5% of them instead of 56.5%.
- With the larger zoom, the first model is not needed inside the square any more. The best mix is 100% zoom model.
- The change of size costs something at first. After one epoch at 1024 px the model was worse than before (0.9006 against 0.9119
  on 4,000 validation images, without flips). It passed its old score in epoch 7.
- Combining models hardly helps. Mixing in the ResNet-34 model made the result worse. The best mix of the second test was the new
  model at three zoom sizes, and it scored 0.9177 instead of 0.9176 on the 16,000 images. We keep the single model.

**Still open on 27 December 2026:** the upload with this model and the new detector, `zoom1024_newboxes`, is built and passed all
checks, but it has no Codabench score yet.

## Papers that guided the work

- Dung, Chen, Chin. A Spacecraft Dataset for Detection, Segmentation and Parts Recognition. CVPR Workshops 2021.
- Velentzas, Ahuja, Tsiotras. GABI: Geometry-Aware Boundary Integration for Spacecraft Segmentation. arXiv:2606.00886, 2026.
- Hicsonmez et al. Annotation Free Spacecraft Detection and Segmentation using Vision Language Models. arXiv:2602.04699, 2026.
- Welsh et al. Post-Launch Capability Expansion of Vision-Language Models via Prompting for On-Orbit Spacecraft Inspection.
  arXiv:2606.15427, 2026.
- Liu et al. Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection. ECCV 2024.
- Carion et al. SAM 3: Segment Anything with Concepts. arXiv:2511.16719.
- Wang et al. YOLOE: Real-Time Seeing Anything. ICCV 2025.
