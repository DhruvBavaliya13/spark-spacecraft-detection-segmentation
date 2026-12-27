# Data findings

What we learned about the SPARK 2024 Stream 1 data before and during training, and what each finding changed in the code.

Sources: [results/eda/summary.md](../results/eda/summary.md) (counts over all rows, pixel statistics from 300 images) and
[results/label_audit.md](../results/label_audit.md) (all 80,000 images).

## The data in short

| | Training | Validation |
|---|---|---|
| Labelled images | 60,000 | 20,000 |
| Images per spacecraft | 6,000 | 2,000 |
| Images without any solar panel pixel | 20.7% | 20.4% |

- Every image is 1024 x 1024 px and shows one spacecraft.
- No image or mask is missing, no box is unreadable or outside the image, and no image is in both parts.
- Average share of the pixels: background 95.4%, body 3.5%, solar panel 1.1%.
- The box side (square root of the box area) has a median of 299 px. 24.3% of the boxes touch the image border, so part of
  the spacecraft is cut off.

![Number of images per spacecraft](../figures/eda/class_counts.png)

More plots: [box sizes](../figures/eda/box_sizes.png), [box tightness](../figures/eda/box_tightness.png),
[mask shares](../figures/eda/mask_shares.png), [lighting](../figures/eda/lighting.png).

## The box rule of each spacecraft

We compared every given box with the tight box around the mask, the smallest box that holds all body and panel pixels.

| Spacecraft | How the boxes are drawn | On the 8-pixel grid | Median padding, left / top / right / bottom | Mean IoU with the tight box | Images without a panel |
|---|---|---|---|---|---|
| VenusExpress | 8-pixel grid, padded | 97.6% | 4 / 4 / 4 / 4 px | 0.937 | 0.0% |
| Cheops | padded, no grid | 0.0% | 9 / 8 / 8 / 9 px | 0.896 | 0.9% |
| LisaPathfinder | tight, but many are wrong | 0.1% | 0 / 0 / 0 / 0 px | 0.851 | 43.9% |
| ObservationSat1 | 8-pixel grid, padded | 98.3% | 4 / 4 / 4 / 4 px | 0.956 | 0.3% |
| Proba2 | 8-pixel grid, padded | 99.3% | 4 / 4 / 4 / 4 px | 0.954 | 3.6% |
| Proba3 | 8-pixel grid, padded | 97.2% | 4 / 4 / 4 / 4 px | 0.956 | 0.7% |
| Proba3ocs | 8-pixel grid, padded | 99.7% | 4 / 3 / 4 / 4 px | 0.944 | 52.3% |
| Smart1 | 8-pixel grid, padded | 97.6% | 4 / 4 / 4 / 4 px | 0.914 | 26.2% |
| Soho | 8-pixel grid, padded | 99.2% | 4 / 4 / 4 / 4 px | 0.921 | 35.5% |
| XMM Newton | 8-pixel grid, padded | 98.6% | 4 / 3 / 3 / 4 px | 0.954 | 43.1% |

"On the 8-pixel grid" means that all four coordinates are multiples of 8. For the eight spacecraft on the grid, the rule that
fits most boxes is "round outward to the next multiple of 8". It reproduces 51.4% (Smart1) to 75.3% (Proba3ocs) of the boxes
exactly.

## What each finding changed in the code

| Finding | Why it matters | What we did |
|---|---|---|
| Boxes are stored as (x_min, y_min, x_max, y_max): IoU with the masks 0.938, against 0.150 for the other order | in the wrong order, training still runs but learns nonsense | [spark_data.py](../spark-kit/spark_data.py) reads all boxes in this order, for every script |
| The masks are JPEG files with blurred colours at the edges | a test for pure red or pure blue would lose edge pixels | `decode_mask_bgr` in [spark_data.py](../spark-kit/spark_data.py) picks the nearest label colour, and the prepared masks are lossless PNG files |
| 8 of the 10 spacecraft have boxes on an 8-pixel grid | a perfectly tight box would still lose IoU | [eval_det.py](../spark-kit/eval_det.py) and [make_submission.py](../spark-kit/make_submission.py) round the boxes of these 8 to the nearest multiple of 8. On validation this adds 0.4 points of mAP50-95 at 640 px, and less than 0.1 at 1024 px |
| Cheops and LisaPathfinder don't use the grid | rounding would make their boxes worse | their boxes are never rounded |
| About 95% of the pixels are background | a model could score well on all pixels and still miss the panels | [train_seg.py](../spark-kit/train_seg.py) adds a Dice loss over body and panel, and mIoU leaves out the background |
| About 20% of the images show no solar panel | the score depends on how a missing part is counted | [train_seg.py](../spark-kit/train_seg.py) reports the score in three ways: pooled, missing part = 1, and missing part left out |
| About 15% of the LisaPathfinder boxes are clearly wrong | the detector learns wrong boxes, and right predictions count as wrong | [fix_lisa_boxes.py](../spark-kit/fix_lisa_boxes.py) replaces them, and [seg_zoom.py](../spark-kit/seg_zoom.py) cuts its training squares around the mask instead of the given box |

## The wrong LisaPathfinder boxes

![LisaPathfinder images with wrong boxes](../figures/lisa_label_errors.jpg)

*The 24 images where box and mask disagree most. Green: the given box. Orange: the box around the mask.*

- 82.1% of the 8,000 boxes of this spacecraft are right: they lie within 1 px of the tight box.
- 1,187 boxes (15%) clearly disagree with the mask: their IoU with the tight box is under 0.90.
- Most of these are tiny. 13.9% of all boxes have a side under 50 px and look like dots on a much larger spacecraft.
- The label audit says that 19.8% of the boxes cut into the spacecraft. That count includes boxes that are only 1 px too
  small.
- The masks of these images are right, so they can be used to repair the boxes.

[fix_lisa_boxes.py](../spark-kit/fix_lisa_boxes.py) replaces boxes with an IoU under 0.90 with the tight box. The
[report](../results/corrected_boxes_report.md) shows the effect:

| LisaPathfinder boxes | Before | After |
|---|---|---|
| Boxes changed | | 1,187 (905 training, 282 validation) |
| Mean IoU with the tight box | 0.851 | 0.996 |
| Tiny boxes (side under 50 px) | 13.9% | 0.0% |
| Boxes that cut more than 1 px into the spacecraft | 16.1% | 1.3% |
| Boxes within 1 px of the tight box | 82.1% | 96.9% |

The 16.1% is not in the report. We counted it for this page in the original labels, with the same rule as the 1.3%.

The boxes of the other nine spacecraft did not change. These are our own corrections, not the course's official file. The
original files were not touched.

**Did it help?** Yes. A detector trained on the corrected boxes scores 0.965 on the hidden test set, and the same detector trained
on the original boxes 0.9554 ([all uploads](RESULTS.md#10-codabench-uploads)).

## Do we read the masks like the course does?

The course's converter `submission.py` uses another colour limit than we do: half of the brightest value of each colour in
the image. [check_rule.py](../spark-kit/check_rule.py) ran it on the 4,000 label masks of the small validation set and compared
both readings ([result](../results/check_rule.txt)):

- For the body, both readings are almost the same (IoU 0.9991 per image).
- For the panel they differ (IoU 0.7306 per image). In 831 images the converter finds panel pixels where our reading finds
  none, and in 3,993 images it marks some pixels as body and panel at once.
- Our reading, together with a mean per image, comes closest to our Codabench scores. So we kept it.
