# Results

Every result table of the project, with the file it comes from. "From the project notes" means that the number was written
down during the project and is in no file of this repository.

1. [How the scores are computed](#1-how-the-scores-are-computed)
2. [All versions](#2-all-versions)
3. [640 px against 1024 px](#3-640-px-against-1024-px)
4. [Per spacecraft](#4-per-spacecraft)
5. [Zero-shot against fine-tuned](#5-zero-shot-against-fine-tuned)
6. [Zoom models](#6-zoom-models)
7. [Where the segmentation points are lost](#7-where-the-segmentation-points-are-lost)
8. [Detector on corrected boxes](#8-detector-on-corrected-boxes)
9. [Which formula does Codabench use?](#9-which-formula-does-codabench-use)
10. [Codabench uploads](#10-codabench-uploads)
11. [Training time](#11-training-time)

## 1. How the scores are computed

- **Validation images:** all 20,000, scored at the full 1024 px. The zero-shot models were scored on a fixed part of 4,000
  images (400 per spacecraft), called `val_small` in the code.
- **Box labels:** all detection scores use the **original** boxes, except in section 8.
- **Detection:** mAP50-95 as in the COCO benchmark, averaged over the 10 spacecraft. Unless a table says something else, all
  kept boxes count (up to 10 per image), and the boxes of the 8 spacecraft on the 8-pixel grid are rounded to it.
- **Segmentation:** mIoU over body and solar panel, without the background, in two versions. "Per image" is the mean over
  all images, and a part that is missing from both the label and the prediction counts as 1. "Pooled" adds up the pixels of
  all images first.

## 2. All versions

**Validation images**

| Version | Detection mAP50-95 | Segmentation, per image | Segmentation, pooled |
|---|---|---|---|
| Zero-shot: SAM 3 + CLIP (4,000 images) | 0.117 | 0.541 | 0.587 |
| Fine-tuned, 640 px | 0.9677 | 0.8627 | 0.9447 |
| Fine-tuned, 1024 px | 0.9709 | 0.8794 | 0.9547 |
| 1024 px + zoom to 768 px (ResNet-34) + flips | 0.9709 | 0.8957 | 0.9572 |
| 1024 px + zoom to 768 px (SE-ResNeXt50) + flips | 0.9709 | 0.9108 | 0.9634 |
| 1024 px + zoom to 1024 px (SE-ResNeXt50) + flips | 0.9709 | **0.9179** | **0.9673** |

Sources: [results_table.md](../results/results_table.md), and for the zoom models
[ResNet-34, 768 px](../results/seg_zoom768/final.json), [SE-ResNeXt50, 768 px](../results/seg_zoom768_sx50/final.json),
[SE-ResNeXt50, 1024 px](../results/seg_zoom1024_sx50/final.json).

**Hidden test set:** see [section 10](#10-codabench-uploads).

## 3. 640 px against 1024 px

All 20,000 validation images, original boxes. Source: [results_table.md](../results/results_table.md), part 2.

| Metric | 640 px | 1024 px | Difference |
|---|---|---|---|
| Detection mAP50-95 | 0.9677 | 0.9709 | +0.0032 |
| Detection mAP50 | 0.9909 | 0.9899 | -0.0010 |
| Detection mAP75 | 0.9841 | 0.9841 | 0.0000 |
| Mean IoU of the best box | 0.9707 | 0.9728 | +0.0021 |
| Best boxes with IoU of at least 0.95 | 87.0% | 89.5% | +2.5 points |
| Right name | 99.98% | 99.98% | +0.00 points |
| Segmentation mIoU, pooled | 0.9447 | 0.9547 | +0.0100 |
| Body IoU, pooled | 0.9536 | 0.9635 | +0.0099 |
| Solar panel IoU, pooled | 0.9357 | 0.9458 | +0.0101 |
| Segmentation mIoU, per image | 0.8627 | 0.8794 | +0.0168 |
| Panel missed or invented | 13.1% | 11.9% | -1.1 points |

"Panel missed or invented" is a share of the images that have a panel in the label or in the prediction.

**One box or all boxes, with and without rounding.** A Codabench upload may hold only one box per image, so the second row is
the setting we submit. Sources: [640 px](../results/det_yolo26s_640/preds_val_eval.json),
[1024 px](../results/det_yolo26s_1024/preds_val_eval.json).

| Boxes | Rounded to the 8-pixel grid | mAP50-95, 640 px | mAP50-95, 1024 px |
|---|---|---|---|
| best box only | no | 0.9619 | 0.9679 |
| best box only | yes | 0.9658 | 0.9684 |
| all kept boxes | no | 0.9637 | 0.9703 |
| all kept boxes | yes | 0.9677 | 0.9709 |

## 4. Per spacecraft

All 20,000 validation images, original boxes. Panel IoU is the mean over the images with a panel in the label or in the
prediction. Source: [results_table.md](../results/results_table.md), part 3.

| Spacecraft | Box AP50-95, 640 px | Box AP50-95, 1024 px | Panel IoU, 640 px | Panel IoU, 1024 px |
|---|---|---|---|---|
| VenusExpress | 0.981 | 0.982 | 0.826 | 0.854 |
| Cheops | 0.952 | 0.974 | 0.785 | 0.793 |
| LisaPathfinder | 0.897 | 0.901 | 0.729 | 0.727 |
| ObservationSat1 | 0.979 | 0.980 | 0.863 | 0.873 |
| Proba2 | 0.993 | 0.995 | 0.841 | 0.864 |
| Proba3 | 0.993 | 0.992 | 0.626 | 0.692 |
| Proba3ocs | 0.982 | 0.985 | 0.827 | 0.842 |
| Smart1 | 0.955 | 0.958 | 0.556 | 0.569 |
| Soho | 0.980 | 0.976 | 0.676 | 0.717 |
| XMM Newton | 0.967 | 0.967 | 0.662 | 0.691 |

- LisaPathfinder has the lowest box score, because many of its labels are wrong
  ([data findings](DATA_FINDINGS.md#the-wrong-lisapathfinder-boxes)).
- Smart1 has the lowest panel score.

## 5. Zero-shot against fine-tuned

The same 4,000 validation images for every row, original boxes. "Fine-tuned" means our 640 px models. Boxes are not rounded
in these tables. Source: [zeroshot_results.md](../results/zeroshot_results.md). A metric-by-metric comparison is in
[zeroshot_vs_finetuned.md](../results/zeroshot_vs_finetuned.md).

**Find the spacecraft (names ignored)**

| Model | mAP50-95 | mAP50 | mAP75 | Mean IoU of the best box |
|---|---|---|---|---|
| YOLO26-s, fine-tuned | **0.9674** | **0.9931** | **0.9859** | **0.9580** |
| Grounding DINO | 0.8632 | 0.9514 | 0.9134 | 0.8972 |
| SAM 3 | 0.8571 | 0.9738 | 0.9608 | 0.9145 |
| OWLv2 | 0.8072 | 0.9506 | 0.9197 | 0.8826 |
| YOLOE | 0.6032 | 0.7731 | 0.6904 | 0.7551 |

**Find and name it (10 spacecraft).** CLIP names the boxes of the zero-shot detectors.

| Model | mAP50-95 | mAP50 | Right name |
|---|---|---|---|
| YOLO26-s, fine-tuned | **0.9674** | **0.9931** | **99.98%** |
| SAM 3 + CLIP | 0.1173 | 0.1272 | 21.20% |
| Grounding DINO + CLIP | 0.1121 | 0.1201 | 21.60% |
| OWLv2 + CLIP | 0.1008 | 0.1120 | 21.05% |
| YOLOE + CLIP | 0.0778 | 0.0911 | 20.18% |

**Name it, when the right box is given.** CLIP alone is right in 20.6% of the images; guessing would give 10%. With a few
labelled images per spacecraft and a simple classifier on top of CLIP, this rises to 44.2% (1 image), 75.3% (10 images) and
92.6% (100 images).

**Segmentation**

| Model | mIoU, pooled | Body IoU | Panel IoU | mIoU, per image | Whole spacecraft IoU |
|---|---|---|---|---|---|
| U-Net ResNet-34, fine-tuned | **0.9448** | **0.9543** | **0.9353** | **0.8643** | **0.9715** |
| SAM 3 | 0.5865 | 0.6730 | 0.5000 | 0.5411 | 0.9599 |
| Grounding DINO + SAM 2.1 | 0.1157 | 0.0735 | 0.1579 | 0.1543 | 0.5801 |

## 6. Zoom models

All 20,000 validation images. "Without the 4,000" leaves out the images that were used to choose the mixing weight. Sources:
the logs of [ResNet-34 at 768 px](../results/seg_zoom768/train_log.txt),
[SE-ResNeXt50 at 768 px](../results/seg_zoom768_sx50/train_log.txt) and
[SE-ResNeXt50 at 1024 px](../results/seg_zoom1024_sx50/train_log.txt).

| Model | Per image | Per image, without the 4,000 | Pooled | Body IoU | Panel IoU |
|---|---|---|---|---|---|
| 1024 px model alone | 0.8794 | 0.8792 | 0.9547 | 0.9635 | 0.9458 |
| 1024 px model alone + flips | 0.8842 | 0.8840 | 0.9562 | 0.9652 | 0.9472 |
| with zoom to 768 px, ResNet-34 | 0.8945 | 0.8941 | 0.9559 | 0.9650 | 0.9467 |
| with zoom to 768 px, ResNet-34 + flips | 0.8957 | 0.8953 | 0.9572 | 0.9663 | 0.9480 |
| with zoom to 768 px, SE-ResNeXt50 | 0.9103 | 0.9099 | 0.9624 | 0.9703 | 0.9544 |
| with zoom to 768 px, SE-ResNeXt50 + flips | 0.9108 | 0.9103 | 0.9634 | 0.9713 | 0.9555 |
| with zoom to 1024 px, SE-ResNeXt50 | 0.9171 | 0.9168 | 0.9663 | 0.9736 | 0.9591 |
| with zoom to 1024 px, SE-ResNeXt50 + flips | **0.9179** | **0.9176** | **0.9673** | **0.9745** | **0.9600** |

Both models at 768 px chose the same settings: 70% zoom model and 30% first model inside the square. The model at 1024 px chose
100% zoom model. None of them erases a panel for being small.

**Combining zoom models.** [zoom_ensemble.py](../spark-kit/zoom_ensemble.py) averages several zoom models and zoom sizes, without
any training. It chose the best combination on 4,000 validation images. This table shows the other 16,000, which played no part in
the choice. All with flips.

| Test | Chosen combination | Best single model | Combination |
|---|---|---|---|
| [ResNet-34 and SE-ResNeXt50, both trained at 768 px](../results/zoom_combinations/run1_resnet34_and_se_resnext50.txt), at 768 and 1024 px | SE-ResNeXt50 alone at 768 px, with 15% first model instead of 30% | 0.9103 | 0.9113 |
| [SE-ResNeXt50 trained at 768 px and at 1024 px](../results/zoom_combinations/run2_se_resnext50_768_and_1024.txt), at 768, 1024 and 1280 px | the model trained at 1024 px, averaged over all three sizes | 0.9176 | 0.9177 |

- Mixing in the weaker ResNet-34 model made the result worse, so the first test chose a single model. The 0.9103 in that row is from
  the training log of this model.
- In the second test, the gain is only 0.01 points, for about three times the work of the zoom model. We keep the single model.

## 7. Where the segmentation points are lost

All 20,000 validation images. A model that makes no mistake would lose 0 points; 100 points would mean a score of 0. The numbers
come from [seg_diagnose.py](../spark-kit/seg_diagnose.py). Sources: [1024 px model alone](../results/lost_points/unet_r34_1024.txt),
[ResNet-34 at 768 px](../results/lost_points/zoom768_flips.txt), [SE-ResNeXt50 at 768 px](../results/lost_points/zoom768_sx50_flips.txt),
[SE-ResNeXt50 at 1024 px](../results/lost_points/zoom1024_sx50_flips.txt). The zoom models are scored with flips, the first model
without.

**Points lost, by type of error**

| Error | 1024 px model alone | Zoom to 768 px, ResNet-34 | Zoom to 768 px, SE-ResNeXt50 | Zoom to 1024 px, SE-ResNeXt50 |
|---|---|---|---|---|
| Panel found, but wrong outline | 4.48 | 4.17 | 4.00 | **3.84** |
| Panel missed completely | 4.22 | 3.62 | 2.71 | **2.30** |
| Body outline | 2.75 | 2.47 | 2.11 | **1.90** |
| Panel invented where there is none | 0.61 | 0.17 | **0.09** | 0.17 |
| **Together** | 12.06 | 10.43 | 8.92 | **8.21** |

**Panels missed completely, by their true size**

| True size of the panel | Panels | 1024 px model alone | Zoom to 768 px, ResNet-34 | Zoom to 768 px, SE-ResNeXt50 | Zoom to 1024 px, SE-ResNeXt50 |
|---|---|---|---|---|---|
| 1-20 pixels | 576 | 92.2% | 82.1% | 76.7% | **70.7%** |
| 21-100 pixels | 496 | 81.0% | 67.9% | 56.5% | **42.5%** |
| 101-500 pixels | 995 | 52.3% | 41.6% | 21.9% | **18.5%** |
| 501-2,000 pixels | 1,372 | 15.6% | 13.8% | 8.7% | **7.4%** |
| more than 2,000 pixels | 12,479 | 0.2% | 0.3% | 0.2% | **0.1%** |
| **All sizes, number of panels** | 15,918 | 1,688 | 1,449 | 1,084 | **921** |

**Score per spacecraft** (mean per image, from the hardest to the easiest for the first model)

| Spacecraft | 1024 px model alone | Zoom to 1024 px, SE-ResNeXt50 | Panels still missed |
|---|---|---|---|
| Smart1 | 0.7749 | 0.8112 | 442 |
| Proba3 | 0.8321 | 0.9102 | 32 |
| VenusExpress | 0.8725 | 0.9050 | 0 |
| Cheops | 0.8788 | 0.9144 | 95 |
| Soho | 0.8791 | 0.9228 | 54 |
| XMM Newton | 0.8808 | 0.9234 | 146 |
| ObservationSat1 | 0.9079 | 0.9409 | 8 |
| LisaPathfinder | 0.9086 | 0.9449 | 41 |
| Proba2 | 0.9172 | 0.9397 | 77 |
| Proba3ocs | 0.9421 | 0.9667 | 26 |

- Every spacecraft got better. Smart1 stays the hardest: it has 442 of the 921 panels that are still missed.
- **Thin edges** are a large part of what is left. If errors within 1 px of a true edge were forgiven, the ResNet-34 zoom model
  would score 0.971 instead of 0.897 on 4,000 validation images. This number is from the project notes;
  [check_edges.py](../spark-kit/check_edges.py) prints it on the screen. The newer zoom models have not been tested this way.

## 8. Detector on corrected boxes

**All scores in this section use our corrected boxes** (1,187 LisaPathfinder boxes replaced, 282 of them in the validation
data). They can't be compared with the other sections. These are our own corrections, not the course's official file.

All 20,000 validation images. Sources: [results_table_corrected_boxes.md](../results/results_table_corrected_boxes.md) for the
first and the last column, [the scores of the new 640 px detector](../results/det_yolo26s_640_v2/preds_val_eval.json) for the
one in the middle.

| Metric | 640 px, trained on the original boxes | 640 px, trained on the corrected boxes | 1024 px, trained on the corrected boxes |
|---|---|---|---|
| mAP50-95 | 0.9729 | 0.9772 | **0.9816** |
| mAP50 | 0.9919 | 0.9960 | **0.9980** |
| mAP75 | 0.9899 | 0.9930 | **0.9940** |
| Mean IoU of the best box | 0.9707 | 0.9802 | **0.9823** |
| Best boxes with IoU of at least 0.95 | 87.5% | 88.4% | **91.2%** |
| Right name | 99.98% | **99.99%** | 99.98% |
| LisaPathfinder, box AP50-95 | 0.948 | **0.998** | **0.998** |

With one box per image, as in an upload, the new detectors reach 0.9768
([640 px](../results/det_yolo26s_640_v2/preds_val_eval.json)) and 0.9808
([1024 px](../results/det_yolo26s_1024_v2/preds_val_eval.json)).

**How to read this table:**

- The two 640 px detectors differ only in their training boxes. So the corrected boxes bring 0.43 points of mAP50-95 at
  640 px. The whole gain comes from LisaPathfinder. The mean box AP50-95 of the other nine spacecraft, whose boxes did not
  change, is 0.9749, against 0.9756 before.
- With the corrected boxes, 1024 px images bring another 0.44 points over 640 px.
- The old 1024 px detector has not been scored on the corrected boxes, so on the validation images the gain at 1024 px is not
  known. On the other nine spacecraft, the new 1024 px detector is as good as the old one: their mean box AP50-95 is 0.9798,
  against 0.9787 before.
- Each detector was trained once, so we don't know how much these scores vary from run to run.
- On the hidden test set, the new 1024 px detector scores 0.965, and the old one 0.9554 ([section 10](#10-codabench-uploads)). The
  new 640 px detector was not uploaded.

## 9. Which formula does Codabench use?

We don't know the exact formula that Codabench uses for segmentation. [check_rule.py](../spark-kit/check_rule.py) scored two
uploaded models on 4,000 validation images with many formulas, and with two ways to read the label masks: ours, and the one
of the course's converter. A good candidate comes close to both Codabench scores. Source: [check_rule.txt](../results/check_rule.txt), which has
all 16 combinations.

| Labels | Formula | 1024 px model | Zoom, ResNet-34 | Largest difference to Codabench |
|---|---|---|---|---|
| | **Codabench, hidden test set** | **0.8985** | **0.9092** | |
| ours | per image, only parts that are in the label | 0.8827 | 0.8963 | 0.0158 |
| ours | per image, missing part = 1 (used on this page) | 0.8802 | 0.8972 | 0.0183 |
| ours | per image, missing part left out | 0.8773 | 0.8946 | 0.0212 |
| ours | per image, with background | 0.9197 | 0.9311 | 0.0219 |
| course's converter | per image, with background | 0.8541 | 0.8625 | 0.0467 |
| ours | pixels pooled | 0.9547 | 0.9575 | 0.0562 |

No formula gives both scores exactly. The three closest ones are means per image with our labels, so we kept our labels. The
hidden test images are different from our validation images, so a small difference is expected in any case.

## 10. Codabench uploads

The final score is the mean of detection and segmentation. From the project notes; "-" means that we only have the final
score.

| Upload | File built | Detection model | Segmentation model | Detection | Segmentation | Final |
|---|---|---|---|---|---|---|
| `baseline` | 29 Nov 2026 | YOLO26-s, 640 px | U-Net, 640 px | - | - | 0.9132 |
| `zeroshot` | 1 Dec 2026 | SAM 3 + CLIP | SAM 3 | - | - | 0.3194 |
| `px1024_v2` | 22 Dec 2026 | YOLO26-s, 1024 px | U-Net, 1024 px | 0.9554 | 0.8985 | 0.927 |
| `zoom768` | 24 Dec 2026 | YOLO26-s, 1024 px | with zoom to 768 px, ResNet-34 + flips | 0.9554 | 0.9092 | 0.9323 |
| `zoom_sx50` | 25 Dec 2026 | YOLO26-s, 1024 px | with zoom to 768 px, SE-ResNeXt50 + flips | 0.9554 | **0.9248** | 0.9401 |
| `zoom_sx50_newboxes` | 26 Dec 2026 | YOLO26-s, 1024 px, corrected boxes | with zoom to 768 px, SE-ResNeXt50 + flips | **0.965** | **0.9248** | **0.9449** |
| `zoom1024_newboxes` | 26 Dec 2026 | YOLO26-s, 1024 px, corrected boxes | with zoom to 1024 px, SE-ResNeXt50 + flips | not scored yet | not scored yet | not scored yet |

- "Corrected boxes" means that the detector was trained on our own corrected boxes. The other YOLO26-s detectors in this table were
  trained on the original boxes.
- `zoom_sx50` and `zoom_sx50_newboxes` differ only in the detector. So training on the corrected boxes brought 0.96 points of
  detection on the hidden test set. This suggests that the hidden boxes of LisaPathfinder are mostly right, but we can't check that.
- The gains in segmentation carried over from the validation images to the hidden test set: +1.5 points became +1.6 when the
  ResNet-34 zoom model was replaced by SE-ResNeXt50.
- An earlier file, `px1024`, was built with the wrong input size and is left out
  ([what happened](PROJECT_HISTORY.md#step-7-train-at-full-resolution-1024-px-10-22-december)).

## 11. Training time

One NVIDIA V100 for each run. "With checks" includes the validation after every epoch. The same training can take much longer
on another day: the two 640 px detectors had the same settings and took 2.7 and 5.3 hours.

| Run | Image size | Epochs | Batch | Training only | With checks |
|---|---|---|---|---|---|
| [YOLO26-s](../results/det_yolo26s_640/results.csv) | 640 px | 30 | 32 | | 2.7 h |
| [YOLO26-s](../results/det_yolo26s_1024/results.csv) | 1024 px | 30 | 16 | | 6.2 h |
| [YOLO26-s, corrected boxes](../results/det_yolo26s_640_v2/results.csv) | 640 px | 30 | 32 | | 5.3 h |
| [YOLO26-s, corrected boxes](../results/det_yolo26s_1024_v2/results.csv) | 1024 px | 30 | 16 | | 6.4 h |
| [U-Net ResNet-34](../results/seg_unet_r34_640/log.csv) | 640 px | 20 | 12 | 3.8 h | 3.9 h |
| [U-Net ResNet-34](../results/seg_unet_r34_1024/log.csv) | 1024 px | 20 | 8 | 9.4 h | 9.8 h |
| [Zoom, ResNet-34](../results/seg_zoom768/train_log.txt) | 768 px | 10 | 12 | 7.0 h | 8.1 h |
| [Zoom, SE-ResNeXt50](../results/seg_zoom768_sx50/train_log.txt) | 768 px | 15 | 8 | 6.9 h | 7.9 h |
| [Zoom, SE-ResNeXt50, continued](../results/seg_zoom1024_sx50/train_log.txt) | 1024 px | 12 | 6 | 9.7 h | 10.4 h |

The linked files hold the epoch times. For the two U-Nets, the time with checks comes from the job logs, which are not in this
repository.
