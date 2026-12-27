# Spacecraft detection and segmentation on SPARK 2024

This project finds a spacecraft in an image, names it, and marks its body and solar panels pixel by pixel.

<img src="figures/samples_grid.jpg" alt="Sample images of the 10 spacecraft in the dataset, one row per spacecraft" width="700">

Satellites that repair other satellites or remove debris must find and understand their target with a camera. This
project builds that part. It is a team project (team `beta_mics_26` on Codabench) for the Computer Vision course
CVIA'26 at the University of Luxembourg, started in late October 2026.

**Best score on the hidden test set so far: 0.9449** (26 December 2026).

## The task

The data is SPARK 2024, Stream 1: computer-generated images of 10 real spacecraft (VenusExpress, Cheops,
LisaPathfinder, ObservationSat1, Proba2, Proba3, Proba3ocs, Smart1, Soho, XMM Newton) under different light, distances
and backgrounds. There are 80,000 labelled images of 1024 x 1024 px: 60,000 for training and 20,000 for validation.
Every image shows one spacecraft, and all 10 are equally common.

| Task | Output | Hidden test images | Score |
|---|---|---|---|
| Detection | one box and the spacecraft's name | 20,000 | mAP50-95 |
| Segmentation | background, body or solar panel for every pixel | 4,000 | mIoU of body and panel |

- **IoU** is the overlap of two shapes divided by the area they cover together: 1 is a perfect match, 0 is no overlap.
- **mAP50-95** is the average precision of the predicted boxes, averaged over the 10 spacecraft and over ten limits for
  how well a box must fit (IoU 0.50 to 0.95).
- **mIoU** is the IoU between the predicted and the true pixels, averaged over the two parts, body and solar panel.
- The final Codabench score is the mean of the two task scores.

## Results

### Validation images

| Version | Detection mAP50-95 | Segmentation mIoU, mean per image | Segmentation mIoU, pixels pooled |
|---|---|---|---|
| Zero-shot: SAM 3 + CLIP | 0.117 | 0.541 | 0.587 |
| Fine-tuned, 640 px | 0.9677 | 0.8627 | 0.9447 |
| Fine-tuned, 1024 px | 0.9709 | 0.8794 | 0.9547 |
| 1024 px + zoom to 768 px (ResNet-34) + flips | 0.9709 | 0.8957 | 0.9572 |
| 1024 px + zoom to 768 px (SE-ResNeXt50) + flips | 0.9709 | 0.9108 | 0.9634 |
| 1024 px + zoom to 1024 px (SE-ResNeXt50) + flips | 0.9709 | **0.9179** | **0.9673** |

- Scored on all 20,000 validation images, except the zero-shot row (4,000 of them).
- The detection scores use the original box labels. The zoom stage only changes the segmentation.
- The detector trained on our corrected boxes is not in this table, because it is scored on other boxes: it reaches 0.9816
  on the corrected validation boxes ([step 10](#10-correct-the-lisapathfinder-boxes-24-26-december)).
- "Mean per image" scores every image and takes the mean. A part that is missing from both the label and the prediction
  counts as 1. "Pixels pooled" counts the pixels of all images together.

### Hidden test set (Codabench)

| Version | Detection | Segmentation | Final score |
|---|---|---|---|
| Zero-shot: SAM 3 + CLIP | - | - | 0.3194 |
| Fine-tuned, 640 px | - | - | 0.9132 |
| Fine-tuned, 1024 px | 0.9554 | 0.8985 | 0.927 |
| 1024 px + zoom to 768 px (ResNet-34) + flips | 0.9554 | 0.9092 | 0.9323 |
| 1024 px + zoom to 768 px (SE-ResNeXt50) + flips | 0.9554 | **0.9248** | 0.9401 |
| the same, with the detector trained on corrected boxes | **0.965** | **0.9248** | **0.9449** |

"-" means that we only have the final score.

**Still open (27 December 2026):** the upload with our best segmentation model, the zoom to 1024 px, is built and passed all
checks, but it has no Codabench score yet ([step 11](#11-zoom-in-further-and-combine-models-26-december)).

All tables, with the file each number comes from, are in [docs/RESULTS.md](docs/RESULTS.md).

## How the final system works

```mermaid
flowchart TD
    A["Detection test image"] --> B["YOLO26-s at 1024 px,<br/>trained on corrected boxes"]
    B --> C["Best box and name"]
    C --> D["Round the box to the 8-pixel grid<br/>(not Cheops and LisaPathfinder)"]
    D --> E["detection.csv"]

    F["Segmentation test image"] --> G["First U-Net at 1024 px<br/>finds the spacecraft"]
    G --> H["Square around the spacecraft,<br/>enlarged to 768 px"]
    H --> I["Second U-Net<br/>segments it again"]
    G -->|"30%"| J["Mix of both results,<br/>each averaged over flips"]
    I -->|"70%"| J
    J --> K["Mask: background, body, panel"]

    E --> L["submission.zip"]
    K --> L
```

This is the system with our best Codabench score. Our newest zoom model enlarges the square to 1024 px, and inside the square
only its own result counts. It is better on the validation images (0.9179 against 0.9108 per image).

## Step by step

The full story, with the reasons and the mistakes, is in [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md).

### 1. Set up the cluster (2 November 2026)

[setup_env.sh](spark-kit/setup_env.sh) builds the Python environment on Iris, the cluster of the University of
Luxembourg. [gpu_test.sbatch](spark-kit/gpu_test.sbatch) checks that it can really train on a GPU.
**Result:** all checks passed. Every training uses one NVIDIA V100.

### 2. Look at the data first (2 November)

[eda.py](spark-kit/eda.py) checks the download and answers questions that break projects silently. The boxes are stored
as (x_min, y_min, x_max, y_max): read that way they overlap the masks with IoU 0.938, the other way only 0.150.
**Result:** no missing files. 95.4% of the pixels are background, 3.5% body and 1.1% solar panel
([data summary](results/eda/summary.md)).

### 3. Prepare the data and audit every label (3 November)

[prepare_data.py](spark-kit/prepare_data.py) ([job](spark-kit/prepare.sbatch)) makes 640 px copies, YOLO label files,
PNG masks and an index of all 80,000 images. It also compares every box with its mask, and
[inspect_labels.py](spark-kit/inspect_labels.py) draws the worst cases. [spark_data.py](spark-kit/spark_data.py) holds
the shared helper functions.
**Result:** 8 of the 10 spacecraft have boxes on an 8-pixel grid, and many LisaPathfinder boxes are wrong
([label audit](results/label_audit.md)).

### 4. Train the 640 px baselines (3 November)

We fine-tune two pretrained models ([fetch_weights.py](spark-kit/fetch_weights.py) downloads them). YOLO26-s finds and
names the spacecraft ([train_det.sbatch](spark-kit/train_det.sbatch), [predict_det.py](spark-kit/predict_det.py),
[eval_det.py](spark-kit/eval_det.py)). A U-Net with a ResNet-34 encoder segments it
([train_seg.py](spark-kit/train_seg.py), [train_seg.sbatch](spark-kit/train_seg.sbatch),
[predict_seg.py](spark-kit/predict_seg.py)).
**Result:** detection mAP50-95 0.968, with the right name in 99.98% of the images. Segmentation mIoU 0.863 per image and
0.945 pooled; the gap comes mostly from thin panels that are missed completely.

### 5. Build and check the Codabench file (26-29 November)

[make_submission.py](spark-kit/make_submission.py) builds `submission.zip` and checks every row, every name and every
mask, pixel by pixel. [submit_test.sbatch](spark-kit/submit_test.sbatch) runs the whole chain
([guide](spark-kit/README_codabench.md)).
**Result:** first score on the hidden test set: 0.9132.

### 6. Compare with zero-shot models (24 November - 2 December)

Can general models that never saw SPARK do the job from a text prompt? The `zs_*` scripts
([guide](spark-kit/README_zeroshot.md)) test this on 4,000 validation images, and the same code scores our own models.
**Result:** finding the spacecraft works (Grounding DINO: mAP50-95 0.863 with names ignored, ours 0.967). Naming it fails
(CLIP is right in 21% of the images; chance is 10%), and SAM 3 mixes up body and panel (mIoU 0.587, ours 0.945).
Hidden test set: 0.3194 ([full comparison](results/zeroshot_vs_finetuned.md)).

### 7. Train at the full 1024 px (10-22 December)

Same models and settings, only larger images: [train_det_1024.sbatch](spark-kit/train_det_1024.sbatch) with
[prep_1024.py](spark-kit/prep_1024.py), and [train_seg_1024.sbatch](spark-kit/train_seg_1024.sbatch).
[results_table.py](spark-kit/results_table.py) compares both sizes ([guide](spark-kit/README_1024.md)). One upload was
built wrongly: old scripts silently fed 640 px images to the 1024 px models, and the format check still passed.
**Result:** detection 0.971, segmentation 0.879 per image. Hidden test set: 0.927.

### 8. Find out where points are lost (22-25 December)

[seg_diagnose.py](spark-kit/seg_diagnose.py) splits the 12.06 lost points of the segmentation score: wrong panel outline
4.48, panels missed completely 4.22, body outline 2.75, invented panels 0.61.
[check_rule.py](spark-kit/check_rule.py) ([job](spark-kit/check_rule.sbatch)) tests whether we read the masks in the
right way, and [check_edges.py](spark-kit/check_edges.py) measures the cost of thin edge errors.
**Result:** our way of reading the masks fits the Codabench scores best, so the labels stayed as they are. Small panels are
the problem: 92% of the panels with 1-20 pixels are missed, but only 0.2% of those with more than 2,000.

### 9. Zoom in, then segment again (23-25 December)

[seg_zoom.py](spark-kit/seg_zoom.py) ([job](spark-kit/train_zoom.sbatch)) adds a second model. The 1024 px U-Net finds
the spacecraft, a square around it is enlarged to 768 px, a second U-Net segments it, and both results are mixed. Images
with small panels are drawn up to 3 times as often in training.
**Result:** 0.8957 per image with a ResNet-34 encoder and 0.9108 with SE-ResNeXt50. Hidden test set: 0.9323 and 0.9401.

### 10. Correct the LisaPathfinder boxes (24-26 December)

[fix_lisa_boxes.py](spark-kit/fix_lisa_boxes.py) replaces only boxes that clearly disagree with their mask: 1,187 of
the 8,000 boxes of this spacecraft. [new_labels.sh](spark-kit/new_labels.sh) and
[apply_new_labels.py](spark-kit/apply_new_labels.py) put them into the training data and start two new detectors. These are
our own corrections, not the course's official file.
**Result:** on the corrected validation boxes, the new detectors reach mAP50-95 0.977 at 640 px and 0.982 at 1024 px. The old
640 px detector reaches 0.973 there, so training on the corrected boxes adds 0.4 points. On the hidden test set, the new
1024 px detector raises detection from 0.9554 to 0.965, and the final score from 0.9401 to 0.9449.

### 11. Zoom in further and combine models (26 December)

[seg_zoom.py](spark-kit/seg_zoom.py) can now continue from an earlier zoom model. We trained the SE-ResNeXt50 model for 12 more
epochs, with the square enlarged to 1024 px instead of 768 px. [zoom_ensemble.py](spark-kit/zoom_ensemble.py)
([job](spark-kit/zoom_ensemble.sbatch)) tests whether an average of several zoom models and zoom sizes is better than one model.
**Result:** 0.9179 per image, our best segmentation on the validation images. Panels missed completely fall from 1,084 to 921.
Combining hardly helps: the best mix scores 0.9177 instead of 0.9176 on 16,000 images, so we keep the single model.

## What the data taught us

![LisaPathfinder images with wrong boxes](figures/lisa_label_errors.jpg)

*The 24 LisaPathfinder images where box and mask disagree most. Green: the given box, often only a dot. Orange: the box
around the mask.*

- **Labels can be wrong.** 1,187 of the 8,000 LisaPathfinder boxes (15%) clearly disagree with their mask. Most of these
  are tiny dots with a side under 50 px.
- **Every spacecraft has its own box rule.** Eight have boxes on an 8-pixel grid with about 4 px of padding, Cheops has
  8-9 px of padding and no grid, and LisaPathfinder boxes are tight. Rounding our boxes to the grid where it applies adds
  0.4 points of mAP50-95 at 640 px, but less than 0.1 at 1024 px.
- **About 20% of the images show no solar panel.** How a score treats a missing part matters a lot.
- **The masks are JPEG files with blurred colours.** We give each pixel the nearest label colour.

More in [docs/DATA_FINDINGS.md](docs/DATA_FINDINGS.md).

## What is in this repository

| Folder | Content |
|---|---|
| [spark-kit/](spark-kit) | all scripts in one flat folder, as they run on the cluster. They import each other by name, so keep them together |
| [docs/](docs) | [project history](docs/PROJECT_HISTORY.md), [data findings](docs/DATA_FINDINGS.md), [all results](docs/RESULTS.md), [how to reproduce](docs/REPRODUCE.md) |
| [results/](results) | small result files: scores, settings, training curves and reports, one folder per run |
| [figures/](figures) | pictures of the data and the labels |

Not included: the dataset, the model weights, the predictions, the full logs, and the course's `submission.py`.

## How to run it

The jobs are written for Slurm on the Iris cluster. The data goes to `$SCRATCH/CV/Dataset`, and the course's
`submission.py` into `spark-kit/`. This is the short way to the best system:

```bash
cd spark-kit
bash setup_env.sh                                  # once: Python environment "spark"
micromamba activate spark
python fetch_weights.py se_resnext50_32x4d         # once: all pretrained weights
sbatch prepare.sbatch                              # 640 px copies, labels, index

# when the preparation is done: repair the wrong LisaPathfinder boxes (on a compute node)
python fix_lisa_boxes.py
python apply_new_labels.py --new $SCRATCH/CV/Dataset/lisa_boxes_from_masks --root $SCRATCH/CV/spark640

# then both 1024 px models
sbatch train_det_1024.sbatch                       # detector, about 7 h
sbatch train_seg_1024.sbatch                       # first U-Net, about 10-11 h

# when the first U-Net is done: the zoom model
OUT=$SCRATCH/CV/runs/seg_zoom768_sx50 BATCH=8 EXTRA="--encoder se_resnext50_32x4d --epochs 15 --lr 3e-4" sbatch train_zoom.sbatch

# when all trainings are done: predictions, submission.zip and all checks
NAME=zoom_sx50_newboxes DET_WEIGHTS=$SCRATCH/CV/runs/det_yolo26s_1024_v2/weights/best.pt SEG_CKPT=$SCRATCH/CV/runs/seg_zoom768_sx50/best.pt SEG_EXTRA="--tta" sbatch submit_test.sbatch
```

The zoom to 1024 px continues from the zoom model above and takes about 11 more hours:
[step 8 of the guide](docs/REPRODUCE.md#8-zoom-models).

Where the data goes, what each job writes and how long it takes: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Limits and next steps

- **Zoom to 1024 px:** our best segmentation model still needs a Codabench score.
- **Small and thin panels** stay the hardest part. The best model still misses 71% of the panels with 1-20 pixels.
- **Combining zoom models** hardly helped. All of them are U-Nets with the same first model. A different kind of network might
  add more, but we have not tried that.
- **Corrected boxes:** they are our own correction, not the course's official file. The old 1024 px detector has not been
  scored on them, so for 1024 px we know the gain only from the hidden test set.
- **The exact Codabench formula** for segmentation is not known to us. A mean per image comes closest to our scores.
- **Zero-shot models** were tested on 4,000 validation images, with one text prompt per target.
- **All images are synthetic.** Nothing here shows how the models do on real photos.

## Credits

- **Team:** `beta_mics_26`, course CVIA'26, University of Luxembourg. Author of this repository: Dhruv Bavaliya.
- **Dataset:** Rathinam, A., Mohamed Ali, M. A., Gaudilliere, V., & Aouada, D. (2024). SPARK 2024: Datasets for
  Spacecraft Semantic Segmentation and Spacecraft Trajectory Estimation. Zenodo. https://doi.org/10.5281/zenodo.10908215.
  Three pictures in `figures/` show training and validation images from this dataset.
- **Computing:** the experiments ran on the HPC facilities of the University of Luxembourg (https://hpc.uni.lu).
- **Models and libraries:** Ultralytics YOLO26, segmentation_models_pytorch, Grounding DINO, OWLv2, YOLOE, SAM 3, SAM 2.1,
  CLIP.
- **AI tools:** AI tools (Claude) were used to help write documentation.
