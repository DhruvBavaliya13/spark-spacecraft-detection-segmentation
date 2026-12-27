# How to reproduce the results

Every command in order, with the time it takes and what it writes. The jobs are written for Slurm on Iris, the cluster of
the University of Luxembourg. On another cluster, change the `#SBATCH` lines at the top of the job files. `si` is the Iris
command for an interactive session on a compute node.

**Three things to know first**

- **Submit every job from the `spark-kit/` folder.** The scripts find each other there.
- **A job stopped by its time limit is not lost.** Submit the same command again, and it continues where it stopped.
- **Read the end of every log.** A finished job is not always a correct one.

"Expected" is the time given in the scripts and their guides. "Our run" is the time of the whole job on Iris, from our job
logs. Every GPU job used one NVIDIA V100.

## 0. Get the code and the data

```bash
git clone https://github.com/DhruvBavaliya13/spark-spacecraft-detection-segmentation.git
cd spark-spacecraft-detection-segmentation/spark-kit
```

Three things are not in this repository:

| What | Where it comes from | Where it goes |
|---|---|---|
| Training and validation data | the dataset card, https://huggingface.co/datasets/CVI2-UniLU/SPARK-2026 (the page may ask you to sign in), or the [Zenodo record](https://doi.org/10.5281/zenodo.10908215) (access on request) | `$SCRATCH/CV/Dataset/spark-2024-train-val/` |
| The two test sets | the course | `$SCRATCH/CV/Dataset/spark-2024-detection-test` and `spark-2024-segmentation-test`, as folders or .zip files |
| The course's `submission.py` | the starting kit of the Codabench competition | `spark-kit/` |

The folder `spark-2024-train-val` must contain `train.csv`, `val.csv`, `images/` and `mask/`. The scripts look for everything
below `$SCRATCH/CV`. Other places can be given as variables; each job file lists them at the top.

## 1. Set up the environment (once)

```bash
bash setup_env.sh                                     # on the access node; it only downloads and installs
sbatch gpu_test.sbatch                                # ends with "ALL CHECKS PASSED"
micromamba activate spark && python fetch_weights.py  # on the access node; pretrained weights
```

| Command | Expected | Output |
|---|---|---|
| `gpu_test.sbatch` | time limit 15 min | `gpu-test-<jobid>.out` |
| `fetch_weights.py` | 2 min | YOLO26 weights in `spark-kit/`, ResNet-34 in the Hugging Face cache |

If micromamba is missing, `setup_env.sh` prints how to install it.

## 2. Look at the data

```bash
si -c 8 -t 1:00:00
micromamba activate spark
python eda.py --data $SCRATCH/CV/Dataset/spark-2024-train-val --out $SCRATCH/CV/Dataset/eda_out
```

Our run took 63 seconds. It writes `summary.md`, `stats.json` and the figures. Our output is in
[results/eda/](../results/eda) and [figures/](../figures).

## 3. Prepare the data

```bash
sbatch prepare.sbatch
python inspect_labels.py --root $SCRATCH/CV/spark640 --cls LisaPathfinder --n 24 --out lisa_worst.jpg
```

| Command | Expected | Our run | Output |
|---|---|---|---|
| `prepare.sbatch` | about 15 min | 5 min (an earlier run took almost 3 h) | `$SCRATCH/CV/spark640`: images, labels, masks, `index.csv`, `label_audit.md` |

Run `inspect_labels.py` when the job is done. The picture it draws is [this one](../figures/lisa_label_errors.jpg).

## 4. Train the 640 px baselines

Both jobs can run at the same time.

```bash
sbatch train_det.sbatch
sbatch train_seg.sbatch
```

| Command | Expected | Our run | Output |
|---|---|---|---|
| `train_det.sbatch` | 3-5 h | 2 h 49 min | `runs/det_yolo26s_640`; the log ends with mAP50-95 0.9677 |
| `train_seg.sbatch` | 3-4 h | 3 h 58 min | `runs/seg_unet_r34_640`; the log ends with mIoU 0.9447 pooled, 0.8627 per image |

`runs/` stands for `$SCRATCH/CV/runs`. Expect small differences from our numbers.

## 5. Build the first Codabench file

```bash
sbatch submit_test.sbatch
```

Expected: about 15 min. Our run: 8 min. It writes `$SCRATCH/CV/submissions/baseline/submission.zip`. Upload it only if the log
says `CHECK PASSED`. The [Codabench guide](../spark-kit/README_codabench.md) explains the format and the checks.

## 6. Zero-shot comparison (optional)

SAM 3 needs an approved request: accept its licence on https://huggingface.co/facebook/sam3 and wait for the approval. The
download is about 12 GB.

```bash
bash setup_zeroshot.sh                   # once, on the access node
hf auth login                            # once, with your own Hugging Face account
python fetch_zeroshot_weights.py         # once; "--skip sam3" while you wait for the approval

for m in gdino owlv2 yoloe sam3; do MODEL=$m SUBSET=val_small sbatch zs_det.sbatch; done
METHOD=sam3 SUBSET=val_small sbatch zs_seg.sbatch
METHOD=gdino_sam2 SUBSET=val_small sbatch zs_seg.sbatch
SUBSET=val_small sbatch zs_cls.sbatch
sbatch zs_finetuned.sbatch               # our own models through the same scoring code
```

When all jobs are done, score our models on the same 4,000 images and write the comparison:

```bash
si -c 7 -t 0:30:00
micromamba activate spark && bash zs_finetuned_val_small.sh
```

| Command | Our run |
|---|---|
| `zs_det.sbatch` | YOLOE 13 min, OWLv2 25 min, Grounding DINO 29 min, SAM 3 51 min |
| `zs_seg.sbatch` | SAM 3 44 min, Grounding DINO + SAM 2.1 49 min |
| `zs_cls.sbatch` | 3 min |
| `zs_finetuned.sbatch` | 8 min |

The tables go to `runs/zeroshot_results.md` and `runs/zeroshot_vs_finetuned.md`. The upload with the best settings:

```bash
DET_MODEL=sam3 DET_PROMPTS=spacecraft CLS_MODEL=clip SEG_METHOD=sam3 OBJ_PROMPT=spacecraft PANEL_PROMPT='solar panel' sbatch zs_submit_test.sbatch
```

Our run took 6 h 45 min. Put `LIMIT=40` in front for a short test first. The [zero-shot guide](../spark-kit/README_zeroshot.md)
also describes larger runs (all 20,000 images, other prompts, SigLIP 2) that we did not do.

## 7. Train at 1024 px

Both jobs can run at the same time. They need the prepared data from step 3.

```bash
sbatch train_det_1024.sbatch
sbatch train_seg_1024.sbatch
```

| Command | Expected | Our run | Output |
|---|---|---|---|
| `train_det_1024.sbatch` | about 7 h | 6 h 29 min | `runs/det_yolo26s_1024`; mAP50-95 0.9709 |
| `train_seg_1024.sbatch` | 10-11 h | 10 h 4 min | `runs/seg_unet_r34_1024`; mIoU 0.9547 pooled, 0.8794 per image |

Both write the comparison table `runs/results_table.md` at the end. Then build the upload:

```bash
NAME=px1024_v2 DET_WEIGHTS=$SCRATCH/CV/runs/det_yolo26s_1024/weights/best.pt SEG_CKPT=$SCRATCH/CV/runs/seg_unet_r34_1024/best.pt sbatch submit_test.sbatch
```

**Check the input size in the log.** It must say `imgsz 1024` for the detector and `input original resolution` for the
segmentation. The format check can't see this mistake.

## 8. Zoom models

The zoom stage needs the 1024 px U-Net from step 7.

```bash
# ResNet-34 zoom model, 10 epochs
sbatch train_zoom.sbatch

# SE-ResNeXt50 zoom model, 15 epochs
python fetch_weights.py se_resnext50_32x4d      # once, on the access node: its pretrained encoder
OUT=$SCRATCH/CV/runs/seg_zoom768_sx50 BATCH=8 EXTRA="--encoder se_resnext50_32x4d --epochs 15 --lr 3e-4" sbatch train_zoom.sbatch

# when that is done: the same model, 12 more epochs at a larger zoom: our best segmentation
OUT=$SCRATCH/CV/runs/seg_zoom1024_sx50 BATCH=6 EXTRA="--init $SCRATCH/CV/runs/seg_zoom768_sx50/best.pt --size 1024 --epochs 12 --lr 1.5e-4" sbatch train_zoom.sbatch
```

| Run | Time limit | Our run | Output |
|---|---|---|---|
| ResNet-34 | 14 h | 9 h 13 min | `runs/seg_zoom768`; 0.8957 per image with flips |
| SE-ResNeXt50 | 14 h | 8 h 35 min | `runs/seg_zoom768_sx50`; 0.9108 per image with flips |
| SE-ResNeXt50, continued at 1024 px | 14 h | 11 h 20 min | `runs/seg_zoom1024_sx50`; 0.9179 per image with flips |

The first two uploads use the detector from step 7 (our runs took 17 and 24 min):

```bash
NAME=zoom768 DET_WEIGHTS=$SCRATCH/CV/runs/det_yolo26s_1024/weights/best.pt SEG_CKPT=$SCRATCH/CV/runs/seg_zoom768/best.pt SEG_EXTRA="--tta" sbatch submit_test.sbatch
NAME=zoom_sx50 DET_WEIGHTS=$SCRATCH/CV/runs/det_yolo26s_1024/weights/best.pt SEG_CKPT=$SCRATCH/CV/runs/seg_zoom768_sx50/best.pt SEG_EXTRA="--tta" sbatch submit_test.sbatch
```

`zoom_sx50` scored 0.9401 on the hidden test set. Our best uploads use the new detector: see [step 10](#10-correct-the-lisapathfinder-boxes).

**Combining zoom models (optional, no training).** The first model in `ZOOMS` is the one to beat:

```bash
sbatch zoom_ensemble.sbatch            # ResNet-34 and SE-ResNeXt50, at 768 and 1024 px
ZOOMS="$SCRATCH/CV/runs/seg_zoom1024_sx50/best.pt $SCRATCH/CV/runs/seg_zoom768_sx50/best.pt" OUT=$SCRATCH/CV/runs/seg_zoom_mix2 EXTRA="--sizes 768 1024 1280" sbatch zoom_ensemble.sbatch
```

Our runs took 47 min and 1 h 48 min, and neither mix was worth using ([logs](../results/zoom_combinations)). The first run used an
earlier version of the script, which did not try to leave the first model out completely.

## 9. Find out where points are lost

```bash
python seg_diagnose.py          # a few seconds; needs the scores of the 1024 px U-Net from step 7
python seg_diagnose.py --csv $SCRATCH/CV/runs/seg_zoom1024_sx50/eval_val_full_tta_per_image.csv     # the same for a zoom model
sbatch check_rule.sbatch        # needs the ResNet-34 zoom model from step 8 and the course's submission.py
```

`check_rule.sbatch` saves its predictions in `runs/check_rule` and prints the comparison in its log. Our result is in
[results/check_rule.txt](../results/check_rule.txt), and the output of `seg_diagnose.py` for four models is in
[results/lost_points/](../results/lost_points). Then, on a compute node:

```bash
si -c 4 -t 0:30:00
micromamba activate spark && python check_edges.py
```

## 10. Correct the LisaPathfinder boxes

```bash
python fix_lisa_boxes.py                                          # seconds; writes new CSV files, changes nothing else
bash new_labels.sh $SCRATCH/CV/Dataset/lisa_boxes_from_masks      # shows the changes and asks before it does anything
```

After you type `y`, `new_labels.sh` puts the boxes into `spark640`, keeps a backup, and starts two trainings in new folders:

| Job | Expected | Our run | Output |
|---|---|---|---|
| 640 px | about 3 h | 8 h 17 min, 5.3 h of it training | `runs/det_yolo26s_640_v2`; mAP50-95 0.9772 on the corrected boxes |
| 1024 px | about 7 h | 7 h 33 min | `runs/det_yolo26s_1024_v2`; mAP50-95 0.9816 on the corrected boxes |

- **From now on all detection scores use the corrected boxes.** Don't compare them with earlier ones.
- Only the 1024 px job rewrites `runs/results_table.md`. If the 640 px job ends later, run `python results_table.py` again on
  a compute node (5-10 min). In our run it ended later, so our
  [saved table](../results/results_table_corrected_boxes.md) still shows the old 640 px detector.
- To go back to the original boxes: `python apply_new_labels.py --root $SCRATCH/CV/spark640 --undo`
- Don't run `prepare.sbatch` again after this step.

The uploads with the new 1024 px detector (our runs took 36 and 32 min):

```bash
NAME=zoom_sx50_newboxes DET_WEIGHTS=$SCRATCH/CV/runs/det_yolo26s_1024_v2/weights/best.pt SEG_CKPT=$SCRATCH/CV/runs/seg_zoom768_sx50/best.pt SEG_EXTRA="--tta" sbatch submit_test.sbatch
NAME=zoom1024_newboxes DET_WEIGHTS=$SCRATCH/CV/runs/det_yolo26s_1024_v2/weights/best.pt SEG_CKPT=$SCRATCH/CV/runs/seg_zoom1024_sx50/best.pt SEG_EXTRA="--tta" sbatch submit_test.sbatch
```

`zoom_sx50_newboxes` is our best upload: 0.9449 on the hidden test set. `zoom1024_newboxes` has not been scored yet.

## Versions

Recorded on Iris on 25 December 2026:

| Package | Version | Package | Version |
|---|---|---|---|
| Python | 3.11.18 | OpenCV | 5.0.0 |
| PyTorch | 2.14.1 (CUDA 12.6) | NumPy | 2.4.6 |
| Ultralytics | 8.4.198 | pandas | 3.1.0 |
| segmentation-models-pytorch | 0.6.0 | pycocotools | 2.0.11 |
| timm | 1.0.30 | transformers | 5.24.0 |
| albumentations | 2.0.8 | | |

`setup_env.sh` installs the newest versions, so a new environment can differ from this list.
