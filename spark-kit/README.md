# SPARK 2024 kit (CVIA'26 course project)

Scripts for the detection (task 1) and segmentation (task 2) baselines on the ULHPC Iris cluster.
Everything runs as Slurm batch jobs; nothing trains on the access node.

## Run order

| Step | Where | Command | Takes |
|---|---|---|---|
| 0 | your Mac | copy this folder to `~/spark-kit` on Iris (rsync) | 1 min |
| 1 | access node, once | `micromamba activate spark && python fetch_weights.py` | 2 min |
| 2 | batch job | `sbatch prepare.sbatch` | ~15 min |
| 3 | GPU job | `sbatch train_det.sbatch` | ~3-5 h |
| 4 | GPU job | `sbatch train_seg.sbatch` | ~3-4 h |

Run steps 3 and 4 at the same time: each uses one GPU. Always submit from `~/spark-kit`.
To queue all three at once, so training starts as soon as preparation succeeds:

```bash
PREP=$(sbatch --parsable prepare.sbatch)
sbatch --dependency=afterok:$PREP train_det.sbatch
sbatch --dependency=afterok:$PREP train_seg.sbatch
squeue -u $USER        # watch the queue
```

A job killed by its time limit resumes when you submit the same command again.

Paths: the scripts expect the dataset at `$SCRATCH/CV/Dataset/spark-2024-train-val` and write to
`$SCRATCH/CV/spark640` and `$SCRATCH/CV/runs`. Override with variables, e.g. `DATA=/other/path sbatch prepare.sbatch`.

Sanity check before long runs (interactive GPU session, `si-gpu -G 1 -c 7 -t 1:00:00`): a model must memorise
100 images, so mIoU on them should approach 1.0:
`python train_seg.py --root $SCRATCH/CV/spark640 --out $SCRATCH/CV/runs/overfit100 --overfit 100 --epochs 40`

## Experiments

Change one thing per run and give each run its own name, so every result is one row of the ablation table:

```bash
NAME=det_yolo26m_640 MODEL=yolo26m.pt sbatch train_det.sbatch            # bigger detector
NAME=det_yolo26s_noflip EXTRA="fliplr=0" sbatch train_det.sbatch         # no mirror images
python fetch_weights.py resnet50                                          # new encoders: fetch first
OUT=$SCRATCH/CV/runs/seg_unet_r50 EXTRA="--encoder resnet50" sbatch train_seg.sbatch
OUT=$SCRATCH/CV/runs/seg_dlv3p EXTRA="--arch deeplabv3plus" sbatch train_seg.sbatch
```

## Files

| File | What it does |
|---|---|
| `spark_data.py` | shared helpers: class list, CSV reading (x-first boxes), mask decoding, the 8-px-grid class list |
| `prepare_data.py` / `prepare.sbatch` | 640 px copies, YOLO labels, PNG masks, `index.csv`, lists, `spark640.yaml`, `label_audit.md` |
| `train_det.sbatch` | YOLO training (Ultralytics), then full-validation predictions and scoring |
| `predict_det.py` | detector predictions on val or test images, written in original pixels |
| `eval_det.py` | COCO mAP@[.5:.95], mAP50, mAP75 plus diagnostics; tests 8-px snapping and top-k |
| `train_seg.py` / `train_seg.sbatch` | U-Net ResNet-34 training, then full-resolution evaluation |
| `predict_seg.py` | saves predicted masks (PNG, original resolution) for test or val images |
| `eda.py` | data check and exploratory analysis (week 1) |
| `fetch_weights.py` | downloads pretrained weights on the access node so GPU jobs never need internet |
| `setup_env.sh` / `gpu_test.sbatch` | one-time environment setup and GPU check (week 1) |

## Where results appear

- `prepare-<jobid>.out`, plus `$SCRATCH/CV/spark640/label_audit.md`
- `det-yolo-<jobid>.out`, ending with the full-val mAP table; run folder `$SCRATCH/CV/runs/det_yolo26s_640`
- `seg-unet-<jobid>.out`, ending with the full-resolution mIoU; run folder `$SCRATCH/CV/runs/seg_unet_r34_640`

## Conventions

- Boxes are `(x_min, y_min, x_max, y_max)` in original pixels everywhere.
- Class ids are the official ones: VenusExpress 0 ... XMM Newton 9.
- Segmentation labels: 0 background, 1 body, 2 solar panel. mIoU is the mean of body and panel.
- The 1024 px originals are never modified. Final numbers are always computed on the full 20,000-image
  validation set, at original resolution.
