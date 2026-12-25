# Zero-shot baselines for SPARK (add-on to the spark-kit)

Copy these files into your existing `~/spark-kit` folder on Iris, next to `spark_data.py`, `eval_det.py`,
`predict_seg.py` and the other kit scripts. They reuse `index.csv` from `prepare_data.py`, the kit's `eval_det.py`
for every detection score, and the same mIoU definitions as `train_seg.py`, so zero-shot and fine-tuned numbers are
directly comparable. Nothing here is trained on SPARK.

## What is compared

| Sub-task | Zero-shot models (text prompt only) | Fine-tuned baseline (already trained) |
|---|---|---|
| Find the spacecraft (class-agnostic box) | Grounding DINO-B, OWLv2-B/16, YOLOE-26-L, SAM 3 | YOLO26-s, scored the same way |
| Name it (10 classes) | CLIP ViT-L/14, SigLIP 2 on the crop (+ few-shot linear probe) | YOLO26-s |
| Box + name (10-class mAP) | each detector above + CLIP on every box | YOLO26-s |
| Body / panel masks | SAM 3, Grounding DINO + SAM 2.1, YOLOE-26-L-seg | U-Net ResNet-34 |
| Reference only | SAM 2.1 prompted with the ground-truth box (foreground quality when localisation is perfect) | |

## Run order

| Step | Where | Command | Notes |
|---|---|---|---|
| 0 | your computer | copy these files into `~/spark-kit` (same rsync as before) | |
| 1 | access node, once | `bash setup_zeroshot.sh` | adds transformers 5, scikit-learn, the CLIP tokenizer; leaves PyTorch alone |
| 2 | browser, once | accept the SAM 3 licence on huggingface.co/facebook/sam3 | gated; approval can take a while |
| 3 | access node, once | `hf auth login` then `python fetch_zeroshot_weights.py` | about 12 GB into `~/.cache/huggingface`; `--skip sam3` while waiting for approval |
| 4 | GPU jobs | `bash zs_submit_all.sh ablation` | prompt ablation on val_small (4,000 images) |
| 5 | GPU jobs | `bash zs_submit_all.sh final` | full validation set (20,000 images) |
| 6 | GPU job | `bash zs_submit_all.sh finetuned` | YOLO26-s and U-Net through the same evaluators, then the tables |

`bash zs_submit_all.sh all` queues steps 4-6 at once (the last job waits for the others). `DRY=1 bash zs_submit_all.sh all`
only prints the commands. If your QOS limits how many GPU jobs you can queue, submit the parts one after another.
Always submit from `~/spark-kit`. A job killed by its time limit continues where it stopped when you submit it again.

Single runs:

```bash
sbatch zs_det.sbatch                                          # Grounding DINO, "spacecraft", all val, + CLIP classes
MODEL=sam3 sbatch zs_det.sbatch                               # gdino | owlv2 | yoloe | sam3
MODEL=owlv2 PROMPTS="satellite" SUBSET=val_small CLS_MODEL=none sbatch zs_det.sbatch
sbatch zs_seg.sbatch                                          # SAM 3, "spacecraft" / "solar panel"
METHOD=gdino_sam2 sbatch zs_seg.sbatch                        # sam3 | gdino_sam2 | yoloe | gtbox_sam2
METHOD=sam3 PANEL_PROMPT="solar array" SUBSET=val_small sbatch zs_seg.sbatch
sbatch zs_cls.sbatch                                          # CLIP, readable names, + 1/10/100-shot linear probe
MODEL=siglip2 sbatch zs_cls.sbatch ; NAMES=raw FEWSHOT="" sbatch zs_cls.sbatch
python zs_report.py --runs $SCRATCH/CV/runs --out $SCRATCH/CV/runs/zeroshot_results.md   # tables, any time
```

Before a full run, a 2-minute check on a few images (interactive GPU session or a short job):
`python zs_detect.py --model gdino --index $SCRATCH/CV/spark640/index.csv --subset val_small --limit 50 --out /tmp/t.csv`

## Files

| File | What it does |
|---|---|
| `setup_zeroshot.sh` | one-time install into the existing `spark` environment |
| `fetch_zeroshot_weights.py` | downloads all checkpoints on the access node, then proves they load offline |
| `zs_common.py` | shared helpers: subsets, image loading, resume logs, the mIoU code (identical to `SegMeter`) |
| `zs_detect.py` | text prompt -> boxes (Grounding DINO, OWLv2, YOLOE, SAM 3), top-10 per image after NMS |
| `zs_classify.py` | CLIP / SigLIP 2 class for ground-truth crops or for every detected box; few-shot linear probe |
| `zs_class_names.json` | the text used for each class: `raw` dataset names or `readable` mission names; edit to try others |
| `zs_segment.py` | body / panel masks from two prompts (SAM 3, Grounding DINO + SAM 2.1, YOLOE) or the GT-box reference |
| `zs_eval_det.py` | runs the kit's `eval_det.py` class-agnostically (true class given to every box) or with classes |
| `zs_eval_seg.py` | scores any mask folder (zero-shot or `predict_seg.py` output) at full resolution, + foreground IoU |
| `zs_report.py` | collects every `*_summary.json` into `zeroshot_results.md` |
| `zs_det.sbatch`, `zs_seg.sbatch`, `zs_cls.sbatch`, `zs_finetuned.sbatch` | the GPU jobs (same layout as `train_det.sbatch`) |
| `zs_submit_all.sh` | submits the whole study |

## Where results appear

- `$SCRATCH/CV/runs/zeroshot/<run>/`: boxes, masks, `*_eval.txt` (full `eval_det.py` report), `*_summary.json`
- `$SCRATCH/CV/runs/zeroshot_results.md`: all comparison tables (also printed at the end of `zs-finetuned-<jobid>.out`)
- every `zs-*-<jobid>.out` log ends with the main numbers of that run

## How to read the numbers

- **Class-agnostic mAP** gives every box its image's true class, then runs `eval_det.py` unchanged. One spacecraft per
  image, so it measures "found it, and how tight is the box". Compare mAP50 (found it) with mAP50-95 (box matches the
  label convention): the EDA predicts a large gap for zero-shot models, because SPARK boxes are padded and snapped to an
  8-px grid that no general model knows. The `+ 8-px snap` column applies `eval_det.py --snap nearest`.
- **10-class mAP** needs the class too; zero-shot uses CLIP on each box. Expect this to be the weakest number: the
  class names are mission names a web-trained model rarely saw, and the renders differ from photos.
- **Few-shot linear probe**: CLIP stays frozen; a logistic regression is trained on k labelled crops per class. It shows
  how much of the gap a handful of labels closes, between zero-shot and full fine-tuning.
- **Segmentation**: same three mIoU definitions as `train_seg.py`, plus **foreground IoU** (spacecraft vs background).
  A zero-shot model may find the spacecraft well (high foreground IoU) but split body and panels poorly.
- **GT-box SAM 2.1** is not zero-shot (it uses the label box). It is the ceiling for "box -> mask" pipelines.

## Troubleshooting

- `Cannot load ... Run fetch_zeroshot_weights.py`: the GPU job runs offline (`HF_HUB_OFFLINE=1`); fetch on the access
  node first. For SAM 3, the licence must be accepted and `hf auth login` done before fetching.
- Out of GPU memory: the scripts split a batch automatically; to start smaller use `EXTRA="--batch 1"`.
- Faster runs: `EXTRA="--amp"` (fp16 autocast). Check that the numbers on val_small match fp32 before using it everywhere.
- YOLOE asks to install `git+https://github.com/ultralytics/CLIP.git` inside a job: rerun `setup_zeroshot.sh` on the
  access node, and keep submitting from `~/spark-kit` (its weights and text encoder live there).
- The class-agnostic score of the fine-tuned YOLO needs `$SCRATCH/CV/runs/det_yolo26s_640/preds_val.csv`
  (written by `train_det.sbatch`). Other runs: `DET_RUN=... SEG_RUN=... sbatch zs_finetuned.sbatch`.

Tested before delivery on a small synthetic SPARK-format dataset (CPU) with transformers 5.24 and Ultralytics 8.4.218:
every script and job file ran end to end, the mIoU code matched `SegMeter` exactly, and ground-truth boxes scored
mAP 1.0. The Hugging Face models were tiny random stand-ins there (no access to huggingface.co from the test
machine); YOLOE ran with its real weights. The real numbers come from your runs on Iris.
