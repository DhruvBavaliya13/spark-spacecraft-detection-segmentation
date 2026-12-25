# Zero-shot vs fine-tuned on SPARK

Validation tables: `$SCRATCH/CV/runs/zeroshot_results.md`

## Detection, class-agnostic (find the spacecraft)

Best of 4 zero-shot runs (val_small subset): **Grounding DINO-B 'spacecraft' (zero-shot)** vs **YOLO26-s (fine-tuned)**

| Metric | Zero-shot | Fine-tuned | Fine-tuned minus zero-shot | Higher |
|---|---|---|---|---|
| mAP50-95 (main) | 0.8632 | 0.9674 | +0.1042 | fine-tuned |
| mAP50 | 0.9514 | 0.9931 | +0.0417 | fine-tuned |
| mAP75 | 0.9134 | 0.9859 | +0.0725 | fine-tuned |
| top-1 IoU | 0.8972 | 0.9580 | +0.0608 | fine-tuned |
| top-1 IoU >= 0.95 | 0.6020 | 0.8420 | +0.2400 | fine-tuned |
| + 8-px snap mAP50-95 | 0.8678 | 0.9719 | +0.1041 | fine-tuned |

Winner on mAP50-95: **fine-tuned** (fine-tuned higher on 6 of 6 metrics).

## Detection, 10 classes (find it and name it)

Best of 4 zero-shot runs (val_small subset): **SAM 3 'spacecraft' + clip readable names (zero-shot)** vs **YOLO26-s (fine-tuned)**

| Metric | Zero-shot | Fine-tuned | Fine-tuned minus zero-shot | Higher |
|---|---|---|---|---|
| mAP50-95 (main) | 0.1173 | 0.9674 | +0.8501 | fine-tuned |
| mAP50 | 0.1272 | 0.9931 | +0.8659 | fine-tuned |
| mAP75 | 0.1263 | 0.9859 | +0.8596 | fine-tuned |
| top-1 IoU | 0.8998 | 0.9580 | +0.0582 | fine-tuned |
| top-1 IoU >= 0.95 | 0.0980 | 0.8420 | +0.7440 | fine-tuned |
| + 8-px snap mAP50-95 | 0.1168 | 0.9719 | +0.8551 | fine-tuned |
| top-1 class accuracy | 0.2120 | 0.9998 | +0.7878 | fine-tuned |

Winner on mAP50-95: **fine-tuned** (fine-tuned higher on 7 of 7 metrics).

## Segmentation (body, solar panel), full resolution

Best of 2 zero-shot runs (val_small subset): **SAM 3 'spacecraft' / 'solar panel' (zero-shot)** vs **U-Net ResNet-34 (fine-tuned, val_small)**

| Metric | Zero-shot | Fine-tuned | Fine-tuned minus zero-shot | Higher |
|---|---|---|---|---|
| mIoU pooled (main) | 0.5865 | 0.9448 | +0.3583 | fine-tuned |
| body IoU | 0.6730 | 0.9543 | +0.2813 | fine-tuned |
| panel IoU | 0.5000 | 0.9353 | +0.4353 | fine-tuned |
| per-image (absent=1) | 0.5411 | 0.8643 | +0.3232 | fine-tuned |
| per-image (absent skipped) | 0.5394 | 0.8606 | +0.3212 | fine-tuned |
| foreground IoU | 0.9599 | 0.9715 | +0.0116 | fine-tuned |

Winner on mIoU pooled: **fine-tuned** (fine-tuned higher on 6 of 6 metrics).

## Classification of ground-truth crops (10 classes, chance = 0.10)

Best of 1 zero-shot runs (val_small subset): **clip, readable names (zero-shot)**

No fine-tuned row in this table (run `sbatch zs_finetuned.sbatch`).
Reference: YOLO26-s names the spacecraft correctly in 99.98% of val images (baseline notes); best zero-shot zero-shot accuracy: 0.2060.

## Codabench test set (hidden labels, the official scorer)

| Submission | Created | Type | Detection | Segmentation | Codabench score |
|---|---|---|---|---|---|
| baseline | 2026-11-29 10:14:30 | fine-tuned | $SCRATCH/CV/runs/det_yolo26s_640/weights/best.pt | $SCRATCH/CV/runs/seg_unet_r34_640/best.pt | 0.9132 |
| zeroshot | 2026-12-01 23:17:10 | zero-shot | zero-shot sam3 'spacecraft' + clip (readable names) | zero-shot sam3 'spacecraft' / 'solar panel' | 0.3194 |

Fill in the Codabench score of each upload in submissions_log.csv (or use --score NAME=VALUE) to compare on the test set.

## Summary

| Task | Higher | Gap on the main metric (fine-tuned minus zero-shot) |
|---|---|---|
| Detection, class-agnostic (find the spacecraft) | fine-tuned | +0.1042 |
| Detection, 10 classes (find it and name it) | fine-tuned | +0.8501 |
| Segmentation (body, solar panel), full resolution | fine-tuned | +0.3583 |
| Classification of ground-truth crops (10 classes, chance = 0.10) | fine-tuned | +0.7938 |

## Best zero-shot settings for the Codabench submission

```bash
DET_MODEL=sam3 DET_PROMPTS=spacecraft CLS_MODEL=clip SEG_METHOD=sam3 OBJ_PROMPT=spacecraft PANEL_PROMPT='solar panel' sbatch zs_submit_test.sbatch
```

From: detector + classifier from 'SAM 3 'spacecraft' + clip readable names (zero-shot)'; detector prompt from 'SAM 3 'spacecraft' (zero-shot)'; segmentation from 'SAM 3 'spacecraft' / 'solar panel' (zero-shot)'.
Anything not named here keeps the job's default. Run with LIMIT=40 first.
