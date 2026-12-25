# Zero-shot baselines vs fine-tuned models (SPARK validation set)
## Detection, class-agnostic (find the spacecraft)

Every box gets its image's true class, so only localisation is scored. All boxes kept (top-all), no snapping unless stated.

| Model | Subset | mAP50-95 | mAP50 | mAP75 | top-1 IoU | top-1 IoU >= 0.95 | + 8-px snap mAP50-95 |
|---|---|---|---|---|---|---|---|
| YOLO26-s (fine-tuned) | val | 0.9639 | 0.9909 | 0.9841 | 0.9571 | 0.8300 | 0.9677 |
| YOLO26-s (fine-tuned) | val_small | 0.9674 | 0.9931 | 0.9859 | 0.9580 | 0.8420 | 0.9719 |
| Grounding DINO-B 'spacecraft' (zero-shot) | val_small | 0.8632 | 0.9514 | 0.9134 | 0.8972 | 0.6020 | 0.8678 |
| SAM 3 'spacecraft' (zero-shot) | val_small | 0.8571 | 0.9738 | 0.9608 | 0.9145 | 0.3530 | 0.8533 |
| OWLv2-B/16 'spacecraft' (zero-shot) | val_small | 0.8072 | 0.9506 | 0.9197 | 0.8826 | 0.3050 | 0.8090 |
| YOLOE-26-L 'spacecraft' (zero-shot) | val_small | 0.6032 | 0.7731 | 0.6904 | 0.7551 | 0.1910 | 0.6023 |


## Detection, 10 classes (find it and name it)

| Model | Subset | mAP50-95 | mAP50 | mAP75 | top-1 IoU | top-1 IoU >= 0.95 | + 8-px snap mAP50-95 | top-1 class accuracy |
|---|---|---|---|---|---|---|---|---|
| YOLO26-s (fine-tuned) | val | 0.9637 | 0.9909 | 0.9831 | 0.9572 | 0.8300 | 0.9677 | 0.9998 |
| YOLO26-s (fine-tuned) | val_small | 0.9674 | 0.9931 | 0.9859 | 0.9580 | 0.8420 | 0.9719 | 0.9998 |
| SAM 3 'spacecraft' + clip readable names (zero-shot) | val_small | 0.1173 | 0.1272 | 0.1263 | 0.8998 | 0.0980 | 0.1168 | 0.2120 |
| Grounding DINO-B 'spacecraft' + clip readable names (zero-shot) | val_small | 0.1121 | 0.1201 | 0.1180 | 0.8905 | 0.1410 | 0.1123 | 0.2160 |
| OWLv2-B/16 'spacecraft' + clip readable names (zero-shot) | val_small | 0.1008 | 0.1120 | 0.1091 | 0.8897 | 0.0990 | 0.1011 | 0.2105 |
| YOLOE-26-L 'spacecraft' + clip readable names (zero-shot) | val_small | 0.0778 | 0.0911 | 0.0839 | 0.8228 | 0.0700 | 0.0777 | 0.2018 |


## Segmentation (body, solar panel), full resolution

Foreground IoU = spacecraft vs background, ignoring the body/panel split.

| Model | Subset | mIoU pooled | body IoU | panel IoU | per-image (absent=1) | per-image (absent skipped) | foreground IoU |
|---|---|---|---|---|---|---|---|
| U-Net ResNet-34 (fine-tuned) | val | 0.9450 | 0.9541 | 0.9360 | 0.8632 | 0.8597 | 0.9713 |
| U-Net ResNet-34 (fine-tuned, val_small) | val_small | 0.9448 | 0.9543 | 0.9353 | 0.8643 | 0.8606 | 0.9715 |
| SAM 3 'spacecraft' / 'solar panel' (zero-shot) | val_small | 0.5865 | 0.6730 | 0.5000 | 0.5411 | 0.5394 | 0.9599 |
| Grounding DINO-B + SAM 2.1-L 'spacecraft' / 'solar panel' (zero-shot) | val_small | 0.1157 | 0.0735 | 0.1579 | 0.1543 | 0.1543 | 0.5801 |


## Classification of ground-truth crops (10 classes, chance = 0.10)

| Model | Subset | zero-shot accuracy | few-shot linear probe (k images/class: accuracy) |
|---|---|---|---|
| clip, readable names (zero-shot) | val_small | 0.2060 | 1shot: 0.4424; 10shot: 0.7525; 100shot: 0.9263 |


Sources: Grounding_DINO-B_SAM_2.1-L_spacecraft_solar_panel_zero-shot_seg_summary.json, SAM_3_spacecraft_solar_panel_zero-shot_seg_summary.json, U-Net_ResNet-34_fine-tuned_seg_summary.json, U-Net_ResNet-34_fine-tuned_val_small_seg_summary.json, boxes_agnostic_summary.json, boxes_clip_classified_summary.json, cls_summary.json, preds_val_agnostic_summary.json, preds_val_classified_summary.json
