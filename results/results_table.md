# Results (2026-12-25 12:11; detection labels: original)

## 1. Every part: zero-shot, pretrained at 640 px, pretrained at 1024 px (4,000 validation images)

| Part | Metric | Zero-shot (best model) | Pretrained, 640 px | Pretrained, 1024 px | 1024 minus 640 |
|---|---|---|---|---|---|
| Find the spacecraft | mAP50, name ignored | 0.951 (Grounding DINO) | 0.993 | 0.993 | +0.000 |
| Find the spacecraft | mAP50-95, name ignored | 0.863 (Grounding DINO) | 0.967 | 0.976 | +0.008 |
| Find the spacecraft | boxes with IoU of at least 0.95 | 60.2% (Grounding DINO) | 84.2% | 90.5% | +6.4 points |
| Name the mission (10 classes) | accuracy | 21.20% (SAM 3 + CLIP) | 99.98% | 100.00% | +0.02 points |
| Find + name | mAP50-95 | 0.117 (SAM 3 + CLIP) | 0.967 | 0.976 | +0.008 |
| Outline (spacecraft vs background) | IoU | 0.960 (SAM 3) | 0.971 | 0.978 | +0.006 |
| Body mask | IoU | 0.673 (SAM 3) | 0.954 | 0.964 | +0.010 |
| Solar panel mask | IoU | 0.500 (SAM 3) | 0.935 | 0.945 | +0.010 |
| Body + panel masks | mIoU, all pixels pooled | 0.587 (SAM 3) | 0.945 | 0.955 | +0.010 |
| Body + panel masks | mIoU, mean per image | 0.541 (SAM 3) | 0.863 | 0.880 | +0.017 |
| Codabench hidden test set | overall score | 0.3194 | 0.9132 |  |  |

## 2. Pretrained models, 640 px vs 1024 px (all 20,000 validation images)

| Metric | 640 px | 1024 px | 1024 minus 640 |
|---|---|---|---|
| Detection mAP50-95 (8-px snapping) | 0.9677 | 0.9709 | +0.0032 |
| Detection mAP50 | 0.9909 | 0.9899 | -0.0010 |
| Detection mAP75 | 0.9841 | 0.9841 | -0.0000 |
| Mean IoU of the best box | 0.9707 | 0.9728 | +0.0021 |
| Best boxes with IoU of at least 0.95 | 87.0% | 89.5% | +2.5 points |
| Class accuracy | 99.98% | 99.98% | +0.00 points |
| Segmentation mIoU, pooled | 0.9447 | 0.9547 | +0.0100 |
| Body IoU | 0.9536 | 0.9635 | +0.0099 |
| Solar panel IoU | 0.9357 | 0.9458 | +0.0101 |
| Segmentation mIoU, per image | 0.8627 | 0.8794 | +0.0168 |
| Images where the panel is missed or invented | 13.1% | 11.9% | -1.1 points |

## 3. Per spacecraft (all validation images)

| Spacecraft | Box AP50-95, 640 | Box AP50-95, 1024 | Panel IoU, 640 | Panel IoU, 1024 |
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

Detectors: 640 px: det_yolo26s_640, 1024 px: det_yolo26s_1024.
