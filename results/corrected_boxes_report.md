# Corrected detection labels: report (2026-12-25 15:32)

Source: `$SCRATCH/CV/Dataset/lisa_boxes_from_masks`; prepared folder: `$SCRATCH/CV/spark640`.
Rows read: 80000; matched: 80000; changed: 1187 (a coordinate moved > 0.5 px). Coordinate order: x-first.

## Per class (all train + val rows after the change)

| class | matched rows | changed | IoU old/new box | median shift px | IoU with mask, before -> after | tiny boxes before -> after | on 8-px grid | padding L/T/R/B px | box cuts into object | within 1 px of mask | convention |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VenusExpress | 8000 | 0 (0 train, 0 val) | - | - | 0.937 -> 0.937 | 0.0% -> 0.0% | 97.6% | +4/+4/+4/+4 | 0.0% | 0.1% | 8-px grid |
| Cheops | 8000 | 0 (0 train, 0 val) | - | - | 0.896 -> 0.896 | 0.0% -> 0.0% | 0.0% | +9/+8/+8/+9 | 0.0% | 0.0% | padded ~8 px, off-grid |
| LisaPathfinder | 8000 | 1187 (905 train, 282 val) | 0.021 | 113 | 0.851 -> 0.996 | 13.9% -> 0.0% | 0.1% | +0/+0/+0/+0 | 1.3% | 96.9% | tight to the mask |
| ObservationSat1 | 8000 | 0 (0 train, 0 val) | - | - | 0.956 -> 0.956 | 0.1% -> 0.1% | 98.3% | +4/+4/+4/+4 | 0.4% | 0.4% | 8-px grid |
| Proba2 | 8000 | 0 (0 train, 0 val) | - | - | 0.954 -> 0.954 | 0.0% -> 0.0% | 99.3% | +4/+4/+4/+4 | 0.0% | 0.4% | 8-px grid |
| Proba3 | 8000 | 0 (0 train, 0 val) | - | - | 0.956 -> 0.956 | 0.0% -> 0.0% | 97.2% | +4/+4/+4/+4 | 0.0% | 0.2% | 8-px grid |
| Proba3ocs | 8000 | 0 (0 train, 0 val) | - | - | 0.944 -> 0.944 | 0.0% -> 0.0% | 99.7% | +4/+3/+4/+4 | 0.0% | 0.3% | 8-px grid |
| Smart1 | 8000 | 0 (0 train, 0 val) | - | - | 0.914 -> 0.914 | 0.0% -> 0.0% | 97.6% | +4/+4/+4/+4 | 0.0% | 0.1% | 8-px grid |
| Soho | 8000 | 0 (0 train, 0 val) | - | - | 0.921 -> 0.921 | 0.0% -> 0.0% | 99.2% | +4/+4/+4/+4 | 0.0% | 0.1% | 8-px grid |
| XMM Newton | 8000 | 0 (0 train, 0 val) | - | - | 0.954 -> 0.954 | 0.1% -> 0.1% | 98.6% | +4/+3/+3/+4 | 0.1% | 0.5% | 8-px grid |

IoU with mask = IoU of the box with the tight box around the mask pixels. Padding = median distance from the object to each box side (> 0: box larger). Tiny = sqrt(area) < 50 px (the old LisaPathfinder dot labels).

## Snapping

Classes whose corrected boxes sit on the 8-px grid: VenusExpress, ObservationSat1, Proba2, Proba3, Proba3ocs, Smart1, Soho, XMM Newton.
spark_data.GRID8_CLASSES now: VenusExpress, ObservationSat1, Proba2, Proba3, Proba3ocs, Smart1, Soho, XMM Newton.

No change to the snapping rule is needed.
