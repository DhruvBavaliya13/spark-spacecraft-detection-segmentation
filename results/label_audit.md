# Label audit (all images)

Tight box = smallest box around every body or panel pixel of the decoded mask (exclusive max, like the CSV). Padding = how far the CSV box extends beyond it on each side (+ = larger than the object).

| class | n | mean IoU box vs object | = tight | tight +-1 px | all coords on 8-grid | = rounded outward to 8 | = rounded to nearest 8 | median padding L/T/R/B (px) | box cuts into object | no panel pixels |
|---|---|---|---|---|---|---|---|---|---|---|
| VenusExpress | 8000 | 0.937 | 0.0% | 0.1% | 97.6% | 56.7% | 5.3% | +4 / +4 / +4 / +4 | 0.0% | 0.0% |
| Cheops | 8000 | 0.896 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | +9 / +8 / +8 / +9 | 0.0% | 0.9% |
| LisaPathfinder | 8000 | 0.851 | 30.4% | 82.1% | 0.1% | 0.1% | 0.1% | +0 / +0 / +0 / +0 | 19.8% | 43.9% |
| ObservationSat1 | 8000 | 0.956 | 0.1% | 0.4% | 98.3% | 71.0% | 8.5% | +4 / +4 / +4 / +4 | 0.4% | 0.3% |
| Proba2 | 8000 | 0.954 | 0.1% | 0.4% | 99.3% | 73.4% | 8.2% | +4 / +4 / +4 / +4 | 0.0% | 3.6% |
| Proba3 | 8000 | 0.956 | 0.0% | 0.2% | 97.2% | 67.6% | 7.9% | +4 / +4 / +4 / +4 | 0.0% | 0.7% |
| Proba3ocs | 8000 | 0.944 | 0.1% | 0.3% | 99.7% | 75.3% | 8.4% | +4 / +3 / +4 / +4 | 0.0% | 52.3% |
| Smart1 | 8000 | 0.914 | 0.0% | 0.1% | 97.6% | 51.4% | 5.1% | +4 / +4 / +4 / +4 | 0.0% | 26.2% |
| Soho | 8000 | 0.921 | 0.0% | 0.1% | 99.2% | 61.1% | 5.4% | +4 / +4 / +4 / +4 | 0.0% | 35.5% |
| XMM Newton | 8000 | 0.954 | 0.1% | 0.5% | 98.6% | 64.3% | 8.0% | +4 / +3 / +3 / +4 | 0.1% | 43.1% |

## Which rule reproduces the CSV boxes

- **VenusExpress**: rounded outward to 8 px (56.7% of boxes)
- **Cheops**: no simple rule (best: padded by a constant k px (+-1), 0.5%); median padding +9/+8/+8/+9 px
- **LisaPathfinder**: tight (+-1 px) (82.1% of boxes)
- **ObservationSat1**: rounded outward to 8 px (71.0% of boxes)
- **Proba2**: rounded outward to 8 px (73.4% of boxes)
- **Proba3**: rounded outward to 8 px (67.6% of boxes)
- **Proba3ocs**: rounded outward to 8 px (75.3% of boxes)
- **Smart1**: rounded outward to 8 px (51.4% of boxes)
- **Soho**: rounded outward to 8 px (61.1% of boxes)
- **XMM Newton**: rounded outward to 8 px (64.3% of boxes)

## Other checks

- Images with no body or panel pixels at all: 0
- Tiny boxes (sqrt(area) < 50 px): 1128 (1.4%); of these, touching the image border: 7.1%
- Boxes touching the border overall: 24.3%
- Images without solar-panel pixels: train 20.7%, val 20.4%

_GRID8_CLASSES currently assumed by eval_det.py: ObservationSat1, Proba2, Proba3, Proba3ocs, Smart1, Soho, VenusExpress, XMM Newton._
