#!/usr/bin/env python3
"""
check_edges.py - are the remaining segmentation errors thin edge errors or whole wrong areas? (CPU, no training)

Uses the zoom predictions that check_rule.sbatch saved for the 4,000 val_small images.
Score = per-image mean of body and panel IoU, a part absent from label and prediction counts as 1.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import read_mask  # noqa: E402

K = np.ones((3, 3), np.uint8)


def grow(a):
    """Spacecraft one pixel larger; each new pixel takes the label of a neighbour."""
    d = cv2.dilate(a, K)
    return np.where(a == 0, d, a)


def shrink(a):
    return np.where(cv2.erode((a > 0).astype(np.uint8), K) > 0, a, 0).astype(np.uint8)


def iou(q, g, keep=None):
    if keep is not None:
        q, g = q & keep, g & keep
    u = np.count_nonzero(q | g)
    return 1.0 if u == 0 else np.count_nonzero(q & g) / u


def one(task):
    cv2.setNumThreads(1)
    mask, pred = task
    g, a = read_mask(mask), cv2.imread(pred, cv2.IMREAD_GRAYSCALE)
    if a is None or a.shape != g.shape:
        raise IOError(f"missing or wrong size: {pred}")
    edge = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, K) > 0                # 1 px on both sides of every true edge
    edge2 = cv2.dilate(edge.astype(np.uint8), K) > 0
    r = []
    for c in (1, 2):
        q, t = a == c, g == c
        r += [iou(q, t), iou(q, t, ~(edge & (q != t))), iou(q, t, ~(edge2 & (q != t))),
              iou(grow(a) == c, t), iou(shrink(a) == c, t), np.count_nonzero(q & ~t), np.count_nonzero(~q & t),
              np.count_nonzero(q & t)]
    return r


def main():
    cv = Path(os.environ.get("SCRATCH", ".")) / "CV"
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=cv / "spark640/index.csv")
    ap.add_argument("--preds", type=Path, default=cv / "runs/check_rule/zoom768")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    d = pd.read_csv(a.index)
    d = d[d.val_small.astype(bool)].reset_index(drop=True)
    tasks = [(m, str(a.preds / c.replace(" ", "_") / f"{Path(i).stem}.png"))
             for m, c, i in zip(d.mask_path, d.cls, d.img_path)]
    with ProcessPoolExecutor(a.workers) as ex:
        R = np.array(list(ex.map(one, tasks, chunksize=16)), float).reshape(len(d), 2, 8)
    m = R.mean(1).mean(0)
    print(f"{len(d)} images | score {m[0]:.4f}\n\n1) IF EDGE ERRORS WERE FORGIVEN\n   within 1 px of a true edge: {m[1]:.4f}"
          f"\n   within 2 px of a true edge: {m[2]:.4f}")
    print(f"\n2) SIMPLE CORRECTIONS\n   prediction 1 px larger:  {m[3]:.4f}\n   prediction 1 px smaller: {m[4]:.4f}")
    print("\n3) TOO MUCH OR TOO LITTLE? (wrong pixels, % of the true part)")
    for k, part in enumerate(("body", "panel")):
        fp, fn, tp = R[:, k, 5:].sum(0)
        print(f"   {part:6s}extra {100 * fp / (tp + fn):5.2f}%   missing {100 * fn / (tp + fn):5.2f}%")
    tp, fp, fn = (R[:, :, i].sum(1) for i in (7, 5, 6))
    u, t = tp + fp + fn, 2 * R[:, :, 7]
    dice = np.where(t + R[:, :, 5] + R[:, :, 6] > 0, t / np.maximum(t + R[:, :, 5] + R[:, :, 6], 1), 1)
    print(f"\n4) OTHER FORMULAS (Codabench 0.9092): body and panel pixels together, per image "
          f"{np.where(u > 0, tp / np.maximum(u, 1), 1).mean():.4f} | Dice per image {dice.mean():.4f}")
    print("\n5) BY SPACECRAFT\n   class               score    body   panel | edges 1 px forgiven: body   panel")
    for c, i in sorted(d.groupby("cls").groups.items(), key=lambda x: R[x[1], :, 0].mean()):
        q = R[i].mean(0)
        print(f"   {c:18s}{q[:, 0].mean():7.4f} {q[0, 0]:7.4f} {q[1, 0]:7.4f} |{q[0, 1]:27.4f} {q[1, 1]:7.4f}")


if __name__ == "__main__":
    main()
