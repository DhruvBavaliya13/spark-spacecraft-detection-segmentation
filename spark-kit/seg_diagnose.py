#!/usr/bin/env python3
"""
seg_diagnose.py - where does the segmentation score go? (CPU, a few seconds, changes nothing)

    python seg_diagnose.py            reads $SCRATCH/CV/runs/seg_unet_r34_1024/eval_val_full_per_image.csv

Uses the pixel counts that train_seg.py --eval-only saved for each validation image.
Score = mean over images of (body IoU + panel IoU) / 2, where a part that is absent from
both the label and the prediction counts as 1. This is our best guess of the Codabench rule.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

EDGES = [0, 20, 100, 500, 2000, np.inf]
NAMES = ["1-20 px", "21-100 px", "101-500 px", "501-2000 px", "over 2000 px"]


def iou(tp, fp, fn):
    d = tp + fp + fn
    return np.where(d > 0, tp / np.maximum(d, 1), 1.0)


def drop_small(tp, fp, fn, t):
    """IoU if a part predicted with fewer than t pixels in the image were erased."""
    erase = (tp + fp) < t
    return np.where(erase, np.where(tp + fn == 0, 1.0, 0.0), iou(tp, fp, fn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--run", type=Path,
                    default=Path(os.environ.get("SCRATCH", ".")) / "CV/runs/seg_unet_r34_1024")
    a = ap.parse_args()
    path = a.csv or a.run / "eval_val_full_per_image.csv"
    if not path.is_file():
        found = sorted(map(str, a.run.glob("eval_*_per_image.csv")))
        raise SystemExit(f"!! {path} not found. Files there: {found or 'none'}\n   Use --csv <file>.")
    d = pd.read_csv(path)
    need = [f"{k}_{c}" for c in ("body", "panel") for k in ("tp", "fp", "fn")]
    if missing := [c for c in need if c not in d]:
        raise SystemExit(f"!! {path} lacks columns {missing}")
    n = len(d)
    body = [d[f"{k}_body"].to_numpy(float) for k in ("tp", "fp", "fn")]
    pan = [d[f"{k}_panel"].to_numpy(float) for k in ("tp", "fp", "fn")]
    ib, ip = iou(*body), iou(*pan)
    gt, pr = pan[0] + pan[2], pan[0] + pan[1]
    score = (ib + ip) / 2
    pts = lambda loss: 100 * loss.sum() / 2 / n          # points of the final segmentation score

    print(f"file: {path}\nimages: {n}")
    pooled = [t.sum() / max(t.sum() + p.sum() + f.sum(), 1) for t, p, f in (body, pan)]
    print(f"\nSCORE per image: {score.mean():.4f}   |   all pixels pooled: {np.mean(pooled):.4f}")
    missed, invented = (gt > 0) & (pan[0] == 0), (gt == 0) & (pr > 0)
    partial = (gt > 0) & (pan[0] > 0)
    print(f"\n1) WHERE THE {100 * (1 - score.mean()):.2f} LOST POINTS ARE")
    for name, m, v in (("body outline", np.ones(n, bool), ib), ("panel completely missed", missed, ip),
                       ("panel invented", invented, ip), ("panel found, wrong outline", partial, ip)):
        print(f"   {name:28s}{m.sum():7d} images {pts((1 - v) * m):7.2f} points")

    print("\n2) PANELS BY TRUE SIZE\n   size              panels   missed  missed %   points lost")
    for lo, hi, name in zip(EDGES[:-1], EDGES[1:], NAMES):
        m = (gt > lo) & (gt <= hi)
        k = (m & missed).sum()
        print(f"   {name:14s}{m.sum():10d}{k:9d}{100 * k / max(m.sum(), 1):9.1f}%{pts((1 - ip) * m):13.2f}")

    print("\n3) BY SPACECRAFT\n   class               score    body   panel  missed  invented")
    t = pd.DataFrame({"cls": d.cls, "s": score, "b": ib, "p": ip, "m": missed, "i": invented})
    for c, g in sorted(t.groupby("cls"), key=lambda x: x[1].s.mean()):
        print(f"   {c:18s}{g.s.mean():7.4f} {g.b.mean():7.4f} {g.p.mean():7.4f}{g.m.sum():8d}{g.i.sum():10d}")

    # threshold chosen on one half of the images, scored on the other half
    ts = [0, 5, 10, 20, 50, 100, 200, 500, 1000]
    half = np.random.default_rng(0).permutation(n) < n // 2
    print("\n4) ERASING TINY PANEL PREDICTIONS (no training)")
    best = max(ts, key=lambda x: drop_small(*pan, x)[half].mean())
    for x in ts:
        print(f"   under {x:5d} px: score {((ib + drop_small(*pan, x)) / 2).mean():.4f}"
              + ("   <- best on half A" if x == best else ""))
    gain = 50 * (drop_small(*pan, best) - ip)[~half].mean()
    print(f"   gain on the other half of the images: {gain:+.2f} points")


if __name__ == "__main__":
    main()
