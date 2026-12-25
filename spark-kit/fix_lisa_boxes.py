#!/usr/bin/env python3
"""
fix_lisa_boxes.py - rebuild the wrong LisaPathfinder boxes from the segmentation masks

    python fix_lisa_boxes.py                              (seconds, on the access node)
    bash new_labels.sh $SCRATCH/CV/Dataset/lisa_boxes_from_masks

About 82% of the LisaPathfinder boxes already sit within 1 px of the mask outline. Boxes of this class that disagree
with the mask (IoU under 0.90) are replaced by the tight box around the mask, the class's own convention. All other
boxes stay as they are. The original files are not touched: new train.csv and val.csv go into a new folder.
These are OUR corrected boxes, not the course's corrected_ground_truth_labels.zip: say so in the report.
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

BOX, TIGHT = ["x0", "y0", "x1", "y1"], ["tx0", "ty0", "tx1", "ty1"]


def iou(a, b):
    w = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None).prod(1)
    return w / ((a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - w)


def side(b):
    return np.sqrt((b[:, 2:] - b[:, :2]).prod(1))


def main():
    cv = Path(os.environ.get("SCRATCH", ".")) / "CV"
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=cv / "spark640/index.csv")
    ap.add_argument("--data", type=Path, default=cv / "Dataset/spark-2024-train-val", help="folder with train.csv, val.csv")
    ap.add_argument("--out", type=Path, default=cv / "Dataset/lisa_boxes_from_masks")
    ap.add_argument("--min-iou", type=float, default=0.90)
    a = ap.parse_args()
    d = pd.read_csv(a.index)
    d = d[(d.cls == "LisaPathfinder") & d[TIGHT].notna().all(axis=1)]
    old, new = d[BOX].to_numpy(float), d[TIGHT].to_numpy(float)
    bad = iou(old, new) < a.min_iou
    print(f"LisaPathfinder: {len(d)} images with a mask, {bad.sum()} boxes to replace ({100 * bad.mean():.1f}%)")
    print(f"   boxes under 50 px: {(side(old) < 50).sum()} before, {(side(np.where(bad[:, None], new, old)) < 50).sum()} after")
    if not bad.any():
        raise SystemExit("Nothing to replace: the boxes already match the masks.")
    fix = {(s, Path(p).name): "({}, {}, {}, {})".format(*(int(v) for v in b))
           for s, p, b in zip(d.split[bad], d.img_path[bad], new[bad])}
    done, tables = 0, {}
    for split in ("train", "val"):
        found = sorted(a.data.rglob(f"{split}.csv"), key=lambda p: len(p.parts))
        if not found:
            raise SystemExit(f"!! No {split}.csv below {a.data} (use --data)")
        t = pd.read_csv(found[0], dtype=str)
        col = {re.sub(r"[^a-z]", "", c.lower()): c for c in t.columns}
        try:
            name, cls, box = col["imagename"], col["class"], col["boundingbox"]
        except KeyError:
            raise SystemExit(f"!! Unexpected columns in {found[0]}: {list(t.columns)}")
        for i in t.index[t[cls].str.lower().str.replace(r"[^a-z]", "", regex=True) == "lisapathfinder"]:
            if b := fix.get((split, Path(t.at[i, name]).name)):
                t.at[i, box] = b
                done += 1
        tables[split] = t
    if done != len(fix):
        raise SystemExit(f"!! Only {done} of {len(fix)} boxes were found in the csv files; nothing was written.")
    a.out.mkdir(parents=True, exist_ok=True)
    for split, t in tables.items():
        t.to_csv(a.out / f"{split}.csv", index=False)
    print(f"Wrote {a.out}/train.csv and val.csv ({done} boxes replaced)")


if __name__ == "__main__":
    main()
