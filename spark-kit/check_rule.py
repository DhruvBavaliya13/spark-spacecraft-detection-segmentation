#!/usr/bin/env python3
"""
check_rule.py - which labels and which formula does Codabench use for segmentation?

Our scripts read the JPEG masks with a fixed limit (red or blue above 127). The course's submission.py uses half of
each channel's own maximum instead. This runs the real submission.py on the 4,000 val_small label masks, compares the
two readings, and scores the predictions of two uploaded models under every combination of labels and formula. The
right combination should reproduce both Codabench scores.  Usually started by:  sbatch check_rule.sbatch
"""
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import read_mask  # noqa: E402


def one(task):
    """Pixel counts per image: for both label versions x both models, (TP, FP, FN) of background, body, panel."""
    cv2.setNumThreads(1)
    mask, npz, preds = task
    lab = read_mask(mask)
    ours = np.stack([lab == 0, lab == 1, lab == 2])
    with np.load(npz) as z:
        d = z["data"].astype(bool)
    course = np.stack([~(d[..., 0] | d[..., 2]), d[..., 0], d[..., 2]])
    out = np.zeros((2, len(preds), 3, 3), np.int64)
    for j, p in enumerate(preds):
        a = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if a is None or a.shape != lab.shape:
            raise IOError(f"missing or wrong size: {p}")
        for c in range(3):
            q = a == c
            for g, gt in enumerate((ours[c], course[c])):
                tp = np.count_nonzero(q & gt)
                out[g, j, c] = tp, np.count_nonzero(q) - tp, np.count_nonzero(gt) - tp
    both = [(np.count_nonzero(ours[c] & course[c]), np.count_nonzero(ours[c]), np.count_nonzero(course[c]))
            for c in (1, 2)]
    return out, both, np.count_nonzero(d[..., 0] & d[..., 2])


def formulas(s):
    """s: (images, class, tp/fp/fn) -> {name: score}"""
    tp, u = s[..., 0].astype(float), s.sum(-1).astype(float)
    gt = s[..., 0] + s[..., 2]
    iou = np.divide(tp, u, out=np.full_like(tp, np.nan), where=u > 0)
    pooled = tp.sum(0) / np.maximum(u.sum(0), 1)
    fg = iou[:, 1:]
    present = np.where(gt[:, 1:] > 0, fg, np.nan)
    with np.errstate(all="ignore"):
        ok = (~np.isnan(present)).any(1)
        return {
            "per image, absent part = 1": np.nan_to_num(fg, nan=1).mean(),
            "per image, absent part = 0": np.nan_to_num(fg, nan=0).mean(),
            "per image, absent part skipped": np.nanmean(fg[~np.isnan(fg).all(1)], 1).mean(),
            "per image, only parts in the label": np.nanmean(present[ok], 1).mean(),
            "per part, then body/panel mean": np.nanmean(fg, 0).mean(),
            "pooled pixels": pooled[1:].mean(),
            "per image, with background, absent = 1": np.nan_to_num(iou, nan=1).mean(),
            "pooled pixels, with background": pooled.mean(),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--converter", required=True, type=Path)
    ap.add_argument("--preds", required=True, nargs=2, type=Path, help="index masks of the two models")
    ap.add_argument("--codabench", required=True, nargs=2, type=float, help="their Codabench scores")
    ap.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4))))
    a = ap.parse_args()
    d = pd.read_csv(a.index)
    d = d[d.val_small.astype(bool)].reset_index(drop=True)
    src, dst = a.work / "label_jpg", a.work / "label_npz"
    for f in (src, dst):
        shutil.rmtree(f, ignore_errors=True)
        f.mkdir(parents=True)
    tasks = []
    for img, mask, cls in zip(d.img_path, d.mask_path, d.cls):
        c = cls.replace(" ", "_")
        name = f"{c}__{Path(mask).stem}"
        (src / f"{name}.jpg").symlink_to(Path(mask).resolve())
        tasks.append((mask, dst / f"{name}.npz", [str(p / c / f"{Path(img).stem}.png") for p in a.preds]))
    print(f"converting {len(d)} label masks with {a.converter}", flush=True)
    r = subprocess.run([sys.executable, str(a.converter), "--input_dir", str(src), "--output_dir", str(dst)],
                       capture_output=True, text=True)
    made = len(list(dst.glob("*.npz")))
    if r.returncode or made != len(d):
        raise SystemExit(f"!! converter: exit code {r.returncode}, {made} of {len(d)} files\n{r.stderr[-1500:]}")
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, tasks, chunksize=16))
    S = np.stack([x[0] for x in res])                    # images, labels, model, class, counts
    B = np.stack([x[1] for x in res]).astype(float)      # images, part, (both, ours, course)
    print("\n1) OUR LABELS AGAINST THE COURSE'S CONVERSION")
    for k, part in enumerate(("body", "panel")):
        i, o, c = B[:, k].T
        u = o + c - i
        iou = np.divide(i, u, out=np.ones_like(i), where=u > 0)
        print(f"   {part:6s}IoU per image {iou.mean():.4f} | pixels ours {o.sum():.0f}, course {c.sum():.0f} | "
              f"only in the course's: {((o == 0) & (c > 0)).sum()} images, only in ours: {((o > 0) & (c == 0)).sum()}")
    print(f"   images with pixels that are body and panel at once: {sum(x[2] > 0 for x in res)}")
    rows = []
    for g, lab in enumerate(("ours", "course")):
        f = [formulas(S[:, g, j]) for j in (0, 1)]
        for k in f[0]:
            x, y = f[0][k], f[1][k]
            rows.append((max(abs(x - a.codabench[0]), abs(y - a.codabench[1])), lab, k, x, y))
    x, y = a.codabench
    print(f"\n2) WHICH RULE GIVES THE CODABENCH SCORES? (best match first)\n   {'labels':8s}{'formula':41s}"
          f"{'1024 px':>9s}{'zoom':>9s}{'gain':>9s}{'worst miss':>12s}")
    print(f"   {'CODABENCH':49s}{x:9.4f}{y:9.4f}{y - x:+9.4f}")
    for miss, lab, k, p, q in sorted(rows):
        print(f"   {lab:8s}{k:41s}{p:9.4f}{q:9.4f}{q - p:+9.4f}{miss:12.4f}")
    shutil.rmtree(src), shutil.rmtree(dst)


if __name__ == "__main__":
    main()
