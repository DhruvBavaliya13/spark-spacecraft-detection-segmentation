#!/usr/bin/env python3
"""
zs_eval_seg.py  -  score a folder of predicted masks against the ground truth, at original resolution

    python zs_eval_seg.py --masks $RUN/masks --index $SCRATCH/CV/spark640/index.csv --subset val --name "SAM 3"

Works for any method, so zero-shot and fine-tuned models are scored by the same code:
  zero-shot     masks written by zs_segment.py
  fine-tuned    masks written by predict_seg.py --format index (or colour) for the U-Net

Expected layout (predict_seg.py's): <masks>/<class folder, spaces -> _>/<image stem>.png, either single-channel
0/1/2 or colour (red body, blue panel). A missing mask counts as all background (and is reported).

Metrics (same definitions as train_seg.py, plus foreground IoU):
  mIoU pooled      pixels of all images pooled, mean of body and panel IoU (background excluded)
  per-image        mean over images; a class absent from label and prediction counts as 1 / is skipped
  foreground IoU   spacecraft (body + panel) vs background: what a class-agnostic segmenter can reach
Writes <masks>/../<name>_seg_summary.json (for zs_report.py) and a per-image CSV.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zs_common import fmt_seg, load_rows, mask_relpath, say, seg_counts, seg_summary, write_summary  # noqa: E402
from spark_data import CLASSES, decode_mask_bgr, read_mask  # noqa: E402


def read_pred(path, shape):
    if not Path(path).exists():
        return None
    p = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if p is None:
        return None
    if p.ndim == 3:                            # colour PNG (predict_seg.py --format colour)
        p = decode_mask_bgr(p[..., :3])
    p = p.astype(np.uint8)
    if p.max() > 2:
        raise ValueError(f"{path}: values up to {p.max()}, expected 0/1/2")
    if p.shape != shape:
        p = cv2.resize(p, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return p


def work(task):
    i, mask_path, pred_path = task
    cv2.setNumThreads(1)
    gt = read_mask(mask_path)
    pred = read_pred(pred_path, gt.shape)
    missing = pred is None
    if missing:
        pred = np.zeros_like(gt)
    conf, r = seg_counts(pred, gt)
    return i, conf, r, missing


def evaluate(masks, rows, workers):
    tasks = [(i, r.mask_path, Path(masks) / mask_relpath(r.cls, r.img_path)) for i, r in enumerate(rows.itertuples())]
    conf = np.zeros(9, np.int64)
    per = [None] * len(tasks)
    missing = 0
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, c, r, miss in ex.map(work, tasks, chunksize=32):
            conf += c
            per[i] = r
            missing += miss
    m = seg_summary(conf, per)
    df = rows[["img_path", "cls"]].copy()
    for k, name in enumerate(("body", "panel", "foreground")):
        df[f"iou_{name}"] = m["_per_image"][:, k]
    return m, df, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True, type=Path)
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--subset", default="val", choices=["val", "val_small"])
    ap.add_argument("--limit", type=int, default=0, help="must match the --limit used to make the masks")
    ap.add_argument("--name", default="", help="label for zs_report.py (default: the masks folder's parent)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()

    rows = load_rows(args.index, args.subset, args.limit)
    name = args.name or args.masks.resolve().parent.name
    say(f"Scoring {len(rows)} masks in {args.masks} ({args.subset}) ...")
    m, df, missing = evaluate(args.masks, rows, args.workers)
    if missing:
        say(f"!! {missing} of {len(rows)} images have no mask; they were scored as all background.")
    say(f"[{name} | {args.subset} | {len(rows)} images | full resolution] {fmt_seg(m)}")
    by_cls = df.groupby("cls")[["iou_body", "iou_panel", "iou_foreground"]].mean().reindex(CLASSES).round(4)
    say("Mean per-image IoU by spacecraft (absent classes skipped):\n" + by_cls.to_string())
    out_dir = args.masks.resolve().parent
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", name).strip("_")
    df.to_csv(out_dir / f"{tag}_seg_per_image.csv", index=False)
    write_summary(out_dir / f"{tag}_seg_summary.json", "seg", name, args.subset, m, masks=str(args.masks),
                  missing_masks=int(missing), per_class=json.loads(by_cls.to_json(orient="index")))
    say(f"Wrote {out_dir / (tag + '_seg_summary.json')}")


if __name__ == "__main__":
    main()
