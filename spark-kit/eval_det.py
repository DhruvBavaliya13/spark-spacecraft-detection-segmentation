#!/usr/bin/env python3
"""
eval_det.py  -  mAP and error diagnostics for detection predictions on the validation set

    python eval_det.py --preds $RUN/preds_val.csv --index $SCRATCH/CV/spark640/index.csv

--preds: CSV from predict_det.py with columns img_path, cls, score, x0, y0, x1, y1 (original pixels,
x-first), any number of rows per image. Ground truth = the official CSV boxes, read from index.csv.

For every combination of --topk and --snap it reports:
  mAP@[.50:.95], mAP@.50, mAP@.75   COCO definition via pycocotools, mean over the 10 classes
  top-1 accuracy                    share of images whose highest-scoring box has the right class
  top-1 mean IoU                    IoU of that box with the ground truth (right-class images only)
  IoU>=.75 / .90 / .95              share of images whose top-1 box has the right class and reaches that IoU
--topk  1 keeps only the best box per image; "all" keeps every row in the file.
--snap  post-processing for the 8 classes whose ground-truth boxes sit on an 8-px grid
        (GRID8_CLASSES in spark_data.py): none | nearest (round to nearest multiple of 8) |
        outward (floor x_min/y_min, ceil x_max/y_max).
The Codabench scoring program remains the reference; this script mirrors the definition in the course slides.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

# These dependencies are declared by the spark-kit environment.
import numpy as np  # pyright: ignore[reportMissingImports]
import pandas as pd  # pyright: ignore[reportMissingImports,reportMissingModuleSource]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import CLASSES, CLASS_ID, GRID8_CLASSES, box_iou, canon_class  # noqa: E402

BOX = ["x0", "y0", "x1", "y1"]


def snap(pr, mode):
    if mode == "none":
        return pr
    pr = pr.copy()
    sel = pr.cls.isin(GRID8_CLASSES).to_numpy()
    b = pr.loc[sel, BOX].to_numpy(float)
    if mode == "nearest":
        s = np.round(b / 8) * 8
    elif mode == "outward":
        s = np.concatenate([np.floor(b[:, :2] / 8) * 8, np.ceil(b[:, 2:] / 8) * 8], axis=1)
    else:
        raise SystemExit(f"unknown --snap mode {mode}")
    W, H = pr.loc[sel, "W"].to_numpy(float), pr.loc[sel, "H"].to_numpy(float)
    s[:, [0, 2]] = np.clip(s[:, [0, 2]], 0, W[:, None])
    s[:, [1, 3]] = np.clip(s[:, [1, 3]], 0, H[:, None])
    collapsed = (s[:, 2] <= s[:, 0]) | (s[:, 3] <= s[:, 1])
    s[collapsed] = b[collapsed]
    pr.loc[sel, BOX] = s
    return pr


def coco_map(gt, pr):
    """gt: one row per image (img_id, cls_id, box); pr: img_id, cls_id, score, box. Returns AP numbers."""
    from pycocotools.coco import COCO  # pyright: ignore[reportMissingModuleSource]
    from pycocotools.cocoeval import COCOeval  # pyright: ignore[reportMissingModuleSource]

    def xywh(r):
        return [float(r.x0), float(r.y0), float(r.x1 - r.x0), float(r.y1 - r.y0)]

    images = [{"id": int(i)} for i in gt.img_id]
    anns = [{"id": k + 1, "image_id": int(r.img_id), "category_id": int(r.cls_id) + 1, "bbox": xywh(r),
             "area": float((r.x1 - r.x0) * (r.y1 - r.y0)), "iscrowd": 0} for k, r in enumerate(gt.itertuples())]
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    dets = [{"image_id": int(r.img_id), "category_id": int(r.cls_id) + 1, "bbox": xywh(r), "score": float(r.score)}
            for r in pr.itertuples()]
    if not dets:
        return {"map": 0.0, "map50": 0.0, "map75": 0.0, "per_class": [0.0] * len(CLASSES)}
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = {"images": images, "annotations": anns, "categories": cats}  # pyright: ignore[reportAttributeAccessIssue]
        cg.createIndex()
        cd = cg.loadRes(dets)  # pyright: ignore[reportArgumentType]
        E = COCOeval(cg, cd, "bbox")
        E.params.maxDets = [1, 10, 100]
        E.evaluate()
        E.accumulate()
        E.summarize()
    prec = E.eval["precision"]          # [IoU thresholds, recall points, classes, areas, maxDets]
    per_class = []
    for k in range(prec.shape[2]):
        p = prec[:, :, k, 0, -1]
        per_class.append(float(p[p > -1].mean()) if (p > -1).any() else float("nan"))
    return {"map": float(E.stats[0]), "map50": float(E.stats[1]), "map75": float(E.stats[2]), "per_class": per_class}


def diagnostics(gt, pr):
    top = pr.sort_values("score", ascending=False).drop_duplicates("img_id")
    m = gt.merge(top[["img_id", "cls"] + BOX], on="img_id", how="left", suffixes=("_gt", ""))
    has = m.cls.notna().to_numpy()
    correct = (m.cls == m.cls_gt).to_numpy()
    iou = np.zeros(len(m))
    if has.any():
        iou[has] = box_iou(m.loc[has, [f"{c}_gt" for c in BOX]].to_numpy(float), m.loc[has, BOX].to_numpy(float))
    m["correct"], m["iou"] = correct, np.where(correct, iou, np.nan)   # IoU only counts for the right class
    out = {"images": len(m), "no_prediction": int((~has).sum()), "top1_acc": float(correct.mean()),
           "top1_iou": float(iou[correct].mean()) if correct.any() else 0.0}
    for t in (0.5, 0.75, 0.9, 0.95):
        out[f"iou>={t}"] = float((m.iou >= t).mean())
    conf = m[~correct & has].groupby(["cls_gt", "cls"]).size().sort_values(ascending=False)
    out["confusions"] = [f"{a} -> {b}: {n}" for (a, b), n in conf.head(8).items()]
    per = m.groupby("cls_gt").agg(top1_acc=("correct", "mean"), top1_iou=("iou", "mean"))
    per.index.name = "class"
    return out, per


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, type=Path)
    ap.add_argument("--index", required=True, type=Path, help="index.csv written by prepare_data.py")
    ap.add_argument("--subset", default="val", choices=["val", "val_small"])
    ap.add_argument("--topk", default="1,all", help='comma list of top-k values and/or "all" (default 1,all)')
    ap.add_argument("--snap", default="none,nearest", help="comma list of none / nearest / outward")
    args = ap.parse_args()

    idx = pd.read_csv(args.index)
    gt = idx[idx.split == "val"] if args.subset == "val" else idx[idx.val_small.astype(bool)]
    gt = gt[["img_path", "cls", "cls_id", "W", "H"] + BOX].reset_index(drop=True)
    gt["img_id"] = np.arange(len(gt))

    pr = pd.read_csv(args.preds)
    pr["cls"] = pr.cls.map(canon_class)
    pr["cls_id"] = pr.cls.map(CLASS_ID)
    unknown = pr.cls_id.isna()
    if unknown.any():
        raise SystemExit(f"Unknown classes in predictions: {sorted(pr.loc[unknown, 'cls'].unique())}")
    n_all = len(pr)
    pr = pr.merge(gt[["img_path", "img_id", "W", "H"]], on="img_path", how="inner")
    print(f"{len(gt)} ground-truth images ({args.subset}); {n_all} prediction rows, {len(pr)} on those images")
    if pr.img_id.nunique() < 0.9 * len(gt):
        print("!! Fewer than 90% of the images have predictions. Did you predict on a different subset?")
    pr = pr.sort_values(["img_id", "score"], ascending=[True, False])
    pr["rank"] = pr.groupby("img_id").cumcount()

    results, per_class_tables = [], {}
    for k in [s.strip() for s in args.topk.split(",") if s.strip()]:
        sub = pr if k == "all" else pr[pr["rank"] < int(k)]
        for mode in [s.strip() for s in args.snap.split(",") if s.strip()]:
            p = snap(sub, mode)
            ap_ = coco_map(gt, p)
            dg, per = diagnostics(gt, p)
            name = f"top-{k} | snap {mode}"
            results.append({"setting": name, **{x: ap_[x] for x in ("map", "map50", "map75")}, **dg,
                            "per_class_ap": dict(zip(CLASSES, ap_["per_class"]))})
            per["AP50-95"] = [ap_["per_class"][CLASS_ID[c]] for c in per.index]
            per_class_tables[name] = per

    print("\n| setting | mAP50-95 | mAP50 | mAP75 | top-1 acc | top-1 IoU | IoU>=.75 | IoU>=.90 | IoU>=.95 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['setting']} | {r['map']:.4f} | {r['map50']:.4f} | {r['map75']:.4f} | {r['top1_acc']:.4f} | "
              f"{r['top1_iou']:.4f} | {r['iou>=0.75']:.3f} | {r['iou>=0.9']:.3f} | {r['iou>=0.95']:.3f} |")
    best = max(results, key=lambda r: r["map"])
    print(f"\nPer class for the best setting ({best['setting']}):")
    print(per_class_tables[best["setting"]].reindex(CLASSES).round(4).to_string())
    print("\nMost frequent top-1 confusions (true -> predicted):")
    print("\n".join(f"  {c}" for c in best["confusions"]) or "  none")
    if best["no_prediction"]:
        print(f"!! {best['no_prediction']} images have no prediction at all")

    out = args.preds.with_name(args.preds.stem + "_eval.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
