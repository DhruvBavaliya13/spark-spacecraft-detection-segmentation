#!/usr/bin/env python3
"""
results_table.py  -  the comparison for the report: zero-shot | pretrained at 640 px | pretrained at 1024 px

    python results_table.py                          about 5-10 minutes on CPU: si -c 4 -t 0:30:00
    python results_table.py --codabench 1024=0.92    the same, plus the Codabench score of an upload

Both 1024 px jobs run it at their end, so the finished table is at the bottom of the log of whichever job ends last
and in $SCRATCH/CV/runs/results_table.md.

Every part of the project (find the spacecraft, name it, outline, body, solar panel) is scored on the same
validation images by the same code (eval_det.py, train_seg.py), with the labels that are in spark640 right now. So
after the corrected labels are applied, running it again re-scores every model on the corrected boxes.
A model that has no results yet leaves its column empty.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np  # pyright: ignore[reportMissingImports]
import pandas as pd  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_det import BOX, coco_map, diagnostics, snap  # noqa: E402
from prep_1024 import label_tag, label_version  # noqa: E402
from spark_data import CLASSES, CLASS_ID, canon_class  # noqa: E402

COLS = ["Zero-shot", "640 px", "1024 px"]
DETECTORS = {"gdino": "Grounding DINO", "owlv2": "OWLv2", "yoloe": "YOLOE-26", "sam3": "SAM 3"}
# Zero-shot scores of Nov 30 (val_small): used only if their result files are gone. Box scores depend on the labels,
# so they are never used once the corrected labels are in.
ZS_RECORDED_DET = {"find50": 0.951, "find": 0.863, "iou95": 0.602, "name": 0.212, "both": 0.117}
ZS_RECORDED_SEG = {"outline": 0.960, "body": 0.673, "panel": 0.500, "pooled": 0.587, "image": 0.541}
CODABENCH = {"zero-shot": 0.3194, "640": 0.9132}        # uploads of Dec 2; add others with --codabench


def say(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------- detection
def load_preds(path, gt, agnostic):
    pr = pd.read_csv(path)
    pr = pr.drop(columns=[c for c in ("W", "H", "cls_id") if c in pr.columns])
    pr = pr[pr.img_path.isin(set(gt.img_path))]
    if agnostic:                                  # only the box counts: every box gets its image's true class
        pr = pr.drop(columns=[c for c in ("cls",) if c in pr.columns]).merge(gt[["img_path", "cls"]], on="img_path")
    elif "cls" not in pr.columns:
        raise ValueError(f"{path} has no class column")
    pr["cls"] = pr.cls.map(canon_class)
    pr = pr[pr.cls.isin(CLASSES)]
    pr["cls_id"] = pr.cls.map(CLASS_ID)
    pr = pr.merge(gt[["img_path", "img_id", "W", "H"]], on="img_path")
    return pr.sort_values(["img_id", "score"], ascending=[True, False])


def score_det(path, gt, agnostic=False, snapping="none"):
    pr = snap(load_preds(path, gt, agnostic), snapping)
    if pr.img_id.nunique() < 0.5 * len(gt):
        raise ValueError(f"{path} covers only {pr.img_id.nunique()} of {len(gt)} images (unfinished run?)")
    m = coco_map(gt, pr)
    d, per = diagnostics(gt, pr)
    return {**m, "acc": d["top1_acc"], "iou": d["top1_iou"], "iou95": d["iou>=0.95"],
            "per_class": dict(zip(CLASSES, m["per_class"]))}


def tune(fn, what):
    """Run one scoring step; a missing or broken file costs its own cells, never the whole table."""
    t = time.time()
    try:
        r = fn()
        say(f"   scored {what} ({time.time() - t:.0f} s)")
        return r
    except FileNotFoundError:
        say(f"   not there yet: {what}")
    except Exception as e:                                                              # noqa: BLE001
        say(f"   !! could not score {what}: {type(e).__name__}: {e}")
    return None


def need(p):
    if not Path(p).exists():
        raise FileNotFoundError(p)
    return Path(p)


def det_run(runs, res, tag):
    """The detector to report at this resolution: trained on the current labels if there is one, else the older one."""
    for name in dict.fromkeys((f"det_yolo26s_{res}{tag}", f"det_yolo26s_{res}")):
        if (runs / name / "preds_val.csv").exists():
            return runs / name
    return runs / f"det_yolo26s_{res}{tag}"


# -------------------------------------------------------------------------------------- segmentation
def seg_json(run, subset):
    m = json.loads(need(run / f"eval_{subset}_full.json").read_text())
    return {"outline": m.get("iou_foreground"), "body": m["iou_body"], "panel": m["iou_panel"],
            "pooled": m["dataset_miou"], "image": m["img_one"]}


def seg_old_summary(run):
    """val_small scores that zs_eval_seg.py wrote for the 640 px U-Net in November."""
    for p in sorted(run.glob("*_seg_summary.json")):
        d = json.loads(p.read_text())
        if d.get("subset") == "val_small":
            m = d["metrics"]
            return {"outline": m["iou_foreground"], "body": m["iou_body"], "panel": m["iou_panel"],
                    "pooled": m["dataset_miou"], "image": m["img_one"]}
    raise FileNotFoundError(run)


def panel_misses(run):
    per = pd.read_csv(need(run / "eval_val_full_per_image.csv"))
    has = per.iou_panel.notna()                              # a panel in the label or in the prediction
    return {"missed": float((per.iou_panel[has] == 0).mean()), "per_class": per.groupby("cls").iou_panel.mean().to_dict()}


# ------------------------------------------------------------------------------------------ zero-shot
def zero_shot(runs, gt, labels_changed):
    out, who = {}, {}
    boxes = {}
    for p in sorted((runs / "zeroshot").glob("det_*_val_small/boxes.csv")):
        key = p.parent.name.split("_")[1]
        r = tune(lambda p=p: score_det(p, gt, agnostic=True), f"zero-shot boxes {p.parent.name}")
        if r:
            boxes[key] = r
    if boxes:
        k = max(boxes, key=lambda k: boxes[k]["map"])
        out.update(find50=boxes[k]["map50"], find=boxes[k]["map"], iou95=boxes[k]["iou95"])
        who.update(dict.fromkeys(("find50", "find", "iou95"), DETECTORS.get(k, k)))
    named = {}
    for p in sorted((runs / "zeroshot").glob("det_*_val_small/boxes_clip.csv")):
        key = p.parent.name.split("_")[1]
        r = tune(lambda p=p: score_det(p, gt), f"zero-shot boxes + CLIP names {p.parent.name}")
        if r:
            named[key] = r
    if named:
        k = max(named, key=lambda k: named[k]["map"])
        out.update(name=named[k]["acc"], both=named[k]["map"])
        who.update(dict.fromkeys(("name", "both"), f"{DETECTORS.get(k, k)} + CLIP"))
    if not labels_changed:
        for key, v in ZS_RECORDED_DET.items():
            if key not in out:
                out[key] = v
                who[key] = "Grounding DINO" if key in ("find50", "find", "iou95") else "SAM 3 + CLIP"
    best = None
    for p in sorted((runs / "zeroshot").rglob("*_seg_summary.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        n = d.get("name", "").lower()
        if d.get("subset") != "val_small" or "fine-tuned" in n or "gtbox" in n or d.get("missing_masks", 0) > 400:
            continue
        if best is None or d["metrics"]["dataset_miou"] > best["metrics"]["dataset_miou"]:
            best = d
    if best:
        m = best["metrics"]
        out.update(outline=m["iou_foreground"], body=m["iou_body"], panel=m["iou_panel"], pooled=m["dataset_miou"],
                   image=m["img_one"])
        n = best["name"].split("'")[0].strip()
        who.update(dict.fromkeys(ZS_RECORDED_SEG, {"sam3": "SAM 3", "gdino_sam2": "Grounding DINO + SAM 2",
                                                   "yoloe": "YOLOE-26"}.get(n, n)))
    else:
        out.update(ZS_RECORDED_SEG)
        who.update(dict.fromkeys(ZS_RECORDED_SEG, "SAM 3"))
    return out, who


# --------------------------------------------------------------------------------------------- output
def fmt(v, kind="num"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return {"num": f"{v:.3f}", "num4": f"{v:.4f}", "pct": f"{100 * v:.1f}%", "pct2": f"{100 * v:.2f}%"}[kind]


def diff(a, b, kind="num"):
    if a is None or b is None:
        return ""
    return {"num": f"{b - a:+.3f}", "num4": f"{b - a:+.4f}", "pct": f"{100 * (b - a):+.1f} points",
            "pct2": f"{100 * (b - a):+.2f} points"}[kind]


def md(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def codabench_scores(args):
    s = dict(CODABENCH)
    log = args.runs.parent / "submissions" / "submissions_log.csv"
    if log.exists():
        for row in csv.reader(open(log)):
            if len(row) >= 8 and re.fullmatch(r"0?\.\d+|1(\.0+)?", row[-1].strip()) and "1024" in row[1]:
                s["1024"] = float(row[-1])
    for item in args.codabench:
        k, v = item.split("=")
        s[k.replace("px", "").replace("zeroshot", "zero-shot").replace("baseline", "640")] = float(v)
    return s


def main():
    scratch = Path(os.environ.get("SCRATCH", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=scratch / "CV" / "runs")
    ap.add_argument("--index", type=Path, default=scratch / "CV" / "spark640" / "index.csv")
    ap.add_argument("--out", type=Path, help="default: <runs>/results_table.md")
    ap.add_argument("--codabench", nargs="*", default=[], metavar="NAME=SCORE", help="e.g. 1024=0.92")
    args = ap.parse_args()
    runs, src = args.runs, args.index.parent

    idx = pd.read_csv(args.index)
    idx["val_small"] = idx.val_small.astype(bool)
    val = idx[idx.split == "val"]

    def truth(d):
        return d[["img_path", "cls", "cls_id", "W", "H"] + BOX].reset_index(drop=True).assign(img_id=range(len(d)))

    small, full = truth(val[val.val_small]), truth(val)
    tag, version = label_tag(src), label_version(src)
    say(f"Detection labels: {'the original ones' if version == 1 else f'corrected (version {version})'}. Scoring ...")

    # ------------------------------------------------------------- the same 4,000 images for every model
    data = {}
    data["Zero-shot"], who = zero_shot(runs, small, version > 1)
    det, full_det, full_seg, misses = {}, {}, {}, {}
    for res in ("640", "1024"):
        d, s = det_run(runs, res, tag), runs / f"seg_unet_r34_{res}"
        col = f"{res} px"
        det[col], row = d, {}
        a = tune(lambda: score_det(need(d / "preds_val.csv"), small, agnostic=True), f"{d.name}: boxes")
        if a:
            row.update(find50=a["map50"], find=a["map"], iou95=a["iou95"])
        c = tune(lambda: score_det(need(d / "preds_val.csv"), small), f"{d.name}: boxes + names")
        if c:
            row.update(name=c["acc"], both=c["map"])
        m = tune(lambda: seg_json(s, "val_small"), f"{s.name}: masks")
        if m is None and res == "640":
            m = tune(lambda: seg_old_summary(s), f"{s.name}: masks (November file)")
        row.update(m or {})
        data[col] = row
        full_det[col] = tune(lambda: score_det(need(d / "preds_val.csv"), full, snapping="nearest"),
                             f"{d.name}: all 20,000 validation images")
        full_seg[col] = tune(lambda: seg_json(s, "val"), f"{s.name}: masks, all validation images")
        misses[col] = tune(lambda: panel_misses(s), f"{s.name}: panel misses")

    parts = [("Find the spacecraft", "mAP50, name ignored", "find50", "num"),
             ("Find the spacecraft", "mAP50-95, name ignored", "find", "num"),
             ("Find the spacecraft", "boxes with IoU of at least 0.95", "iou95", "pct"),
             ("Name the mission (10 classes)", "accuracy", "name", "pct2"),
             ("Find + name", "mAP50-95", "both", "num"),
             ("Outline (spacecraft vs background)", "IoU", "outline", "num"),
             ("Body mask", "IoU", "body", "num"), ("Solar panel mask", "IoU", "panel", "num"),
             ("Body + panel masks", "mIoU, all pixels pooled", "pooled", "num"),
             ("Body + panel masks", "mIoU, mean per image", "image", "num")]
    rows = []
    for part, metric, key, kind in parts:
        z, o, n = (data[c].get(key) for c in COLS)
        zs = fmt(z, kind) + (f" ({who[key]})" if z is not None and key in who else "")
        rows.append([part, metric, zs, fmt(o, kind), fmt(n, kind), diff(o, n, kind)])
    cb = codabench_scores(args)
    rows.append(["Codabench hidden test set", "overall score", fmt(cb.get("zero-shot"), "num4"),
                 fmt(cb.get("640"), "num4"), fmt(cb.get("1024"), "num4"), diff(cb.get("640"), cb.get("1024"), "num4")])
    out = [f"# Results ({time.strftime('%Y-%m-%d %H:%M')}; detection labels: "
           f"{'original' if version == 1 else f'corrected, version {version}'})", "",
           f"## 1. Every part: zero-shot, pretrained at 640 px, pretrained at 1024 px ({len(small):,} validation images)", ""]
    out += md(["Part", "Metric", "Zero-shot (best model)", "Pretrained, 640 px", "Pretrained, 1024 px",
               "1024 minus 640"], rows)

    # ------------------------------------------------------------------ 640 vs 1024 on all validation images
    o, n = full_det["640 px"] or {}, full_det["1024 px"] or {}
    so, sn = full_seg["640 px"] or {}, full_seg["1024 px"] or {}
    mo, mn = misses["640 px"] or {}, misses["1024 px"] or {}
    rows = [[name, fmt(a.get(k), kind), fmt(b.get(k), kind), diff(a.get(k), b.get(k), kind)]
            for name, a, b, k, kind in (
                ("Detection mAP50-95 (8-px snapping)", o, n, "map", "num4"), ("Detection mAP50", o, n, "map50", "num4"),
                ("Detection mAP75", o, n, "map75", "num4"), ("Mean IoU of the best box", o, n, "iou", "num4"),
                ("Best boxes with IoU of at least 0.95", o, n, "iou95", "pct"),
                ("Class accuracy", o, n, "acc", "pct2"),
                ("Segmentation mIoU, pooled", so, sn, "pooled", "num4"), ("Body IoU", so, sn, "body", "num4"),
                ("Solar panel IoU", so, sn, "panel", "num4"), ("Segmentation mIoU, per image", so, sn, "image", "num4"),
                ("Images where the panel is missed or invented", mo, mn, "missed", "pct"))]
    out += [f"## 2. Pretrained models, 640 px vs 1024 px (all {len(full):,} validation images)", ""]
    out += md(["Metric", "640 px", "1024 px", "1024 minus 640"], rows)

    if o or n:
        po, pn = o.get("per_class", {}), n.get("per_class", {})
        qo, qn = mo.get("per_class", {}), mn.get("per_class", {})
        out += ["## 3. Per spacecraft (all validation images)", ""]
        out += md(["Spacecraft", "Box AP50-95, 640", "Box AP50-95, 1024", "Panel IoU, 640", "Panel IoU, 1024"],
                  [[c, fmt(po.get(c)), fmt(pn.get(c)), fmt(qo.get(c)), fmt(qn.get(c))] for c in CLASSES])

    notes = []
    if "find" not in data["Zero-shot"]:
        notes.append("Zero-shot box scores are empty: no finished runs found in zeroshot/det_*_val_small.")
    for col, d in det.items():
        if tag and (d / "preds_val.csv").exists() and not d.name.endswith(tag):
            notes.append(f"{col}: {d.name} was trained on the old labels (here scored on the corrected ones).")
    out += ["Detectors: " + ", ".join(f"{c}: {d.name}" for c, d in det.items() if (d / "preds_val.csv").exists()) + "."]
    out += notes
    text = "\n".join(out) + "\n"
    dest = args.out or runs / "results_table.md"
    dest.write_text(text)
    say("\n" + text + f"\nSaved {dest}")


if __name__ == "__main__":
    main()
