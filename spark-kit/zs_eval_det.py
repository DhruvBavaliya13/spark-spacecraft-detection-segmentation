#!/usr/bin/env python3
"""
zs_eval_det.py  -  score zero-shot (and fine-tuned) boxes with the kit's eval_det.py, so every detector is measured
                   by exactly the same code

  Class-agnostic localisation (did the model find the spacecraft, and how tightly?):
    python zs_eval_det.py --boxes $RUN/boxes.csv --index $ROOT/index.csv --subset val --name "Grounding DINO"
    python zs_eval_det.py --boxes $RUNS/det_yolo26s_640/preds_val.csv --index ... --name "YOLO26-s (fine-tuned)"
  Full 10-class detection (boxes classified by zs_classify.py --boxes, or any predict_det.py output):
    python zs_eval_det.py --preds $RUN/boxes_classified.csv --mode classified --index ... --name "GDINO + CLIP"

How class-agnostic scoring works: every box on an image gets that image's TRUE class, then eval_det.py runs as
usual. Each image has exactly one spacecraft, so this is AP for "find the spacecraft", averaged over the 10
classes, and it can be compared directly between zero-shot and fine-tuned detectors.
The eval_det.py report (mAP50-95, mAP50, mAP75, top-1 IoU, ...) is printed, saved as <file>_<mode>_eval.txt,
and summarised in <file>_<mode>_summary.json for zs_report.py.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from zs_common import load_rows, say, write_summary  # noqa: E402

COLS = ["map", "map50", "map75", "top1_acc", "top1_iou", "iou>=0.75", "iou>=0.9", "iou>=0.95"]


def parse_table(text):
    """Rows of eval_det.py's markdown table -> {setting: {metric: value}}."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("| top-"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        setting, vals = f"{cells[0]} | {cells[1]}", cells[2:]
        try:
            out[setting] = dict(zip(COLS, [float(v) for v in vals[:len(COLS)]]))
        except ValueError:
            continue
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--boxes", type=Path, help="boxes from zs_detect.py or predict_det.py (class column ignored)")
    src.add_argument("--preds", type=Path, help="boxes WITH a cls column (zs_classify.py --boxes, predict_det.py)")
    ap.add_argument("--mode", default="", choices=["", "agnostic", "classified"],
                    help="default: agnostic for --boxes, classified for --preds")
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--subset", default="val", choices=["val", "val_small"])
    ap.add_argument("--limit", type=int, default=0, help="must match the --limit used for the predictions")
    ap.add_argument("--topk", default="1,all", help="passed to eval_det.py")
    ap.add_argument("--snap", default="none,nearest", help="passed to eval_det.py")
    ap.add_argument("--name", default="", help="label for zs_report.py")
    args = ap.parse_args()

    f = args.boxes or args.preds
    mode = args.mode or ("agnostic" if args.boxes else "classified")
    pr = pd.read_csv(f)
    rows = load_rows(args.index, args.subset, args.limit)
    if args.limit or args.subset == "val_small":
        pr = pr[pr.img_path.isin(set(rows.img_path))]
    if mode == "agnostic":
        pr = pr.drop(columns=[c for c in ("cls", "cls_id", "W", "H") if c in pr.columns])
        pr = pr.merge(rows[["img_path", "cls"]], on="img_path", how="inner")
    elif "cls" not in pr.columns:
        raise SystemExit(f"{f} has no cls column; use --boxes for class-agnostic scoring")
    keep = ["img_path", "cls", "score", "x0", "y0", "x1", "y1"]
    tmp = f.with_name(f"{f.stem}_{mode}_for_eval.csv")
    pr[keep].to_csv(tmp, index=False)

    # eval_det.py scores the whole val split, or val_small; with --limit we hand it a reduced index
    index = args.index
    if args.limit:
        index = f.with_name(f"{f.stem}_limit_index.csv")
        full = pd.read_csv(args.index)
        full[(full.split != "val") | full.img_path.isin(set(rows.img_path))].to_csv(index, index=False)
    cmd = [sys.executable, str(HERE / "eval_det.py"), "--preds", str(tmp), "--index", str(index),
           "--subset", args.subset, "--topk", args.topk, "--snap", args.snap]
    say(f"[{mode}] " + " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    say(res.stdout + res.stderr)
    (f.with_name(f"{f.stem}_{mode}_eval.txt")).write_text(res.stdout + res.stderr)
    if res.returncode != 0:
        raise SystemExit(f"eval_det.py failed (exit {res.returncode})")
    table = parse_table(res.stdout)
    if not table:
        say("!! Could not read the eval_det.py table; the report above is still valid.")
        return
    name = args.name or f.parent.name
    best = table.get("top-all | snap none") or next(iter(table.values()))
    write_summary(f.with_name(f"{f.stem}_{mode}_summary.json"), f"det_{mode}", name, args.subset, best,
                  settings=table, source=str(f))
    say(f"Summary ({mode}, top-all, no snapping): mAP50-95 {best['map']:.4f} | mAP50 {best['map50']:.4f} | "
        f"mAP75 {best['map75']:.4f} | top-1 IoU {best['top1_iou']:.4f}")


if __name__ == "__main__":
    main()
