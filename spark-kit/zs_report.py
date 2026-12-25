#!/usr/bin/env python3
"""
zs_report.py  -  collect every *_summary.json written by zs_eval_det.py, zs_eval_seg.py and zs_classify.py into
                 one markdown file with the zero-shot vs fine-tuned comparison tables

    python zs_report.py --runs $SCRATCH/CV/runs --out $SCRATCH/CV/runs/zeroshot_results.md

Searches --runs recursively. Rows are sorted by subset, then by the main metric.
"""
import argparse
import json
from pathlib import Path


def f4(x):
    return "" if x is None else f"{x:.4f}"


def table(title, head, rows, note=""):
    if not rows:
        return ""
    out = [f"## {title}", "", note, ""] if note else [f"## {title}", ""]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, type=Path, help="folders searched for *_summary.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    found = []
    for root in args.runs:
        for p in sorted(root.rglob("*_summary.json")):
            try:
                d = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(d, dict) and "task" in d and "metrics" in d:
                d["_file"] = str(p)
                found.append(d)
    if not found:
        raise SystemExit(f"No *_summary.json found below {args.runs}")

    def rows_for(task, key):
        sel = [d for d in found if d["task"] == task]
        return sorted(sel, key=lambda d: (d.get("subset", ""), -(d["metrics"].get(key) or 0)))

    md = ["# Zero-shot baselines vs fine-tuned models (SPARK validation set)", ""]
    det_head = ["Model", "Subset", "mAP50-95", "mAP50", "mAP75", "top-1 IoU", "top-1 IoU >= 0.95", "+ 8-px snap mAP50-95"]

    def det_rows(task):
        out = []
        for d in rows_for(task, "map"):
            m, s = d["metrics"], d.get("settings", {})
            snap = s.get("top-all | snap nearest", {}).get("map")
            out.append([d["name"], d["subset"], f4(m["map"]), f4(m["map50"]), f4(m["map75"]), f4(m["top1_iou"]),
                        f4(m.get("iou>=0.95")), f4(snap)])
        return out

    md.append(table("Detection, class-agnostic (find the spacecraft)", det_head, det_rows("det_agnostic"),
                    "Every box gets its image's true class, so only localisation is scored. All boxes kept "
                    "(top-all), no snapping unless stated."))
    md.append(table("Detection, 10 classes (find it and name it)", det_head + ["top-1 class accuracy"],
                    [r + [f4(d["metrics"].get("top1_acc"))]
                     for r, d in zip(det_rows("det_classified"), rows_for("det_classified", "map"))]))
    seg = [[d["name"], d["subset"], f4(d["metrics"]["dataset_miou"]), f4(d["metrics"]["iou_body"]),
            f4(d["metrics"]["iou_panel"]), f4(d["metrics"]["img_one"]), f4(d["metrics"]["img_skip"]),
            f4(d["metrics"]["iou_foreground"])] for d in rows_for("seg", "dataset_miou")]
    md.append(table("Segmentation (body, solar panel), full resolution",
                    ["Model", "Subset", "mIoU pooled", "body IoU", "panel IoU", "per-image (absent=1)",
                     "per-image (absent skipped)", "foreground IoU"], seg,
                    "Foreground IoU = spacecraft vs background, ignoring the body/panel split."))
    cls = []
    for d in rows_for("cls", "accuracy"):
        m = d["metrics"]
        probes = "; ".join(f"{k.split('_')[1]}: {f4(v)}" for k, v in m.items() if k.startswith("probe_"))
        cls.append([d["name"], d["subset"], f4(m["accuracy"]), probes or "-"])
    md.append(table("Classification of ground-truth crops (10 classes, chance = 0.10)",
                    ["Model", "Subset", "zero-shot accuracy", "few-shot linear probe (k images/class: accuracy)"], cls))
    md.append("Sources: " + ", ".join(sorted({Path(d['_file']).name for d in found})) + "\n")
    text = "\n".join(x for x in md if x)
    args.out.write_text(text)
    print(text)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
