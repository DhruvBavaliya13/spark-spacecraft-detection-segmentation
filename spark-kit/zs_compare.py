#!/usr/bin/env python3
"""
zs_compare.py  -  which is better on SPARK, zero-shot or fine-tuned? One table per task, winner per metric.

    python zs_compare.py                                    # defaults below
    python zs_compare.py --score baseline=0.91 --score zeroshot=0.42      # Codabench scores, if not in the log

Reads
  1. the validation tables made by zs_report.py ($SCRATCH/CV/runs/zeroshot_results.md). Rows named
     "... (fine-tuned)" come from zs_finetuned.sbatch; the others are zero-shot. The SAM 2 run prompted with the
     ground-truth box (gtbox) is a reference, never counted as a zero-shot result.
  2. the Codabench scores in $SCRATCH/CV/submissions/submissions_log.csv (column "codabench_score (fill in)"),
     or given with --score NAME=VALUE (NAME = the submission folder name, e.g. baseline, zeroshot).

For every table: the best zero-shot row (by the table's first metric, full validation set when available)
against the fine-tuned row, metric by metric, with the difference and the winner.
It also prints the zs_submit_test.sbatch command for the best zero-shot settings.
Writes the same as markdown to --out (default: zeroshot_vs_finetuned.md next to the report), for the report.
"""
import argparse
import csv
import os
import re
import shlex
from pathlib import Path

SCR = os.environ.get("SCRATCH", ".")
SKIP_COLS = ("img/s", "sec", "time", "min", "gpu", "images", "boxes")   # speed and counts: not "better"
YOLO_CLASS_ACC = 0.9998     # YOLO26-s top-1 class accuracy, full val set (spark-baseline-results, Nov 3)


def num(s):
    s = s.strip().rstrip("%").strip()
    try:
        return float(s)
    except ValueError:
        return None


def parse_tables(text):
    """Markdown tables as written by zs_report.py: '## title', header row, '|---|' row, data rows."""
    tables, title, block = [], "", []

    def flush():
        if len(block) >= 2:
            head = [c.strip() for c in block[0].strip().strip("|").split("|")]
            rows = []
            for line in block[2:]:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                rows.append(cells + [""] * (len(head) - len(cells)))
            tables.append({"title": title, "head": head, "rows": rows})
        block.clear()

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            title = line.lstrip("#").strip()
        elif line.strip().startswith("|"):
            block.append(line)
        else:
            flush()
    flush()
    return tables


def kind_of(title):
    t = title.lower()
    if "segment" in t or "mask" in t:
        return "seg"
    if "detect" in t:
        return "det_agnostic" if "agnostic" in t else "det_classes"
    if "classif" in t or "naming" in t or "name it" in t:
        return "cls"
    return "other"


def is_ft(name):
    return "fine-tuned" in name.lower() or "finetuned" in name.lower()


def is_ref(name):
    n = name.lower()
    return "gtbox" in n or "gt box" in n or "ground-truth" in n or "ground truth" in n


def is_quick_test(name):
    """Hand-made checks on a few images (e.g. 'Grounding DINO 50-image test'): not comparable with full subsets."""
    n = name.lower()
    return bool(re.search(r"\d+[- ]?image", n)) or bool(re.search(r"\btest\b", n))


def col(head, name):
    return next((i for i, h in enumerate(head) if h.strip().lower() == name), None)


def coverage_warning(head, r):
    """top-1 IoU is averaged over the images that have a box, mAP over all images. A good IoU with a tiny mAP50
    means most images got no box at all: the run stopped early or was scored on more images than it processed."""
    i50, iiou = col(head, "map50"), col(head, "top-1 iou")
    if i50 is None or iiou is None:
        return None
    m50, iou = num(r[i50]), num(r[iiou])
    if m50 is None or iou is None or iou < 0.5 or m50 >= 0.5 * iou:
        return None
    return (f"{r[0]}: top-1 IoU {iou:.2f} on the images that have a box, but mAP50 {m50:.4f} over all images. "
            f"Only about {m50 / max(iou, 1e-9):.0%} of the images got a box: the run did not process the whole "
            f"subset (stopped early, or run with --limit). Its mAP is not a real result.")


def compare(tb):
    head, rows = tb["head"], tb["rows"]
    sub_col = col(head, "subset")
    metric_cols = [i for i, h in enumerate(head) if i != 0 and i != sub_col
                   and not any(k in h.lower() for k in SKIP_COLS)
                   and any(num(r[i]) is not None for r in rows if i < len(r))]
    if not metric_cols:
        return None
    main = metric_cols[0]
    sub_of = (lambda r: r[sub_col]) if sub_col is not None else (lambda r: "")
    quick = [r for r in rows if is_quick_test(r[0]) and not is_ft(r[0])]
    zs_all = [r for r in rows if not is_ft(r[0]) and not is_ref(r[0]) and not is_quick_test(r[0])
              and num(r[main]) is not None]
    ft_all = [r for r in rows if is_ft(r[0])]
    order = sorted({sub_of(r) for r in rows}, key=lambda s: (s != "val", s != "val_small", s))
    both = [s for s in order if any(sub_of(r) == s for r in zs_all) and any(sub_of(r) == s for r in ft_all)]
    with_zs = [s for s in order if any(sub_of(r) == s for r in zs_all)]
    subset = both[0] if both else (with_zs[0] if with_zs else (order[0] if order else ""))
    zs = [r for r in zs_all if sub_of(r) == subset]
    ft = [r for r in ft_all if sub_of(r) == subset]
    ft_other = None
    if not ft and ft_all:            # fine-tuned only scored on another subset: indicative comparison
        ft_other = sorted(ft_all, key=lambda r: (sub_of(r) != "val", sub_of(r)))[0]
    ref = [r for r in rows if is_ref(r[0]) and sub_of(r) == subset]
    best = max(zs, key=lambda r: num(r[main]) or 0.0) if zs else None
    # only where every box gets the true class: with predicted classes a low mAP can simply be wrong names
    warns = [w for w in (coverage_warning(head, r) for r in zs) if w] if kind_of(tb["title"]) == "det_agnostic" else []
    return {"title": tb["title"], "kind": kind_of(tb["title"]), "subset": subset, "head": head,
            "metric_cols": metric_cols, "main": main, "best_zs": best,
            "ft": ft[0] if ft else ft_other, "ft_subset": sub_of(ft[0]) if ft else (sub_of(ft_other) if ft_other
                                                                                    else None),
            "ref": ref, "n_zs": len(zs), "zs_rows": zs, "quick": quick, "warns": warns}


def fmt(x):
    return "" if x is None else f"{x:.4f}"


def render(c):
    out = [f"## {c['title']}", ""]
    sub = f" ({c['subset']} subset)" if c["subset"] else ""
    for r in c["quick"]:
        out.append(f"Left out: '{r[0]}' is a quick test on a few images, not comparable with a full subset.")
    if c["quick"]:
        out.append("")
    if not c["best_zs"]:
        out += [f"No zero-shot rows{sub}.", ""]
        return out, None
    b, f = c["best_zs"], c["ft"]
    out.append(f"Best of {c['n_zs']} zero-shot runs{sub}: **{b[0]}**" + (f" vs **{f[0]}**" if f else ""))
    out.append("")
    other = f is not None and c["ft_subset"] != c["subset"]
    if other:
        out += [f"Caution: the fine-tuned model was scored on '{c['ft_subset']}', the zero-shot runs on "
                f"'{c['subset']}'. Not the same images, so this is indicative only: score both on one subset.", ""]
    for w in c["warns"]:
        out.append(f"WARNING: {w}")
    if c["warns"]:
        out.append("")
    if not f:
        out.append("No fine-tuned row in this table (run `sbatch zs_finetuned.sbatch`).")
        if c["kind"] == "cls":
            acc = num(b[c["main"]])
            out.append(f"Reference: YOLO26-s names the spacecraft correctly in {YOLO_CLASS_ACC:.2%} of val images "
                       f"(baseline notes); best zero-shot {c['head'][c['main']]}: {fmt(acc)}.")
            winner = "fine-tuned" if acc is not None and acc < YOLO_CLASS_ACC else "zero-shot"
            out.append("")
            return out, (c["title"], winner, YOLO_CLASS_ACC - (acc or 0))
        out.append("")
        for i in c["metric_cols"]:
            out.append(f"- {c['head'][i]}: {b[i]}")
        out.append("")
        return out, None
    out += ["| Metric | Zero-shot | Fine-tuned | Fine-tuned minus zero-shot | Higher |", "|---|---|---|---|---|"]
    wins = {"zero-shot": 0, "fine-tuned": 0, "tie": 0}
    for i in c["metric_cols"]:
        z, t = num(b[i]), (num(f[i]) if i < len(f) else None)
        if z is None or t is None:
            continue
        w = "fine-tuned" if t > z else "zero-shot" if z > t else "tie"
        wins[w] += 1
        mark = " (main)" if i == c["main"] else ""
        out.append(f"| {c['head'][i]}{mark} | {fmt(z)} | {fmt(t)} | {t - z:+.4f} | {w} |")
    zm, tm = num(b[c["main"]]), num(f[c["main"]])
    if zm is None or tm is None:
        out += ["", "The fine-tuned row has no value for the main metric.", ""]
        return out, None
    winner = "fine-tuned" if tm > zm else "zero-shot" if zm > tm else "tie"
    tag = " (indicative: different images)" if other else ""
    out += ["", f"Winner on {c['head'][c['main']]}: **{winner}**{tag} "
                f"(fine-tuned higher on {wins['fine-tuned']} of {sum(wins.values())} metrics)."]
    if c["warns"]:
        out.append("Not valid yet: see the warning above.")
    for r in c["ref"]:
        out.append(f"Reference only (uses ground-truth boxes, not zero-shot): {r[0]} = {r[c['main']]}")
    out.append("")
    return out, (c["title"], winner + ("?" if other or c["warns"] else ""), (tm or 0) - (zm or 0))


def det_id(text):
    """Detector id for zs_detect.py --model, from a script id or a display name ('OWLv2-B/16', 'SAM 3')."""
    t = text.lower()
    for key, mid in (("gdino", "gdino"), ("grounding", "gdino"), ("owl", "owlv2"), ("yoloe", "yoloe"),
                     ("sam3", "sam3"), ("sam 3", "sam3")):
        if key in t:
            return mid
    return None


def cls_id(text):
    t = text.lower()
    return "siglip2" if "siglip" in t else "clip" if "clip" in t else None


def seg_id(text):
    t = text.lower()
    if "gtbox" in t or "gt box" in t or "ground" in t and "truth" in t:
        return None                                  # uses labels: never for a submission
    if ("dino" in t) and ("sam" in t):
        return "gdino_sam2"
    if "yoloe" in t:
        return "yoloe"
    if "sam3" in t or "sam 3" in t:
        return "sam3"
    return None


def quoted(text):
    return re.findall(r"'([^']*)'", text)


def suggest(cs):
    """zs_submit_test.sbatch settings from the best valid rows (script ids or display names both work)."""
    env, why = {}, []
    by = {c["kind"]: c for c in cs if c}
    dc, da = by.get("det_classes"), by.get("det_agnostic")
    if dc and dc["best_zs"] and not dc["warns"]:
        name = dc["best_zs"][0]
        parts = name.split(" + ")
        if len(parts) == 2 and det_id(parts[0]) and cls_id(parts[1]):
            env["DET_MODEL"], env["CLS_MODEL"] = det_id(parts[0]), cls_id(parts[1])
            why.append(f"detector + classifier from '{name}'")
    if da and da["zs_rows"]:
        bad = {w.split(":")[0] for w in da["warns"]}
        cands = [r for r in da["zs_rows"] if det_id(r[0]) and quoted(r[0]) and r[0] not in bad]
        if "DET_MODEL" in env:
            cands = [r for r in cands if det_id(r[0]) == env["DET_MODEL"]] or cands
        if cands:
            scored = [(r, num(r[da["main"]])) for r in cands]
            scored = [(r, score) for r, score in scored if score is not None]
        else:
            scored = []
        if scored:
            r, _ = max(scored, key=lambda item: item[1])
            env.setdefault("DET_MODEL", det_id(r[0]))
            if det_id(r[0]) == env["DET_MODEL"]:
                env["DET_PROMPTS"] = quoted(r[0])[0]
                why.append(f"detector prompt from '{r[0]}'")
    cl = by.get("cls")
    if cl and cl["best_zs"]:
        name = cl["best_zs"][0]
        m = re.search(r"\((\w+) names\)", name)
        if cls_id(name) and m:
            env["CLS_MODEL"], env["CLS_NAMES"] = cls_id(name), m.group(1)
            why.append(f"classifier from '{name}'")
    sg = by.get("seg")
    if sg and sg["best_zs"]:
        name = sg["best_zs"][0]
        q = quoted(name)
        if seg_id(name) and len(q) >= 2:
            env["SEG_METHOD"], env["OBJ_PROMPT"], env["PANEL_PROMPT"] = seg_id(name), q[0], q[1]
            why.append(f"segmentation from '{name}'")
    if not env:
        return None, why
    order = ["DET_MODEL", "DET_PROMPTS", "CLS_MODEL", "CLS_NAMES", "SEG_METHOD", "OBJ_PROMPT", "PANEL_PROMPT"]
    cmd = " ".join(f"{k}={shlex.quote(env[k])}" for k in order if k in env) + " sbatch zs_submit_test.sbatch"
    return cmd, why


def codabench(log, extra):
    rows = []
    if log and Path(log).exists():
        with open(log, newline="") as f:
            for r in csv.DictReader(f):
                score_key = next((k for k in r if k and k.startswith("codabench_score")), None)
                rows.append({"name": r.get("name", ""), "created": r.get("created", ""),
                             "passed": r.get("passed", ""), "det": r.get("det_weights", ""),
                             "seg": r.get("seg_ckpt", ""), "score": (r.get(score_key) or "").strip()})
    for kv in extra:
        name, _, val = kv.partition("=")
        hit = [r for r in rows if r["name"] == name]
        if hit:
            hit[-1]["score"] = val
        else:
            rows.append({"name": name, "created": "", "passed": "", "det": "", "seg": "", "score": val})
    out = ["## Codabench test set (hidden labels, the official scorer)", ""]
    if not rows:
        out += ["No submissions logged yet.", ""]
        return out
    out += ["| Submission | Created | Type | Detection | Segmentation | Codabench score |", "|---|---|---|---|---|---|"]
    scored = []
    for r in rows:
        zs = r["det"].startswith("zero-shot") or r["name"].lower().startswith("zeroshot") or \
            r["name"].lower().startswith("zs")
        typ = "zero-shot" if zs else "fine-tuned"
        out.append(f"| {r['name']} | {r['created']} | {typ} | {r['det']} | {r['seg']} | {r['score'] or '(fill in)'} |")
        if num(r["score"]) is not None:
            scored.append((typ, r["name"], num(r["score"])))
    out.append("")
    best = {t: max((s for s in scored if s[0] == t), key=lambda s: s[2], default=None)
            for t in ("zero-shot", "fine-tuned")}
    if best["zero-shot"] and best["fine-tuned"]:
        z, f = best["zero-shot"], best["fine-tuned"]
        w = "fine-tuned" if f[2] > z[2] else "zero-shot" if z[2] > f[2] else "tie"
        out.append(f"Test set: fine-tuned '{f[1]}' {f[2]:.4f} vs zero-shot '{z[1]}' {z[2]:.4f} "
                   f"(difference {f[2] - z[2]:+.4f}): **{w}** is higher.")
    else:
        out.append("Fill in the Codabench score of each upload in submissions_log.csv (or use --score NAME=VALUE) "
                   "to compare on the test set.")
    out.append("")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", type=Path, default=Path(SCR) / "CV/runs/zeroshot_results.md")
    ap.add_argument("--log", type=Path, default=Path(SCR) / "CV/submissions/submissions_log.csv")
    ap.add_argument("--score", action="append", default=[], metavar="NAME=VALUE",
                    help="Codabench score of a submission folder, e.g. baseline=0.91 (repeatable)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    if not a.report.exists():
        raise SystemExit(f"!! {a.report} not found. Make it with:\n   python zs_report.py --runs $SCRATCH/CV/runs "
                         f"--out {a.report}\n   (fine-tuned rows come from: sbatch zs_finetuned.sbatch)")
    cs = [compare(t) for t in parse_tables(a.report.read_text())]
    cs = [c for c in cs if c]
    md = ["# Zero-shot vs fine-tuned on SPARK", "", f"Validation tables: `{a.report}`", ""]
    verdicts = []
    for c in cs:
        lines, v = render(c)
        md += lines
        if v:
            verdicts.append(v)
    md += codabench(a.log, a.score)
    if verdicts:
        md += ["## Summary", "", "| Task | Higher | Gap on the main metric (fine-tuned minus zero-shot) |",
               "|---|---|---|"]
        md += [f"| {t} | {w} | {g:+.4f} |" for t, w, g in verdicts]
        md.append("")
    if not any(c["ft"] for c in cs):
        md += ["**No fine-tuned rows found.** Run `sbatch zs_finetuned.sbatch` (about 1-2 h), then this script again.",
               ""]
    cmd, why = suggest(cs)
    if cmd:
        md += ["## Best zero-shot settings for the Codabench submission", "", "```bash", cmd, "```",
               "", "From: " + "; ".join(why) + ".",
               "Anything not named here keeps the job's default. Run with LIMIT=40 first.", ""]
    else:
        md += ["## Codabench submission", "", "No complete zero-shot run to pick settings from yet: finish the "
               "validation runs first, so you know what you are uploading.", ""]
    text = "\n".join(md)
    print(text)
    out = a.out or a.report.with_name("zeroshot_vs_finetuned.md")
    try:
        out.write_text(text)
        print(f"(saved to {out})")
    except OSError as e:
        print(f"(could not save {out}: {e})")


if __name__ == "__main__":
    main()
