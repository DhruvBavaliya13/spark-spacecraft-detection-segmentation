#!/usr/bin/env python3
"""
apply_new_labels.py  -  switch the prepared SPARK copy to the corrected detection labels (course mail, Dec 2026)

The course published corrected ground-truth boxes (mainly LisaPathfinder; the masks were already correct).
This puts them into the prepared folder that every kit script reads, without redoing the 3-hour preparation.
Run it from the spark-kit folder (it imports spark_data.py), on a CPU node (si -c 4 -t 0:30:00):

    python apply_new_labels.py --new <corrected zip or folder> --root $SCRATCH/CV/spark640 --dry-run   # report only
    python apply_new_labels.py --new <corrected zip or folder> --root $SCRATCH/CV/spark640             # apply
    python apply_new_labels.py --root $SCRATCH/CV/spark640 --undo                                     # go back

What it does
  1. Reads every CSV in the zip or folder. Split (train / val) from the file name, or a split column;
     image, class and box columns found by name; the box as one "(x0, y0, x1, y1)" column or four columns.
  2. Matches each row to index.csv by split + class + image file name. Checks the coordinate order against
     the masks (x-first vs row-first) and converts 0-1 boxes to pixels if needed.
  3. Reports per class: boxes changed and by how much, tiny "dot" boxes before and after, and the convention
     the corrected boxes follow (8-px grid / tight to the mask / padded), with the classes to snap.
  4. Without --dry-run: backs up index.csv and every label file it changes (backup_labels_<time>/), rewrites
     those YOLO label files and the boxes in index.csv, and deletes Ultralytics' *.cache label files.
     Images and masks are never touched.

Why the cache step matters: Ultralytics 8.4.0 and older decide that labels.cache is still valid from the label
files' total size. A corrected box written in the same "%.6f" format has exactly the same size, so without
deleting the cache a new training run would silently use the OLD boxes. (Newer versions also check mtimes.)

Output: <root>/corrected_labels_report.md (also printed). Exit code 0 = OK, 1 = refused (nothing written).
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

try:
    import numpy as np  # pyright: ignore[reportMissingImports]
    import pandas as pd  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
except ModuleNotFoundError as exc:
    raise SystemExit(f"!! Missing required package '{exc.name}'. Install numpy and pandas in this Python environment.") from exc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spark_data as sd  # noqa: E402  (CLASSES, GRID8_CLASSES, canon_class)

warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN medians for classes without masks

BOX = ["x0", "y0", "x1", "y1"]
TIGHT = ["tx0", "ty0", "tx1", "ty1"]
TINY_PX = 50          # sqrt(box area) below this = a "dot" box (the old LisaPathfinder labels were 15-40 px)
CHANGED_PX = 0.5      # a box counts as changed if any coordinate moved more than this


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------- classes
def class_ids():
    """name -> official id, from spark_data.CLASSES (list/tuple in id order, or a dict either way round)."""
    C = sd.CLASSES
    if isinstance(C, dict):
        k0 = next(iter(C))
        return {k: int(v) for k, v in C.items()} if isinstance(k0, str) else {v: int(k) for k, v in C.items()}
    return {n: i for i, n in enumerate(C)}


def norm_key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def make_canon(name2id):
    by_key = {norm_key(n): n for n in name2id}
    id2name = {v: k for k, v in name2id.items()}
    kit = getattr(sd, "canon_class", None)

    def canon(x):
        x = str(x).strip()
        if kit is not None:
            try:
                c = kit(x)
                if c in name2id:
                    return c
            except Exception:
                pass
        if x.isdigit() and int(x) in id2name:          # class given as its id
            return id2name[int(x)]
        return by_key.get(norm_key(x))
    return canon


# --------------------------------------------------------------------------------------- reading CSVs
def find_col(cols, keys, avoid=()):
    """First column whose lower-case name equals, then contains, one of keys (in key order)."""
    for exact in (True, False):
        for k in keys:
            for lc, c in cols.items():
                hit = (lc == k) if exact else (k in lc)
                if hit and not any(a in lc for a in avoid):
                    return c
    return None


COORD_SETS = [("x_min", "y_min", "x_max", "y_max"), ("xmin", "ymin", "xmax", "ymax"), ("x0", "y0", "x1", "y1"),
              ("x1", "y1", "x2", "y2"), ("left", "top", "right", "bottom")]


def split_from_path(p):
    """train / val / test from the file name, else from its folder name; None if unclear."""
    for s in (p.stem.lower(), p.parent.name.lower()):
        hits = {k for k, pat in (("train", r"train"), ("val", r"val"), ("test", r"test")) if re.search(pat, s)}
        if len(hits) == 1:
            return hits.pop()
        if hits:
            return None
    return None


def parse_box(s):
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(s))
    return [float(v) for v in nums] if len(nums) == 4 else [np.nan] * 4


def read_new_csv(path, canon):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = {str(c).lower().strip(): c for c in raw.columns}
    c_img = find_col(cols, ["filename", "image", "img", "file", "name"],
                     avoid=("mask", "layer", "class", "label", "box", "split"))
    c_cls = find_col(cols, ["class", "category", "label", "cls"], avoid=("box", "file", "image", "mask"))
    c_box = find_col(cols, ["bbox", "box"])
    c_split = find_col(cols, ["split", "subset"])
    coords = None
    if c_box is None:
        for cs in COORD_SETS:
            if all(k in cols for k in cs):
                coords = [cols[k] for k in cs]
                break
    if not c_img or not c_cls or (c_box is None and coords is None):
        raise ValueError(f"cannot find image / class / box columns in {list(raw.columns)}")
    if c_box is not None:
        b = np.array([parse_box(s) for s in raw[c_box]], dtype=float).reshape(-1, 4)
        box_label = c_box
    else:
        if coords is None:
            raise ValueError("cannot find coordinate columns")
        b = np.column_stack([pd.to_numeric(raw[c], errors="coerce") for c in coords]).astype(float)
        box_label = ",".join(coords)
    split = (raw[c_split].str.lower().str.strip().replace({"valid": "val", "validation": "val"})
             if c_split else pd.Series([split_from_path(path)] * len(raw)))
    return pd.DataFrame({
        "src": path.name, "split": split.values,
        "name": raw[c_img].map(lambda s: os.path.basename(str(s).strip().replace("\\", "/"))).values,
        "cls": raw[c_cls].map(canon).values, "cls_raw": raw[c_cls].values,
        "b0": b[:, 0], "b1": b[:, 1], "b2": b[:, 2], "b3": b[:, 3],
    }), {"image": c_img, "class": c_cls, "box": box_label, "split": c_split or "file name"}


def safe_extract(zpath, dest):
    """Extract a zip without letting any member escape dest; skip macOS extras."""
    dest = Path(dest).resolve()
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            n = m.filename
            if m.is_dir() or "__MACOSX" in n or os.path.basename(n).startswith("._"):
                continue
            target = (dest / n).resolve()
            if dest not in target.parents:
                raise ValueError(f"unsafe path in zip: {n}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as fi, open(target, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    return dest


def collect_csvs(src, workdir):
    src = Path(src).expanduser().resolve()
    if src.is_file() and zipfile.is_zipfile(src):
        root = safe_extract(src, Path(workdir) / "unzipped")
        for inner in list(root.rglob("*.zip")):          # a zip inside the zip
            safe_extract(inner, inner.with_suffix(""))
    elif src.is_dir():
        root = src
    elif src.is_file() and src.suffix.lower() == ".csv":
        return [src]
    else:
        raise SystemExit(f"!! --new {src}: not a zip, folder or CSV")
    csvs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"
                  and "__MACOSX" not in p.parts and not p.name.startswith("._"))
    if not csvs:
        kinds = pd.Series([p.suffix.lower() or "(none)" for p in root.rglob("*") if p.is_file()]).value_counts()
        raise SystemExit(f"!! No CSV files in {src}. Files found by extension:\n{kinds.to_string()}\n"
                         "   Send this list to Claude: the corrected labels come in another format.")
    return csvs


# ------------------------------------------------------------------------------------------ geometry
def iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / np.maximum(union, 1e-9), np.nan)


def conv_stats(box, tight):
    """How a set of boxes relates to the tight mask extent (both x-first, exclusive max)."""
    box, tight = np.asarray(box, float), np.asarray(tight, float)
    ok = np.isfinite(box).all(1) & np.isfinite(tight).all(1)
    side = np.sqrt(np.clip((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]), 0, None))
    out = {"n": int(len(box)), "tiny": float(np.mean(side < TINY_PX)) if len(box) else np.nan}
    if not ok.any():
        return {**out, "grid": np.nan, "pad": np.nan, "sides": "-", "cut": np.nan, "tight1": np.nan,
                "iou_mask": np.nan}
    b, t = box[ok], tight[ok]
    pads = np.column_stack([t[:, 0] - b[:, 0], t[:, 1] - b[:, 1], b[:, 2] - t[:, 2], b[:, 3] - t[:, 3]])
    grid = np.all(np.abs(b / 8 - np.round(b / 8)) < 1e-6, axis=1)
    sides = "/".join(f"{v:+.0f}" for v in np.median(pads, axis=0))
    return {**out, "grid": float(grid.mean()), "pad": float(np.median(pads)), "sides": sides,
            "cut": float(np.mean((pads < -1).any(1))), "tight1": float(np.mean((np.abs(pads) <= 1).all(1))),
            "iou_mask": float(np.nanmean(iou(b, t)))}


def convention(st):
    if not np.isfinite(st.get("grid", np.nan)):
        return "unknown (no masks)"
    if st["grid"] >= 0.9:
        return "8-px grid"
    if st["tight1"] >= 0.8:
        return "tight to the mask"
    return f"padded ~{st['pad']:.0f} px, off-grid"


def pct(x):
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


# ------------------------------------------------------------------------------------------ files
def label_path(img_small, root):
    """Ultralytics' own rule (img2label_paths): last /images/ -> /labels/, extension -> .txt."""
    p = str(img_small)
    if not os.path.isabs(p):
        p = str(Path(root) / p)
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    if sa not in p:
        return None
    return sb.join(p.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt"


def yolo_line(cls_id, box, W, H):
    x0, y0, x1, y1 = box
    cx, cy = min(max((x0 + x1) / 2 / W, 0), 1), min(max((y0 + y1) / 2 / H, 0), 1)
    bw, bh = min(max((x1 - x0) / W, 0), 1), min(max((y1 - y0) / H, 0), 1)
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def write_atomic(path, text):
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".part")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def fmt_num(v):
    v = float(v)
    return f"{v:.1f}" if v == round(v) else f"{v:.4f}".rstrip("0")


def delete_caches(root):
    gone = []
    places = [Path(root)] + ([Path(root) / "labels"] if (Path(root) / "labels").is_dir() else [])
    for i, base in enumerate(places):
        it = base.glob("*.cache") if i == 0 else (Path(dp) / f for dp, _, fs in os.walk(base) for f in fs
                                                   if f.endswith(".cache"))
        for p in it:
            try:
                p.unlink()
                gone.append(str(p))
            except OSError as e:
                say(f"   could not delete {p}: {e}")
    return gone


# ------------------------------------------------------------------------------------------ main
def load_index(root):
    path = Path(root) / "index.csv"
    if not path.exists():
        raise SystemExit(f"!! {path} not found. --root must be the folder prepare_data.py wrote (spark640).")
    txt = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = ["split", "cls", "image", "img_small"] + BOX
    miss = [c for c in need if c not in txt.columns]
    if miss:
        raise SystemExit(f"!! index.csv lacks columns {miss}. Its columns: {list(txt.columns)}\n"
                         "   Send this line to Claude.")
    num = pd.DataFrame({c: pd.to_numeric(txt[c], errors="coerce") for c in BOX + TIGHT + ["W", "H"]
                        if c in txt.columns})
    for c in TIGHT:
        if c not in num:
            num[c] = np.nan
    for c in ("W", "H"):
        if c not in num:
            num[c] = 1024.0
    return path, txt, num


def undo(root):
    root = Path(root).expanduser().resolve()
    backups = sorted(p for p in root.glob("backup_labels_*") if (p / "manifest.json").exists()
                     and not p.name.endswith("_undone"))
    if not backups:
        raise SystemExit("!! No backup to undo (backup_labels_*/manifest.json not found).")
    b = backups[-1]
    man = json.loads((b / "manifest.json").read_text())
    say(f"Restoring {len(man['label_files'])} label files and index.csv from {b} ...")
    for rel in man["label_files"]:
        src = b / "labels_before" / rel
        dst = Path(os.sep + rel[len("outside_root/"):]) if rel.startswith("outside_root/") else root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copy2(b / "index.csv", root / "index.csv")
    gone = delete_caches(root)
    b.rename(b.with_name(b.name + "_undone"))
    say(f"Done. Deleted {len(gone)} Ultralytics cache file(s). Backup kept as {b.name}_undone.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", help="corrected labels: the course zip, a folder, or one CSV")
    ap.add_argument("--root", required=True, help="prepared folder with index.csv (e.g. $SCRATCH/CV/spark640)")
    ap.add_argument("--dry-run", action="store_true", help="report only, change nothing")
    ap.add_argument("--undo", action="store_true", help="restore the state before the last apply")
    ap.add_argument("--order", choices=["auto", "x-first", "row-first", "xywh"], default="auto",
                    help="box layout in the new files: (x0,y0,x1,y1), (y0,x0,y1,x1) or (x,y,w,h); "
                         "default: whichever fits the masks (x-first unless another is clearly better)")
    ap.add_argument("--force", action="store_true", help="apply even if a safety check fails")
    args = ap.parse_args()
    root = Path(args.root).expanduser().resolve()
    if args.undo:
        return undo(root)
    if not args.new:
        ap.error("--new is required (or use --undo)")

    name2id = class_ids()
    canon = make_canon(name2id)
    index_path, txt, num = load_index(root)
    idx_cls = txt["cls"].map(lambda c: canon(c) or c)
    idx_name = txt["image"].map(lambda s: os.path.basename(str(s).strip().replace("\\", "/")))
    key2row = {}
    for i, k in enumerate(zip(txt["split"].str.lower(), idx_cls, idx_name)):
        key2row.setdefault(k, []).append(i)
    say(f"index.csv: {len(txt)} rows ({txt['split'].value_counts().to_dict()})")

    # ---- 1. read the corrected CSVs
    work = tempfile.mkdtemp(prefix="newlabels_")
    problems = []
    try:
        frames = []
        for p in collect_csvs(args.new, work):
            try:
                df, used = read_new_csv(p, canon)
            except ValueError as e:
                say(f"   skipped {p.name}: {e}")
                continue
            say(f"   {p.name}: {len(df)} rows | columns image={used['image']!r} class={used['class']!r} "
                f"box={used['box']!r} split from {used['split']}")
            frames.append(df)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if not frames:
        raise SystemExit("!! None of the CSV files has image, class and box columns.")
    new = pd.concat(frames, ignore_index=True)
    test_rows = int((new["split"] == "test").sum())
    new = new[new["split"] != "test"].reset_index(drop=True)
    if test_rows:
        say(f"   ignored {test_rows} rows from test files (no test labels in our prepared copy)")
    bad_cls = new["cls"].isna()
    if bad_cls.any():
        problems.append(f"{int(bad_cls.sum())} rows with an unknown class name, e.g. "
                        f"{new.loc[bad_cls, 'cls_raw'].unique()[:5].tolist()}")

    # ---- 2. match to index.csv
    rows = np.full(len(new), -1)
    status = np.array(["unmatched"] * len(new), dtype=object)
    for j, (sp, c, n) in enumerate(zip(new["split"], new["cls"], new["name"])):
        cands = []
        for s in ([sp] if sp in ("train", "val") else ["train", "val"]):
            cands += key2row.get((s, c, n), [])
        if len(cands) == 1:
            rows[j], status[j] = cands[0], "ok"
        elif len(cands) > 1:
            status[j] = "ambiguous"
    dup = pd.Series(rows[rows >= 0]).duplicated(keep=False)
    if dup.any():
        dup_rows = set(pd.Series(rows[rows >= 0])[dup].tolist())
        for j in range(len(rows)):
            if rows[j] in dup_rows:
                rows[j], status[j] = -1, "duplicate"
    m = rows >= 0
    counts = pd.Series(status).value_counts().to_dict()
    say(f"Matched {int(m.sum())} of {len(new)} rows to index.csv {counts}")
    if (~m).any():
        ex = new.loc[~m, ["src", "split", "cls_raw", "name"]].head(5).to_string(index=False)
        say(f"   examples not matched:\n{ex}")
    match_rate = m.mean() if len(m) else 0.0
    if match_rate < 0.99:
        problems.append(f"only {100 * match_rate:.1f}% of the new rows matched an image in index.csv")

    nb = new.loc[m, ["b0", "b1", "b2", "b3"]].to_numpy(float)
    ri = rows[m]
    W, H = num["W"].to_numpy(float)[ri], num["H"].to_numpy(float)[ri]
    tight = num[TIGHT].to_numpy(float)[ri]
    old = num[BOX].to_numpy(float)[ri]

    if np.isfinite(nb).any() and np.nanmax(nb) <= 1.5:                       # normalised 0-1 boxes
        say("   new boxes are 0-1 fractions: converting to pixels")
        nb = nb * np.column_stack([W, H, W, H])
    layouts = {"x-first": nb, "row-first": nb[:, [1, 0, 3, 2]],
               "xywh": np.column_stack([nb[:, 0], nb[:, 1], nb[:, 0] + nb[:, 2], nb[:, 1] + nb[:, 3]])}
    score = {k: np.nanmedian(iou(v, tight)) if np.isfinite(tight).all(1).any() else np.nan
             for k, v in layouts.items()}
    if args.order != "auto":
        order = args.order
    else:                                    # keep the kit's x-first order unless another layout fits clearly better
        best = max(layouts, key=lambda k: score[k] if np.isfinite(score[k]) else -1)
        base = score["x-first"]
        order = best if (np.isfinite(score[best]) and (not np.isfinite(base) or score[best] > base + 0.05)) \
            else "x-first"
    nb = layouts[order]
    say("Box layout: " + order + " (median IoU with the mask extent: "
        + ", ".join(f"{k} {v:.3f}" for k, v in score.items()) + ")")
    if np.isfinite(score[order]) and score[order] < 0.5:
        problems.append(f"the new boxes do not line up with the masks (median IoU {score[order]:.2f} as {order}); "
                        "the box format may be different")
    valid = np.isfinite(nb).all(1) & (nb[:, 2] > nb[:, 0]) & (nb[:, 3] > nb[:, 1])
    if (~valid).any():
        problems.append(f"{int((~valid).sum())} new boxes are empty or unreadable")
    outside = valid & ((nb[:, 0] < -1) | (nb[:, 1] < -1) | (nb[:, 2] > W + 1) | (nb[:, 3] > H + 1))
    if outside.any():
        say(f"   note: {int(outside.sum())} boxes extend past the image border (kept; YOLO labels are clipped)")

    diff = np.nanmax(np.abs(nb - old), axis=1)
    changed = valid & (diff > CHANGED_PX)
    cls_m = idx_cls.to_numpy()[ri]
    split_m = txt["split"].str.lower().to_numpy()[ri]

    # ---- 3. report
    final = num[BOX].to_numpy(float).copy()                                    # what index.csv will hold
    final[ri[valid]] = nb[valid]
    all_tight = num[TIGHT].to_numpy(float)
    all_cls = idx_cls.to_numpy()
    grid_now = set(getattr(sd, "GRID8_CLASSES", []))
    lines = [f"# Corrected detection labels: report ({dt.datetime.now():%Y-%m-%d %H:%M})", "",
             f"Source: `{args.new}`; prepared folder: `{root}`.",
             f"Rows read: {len(new)}; matched: {int(m.sum())}; changed: {int(changed.sum())} "
             f"(a coordinate moved > {CHANGED_PX} px). Coordinate order: {order}.", ""]
    rows_md = []
    for c in sorted(name2id, key=name2id.get):
        sel_m = cls_m == c
        ch = changed & sel_m
        st_old = conv_stats(num[BOX].to_numpy(float)[all_cls == c], all_tight[all_cls == c])
        st_new = conv_stats(final[all_cls == c], all_tight[all_cls == c])
        mi = np.nanmean(iou(old[ch], nb[ch])) if ch.any() else np.nan
        md = np.nanmedian(np.abs(nb[ch] - old[ch])) if ch.any() else np.nan
        rows_md.append([c, int(sel_m.sum()),
                        f"{int(ch.sum())} ({int((ch & (split_m == 'train')).sum())} train, "
                        f"{int((ch & (split_m == 'val')).sum())} val)",
                        "-" if not np.isfinite(mi) else f"{mi:.3f}", "-" if not np.isfinite(md) else f"{md:.0f}",
                        f"{st_old['iou_mask']:.3f} -> {st_new['iou_mask']:.3f}" if np.isfinite(st_new["iou_mask"])
                        else "-",
                        f"{pct(st_old['tiny'])} -> {pct(st_new['tiny'])}",
                        pct(st_new["grid"]), st_new["sides"],
                        pct(st_new["cut"]), pct(st_new["tight1"]), convention(st_new)])
    lines += ["## Per class (all train + val rows after the change)", "",
              md_table(["class", "matched rows", "changed", "IoU old/new box", "median shift px",
                        "IoU with mask, before -> after", "tiny boxes before -> after", "on 8-px grid",
                        "padding L/T/R/B px", "box cuts into object", "within 1 px of mask", "convention"],
                       rows_md), "",
              "IoU with mask = IoU of the box with the tight box around the mask pixels. Padding = median "
              "distance from the object to each box side (> 0: box larger). Tiny = sqrt(area) < 50 px "
              "(the old LisaPathfinder dot labels).", ""]
    snap_new = [c for c in sorted(name2id, key=name2id.get)
                if convention(conv_stats(final[all_cls == c], all_tight[all_cls == c])) == "8-px grid"]
    lines += ["## Snapping", "",
              f"Classes whose corrected boxes sit on the 8-px grid: {', '.join(snap_new) or 'none'}.",
              f"spark_data.GRID8_CLASSES now: {', '.join(sorted(grid_now, key=lambda c: name2id.get(c, 99)))}."]
    if set(snap_new) != grid_now:
        add, drop = sorted(set(snap_new) - grid_now), sorted(grid_now - set(snap_new))
        lines += ["", f"**Change needed:** add {add or 'nothing'}, remove {drop or 'nothing'}. In spark_data.py "
                      f"set `GRID8_CLASSES = {tuple(snap_new)!r}` (keep its original container type), so "
                      "`eval_det.py --snap` and `make_submission.py export` round those classes too."]
    else:
        lines += ["", "No change to the snapping rule is needed."]
    if problems:
        lines += ["", "## Problems", ""] + [f"- {p}" for p in problems]
    report = "\n".join(lines) + "\n"
    say("\n" + report)

    if args.dry_run:
        say("Dry run: nothing was changed.")
        return
    if problems and not args.force:
        say("!! Not applied because of the problems above (nothing was changed). Fix them, or rerun with "
            "--force if you are sure.")
        sys.exit(1)
    if not changed.any():
        write_atomic(str(root / "corrected_labels_report.md"), report)
        say("Every box already matches the corrected labels: nothing to change. Report: corrected_labels_report.md")
        return

    # ---- 4. apply
    targets = []
    for j in np.flatnonzero(changed):
        i = ri[j]
        lp = label_path(txt.at[i, "img_small"], root)
        targets.append((i, j, lp))
    missing = [lp for _, _, lp in targets if not lp or not os.path.exists(lp)]
    if missing and not args.force:
        ex = txt.at[targets[0][0], "img_small"]
        say(f"!! {len(missing)} label files not found, e.g. {missing[0]} (from img_small {ex}). Nothing changed.")
        sys.exit(1)
    bad_id = []
    for i, j, lp in targets[:200]:                                             # class ids must agree
        try:
            first = open(lp).read().split()
            if first and int(float(first[0])) != name2id[cls_m[j]]:
                bad_id.append((lp, first[0], name2id[cls_m[j]]))
        except (OSError, ValueError):
            pass
    if bad_id and not args.force:
        say(f"!! Class ids differ from the existing label files, e.g. {bad_id[0]}. Nothing changed.")
        sys.exit(1)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = root / f"backup_labels_{stamp}"
    (bdir / "labels_before").mkdir(parents=True)
    shutil.copy2(index_path, bdir / "index.csv")
    rels = []
    for i, j, lp in targets:
        rel = os.path.relpath(lp, root)
        if rel.startswith(".."):
            rel = "outside_root/" + lp.lstrip(os.sep)
        if os.path.exists(lp):
            (bdir / "labels_before" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lp, bdir / "labels_before" / rel)
            rels.append(rel)
    (bdir / "manifest.json").write_text(json.dumps({
        "created": stamp, "source": str(args.new), "changed_rows": int(changed.sum()),
        "order": order, "label_files": rels}, indent=1))

    for i, j, lp in targets:
        if lp and os.path.isdir(os.path.dirname(lp)):
            write_atomic(lp, yolo_line(name2id[cls_m[j]], nb[j], W[j], H[j]))
        for k, c in enumerate(BOX):
            txt.at[i, c] = fmt_num(nb[j, k])
    fd, tmp = tempfile.mkstemp(dir=str(root), prefix=".index_", suffix=".csv")
    os.close(fd)
    txt.to_csv(tmp, index=False)
    os.replace(tmp, index_path)
    gone = delete_caches(root)
    write_atomic(str(root / "corrected_labels_report.md"), report)
    say(f"Applied: {len(targets)} label files and their rows in index.csv updated.")
    say(f"Backup: {bdir} (undo with --undo). Deleted {len(gone)} Ultralytics cache file(s): "
        + (", ".join(os.path.relpath(g, root) for g in gone) or "none found"))
    say("Report saved as corrected_labels_report.md.")


if __name__ == "__main__":
    main()
