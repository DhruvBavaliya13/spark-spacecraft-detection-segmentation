#!/usr/bin/env python3
"""
prepare_data.py  -  build the training-ready copy of SPARK 2024 (as a CPU batch job)

    sbatch prepare.sbatch          (wraps: python prepare_data.py --data <dataset> --out <spark640>)

Safe to rerun: files that already exist and are complete are kept (whole file read: start and end markers,
no zero-filled gaps, clean decode), missing or damaged ones are rebuilt, and measurements are reused from an
earlier index.csv. A run stopped by
its time limit therefore continues where it stopped when resubmitted. Every file is written to a temporary
name and renamed when complete, so a stopped job never leaves a half-written file. --force rebuilds everything.
Exits with code 1 if any image could not be prepared, so dependent training jobs do not start.

Writes into --out:
  images/<class>/<split>/<name>.jpg   images resized to --size (INTER_AREA, JPEG quality 95); 640 px files
                                      load ~3x faster than the 1024 px originals, so the GPU is not starved
  labels/<class>/<split>/<name>.txt   YOLO labels "class cx cy w h" (0-1) from the CSV boxes (x-first)
  masks/<class>/<split>/<name>.png    segmentation labels 0 background / 1 body / 2 panel, same size as images
  train.txt  val.txt  val_small.txt   image lists; val_small = --val-small images per class for quick
                                      per-epoch checks (final numbers always come from the full val set)
  spark640.yaml                       Ultralytics dataset file (val = val_small)
  index.csv                           one row per image: original and prepared paths, CSV box, tight box
                                      measured from the mask, body / panel pixel counts. All other scripts use it.
  label_audit.md                      how the CSV boxes relate to the visible object, measured on ALL images

The originals are never modified.
"""
# pyright: reportMissingImports=false
# pyright: reportMissingModuleSource=false
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

try:
    import cv2
    import numpy as np
    import pandas as pd
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing required dependency {exc.name!r}; install opencv-python, numpy, and pandas."
    ) from exc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import (CLASSES, GRID8_CLASSES, load_dataset, mask_extent, read_mask,  # noqa: E402
                        resize_long, safe_dir, box_iou)

MARKERS = {"jpg": (b"\xff\xd8", b"\xff\xd9"),                       # JPEG start / end
           "png": (b"\x89PNG\r\n\x1a\n", b"IEND\xaeB`\x82")}       # PNG signature / last chunk
ZERO_HOLE = bytes(512)   # two jobs writing one file at once can leave a zero-filled gap inside it
STATS = ["W", "H", "tx0", "ty0", "tx1", "ty1", "body_px", "panel_px"]


def complete_size(path, kind):
    """(width, height) if the prepared file is whole and decodes cleanly, else None. Checks the start and
    end markers, looks for zero-filled gaps, decodes the pixels, and for masks checks values are 0, 1 or 2."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        start, end = MARKERS[kind]
        if not (data.startswith(start) and data.endswith(end)) or ZERO_HOLE in data:
            return None
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None or (kind == "png" and (img.ndim != 2 or img.max() > 2)):
            return None
        return img.shape[1], img.shape[0]
    except Exception:
        return None


def label_ok(path, cls_id):
    try:
        with open(path) as f:
            v = f.read().split()
        return len(v) == 5 and int(v[0]) == cls_id and all(0 <= float(x) <= 1 for x in v[1:])
    except (OSError, ValueError):
        return False


def write_atomic(path, data):
    """Write to <path>.part, then rename: a job stopped mid-write never leaves a cut-off file behind."""
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def encode(ext, img, params=()):
    ok, buf = cv2.imencode(ext, img, list(params))
    if not ok:
        raise IOError(f"cannot encode {ext}")
    return buf.tobytes()


def work(task):
    """Make sure one image's three prepared files exist and are complete, and measure its mask.
    Complete files are kept; missing, cut-off or wrong-size ones are rebuilt from the originals."""
    i, img_path, mask_path, out_img, out_mask, out_lab, cls_id, box, size, quality, known, force = task
    cv2.setNumThreads(1)
    try:
        ok = False
        if not force:
            s_img = complete_size(out_img, "jpg")
            ok = (s_img is not None and max(s_img) == size and complete_size(out_mask, "png") == s_img
                  and label_ok(out_lab, cls_id))
        if ok and known is not None:
            return {"i": i, **known, "rebuilt": False, "error": ""}
        lab = read_mask(mask_path)
        if ok:                                   # files are fine, only the measurements are missing
            H, W = lab.shape
        else:
            bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if bgr is None:
                raise IOError(f"cannot read {img_path}")
            H, W = bgr.shape[:2]
            if lab.shape != (H, W):
                lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
            small = resize_long(bgr, size, cv2.INTER_AREA)
            lab_small = cv2.resize(lab, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
            x0, y0, x1, y1 = box
            cx, cy = min(max((x0 + x1) / 2 / W, 0), 1), min(max((y0 + y1) / 2 / H, 0), 1)
            bw, bh = min(max((x1 - x0) / W, 0), 1), min(max((y1 - y0) / H, 0), 1)
            write_atomic(out_img, encode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality]))
            write_atomic(out_mask, encode(".png", lab_small))
            write_atomic(out_lab, f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n".encode())
        ext = mask_extent(lab)
        n = np.bincount(lab.ravel(), minlength=3)
        t = ext if ext is not None else (np.nan,) * 4
        return {"i": i, "W": W, "H": H, "tx0": t[0], "ty0": t[1], "tx1": t[2], "ty1": t[3],
                "body_px": int(n[1]), "panel_px": int(n[2]), "rebuilt": not ok, "error": ""}
    except Exception as e:  # report and keep going
        return {"i": i, "error": repr(e)}


# ------------------------------------------------------------------------------------ label audit
def audit(df):
    """Compare every CSV box with the tight box around the mask, per class."""
    d = df.dropna(subset=["tx0"]).copy()
    g = d[["x0", "y0", "x1", "y1"]].to_numpy(float)
    t = d[["tx0", "ty0", "tx1", "ty1"]].to_numpy(float)
    W, H = d.W.to_numpy(float), d.H.to_numpy(float)
    f8, c8, r8 = (lambda v: np.floor(v / 8) * 8), (lambda v: np.ceil(v / 8) * 8), (lambda v: np.round(v / 8) * 8)
    out_ex = np.stack([f8(t[:, 0]), f8(t[:, 1]), np.minimum(W, c8(t[:, 2])), np.minimum(H, c8(t[:, 3]))], 1)
    out_in = np.stack([f8(t[:, 0]), f8(t[:, 1]), np.minimum(W, c8(t[:, 2] - 1)), np.minimum(H, c8(t[:, 3] - 1))], 1)
    near = np.stack([r8(t[:, 0]), r8(t[:, 1]), np.minimum(W, r8(t[:, 2])), np.minimum(H, r8(t[:, 3]))], 1)
    pad = np.stack([t[:, 0] - g[:, 0], t[:, 1] - g[:, 1], g[:, 2] - t[:, 2], g[:, 3] - t[:, 3]], 1)
    d["iou"] = box_iou(g, t)
    d["tight"] = (g == t).all(1)
    d["tight1"] = (np.abs(g - t) <= 1).all(1)
    d["grid"] = (np.mod(g, 8) == 0).all(1)
    d["out8"] = (g == out_ex).all(1) | (g == out_in).all(1)
    d["near8"] = (g == near).all(1)
    d["inside"] = (pad < 0).any(1)
    for k, name in enumerate("LTRB"):
        d[f"pad{name}"] = pad[:, k]
    d["no_panel"] = d.panel_px == 0
    # constant padding of k px per side (clipped at the image border), k = the class's median padding
    k_cls = d.groupby("cls")[["padL", "padT", "padR", "padB"]].median().median(axis=1).round().clip(lower=0)
    k = d.cls.map(k_cls).to_numpy(float)
    padk = np.stack([np.maximum(0, t[:, 0] - k), np.maximum(0, t[:, 1] - k),
                     np.minimum(W, t[:, 2] + k), np.minimum(H, t[:, 3] + k)], 1)
    d["padk"] = (np.abs(g - padk) <= 1).all(1)

    rules = {"tight": "tight", "tight1": "tight (+-1 px)", "out8": "rounded outward to 8 px",
             "near8": "rounded to nearest 8 px", "padk": "padded by a constant k px (+-1)"}
    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    rows, verdicts = [], []
    for c in CLASSES:
        s = d[d.cls == c]
        if not len(s):
            continue
        shares = {r: s[r].mean() for r in rules}
        best = max(shares, key=lambda r: shares[r])
        label = rules[best].replace("k px", f"{k_cls[c]:.0f} px")
        verdicts.append(f"- **{c}**: " + (f"{label} ({pc(shares[best])} of boxes)" if shares[best] >= 0.5 else
                                         f"no simple rule (best: {rules[best]}, {pc(shares[best])}); "
                                         f"median padding {s.padL.median():+.0f}/{s.padT.median():+.0f}/"
                                         f"{s.padR.median():+.0f}/{s.padB.median():+.0f} px"))
        rows.append([c, len(s), f"{s.iou.mean():.3f}", pc(shares["tight"]), pc(shares["tight1"]), pc(s.grid.mean()),
                     pc(shares["out8"]), pc(shares["near8"]),
                     " / ".join(f"{s[f'pad{k}'].median():+.0f}" for k in "LTRB"), pc(s.inside.mean()),
                     pc(s.no_panel.mean())])
    hdr = ["class", "n", "mean IoU box vs object", "= tight", "tight +-1 px", "all coords on 8-grid",
           "= rounded outward to 8", "= rounded to nearest 8", "median padding L/T/R/B (px)",
           "box cuts into object", "no panel pixels"]
    table = ["| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
    table += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]

    side = np.sqrt((d.x1 - d.x0) * (d.y1 - d.y0))
    border = (d.x0 <= 0) | (d.y0 <= 0) | (d.x1 >= d.W) | (d.y1 >= d.H)
    tiny = side < 50
    grid_classes = sorted(c for c in CLASSES if c in GRID8_CLASSES)
    lines = ["# Label audit (all images)", "",
             "Tight box = smallest box around every body or panel pixel of the decoded mask (exclusive max, like "
             "the CSV). Padding = how far the CSV box extends beyond it on each side (+ = larger than the object).",
             "", *table, "", "## Which rule reproduces the CSV boxes", "", *verdicts, "",
             "## Other checks", "",
             f"- Images with no body or panel pixels at all: {int(df.tx0.isna().sum())}",
             f"- Tiny boxes (sqrt(area) < 50 px): {int(tiny.sum())} ({pc(tiny.mean())}); "
             f"of these, touching the image border: {pc(border[tiny].mean()) if tiny.any() else 'n/a'}",
             f"- Boxes touching the border overall: {pc(border.mean())}",
             f"- Images without solar-panel pixels: train {pc(d[d.split == 'train'].no_panel.mean())}, "
             f"val {pc(d[d.split == 'val'].no_panel.mean())}",
             "", f"_GRID8_CLASSES currently assumed by eval_det.py: {', '.join(grid_classes)}._"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder with images/, mask/, train.csv, val.csv")
    ap.add_argument("--out", required=True, type=Path, help="output folder, e.g. $SCRATCH/CV/spark640")
    ap.add_argument("--size", type=int, default=640, help="long side of the prepared images (default 640)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality of the prepared images")
    ap.add_argument("--val-small", type=int, default=400, help="val images per class in val_small.txt")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="rebuild every file, even complete ones")
    args = ap.parse_args()
    t0 = time.time()
    out = args.out.expanduser().resolve()

    print(f"Reading CSVs and indexing files below {args.data} ...", flush=True)
    df: pd.DataFrame = load_dataset(args.data)
    print(f"{len(df)} rows: {df.split.value_counts().to_dict()} | {args.workers} workers", flush=True)

    known = {}
    if (out / "index.csv").exists() and not args.force:
        old = pd.read_csv(out / "index.csv")
        if set(STATS + ["img_small"]) <= set(old.columns):
            known = {p: {c: (float(v) if pd.notna(v) else np.nan) for c, v in zip(STATS, vals)}
                     for p, vals in zip(old.img_small, old[STATS].itertuples(index=False))}
        print(f"Earlier run found: checking its {len(known)} images; complete files are kept, "
              f"missing or broken ones rebuilt.", flush=True)

    rel_paths: list[str] = [
        os.path.join(safe_dir(str(cls)), str(split), Path(str(image)).stem)
        for cls, split, image in zip(df["cls"], df["split"], df["image"])
    ]
    df["img_small"] = [str(out / "images" / f"{r}.jpg") for r in rel_paths]
    df["mask_small"] = [str(out / "masks" / f"{r}.png") for r in rel_paths]
    df["label_small"] = [str(out / "labels" / f"{r}.txt") for r in rel_paths]
    for r in rel_paths:
        for kind in ("images", "masks", "labels"):
            (out / kind / r).parent.mkdir(parents=True, exist_ok=True)

    tasks = [(i, r.img_path, r.mask_path, r.img_small, r.mask_small, r.label_small, int(r.cls_id),
              (r.x0, r.y0, r.x1, r.y1), args.size, args.quality, known.get(r.img_small), args.force)
             for i, r in zip(df.index, df.itertuples())]
    results, t1, rebuilt = [], time.time(), 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for k, res in enumerate(ex.map(work, tasks, chunksize=64), 1):
            results.append(res)
            rebuilt += bool(res.get("rebuilt"))
            if k % 5000 == 0 or k == len(tasks):
                rate = k / (time.time() - t1)
                print(f"  {k}/{len(tasks)} images, {rebuilt} (re)built  ({rate:.0f}/s, "
                      f"~{(len(tasks) - k) / rate / 60:.1f} min left)", flush=True)
    res = pd.DataFrame(results).set_index("i")
    errors = res[res.error != ""]
    if len(errors):
        print(f"!! {len(errors)} images failed, e.g.:\n{errors.error.head().to_string()}")
    df = df.join(res.drop(columns=["error", "rebuilt"], errors="ignore"))
    df = df[df.W.notna()].copy()
    df[["W", "H", "body_px", "panel_px"]] = df[["W", "H", "body_px", "panel_px"]].astype(int)
    df[["tx0", "ty0", "tx1", "ty1"]] = df[["tx0", "ty0", "tx1", "ty1"]].round().astype("Int64")  # empty mask: blank

    rng = np.random.default_rng(args.seed)
    df["val_small"] = False
    for c in CLASSES:
        ids = df.index[(df.split == "val") & (df.cls == c)].to_numpy()
        pick = rng.choice(ids, size=min(args.val_small, len(ids)), replace=False)
        df.loc[pick, "val_small"] = True

    cols = ["split", "cls", "cls_id", "image", "mask", "img_path", "mask_path", "img_small", "mask_small",
            "label_small", "W", "H", "x0", "y0", "x1", "y1", "tx0", "ty0", "tx1", "ty1",
            "body_px", "panel_px", "val_small"]
    df[cols].to_csv(out / "index.csv", index=False)
    for name, sel in (("train", df.split == "train"), ("val", df.split == "val"), ("val_small", df.val_small)):
        (out / f"{name}.txt").write_text("\n".join(sorted(df.loc[sel, "img_small"])) + "\n")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "spark640.yaml").write_text(
        f"# Ultralytics dataset file written by prepare_data.py\npath: {out}\ntrain: train.txt\n"
        f"val: val_small.txt\nnames:\n{names}\n")

    report = audit(df)
    (out / "label_audit.md").write_text(report)
    print("\n" + report)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Outputs in {out}")
    print(f"  train {int((df.split == 'train').sum())} | val {int((df.split == 'val').sum())} | "
          f"val_small {int(df.val_small.sum())} | (re)built {rebuilt} | kept {len(tasks) - rebuilt - len(errors)} | "
          f"failed {len(errors)}")
    if len(errors):
        sys.exit(f"{len(errors)} images failed: fix them before training (dependent jobs will not start).")


if __name__ == "__main__":
    main()