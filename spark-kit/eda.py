#!/usr/bin/env python3
"""
eda.py  -  SPARK 2024 data sanity check and exploratory data analysis (week 1)

Answers five questions with numbers and pictures:
  1. Is the download complete?       file counts, missing files, broken CSV rows, train/val overlap
  2. What is the box order?          (x_min, y_min, x_max, y_max) or (y_min, x_min, y_max, x_max),
                                     decided by overlap with the masks instead of guessing
  3. How were the boxes drawn?       padding around the visible object, coordinates snapped to a grid
  4. How are the masks encoded?      colours actually present in the JPEG masks, ambiguous pixels
  5. What does the data look like?   class balance, object size (~ distance), truncation, lighting

Run it on a compute node (interactive job), not on the access node:
    si -c 8 -t 1:00:00
    micromamba activate spark
    python eda.py --data $SCRATCH/spark2024/data --out $SCRATCH/spark2024/eda_out

Outputs in --out: summary.md, stats.json, bbox_order_check.jpg, samples_grid.jpg, five .png plots.
Needs only numpy, pandas, Pillow and matplotlib.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
import pandas as pd  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
from PIL import Image, ImageDraw, ImageFont  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

import matplotlib  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

KNOWN_CLASSES = ["VenusExpress", "Cheops", "LisaPathfinder", "ObservationSat1", "Proba2",
                 "Proba3", "Proba3ocs", "Smart1", "Soho", "XMM Newton"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
AMBIG = 100                      # RGB distance: farther than this from black/red/blue = ambiguous pixel
# A background pixel counts as "space" when it is dark AND colourless. Calibrated on SPARK 2024 thumbnails:
# rendered space is neutral grey ~31-36/255 (saturation ~0), while Earth, even dark ocean, is brighter or bluish.
SPACE_GRAY, SPACE_SAT = 48, 12
OVERLAY = {1: (255, 70, 70), 2: (70, 130, 255)}   # body, panel (display colours)
GREEN, ORANGE = (40, 220, 90), (255, 165, 0)


def say(msg):
    print(msg, flush=True)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# --------------------------------------------------------------------------------- locating files
def find_one(root, names, want_dir, max_depth=4):
    """Breadth-first search below root for a file or folder whose name (any case) is in names."""
    names = {n.lower() for n in names}
    level = [str(root)]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            try:
                entries = sorted(os.scandir(d), key=lambda e: e.name)
            except OSError:
                continue
            for e in entries:
                is_dir = e.is_dir(follow_symlinks=False)
                if is_dir == want_dir and e.name.lower() in names:
                    return Path(e.path)
                if is_dir and not e.name.startswith("."):
                    nxt.append(e.path)
        level = nxt
    return None


def index_files(root):
    """file name -> every full path with that name (names repeat across class folders)."""
    idx, n = defaultdict(list), 0
    for dirpath, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                idx[f].append(os.path.join(dirpath, f))
                n += 1
    return idx, n


def resolve(idx, name, cls, split):
    """CSV file name -> path. With duplicates, pick the copy inside this class's (and split's) folder."""
    if not isinstance(name, str) or not name:
        return None
    cands = idx.get(os.path.basename(name))
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    c, s = norm(cls), split.lower()

    def score(p):
        parts = [x.lower() for x in Path(p).parts]
        return 2 * (c in {norm(x) for x in parts}) + (s in parts)

    best = max(cands, key=score)
    return best if score(best) >= 2 else None


def match_status(idx, names, paths):
    """(missing, ambiguous): no file with that name / several files and no class folder to choose."""
    missing = ambiguous = 0
    for n, p in zip(names, paths):
        if pd.isna(p):          # pandas stores "no path" as None or NaN depending on version
            if isinstance(n, str) and idx.get(os.path.basename(n)):
                ambiguous += 1
            else:
                missing += 1
    return missing, ambiguous


# ------------------------------------------------------------------------------------ CSV loading
def pick(cols, include, exclude=()):
    for c in cols:
        lc = c.lower()
        if any(k in lc for k in include) and not any(k in lc for k in exclude):
            return c
    return None


def load_split(path, split):
    raw = pd.read_csv(path)
    cols = [str(c) for c in raw.columns]
    c_img = pick(cols, ["image", "img", "file"], ["mask", "layer"])
    c_mask = pick(cols, ["mask", "layer"])
    c_cls = pick(cols, ["class", "label", "category"])
    c_box = pick(cols, ["box"])
    if not (c_img and c_cls and c_box):
        sys.exit(f"!! {path}: cannot identify image / class / bbox columns among {cols}")

    image_col = raw.loc[:, c_img].astype("string").str.strip()
    cls_col = raw.loc[:, c_cls].astype("string").str.strip()
    bbox_col = raw.loc[:, c_box].astype("string")
    mask_col = (
        raw.loc[:, c_mask].astype("string").str.strip()
        if c_mask is not None
        else pd.Series([None] * len(raw), index=raw.index, dtype="string")
    )

    nums = bbox_col.str.findall(r"-?\d+(?:\.\d+)?")
    good = nums.map(len).eq(4).to_numpy()
    xy = np.full((len(raw), 4), np.nan)
    if good.any():
        xy[good] = np.array(nums[good].tolist(), dtype=float)
    df = pd.DataFrame({
        "split": split,
        "image": image_col,
        "mask": mask_col,
        "cls": cls_col,
        "a": xy[:, 0], "b": xy[:, 1], "c": xy[:, 2], "d": xy[:, 3],
    })
    info = {"file": str(path), "columns": cols, "bbox_column": c_box,
            "example_bbox": str(raw[c_box].iloc[0]) if len(raw) else "",
            "unparsable_bbox_rows": int((~good).sum())}
    return df, info


def order_classes(found):
    known = {norm(k): k for k in KNOWN_CLASSES}
    first = [c for k in KNOWN_CLASSES for c in found if norm(c) == norm(k)]
    return first + sorted(c for c in found if norm(c) not in known)


# ---------------------------------------------------------------------------- pixel-level analysis
def nearest_label(m):
    """RGB mask (int32, H x W x 3) -> labels 0 bg / 1 body (red) / 2 panel (blue), plus distances."""
    R, G, B = m[..., 0], m[..., 1], m[..., 2]
    dist = np.stack([R * R + G * G + B * B,
                     (R - 255) ** 2 + G * G + B * B,
                     R * R + G * G + (B - 255) ** 2], axis=-1)
    return dist.argmin(-1), dist


def iou(p, q):
    ix = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    iy = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = ix * iy
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / union if union > 0 else 0.0


def analyse(task):
    """Decode one mask and its image; measure everything that needs pixels."""
    i, img_p, mask_p, box = task
    try:
        m = np.asarray(Image.open(mask_p).convert("RGB"), dtype=np.int32)
        with Image.open(img_p) as im:
            img_size = im.size
            rgb = np.asarray(im.convert("RGB").reduce(4), dtype=np.int16)
    except Exception as e:  # unreadable or truncated file
        return {"i": i, "error": repr(e)}, None

    lab, dist = nearest_label(m)
    q = m // 32
    hist = np.bincount((q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).ravel(), minlength=512)
    share = np.bincount(lab.ravel(), minlength=3) / lab.size
    r = {"i": i, "mask_w": m.shape[1], "mask_h": m.shape[0], "img_w": img_size[0], "img_h": img_size[1],
         "ambiguous": float((dist.min(-1) > AMBIG ** 2).mean()),
         "bg": float(share[0]), "body": float(share[1]), "panel": float(share[2])}

    small = lab[::4, ::4]
    h, w = min(small.shape[0], rgb.shape[0]), min(small.shape[1], rgb.shape[1])
    small, rgb = small[:h, :w], rgb[:h, :w]
    g = rgb.mean(-1)
    space = (g < SPACE_GRAY) & ((rgb.max(-1) - rgb.min(-1)) < SPACE_SAT)
    r["brightness"] = float(g.mean())
    bgm = small == 0
    r["space_bg"] = float(space[bgm].mean()) if bgm.any() else float("nan")

    fg = lab > 0
    if fg.any():
        ys, xs = np.flatnonzero(fg.any(1)), np.flatnonzero(fg.any(0))
        ext = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
        a, b, c, d = box
        for tag, bb in (("xy", (a, b, c, d)), ("yx", (b, a, d, c))):
            r[f"iou_{tag}"] = iou(bb, ext)
            # padding per side (left, top, right, bottom): + = box larger than the visible object
            r[f"pad_{tag}"] = (ext[0] - bb[0], ext[1] - bb[1], bb[2] - ext[2], bb[3] - ext[3])
        r["ext"] = ext
    return r, hist


# ------------------------------------------------------------------------------------- pictures
def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def tile(img_p, mask_p, box, size, label):
    im = Image.open(img_p).convert("RGB")
    s = size / max(im.size)
    im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BILINEAR)
    if mask_p:
        m = np.asarray(Image.open(mask_p).convert("RGB").resize(im.size, Image.NEAREST), dtype=np.int32)
        lab, _ = nearest_label(m)
        arr = np.asarray(im, dtype=np.float32).copy()
        for k, col in OVERLAY.items():
            sel = lab == k
            arr[sel] = 0.55 * arr[sel] + 0.45 * np.array(col, dtype=np.float32)
        im = Image.fromarray(arr.astype(np.uint8))
    canvas = Image.new("RGB", (size, size))
    canvas.paste(im, (0, 0))
    dr = ImageDraw.Draw(canvas)
    if box is not None:
        a, b, c, d = (v * s for v in box)
        dr.rectangle([a, b, c, d], outline=GREEN, width=3)    # read as (x_min, y_min, x_max, y_max)
        dr.rectangle([b, a, d, c], outline=ORANGE, width=2)   # read as (y_min, x_min, y_max, x_max)
    dr.rectangle([0, 0, size, 17], fill=(0, 0, 0))
    dr.text((4, 2), label, fill=(255, 255, 255), font=get_font(12))
    return canvas


def grid(tiles, cols, header=None, pad=4):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    top = 30 if header else 0
    G = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad) + pad + top), (35, 35, 35))
    if header:
        ImageDraw.Draw(G).text((8, 7), header, fill=(255, 255, 255), font=get_font(15))
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        G.paste(t, (pad + c * (w + pad), top + pad + r * (h + pad)))
    return G


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------------- markdown
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path,
                    help="folder containing images/, mask/, train.csv and val.csv (nesting is fine)")
    ap.add_argument("--out", default=Path("eda_out"), type=Path)
    ap.add_argument("--per-class", type=int, default=200,
                    help="train images per class decoded for the pixel-level checks (default 200)")
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", min(8, os.cpu_count() or 1))))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = args.data.expanduser().resolve()

    # ---- 1. locate everything ---------------------------------------------------------------
    train_csv = find_one(data, ["train.csv"], False)
    val_csv = find_one(data, ["val.csv", "valid.csv", "validation.csv"], False)
    img_dir = find_one(data, ["images", "image", "imgs"], True)
    mask_dir = find_one(data, ["mask", "masks"], True)
    say(f"train.csv : {train_csv}\nval.csv   : {val_csv}\nimages/   : {img_dir}\nmask/     : {mask_dir}")
    if not (train_csv or val_csv) or not img_dir:
        sys.exit("!! Could not find the CSV files and the images folder below --data. Check where you unzipped.")

    frames, csv_info = [], {}
    for split, p in (("train", train_csv), ("val", val_csv)):
        if p:
            f, info = load_split(p, split)
            frames.append(f)
            csv_info[split] = info
    df = pd.concat(frames, ignore_index=True)
    classes = order_classes(list(df.cls.unique()))
    say(f"CSV rows: {len(df)} | classes: {len(classes)} | bbox example: {next(iter(csv_info.values()))['example_bbox']}")

    say("Indexing image and mask files (up to a minute on Lustre)...")
    img_idx, n_img = index_files(img_dir)
    mask_idx, n_mask = index_files(mask_dir) if mask_dir else ({}, 0)
    df["img_path"] = [resolve(img_idx, r.image, r.cls, r.split) for r in df.itertuples()]
    df["mask_path"] = [resolve(mask_idx, r.mask, r.cls, r.split) if mask_dir else None for r in df.itertuples()]

    # ---- 2. completeness ---------------------------------------------------------------------
    comp_rows = []
    for split in ("train", "val"):
        s = df[df.split == split]
        if not len(s):
            continue
        mi, ai = match_status(img_idx, s.image, s.img_path)
        mm, am = match_status(mask_idx, s["mask"], s.mask_path) if mask_dir else ("n/a", "n/a")
        comp_rows.append([split, len(s), mi, ai, mm, am, csv_info[split]["unparsable_bbox_rows"]])
    dup = int(df.duplicated(["split", "cls", "image"]).sum())
    keys = {sp: set(zip(df.loc[df.split == sp, "cls"], df.loc[df.split == sp, "image"])) for sp in ("train", "val")}
    overlap = len(keys["train"] & keys["val"])
    counts = df.groupby(["cls", "split"]).size().unstack(fill_value=0).reindex(classes)

    paths = df.img_path.dropna().tolist()
    sizes = Counter()
    for p in rng.sample(paths, min(60, len(paths))):
        with Image.open(p) as im:
            sizes[im.size] += 1
    W, H = sizes.most_common(1)[0][0] if sizes else (1024, 1024)

    # ---- 3. box statistics from the CSV (all rows) -------------------------------------------
    ok = df[["a", "b", "c", "d"]].notna().all(axis=1)
    valid = ok & (df.c > df.a) & (df.d > df.b)
    inverted = int((ok & ~valid).sum())
    bx = df[valid].copy()
    lim = max(W, H)
    out_of_range = int(((bx[["a", "b"]] < 0).any(axis=1) | (bx[["c", "d"]] > lim).any(axis=1)).sum())
    bx["side"] = np.sqrt((bx.c - bx.a) * (bx.d - bx.b))
    touch = (bx.a <= 0) | (bx.b <= 0) | (bx.c >= W) | (bx.d >= H)
    small = {t: float((bx.side * t / lim < 32).mean()) for t in (640, 1024)}
    xy = bx[["a", "b", "c", "d"]].to_numpy()
    snap = pd.DataFrame({"cls": bx.cls.to_numpy(),
                         **{f"x{k}": np.isclose(np.mod(xy, k), 0).all(axis=1) for k in (4, 8, 16)}})
    snap = snap.groupby("cls").mean().reindex(classes)

    # ---- 4. pixel-level checks on a per-class sample ----------------------------------------
    pool = df[(df.split == "train") & valid & df.img_path.notna() & df.mask_path.notna()]
    tasks = []
    for cls in classes:
        ids = list(pool.index[pool.cls == cls])
        rng.shuffle(ids)
        for i in ids[: args.per_class]:
            r = df.loc[i]
            tasks.append((int(i), r.img_path, r.mask_path, (float(r.a), float(r.b), float(r.c), float(r.d))))
    say(f"Decoding {len(tasks)} masks and images with {args.workers} workers...")
    results, hist = [], np.zeros(512, dtype=np.int64)
    if tasks:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for r, h in ex.map(analyse, tasks, chunksize=8):
                results.append(r)
                if h is not None:
                    hist += h
    px = pd.DataFrame(results)
    errors = int(px["error"].notna().sum()) if "error" in px else 0
    if len(px):
        px["cls"] = df.loc[px.i, "cls"].to_numpy()
        px = px[px["error"].isna()] if "error" in px else px

    # box order + label convention
    order = {"verdict": "unknown (no masks could be decoded)", "tag": "xy"}
    conv_rows, conv = [], pd.DataFrame()
    if len(px) and "iou_xy" in px:
        v = px.dropna(subset=["iou_xy"]).copy()
        mxy, myx = float(v.iou_xy.mean()), float(v.iou_yx.mean())
        if mxy > 0.5 and mxy > myx + 0.05:
            tag, verdict = "xy", "x-first: (x_min, y_min, x_max, y_max)"
        elif myx > 0.5 and myx > mxy + 0.05:
            tag, verdict = "yx", "row-first: (y_min, x_min, y_max, x_max)"
        else:
            tag, verdict = ("xy" if mxy >= myx else "yx"), "UNCLEAR - inspect bbox_order_check.jpg"
        order = {"verdict": verdict, "tag": tag, "mean_iou_x_first": mxy, "mean_iou_row_first": myx,
                 "share_x_first_better": float((v.iou_xy > v.iou_yx).mean()), "n": int(len(v))}
        pads = np.array(v[f"pad_{tag}"].tolist(), dtype=float)
        ext = np.array(v["ext"].tolist(), dtype=float)
        ew, eh = ext[:, 2] - ext[:, 0], ext[:, 3] - ext[:, 1]
        rel = pads / np.stack([ew, eh, ew, eh], axis=1).clip(min=1)
        conv = pd.DataFrame({"cls": v.cls.to_numpy(), "iou": v[f"iou_{tag}"].to_numpy(),
                             "L": pads[:, 0], "T": pads[:, 1], "R": pads[:, 2], "B": pads[:, 3],
                             "rel": rel.mean(axis=1)})
        for cls in classes:
            g = conv[conv.cls == cls]
            if not len(g):
                continue
            conv_rows.append([cls, len(g), f"{g.iou.mean():.3f}",
                              " / ".join(f"{g[k].median():+.0f}" for k in "LTRB"),
                              f"{100 * g.rel.median():+.1f}%",
                              pct(snap.loc[cls, "x8"]), pct(snap.loc[cls, "x16"])])

    # mask colours
    top_colours = []
    tot = hist.sum()
    for code in np.argsort(hist)[::-1][:8]:
        if tot == 0 or hist[code] == 0:
            break
        q = (code // 64, (code // 8) % 8, code % 8)
        top_colours.append([f"R {q[0]*32}-{q[0]*32+31}, G {q[1]*32}-{q[1]*32+31}, B {q[2]*32}-{q[2]*32+31}",
                            f"{100 * hist[code] / tot:.2f}%"])

    # ---- 5. pictures --------------------------------------------------------------------------
    say("Drawing figures...")
    fig, ax = plt.subplots(figsize=(9, 4))
    counts.plot.bar(ax=ax, color=["#4C72B0", "#DD8452"][: counts.shape[1]])
    ax.set_ylabel("images"); ax.set_xlabel(""); ax.set_title("Images per class and split")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save_fig(fig, out / "class_counts.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    side = bx.side[bx.side > 0]
    if len(side):
        ax.hist(side, bins=np.logspace(np.log10(max(1.0, side.min())), np.log10(lim), 50), color="#4C72B0")
        ax.set_xscale("log")
        for t, ls in ((640, "--"), (1024, ":")):
            ax.axvline(32 * lim / t, color="k", ls=ls, lw=1, label=f"left of line: < 32 px when resized to {t}")
        ax.legend()
    ax.set_xlabel("box size = sqrt(width x height), original pixels"); ax.set_ylabel("boxes")
    ax.set_title("Object size (a proxy for distance)")
    save_fig(fig, out / "box_sizes.png")

    if len(px):
        g = px.groupby("cls")[["body", "panel"]].mean().reindex(classes).fillna(0) * 100
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(g.index, g.body, color="#d9534f", label="body")
        ax.barh(g.index, g.panel, left=g.body, color="#428bca", label="solar panel")
        ax.invert_yaxis(); ax.legend()
        ax.set_xlabel("% of image pixels (mean over sampled images)"); ax.set_title("How much of the image each part covers")
        save_fig(fig, out / "mask_shares.png")

        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        axs[0].hist(px.brightness.dropna(), bins=40, color="#4C72B0")
        axs[0].set_xlabel("mean image brightness (0-255)"); axs[0].set_ylabel("images"); axs[0].set_title("Lighting")
        axs[1].hist(px.space_bg.dropna() * 100, bins=np.linspace(0, 100, 41), color="#55A868")
        axs[1].set_xlabel("% of background pixels that look like space (dark, colourless)")
        axs[1].set_title("Space vs Earth behind the target")
        save_fig(fig, out / "lighting.png")

    if len(conv):
        have = [c for c in classes if (conv.cls == c).any()]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.boxplot([conv.loc[conv.cls == c, "iou"].to_numpy() for c in have], showfliers=False)
        ax.set_xticks(range(1, len(have) + 1))
        ax.set_xticklabels(have, rotation=30, ha="right")
        ax.set_ylabel("IoU(CSV box, mask extent)"); ax.set_title("How tightly the ground-truth boxes fit the visible object")
        save_fig(fig, out / "box_tightness.png")

        tiles = []
        for cls in classes:
            for _, r in v[v.cls == cls].head(2).iterrows():
                row = df.loc[r.i]
                tiles.append(tile(row.img_path, row.mask_path, (row.a, row.b, row.c, row.d), 256, cls))
        if tiles:
            grid(tiles, 5, header="green = (x_min, y_min, x_max, y_max)    orange = (y_min, x_min, y_max, x_max)"
                                  "    -> the right one hugs the coloured object").save(out / "bbox_order_check.jpg", quality=90)

    tiles = []
    for cls in classes:
        ids = list(df.index[(df.cls == cls) & (df.split == "train") & df.img_path.notna()])
        for i in rng.sample(ids, min(6, len(ids))):
            tiles.append(tile(df.at[i, "img_path"], None, None, 170, cls))
    if tiles:
        grid(tiles, 6).save(out / "samples_grid.jpg", quality=90)

    # ---- 6. summary -------------------------------------------------------------------------
    L = [f"# SPARK 2024 - data check and EDA", "",
         f"Data: `{data}`  ",
         f"Files on disk: {n_img} images, {n_mask} masks | image size: {W} x {H} "
         f"(sizes seen in 60 random images: {dict(sizes)})", "",
         "## 1. Is the download complete?", "",
         md_table(["split", "CSV rows", "missing images", "ambiguous images", "missing masks", "ambiguous masks",
                   "unparsable boxes"], comp_rows), "",
         f"- Boxes with max <= min: {inverted} | boxes outside the image: {out_of_range} | duplicate rows: {dup}",
         f"- Same (class, image) in both train and val: {overlap}",
         f"- Unreadable files among decoded samples: {errors}", "",
         "## 2. Class balance", "",
         md_table(["class"] + list(counts.columns), [[c] + list(counts.loc[c]) for c in counts.index]), "",
         "## 3. Bounding-box order", "",
         f"**Verdict: {order['verdict']}**", ""]
    if "n" in order:
        L += [f"- Mean IoU between CSV box and the mask's extent: read as x-first = {order['mean_iou_x_first']:.3f}, "
              f"read as row-first = {order['mean_iou_row_first']:.3f} (n = {order['n']}; x-first fits better in "
              f"{pct(order['share_x_first_better'])} of images)",
              "- Confirm by eye in `bbox_order_check.jpg`: the correct box hugs the coloured object.", "",
              "## 4. How the boxes were drawn (label convention)", "",
              "Padding = how far the CSV box extends beyond the visible object (mask extent), per side "
              "left / top / right / bottom; + means larger than the object. x8 / x16 = share of boxes whose four "
              "coordinates are all multiples of 8 / 16 (about 0.02% / 0.0015% by chance).", "",
              md_table(["class", "n", "mean IoU box vs mask", "median padding L/T/R/B (px)", "median padding % of size",
                        "all coords x8", "all coords x16"], conv_rows), ""]
    L += ["## 5. Mask encoding", "",
          md_table(["most frequent colours (32-level bins)", "share of mask pixels"], top_colours), ""]
    if len(px):
        L += [f"- Ambiguous pixels (far from pure black, red and blue): {pct(px.ambiguous.mean())} on average",
              f"- Pixel share per image: body {pct(px.body.mean())}, solar panel {pct(px.panel.mean())}, "
              f"background {pct(px.bg.mean())}",
              f"- Images with no solar-panel pixels: {pct((px.panel < 1e-4).mean())}",
              f"- Mask size differs from image size: {int(((px.mask_w != px.img_w) | (px.mask_h != px.img_h)).sum())} "
              f"of {len(px)}", ""]
    L += ["## 6. Object size, truncation, lighting", ""]
    if len(bx):
        L += [f"- Box size (sqrt of area, original px): median {bx.side.median():.0f}, "
              f"10th pct {bx.side.quantile(0.1):.0f}, 90th pct {bx.side.quantile(0.9):.0f}",
              f"- Objects smaller than 32 px after resizing to 640: {pct(small[640])} | to 1024: {pct(small[1024])}",
              f"- Boxes touching the image border (truncated objects): {pct(float(touch.mean()))}"]
    if len(px):
        L += [f"- Median brightness {px.brightness.median():.0f}/255 | background >90% space: "
              f"{pct((px.space_bg > 0.9).mean())} | <50% space (Earth fills much of the view): "
              f"{pct((px.space_bg < 0.5).mean())}"]

    notes = []
    if order.get("n"):
        notes.append(f"Write every converter for **{order['verdict']}**." if "UNCLEAR" not in order["verdict"]
                     else "Box order is unclear from the numbers: decide it from bbox_order_check.jpg before writing converters.")
    grid8 = [c for c in classes if c in snap.index and snap.loc[c, "x8"] > 0.9]
    if grid8:
        notes.append(f"Boxes for {', '.join(grid8)} sit on an 8-px grid: their ground truth can be up to ~8 px loose. "
                     "Snapping predicted boxes the same way is a cheap experiment for strict IoU thresholds (test on val).")
    if len(conv) and conv.rel.median() > 0.005:
        notes.append(f"Ground-truth boxes are larger than the visible object (median padding {100 * conv.rel.median():.1f}% "
                     "of object size). A perfectly tight box would lose IoU, so check padding on val.")
    if small[640] > 0.05:
        notes.append(f"{pct(small[640])} of objects shrink below 32 px at 640 input: compare 640 vs 1024 training "
                     "(or crops) as one of your first ablations.")
    if len(px) and px.ambiguous.mean() > 0.001:
        notes.append("JPEG masks contain in-between colours: decode them by nearest colour (black / red / blue), "
                     "never by testing for exact (255, 0, 0) values, and resize masks with nearest-neighbour only.")
    if len(px) and (px.panel < 1e-4).mean() > 0.02:
        notes.append("Some images have no solar-panel pixels at all: check on the Codabench page how mIoU treats a class "
                     "that is absent from both prediction and ground truth.")
    if inverted or out_of_range or overlap or any(r[2] or r[3] for r in comp_rows):
        notes.append("There are integrity problems above: fix the download before training.")
    L += ["", "## What this means for the next steps", ""] + [f"- {n}" for n in notes]
    L += ["", f"_Generated by eda.py in {time.time() - t0:.0f} s; figures: class_counts.png, box_sizes.png, "
              "mask_shares.png, lighting.png, box_tightness.png, bbox_order_check.jpg, samples_grid.jpg._"]
    text = "\n".join(L) + "\n"
    (out / "summary.md").write_text(text)

    stats = {"data": str(data), "files": {"images": n_img, "masks": n_mask}, "image_size": [W, H],
             "csv": csv_info, "completeness": comp_rows, "inverted_boxes": inverted, "out_of_range": out_of_range,
             "duplicates": dup, "train_val_overlap": overlap, "class_counts": counts.to_dict(),
             "bbox_order": order, "small_object_share": small, "touching_border": float(touch.mean()) if len(bx) else None,
             "grid_snap_share": snap.to_dict(), "top_mask_colours": top_colours,
             "pixel": {k: float(px[k].mean()) for k in ("ambiguous", "body", "panel", "bg", "brightness", "space_bg") if k in px}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    say("\n" + text)
    say(f"Outputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
