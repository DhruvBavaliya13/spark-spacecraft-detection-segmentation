#!/usr/bin/env python3
"""
make_submission.py  -  build and check the Codabench submission for the SPARK project (CVIA'26)

Codabench format (competition page, Nov 2026)
  submission.zip              the files themselves at the top of the zip, never a zipped folder
    detection.csv             task 1, exact name. Header filename,class,bbox ; one row per detection test image:
                                test_00000_img.jpg,VenusExpress,"(100, 200, 300, 400)"
                              class = official name, case-sensitive ; bbox = (x_min, y_min, x_max, y_max)
    test_00000_layer.npz      task 2, one per segmentation test image (test_00000_img.jpg), made from
    ...                       mask images by the course's submission.py
  Limits: 4 submissions per day, 200 in total.

Commands
  find-test  print the image folder of a test set; unzips the course zip next to it the first time
               python make_submission.py find-test --kind detection [--path <folder or .zip>]
  count      number of images in a folder (same rules as predict_det.py / predict_seg.py)
  export     predict_det.py output -> detection.csv ; predict_seg.py masks -> <id>_layer.png
             -> the course's submission.py -> <id>_layer.npz ; then submission.zip and all checks
               python make_submission.py export --det-preds preds_test_det.csv --det-images <folder> \
                   --seg-masks <masks folder> --seg-images <folder> --converter submission.py --out <folder>
  check      re-check any submission.zip, e.g. on your Mac right before uploading (needs only numpy)
               python make_submission.py check submission.zip [--det-images <folder>] [--seg-images <folder>]

Detection export = the best validation setting for one box per image: the highest-scoring box, in original
pixels, x-first, rounded to the nearest multiple of 8 for the 8 classes whose labels sit on an 8-px grid
(all but Cheops and LisaPathfinder; same rule as eval_det.py --snap nearest), then whole pixels.

Segmentation: every .npz written by the converter is decoded again and compared pixel by pixel with the
mask it came from. If the converter expects another encoding (colour vs 0/1/2 index), the check fails
before you spend a submission.
"""
import argparse
import csv
import getpass
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:                                    # the kit's shared definitions, when run inside ~/spark-kit
    from spark_data import CLASSES, GRID8_CLASSES, IMG_EXT
except Exception:                       # standalone use, e.g. `check` on a laptop
    CLASSES = ["VenusExpress", "Cheops", "LisaPathfinder", "ObservationSat1", "Proba2",
               "Proba3", "Proba3ocs", "Smart1", "Soho", "XMM Newton"]
    GRID8_CLASSES = [c for c in CLASSES if c not in ("Cheops", "LisaPathfinder")]
    IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

CSV_HEADER = ["filename", "class", "bbox"]
VAL_REFERENCE = ("validation reference (20,000 images): detection, one box per image, 8-px snapping: "
                 "mAP50-95 0.966, top-1 IoU 0.971, class accuracy 99.98%; segmentation mIoU 0.945 pooled "
                 "over pixels, 0.863 per image. Codabench may define its metrics differently.")
LABEL_NAMES = ("background", "body", "panel")


def log(msg=""):
    print(msg, file=sys.stderr, flush=True)        # stdout stays clean for find-test / count


# ------------------------------------------------------------------------------------------ helpers
def is_image(p):
    return p.suffix.lower() in IMG_EXT and not p.name.startswith("._")


def list_images(folder):
    """Same selection as predict_det.py / predict_seg.py: recursive, image extensions, no '._' files."""
    return sorted((p for p in Path(folder).rglob("*") if p.is_file() and is_image(p)), key=lambda p: p.name)


def base_id(name):
    """test_00000_img.jpg / test_00000_layer.png / test_00000_layer.png.npz -> test_00000"""
    stem = Path(name).name
    while Path(stem).suffix.lower() in {".npz", ".npy", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        stem = Path(stem).stem
    for suf in ("_img", "_layer", "_mask"):
        if stem.endswith(suf):
            return stem[: -len(suf)]
    return stem


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:                   # reads the header only
        return im.size                             # (W, H)


def sizes_of(paths, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return dict(zip((p.name for p in paths), ex.map(image_size, paths)))


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def clean_dir(d, pattern="*"):
    d.mkdir(parents=True, exist_ok=True)
    for p in d.glob(pattern):
        if p.is_file() or p.is_symlink():
            p.unlink()
        else:
            shutil.rmtree(p)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_colour(rgb_like, order):
    """3-channel colour mask -> 0 background / 1 body (red) / 2 panel (blue), by nearest colour.
    Same rule as spark_data.decode_mask_bgr. order = 'rgb' or 'bgr' (channel 0 = red or blue)."""
    a = rgb_like[..., :3]
    r, b = (a[..., 0], a[..., 2]) if order == "rgb" else (a[..., 2], a[..., 0])
    r, b = r.astype(np.int16), b.astype(np.int16)
    lab = np.zeros(a.shape[:2], np.uint8)
    fg = np.maximum(r, b) > 127
    lab[fg & (r >= b)] = 1
    lab[fg & (r < b)] = 2
    return lab


def read_label_png(path):
    """Our mask -> labels. Colour PNG (black/red/blue, written by cv2 as BGR) or single-channel 0/1/2."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"cannot read {path}")
    if img.ndim == 2:
        return img.astype(np.uint8)
    return decode_colour(img, "bgr")


def npz_array(source):
    """Load the mask array from an .npz path or bytes. Returns (array, keys)."""
    with np.load(source if not isinstance(source, bytes) else io.BytesIO(source), allow_pickle=False) as z:
        keys = list(z.files)
        if not keys:
            raise ValueError("empty .npz")
        return z[keys[0]], keys


def interpret(a, ours=None):
    """How a converted mask is stored -> (kind, labels or None).
    With `ours`, a colour array is read as RGB or BGR, whichever matches our mask better."""
    a = np.asarray(a)
    if a.dtype == bool:
        a = a.astype(np.uint8)
    if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
        a = np.moveaxis(a, 0, -1)                  # channels-first -> channels-last
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.dtype.kind == "f":
        a = np.rint(a * 255 if a.max() <= 1.0 and a.ndim == 3 else a).astype(np.int64)
    if a.ndim == 3 and a.shape[-1] in (3, 4) and a.max() <= 1:
        a = a.astype(np.int64) * 255               # boolean channels, as the course's submission.py writes them
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        lab_rgb, lab_bgr = decode_colour(a, "rgb"), decode_colour(a, "bgr")
        if ours is not None and (lab_bgr == ours).sum() > (lab_rgb == ours).sum():
            return "colour, BGR channel order", lab_bgr
        return "colour, RGB channel order", lab_rgb
    if a.ndim == 2:
        u = set(np.unique(a).tolist())
        if u <= {0, 1, 2}:
            return "single channel, values 0/1/2", a.astype(np.uint8)
        if u <= {0, 255}:
            return "single channel, binary 0/255", (a > 0).astype(np.uint8)
        return f"single channel, values {sorted(u)[:8]}", None
    return f"array of shape {a.shape}", None


# ---------------------------------------------------------------------------------------- find-test
KIND_WORDS = {"detection": ("detect",), "segmentation": ("segment",)}   # course zips: spark-2024-<kind>-test.zip
SKIP_DIRS = {"runs", "submissions", "spark640", "zeroshot"}             # our own outputs, never test sets


def zip_image_count(zp):
    with zipfile.ZipFile(zp) as zf:
        return sum(1 for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n
                   and is_image(Path(n)))


def extract(zp):
    target = zp.with_suffix("")
    marker = target / ".extracted_from_zip"
    n_zip = zip_image_count(zp)
    if target.is_dir() and (marker.exists() or len(list_images(target)) == n_zip):
        return target
    log(f"   unzipping {zp.name} ({n_zip} images) -> {target}")
    with zipfile.ZipFile(zp) as zf:
        for info in zf.infolist():
            p = Path(info.filename)
            if info.is_dir() or "__MACOSX" in p.parts or p.name.startswith("._"):
                continue
            zf.extract(info, target)
    marker.write_text(f"{zp}\n")
    return target


def find_test(kind, path=None):
    if path:
        p = Path(path).expanduser()
        if p.is_dir():
            return p
        if p.suffix.lower() == ".zip" and p.is_file():
            return extract(p)
        raise SystemExit(f"!! {p} is neither a folder nor a .zip")
    scratch = Path(os.environ.get("SCRATCH", Path.home()))
    roots = [scratch / "CV" / "Dataset", scratch / "CV", scratch / "spark2024", scratch / "spark2024" / "data",
             scratch, Path.home()]
    words = KIND_WORDS[kind]
    dirs, zips, seen = [], [], set()
    def children(d):
        try:
            return sorted(d.iterdir()) if d.is_dir() and not d.is_symlink() else []
        except OSError:
            return []

    for root in roots:
        for lvl1 in children(root):
            if lvl1.name in SKIP_DIRS:
                continue
            for p in [lvl1] + children(lvl1):
                n = p.name.lower()
                if p in seen or "test" not in n or not any(w in n for w in words):
                    continue
                seen.add(p)
                if p.is_dir():
                    dirs.append(p)
                elif n.endswith(".zip"):
                    zips.append(p)
    dirs = [d for d in dirs if not any(d != o and o in d.parents for o in dirs)]    # keep the outermost
    with_images = [d for d in dirs if any(True for _ in list_images(d))]
    if len(with_images) == 1:
        return with_images[0]
    if len(with_images) > 1:
        raise SystemExit(f"!! Several {kind} test folders found, set the path explicitly:\n   "
                         + "\n   ".join(map(str, with_images)))
    if len(zips) == 1:
        return extract(zips[0])
    raise SystemExit(f"!! No {kind} test set found under {', '.join(str(r) for r in roots[:3])}.\n"
                     f"   Pass it explicitly (folder or the course .zip), e.g. "
                     f"{'DET' if kind == 'detection' else 'SEG'}_TEST=/path/to/spark-2024-{kind}-test.zip"
                     + ("" if not zips else "\n   Candidates: " + ", ".join(map(str, zips))))


# --------------------------------------------------------------------------------------- detection
def snap_nearest(b, W, H):
    """eval_det.py --snap nearest for one box: nearest multiple of 8, clipped; unchanged if it would collapse."""
    s = np.round(np.asarray(b, float) / 8) * 8
    s[[0, 2]] = np.clip(s[[0, 2]], 0, W)
    s[[1, 3]] = np.clip(s[[1, 3]], 0, H)
    if s[2] <= s[0] or s[3] <= s[1]:
        return np.asarray(b, float), False
    return s, True


def whole_pixels(b, W, H):
    x0, y0, x1, y1 = (int(v) for v in np.rint(b))
    x0, x1 = min(max(x0, 0), W), min(max(x1, 0), W)
    y0, y1 = min(max(y0, 0), H), min(max(y1, 0), H)
    if x1 <= x0:
        x0 = min(x0, W - 1); x1 = x0 + 1
    if y1 <= y0:
        y0 = min(y0, H - 1); y1 = y0 + 1
    return x0, y0, x1, y1


def build_detection_csv(preds_csv, det_images, out_csv, workers):
    import pandas as pd
    imgs = list_images(det_images)
    if not imgs:
        raise SystemExit(f"!! No images in {det_images}")
    dup = [n for n, c in Counter(p.name for p in imgs).items() if c > 1]
    if dup:
        raise SystemExit(f"!! Duplicate file names in the detection test set, e.g. {dup[:3]}")
    log(f"   reading the size of {len(imgs)} detection test images")
    sizes = sizes_of(imgs, workers)

    pr = pd.read_csv(preds_csv)
    need = {"cls", "score", "x0", "y0", "x1", "y1"}
    if not need <= set(pr.columns) or not ({"img_path", "image"} & set(pr.columns)):
        raise SystemExit(f"!! {preds_csv} lacks columns: has {list(pr.columns)}, needs img_path/image + {sorted(need)}")
    pr["filename"] = [Path(p).name for p in (pr.img_path if "img_path" in pr.columns else pr.image)]
    bad = sorted(set(pr.cls) - set(CLASSES))
    if bad:
        raise SystemExit(f"!! Predicted class names not in the official list (case-sensitive): {bad}")
    top = pr.sort_values("score", ascending=False).drop_duplicates("filename").set_index("filename")
    extra = sorted(set(top.index) - set(sizes))
    if extra:
        log(f"   !! {len(extra)} predicted images are not in the test folder (ignored), e.g. {extra[:3]}")

    rows, n_snap, n_fallback = [], 0, []
    common = Counter(top.cls).most_common(1)[0][0] if len(top) else CLASSES[0]
    for name in sorted(sizes):
        W, H = sizes[name]
        if name in top.index:
            r = top.loc[name]
            cls, score, b = r.cls, float(r.score), r[["x0", "y0", "x1", "y1"]].to_numpy(float)
            if cls in GRID8_CLASSES:
                b, ok = snap_nearest(b, W, H)
                n_snap += ok
        else:                                      # never expected with conf 0.001; one row per image is required
            cls, score, b = common, 0.0, np.array([0, 0, W, H], float)
            n_fallback.append(name)
        x0, y0, x1, y1 = whole_pixels(b, W, H)
        rows.append((name, cls, f"({x0}, {y0}, {x1}, {y1})", score, ((x1 - x0) * (y1 - y0)) ** 0.5))

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(CSV_HEADER)
        w.writerows(r[:3] for r in rows)
    hist = Counter(r[1] for r in rows)
    side = np.median([r[4] for r in rows])
    log(f"   detection.csv: {len(rows)} rows | {n_snap} boxes snapped to the 8-px grid | median box side "
        f"{side:.0f} px (validation labels: ~299) | median top score {np.median([r[3] for r in rows]):.3f}")
    log("   predicted classes: " + ", ".join(f"{c} {hist.get(c, 0)}" for c in CLASSES))
    if n_fallback:
        log(f"   !! {len(n_fallback)} images had no prediction; they got a whole-image box of class {common}, "
            f"e.g. {n_fallback[:3]}")
    return {"rows": len(rows), "snapped": n_snap, "no_prediction": len(n_fallback),
            "class_histogram": dict(hist), "median_box_side_px": float(side)}, sizes


# ------------------------------------------------------------------------------------ segmentation
def stage_masks(seg_masks, seg_images, layer_dir, workers):
    imgs = list_images(seg_images)
    if not imgs:
        raise SystemExit(f"!! No images in {seg_images}")
    ids = {}
    for p in imgs:
        i = base_id(p.name)
        if i in ids:
            raise SystemExit(f"!! Two segmentation test images map to the same id {i}: {ids[i].name}, {p.name}")
        ids[i] = p
    masks = {}
    for p in Path(seg_masks).rglob("*"):
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg") and not p.name.startswith("._"):
            masks.setdefault(base_id(p.name), []).append(p)
    missing = sorted(set(ids) - set(masks))
    if missing:
        raise SystemExit(f"!! {len(missing)} of {len(ids)} segmentation test images have no mask in "
                         f"{seg_masks}, e.g. {missing[:3]}")
    twice = [i for i in ids if len(masks[i]) > 1]
    if twice:
        raise SystemExit(f"!! Several masks for the same image, e.g. {[str(p) for p in masks[twice[0]]]}")
    img_sizes = sizes_of(list(ids.values()), workers)
    clean_dir(layer_dir)
    mask_sizes = sizes_of([masks[i][0] for i in ids], workers)
    wrong = []
    for i, p in ids.items():
        m = masks[i][0]
        if mask_sizes[m.name] != img_sizes[p.name]:
            wrong.append((i, mask_sizes[m.name], img_sizes[p.name]))
        # the course's submission.py only lists files ending in .jpg, but opens them with PIL, which reads the
        # content: so our lossless PNG goes in under a .jpg name and no JPEG noise reaches its thresholding
        link_or_copy(m, layer_dir / f"{i}_layer.jpg")
    if wrong:
        raise SystemExit(f"!! {len(wrong)} masks differ in size from their image, e.g. {wrong[:3]} "
                         f"(predict_seg.py writes masks at the original size)")
    sizes = {i: img_sizes[p.name] for i, p in ids.items()}
    log(f"   {len(ids)} masks staged as <id>_layer.jpg (PNG content) in {layer_dir}")
    return sizes


def run_converter(converter, converter_cmd, layer_dir, npz_raw):
    clean_dir(npz_raw)
    if converter_cmd:
        cmd = converter_cmd.format(input=layer_dir, output=npz_raw)
        args, cwd = cmd, None
    else:
        conv = Path(converter).resolve()
        if not conv.is_file():
            raise SystemExit(f"!! Converter {conv} not found. Download submission.py from the Codabench "
                             f"competition (Files / starting kit) and copy it into {HERE}")
        args, cwd = [sys.executable, str(conv), "--input_dir", str(layer_dir), "--output_dir", str(npz_raw)], conv.parent
    log(f"   running the course converter: {args if isinstance(args, str) else ' '.join(args[1:])}")
    t = time.time()
    res = subprocess.run(args, cwd=cwd, shell=isinstance(args, str), capture_output=True, text=True)
    out = (res.stdout + res.stderr).strip().splitlines()
    for line in out[-8:]:
        log(f"   | {line[-200:]}")
    if res.returncode != 0:
        raise SystemExit(f"!! The converter failed (exit code {res.returncode}); its last lines are above.")
    log(f"   converter finished in {time.time() - t:.0f} s")


def collect_npz(npz_raw, sizes, sub_dir):
    found = {}
    for p in sorted(Path(npz_raw).rglob("*.npz")):
        found.setdefault(base_id(p.name), []).append(p)
    missing = sorted(set(sizes) - set(found))
    extra = sorted(set(found) - set(sizes))
    twice = [i for i in sizes if len(found.get(i, [])) > 1]
    renamed = sum(1 for i in sizes if i in found and found[i][0].name != f"{i}_layer.npz")
    if missing or twice:
        raise SystemExit(f"!! The converter output does not match the test images: {len(missing)} missing "
                         f"(e.g. {missing[:3]}), {len(twice)} ids with several .npz; output names seen: "
                         f"{[p.name for v in list(found.values())[:3] for p in v]}")
    clean_dir(sub_dir, "*.npz")
    for i in sizes:
        link_or_copy(found[i][0], sub_dir / f"{i}_layer.npz")
    if renamed:
        log(f"   renamed {renamed} converter outputs to the required <id>_layer.npz")
    if extra:
        log(f"   !! {len(extra)} extra .npz files from the converter were left out, e.g. {extra[:3]}")
    return {i: sub_dir / f"{i}_layer.npz" for i in sizes}


def round_trip(npz_files, layer_dir, sizes, workers):
    """Decode every .npz again and compare it with the mask it came from."""
    pngs = {base_id(p.name): p for p in layer_dir.iterdir()}

    def one(i):
        ours = read_label_png(pngs[i])
        cnt = np.bincount(ours.ravel(), minlength=3)[:3]
        conf = np.zeros((3, 3), np.int64)
        try:
            arr, keys = npz_array(str(npz_files[i]))
        except Exception as e:                     # noqa: BLE001
            return f"unreadable .npz ({type(e).__name__}: {e})", False, True, conf, ("-", "-", "-"), cnt
        kind, lab = interpret(arr, ours)
        W, H = sizes[i]
        shape_ok = arr.shape[:2] == (H, W) or (arr.ndim == 3 and arr.shape[1:] == (H, W))
        ok = lab is not None and lab.shape == ours.shape
        if ok:
            conf = np.bincount(ours.ravel().astype(np.int64) * 3 + np.minimum(lab.ravel(), 2),
                               minlength=9).reshape(3, 3)
        return kind, ok, shape_ok, conf, (len(keys), str(arr.dtype), tuple(arr.shape)), cnt

    kinds, undecoded, bad_shape, conf = Counter(), [], [], np.zeros((3, 3), np.int64)
    layout, panel_imgs, px = Counter(), 0, np.zeros(3, np.int64)
    with ThreadPoolExecutor(workers) as ex:      # results are small (counts), so 4,000 images fit in memory
        for i, (kind, ok, shape_ok, c, lay, cnt) in zip(npz_files, ex.map(one, list(npz_files))):
            kinds[kind] += 1
            layout[lay] += 1
            conf += c
            if not ok:
                undecoded.append(i)
            if not shape_ok:
                bad_shape.append(i)
            px += cnt
            panel_imgs += cnt[2] > 0

    n = len(npz_files)
    log(f"   stored as: " + "; ".join(f"{k} ({v})" for k, v in kinds.items())
        + " | arrays: " + "; ".join(f"{k[0]} key(s), {k[1]}, shape {k[2]} ({v})" for k, v in layout.most_common(3)))
    shares = px / max(px.sum(), 1)
    log(f"   your masks: body {100 * shares[1]:.1f}% / panel {100 * shares[2]:.1f}% of pixels, panel in "
        f"{100 * panel_imgs / n:.0f}% of images (training data: 3.5% / 1.1%, panel in ~80%)")
    off = int(conf.sum() - np.trace(conf))
    problems = []
    if undecoded:
        problems.append(f"{len(undecoded)} of {n} .npz files could not be read as masks "
                        f"(e.g. {undecoded[:2]}, stored as {kinds.most_common(1)[0][0]})")
    if bad_shape:
        problems.append(f"{len(bad_shape)} .npz arrays are not the image size, e.g. {bad_shape[:2]}")
    if off:
        rows = []
        for t in range(3):
            tot = conf[t].sum()
            if tot:
                rows.append(f"your {LABEL_NAMES[t]} -> " + ", ".join(
                    f"{LABEL_NAMES[d]} {100 * conf[t, d] / tot:.1f}%" for d in range(3) if conf[t, d]))
        problems.append(f"{off} pixels changed in the conversion: " + " | ".join(rows))
    return {"stored_as": dict(kinds), "pixels_changed": off, "undecodable": len(undecoded),
            "wrong_shape": len(bad_shape), "confusion": conf.tolist()}, problems


# ------------------------------------------------------------------------------------------- zip
def write_zip(sub_dir, zip_path):
    if zip_path.exists():
        zip_path.unlink()
    files = [sub_dir / "detection.csv"] + sorted(sub_dir.glob("*_layer.npz"))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            zf.write(f, arcname=f.name)            # top level of the zip, no folder
    return len(files)


def check_zip(zip_path, det_sizes=None, seg_sizes=None, sample=20):
    """Structure, detection.csv and .npz checks on a zip. Returns (problems, notes)."""
    problems, notes = [], []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        crc = zf.testzip()
        if crc:
            problems.append(f"corrupt member in the zip: {crc}")
        junk = [n for n in names if "__MACOSX" in n or Path(n).name.startswith(".")]
        nested = [n for n in names if "/" in n.rstrip("/") and n not in junk]
        dirs = [n for n in names if n.endswith("/")]
        if junk:
            problems.append(f"{len(junk)} macOS/hidden files in the zip, e.g. {junk[:2]}")
        if nested or dirs:
            problems.append(f"files sit inside a folder in the zip (e.g. {(nested or dirs)[:2]}): "
                            "zip the files themselves, not the folder")
        top = [n for n in names if "/" not in n]
        csvs = [n for n in top if n == "detection.csv"]
        npzs = [n for n in top if n.endswith(".npz")]
        other = [n for n in top if n not in csvs and n not in npzs and n not in junk]
        if other:
            notes.append(f"other files in the zip (ignored by the scorer?): {other[:5]}")
        if not csvs:
            near = [n for n in names if n.lower().endswith("detection.csv")]
            problems.append("no detection.csv at the top of the zip" + (f" (found {near[:2]})" if near else ""))
        else:
            text = zf.read("detection.csv").decode("utf-8-sig")
            rows = list(csv.reader(io.StringIO(text)))
            if not rows or rows[0] != CSV_HEADER:
                problems.append(f"detection.csv header is {rows[0] if rows else 'missing'}, needs {CSV_HEADER}")
            body = rows[1:]
            fnames = [r[0] for r in body if r]
            bad_cls = sorted({r[1] for r in body if len(r) > 1 and r[1] not in CLASSES})
            if bad_cls:
                problems.append(f"class names not in the official list (case-sensitive): {bad_cls[:5]}")
            bad_box = []
            for r in body:
                m = re.fullmatch(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
                                 r"\s*(-?\d+(?:\.\d+)?)\s*\)", r[2] if len(r) > 2 else "")
                if len(r) != 3 or not m:
                    bad_box.append(r)
                    continue
                x0, y0, x1, y1 = map(float, m.groups())
                W, H = det_sizes.get(r[0], (1e9, 1e9)) if det_sizes else (1e9, 1e9)
                if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
                    bad_box.append(r)
            if bad_box:
                problems.append(f"{len(bad_box)} rows with a malformed or out-of-image bbox, e.g. {bad_box[:2]}")
            dup = [n for n, c in Counter(fnames).items() if c > 1]
            if dup:
                problems.append(f"{len(dup)} file names appear more than once in detection.csv, e.g. {dup[:3]}")
            notes.append(f"detection.csv: {len(body)} rows, {len(set(fnames))} images")
            if det_sizes is not None:
                miss, extra = sorted(set(det_sizes) - set(fnames)), sorted(set(fnames) - set(det_sizes))
                if miss or extra:
                    problems.append(diff_msg("detection.csv vs the detection test folder", miss, extra))
        ids = [base_id(n) for n in npzs]
        wrong_names = [n for n in npzs if not n.endswith("_layer.npz")]
        if wrong_names:
            problems.append(f"{len(wrong_names)} .npz names do not end in _layer.npz, e.g. {wrong_names[:3]}")
        notes.append(f"{len(npzs)} .npz masks")
        if not npzs:
            problems.append("no .npz masks in the zip")
        if seg_sizes is not None:
            miss, extra = sorted(set(seg_sizes) - set(ids)), sorted(set(ids) - set(seg_sizes))
            if miss or extra:
                problems.append(diff_msg(".npz masks vs the segmentation test folder", miss, extra))
        kinds = Counter()
        for n in npzs[:: max(1, len(npzs) // sample)][:sample]:
            try:
                arr, keys = npz_array(zf.read(n))
                kind, lab = interpret(arr)
                kinds[f"{kind}, shape {tuple(arr.shape)}"] += 1
                if seg_sizes is not None and base_id(n) in seg_sizes:
                    W, H = seg_sizes[base_id(n)]
                    if arr.shape[:2] != (H, W) and not (arr.ndim == 3 and arr.shape[1:] == (H, W)):
                        problems.append(f"{n}: array shape {arr.shape}, image is {W}x{H}")
            except Exception as e:                 # noqa: BLE001
                problems.append(f"{n} cannot be loaded: {e}")
        if kinds:
            notes.append("sampled .npz: " + "; ".join(f"{k} ({v})" for k, v in kinds.items()))
    notes.append(f"zip size {zip_path.stat().st_size / 2 ** 20:.1f} MB")
    return problems, notes


def diff_msg(what, miss, extra):
    parts = ([f"{len(miss)} missing (e.g. {miss[:3]})"] if miss else []) + \
            ([f"{len(extra)} not in the test set (e.g. {extra[:3]})"] if extra else [])
    return f"{what}: " + ", ".join(parts)


def report(problems, notes, zip_path):
    for n in notes:
        log(f"   {n}")
    if problems:
        log("\n== CHECK FAILED - do not upload this zip yet:")
        for p in problems:
            log(f"   x {p}")
        return False
    log(f"\n== CHECK PASSED: {zip_path}")
    return True


# ------------------------------------------------------------------------------------------- main
def cmd_export(a):
    t0 = time.time()
    out = Path(a.out).resolve()
    sub_dir, work = out / "submission", out / "work"
    sub_dir.mkdir(parents=True, exist_ok=True)
    workers = a.workers

    log("== 1/4 detection.csv")
    det_info, det_sizes = build_detection_csv(a.det_preds, a.det_images, sub_dir / "detection.csv", workers)

    log("== 2/4 masks -> <id>_layer.npz with the course's submission.py")
    seg_sizes = stage_masks(a.seg_masks, a.seg_images, work / "layer_png", workers)
    run_converter(a.converter, a.converter_cmd, work / "layer_png", work / "npz_raw")
    npz_files = collect_npz(work / "npz_raw", seg_sizes, sub_dir)

    log("== 3/4 decoding every .npz again and comparing it with your masks")
    seg_info, seg_problems = round_trip(npz_files, work / "layer_png", seg_sizes, workers)
    if seg_problems:
        import cv2
        first = next((work / "layer_png").iterdir())
        fmt = "colour" if cv2.imread(str(first), cv2.IMREAD_UNCHANGED).ndim == 3 else "index"
        conf = np.array(seg_info["confusion"])
        if conf[2].sum() and conf[2, 2] == 0 and conf[2, 1] == conf[2].sum():
            seg_problems.append("the converter keeps only spacecraft vs background, so body and panel merge. "
                                "Send submission.py to Claude before uploading")
        else:
            other = "index" if fmt == "colour" else "colour"
            seg_problems.append(f"the converter seems to expect {other} masks, not {fmt}: rerun the job with "
                                f"MASK_FORMAT={other}. Still failing: send submission.py to Claude")

    log("== 4/4 submission.zip")
    zip_path = out / "submission.zip"
    n_files = write_zip(sub_dir, zip_path)
    problems, notes = check_zip(zip_path, det_sizes, seg_sizes)
    problems = seg_problems + problems
    ok = report(problems, notes, zip_path)
    failed_zip = out / "submission_FAILED_CHECK.zip"
    failed_zip.unlink(missing_ok=True)
    if not ok:                                     # so a failed zip can't be downloaded and uploaded by mistake
        zip_path.rename(failed_zip)
        zip_path = failed_zip
        log(f"   the zip was renamed to {failed_zip.name}")

    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "zip": str(zip_path), "zip_md5": md5(zip_path),
        "zip_files": n_files, "passed": ok, "problems": problems,
        "inputs": {k: str(Path(v).resolve()) if v else None for k, v in
                   {"det_preds": a.det_preds, "det_images": a.det_images, "seg_masks": a.seg_masks,
                    "seg_images": a.seg_images, "converter": a.converter}.items()},
        "models": {"det_weights": os.environ.get("DET_WEIGHTS"), "seg_ckpt": os.environ.get("SEG_CKPT"),
                   "seg_extra": os.environ.get("SEG_EXTRA"), "mask_format": os.environ.get("MASK_FORMAT")},
        "detection": det_info, "segmentation": seg_info, "validation_reference": VAL_REFERENCE,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logf = out.parent / "submissions_log.csv"
    new = not logf.exists()
    with open(logf, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["created", "name", "passed", "zip_md5", "det_weights", "seg_ckpt", "seg_extra",
                        "codabench_score (fill in)"])
        w.writerow([manifest["created"], out.name, ok, manifest["zip_md5"], manifest["models"]["det_weights"],
                    manifest["models"]["seg_ckpt"], manifest["models"]["seg_extra"], ""])
    log(f"   manifest: {out / 'manifest.json'} | log of all submissions: {logf}")
    log(f"   {VAL_REFERENCE}")
    if ok:
        host = os.environ.get("SUBMIT_HOST", "access-iris.uni.lu")
        log("\nNext, on your Mac:")
        log(f'   rsync -avP -e "ssh -p 8022" {getpass.getuser()}@{host}:{zip_path} ~/Downloads/')
        log("   then Codabench > the competition > My Submissions > upload submission.zip "
            "(4 per day, 200 in total)")
    log(f"== done in {time.time() - t0:.0f} s")
    return 0 if ok else 2


def cmd_check(a):
    zp = Path(a.zip)
    det_sizes = sizes_of(list_images(a.det_images), a.workers) if a.det_images else None
    seg_sizes = ({base_id(k): v for k, v in sizes_of(list_images(a.seg_images), a.workers).items()}
                 if a.seg_images else None)
    problems, notes = check_zip(zp, det_sizes, seg_sizes, sample=a.sample)
    if det_sizes is None or seg_sizes is None:
        notes.append("without --det-images / --seg-images the file lists are not compared with the test sets")
    return 0 if report(problems, notes, zp) else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("find-test", help="print the image folder of a test set (unzips if needed)")
    f.add_argument("--kind", required=True, choices=["detection", "segmentation"])
    f.add_argument("--path", help="test folder or the course .zip; default: search $SCRATCH/CV/Dataset etc.")
    c = sp.add_parser("count", help="number of images in a folder")
    c.add_argument("--folder", required=True)
    e = sp.add_parser("export", help="detection.csv + npz masks -> submission.zip, with all checks")
    e.add_argument("--det-preds", required=True, help="predict_det.py output on the detection test set")
    e.add_argument("--det-images", required=True)
    e.add_argument("--seg-masks", required=True, help="predict_seg.py output folder on the segmentation test set")
    e.add_argument("--seg-images", required=True)
    e.add_argument("--converter", default=str(HERE / "submission.py"), help="the course's submission.py")
    e.add_argument("--converter-cmd", help='custom command, e.g. "python submission.py --input_dir {input} '
                                           '--output_dir {output}"')
    e.add_argument("--out", required=True)
    e.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    k = sp.add_parser("check", help="check a submission.zip")
    k.add_argument("zip")
    k.add_argument("--det-images")
    k.add_argument("--seg-images")
    k.add_argument("--sample", type=int, default=20, help=".npz files loaded from the zip (default 20)")
    k.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    if a.cmd == "find-test":
        d = find_test(a.kind, a.path)
        log(f"   {a.kind} test set: {d} ({len(list_images(d))} images)")
        print(d)
        return 0
    if a.cmd == "count":
        print(len(list_images(a.folder)))
        return 0
    if a.cmd == "export":
        return cmd_export(a)
    return cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
