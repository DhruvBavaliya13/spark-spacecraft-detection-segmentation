"""
spark_data.py  -  shared helpers for the SPARK 2024 project scripts (imported, not run)

Facts established by eda.py on the real data (Nov 2026):
  * Boxes in train.csv / val.csv are x-first: (x_min, y_min, x_max, y_max), in original pixels.
    Images are 1024 x 1024.
  * Masks are JPEGs: black = background, red = body, blue = solar panel. JPEG blurs the edges,
    so masks are decoded by nearest colour, never by exact (255, 0, 0) matches.
  * Ground-truth boxes follow different conventions per class: in GRID8_CLASSES 97-99.7% of boxes
    have all four coordinates on multiples of 8 (~4 px padding per side); Cheops boxes are
    off-grid with ~8 px padding; LisaPathfinder boxes are tight to the visible object.
"""
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

# Official class indices (course slides and dataset card)
CLASSES = ["VenusExpress", "Cheops", "LisaPathfinder", "ObservationSat1", "Proba2",
           "Proba3", "Proba3ocs", "Smart1", "Soho", "XMM Newton"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
GRID8_CLASSES = {"VenusExpress", "ObservationSat1", "Proba2", "Proba3", "Proba3ocs",
                 "Smart1", "Soho", "XMM Newton"}
SEG_NAMES = ("background", "body", "panel")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


_CANON = {norm(c): c for c in CLASSES}


def canon_class(name):
    """Any spelling ('XMM Newton', 'xmm_newton') -> the official class name."""
    return _CANON.get(norm(name), str(name).strip())


def safe_dir(name):
    """Class name -> folder name without spaces ('XMM Newton' -> 'XMM_Newton')."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


# ------------------------------------------------------------------------------- locating files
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


def locate(data):
    root = Path(data).expanduser().resolve()
    return root, {
        "train_csv": find_one(root, ["train.csv"], False),
        "val_csv": find_one(root, ["val.csv", "valid.csv", "validation.csv"], False),
        "images": find_one(root, ["images", "image", "imgs"], True),
        "masks": find_one(root, ["mask", "masks"], True),
    }


def index_files(root):
    """File name -> every full path with that name (names repeat across class folders)."""
    idx = defaultdict(list)
    for dirpath, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT and not f.startswith("._"):
                idx[f].append(os.path.join(dirpath, f))
    return idx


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


# ------------------------------------------------------------------------------------- CSV files
def parse_box(s):
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(s))
    return [float(v) for v in nums] if len(nums) == 4 else [np.nan] * 4


def read_split_csv(path, split):
    raw = pd.read_csv(path)
    cols = {str(c).lower().strip(): c for c in raw.columns}

    def col(*keys, avoid=()):
        for lc, c in cols.items():
            if any(k in lc for k in keys) and not any(a in lc for a in avoid):
                return c
        return None

    c_img, c_mask = col("image", "img", "file", avoid=("mask", "layer")), col("mask", "layer")
    c_cls, c_box = col("class", "label", "category"), col("box")
    if not (c_img and c_cls and c_box):
        raise SystemExit(f"{path}: cannot find image / class / bbox columns in {list(raw.columns)}")
    b = np.array([parse_box(s) for s in raw[c_box]], dtype=float).reshape(-1, 4)
    return pd.DataFrame({
        "split": split,
        "image": raw[c_img].map(lambda value: str(value).strip()),
        "mask": raw[c_mask].map(lambda value: str(value).strip()) if c_mask is not None else "",
        "cls": raw[c_cls].map(canon_class),
        "x0": b[:, 0], "y0": b[:, 1], "x1": b[:, 2], "y1": b[:, 3],
    })


def load_dataset(data, splits=("train", "val")):
    """train.csv + val.csv -> one DataFrame with resolved image and mask paths and x-first boxes."""
    root, f = locate(data)
    if f["images"] is None:
        raise SystemExit(f"No images/ folder found below {root}")
    frames = []
    for split in splits:
        p = f[f"{split}_csv"]
        if p is None:
            raise SystemExit(f"No {split}.csv found below {root}")
        frames.append(read_split_csv(p, split))
    df = pd.concat(frames, ignore_index=True)
    unknown = sorted(set(df.cls) - set(CLASSES))
    if unknown:
        raise SystemExit(f"Unknown class names in the CSV files: {unknown}")
    if df[["x0", "y0", "x1", "y1"]].isna().any(axis=1).any():
        raise SystemExit("Some bounding boxes could not be parsed; run eda.py to see which.")
    df["cls_id"] = df.cls.map(CLASS_ID).astype(int)
    img_idx = index_files(f["images"])
    df["img_path"] = [resolve(img_idx, n, c, s) for n, c, s in zip(df.image, df.cls, df.split)]
    if f["masks"] is not None:
        mask_idx = index_files(f["masks"])
        df["mask_path"] = [resolve(mask_idx, n, c, s) for n, c, s in zip(df["mask"], df.cls, df.split)]
    else:
        df["mask_path"] = None
    bad = df.img_path.isna() | df.mask_path.isna()
    if bad.any():
        raise SystemExit(f"{int(bad.sum())} CSV rows have no matching image or mask file, e.g.:\n"
                         f"{df.loc[bad, ['split', 'cls', 'image', 'mask']].head().to_string()}")
    return df


# --------------------------------------------------------------------------------- images, masks
def read_bgr(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return img


def decode_mask_bgr(bgr):
    """BGR mask -> uint8 labels 0 background / 1 body / 2 panel, by nearest colour among black, red, blue.
    Same result as the argmin over colour distances in eda.py: green never changes the winner,
    red wins when R > 127 and R >= B, blue wins when B > 127 and B > R."""
    b, r = bgr[..., 0], bgr[..., 2]
    lab = np.zeros(bgr.shape[:2], np.uint8)
    fg = np.maximum(r, b) > 127
    lab[fg & (r >= b)] = 1
    lab[fg & (r < b)] = 2
    return lab


def read_mask(path):
    """Original JPEG mask -> labels. (Prepared PNG masks: cv2.imread(path, cv2.IMREAD_GRAYSCALE).)"""
    return decode_mask_bgr(read_bgr(path))


def mask_extent(lab):
    """Tight box around all body + panel pixels, (x0, y0, x1, y1) with exclusive max like the CSV boxes."""
    fg = lab > 0
    if not fg.any():
        return None
    ys, xs = np.flatnonzero(fg.any(1)), np.flatnonzero(fg.any(0))
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def resize_long(img, size, interp=cv2.INTER_AREA):
    """Resize so the long side equals size (keeps aspect ratio). INTER_AREA for images,
    INTER_NEAREST for label masks."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    if abs(s - 1) < 1e-9:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def box_iou(a, b):
    """IoU of boxes in (x0, y0, x1, y1) form; a and b are (N, 4) arrays (row-wise pairs)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
