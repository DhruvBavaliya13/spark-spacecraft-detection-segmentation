"""
zs_common.py  -  shared helpers for the zero-shot baseline scripts (zs_*.py)

Conventions are the same as in the rest of the kit (see README.md):
  * images and boxes in original pixels, boxes x-first (x_min, y_min, x_max, y_max)
  * official class names / ids from spark_data.py
  * segmentation labels 0 background, 1 body, 2 solar panel; masks saved as single-channel PNG
    in <out>/<class folder>/<image stem>.png, exactly like predict_seg.py --format index
"""
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Default checkpoints. fetch_zeroshot_weights.py downloads all of them once on the access node.
HF_MODELS = {
    "gdino": "IDEA-Research/grounding-dino-base",
    "owlv2": "google/owlv2-base-patch16-ensemble",
    "sam2": "facebook/sam2.1-hiera-large",
    "sam3": "facebook/sam3",             # gated: request access on its Hugging Face page first
    "clip": "openai/clip-vit-large-patch14",
    "siglip2": "google/siglip2-so400m-patch14-384",
}
YOLOE_WEIGHTS = "yoloe-26l-seg.pt"         # Ultralytics, downloaded into the kit folder

HERE = Path(__file__).resolve().parent


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------- data
def load_rows(index, subset, limit=0, seed=0):
    """Rows of index.csv for one subset. --limit N keeps about N images, the same number per class."""
    idx = pd.read_csv(index)
    if subset == "val":
        rows = idx[idx.split == "val"]
    elif subset == "val_small":
        rows = idx[idx.val_small.astype(bool)]
    elif subset == "train":
        rows = idx[idx.split == "train"]
    else:
        raise SystemExit(f"unknown subset {subset}")
    if limit:
        per = max(1, limit // max(1, rows.cls.nunique()))
        rng = np.random.default_rng(seed)
        keep = []
        for _, g in rows.groupby("cls", sort=True):
            keep.extend(rng.choice(g.index.to_numpy(), size=min(per, len(g)), replace=False).tolist())
        rows = rows.loc[sorted(keep)]
    rows = rows.reset_index(drop=True)
    if not len(rows):
        raise SystemExit(f"No images in subset '{subset}' of {index}")
    return rows


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def batches(paths, batch, workers):
    """Yield (positions, [RGB arrays]) batch by batch; the next batch is read by threads while the GPU works."""
    chunks = [list(range(i, min(i + batch, len(paths)))) for i in range(0, len(paths), batch)]
    if not chunks:
        return
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        fut = [pool.submit(read_rgb, paths[j]) for j in chunks[0]]
        for k, ch in enumerate(chunks):
            imgs = [f.result() for f in fut]
            if k + 1 < len(chunks):
                fut = [pool.submit(read_rgb, paths[j]) for j in chunks[k + 1]]
            yield ch, imgs


def mask_relpath(cls, img_path):
    """Same layout as predict_seg.py: class folder (spaces -> _) / image stem."""
    return os.path.join(str(cls).replace(" ", "_"), Path(img_path).stem) + ".png"


class Progress:
    def __init__(self, total, every=500):
        self.total, self.every, self.done, self.t0, self.last = total, every, 0, time.time(), 0

    def step(self, n):
        self.done += n
        if self.done - self.last >= self.every or self.done == self.total:
            rate = self.done / max(time.time() - self.t0, 1e-9)
            left = (self.total - self.done) / max(rate, 1e-9) / 60
            say(f"  {self.done}/{self.total} images  ({rate:.1f} img/s, ~{left:.0f} min left)")
            self.last = self.done


class DoneLog:
    """Images already processed by an earlier (killed) run, so a resubmitted job continues where it stopped."""

    def __init__(self, path, restart=False):
        self.path = Path(path)
        if restart and self.path.exists():
            self.path.unlink()
        self.done = set(self.path.read_text().split("\n")) - {""} if self.path.exists() else set()

    def add(self, keys):
        with open(self.path, "a") as f:
            f.write("".join(f"{k}\n" for k in keys))
        self.done.update(keys)


def append_csv(df, path):
    path = Path(path)
    df.to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)


# ------------------------------------------------------------------------------------ torch / models
def torch_setup(amp):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = bool(amp) and dev.type == "cuda"
    ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else torch.no_grad
    return torch, dev, ctx, use_amp


def oom_safe(fn, imgs, extra):
    """fn(imgs, extra) -> list with one result per image. On CUDA out-of-memory the batch is split in halves
    (down to one image), so a too-large --batch slows the job down instead of killing it."""
    import torch
    try:
        return fn(imgs, extra)
    except torch.cuda.OutOfMemoryError:
        if len(imgs) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(imgs) // 2
        say(f"  (GPU out of memory with {len(imgs)} images; retrying as {h} + {len(imgs) - h})")
        return oom_safe(fn, imgs[:h], extra[:h]) + oom_safe(fn, imgs[h:], extra[h:])


def hf_load(loader, name, what):
    """from_pretrained with a clear message when the weights were not fetched (GPU nodes run offline)."""
    try:
        return loader(name)
    except Exception as e:  # OSError, GatedRepoError, LocalEntryNotFoundError, ...
        offline = os.environ.get("HF_HUB_OFFLINE", "") not in ("", "0")
        hint = ("Run `python fetch_zeroshot_weights.py` on the access node first (GPU jobs run offline)."
                if offline else "Check the model name, your internet access and, for SAM 3, `hf auth login`.")
        raise SystemExit(f"!! Cannot load {what} '{name}': {e!r}\n   {hint}")


def feats(out):
    """transformers v5 returns a ModelOutput from get_image_features / get_text_features; v4 returned a tensor."""
    import torch
    if isinstance(out, torch.Tensor):
        return out
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output
    return out[0]


def nms_topk(boxes, scores, iou, k):
    """Class-agnostic NMS, then the k best. boxes (N, 4) xyxy tensor."""
    import torch
    from torchvision.ops import nms
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long)
    keep = nms(boxes.float(), scores.float(), iou) if iou < 1 else torch.argsort(scores, descending=True)
    return keep[:k]


def split_prompts(s):
    """'spacecraft, satellite' -> ['spacecraft', 'satellite'] (commas separate prompts)."""
    out = [p.strip().rstrip(".").strip() for p in str(s).split(",")]
    return [p for p in out if p]


# ------------------------------------------------------------------------------------ segmentation metric
def seg_counts(pred, gt):
    """Per-image counts. pred, gt: uint8 label maps (0 bg, 1 body, 2 panel) of the same size.
    Returns the 3x3 confusion (as 9 numbers, gt*3+pred) and TP/FP/FN for body, panel and foreground."""
    conf = np.bincount((gt.astype(np.int64) * 3 + pred).ravel(), minlength=9)[:9]
    r = []
    for p, g in ((pred == 1, gt == 1), (pred == 2, gt == 2), (pred > 0, gt > 0)):
        tp = int(np.count_nonzero(p & g))
        r += [tp, int(np.count_nonzero(p)) - tp, int(np.count_nonzero(g)) - tp]
    return conf, r


def seg_summary(conf, rows):
    """Same definitions as SegMeter in train_seg.py, plus foreground (spacecraft vs background) IoU:
       dataset_miou   pixels pooled over all images, mean of body and panel IoU (background excluded)
       img_one        per-image mean of body/panel IoU, a class absent from label AND prediction counts as 1
       img_skip       per-image mean, absent classes skipped
       iou_foreground body+panel together vs background, pooled - what a class-agnostic segmenter can reach"""
    cm = np.asarray(conf, float).reshape(3, 3)
    inter = np.diag(cm)
    iou = inter / np.maximum(cm.sum(0) + cm.sum(1) - inter, 1)
    fg_i = cm[1:, 1:].sum()
    fg_u = cm[:, 1:].sum() + cm[1:, :].sum() - fg_i
    s = np.asarray(rows, float).reshape(-1, 3, 3)         # (N, [body, panel, fg], [tp, fp, fn])
    tp, fp, fn = s[..., 0], s[..., 1], s[..., 2]
    den = tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        iou_img = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
        two = iou_img[:, :2]
        one = np.where(np.isnan(two), 1.0, two).mean(1)
        skip = np.nanmean(np.where(np.isnan(two).all(1, keepdims=True), 0.0, two), axis=1)
        img_fg = float(np.nanmean(iou_img[:, 2]))
    return {"dataset_miou": float((iou[1] + iou[2]) / 2), "iou_body": float(iou[1]), "iou_panel": float(iou[2]),
            "iou_background": float(iou[0]), "iou_foreground": float(fg_i / max(fg_u, 1)),
            "img_one": float(one.mean()), "img_skip": float(np.mean(skip)), "img_foreground": img_fg,
            "n_images": int(len(s)), "_per_image": iou_img}


def fmt_seg(m):
    return (f"mIoU {m['dataset_miou']:.4f} (body {m['iou_body']:.4f}, panel {m['iou_panel']:.4f}) | "
            f"per-image: absent=1 {m['img_one']:.4f}, absent skipped {m['img_skip']:.4f} | "
            f"foreground IoU {m['iou_foreground']:.4f}")


def write_summary(path, task, name, subset, metrics, **extra):
    """One JSON per evaluation; zs_report.py collects them into the comparison tables."""
    out = {"task": task, "name": name, "subset": subset,
           "metrics": {k: v for k, v in metrics.items() if not k.startswith("_")}, **extra}
    Path(path).write_text(json.dumps(out, indent=2, default=float))
    return out
