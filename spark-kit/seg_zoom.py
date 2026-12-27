#!/usr/bin/env python3
"""
seg_zoom.py - second-stage segmentation: zoom in on the spacecraft, then segment it again

  1. The trained 1024 px U-Net (the "first" model, frozen) finds the spacecraft.
  2. A square around it is cut from the original image and enlarged to 768 x 768.
  3. A copy of the U-Net, fine-tuned on such zoomed squares, segments it; the scores are pasted back
     and averaged with the first model's. Outside the square the first model's result is kept.

    python seg_zoom.py --root $SCRATCH/CV/spark640 --first $RUNS/seg_unet_r34_1024/best.pt --out $RUNS/seg_zoom768

With --encoder NAME the second model is a new, stronger network with that ImageNet encoder instead of a copy.

Training: loss = cross-entropy + (1 - soft IoU) per image for body and panel, which follows the per-image score;
images whose panel is small are drawn more often. After every epoch the 4,000 val_small images are scored, and
the mixing weight and the smallest panel worth keeping are chosen on them. At the end all of val is scored, also
without val_small, because those 16,000 images were not used for any choice.
best.pt contains both models, so predict_seg.py (and submit_test.sbatch) needs only that one file.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import read_mask  # noqa: E402
from train_seg import SegMeter, build_aug, predict_scores, seed_worker, to_tensor  # noqa: E402

WEIGHTS = (0.0, 0.5, 0.7, 1.0)          # share of the zoom model in the average; 0 = first model alone
MIN_PANEL = (0, 20, 50, 100)            # a panel predicted with fewer pixels than this in an image is erased


# ----------------------------------------------------------------------------------------- the square
def square(box, factor, W, H, shift=(0.0, 0.0), smallest=128):
    """Square of side factor * longest box side around the box, moved inside the image: left, top, side."""
    n = int(round(min(max(factor * max(box[2] - box[0], box[3] - box[1]), smallest), W, H)))
    left = (box[0] + box[2]) / 2 + shift[0] * n - n / 2
    top = (box[1] + box[3]) / 2 + shift[1] * n - n / 2
    return int(round(min(max(left, 0), W - n))), int(round(min(max(top, 0), H - n))), n


def object_box(fg):
    """Box around the predicted spacecraft; specks under 2% of the largest piece are ignored. None if empty."""
    k, _, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if k < 2:
        return None
    st = st[1:]
    st = st[st[:, 4] >= 0.02 * st[:, 4].max()]
    return (st[:, 0].min(), st[:, 1].min(), (st[:, 0] + st[:, 2]).max(), (st[:, 1] + st[:, 3]).max())


# --------------------------------------------------------------------------------------------- data
class ZoomTrain(torch.utils.data.Dataset):
    def __init__(self, rows, size):
        self.size, self.aug = size, build_aug()
        self.img, self.mask = rows.img_path.tolist(), rows.mask_path.tolist()
        gb = rows[["x0", "y0", "x1", "y1"]].to_numpy(float)
        tb = rows[["tx0", "ty0", "tx1", "ty1"]].to_numpy(float)      # around the mask: correct for every image,
        self.box = np.where(np.isnan(tb), gb, tb)                    # also where the CSV box is wrong

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        bgr = cv2.imread(self.img[i], cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"cannot read {self.img[i]}")
        mask = read_mask(self.mask[i])
        H, W = mask.shape
        left, top, n = square(self.box[i], random.uniform(1.05, 1.8), W, H,
                              (random.uniform(-0.12, 0.12), random.uniform(-0.12, 0.12)))
        s = self.size
        img = cv2.resize(bgr[top:top + n, left:left + n], (s, s),
                         interpolation=cv2.INTER_AREA if n > s else cv2.INTER_LINEAR)
        mask = cv2.resize(mask[top:top + n, left:left + n], (s, s), interpolation=cv2.INTER_NEAREST_EXACT)
        out = self.aug(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), mask=mask)
        return to_tensor(out["image"]), torch.from_numpy(out["mask"].astype(np.int64))


class Whole(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.img, self.mask = rows.img_path.tolist(), rows.mask_path.tolist()

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        bgr = cv2.imread(self.img[i], cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"cannot read {self.img[i]}")
        return (to_tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                torch.from_numpy(read_mask(self.mask[i]).astype(np.int64)), i)


# --------------------------------------------------------------------------------------- prediction
def pad32(model, x, amp, tta):
    """Whole images whose sides are not multiples of 32 are padded for the network and cut back."""
    H, W = x.shape[-2:]
    ph, pw = -H % 32, -W % 32
    p = predict_scores(model, F.pad(x, (0, pw, 0, ph)) if ph or pw else x, amp, tta)
    return (p if tta else p.softmax(1))[..., :H, :W]


@torch.no_grad()
def many_stage(first, members, x, amp, tta=False, factor=1.3):
    """Class probabilities (B, 3, H, W) of the first model, and one version per (zoom model, input size) in
    members, with that model's result pasted into the square around the spacecraft."""
    p1 = pad32(first, x, amp, tta)
    fg = (p1.argmax(1) > 0).cpu().numpy()
    H, W = fg.shape[1:]
    sq = [square(b, factor, W, H) if (b := object_box(m)) is not None else None for m in fg]
    todo = [j for j, q in enumerate(sq) if q is not None]
    out = []
    for zoom, size in members:
        p2 = p1.clone()
        if todo:
            crops = [F.interpolate(x[j:j + 1, :, t:t + n, le:le + n], size=(size, size), mode="bilinear",
                                   align_corners=False, antialias=n > size) for j in todo for le, t, n in [sq[j]]]
            ps = predict_scores(zoom, torch.cat(crops).contiguous(memory_format=torch.channels_last), amp, tta)
            ps = ps if tta else ps.softmax(1)
            for k, j in enumerate(todo):
                le, t, n = sq[j]
                p2[j, :, t:t + n, le:le + n] = F.interpolate(ps[k:k + 1], size=(n, n), mode="bilinear",
                                                             align_corners=False, antialias=n < size)[0]
        out.append(p2)
    return p1, out


def two_stage(first, zoom, x, size, amp, tta=False, factor=1.3):
    p1, (p2,) = many_stage(first, [(zoom, size)], x, amp, tta, factor)
    return p1, p2


def labels(p, min_panel=0):
    """Arg-max labels; a panel smaller than min_panel pixels becomes the better of background and body."""
    lab = p.argmax(1)
    if min_panel:
        small = (lab == 2).flatten(1).sum(1) < min_panel
        lab = torch.where((lab == 2) & small[:, None, None], p[:, :2].argmax(1), lab)
    return lab


def mix(p1, p2, w):
    return p1 if w == 0 else p2 if w == 1 else (1 - w) * p1 + w * p2


def load(path, dev):
    """(first, zoom, settings) from a best.pt written by this script."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    models = []
    for k in ("first", "model"):
        m = build(ck.get("zoom_args", ck["args"]) if k == "model" else ck["args"])
        m.load_state_dict(ck[k])
        models.append(m.to(dev).to(memory_format=torch.channels_last).eval())
    return models[0], models[1], ck["zoom"]


def build(a, weights=None):
    import segmentation_models_pytorch as smp
    return smp.create_model(a.get("arch", "unet"), encoder_name=a.get("encoder", "resnet34"),
                            encoder_weights=weights, classes=3)


# --------------------------------------------------------------------------------- loss and scoring
def loss_fn(logits, y, smooth=20.0):
    ce = F.cross_entropy(logits, y)
    p = logits.softmax(1)[:, 1:]
    g = F.one_hot(y, 3).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (p * g).sum((2, 3))
    union = p.sum((2, 3)) + g.sum((2, 3)) - inter
    return ce + (1 - (inter + smooth) / (union + smooth)).mean()


def score(first, zoom, loader, dev, amp, size, settings, tta=False):
    """One SegMeter result per (weight, min_panel) in settings."""
    zoom.eval()
    meters = {s: SegMeter() for s in settings}
    for x, y, ids in loader:
        x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        p1, p2 = two_stage(first, zoom, x, size, amp, tta)
        for w in {s[0] for s in settings}:
            p = mix(p1, p2, w)
            for s in settings:
                if s[0] == w:
                    meters[s].update(labels(p, s[1]), y, ids)
    return {s: m.result() for s, m in meters.items()}


def save_per_image(rows, m, path):
    per = rows[["img_path", "cls"]].iloc[m["_ids"]].reset_index(drop=True)
    per["iou_body"], per["iou_panel"] = m["_per_image"][:, 0], m["_per_image"][:, 1]
    for k, c in enumerate(("body", "panel")):
        for j, name in enumerate(("tp", "fp", "fn")):
            per[f"{name}_{c}"] = m["_counts"][:, k, j]
    per.to_csv(path, index=False)


def loader_of(ds, batch, workers, **kw):
    return torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, worker_init_fn=seed_worker,
                                       pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0, **kw)


def save(obj, path):
    tmp = path.with_suffix(".tmp")           # a job killed while saving must not leave a broken file
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--first", required=True, type=Path, help="best.pt of the 1024 px U-Net")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--encoder", default="", help="new zoom model with this smp encoder; default: a copy of --first")
    ap.add_argument("--init", type=Path, help="best.pt of an earlier zoom run: continue from its zoom model")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--eval-batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    ap.add_argument("--limit", type=int, default=0, help="quick test: this many train and val images")
    a = ap.parse_args()

    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    a.out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(a.root / "index.csv")
    idx["val_small"] = idx.val_small.astype(bool)
    train, val = idx[idx.split == "train"], idx[idx.split == "val"]
    vs = val[val.val_small]
    if a.limit:
        train, vs = train.sample(min(a.limit, len(train)), random_state=0), vs.sample(min(a.limit, len(vs)), random_state=0)
        val = vs
    train, val, vs = (d.reset_index(drop=True) for d in (train, val, vs))

    ck1 = torch.load(a.first, map_location="cpu", weights_only=False)
    if not int(ck1["args"].get("native", 0) or 0):
        raise SystemExit("!! --first must be the 1024 px model (seg_unet_r34_1024/best.pt)")
    zargs = {"arch": ck1["args"].get("arch", "unet"), "encoder": a.encoder or ck1["args"].get("encoder", "resnet34")}
    if a.init:                             # same network, e.g. fine-tuned at a larger --size
        if a.encoder:
            raise SystemExit("!! Use --init or --encoder, not both")
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        zargs = dict(ck0.get("zoom_args", ck0["args"]))
    old = a.out / "last.pt"
    if old.exists():                       # never continue a run that was started with another network
        was = torch.load(old, map_location="cpu", weights_only=False).get("zoom_args", ck1["args"])
        if was.get("encoder", "resnet34") != zargs.get("encoder", "resnet34"):
            raise SystemExit(f"!! {a.out} holds a run with {was.get('encoder')}: choose another --out")
    first = build(ck1["args"])
    first.load_state_dict(ck1["model"])
    zoom = build(zargs, "imagenet" if a.encoder and not old.exists() else None)
    if a.init:
        zoom.load_state_dict(ck0["model"])
        print(f"starting from {a.init} ({ck0['zoom']})")
    elif not a.encoder:
        zoom.load_state_dict(ck1["model"])
    first, zoom = (m.to(dev).to(memory_format=torch.channels_last) for m in (first, zoom))
    first.eval().requires_grad_(False)

    if missing := {"tx0", "ty0", "tx1", "ty1", "panel_px"} - set(idx.columns):
        raise SystemExit(f"!! {a.root / 'index.csv'} lacks the columns {sorted(missing)}. It has: {list(idx.columns)}")
    px = train.panel_px.to_numpy()
    draw = np.where((px > 0) & (px <= 500), 3.0, np.where((px > 500) & (px <= 2000), 2.0, 1.0))
    sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(draw), len(train))
    tl = loader_of(ZoomTrain(train, a.size), a.batch, a.workers, sampler=sampler, drop_last=len(train) > a.batch)
    vl = loader_of(Whole(vs), a.eval_batch, max(1, a.workers // 2))
    grid = [(0.0, 0)] + [(w, m) for w in WEIGHTS for m in MIN_PANEL if (w, m) != (0.0, 0)]

    opt = torch.optim.AdamW(zoom.parameters(), lr=a.lr, weight_decay=1e-4)
    total, warm = a.epochs * len(tl), min(500, max(1, a.epochs * len(tl) // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best, last, best_path = 0, -1.0, a.out / "last.pt", a.out / "best.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        for o, k in ((zoom, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            o.load_state_dict(ck[k])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"Resumed at epoch {start + 1}/{a.epochs} (best so far {best:.4f})")
    print(f"zoom {a.size} px | {zargs.get('arch', 'unet')}/{zargs.get('encoder', 'resnet34')} | train {len(train)} | val_small {len(vs)} | batch {a.batch} | {len(tl)} it/epoch | "
          f"{dev} | images with a panel of 1-500 px: {(draw == 3).sum()} (drawn 3x as often)", flush=True)

    for ep in range(start, a.epochs):
        zoom.train()
        t0, tot, seen = time.time(), 0.0, 0
        for it, (x, y) in enumerate(tl, 1):
            x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logits = zoom(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, seen = tot + loss.item() * len(x), seen + len(x)
            if it % 500 == 0:
                el = time.time() - t0
                print(f"  epoch {ep + 1} it {it}/{len(tl)} loss {tot / seen:.4f} {seen / el:.0f} img/s, "
                      f"epoch ETA {(len(tl) - it) * el / it / 60:.1f} min", flush=True)
        t1 = time.time()
        res = score(first, zoom, vl, dev, amp, a.size, grid)
        pick = max(res, key=lambda s: res[s]["img_one"])
        s = res[pick]["img_one"]
        cfg = {"size": a.size, "weight": pick[0], "min_panel": pick[1]}
        better = s > best
        best = max(best, s)
        state = {"model": zoom.state_dict(), "first": first.state_dict(), "args": ck1["args"], "zoom_args": zargs, "zoom": cfg,
                 "epoch": ep, "best": best}
        if better:
            save(state, best_path)
        save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}, last)
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / max(seen, 1):.4f} | train {(t1 - t0) / 60:.1f} min, val "
              f"{(time.time() - t1) / 60:.1f} min | per-image mIoU: 1024 px model {res[(0.0, 0)]['img_one']:.4f}, "
              f"zoom alone {res[(1.0, 0)]['img_one']:.4f}, best mix {s:.4f} (weight {pick[0]}, "
              f"min panel {pick[1]}){'  * best' if better else ''}", flush=True)

    # ---------------------------------------------------------------- final scores on all of val
    first, zoom, cfg = load(best_path, dev)
    s = (cfg["weight"], cfg["min_panel"])
    fl = loader_of(Whole(val), a.eval_batch, max(1, a.workers // 2))
    print(f"\nFINAL, all {len(val)} validation images, settings {cfg}")
    print("| Model | per-image mIoU | the same, without val_small | pooled mIoU | body | panel |\n|---|---|---|---|---|---|")
    out = {"settings": cfg}
    for tta in (False, True):
        r = score(first, zoom, fl, dev, amp, a.size, [(0.0, 0), s] if s != (0.0, 0) else [s], tta)
        for k, m in r.items():
            name = ("1024 px model" if k == (0.0, 0) else "zoom") + (" + flips" if tta else "")
            iou = np.where(np.isnan(m["_per_image"]), 1.0, m["_per_image"]).mean(1)
            rest = ~val.val_small.to_numpy()[m["_ids"]]
            held = f"{iou[rest].mean():.4f}" if rest.any() else "-"
            print(f"| {name} | {m['img_one']:.4f} | {held} | {m['dataset_miou']:.4f} | {m['iou_body']:.4f} | "
                  f"{m['iou_panel']:.4f} |", flush=True)
            out[name] = {q: v for q, v in m.items() if not q.startswith("_")}
            if k == s:
                save_per_image(val, m, a.out / f"eval_val_full{'_tta' if tta else ''}_per_image.csv")
    (a.out / "final.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
