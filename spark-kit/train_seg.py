#!/usr/bin/env python3
# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""
train_seg.py  -  segmentation: U-Net (or any smp architecture) with an ImageNet encoder,
                 3 classes per pixel (0 background, 1 body, 2 solar panel)

  Baseline, 640 px copies (sbatch train_seg.sbatch also resumes and runs the final evaluation):
    python train_seg.py --root $SCRATCH/CV/spark640 --out $SCRATCH/CV/runs/seg_unet_r34_640
  Full 1024 px: train, validate and predict on the whole original images (sbatch train_seg_1024.sbatch):
    python train_seg.py --root ... --out $SCRATCH/CV/runs/seg_unet_r34_1024 --native 1024 --batch 8 --eval-batch 8
  Same pixels, faster: train on 512 px crops cut from the 1024 px originals (centred on the spacecraft most of
  the time), validate and predict on whole 1024 px images:
    python train_seg.py --root ... --out $SCRATCH/CV/runs/seg_unet_r34_native512 --native 512 --batch 16
  Sanity check (interactive GPU session): the model must be able to memorise 100 images
    python train_seg.py --root ... --out $SCRATCH/CV/runs/overfit100 --overfit 100 --epochs 40
  Final evaluation at the original resolution on the whole validation set (add --tta for flip averaging):
    python train_seg.py --root ... --out ... --eval-only --full-res [--tta]

Design:
  * augmentation = flips, 90-degree rotations, scale / rotate / shift, brightness / contrast / gamma, blur, noise
  * loss: cross-entropy over all 3 classes + Dice over body and panel (background is ~95% of pixels)
  * AdamW, linear warm-up then cosine decay, fp16 mixed precision, checkpoint every epoch (--resume)
  * metric: mIoU over body and panel (background excluded, as in the course slides), reported three ways
    because the exact Codabench averaging is not known yet:
      dataset   IoU per class from pixel counts summed over all images, then the mean of body and panel
      img_one   mean over images; a class absent from both prediction and ground truth scores 1
      img_skip  mean over images; such a class is left out of that image's mean
    plus iou_foreground = spacecraft (body + panel) vs background, pooled (the "outline" row of the report)
  * --eval-only also writes per-image IoU and pixel counts (TP / FP / FN per class) for error analysis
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

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def build_aug():
    import albumentations as A
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.75, 1.25), translate_percent=(-0.1, 0.1), rotate=(-30, 30), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        A.RandomGamma(p=0.3),
        A.OneOf([A.MotionBlur(), A.GaussianBlur()], p=0.15),
    ])


def to_tensor(rgb):
    return torch.from_numpy(((rgb.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


class SegSet(torch.utils.data.Dataset):
    """mode "small":   prepared 640 px image + prepared 640 px mask
       mode "fullres": prepared 640 px image + original mask (prediction is upsampled and scored at 1024 px)
       mode "native":  original image + original mask; with crop > 0, a random crop of that size, centred on
                       the spacecraft 80% of the time (tight mask box from index.csv, else the CSV box)"""

    def __init__(self, rows, mode="small", aug=None, crop=0):
        self.mode, self.aug, self.crop = mode, aug, crop
        self.img = (rows.img_path if mode == "native" else rows.img_small).tolist()
        self.mask = (rows.mask_small if mode == "small" else rows.mask_path).tolist()
        gb = rows[["x0", "y0", "x1", "y1"]].to_numpy(float)
        tb = rows[["tx0", "ty0", "tx1", "ty1"]].to_numpy(float) if "tx0" in rows else np.full_like(gb, np.nan)
        self.box = np.where(np.isnan(tb), gb, tb)

    def __len__(self):
        return len(self.img)

    def random_crop(self, img, mask, box):
        n = self.crop
        H, W = mask.shape
        if H < n or W < n:                                   # pad small images up to the crop size
            img = cv2.copyMakeBorder(img, 0, max(0, n - H), 0, max(0, n - W), cv2.BORDER_CONSTANT, value=0)
            mask = cv2.copyMakeBorder(mask, 0, max(0, n - H), 0, max(0, n - W), cv2.BORDER_CONSTANT, value=0)
            H, W = mask.shape
        if random.random() < 0.8 and np.isfinite(box).all():
            cx, cy = random.uniform(box[0], box[2]), random.uniform(box[1], box[3])   # a point on the object
            left, top = cx - random.uniform(0.15, 0.85) * n, cy - random.uniform(0.15, 0.85) * n
        else:
            left, top = random.uniform(0, W - n), random.uniform(0, H - n)
        left, top = int(np.clip(left, 0, W - n)), int(np.clip(top, 0, H - n))
        return img[top:top + n, left:left + n], mask[top:top + n, left:left + n]

    def __getitem__(self, i):
        img = cv2.imread(self.img[i], cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"cannot read {self.img[i]}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask[i], cv2.IMREAD_GRAYSCALE) if self.mode == "small" else read_mask(self.mask[i])
        if mask is None:
            raise IOError(f"cannot read {self.mask[i]}")
        if self.crop:
            img, mask = self.random_crop(img, mask, self.box[i])
        if self.aug is not None:
            out = self.aug(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
            if random.random() < 0.2:                     # sensor noise (kept outside albumentations:
                sigma = random.uniform(2, 8)              # its noise defaults differ between versions)
                img = np.clip(img + np.random.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
        return to_tensor(img), torch.from_numpy(mask.astype(np.int64)), i


def seed_worker(_):
    cv2.setNumThreads(0)                                     # one core per worker: they must not compete
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)
    info = torch.utils.data.get_worker_info()
    aug = getattr(info.dataset, "aug", None) if info else None
    if aug is not None and hasattr(aug, "set_random_seed"):  # albumentations >= 2 keeps its own RNG
        aug.set_random_seed(s)


@torch.no_grad()
def predict_scores(model, x, amp, tta=False):
    """Per-pixel class scores: raw logits, or with tta the softmax averaged over the image and its
    horizontal, vertical and double flips (each flipped back)."""
    if not tta:
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
            return model(x).float()
    total = 0
    for dims in ((), (3,), (2,), (2, 3)):
        xi = torch.flip(x, dims) if dims else x
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
            p = model(xi).float().softmax(1)
        total = total + (torch.flip(p, dims) if dims else p)
    return total / 4


class SegMeter:
    """Confusion matrix (dataset-level IoU) plus per-image TP / FP / FN for body and panel."""

    def __init__(self):
        self.conf = torch.zeros(9, dtype=torch.long)
        self.per_img = []            # (B, 2 classes, 3 counts) blocks
        self.ids = []

    @torch.no_grad()
    def update(self, pred, gt, ids):
        self.conf += torch.bincount((gt * 3 + pred).flatten(), minlength=9).cpu()
        stats = []
        for c in (1, 2):
            p, g = pred == c, gt == c
            stats.append(torch.stack([(p & g).sum((1, 2)), (p & ~g).sum((1, 2)), (~p & g).sum((1, 2))], 1))
        self.per_img.append(torch.stack(stats, 1).cpu())
        self.ids.append(ids.cpu())

    def result(self):
        cm = self.conf.reshape(3, 3).double()
        iou = (cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)).tolist()
        s = torch.cat(self.per_img).double().numpy()                  # (N, 2, 3)
        tp, fp, fn = s[..., 0], s[..., 1], s[..., 2]
        denom = tp + fp + fn
        with np.errstate(invalid="ignore", divide="ignore"):
            iou_img = np.where(denom > 0, tp / denom, np.nan)         # (N, 2): body, panel
        one = np.where(np.isnan(iou_img), 1.0, iou_img).mean(1)
        skip = np.nanmean(np.where(np.isnan(iou_img).all(1, keepdims=True), 0.0, iou_img), axis=1)
        fg = float(cm[1:, 1:].sum() / (cm.sum() - cm[0, 0]).clamp(min=1))     # same as zs_common.seg_summary
        return {"dataset_miou": (iou[1] + iou[2]) / 2, "iou_body": iou[1], "iou_panel": iou[2],
                "iou_background": iou[0], "iou_foreground": fg, "img_one": float(one.mean()), "img_skip": float(np.mean(skip)),
                "_per_image": iou_img, "_counts": s.astype(np.int64), "_ids": torch.cat(self.ids).numpy()}


@torch.no_grad()
def evaluate(model, loader, dev, amp, tta=False):
    model.eval()
    meter = SegMeter()
    for x, y, ids in loader:
        x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        scores = predict_scores(model, x, amp, tta)
        if scores.shape[-2:] != y.shape[-2:]:          # 640 px input, 1024 px mask: upsample before scoring
            scores = F.interpolate(scores, size=y.shape[-2:], mode="bilinear", align_corners=False)
        meter.update(scores.argmax(1), y, ids)
    return meter.result()


def fmt(m):
    return (f"mIoU {m['dataset_miou']:.4f} (body {m['iou_body']:.4f}, panel {m['iou_panel']:.4f}) | "
            f"per-image: absent=1 {m['img_one']:.4f}, absent skipped {m['img_skip']:.4f}")


def make_loader(ds, batch, workers, shuffle, drop_last=False):
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available(),
        drop_last=drop_last, worker_init_fn=seed_worker, persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="output folder of prepare_data.py")
    ap.add_argument("--out", required=True, type=Path, help="run folder (checkpoints, logs)")
    ap.add_argument("--arch", default="unet", help="smp architecture: unet, unetplusplus, deeplabv3plus, segformer...")
    ap.add_argument("--encoder", default="resnet34", help="smp encoder, e.g. resnet34, resnet50, efficientnet-b4")
    ap.add_argument("--native", type=int, default=0,
                    help="train on crops of this size from the original 1024 px images: 1024 = the whole image, "
                         "512 = quarter-size crops; 0 = off (640 px copies)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--eval-batch", type=int, default=0, help="batch for validation (default: automatic)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    ap.add_argument("--overfit", type=int, default=0, help="train AND validate on N train images, no augmentation")
    ap.add_argument("--no-pretrained", action="store_true", help="random encoder init (ablation / offline tests)")
    ap.add_argument("--eval-only", action="store_true", help="evaluate --ckpt instead of training")
    ap.add_argument("--ckpt", type=Path, help="checkpoint for --eval-only (default <out>/best.pt)")
    ap.add_argument("--subset", default="val", choices=["val", "val_small"], help="images for --eval-only")
    ap.add_argument("--full-res", action="store_true", help="score at original resolution (1024) for --eval-only")
    ap.add_argument("--tta", action="store_true", help="--eval-only: average predictions over flips (4x slower)")
    args = ap.parse_args()

    import segmentation_models_pytorch as smp

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    args.out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(args.root / "index.csv")
    idx["val_small"] = idx.val_small.astype(bool)

    def new_model(pretrained):
        return smp.create_model(args.arch, encoder_name=args.encoder,
                                encoder_weights="imagenet" if pretrained else None,
                                classes=3).to(dev).to(memory_format=torch.channels_last)

    def eval_bs():
        return args.eval_batch or (max(2, args.batch // 4) if args.native else args.batch * 2)

    # ------------------------------------------------------------------------------- evaluation only
    if args.eval_only:
        ckpt_path = args.ckpt or args.out / "best.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved = ck.get("args", {})
        args.arch, args.encoder = saved.get("arch", args.arch), saved.get("encoder", args.encoder)
        args.native = int(saved.get("native", 0) or 0)
        model = new_model(False)
        model.load_state_dict(ck["model"])
        rows = idx[idx.split == "val"] if args.subset == "val" else idx[idx.val_small]
        rows = rows.reset_index(drop=True)
        mode = "native" if args.native else ("fullres" if args.full_res else "small")
        loader = make_loader(SegSet(rows, mode), eval_bs(), args.workers, False)
        t0 = time.time()
        m = evaluate(model, loader, dev, amp, tta=args.tta)
        res = "full" if mode != "small" else "640px"
        print(f"[{ckpt_path.name} | {args.subset} | {len(rows)} images | {res} resolution"
              f"{' | flip TTA' if args.tta else ''} | {time.time() - t0:.0f}s] {fmt(m)}")
        tag = f"eval_{args.subset}_{res}" + ("_tta" if args.tta else "")
        per = rows[["img_path", "cls"]].iloc[m["_ids"]].reset_index(drop=True)
        per["iou_body"], per["iou_panel"] = m["_per_image"][:, 0], m["_per_image"][:, 1]
        for k, c in enumerate(("body", "panel")):
            for j, name in enumerate(("tp", "fp", "fn")):
                per[f"{name}_{c}"] = m["_counts"][:, k, j]
        per.to_csv(args.out / f"{tag}_per_image.csv", index=False)
        by_cls = per.groupby("cls")[["iou_body", "iou_panel"]].mean().round(4)
        print("Mean per-image IoU by spacecraft (absent classes skipped):\n" + by_cls.to_string())
        (args.out / f"{tag}.json").write_text(json.dumps(
            {k: v for k, v in m.items() if not k.startswith("_")} | {"checkpoint": str(ckpt_path)}, indent=2))
        return

    # ----------------------------------------------------------------------------------- training
    last_path, best_path, log_path = args.out / "last.pt", args.out / "best.pt", args.out / "log.csv"
    ck = None
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        saved = ck.get("args", {})
        for key in ("arch", "encoder", "native"):          # the run's own settings win over the command line
            if key in saved and saved[key] != getattr(args, key):
                print(f"Resuming with this run's {key}={saved[key]!r} (command line said {getattr(args, key)!r})")
                setattr(args, key, saved[key])
        if ck["epoch"] + 1 >= args.epochs:
            print("Training already finished; nothing to do.")
            return

    if args.overfit:
        train_rows = idx[idx.split == "train"].sample(args.overfit, random_state=args.seed)
        val_rows, aug = train_rows, None
    else:
        train_rows, val_rows, aug = idx[idx.split == "train"], idx[idx.val_small], build_aug()
    train_rows, val_rows = train_rows.reset_index(drop=True), val_rows.reset_index(drop=True)
    mode = "native" if args.native else "small"
    train_loader = make_loader(SegSet(train_rows, mode, aug, crop=args.native), args.batch, args.workers, True,
                               drop_last=len(train_rows) > args.batch)
    val_loader = make_loader(SegSet(val_rows, mode), eval_bs(), args.workers, False)

    model = new_model(not args.no_pretrained and ck is None)     # resuming: weights come from last.pt
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(train_loader)
    warm = min(1000, max(1, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ce = torch.nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass", classes=[1, 2], from_logits=True)

    start, best = 0, -1.0
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"Resumed from {last_path} at epoch {start}/{args.epochs} (best mIoU so far {best:.4f})")
    (args.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    what = f"original images, {args.native} px crops" if args.native else "640 px images"
    print(f"{args.arch}/{args.encoder} | {what} | train {len(train_rows)} | val {len(val_rows)} | batch {args.batch} | "
          f"{len(train_loader)} it/epoch | {dev} {'fp16' if amp else 'fp32'} | workers {args.workers}", flush=True)

    for epoch in range(start, args.epochs):
        model.train()
        t0, run_loss, seen = time.time(), 0.0, 0
        for it, (x, y, _) in enumerate(train_loader, 1):
            x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = ce(logits.float(), y) + dice(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(x)
            seen += len(x)
            if it % 200 == 0:
                el = time.time() - t0
                print(f"  epoch {epoch + 1} it {it}/{len(train_loader)} loss {run_loss / seen:.4f} "
                      f"{seen / el:.0f} img/s, epoch ETA {(len(train_loader) - it) * el / it / 60:.1f} min", flush=True)
        train_time = time.time() - t0
        m = evaluate(model, val_loader, dev, amp)
        improved = m["dataset_miou"] > best
        best = max(best, m["dataset_miou"])
        state = {"model": model.state_dict(), "epoch": epoch, "best": best, "metrics": m["dataset_miou"],
                 "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
        if improved:
            torch.save(state, best_path)
        torch.save(state | {"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()},
                   last_path)
        rec = {"epoch": epoch + 1, "lr": opt.param_groups[0]["lr"], "train_loss": run_loss / max(1, seen),
               "train_min": train_time / 60, **{k: v for k, v in m.items() if not k.startswith("_")}}
        pd.DataFrame([rec]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
        print(f"epoch {epoch + 1}/{args.epochs} loss {rec['train_loss']:.4f} ({train_time / 60:.1f} min) | val {fmt(m)}"
              + ("  * best" if improved else ""), flush=True)
    print(f"Done. Best val_small mIoU {best:.4f}. Checkpoints in {args.out}")


if __name__ == "__main__":
    main()
