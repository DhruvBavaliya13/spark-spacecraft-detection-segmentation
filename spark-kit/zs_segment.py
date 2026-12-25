#!/usr/bin/env python3
"""
zs_segment.py  -  zero-shot body / solar-panel segmentation from text prompts (no SPARK training)

    python zs_segment.py --method sam3 --index $SCRATCH/CV/spark640/index.csv --subset val --out $RUN/masks
    python zs_eval_seg.py --masks $RUN/masks --index $SCRATCH/CV/spark640/index.csv --subset val --name "SAM 3"

Methods (weights fetched once by fetch_zeroshot_weights.py):
  sam3        SAM 3 with two concept prompts: --object-prompt finds the whole spacecraft, --panel-prompt the panels
  gdino_sam2  Grounded-SAM-2 style: Grounding DINO boxes for both prompts, SAM 2.1 turns every box into a mask
  yoloe       YOLOE-26-L-seg with the two prompts as its classes (real-time open-vocabulary segmentation)
  gtbox_sam2  reference point, not a zero-shot method: SAM 2.1 prompted with the GROUND-TRUTH box. It only separates
              spacecraft from background (everything is labelled body), so read its foreground IoU only.

Label map: 0 background, 1 body, 2 solar panel; body = spacecraft pixels that are not panel.
One-spacecraft prior: if no spacecraft instance reaches --obj-thr, the best-scoring one is used anyway (every SPARK
image shows exactly one spacecraft). Panels have no such fallback (about one image in five has no panel).
Masks: single-channel PNG at original resolution, <out>/<class folder>/<image stem>.png (the predict_seg.py layout).
Masks that already exist are skipped, so a resubmitted job continues where it stopped (--restart redoes all).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zs_common import (HF_MODELS, YOLOE_WEIGHTS, Progress, batches, hf_load, load_rows, mask_relpath,  # noqa: E402
                       nms_topk, oom_safe, say, torch_setup)

DEFAULT_BATCH = {"sam3": 2, "gdino_sam2": 4, "yoloe": 16, "gtbox_sam2": 8}   # small on purpose; out-of-memory batches are split automatically


def compose(obj, panel, shape):
    lab = np.zeros(shape, np.uint8)
    if obj is not None:
        lab[obj] = 1
    if panel is not None:
        lab[panel] = 2
    return lab


def pick(scores, thr, fallback, k_max=None):
    """Indices of instances with score > thr (best first); with fallback, the best one if none passes."""
    order = np.argsort(-scores)
    keep = [int(i) for i in order if scores[i] > thr]
    if not keep and fallback and len(order):
        keep = [int(order[0])]
    return keep[:k_max] if k_max else keep


class Sam3Seg:
    def __init__(self, args, torch, dev, ctx):
        from transformers import Sam3Model, Sam3Processor
        self.args, self.torch, self.dev, self.ctx = args, torch, dev, ctx
        self.name = args.sam3 or HF_MODELS["sam3"]
        self.proc = hf_load(Sam3Processor.from_pretrained, self.name, "processor")
        self.model = hf_load(Sam3Model.from_pretrained, self.name, "model").to(dev).eval()

    def __call__(self, imgs, rows):
        F, a = self.torch.nn.functional, self.args
        ii = self.proc(images=imgs, return_tensors="pt")
        with self.ctx():
            vis = self.model.get_vision_features(pixel_values=ii["pixel_values"].to(self.dev))
        found = {}
        for role, prompt, thr in (("obj", a.object_prompt, a.obj_thr), ("panel", a.panel_prompt, a.panel_thr)):
            t = self.proc(text=[prompt] * len(imgs), return_tensors="pt").to(self.dev)
            with self.ctx():
                out = self.model(vision_embeds=vis, input_ids=t["input_ids"], attention_mask=t["attention_mask"])
            scores = out.pred_logits.float().sigmoid()
            if getattr(out, "presence_logits", None) is not None:
                scores = scores * out.presence_logits.float().sigmoid()
            for i, im in enumerate(imgs):
                keep = pick(scores[i].cpu().numpy(), thr, fallback=(role == "obj"))
                if not keep:
                    found[(role, i)] = None
                    continue
                m = out.pred_masks[i][keep].float().sigmoid()[None]          # (1, k, h, w) probabilities
                m = F.interpolate(m, size=im.shape[:2], mode="bilinear", align_corners=False)[0]
                found[(role, i)] = (m > a.mask_thr).any(0).cpu().numpy()
        return [compose(found[("obj", i)], found[("panel", i)], im.shape[:2]) for i, im in enumerate(imgs)]


class Sam2Boxes:
    """SAM 2.1 masks for given boxes. The processor needs the same number of boxes in every image of a batch,
    so shorter lists are padded with copies of their first box (duplicates do not change a union)."""

    def __init__(self, args, torch, dev, ctx):
        from transformers import Sam2Model, Sam2Processor
        self.torch, self.dev, self.ctx = torch, dev, ctx
        self.name = args.sam2 or HF_MODELS["sam2"]
        self.proc = hf_load(Sam2Processor.from_pretrained, self.name, "processor")
        self.model = hf_load(Sam2Model.from_pretrained, self.name, "model").to(dev).eval()

    def __call__(self, imgs, boxes):
        n = max(1, max(len(b) for b in boxes))
        use = [b if len(b) else [[0, 0, im.shape[1], im.shape[0]]] for b, im in zip(boxes, imgs)]  # placeholder
        padded = [[list(map(float, x)) for x in b] + [list(map(float, b[0]))] * (n - len(b)) for b in use]
        inp = self.proc(images=imgs, input_boxes=padded, return_tensors="pt").to(self.dev)
        with self.ctx():
            out = self.model(**inp, multimask_output=False)
        masks = self.proc.post_process_masks(out.pred_masks.float(), inp["original_sizes"])
        return [m[:len(b), 0].cpu().numpy() for m, b in zip(masks, boxes)]     # (boxes, H, W) bool per image


class GdinoSam2:
    def __init__(self, args, torch, dev, ctx):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.args, self.torch, self.dev, self.ctx = args, torch, dev, ctx
        self.name = args.gdino or HF_MODELS["gdino"]
        self.proc = hf_load(AutoProcessor.from_pretrained, self.name, "processor")
        self.model = hf_load(AutoModelForZeroShotObjectDetection.from_pretrained, self.name, "model").to(dev).eval()
        self.sam = Sam2Boxes(args, torch, dev, ctx)
        self.name += " + " + self.sam.name

    def boxes(self, imgs, prompt, thr, fallback, k_max):
        inp = self.proc(images=imgs, text=[prompt.lower() + "."] * len(imgs), return_tensors="pt").to(self.dev)
        with self.ctx():
            out = self.model(**inp)
        res = self.proc.post_process_grounded_object_detection(
            out, input_ids=inp["input_ids"], threshold=0.0, text_threshold=0.0,
            target_sizes=[im.shape[:2] for im in imgs])
        sel = []
        for r in res:
            b, s = r["boxes"].float().cpu(), r["scores"].float().cpu()
            keep = nms_topk(b, s, 0.5, 50)
            b, s = b[keep], s[keep]
            ids = pick(s.numpy(), thr, fallback, k_max)
            sel.append(b[ids].tolist())
        return sel

    def __call__(self, imgs, rows):
        a = self.args
        obj = self.boxes(imgs, a.object_prompt, a.obj_thr, True, 3)
        pan = self.boxes(imgs, a.panel_prompt, a.panel_thr, False, 6)
        both = [o + p for o, p in zip(obj, pan)]
        masks = self.sam(imgs, both)
        out = []
        for im, o, m in zip(imgs, obj, masks):
            om = m[:len(o)].any(0) if len(o) else None
            pm = m[len(o):].any(0) if len(m) > len(o) else None
            out.append(compose(om, pm, im.shape[:2]))
        return out


class GtBoxSam2:
    def __init__(self, args, torch, dev, ctx):
        self.sam = Sam2Boxes(args, torch, dev, ctx)
        self.name = self.sam.name + " (ground-truth box prompt)"

    def __call__(self, imgs, rows):
        boxes = [[[r.x0, r.y0, r.x1, r.y1]] for r in rows]
        return [compose(m.any(0), None, im.shape[:2]) for im, m in zip(imgs, self.sam(imgs, boxes))]


class YoloeSeg:
    def __init__(self, args, torch, dev, ctx):
        from ultralytics import YOLOE
        self.args, self.dev = args, dev
        self.name = args.yoloe or YOLOE_WEIGHTS
        self.model = YOLOE(self.name)
        self.model.set_classes([args.object_prompt, args.panel_prompt])

    def __call__(self, imgs, rows):
        a = self.args
        res = self.model.predict([np.ascontiguousarray(im[..., ::-1]) for im in imgs], imgsz=a.imgsz, conf=1e-3,
                                 max_det=50, retina_masks=True, half=a.amp and self.dev.type == "cuda",
                                 device=0 if self.dev.type == "cuda" else "cpu", verbose=False, batch=len(imgs))
        out = []
        for im, r in zip(imgs, res):
            H, W = im.shape[:2]
            if r.masks is None or r.boxes is None or len(r.boxes) == 0:
                out.append(np.zeros((H, W), np.uint8))
                continue
            m = r.masks.data.cpu().numpy() > 0.5
            if m.shape[1:] != (H, W):
                m = np.stack([cv2.resize(x.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for x in m])
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            o = [i for i in pick(np.where(cls == 0, conf, -1.0), a.obj_thr, True) if cls[i] == 0]
            p = [i for i in pick(np.where(cls == 1, conf, -1.0), a.panel_thr, False) if cls[i] == 1]
            out.append(compose(m[o].any(0) if o else None, m[p].any(0) if p else None, (H, W)))
        return out


def save_png(path, lab):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), lab):
        raise IOError(f"cannot write {path}")
    os.replace(tmp, path)          # never leave a half-written mask behind if the job is killed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["sam3", "gdino_sam2", "yoloe", "gtbox_sam2"])
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--subset", default="val", choices=["val", "val_small"])
    ap.add_argument("--limit", type=int, default=0, help="only ~N images, the same number per class (quick tests)")
    ap.add_argument("--out", required=True, type=Path, help="folder for the PNG masks")
    ap.add_argument("--object-prompt", default="spacecraft")
    ap.add_argument("--panel-prompt", default="solar panel")
    ap.add_argument("--obj-thr", type=float, default=0.3, help="score to keep a spacecraft instance / box")
    ap.add_argument("--panel-thr", type=float, default=0.3, help="score to keep a solar-panel instance / box")
    ap.add_argument("--mask-thr", type=float, default=0.5, help="SAM 3 mask probability threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLOE inference size")
    ap.add_argument("--sam3", default="", help="override the SAM 3 checkpoint")
    ap.add_argument("--sam2", default="", help="override the SAM 2.1 checkpoint")
    ap.add_argument("--gdino", default="", help="override the Grounding DINO checkpoint")
    ap.add_argument("--yoloe", default="", help="override the YOLOE weights")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    ap.add_argument("--amp", action="store_true", help="fp16 autocast on the GPU (faster; default fp32)")
    ap.add_argument("--restart", action="store_true", help="recompute masks that already exist")
    args = ap.parse_args()

    rows = load_rows(args.index, args.subset, args.limit)
    outs = [args.out / mask_relpath(c, p) for c, p in zip(rows.cls, rows.img_path)]
    todo = [i for i, o in enumerate(outs) if args.restart or not o.exists()]
    torch, dev, ctx, use_amp = torch_setup(args.amp)
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    batch = args.batch or DEFAULT_BATCH[args.method]
    say(f"{len(rows)} images ({args.subset}), {len(rows) - len(todo)} masks already exist | method {args.method} | "
        f"prompts '{args.object_prompt}' / '{args.panel_prompt}' | {gpu}{' fp16' if use_amp else ' fp32'} | "
        f"batch {batch}")
    seg = {"sam3": Sam3Seg, "gdino_sam2": GdinoSam2, "yoloe": YoloeSeg, "gtbox_sam2": GtBoxSam2}[args.method](
        args, torch, dev, ctx)

    sub = rows.iloc[todo].reset_index(drop=True)
    prog, t0 = Progress(len(todo)), time.time()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as writer:
        pending = []
        for pos, imgs in batches(sub.img_path.tolist(), batch, args.workers):
            labs = oom_safe(seg, imgs, [sub.iloc[j] for j in pos])
            for j, lab in zip(pos, labs):
                pending.append(writer.submit(save_png, outs[todo[j]], lab))
            still = []
            for f in pending:
                if f.done():
                    f.result()            # re-raises a failed write
                else:
                    still.append(f)
            pending = still
            prog.step(len(pos))
        for f in pending:
            f.result()
    secs = time.time() - t0
    info = {"method": args.method, "weights": seg.name, "object_prompt": args.object_prompt,
            "panel_prompt": args.panel_prompt, "obj_thr": args.obj_thr, "panel_thr": args.panel_thr,
            "subset": args.subset, "images": len(rows), "processed_now": len(todo), "seconds": round(secs, 1),
            "img_per_s": round(len(todo) / secs, 2) if todo and secs > 0 else None, "gpu": gpu, "fp16": use_amp}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2))
    say(f"Done: {len(todo)} masks written to {args.out} in {secs / 60:.1f} min. "
        f"Score them with zs_eval_seg.py --masks {args.out}")


if __name__ == "__main__":
    main()
