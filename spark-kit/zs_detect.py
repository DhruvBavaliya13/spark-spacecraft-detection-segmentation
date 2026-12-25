#!/usr/bin/env python3
"""
zs_detect.py  -  zero-shot spacecraft detection from a text prompt (no SPARK training at all)

    python zs_detect.py --model gdino --index $SCRATCH/CV/spark640/index.csv --subset val \
                        --prompts "spacecraft" --out $RUN/boxes.csv

Models (weights fetched once by fetch_zeroshot_weights.py):
  gdino   Grounding DINO base      open-set DETR detector fused with a BERT text encoder (ECCV 2024)
  owlv2   OWLv2 base               CLIP ViT with a box head per image patch (NeurIPS 2023)
  yoloe   YOLOE-26-L (Ultralytics) real-time open-vocabulary YOLO (ICCV 2025)
  sam3    SAM 3 detector           promptable concept segmentation (ICLR 2026); only its boxes are used here

--prompts takes one or more comma-separated phrases ("spacecraft, satellite"); boxes from all phrases are merged.
Every image is passed at its original resolution; each model's own processor resizes it.

Output: the --topk best boxes per image after class-agnostic NMS, original pixels, x-first:
    img_path, prompt, score, x0, y0, x1, y1, rank
No spacecraft class is predicted here: zs_eval_det.py scores the boxes class-agnostically, and
zs_classify.py --boxes adds a zero-shot class to every box for the full 10-class mAP.
A job killed by its time limit continues where it stopped when resubmitted (<out>.done lists finished images).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zs_common import (HF_MODELS, YOLOE_WEIGHTS, DoneLog, Progress, append_csv, batches, hf_load,  # noqa: E402
                       load_rows, nms_topk, oom_safe, say, split_prompts, torch_setup)

DEFAULT_BATCH = {"gdino": 4, "owlv2": 4, "yoloe": 32, "sam3": 2}   # small on purpose; out-of-memory batches are split automatically


def build(args, torch, dev, ctx):
    """Returns detect(images, prompts) -> per image a list of (boxes Nx4 tensor, scores N, prompt index N)."""
    name = args.weights or (YOLOE_WEIGHTS if args.model == "yoloe" else HF_MODELS[args.model])
    say(f"model {args.model}: {name}")

    if args.model == "gdino":
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        proc = hf_load(AutoProcessor.from_pretrained, name, "processor")
        model = hf_load(AutoModelForZeroShotObjectDetection.from_pretrained, name, "model").to(dev).eval()

        def detect(imgs, prompts):
            out_all = [[] for _ in imgs]
            for k, p in enumerate(prompts):        # one phrase per forward pass: no token-to-phrase ambiguity
                inp = proc(images=imgs, text=[p.lower() + "."] * len(imgs), return_tensors="pt").to(dev)
                with ctx():
                    out = model(**inp)
                res = proc.post_process_grounded_object_detection(
                    out, input_ids=inp["input_ids"], threshold=args.box_thr, text_threshold=0.0,
                    target_sizes=[im.shape[:2] for im in imgs])
                for i, r in enumerate(res):
                    b, s = r["boxes"].float().cpu(), r["scores"].float().cpu()
                    out_all[i].append((b, s, torch.full((len(s),), k)))
            return out_all
        return name, detect

    if args.model == "owlv2":
        from transformers import AutoProcessor, Owlv2ForObjectDetection
        proc = hf_load(AutoProcessor.from_pretrained, name, "processor")
        model = hf_load(Owlv2ForObjectDetection.from_pretrained, name, "model").to(dev).eval()

        max_len = int(getattr(model.config.text_config, "max_position_embeddings", 16))   # 16 tokens for OWLv2

        def detect(imgs, prompts):
            queries = [args.owl_template.format(p) for p in prompts]
            inp = proc(text=[queries] * len(imgs), images=imgs, return_tensors="pt", padding="max_length",
                       truncation=True, max_length=max_len).to(dev)
            with ctx():
                out = model(**inp)
            # OWLv2 pads every image to a square at the bottom/right, so boxes refer to the padded size
            sizes = [(max(im.shape[:2]),) * 2 for im in imgs]
            res = proc.post_process_grounded_object_detection(outputs=out, threshold=args.box_thr,
                                                              target_sizes=sizes, text_labels=[queries] * len(imgs))
            return [[(r["boxes"].float().cpu(), r["scores"].float().cpu(), r["labels"].cpu())] for r in res]
        return name, detect

    if args.model == "yoloe":
        from ultralytics import YOLOE
        model = YOLOE(name)
        state = {"prompts": None}

        def detect(imgs, prompts):
            if state["prompts"] != prompts:
                model.set_classes(prompts)          # text encoder (MobileCLIP) is cached by fetch_zeroshot_weights.py
                state["prompts"] = list(prompts)
            res = model.predict([np.ascontiguousarray(im[..., ::-1]) for im in imgs],  # Ultralytics wants BGR
                                imgsz=args.imgsz, conf=max(args.box_thr, 1e-4), max_det=max(3 * args.topk, 30),
                                half=args.amp and dev.type == "cuda", device=str(dev) if dev.type == "cpu" else 0,
                                verbose=False, batch=len(imgs))
            out = []
            for r in res:
                bx = r.boxes
                if bx is None or len(bx) == 0:
                    out.append([])
                    continue
                out.append([(bx.xyxy.float().cpu(), bx.conf.float().cpu(), bx.cls.long().cpu())])
            return out
        return name, detect

    if args.model == "sam3":
        from transformers import Sam3Model, Sam3Processor
        proc = hf_load(Sam3Processor.from_pretrained, name, "processor")
        model = hf_load(Sam3Model.from_pretrained, name, "model").to(dev).eval()

        def detect(imgs, prompts):
            ii = proc(images=imgs, return_tensors="pt")
            with ctx():
                vis = model.get_vision_features(pixel_values=ii["pixel_values"].to(dev))
            out_all = [[] for _ in imgs]
            for k, p in enumerate(prompts):         # the image encoder runs once for all phrases
                t = proc(text=[p] * len(imgs), return_tensors="pt").to(dev)
                with ctx():
                    out = model(vision_embeds=vis, input_ids=t["input_ids"], attention_mask=t["attention_mask"])
                scores = out.pred_logits.float().sigmoid()
                if getattr(out, "presence_logits", None) is not None:
                    scores = scores * out.presence_logits.float().sigmoid()
                for i, im in enumerate(imgs):
                    H, W = im.shape[:2]
                    b = out.pred_boxes[i].float().cpu() * torch.tensor([W, H, W, H], dtype=torch.float32)
                    s = scores[i].cpu()
                    keep = s >= args.box_thr
                    out_all[i].append((b[keep], s[keep], torch.full((int(keep.sum()),), k)))
            return out_all
        return name, detect

    raise SystemExit(f"unknown --model {args.model}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["gdino", "owlv2", "yoloe", "sam3"])
    ap.add_argument("--weights", default="", help="override the checkpoint (Hugging Face id, local folder or .pt)")
    ap.add_argument("--index", required=True, type=Path, help="index.csv written by prepare_data.py")
    ap.add_argument("--subset", default="val", choices=["val", "val_small", "train"])
    ap.add_argument("--limit", type=int, default=0, help="only ~N images, the same number per class (quick tests)")
    ap.add_argument("--prompts", default="spacecraft", help='comma-separated phrases, e.g. "spacecraft, satellite"')
    ap.add_argument("--owl-template", default="a photo of a {}", help="OWLv2 query template")
    ap.add_argument("--out", required=True, type=Path, help="CSV of boxes")
    ap.add_argument("--topk", type=int, default=10, help="boxes kept per image (default 10, like predict_det.py)")
    ap.add_argument("--box-thr", type=float, default=0.0, help="minimum score kept (low on purpose, for mAP)")
    ap.add_argument("--nms", type=float, default=0.5, help="IoU for class-agnostic NMS across prompts; 1 = off")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLOE inference size (the others use their processor)")
    ap.add_argument("--batch", type=int, default=0, help="images per forward pass (default depends on the model)")
    ap.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    ap.add_argument("--amp", action="store_true", help="fp16 autocast on the GPU (faster; default fp32)")
    ap.add_argument("--restart", action="store_true", help="ignore an earlier partial run of the same --out")
    args = ap.parse_args()

    prompts = split_prompts(args.prompts)
    if not prompts:
        raise SystemExit("--prompts is empty")
    rows = load_rows(args.index, args.subset, args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.restart and args.out.exists():
        args.out.unlink()
    done = DoneLog(f"{args.out}.done", restart=args.restart)
    todo = rows[~rows.img_path.isin(done.done)].reset_index(drop=True)
    torch, dev, ctx, use_amp = torch_setup(args.amp)
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    batch = args.batch or DEFAULT_BATCH[args.model]
    say(f"{len(rows)} images ({args.subset}), {len(rows) - len(todo)} already done | prompts {prompts} | "
        f"{gpu}{' fp16' if use_amp else ' fp32'} | batch {batch}")
    name, detect = build(args, torch, dev, ctx)

    paths = todo.img_path.tolist()
    prog, t0, n_boxes = Progress(len(paths)), time.time(), 0
    with torch.inference_mode():
        for pos, imgs in batches(paths, batch, args.workers):
            dets = oom_safe(lambda im, _: detect(im, prompts), imgs, pos)
            out = []
            for j, im, parts in zip(pos, imgs, dets):
                H, W = im.shape[:2]
                parts = [p for p in parts if len(p[1])]
                if not parts:
                    continue
                b = torch.cat([p[0] for p in parts]).reshape(-1, 4)
                s = torch.cat([p[1] for p in parts]).reshape(-1)
                lab = torch.cat([p[2] for p in parts]).reshape(-1).long()
                b[:, [0, 2]] = b[:, [0, 2]].clamp(0, W)
                b[:, [1, 3]] = b[:, [1, 3]].clamp(0, H)
                ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
                b, s, lab = b[ok], s[ok], lab[ok]
                keep = nms_topk(b, s, args.nms, args.topk)
                for r, q in enumerate(keep.tolist()):
                    x0, y0, x1, y1 = b[q].tolist()
                    out.append((paths[j], prompts[int(lab[q])] if 0 <= int(lab[q]) < len(prompts) else "",
                                round(float(s[q]), 6), round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2), r))
            if out:
                append_csv(pd.DataFrame(out, columns=["img_path", "prompt", "score", "x0", "y0", "x1", "y1", "rank"]),
                           args.out)
                n_boxes += len(out)
            done.add([paths[j] for j in pos])
            prog.step(len(pos))

    secs = time.time() - t0
    info = {"model": args.model, "weights": name, "prompts": prompts, "subset": args.subset, "images": len(rows),
            "processed_now": len(paths), "seconds": round(secs, 1),
            "img_per_s": round(len(paths) / secs, 2) if secs > 0 and paths else None, "gpu": gpu,
            "fp16": use_amp, "topk": args.topk, "box_thr": args.box_thr, "nms": args.nms}
    Path(f"{args.out}.json").write_text(json.dumps(info, indent=2))
    n_img = pd.read_csv(args.out).img_path.nunique() if args.out.exists() else 0
    say(f"Done: {n_boxes} boxes written this run; {n_img}/{len(rows)} images have at least one box -> {args.out}")


if __name__ == "__main__":
    main()
