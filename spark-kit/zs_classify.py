#!/usr/bin/env python3
"""
zs_classify.py  -  zero-shot spacecraft classification with CLIP or SigLIP 2 (no SPARK training)

Two uses:
  1) Classification alone, on the ground-truth box crops, plus an optional few-shot linear probe:
       python zs_classify.py --model clip --index $ROOT/index.csv --subset val --names readable \
                             --fewshot 1,10,100 --out $RUN/cls_val.csv
  2) Full zero-shot detection: give every box from zs_detect.py a class, then score it with zs_eval_det.py:
       python zs_classify.py --model clip --index $ROOT/index.csv --subset val \
                             --boxes $RUN/boxes.csv --out $RUN/boxes_classified.csv

Crops: the box plus a --pad margin, padded to a square with the image background, so the model sees the whole
spacecraft (CLIP-style processors centre-crop otherwise). Text: every class name from zs_class_names.json
(--names raw = the dataset's names, readable = public mission names) inside several templates; the template
embeddings are averaged (prompt ensembling, as in the CLIP paper).
Few-shot linear probe (--fewshot k1,k2,...): logistic regression on the frozen image embeddings of k train crops
per class; it shows how many labelled images a frozen foundation model needs to close the gap.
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zs_common import (HERE, HF_MODELS, Progress, feats, hf_load, load_rows, read_rgb, say,  # noqa: E402
                       torch_setup, write_summary)
from spark_data import CLASSES  # noqa: E402


def crop_square(img, box, pad, max_side=448):
    """Box (x0, y0, x1, y1) plus a margin, as a square; outside the image is filled with the background colour."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]
    side = max(x1 - x0, y1 - y0, 2.0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    S = max(2, int(round(side)))
    X0, Y0 = int(round(cx - S / 2)), int(round(cy - S / 2))
    fill = np.median(img[::16, ::16].reshape(-1, 3), axis=0).astype(np.uint8)
    out = np.empty((S, S, 3), np.uint8)
    out[:] = fill
    sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X0 + S, W), min(Y0 + S, H)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = img[sy0:sy1, sx0:sx1]
    if S > max_side:                     # the models see 224-384 px anyway; keeps memory small
        out = cv2.resize(out, (max_side, max_side), interpolation=cv2.INTER_AREA)
    return out


class Embedder:
    def __init__(self, args, torch, dev, ctx):
        from transformers import AutoModel, AutoProcessor
        self.torch, self.dev, self.ctx = torch, dev, ctx
        self.name = args.weights or HF_MODELS[args.model]
        self.proc = hf_load(AutoProcessor.from_pretrained, self.name, "processor")
        self.model = hf_load(AutoModel.from_pretrained, self.name, "model").to(dev).eval()
        self.siglip = "siglip" in str(getattr(self.model.config, "model_type", "")).lower()
        ls = getattr(self.model, "logit_scale", None)
        self.scale = float(ls.exp()) if ls is not None else 100.0

    def images(self, crops, batch):
        F = self.torch.nn.functional
        out = []
        for i in range(0, len(crops), batch):
            px = self.proc(images=crops[i:i + batch], return_tensors="pt")["pixel_values"].to(self.dev)
            with self.ctx():
                e = feats(self.model.get_image_features(pixel_values=px)).float()
            out.append(F.normalize(e, dim=-1).cpu())
        return self.torch.cat(out).numpy() if out else np.zeros((0, 1), np.float32)

    def classes(self, names, templates):
        F = self.torch.nn.functional
        rows = []
        for c in CLASSES:
            texts = [t.format(names[c]) for t in templates]
            if self.siglip:      # SigLIP 2 was trained on lower-case text padded to 64 tokens
                tok = self.proc(text=[x.lower() for x in texts], padding="max_length", max_length=64,
                                return_tensors="pt")
            else:
                tok = self.proc(text=texts, padding=True, return_tensors="pt")
            tok = {k: v.to(self.dev) for k, v in tok.items() if k in ("input_ids", "attention_mask")}
            with self.ctx():
                e = feats(self.model.get_text_features(**tok)).float()
            rows.append(F.normalize(F.normalize(e, dim=-1).mean(0), dim=0).cpu())
        return self.torch.stack(rows).numpy()            # (10, D)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def embed_rows(emb, rows, boxes_of, args, what):
    """Read each image once, crop its boxes, embed. Returns (embeddings, owner row position per crop)."""
    paths = rows.img_path.tolist()
    crops_all, owner, embs = [], [], []
    prog = Progress(len(paths), every=2000)
    say(f"Embedding {what} ...")

    def load(j):
        img = read_rgb(paths[j])
        return [crop_square(img, b, args.pad) for b in boxes_of(j)]

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        step = 64
        for s in range(0, len(paths), step):
            ids = list(range(s, min(s + step, len(paths))))
            for j, crops in zip(ids, pool.map(load, ids)):
                crops_all.extend(crops)
                owner.extend([j] * len(crops))
            embs.append(emb.images(crops_all, args.batch))
            crops_all = []
            prog.step(len(ids))
    e = np.concatenate([x for x in embs if len(x)]) if embs else np.zeros((0, 1), np.float32)
    return e, np.asarray(owner, int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="clip", choices=["clip", "siglip2"])
    ap.add_argument("--weights", default="", help="override the checkpoint (Hugging Face id or local folder)")
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--subset", default="val", choices=["val", "val_small"])
    ap.add_argument("--limit", type=int, default=0, help="only ~N images, the same number per class (quick tests)")
    ap.add_argument("--out", required=True, type=Path, help="per-image CSV (GT crops) or classified boxes (--boxes)")
    ap.add_argument("--names", default="readable", help="name set in zs_class_names.json (raw | readable | ...)")
    ap.add_argument("--names-file", type=Path, default=HERE / "zs_class_names.json")
    ap.add_argument("--boxes", type=Path, help="boxes CSV from zs_detect.py: classify every box instead of GT crops")
    ap.add_argument("--per-image", type=int, default=10, help="--boxes: best boxes per image to classify")
    ap.add_argument("--cls-topk", type=int, default=3, help="--boxes: classes written per box (score = box x class)")
    ap.add_argument("--pad", type=float, default=0.05, help="margin around each box, as a fraction of its long side")
    ap.add_argument("--fewshot", default="", help='e.g. "1,10,100": linear probe with k train crops per class')
    ap.add_argument("--probe-repeats", type=int, default=3, help="random draws of the k train images")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    ap.add_argument("--amp", action="store_true", help="fp16 autocast on the GPU")
    ap.add_argument("--name", default="", help="label for zs_report.py (default: model + names)")
    args = ap.parse_args()

    spec = json.loads(args.names_file.read_text())
    if args.names not in spec:
        raise SystemExit(f"--names {args.names} not in {args.names_file} (has {[k for k in spec if k[0] != '_']})")
    names, templates = spec[args.names], spec.get("templates", ["a photo of the {}."])
    missing = [c for c in CLASSES if c not in names]
    if missing:
        raise SystemExit(f"{args.names_file}: no text for {missing}")

    rows = load_rows(args.index, args.subset, args.limit)
    torch, dev, ctx, use_amp = torch_setup(args.amp)
    emb = Embedder(args, torch, dev, ctx)
    label = args.name or f"{args.model} ({args.names} names)"
    say(f"{len(rows)} images ({args.subset}) | {emb.name} | names '{args.names}' x {len(templates)} templates | "
        f"{torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with torch.inference_mode():
        txt = emb.classes(names, templates)

        # ------------------------------------------------------------- 2) classify detector boxes
        if args.boxes:
            bx = pd.read_csv(args.boxes).sort_values(["img_path", "score"], ascending=[True, False])
            bx = bx[bx.img_path.isin(set(rows.img_path))]
            bx = bx.groupby("img_path", sort=False).head(args.per_image)
            rows = rows[rows.img_path.isin(set(bx.img_path))].reset_index(drop=True)
            groups = {p: g for p, g in bx.groupby("img_path", sort=False)}
            e, owner = embed_rows(emb, rows, lambda j: groups[rows.img_path[j]][["x0", "y0", "x1", "y1"]].to_numpy(),
                                  args, f"{len(bx)} boxes on {len(rows)} images")
            prob = softmax(emb.scale * e @ txt.T)
            flat = pd.concat([groups[p] for p in rows.img_path], ignore_index=True)   # same order as the crops
            out = []
            top = np.argsort(-prob, axis=1)[:, :args.cls_topk]
            for i, r in enumerate(flat.itertuples(index=False)):
                for c in top[i]:
                    out.append((r.img_path, CLASSES[c], float(r.score) * float(prob[i, c]), r.x0, r.y0, r.x1, r.y1,
                                float(r.score), float(prob[i, c])))
            pd.DataFrame(out, columns=["img_path", "cls", "score", "x0", "y0", "x1", "y1", "det_score",
                                       "cls_prob"]).to_csv(args.out, index=False)
            say(f"Wrote {len(out)} class-scored boxes to {args.out} ({time.time() - t0:.0f}s). "
                f"Score them with: python zs_eval_det.py --preds {args.out} --mode classified ...")
            return

        # ------------------------------------------------------------- 1) ground-truth crops
        e, owner = embed_rows(emb, rows, lambda j: [rows.loc[j, ["x0", "y0", "x1", "y1"]].to_numpy(float)], args,
                              "ground-truth crops")
        prob = softmax(emb.scale * e @ txt.T)
        pred = prob.argmax(1)
        truth = rows.cls_id.to_numpy(int)
        per = rows[["img_path", "cls"]].copy()
        per["pred"] = [CLASSES[k] for k in pred]
        per["prob"] = prob.max(1).round(4)
        per["correct"] = pred == truth
        for k, c in enumerate(CLASSES):
            per[f"p_{c}"] = prob[:, k].round(4)
        per.to_csv(args.out, index=False)
        stem = args.out.with_name(args.out.stem)
        np.savez_compressed(f"{stem}_emb.npz", emb=e.astype(np.float16), img_path=rows.img_path.to_numpy())
        acc = float((pred == truth).mean())
        per_cls = per.groupby("cls").correct.mean().reindex(CLASSES)
        conf = pd.crosstab(per.cls, per.pred).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        conf.to_csv(f"{stem}_confusion.csv")
        say(f"\nZero-shot top-1 accuracy on {len(per)} ground-truth crops: {acc:.4f}  (chance = 0.1000)")
        say("Per class:\n" + per_cls.round(4).to_string())
        say("Confusion (rows = true, columns = predicted):\n" + conf.to_string())

        # ------------------------------------------------------------- few-shot linear probe
        probe = {}
        ks = sorted({int(k) for k in args.fewshot.split(",") if k.strip()})
        if ks:
            from sklearn.linear_model import LogisticRegression
            idx = pd.read_csv(args.index)
            train = idx[idx.split == "train"].reset_index(drop=True)
            rng = np.random.default_rng(0)
            draws = []
            for rep in range(args.probe_repeats):
                pick = []
                for c in CLASSES:
                    ids = train.index[train.cls == c].to_numpy()
                    pick.append(rng.choice(ids, size=min(max(ks), len(ids)), replace=False))
                draws.append(pick)
            need = sorted({int(i) for d in draws for p in d for i in p})
            sub = train.loc[need].reset_index()
            te, towner = embed_rows(emb, sub, lambda j: [sub.loc[j, ["x0", "y0", "x1", "y1"]].to_numpy(float)],
                                    args, f"{len(sub)} train crops for the linear probe")
            pos = {int(i): k for k, i in enumerate(sub["index"])}
            for k in ks:
                accs = []
                for d in draws:
                    ids = [pos[int(i)] for p in d for i in p[:k]]
                    clf = LogisticRegression(max_iter=5000, C=1.0)
                    clf.fit(te[ids], sub.cls_id.to_numpy(int)[ids])
                    accs.append(float((clf.predict(e) == truth).mean()))
                probe[k] = {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "runs": accs}
                say(f"  linear probe, {k:>4} train images per class: accuracy {np.mean(accs):.4f} "
                    f"+- {np.std(accs):.4f} ({len(accs)} draws)")

    metrics = {"accuracy": acc, **{f"acc_{c}": float(v) for c, v in per_cls.items()},
               **{f"probe_{k}shot": v["mean"] for k, v in probe.items()}}
    write_summary(f"{stem}_summary.json", "cls", label, args.subset, metrics, model=emb.name,
                  names=args.names, templates=templates, probe=probe, seconds=round(time.time() - t0, 1))
    say(f"Wrote {args.out}, {stem}_confusion.csv and {stem}_summary.json")


if __name__ == "__main__":
    main()
