#!/usr/bin/env python3
"""
predict_det.py  -  run a trained YOLO detector on validation or test images

  Validation (then score it with eval_det.py):
    python predict_det.py --weights $RUN/weights/best.pt --index $SCRATCH/CV/spark640/index.csv \
                          --subset val --out $RUN/preds_val.csv
  Test images (for the Codabench submission, once its format is known):
    python predict_det.py --weights $RUN/weights/best.pt --images <unzipped detection test folder> \
                          --out $RUN/preds_test.csv

Every original image is resized exactly as prepare_data.py resized the training images (INTER_AREA), so training
and inference see identical preprocessing. The size is the one the model was trained at, read from its weights file
(640 for det_yolo26s_640, 1024 for det_yolo26s_1024); --imgsz overrides it. Output: one row per box, top --topk
boxes per image, in original pixels, x-first: img_path, image, cls, cls_id, score, x0, y0, x1, y1, rank.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2  # type: ignore[import-untyped]
import numpy as np  # type: ignore[import-untyped]
import pandas as pd  # type: ignore[import-untyped]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import CLASSES, IMG_EXT, resize_long  # noqa: E402


def load(path, size):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return resize_long(img, size, cv2.INTER_AREA), img.shape[1], img.shape[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--index", type=Path, help="index.csv from prepare_data.py (validation images)")
    src.add_argument("--images", type=Path, help="folder of test images (searched recursively)")
    ap.add_argument("--subset", default="val", choices=["val", "val_small", "train"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, default=0, help="input size (default 0 = the model's own training size)")
    ap.add_argument("--topk", type=int, default=10, help="boxes kept per image (default 10)")
    ap.add_argument("--conf", type=float, default=0.001, help="minimum score kept (low on purpose, for mAP)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()

    import torch  # pyright: ignore[reportMissingImports]
    from ultralytics import YOLO  # pyright: ignore[reportMissingImports]

    if args.index:
        idx = pd.read_csv(args.index)
        sel = idx.val_small.astype(bool) if args.subset == "val_small" else idx.split == args.subset
        paths = idx.loc[sel, "img_path"].tolist()
    else:
        paths = sorted(str(p) for p in args.images.rglob("*")
                       if p.suffix.lower() in IMG_EXT and not p.name.startswith("._"))
    if not paths:
        raise SystemExit("No images found.")

    model = YOLO(args.weights)
    if not args.imgsz:                                    # the size this model was trained at
        trained = model.overrides.get("imgsz") or 640
        args.imgsz = int(max(trained) if isinstance(trained, (list, tuple)) else trained)
    names = model.names
    if [names[i] for i in sorted(names)] != CLASSES:
        print(f"!! Model class names {names} differ from the official order; the cls column uses model names.")
    print(f"{len(paths)} images | model {args.weights} | imgsz {args.imgsz} | top-{args.topk} | "
          f"{'GPU' if torch.cuda.is_available() else 'CPU'}", flush=True)

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        batches = [paths[i:i + args.batch] for i in range(0, len(paths), args.batch)]
        nxt = pool.map(lambda p: load(p, args.imgsz), batches[0]) if batches else []
        for b, batch in enumerate(batches):
            loaded = list(nxt)
            if b + 1 < len(batches):                      # prefetch the next batch while the GPU works
                nxt = pool.map(lambda p: load(p, args.imgsz), batches[b + 1])
            imgs = [x[0] for x in loaded]
            res = model.predict(imgs, imgsz=args.imgsz, conf=args.conf, max_det=args.topk,
                                verbose=False, batch=len(imgs))
            for p, (img, W, H), r in zip(batch, loaded, res):
                bx = r.boxes
                if bx is None or len(bx) == 0:
                    continue
                xyxy = bx.xyxy.cpu().numpy().astype(float)
                sx, sy = W / img.shape[1], H / img.shape[0]
                xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]] * sx, 0, W)
                xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]] * sy, 0, H)
                conf, cls = bx.conf.cpu().numpy(), bx.cls.cpu().numpy().astype(int)
                order = np.argsort(-conf)[: args.topk]
                for rank, j in enumerate(order):
                    rows.append((p, os.path.basename(p), names[cls[j]], int(cls[j]), float(conf[j]),
                                 *[round(float(v), 2) for v in xyxy[j]], rank))
            if (b + 1) % 50 == 0 or b + 1 == len(batches):
                done = min((b + 1) * args.batch, len(paths))
                print(f"  {done}/{len(paths)} images ({done / (time.time() - t0):.0f}/s)", flush=True)

    out = pd.DataFrame(rows, columns=["img_path", "image", "cls", "cls_id", "score", "x0", "y0", "x1", "y1", "rank"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    missing = len(paths) - out.img_path.nunique()
    print(f"Wrote {len(out)} boxes for {out.img_path.nunique()} images to {args.out}"
          + (f"  (!! {missing} images without any box)" if missing else ""))


if __name__ == "__main__":
    main()
