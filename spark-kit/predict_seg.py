#!/usr/bin/env python3
"""
predict_seg.py  -  run a trained segmentation model and save one mask per image, at original resolution

  Test images (for the Codabench submission; adjust --format / --suffix to its rules once published):
    python predict_seg.py --ckpt $RUN/best.pt --images <unzipped segmentation test folder> --out $RUN/test_masks
  Validation images (to look at predictions next to the ground truth):
    python predict_seg.py --ckpt $RUN/best.pt --index $SCRATCH/CV/spark640/index.csv --subset val_small \
                          --out $RUN/val_masks

The checkpoint decides the input: a model trained with --native sees the original image unchanged; otherwise
the image is resized exactly like the training copies (INTER_AREA to --imgsz) and the scores are upsampled
back to the original size. A best.pt from seg_zoom.py holds two models and is recognised by itself.
--tta averages over flips. --min-panel N erases the solar panel of an image if it has fewer than N pixels. The arg-max label is saved as PNG (lossless):
  --format colour   black background, red (255,0,0) body, blue (0,0,255) panel - the encoding of the given masks
  --format index    single channel, 0 background / 1 body / 2 panel
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import IMG_EXT, resize_long  # noqa: E402
from train_seg import predict_scores, to_tensor  # noqa: E402

COLOURS_BGR = np.array([[0, 0, 0], [0, 0, 255], [255, 0, 0]], np.uint8)   # background, body (red), panel (blue)


class Images(torch.utils.data.Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = paths, size          # size 0 = keep the original resolution

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        bgr = cv2.imread(self.paths[i], cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"cannot read {self.paths[i]}")
        H, W = bgr.shape[:2]
        if self.size:
            bgr = resize_long(bgr, self.size, cv2.INTER_AREA)
        return to_tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), H, W, i


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path, help="folder of images (searched recursively)")
    src.add_argument("--index", type=Path, help="index.csv from prepare_data.py")
    ap.add_argument("--subset", default="val_small", choices=["val", "val_small"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, default=640, help="input size for models trained on resized copies")
    ap.add_argument("--tta", action="store_true", help="average over flips (4x slower)")
    ap.add_argument("--min-panel", type=int, default=-1, help="default: 0, or the value stored by seg_zoom.py")
    ap.add_argument("--format", default="colour", choices=["colour", "index"])
    ap.add_argument("--suffix", default="", help='appended to each image stem, e.g. "_layer"')
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    args = ap.parse_args()

    import segmentation_models_pytorch as smp

    if args.index:
        idx = pd.read_csv(args.index)
        sel = idx.val_small.astype(bool) if args.subset == "val_small" else idx.split == "val"
        paths = idx.loc[sel, "img_path"].tolist()
        # val file names repeat across classes, so keep the class folder in the output path
        rel = [os.path.join(c.replace(" ", "_"), Path(p).stem) for c, p in zip(idx.loc[sel, "cls"], paths)]
    else:
        paths = sorted(str(p) for p in args.images.rglob("*")
                       if p.suffix.lower() in IMG_EXT and not p.name.startswith("._"))
        rel = [Path(p).stem for p in paths]
    if not paths:
        raise SystemExit("No images found.")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    native = int(a.get("native", 0) or 0)
    zoom = ck.get("zoom")
    if zoom:
        import seg_zoom
        if "members" in ck:                             # several zoom models, from zoom_ensemble.py
            import zoom_ensemble
            first, members, zoom = zoom_ensemble.load_ensemble(ck, dev)
        else:
            first, second, zoom = seg_zoom.load(args.ckpt, dev)
    min_panel = args.min_panel if args.min_panel >= 0 else (zoom or {}).get("min_panel", 0)
    if not zoom:
        model = smp.create_model(a.get("arch", "unet"), encoder_name=a.get("encoder", "resnet34"),
                                 encoder_weights=None, classes=3)
        model.load_state_dict(ck["model"])
        model.to(dev).eval()
    loader = torch.utils.data.DataLoader(Images(paths, 0 if native else args.imgsz), batch_size=args.batch,
                                         num_workers=args.workers, pin_memory=dev.type == "cuda")
    print(f"{len(paths)} images | {args.ckpt} | input {'original resolution' if native else f'{args.imgsz} px'}"
          f"{' | zoom ' + str(zoom) if zoom else ''}{' | flip TTA' if args.tta else ''}"
          f"{f' | min panel {min_panel}' if min_panel else ''} | {dev} | writing {args.format} PNGs to {args.out}", flush=True)
    t0, done = time.time(), 0
    with torch.no_grad():
        for x, H, W, ids in loader:
            if zoom and "members" in ck:
                p1, ps = seg_zoom.many_stage(first, members, x.to(dev), amp, args.tta)
                scores = zoom_ensemble.blend(p1, ps, zoom["first_share"])
            elif zoom:
                scores = seg_zoom.mix(*seg_zoom.two_stage(first, second, x.to(dev), zoom["size"], amp, args.tta),
                                      zoom["weight"])
            else:
                scores = predict_scores(model, x.to(dev), amp, args.tta)
            for j in range(len(ids)):
                h, w = int(H[j]), int(W[j])
                s = scores[j:j + 1]
                if s.shape[-2:] != (h, w):
                    s = F.interpolate(s, size=(h, w), mode="bilinear", align_corners=False)
                lab = s.argmax(1)[0]
                if min_panel and int((lab == 2).sum()) < min_panel:
                    lab = torch.where(lab == 2, s[0, :2].argmax(0), lab)
                lab = lab.cpu().numpy().astype(np.uint8)
                out = args.out / f"{rel[int(ids[j])]}{args.suffix}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), COLOURS_BGR[lab] if args.format == "colour" else lab)
            done += len(ids)
            if done % 1000 < args.batch or done == len(paths):
                print(f"  {done}/{len(paths)} ({done / (time.time() - t0):.0f} img/s)", flush=True)
    print(f"Done: {done} masks in {args.out}")


if __name__ == "__main__":
    main()
