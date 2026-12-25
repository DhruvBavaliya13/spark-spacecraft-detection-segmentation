#!/usr/bin/env python3
"""
inspect_labels.py  -  contact sheet of the images where the official box and the mask disagree most

    python inspect_labels.py --root $SCRATCH/CV/spark640 --cls LisaPathfinder --n 24 --out lisa_worst.jpg

Uses index.csv from prepare_data.py: for every image of the class it compares the CSV box with the tight box
around the mask's body + panel pixels, and draws the --n images with the lowest IoU between the two:
  green  = official CSV box          orange = tight box around the mask
  red / blue overlay = body / panel pixels of the mask
Each title shows split, image name, IoU, and how many separate blobs the mask has (2+ blobs means the mask
marks several disconnected regions). It also prints how common the disagreement is. Light enough for the
access node: it only reads --n original images. Open the .jpg in VS Code to view it.
"""
import argparse
import sys
from pathlib import Path

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import box_iou, canon_class, read_mask  # noqa: E402

TILE = 300


def tile(row, iou):
    img, lab = cv2.imread(row.img_path, cv2.IMREAD_COLOR), read_mask(row.mask_path)
    n_blobs = cv2.connectedComponentsWithStats((lab > 0).astype(np.uint8), connectivity=8)[2][1:, 4]
    n_blobs = int((n_blobs >= 20).sum())                       # ignore specks under 20 px
    s = TILE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = img.astype(np.float32)
    for k, colour in ((1, (60, 60, 255)), (2, (255, 120, 60))):
        out[lab == k] = 0.5 * out[lab == k] + 0.5 * np.array(colour, np.float32)
    out = out.astype(np.uint8)
    for (x0, y0, x1, y1), colour, w in (((row.tx0, row.ty0, row.tx1, row.ty1), (0, 165, 255), 1),
                                         ((row.x0, row.y0, row.x1, row.y1), (60, 220, 60), 2)):
        cv2.rectangle(out, (int(x0 * s), int(y0 * s)), (int(x1 * s) - 1, int(y1 * s) - 1), colour, w)
    canvas = np.zeros((TILE + 34, TILE, 3), np.uint8)
    canvas[34:34 + out.shape[0], :out.shape[1]] = out
    cv2.putText(canvas, f"{row.split} {Path(row.image).stem}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"IoU {iou:.2f} | mask blobs {n_blobs}", (4, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas, n_blobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="output folder of prepare_data.py")
    ap.add_argument("--cls", default="LisaPathfinder")
    ap.add_argument("--split", default="all", choices=["all", "train", "val"])
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", type=Path, default=Path("label_check.jpg"))
    args = ap.parse_args()

    idx = pd.read_csv(args.root / "index.csv")
    cls = canon_class(args.cls)
    d = idx[(idx.cls == cls) & idx.tx0.notna()]
    if args.split != "all":
        d = d[d.split == args.split]
    if d.empty:
        raise SystemExit(f"No images for class {cls!r}")
    g = d[["x0", "y0", "x1", "y1"]].to_numpy(float)
    t = d[["tx0", "ty0", "tx1", "ty1"]].to_numpy(float)
    iou = box_iou(g, t)
    cuts = ((t[:, 0] < g[:, 0]) | (t[:, 1] < g[:, 1]) | (t[:, 2] > g[:, 2]) | (t[:, 3] > g[:, 3]))
    area_ratio = ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])) / np.maximum(1, (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1]))
    print(f"{cls}: {len(d)} images | IoU(box, mask extent) mean {iou.mean():.3f}, median {np.median(iou):.3f}")
    print(f"  IoU < 0.9: {(iou < 0.9).mean():.1%} | IoU < 0.5: {(iou < 0.5).mean():.1%} | "
          f"box cuts into the masked object: {cuts.mean():.1%}")
    if cuts.any():
        print(f"  where it cuts in, the box covers a median {np.median(area_ratio[cuts]):.0%} of the mask's "
              f"extent (train {cuts[d.split.to_numpy() == 'train'].mean():.1%}, "
              f"val {cuts[d.split.to_numpy() == 'val'].mean():.1%} of images)")

    order = np.argsort(iou)[: args.n]
    tiles, blobs = [], []
    for j in order:
        tl, nb = tile(d.iloc[j], iou[j])
        tiles.append(tl)
        blobs.append(nb)
    print(f"  shown: the {len(order)} lowest-IoU images; masks with 2+ blobs among them: "
          f"{sum(b >= 2 for b in blobs)} of {len(blobs)}")
    cols = 6
    rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    legend = np.zeros((26, sheet.shape[1], 3), np.uint8)
    cv2.putText(legend, "green = official CSV box   orange = box around the mask   red/blue = body/panel pixels",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(args.out), np.vstack([legend, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Saved {args.out.resolve()}")


if __name__ == "__main__":
    main()
