#!/usr/bin/env python3
"""
zs_testset.py  -  glue between the zero-shot scripts and make_submission.py for the Codabench test sets

The zero-shot scripts (zs_detect.py, zs_classify.py, zs_segment.py) read their images from an index CSV made by
prepare_data.py. The test sets have no index and no labels, so this script:

  index    lists a test folder into a label-free index the zero-shot scripts accept unchanged
               python zs_testset.py index --images <test folder> --out index_test.csv
           columns: img_path, image, cls = "test", split = "val", val_small = 0.
           Deliberately no box, class-id or mask columns: if any script tried to use ground truth on the
           test set it would stop with an error instead of silently using fake labels.

  colour   turns zs_segment.py's single-channel 0/1/2 masks (<masks>/test/<stem>.png) into the colour masks
           (black background, red body, blue panel, lossless PNG) that make_submission.py hands to the course's
           submission.py, which reads red = body and blue = panel.
               python zs_testset.py colour --index index_seg.csv --masks <zs masks> --out <colour masks>
           Every mask is decoded again and compared with its source; a missing mask stops the job.

  note     adds the zero-shot settings to the manifest.json written by make_submission.py export
           (the manifest is not part of the zip, so the zip and its md5 do not change).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
# BGR as written by cv2, same table as predict_seg.py --format colour: 0 black, 1 red (body), 2 blue (panel)
COLOUR_BGR = np.array([[0, 0, 0], [0, 0, 255], [255, 0, 0]], np.uint8)
TEST_CLS = "test"


def say(msg=""):
    print(msg, file=sys.stderr, flush=True)


def list_images(folder):
    """Same selection as make_submission.py: recursive, image extensions, no macOS '._' files."""
    return sorted((p for p in Path(folder).rglob("*")
                   if p.is_file() and p.suffix.lower() in IMG_EXT and not p.name.startswith("._")),
                  key=lambda p: p.name)


def zs_mask_path(masks, img_path):
    """zs_segment.py layout (zs_common.mask_relpath): <masks>/<cls folder>/<image stem>.png"""
    return Path(masks) / TEST_CLS / (Path(img_path).stem + ".png")


# ---------------------------------------------------------------------------------------------- index
def cmd_index(a):
    import pandas as pd
    imgs = list_images(a.images)
    if not imgs:
        raise SystemExit(f"!! No images in {a.images}")
    stems = {}
    for p in imgs:
        if p.stem in stems:
            raise SystemExit(f"!! Two test images share the name {p.stem}: {stems[p.stem]} and {p}")
        stems[p.stem] = p
    df = pd.DataFrame({"img_path": [str(p.resolve()) for p in imgs], "image": [p.name for p in imgs],
                       "cls": TEST_CLS, "split": "val", "val_small": 0})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    say(f"   {len(df)} test images from {a.images} -> {a.out}")
    print(len(df))


# --------------------------------------------------------------------------------------------- colour
def _colour_one(task):
    import cv2
    cv2.setNumThreads(1)
    img_path, src, dst = task
    lab = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if lab is None:
        return img_path, "missing", 0
    if lab.ndim == 3:                                  # already colour: decode by nearest colour first
        b, r = lab[..., 0].astype(np.int16), lab[..., 2].astype(np.int16)
        fg = np.maximum(r, b) > 127
        lab2 = np.zeros(lab.shape[:2], np.uint8)
        lab2[fg & (r >= b)] = 1
        lab2[fg & (r < b)] = 2
        lab = lab2
    lab = lab.astype(np.uint8)
    if lab.max() > 2:
        return img_path, f"values up to {lab.max()} (expected 0/1/2)", 0
    from PIL import Image
    with Image.open(img_path) as im:
        W, H = im.size
    resized = 0
    if lab.shape != (H, W):
        lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
        resized = 1
    tmp = Path(dst).with_name(Path(dst).stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), COLOUR_BGR[lab]):
        return img_path, "cannot write", 0
    back = cv2.imread(str(tmp), cv2.IMREAD_COLOR)        # lossless round trip check
    if back is None or not np.array_equal(back, COLOUR_BGR[lab]):
        return img_path, "colour PNG does not decode back to the same mask", 0
    os.replace(tmp, dst)
    counts = np.bincount(lab.ravel(), minlength=3)
    return img_path, None, (resized, int(counts[1] > 0), int(counts[2] > 0))


def cmd_colour(a):
    import pandas as pd
    rows = pd.read_csv(a.index)
    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.out.glob("*.tmp.png"):
        p.unlink()
    tasks = [(r.img_path, zs_mask_path(a.masks, r.img_path), a.out / (Path(r.img_path).stem + ".png"))
             for r in rows.itertuples()]
    stale = {p.name for p in a.out.glob("*.png")} - {t[2].name for t in tasks}
    for n in stale:                                    # a folder that is not ours would get extra masks
        (a.out / n).unlink()
    bad, resized, with_body, with_panel = [], 0, 0, 0
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for img_path, err, info in ex.map(_colour_one, tasks, chunksize=32):
            if err:
                bad.append((Path(img_path).name, err))
            else:
                resized += info[0]
                with_body += info[1]
                with_panel += info[2]
    if bad:
        miss = [b for b in bad if b[1] == "missing"]
        say(f"!! {len(bad)} of {len(tasks)} masks could not be converted ({len(miss)} missing), e.g. {bad[:3]}")
        if miss:
            say("   zs_segment.py did not finish: submit the job again, it continues where it stopped.")
        raise SystemExit(1)
    n = len(tasks)
    say(f"   {n} colour masks in {a.out} | spacecraft found in {with_body}/{n} | panel in {with_panel}/{n} "
        f"(validation labels: panel in ~80% of images)" + (f" | {resized} resized to the image size" if resized else ""))


# ----------------------------------------------------------------------------------------------- note
def cmd_note(a):
    p = a.out / "manifest.json"
    if not p.exists():
        raise SystemExit(f"!! {p} not found (did the export run?)")
    m = json.loads(p.read_text())
    m["zero_shot"] = json.loads(a.settings)
    m["validation_reference"] = ("Zero-shot submission: nothing was trained on SPARK. Validation numbers for these "
                                 "settings are in $SCRATCH/CV/runs/zeroshot_results.md (python zs_compare.py).")
    p.write_text(json.dumps(m, indent=2))
    say(f"   zero-shot settings recorded in {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index")
    s.add_argument("--images", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s = sub.add_parser("colour")
    s.add_argument("--index", required=True, type=Path)
    s.add_argument("--masks", required=True, type=Path, help="zs_segment.py --out folder")
    s.add_argument("--out", required=True, type=Path, help="folder for the colour masks (only these files)")
    s.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    s = sub.add_parser("note")
    s.add_argument("--out", required=True, type=Path, help="the export's --out folder")
    s.add_argument("--settings", required=True, help="JSON with the zero-shot settings")
    a = ap.parse_args()
    {"index": cmd_index, "colour": cmd_colour, "note": cmd_note}[a.cmd](a)


if __name__ == "__main__":
    main()
