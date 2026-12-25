#!/usr/bin/env python3
"""
prep_1024.py  -  the 1024 px dataset for YOLO, made of links: takes seconds, copies nothing

    python prep_1024.py --src $SCRATCH/CV/spark640 --out $SCRATCH/CV/spark1024

(train_det_1024.sbatch runs this by itself.)

The original SPARK images already are 1024 x 1024 px; spark640 holds the 640 px copies and the label files.
YOLO labels are fractions of the image (0-1), so the same label files are right at any resolution. Written to --out:
  images/<class>/<split>   link to the folder with the ORIGINAL 1024 px images
  labels/<class>/<split>   link to spark640/labels/<class>/<split>
  train.txt  val.txt  val_small.txt  spark1024.yaml      the same image lists and classes as for the 640 px run
Because the labels are links, corrected labels that apply_new_labels.py writes into spark640 are used here
automatically. Nothing in spark640 or in the dataset is changed.

Before finishing it checks that every image and label file is there, and that label files agree with the boxes in
index.csv. Exit code 1 = something is wrong (the message says what).
"""
import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np  # pyright: ignore[reportMissingImports]
import pandas as pd  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_data import CLASSES, safe_dir  # noqa: E402

BOX = ["x0", "y0", "x1", "y1"]


def path_dir(path: str) -> str:
    return os.path.dirname(path)


def path_name(path: str) -> str:
    return os.path.basename(path)


def path_stem(path: str) -> str:
    return os.path.splitext(path)[0]


def image_label_path(path: str) -> str:
    return "/labels/".join(path.rsplit("/images/", 1)).rsplit(".", 1)[0] + ".txt"


# ------------------------------------------------------------------------------------ label version
def label_version(src):
    """1 = the labels the project started with; +1 for every corrected set applied with apply_new_labels.py."""
    done = [p for p in Path(src).glob("backup_labels_*")
            if (p / "manifest.json").exists() and not p.name.endswith("_undone")]
    return 1 + len(done)


def label_tag(src):
    v = label_version(src)
    return "" if v == 1 else f"_v{v}"


def label_md5(idx):
    """Fingerprint of all ground-truth boxes, to notice when the labels changed."""
    h = hashlib.md5()
    h.update("\n".join(idx.split + "|" + idx.cls + "|" + idx.image).encode())
    h.update(np.round(idx[BOX].to_numpy(float), 2).tobytes())
    return h.hexdigest()


# -------------------------------------------------------------------------------------------- links
def make_link(target, link):
    target, link = str(target), Path(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if os.readlink(link) == target:
            return
        link.unlink()
    elif link.exists():
        raise SystemExit(f"!! {link} exists and is not a link. Delete the folder {link.parent} and run this again.")
    try:
        os.symlink(target, link)
    except FileExistsError:                       # another job made it at the same moment
        if os.readlink(link) != target:
            raise


def write_text(path, text):
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def build(src, out, quiet=False):
    idx = pd.read_csv(src / "index.csv")
    idx["val_small"] = idx.val_small.astype(bool)
    lab = idx.label_small if "label_small" in idx else idx.img_small.map(
        lambda p: image_label_path(p) if isinstance(p, str) else "")
    group = idx.cls.map(safe_dir) + "/" + idx.split
    d = pd.DataFrame({"group": group, "img_dir": idx.img_path.map(os.path.dirname),
                      "img": idx.img_path.map(os.path.basename), "lab_dir": lab.map(os.path.dirname),
                      "lab": lab.map(os.path.basename)})
    d["stem"] = d.img.map(lambda n: os.path.splitext(str(n))[0])
    if (d.stem != d.lab.map(lambda n: os.path.splitext(str(n))[0])).any():
        raise SystemExit("!! image and label file names do not match in index.csv")

    dir_counts = d.groupby("group")[["img_dir", "lab_dir"]].nunique()
    one_dir = bool(dir_counts.to_numpy().max() == 1)
    out.mkdir(parents=True, exist_ok=True)
    if one_dir:                                    # normal case: 20 folder links for the images, 20 for the labels
        for g, r in d.drop_duplicates("group").set_index("group").iterrows():
            make_link(r.img_dir, out / "images" / g)
            make_link(r.lab_dir, out / "labels" / g)
    else:                                          # files of one class spread over several folders: link file by file
        for r in d.itertuples():
            make_link(os.path.join(str(r.img_dir), str(r.img)), out / "images" / str(r.group) / str(r.img))
            make_link(os.path.join(str(r.lab_dir), str(r.lab)), out / "labels" / str(r.group) / str(r.lab))
    new_img = [str(out / "images" / g / n) for g, n in zip(d.group, d.img)]
    new_lab = [str(out / "labels" / g / n) for g, n in zip(d.group, d.lab)]

    # ---- checks: every file present (one listing per folder), and labels = boxes in index.csv on a sample
    for what, paths in (("image", new_img), ("label", new_lab)):
        by_dir = {}
        for p in paths:
            by_dir.setdefault(os.path.dirname(p), set()).add(os.path.basename(p))
        missing = []
        for folder, names in by_dir.items():
            have = set(os.listdir(folder)) if os.path.isdir(folder) else set()
            missing += [os.path.join(folder, n) for n in sorted(names - have)]
        if missing:
            raise SystemExit(f"!! {len(missing)} {what} files are missing, e.g. {missing[0]}")
    bad, sample = [], np.random.default_rng(0).choice(len(idx), size=min(500, len(idx)), replace=False)
    for i in sample:
        r = idx.iloc[i]
        cx, cy = np.clip((r.x0 + r.x1) / 2 / r.W, 0, 1), np.clip((r.y0 + r.y1) / 2 / r.H, 0, 1)
        bw, bh = np.clip((r.x1 - r.x0) / r.W, 0, 1), np.clip((r.y1 - r.y0) / r.H, 0, 1)
        try:
            v = [float(x) for x in open(new_lab[i]).read().split()]
        except (OSError, ValueError):
            v = []
        if len(v) != 5 or int(v[0]) != int(r.cls_id) or np.abs(np.array(v[1:]) - [cx, cy, bw, bh]).max() > 2e-5:
            bad.append(new_lab[i])
    if bad:
        raise SystemExit(f"!! {len(bad)} of {len(sample)} sampled label files differ from the boxes in {src}/index.csv, "
                         f"e.g. {bad[0]}.\n   Put new labels in with new_labels.sh, not by hand.")

    d["path"] = new_img
    for name, sel in (("train", idx.split == "train"), ("val", idx.split == "val"), ("val_small", idx.val_small)):
        write_text(out / f"{name}.txt", "\n".join(sorted(d.path[sel])) + "\n")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    write_text(out / "spark1024.yaml", f"# Ultralytics dataset file written by prep_1024.py\npath: {out}\n"
                                       f"train: train.txt\nval: val_small.txt\nnames:\n{names}\n")
    if not quiet:
        sizes = idx.groupby(["W", "H"]).size().sort_values(ascending=False)
        size_records = sizes.rename("count").reset_index().to_dict("records")
        print(f"spark1024 ready in {out}: train {int((idx.split == 'train').sum())} | val "
              f"{int((idx.split == 'val').sum())} | val_small {int(idx.val_small.sum())} | "
              + ", ".join(f"{int(r['count'])} images of {int(r['W'])}x{int(r['H'])} px"
                           for r in size_records), flush=True)
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder made by prepare_data.py ($SCRATCH/CV/spark640)")
    ap.add_argument("--out", required=True, type=Path, help="folder to make ($SCRATCH/CV/spark1024)")
    ap.add_argument("--shell", action="store_true", help="only print LABEL_TAG / LABEL_MD5 / LABELS for the job scripts")
    args = ap.parse_args()
    src, out = args.src.expanduser().resolve(), args.out.expanduser().resolve()
    if not (src / "index.csv").exists():
        raise SystemExit(f"!! {src}/index.csv not found: run prepare.sbatch first")
    if args.shell:
        v = label_version(src)
        print(f"LABEL_TAG={label_tag(src)}")
        print(f"LABEL_MD5={label_md5(pd.read_csv(src / 'index.csv'))}")
        print(f"LABELS='{'original' if v == 1 else f'corrected (version {v})'}'")
        return
    build(src, out)


if __name__ == "__main__":
    main()
