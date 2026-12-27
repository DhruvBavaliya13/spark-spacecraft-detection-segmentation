#!/usr/bin/env python3
"""
zoom_ensemble.py - average several trained zoom models and zoom sizes (no training)

    sbatch zoom_ensemble.sbatch

Each zoom model is run at each size in --sizes, with flips. On the 4,000 val_small images every combination is scored
and the best one is kept; the other 16,000 validation images, which played no part in the choice, then show whether
it really beats the model that is on Codabench now. The result is one best.pt that predict_seg.py recognises.
"""
import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_zoom as z  # noqa: E402
from train_seg import SegMeter  # noqa: E402

SHARES = (0.0, 0.15, 0.3)                         # share of the 1024 px model in the average


def blend(p1, ps, share):
    return share * p1 + (1 - share) * sum(ps) / len(ps)


def network(args, state, dev):
    m = z.build(args)
    m.load_state_dict(state)
    return m.to(dev).to(memory_format=torch.channels_last).eval()


def load_ensemble(ck, dev):
    nets = [network(a, s, dev) for a, s in ck["nets"]]
    return network(ck["args"], ck["first"], dev), [(nets[k], size) for k, size in ck["members"]], ck["zoom"]


@torch.no_grad()
def run(first, members, loader, combos, dev, amp, tta=True):
    meters, t0, n = {c: SegMeter() for c in combos}, time.time(), 0
    for x, y, ids in loader:
        x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        p1, ps = z.many_stage(first, members, x, amp, tta)
        for pick, share in combos:
            meters[(pick, share)].update(blend(p1, [ps[k] for k in pick], share).argmax(1), y, ids)
        n += len(x)
        if n % 1000 < len(x):
            print(f"   {n} images ({n / (time.time() - t0):.1f} img/s)", flush=True)
    return {c: m.result() for c, m in meters.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--zoom", required=True, nargs="+", type=Path, help="best.pt files; the first is the current model")
    ap.add_argument("--sizes", nargs="+", type=int, default=[768, 1024])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in a.zoom]
    nets = [(c.get("zoom_args", c["args"]), c["model"]) for c in cks]
    first = network(cks[0]["args"], cks[0]["first"], dev)
    built = [network(*n, dev) for n in nets]
    members = [(k, s) for k in range(len(nets)) for s in a.sizes]
    names = [f"{n[0].get('encoder', 'resnet34')}@{s}" for n in nets for s in a.sizes]
    if (0, cks[0]["zoom"]["size"]) not in members:
        raise SystemExit(f"!! --sizes must include {cks[0]['zoom']['size']}, the size of the current model")
    now = ((members.index((0, cks[0]["zoom"]["size"])),), round(1 - cks[0]["zoom"]["weight"], 2))
    combos = [(pick, s) for r in range(1, len(members) + 1)
              for pick in itertools.combinations(range(len(members)), r) for s in SHARES]
    combos += [now] if now not in combos else []
    d = pd.read_csv(a.root / "index.csv")
    small = d.val_small.astype(bool)
    vs, rest = (q.reset_index(drop=True) for q in (d[small], d[(d.split == "val") & ~small]))
    title = lambda c: f"{' + '.join(names[k] for k in c[0])}, 1024 px model {c[1]:.0%}"
    loader = lambda q: z.loader_of(z.Whole(q), a.batch, max(1, a.workers - 1))

    print(f"1) CHOOSING on {len(vs)} val_small images: {len(combos)} combinations of {', '.join(names)}", flush=True)
    r = run(first, [(built[k], s) for k, s in members], loader(vs), combos, dev, amp)
    order = sorted(r, key=lambda c: -r[c]["img_one"])
    print(f"\n| Combination (all with flips) | per-image mIoU |\n|---|---|\n| NOW: {title(now)} | {r[now]['img_one']:.4f} |")
    for c in order[:6]:
        print(f"| {title(c)} | {r[c]['img_one']:.4f} |")
    best = order[0]
    keep = sorted({members[k][0] for k in best[0]})
    a.out.mkdir(parents=True, exist_ok=True)
    z.save({"args": cks[0]["args"], "first": cks[0]["first"], "nets": [nets[k] for k in keep],
            "members": [(keep.index(members[k][0]), members[k][1]) for k in best[0]],
            "zoom": {"name": title(best), "first_share": best[1], "min_panel": 0}}, a.out / "best.pt")
    print(f"\nSaved {a.out / 'best.pt'}: {title(best)}\n", flush=True)

    print(f"2) CHECKING on the {len(rest)} other validation images", flush=True)
    use = sorted(set(best[0]) | set(now[0]))
    m = lambda c: (tuple(use.index(k) for k in c[0]), c[1])
    r = run(first, [(built[members[k][0]], members[k][1]) for k in use], loader(rest), list({m(now), m(best)}), dev, amp)
    print("\n| Model | per-image mIoU | pooled mIoU | body | panel |\n|---|---|---|---|---|")
    for t, c in (("now", now), ("combined", best)):
        q = r[m(c)]
        print(f"| {t} | {q['img_one']:.4f} | {q['dataset_miou']:.4f} | {q['iou_body']:.4f} | {q['iou_panel']:.4f} |")


if __name__ == "__main__":
    main()
