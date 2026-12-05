"""Explore the object-filter thresholds offline from dev/out/objects_<tag>.csv (developer tool).

No image is processed: DICE for a set of kept objects is computed exactly from the stored
per-object pixel counts, DICE = 2 * sum(inter) / (sum(area) + GT area), image by image.
A two-fold split by TEM source image (odd / even ids) checks that thresholds chosen on one
half also work on the other half.
"""
import csv
import itertools
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = sys.argv[1] if len(sys.argv) > 1 else "v2"
OUT = os.path.join(ROOT, "dev", "out")


def load(tag):
    with open(os.path.join(OUT, f"objects_{tag}.csv")) as fh:
        objs = list(csv.DictReader(fh))
    with open(os.path.join(OUT, f"images_{tag}.csv")) as fh:
        imgs = list(csv.DictReader(fh))
    names = [r["image"] for r in imgs]
    index = {n: i for i, n in enumerate(names)}
    o = {k: np.array([float(r[k]) for r in objs]) for k in
         ("area", "area_rel", "solidity", "eccentricity", "mean_contrast", "max_contrast", "edge", "inter", "best_iou")}
    o["excluded"] = np.array([r["excluded"] == "True" for r in objs])
    o["img"] = np.array([index[r["image"]] for r in objs])
    G = np.array([float(r["G"]) for r in imgs])
    tem = np.array([int(n.split("_")[2]) for n in names])
    return o, G, tem, names


def mean_dice(keep, o, G, img_sel=None):
    n = G.size
    tp = np.bincount(o["img"][keep], weights=o["inter"][keep], minlength=n)
    ar = np.bincount(o["img"][keep], weights=o["area"][keep], minlength=n)
    d = np.where(ar + G > 0, 2 * tp / np.maximum(1e-9, ar + G), 1.0)
    return float(d.mean() if img_sel is None else d[img_sel].mean())


GRID = {
    "min_area": [0.15, 0.3, 0.4, 0.5, 0.6, 0.7],
    "max_area": [3.0, 4.0, 5.0, 8.0] + ([12.0, 20.0, 1000.0] if "--wide" in sys.argv else []),
    "min_mean": ([1.8] if "--wide" in sys.argv else []) + [2.0, 2.4, 2.8, 3.2],
    "min_max": [0.0, 3.5, 4.0, 4.5, 5.0],
    "max_ecc": [0.8, 0.85, 0.9, 0.97],
    "min_sol": [0.8, 0.85, 0.9],
}


def rule(o, c):
    return (~o["excluded"]) & (o["area_rel"] >= c["min_area"]) & (o["area_rel"] <= c["max_area"]) & \
        (o["mean_contrast"] >= c["min_mean"]) & (o["max_contrast"] >= c["min_max"]) & \
        (o["eccentricity"] <= c["max_ecc"]) & (o["solidity"] >= c["min_sol"])


def main():
    o, G, tem, names = load(TAG)
    combos = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]
    folds = (tem % 2 == 0, tem % 2 == 1)
    scores = []
    for c in combos:
        keep = rule(o, c)
        scores.append((mean_dice(keep, o, G), mean_dice(keep, o, G, folds[0]), mean_dice(keep, o, G, folds[1])))
    scores = np.array(scores)
    order = np.argsort(-scores[:, 0])
    print(f"{len(combos)} combinations evaluated on {G.size} images ({TAG})")
    print("Top 10 on all images:")
    for i in order[:10]:
        print(f"  DICE {scores[i, 0]:.4f} | {combos[i]}")
    # Two-fold check: choose on one half, report on the other half
    for a, b, label in ((1, 2, "tune even ids -> test odd ids"), (2, 1, "tune odd ids -> test even ids")):
        best = int(np.argmax(scores[:, a]))
        print(f"  {label}: tuned {scores[best, a]:.4f}, held-out {scores[best, b]:.4f} "
              f"(held-out optimum {scores[:, b].max():.4f}) | {combos[best]}")
    # Effect of each single threshold around the best setting
    best = combos[order[0]]
    print("One-at-a-time sensitivity around the best setting:")
    for k, vals in GRID.items():
        row = []
        for v in vals:
            c = dict(best, **{k: v})
            row.append(f"{v}:{mean_dice(rule(o, c), o, G):.4f}")
        print(f"  {k:>9}: " + "  ".join(row))
    # Information only: keep at most N candidates per image, ranked by peak contrast
    keep = rule(o, best)
    print("Cap on the number of particles per image (ranked by max_contrast), information only:")
    for cap in (50, 75, 100, 150, 100000):
        k2 = keep.copy()
        for i in range(G.size):
            idx = np.nonzero(keep & (o["img"] == i))[0]
            if idx.size > cap:
                drop = idx[np.argsort(-o["max_contrast"][idx])][cap:]
                k2[drop] = False
        print(f"  cap {cap:>6}: DICE {mean_dice(k2, o, G):.4f}")


if __name__ == "__main__":
    main()
