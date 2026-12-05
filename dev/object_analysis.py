"""Per-object analysis of the candidate particles (developer tool, not part of the submission).

For every candidate object found before the final filter it stores the features used by the
filter, the number of pixels it shares with the ground truth and its best IoU with one GT
particle. It also prints:
  - candidate recall : share of GT particles matched (IoU >= 0.5) by some candidate,
  - oracle DICE      : DICE if exactly the matched candidates were kept (upper bound of filtering),
  - current DICE     : DICE with the filter currently in segment_nanoparticles.Params,
  - feature quantiles for matched vs. unmatched candidates.
Outputs: dev/out/objects_<tag>.csv and dev/out/images_<tag>.csv. Laptop-safe settings.
"""
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse
import csv
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import segment_nanoparticles as snp  # noqa: E402
from dev_eval import parse_overrides  # noqa: E402

cv2.setNumThreads(4)
snp.limit_cpu_priority()

FEATURES = ("area_rel", "solidity", "eccentricity", "mean_contrast", "max_contrast", "edge")


def overlap_table(labels, gt_lab, n_cand, n_gt):
    """Pixel counts of every (candidate, gt-particle) pair."""
    idx = labels.astype(np.int64) * (n_gt + 1) + gt_lab
    return np.bincount(idx.ravel(), minlength=(n_cand + 1) * (n_gt + 1)).reshape(n_cand + 1, n_gt + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="all")
    ap.add_argument("--tag", default="obj")
    ap.add_argument("--set", action="append")
    args = ap.parse_args()
    params = parse_overrides(args.set)

    img_dir, gt_dir = os.path.join(ROOT, "images"), os.path.join(ROOT, "masks")
    names = sorted(os.listdir(img_dir), key=snp.natural_key)
    if args.subset.startswith("crop"):
        names = [n for n in names if n.endswith(f"_{args.subset[4:]}.png")]
    elif args.subset != "all":
        names = [n.strip() for n in args.subset.split(",")]

    obj_rows, img_rows = [], []
    t0 = time.time()
    for name in names:
        img = snp.to_gray_u8(cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_UNCHANGED))
        gt = cv2.imread(os.path.join(gt_dir, name), cv2.IMREAD_GRAYSCALE) > 0
        mask, info = snp.segment_image(img, params, debug=True)
        labels = info["labels"]
        n_cand = int(labels.max())
        n_gt, gt_lab = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
        n_gt -= 1
        ov = overlap_table(labels, gt_lab, n_cand, n_gt)
        cand_area = ov.sum(axis=1)
        gt_area = ov.sum(axis=0)
        inter = ov[:, 1:].sum(axis=1)  # pixels of each candidate inside any GT particle
        iou = ov[1:, 1:] / np.maximum(1, cand_area[1:, None] + gt_area[None, 1:] - ov[1:, 1:])
        best_iou = iou.max(axis=1) if n_gt else np.zeros(n_cand)
        best_gt = iou.argmax(axis=1) + 1 if n_gt else np.zeros(n_cand, int)
        gt_best = iou.max(axis=0) if n_cand else np.zeros(n_gt)
        G = int(gt.sum())
        for f in info["objects"]:
            lab = f["label"]
            g_id = int(best_gt[lab - 1])
            obj_rows.append({"image": name, **{k: f[k] for k in ("label", "area", "excluded") + FEATURES},
                             "inter": int(inter[lab]), "best_iou": float(best_iou[lab - 1]),
                             "gt_area": int(gt_area[g_id]) if g_id else 0,
                             "inter_best": int(ov[lab, g_id]) if g_id else 0,
                             "kept": bool(snp.is_single_particle(f, params))})
        pred = mask
        img_rows.append({"image": name, "G": G, "n_gt": n_gt, "diameter": info["diameter_px"],
                         "gt_matched_by_candidate": int(np.sum(gt_best >= 0.5)),
                         "dice": snp.calc_dice(pred, gt)})
    print(f"[{args.tag}] {len(names)} images in {time.time() - t0:.1f}s, {len(obj_rows)} candidates")

    out = os.path.join(ROOT, "dev", "out")
    for fname, rows in ((f"objects_{args.tag}.csv", obj_rows), (f"images_{args.tag}.csv", img_rows)):
        with open(os.path.join(out, fname), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # Summary
    by_img = {}
    for r in obj_rows:
        by_img.setdefault(r["image"], []).append(r)

    def dice_for(rule):
        vals = []
        for ir in img_rows:
            objs = [o for o in by_img.get(ir["image"], []) if rule(o)]
            tp = sum(o["inter"] for o in objs)
            area = sum(o["area"] for o in objs)
            vals.append(1.0 if area + ir["G"] == 0 else 2.0 * tp / (area + ir["G"]))
        return float(np.mean(vals))

    rec = sum(r["gt_matched_by_candidate"] for r in img_rows) / max(1, sum(r["n_gt"] for r in img_rows))
    print(f"  candidate recall (GT particles with a candidate IoU>=0.5): {rec:.3f}")
    print(f"  DICE keep all non-excluded : {dice_for(lambda o: not o['excluded']):.4f}")
    print(f"  DICE current filter        : {dice_for(lambda o: o['kept'] and not o['excluded']):.4f}   "
          f"(final masks incl. shrink: {np.mean([r['dice'] for r in img_rows]):.4f})")
    print(f"  DICE oracle (matched only) : {dice_for(lambda o: (not o['excluded']) and o['best_iou'] >= 0.5):.4f}")
    cand = [o for o in obj_rows if not o["excluded"]]
    mt = [o for o in cand if o["best_iou"] >= 0.5]
    um = [o for o in cand if o["best_iou"] < 0.5]
    ratio = np.array([o["area"] / o["gt_area"] for o in mt])
    prec = np.array([o["inter_best"] / o["area"] for o in mt])
    recl = np.array([o["inter_best"] / o["gt_area"] for o in mt])
    print(f"  matched objects: area/GT-area median {np.median(ratio):.3f} (p25 {np.percentile(ratio, 25):.3f}, "
          f"p75 {np.percentile(ratio, 75):.3f}); pixel precision {np.median(prec):.3f}, pixel recall {np.median(recl):.3f}, "
          f"IoU median {np.median([o['best_iou'] for o in mt]):.3f}")
    print(f"  non-excluded candidates: {len(cand)}  matched {len(mt)}  unmatched {len(um)}")
    print(f"  {'feature':>14} | matched p5/p25/p50/p75/p95 | unmatched p5/p25/p50/p75/p95")
    for k in FEATURES:
        a = np.percentile([o[k] for o in mt], [5, 25, 50, 75, 95])
        b = np.percentile([o[k] for o in um], [5, 25, 50, 75, 95])
        print(f"  {k:>14} | {' '.join(f'{v:6.2f}' for v in a)} | {' '.join(f'{v:6.2f}' for v in b)}")


if __name__ == "__main__":
    main()
