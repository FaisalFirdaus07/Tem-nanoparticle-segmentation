"""One-at-a-time sweep of the detection parameters (developer experiment).

For every configuration and image: final DICE / IoU of segment_image, candidate recall
(GT particles matched with IoU >= 0.5 by some candidate) and oracle DICE (only matched
candidates kept, before shrinking). Results are printed as soon as a configuration is done.
Laptop-safe: 4 threads, low priority, one image at a time.
"""
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import time
from dataclasses import replace

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import segment_nanoparticles as snp  # noqa: E402

cv2.setNumThreads(4)
snp.limit_cpu_priority()

CONFIGS = [
    {},
    {"thr_high": 2.5}, {"thr_high": 3.5},
    {"thr_low": 1.0}, {"thr_low": 2.0},
    {"smooth_frac": 0.07}, {"smooth_frac": 0.14},
    {"split_h_frac": 0.05}, {"split_h_frac": 0.2},
    {"open_frac": 0.03}, {"open_frac": 0.10},
]
ROUND2 = [
    {"split_h_frac": 0.2},
    {"split_h_frac": 0.3},
    {"split_h_frac": 0.4},
    {"split_h_frac": 0.2, "thr_high": 2.5},
    {"split_h_frac": 0.3, "thr_high": 2.5},
    {"split_h_frac": 0.2, "shrink_frac": 0.08},
    {"split_h_frac": 0.2, "min_mean_contrast": 2.8},
]
ROUND3 = [
    {"split_h_frac": 0.2, "thr_high": 2.5},
    {"split_h_frac": 0.25, "thr_high": 2.5},
    {"split_h_frac": 0.3, "thr_high": 2.5},
]
ROUND4 = [
    {"split_fine_frac": 0.0},
    {"split_fine_frac": 0.10},
    {"split_fine_frac": 0.15},
]
if len(sys.argv) > 2 and sys.argv[2] == "r4":
    CONFIGS = ROUND4
if len(sys.argv) > 2 and sys.argv[2] == "r2":
    CONFIGS = ROUND2
if len(sys.argv) > 2 and sys.argv[2] == "r3":
    CONFIGS = ROUND3


def main():
    subset = sys.argv[1] if len(sys.argv) > 1 else "1,3"
    crops = tuple(f"_{c}.png" for c in subset.split(","))
    img_dir, gt_dir = os.path.join(ROOT, "images"), os.path.join(ROOT, "masks")
    names = [n for n in sorted(os.listdir(img_dir), key=snp.natural_key) if n.endswith(crops)]
    data = [(snp.to_gray_u8(cv2.imread(os.path.join(img_dir, n), cv2.IMREAD_UNCHANGED)),
             cv2.imread(os.path.join(gt_dir, n), cv2.IMREAD_GRAYSCALE) > 0) for n in names]
    print(f"{len(names)} images (crops {subset})", flush=True)
    print(f"{'config':>22} {'DICE':>7} {'IoU':>7} {'HD':>6} {'candRec':>8} {'oracle':>7} {'sec':>5}", flush=True)
    for cfg in CONFIGS:
        p = replace(snp.Params(), **cfg)
        t0 = time.time()
        dices, ious, hds, oracle, matched, total = [], [], [], [], 0, 0
        for img, gt in data:
            mask, info = snp.segment_image(img, p, debug=True)
            dices.append(snp.calc_dice(mask, gt))
            ious.append(snp.calc_iou(mask, gt))
            hds.append(snp.calc_hausdorff(mask, gt))
            labels = info["labels"]
            n_c = int(labels.max())
            n_g, gl = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
            n_g -= 1
            ov = np.bincount((labels.astype(np.int64) * (n_g + 1) + gl).ravel(),
                             minlength=(n_c + 1) * (n_g + 1)).reshape(n_c + 1, n_g + 1)
            ca, ga = ov.sum(1), ov.sum(0)
            iou = ov[1:, 1:] / np.maximum(1, ca[1:, None] + ga[None, 1:] - ov[1:, 1:])
            excl = snp.labels_touching(labels, None)
            ok = np.array([lab not in excl for lab in range(1, n_c + 1)], bool)
            if n_g and n_c:
                matched += int(np.sum(iou[ok].max(axis=0) >= 0.5)) if ok.any() else 0
                sel = ok & (iou.max(axis=1) >= 0.5)
                tp = ov[1:, 1:].sum(1)[sel].sum()
                oracle.append(2 * tp / (ca[1:][sel].sum() + gt.sum()))
            else:
                oracle.append(0.0)
            total += n_g
        name = ",".join(f"{k}={v}" for k, v in cfg.items()) or "baseline"
        hd = np.array(hds)
        print(f"{name:>22} {np.mean(dices):7.4f} {np.mean(ious):7.4f} {hd[np.isfinite(hd)].mean():6.1f} "
              f"{matched / max(1, total):8.3f} {np.mean(oracle):7.4f} {time.time() - t0:5.0f}", flush=True)


if __name__ == "__main__":
    main()
