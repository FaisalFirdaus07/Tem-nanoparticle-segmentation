"""Compare boundary-refinement variants on the kept particles (developer experiment).

Detection + filtering run once per image; then several refinements of the particle
boundaries are applied and scored (mean DICE / IoU over the images):
  erode_b   : erosion of each particle by beta * diameter pixels
  rel_a     : per-particle relative threshold, keep pixels whose fine-scale contrast is
              >= alpha * (90th percentile of the contrast inside the particle)
Laptop-safe: 4 threads, low priority, one image at a time.
"""
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import time

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import segment_nanoparticles as snp  # noqa: E402

cv2.setNumThreads(4)
snp.limit_cpu_priority()

BETAS = (0.02, 0.03, 0.045, 0.06, 0.08)
ALPHAS = (0.3, 0.4, 0.5, 0.6)
FINE = (0.03, 0.06)  # fine smoothing sigma as a fraction of the diameter


def kept_regions(labels, keep):
    keep = set(keep)
    return [(rp.bbox, rp.image) for rp in regionprops(labels) if rp.label in keep]


def refine_relative(shape, regions, fine, alpha):
    out = np.zeros(shape, bool)
    for (r0, c0, r1, c1), region in regions:
        vals = fine[r0:r1, c0:c1][region]
        level = np.percentile(vals, 90)
        sub = region & (fine[r0:r1, c0:c1] >= alpha * level)
        sub = ndi.binary_fill_holes(sub)
        lab, n = ndi.label(sub)
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            sub = lab == sizes.argmax()
        out[r0:r1, c0:c1] |= sub
    return out


def main():
    img_dir, gt_dir = os.path.join(ROOT, "images"), os.path.join(ROOT, "masks")
    names = sorted(os.listdir(img_dir), key=snp.natural_key)
    p = snp.Params()
    scores = {}
    t0 = time.time()
    for name in names:
        img = snp.to_gray_u8(cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_UNCHANGED))
        gt = cv2.imread(os.path.join(gt_dir, name), cv2.IMREAD_GRAYSCALE) > 0
        mask, info = snp.segment_image(img, p, debug=True)
        D = info["diameter_px"]
        keep = [f["label"] for f in info["objects"] if snp.is_single_particle(f, p)]
        variants = {"base": mask}
        for b in BETAS:
            r = int(round(b * D))
            variants[f"erode_{b}"] = cv2.erode(mask.astype(np.uint8), snp.disk(r)) > 0 if r >= 1 else mask
        regions = kept_regions(info["labels"], keep)
        for fs in FINE:
            fine = cv2.GaussianBlur(info["contrast"], (0, 0), max(0.7, fs * D))
            for a in ALPHAS:
                variants[f"rel_{a}_s{fs}"] = refine_relative(mask.shape, regions, fine, a)
        for k, m in variants.items():
            scores.setdefault(k, []).append((snp.calc_dice(m, gt), snp.calc_iou(m, gt)))
    print(f"{len(names)} images in {time.time() - t0:.1f}s")
    print(f"{'variant':>16} {'DICE':>7} {'IoU':>7}")
    for k, v in scores.items():
        v = np.array(v)
        print(f"{k:>16} {v[:, 0].mean():7.4f} {v[:, 1].mean():7.4f}")


if __name__ == "__main__":
    main()
