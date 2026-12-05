"""Check a 'flat dark/bright region' detector for burnt-in scale bars and text (developer check).

Prints, per image, the pixels flagged and where they are, and saves a few previews to
dev/out/overlay_check/. Laptop-safe: 4 threads, low priority.
"""
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import segment_nanoparticles as snp  # noqa: E402

cv2.setNumThreads(4)
snp.limit_cpu_priority()


def flat_extreme_seeds(img, dark=40, bright=235, max_std=4.0, win=5, min_area=25):
    f = img.astype(np.float32)
    m = cv2.blur(f, (win, win))
    m2 = cv2.blur(f * f, (win, win))
    std = np.sqrt(np.maximum(m2 - m * m, 0))
    seed = (((img <= dark) | (img >= bright)) & (std <= max_std)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab], [tuple(st[i, :5]) for i in range(1, n) if keep[i]]


def main():
    img_dir = os.path.join(ROOT, "images")
    out = os.path.join(ROOT, "dev", "out", "overlay_check")
    os.makedirs(out, exist_ok=True)
    names = sorted(os.listdir(img_dir), key=snp.natural_key)
    flagged = []
    for name in names:
        img = snp.to_gray_u8(cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_UNCHANGED))
        if "--final" in sys.argv:  # check the detector used by segment_nanoparticles.py
            seed = snp.find_burnt_in_annotations(img)
            n, _, st, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=8)
            comps = [tuple(st[i, :5]) for i in range(1, n)]
        else:
            seed, comps = flat_extreme_seeds(img)
        if comps:
            h, w = img.shape
            xs = [c[0] for c in comps]
            ys = [c[1] for c in comps]
            vals = img[seed]
            flagged.append(name)
            print(f"{name:22s} comps {len(comps):3d} px {int(seed.sum()):6d} | x {min(xs) / w:.2f}-{max(c[0] + c[2] for c in comps) / w:.2f} "
                  f"y {min(ys) / h:.2f}-{max(c[1] + c[3] for c in comps) / h:.2f} | values {int(vals.min())}-{int(vals.max())} "
                  f"(median {int(np.median(vals))}) | largest comp {max(c[4] for c in comps)}")
            if "--final" in sys.argv or name.endswith(("065_3.png", "010_3.png", "127_3.png", "060_3.png")) or not name.endswith("_3.png"):
                vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                vis[seed] = (0, 0, 255)
                cv2.imwrite(os.path.join(out, name.replace(".png", ".jpg")), vis)
    not3 = [n for n in flagged if not n.endswith("_3.png")]
    crop3 = [n for n in names if n.endswith("_3.png")]
    print(f"\nflagged {len(flagged)} images; crop-3 flagged {sum(n.endswith('_3.png') for n in flagged)}/{len(crop3)}; "
          f"non-crop-3 flagged: {not3}")
    print("crop-3 NOT flagged:", [n for n in crop3 if n not in flagged])


if __name__ == "__main__":
    main()
