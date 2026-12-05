"""Compare variants of the particle-size estimator against the ground-truth median diameter.

Developer experiment (not part of the submission). Laptop-safe: 4 threads, low priority.
"""
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import time

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import segment_nanoparticles as snp  # noqa: E402

cv2.setNumThreads(4)
snp.limit_cpu_priority()


def mad(x):
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med)) + 1e-6


def contrast_image(img):
    h, w = img.shape
    ann = snp.find_burnt_in_annotations(img)
    work = snp.remove_annotations(img, ann).astype(np.float32)
    c = snp.estimate_background(work, 0.3 * min(h, w)) - work
    return (c - np.median(c)) / snp.robust_noise_sigma(c)


def variants(contrast):
    ds = 2
    h, w = contrast.shape
    small = cv2.resize(contrast, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    sigmas = np.geomspace(1.0, 24.0, 18)
    stack = np.empty((len(sigmas),) + small.shape, np.float32)
    for i, s in enumerate(sigmas):
        stack[i] = -(s * s) * cv2.Laplacian(cv2.GaussianBlur(small, (0, 0), float(s)), cv2.CV_32F, ksize=1)
    noise = np.array([mad(stack[i]) for i in range(len(sigmas))], np.float32)
    snr = stack / noise[:, None, None]
    out = {}
    if "--snr-gate" in sys.argv:
        for gamma in (1.0, 1.15, 1.3):
            arr = stack * (sigmas ** (2 * gamma - 2))[:, None, None].astype(np.float32)
            lm = ndi.maximum_filter(arr, size=(3, 5, 5), mode="nearest")
            is_max = arr == lm
            is_max[0] = is_max[-1] = False
            for T in (4, 6, 8, 10, 12):
                k, y, x = np.nonzero(is_max & (snr > T))
                key = f"g{gamma:.2f}_snr{T}"
                if k.size < 3:
                    out[key] = np.nan
                    continue
                val = arr[k, y, x]
                sel = np.argsort(val)[::-1][:300]
                out[key] = snp.weighted_median(sigmas[k[sel]], val[sel])
        return {kk: vv * ds for kk, vv in out.items()}

    # 3-D scale-space maxima on the raw response and on the SNR
    for name, arr in (("raw", stack), ("snr", snr)):
        lm = ndi.maximum_filter(arr, size=(3, 5, 5), mode="nearest")
        pk = (arr == lm) & (snr > 4.0)
        pk[0] = pk[-1] = False
        k, y, x = np.nonzero(pk)
        if k.size < 3:
            for K in (25, 50, 100, 300):
                out[f"{name}3d_top{K}"] = np.nan
            continue
        val = arr[k, y, x]
        order = np.argsort(val)[::-1]
        for K in (25, 50, 100, 300):
            sel = order[:K]
            out[f"{name}3d_top{K}"] = snp.weighted_median(sigmas[k[sel]], val[sel])

    # Per-scale score: mean SNR of the K strongest spatial maxima at that scale
    sorted_max = []
    for i in range(len(sigmas)):
        lm2 = ndi.maximum_filter(snr[i], size=5, mode="nearest")
        sorted_max.append(np.sort(snr[i][snr[i] == lm2])[::-1][:100])
    for K in (25, 50, 100):
        scores = np.array([v[:K].mean() if v.size else 0.0 for v in sorted_max])
        j = int(np.argmax(scores[1:-1])) + 1
        # parabolic refinement in log-sigma
        a, b, c = scores[j - 1], scores[j], scores[j + 1]
        denom = a - 2 * b + c
        off = 0.5 * (a - c) / denom if denom < 0 else 0.0
        ls = np.log(sigmas)
        out[f"perscale_top{K}"] = float(np.exp(ls[j] + off * (ls[1] - ls[0])))
    return {k: v * ds for k, v in out.items()}  # sigma in full-resolution pixels


SC_SCORES = ("count", "sum_eqd", "sum_area", "int_contrast", "eqd_x_c")


def self_consistency(contrast):
    """For each candidate diameter D: smooth with sigma=0.1*D, hysteresis, then score the compact
    components whose size is consistent with D. Returns the best D for several scores."""
    Ds = np.geomspace(10, 110, 12)
    table = {s: [] for s in SC_SCORES}
    for D in Ds:
        sm = cv2.GaussianBlur(contrast, (0, 0), max(0.8, 0.1 * D))
        sm = (sm - np.median(sm)) / snp.robust_noise_sigma(sm)
        fg = snp.hysteresis(sm, 1.5, 3.0)
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        if n <= 1:
            for s in SC_SCORES:
                table[s].append(0.0)
            continue
        area = st[1:, cv2.CC_STAT_AREA].astype(float)
        bw, bh = st[1:, cv2.CC_STAT_WIDTH].astype(float), st[1:, cv2.CC_STAT_HEIGHT].astype(float)
        eqd = np.sqrt(4 * area / np.pi)
        extent = area / (bw * bh)
        aspect = np.maximum(bw, bh) / np.maximum(1.0, np.minimum(bw, bh))
        mean_c = np.bincount(lab.ravel(), weights=sm.ravel(), minlength=n)[1:] / area
        good = (eqd >= 0.5 * D) & (eqd <= 2.0 * D) & (extent >= 0.6) & (aspect <= 2.0)
        table["count"].append(float(good.sum()))
        table["sum_eqd"].append(float(eqd[good].sum()))
        table["sum_area"].append(float(area[good].sum()))
        table["int_contrast"].append(float((area[good] * mean_c[good]).sum()))
        table["eqd_x_c"].append(float((eqd[good] * mean_c[good]).sum()))
    return {f"sc_{s}": float(Ds[int(np.argmax(v))]) for s, v in table.items()}


def main():
    img_dir, gt_dir = os.path.join(ROOT, "images"), os.path.join(ROOT, "masks")
    names = sorted(os.listdir(img_dir), key=snp.natural_key)
    res, gts = {}, []
    t0 = time.time()
    for name in names:
        img = snp.to_gray_u8(cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_UNCHANGED))
        gt = cv2.imread(os.path.join(gt_dir, name), cv2.IMREAD_GRAYSCALE)
        n, _, st, _ = cv2.connectedComponentsWithStats((gt > 0).astype(np.uint8), connectivity=8)
        gts.append(np.median(np.sqrt(4 * st[1:, cv2.CC_STAT_AREA] / np.pi)))
        c = contrast_image(img)
        extra = {} if "--snr-gate" in sys.argv else self_consistency(c)
        for k, v in {**variants(c), **extra}.items():
            res.setdefault(k, []).append(v)
    gts = np.array(gts)
    print(f"{len(names)} images in {time.time() - t0:.1f}s")
    print(f"{'variant':>18} {'corr':>6} {'k=gt/sig':>9} {'medErr%':>8} {'p90Err%':>8} {'>1.5x':>6}")
    for k, v in res.items():
        v = np.array(v, float)
        ok = np.isfinite(v) & (v > 0)
        lv, lg = np.log(v[ok]), np.log(gts[ok])
        factor = float(np.exp(np.median(lg - lv)))  # best constant: diameter = factor * sigma
        err = np.abs(np.exp(lg - lv - np.log(factor)) - 1) * 100
        bad = int(np.sum((err > 50))) + int(np.sum(~ok))
        print(f"{k:>18} {np.corrcoef(lv, lg)[0, 1]:6.3f} {factor:9.2f} {np.median(err):8.1f} {np.percentile(err, 90):8.1f} {bad:6d}")
    if "--snr-gate" in sys.argv:  # median of several calibrated estimators
        for combo in (("g1.30_snr4", "g1.15_snr4", "g1.00_snr6"), ("g1.30_snr4", "g1.30_snr6", "g1.00_snr8"),
                      ("g1.30_snr4", "g1.15_snr6", "g1.00_snr4")):
            cal = []
            for key in combo:
                a = np.array(res[key], float)
                cal.append(float(np.exp(np.nanmedian(np.log(gts) - np.log(a)))) * a)
            d = np.nanmedian(np.vstack(cal), axis=0)
            err = np.abs(d / gts - 1) * 100
            worst = np.argsort(-err)[:3]
            print(f"{'median ' + '+'.join(combo):>44}: corr {np.corrcoef(np.log(d), np.log(gts))[0, 1]:.3f} "
                  f"medErr {np.median(err):.1f}% p90 {np.percentile(err, 90):.1f}% >50%: {int(np.sum(err > 50))} | worst: "
                  + ", ".join(f"{names[i][8:14]} {d[i] / gts[i]:.2f}" for i in worst))
    if "--snr-gate" in sys.argv:  # cascade: strict SNR gate first, relaxed gate as fallback
        for strict, loose in (("g1.00_snr8", "g1.30_snr4"), ("g1.00_snr6", "g1.30_snr4"), ("g1.30_snr6", "g1.30_snr4")):
            a, b = np.array(res[strict], float), np.array(res[loose], float)
            fa = float(np.exp(np.nanmedian(np.log(gts) - np.log(a))))
            fb = float(np.exp(np.nanmedian(np.log(gts) - np.log(b))))
            d = np.where(np.isfinite(a), fa * a, fb * b)
            err = np.abs(d / gts - 1) * 100
            print(f"{'cascade ' + strict + '>' + loose:>34}: corr {np.corrcoef(np.log(d), np.log(gts))[0, 1]:.3f} "
                  f"medErr {np.median(err):.1f}% p90 {np.percentile(err, 90):.1f}% >50%: {int(np.sum(err > 50))} "
                  f"(strict used on {int(np.isfinite(a).sum())}/{a.size}, factors {fa:.2f}/{fb:.2f})")
    best = sys.argv[sys.argv.index("--worst") + 1] if "--worst" in sys.argv else "raw3d_top300"
    v = np.array(res[best], float)
    factor = float(np.exp(np.nanmedian(np.log(gts) - np.log(v))))
    ratio = factor * v / gts
    print(f"\nWorst 24 images for {best} (estimate/gt):")
    for i in np.argsort(-np.abs(np.log(ratio)))[:24]:
        print(f"  {names[i]:22s} gt {gts[i]:6.1f}  est {factor * v[i]:6.1f}  ratio {ratio[i]:5.2f}")


if __name__ == "__main__":
    main()
