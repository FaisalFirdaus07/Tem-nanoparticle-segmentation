"""Dataset statistics used to design the segmentation pipeline.

Read-only on the data: it only reads images/ and masks/ and writes a CSV into dev/out/.
Safe to run on a laptop: limited CPU threads, below-normal priority, one image at a time.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import csv
import re
import time

import cv2
import numpy as np

cv2.setNumThreads(4)
try:
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(ROOT, "images")
GT_DIR = os.path.join(ROOT, "masks")
OUT_DIR = os.path.join(ROOT, "dev", "out")
os.makedirs(OUT_DIR, exist_ok=True)


def natural_key(text):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def main():
    rows = []
    t0 = time.time()
    names = sorted((n for n in os.listdir(IMG_DIR) if n.lower().endswith((".png", ".jpg", ".jpeg", ".tif"))), key=natural_key)
    for name in names:
        img = cv2.imread(os.path.join(IMG_DIR, name), cv2.IMREAD_UNCHANGED)
        gt = cv2.imread(os.path.join(GT_DIR, name), cv2.IMREAD_UNCHANGED)
        h, w = img.shape[:2]
        fg = gt > 0
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
        x0, y0 = stats[1:, cv2.CC_STAT_LEFT], stats[1:, cv2.CC_STAT_TOP]
        x1, y1 = x0 + stats[1:, cv2.CC_STAT_WIDTH], y0 + stats[1:, cv2.CC_STAT_HEIGHT]
        touching = int(np.sum((x0 == 0) | (y0 == 0) | (x1 == w) | (y1 == h)))
        ys, xs = np.nonzero(fg)
        border_gap = int(np.min(np.minimum.reduce([xs, ys, w - 1 - xs, h - 1 - ys]))) if xs.size else -1
        eqd = np.sqrt(4.0 * areas / np.pi) if areas.size else np.array([np.nan])
        inside = img[fg].astype(float)
        outside = img[~fg].astype(float)
        bg_med = float(np.median(outside))
        bg_mad = float(np.median(np.abs(outside - bg_med)) * 1.4826)
        # Smoothed contrast: blur first so the pixel noise does not dominate.
        blur = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.0)
        bg_b = blur[~fg]
        rows.append(
            {
                "name": name,
                "tem_id": name.split("_")[2],
                "w": w,
                "h": h,
                "img_dtype": str(img.dtype),
                "img_ndim": img.ndim,
                "gt_values": " ".join(str(v) for v in np.unique(gt)[:6]),
                "img_min": int(img.min()),
                "img_p1": float(np.percentile(img, 1)),
                "img_p50": float(np.percentile(img, 50)),
                "img_p99": float(np.percentile(img, 99)),
                "img_max": int(img.max()),
                "n_zero_px": int(np.sum(img == 0)),
                "n_255_px": int(np.sum(img == 255)),
                "gt_fg_pct": 100.0 * fg.mean(),
                "gt_n_obj": int(n_lab - 1),
                "gt_area_med": float(np.median(areas)) if areas.size else 0.0,
                "gt_area_p10": float(np.percentile(areas, 10)) if areas.size else 0.0,
                "gt_area_p90": float(np.percentile(areas, 90)) if areas.size else 0.0,
                "gt_eqd_med": float(np.median(eqd)),
                "gt_touch_border": touching,
                "gt_min_border_gap": border_gap,
                "mean_in": float(inside.mean()) if inside.size else np.nan,
                "mean_out": float(outside.mean()),
                "bg_mad_raw": bg_mad,
                "contrast_raw": (bg_med - float(np.median(inside))) / max(bg_mad, 1e-6) if inside.size else np.nan,
                "contrast_blur2": (float(np.median(bg_b)) - float(np.median(blur[fg])))
                / max(float(np.median(np.abs(bg_b - np.median(bg_b))) * 1.4826), 1e-6)
                if inside.size
                else np.nan,
            }
        )
    out_csv = os.path.join(OUT_DIR, "dataset_stats.csv")
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} images analysed in {time.time() - t0:.1f}s -> {out_csv}")
    print("dtype/ndim:", sorted({(r['img_dtype'], r['img_ndim']) for r in rows}), "| GT values:", sorted({r['gt_values'] for r in rows}))
    print("GT objects touching border (total):", sum(r["gt_touch_border"] for r in rows),
          "| min GT gap to border:", min(r["gt_min_border_gap"] for r in rows if r["gt_min_border_gap"] >= 0))
    print("\nPer TEM id (mean over its 4 crops):")
    print(f"{'id':>4} {'size':>10} {'nObj':>6} {'eqD':>6} {'fg%':>6} {'bgMAD':>6} {'cRaw':>5} {'cBlur':>6} {'p1':>5} {'p99':>5} {'zero':>6} {'255':>6}")
    ids = sorted({r["tem_id"] for r in rows}, key=int)
    for tid in ids:
        rr = [r for r in rows if r["tem_id"] == tid]
        m = lambda k: float(np.mean([r[k] for r in rr]))
        print(f"{tid:>4} {rr[0]['w']:>5}x{rr[0]['h']:<4} {m('gt_n_obj'):6.1f} {m('gt_eqd_med'):6.1f} {m('gt_fg_pct'):6.2f} "
              f"{m('bg_mad_raw'):6.1f} {m('contrast_raw'):5.2f} {m('contrast_blur2'):6.2f} {m('img_p1'):5.0f} {m('img_p99'):5.0f} "
              f"{int(sum(r['n_zero_px'] for r in rr)):6d} {int(sum(r['n_255_px'] for r in rr)):6d}")
    eq_all = np.array([r["gt_eqd_med"] for r in rows])
    print(f"\nGT median equivalent diameter across images: min {np.nanmin(eq_all):.1f}, median {np.nanmedian(eq_all):.1f}, max {np.nanmax(eq_all):.1f} px")
    zero_imgs = [r["name"] for r in rows if r["n_zero_px"] > 200]
    print("Images with >200 pure-black pixels (scale bar / text?):", zero_imgs)
    white_imgs = [r["name"] for r in rows if r["n_255_px"] > 200]
    print("Images with >200 pure-white pixels:", white_imgs)


if __name__ == "__main__":
    main()
