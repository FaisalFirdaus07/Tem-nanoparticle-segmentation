"""Developer evaluation loop for segment_nanoparticles.py (not part of the submission).

Runs the pipeline on a subset of the dataset, prints DICE / IoU / Hausdorff plus diagnostics
(pixel precision/recall, estimated vs ground-truth particle size) and saves a few contour
overlays (red = prediction, green = ground truth) into dev/out/vis_<tag>/.

Laptop-safe: max 4 threads, below-normal priority, one image at a time, no windows.

Examples:
    python dev/dev_eval.py --subset crop1 --tag v1
    python dev/dev_eval.py --subset all --tag v2 --set thr_low=1.2 --set smooth_frac=0.12
"""
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse
import csv
import time
from dataclasses import fields

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import segment_nanoparticles as snp  # noqa: E402

cv2.setNumThreads(4)
snp.limit_cpu_priority()

VIS_NAMES = [
    "TEM_RAW_010_1.png", "TEM_RAW_040_2.png", "TEM_RAW_060_1.png", "TEM_RAW_067_2.png",
    "TEM_RAW_082_4.png", "TEM_RAW_086_1.png", "TEM_RAW_104_3.png", "TEM_RAW_127_1.png",
]


def parse_overrides(pairs):
    p = snp.Params()
    types = {f.name: f.type for f in fields(snp.Params)}
    for item in pairs or []:
        key, val = item.split("=", 1)
        if key not in types:
            raise SystemExit(f"unknown parameter {key}")
        cast = int if types[key] in (int, "int") else float
        setattr(p, key, cast(val))
    return p


def gt_median_diameter(gt):
    n, _, stats, _ = cv2.connectedComponentsWithStats((gt > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.nan
    return float(np.median(np.sqrt(4.0 * stats[1:, cv2.CC_STAT_AREA] / np.pi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="crop1", help="crop1 | crop2 | all | name1,name2,...")
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--set", action="append", help="override a Params field, e.g. thr_low=1.2")
    ap.add_argument("--no-vis", action="store_true")
    ap.add_argument("--check-official-hd", action="store_true", help="compare Hausdorff with scipy directed_hausdorff")
    args = ap.parse_args()

    params = parse_overrides(args.set)
    img_dir, gt_dir = os.path.join(ROOT, "images"), os.path.join(ROOT, "masks")
    names = sorted(os.listdir(img_dir), key=snp.natural_key)
    if args.subset == "all":
        pass
    elif args.subset.startswith("crop"):
        names = [n for n in names if n.endswith(f"_{args.subset[4:]}.png")]
    else:
        names = [n.strip() for n in args.subset.split(",")]

    out_dir = os.path.join(ROOT, "dev", "out")
    vis_dir = os.path.join(out_dir, f"vis_{args.tag}")
    os.makedirs(vis_dir, exist_ok=True)

    rows = []
    t_all = time.time()
    for name in names:
        img = snp.to_gray_u8(cv2.imread(os.path.join(img_dir, name), cv2.IMREAD_UNCHANGED))
        gt = cv2.imread(os.path.join(gt_dir, name), cv2.IMREAD_GRAYSCALE)
        t0 = time.time()
        mask, info = snp.segment_image(img, params)
        t_seg = time.time() - t0
        pred = mask.astype(np.uint8) * 255
        inter = float(np.logical_and(pred > 0, gt > 0).sum())
        row = {
            "image": name,
            "tem_id": name.split("_")[2],
            "dice": snp.calc_dice(pred, gt),
            "iou": snp.calc_iou(pred, gt),
            "hd": snp.calc_hausdorff(pred, gt),
            "precision_px": inter / max(1.0, float((pred > 0).sum())),
            "recall_px": inter / max(1.0, float((gt > 0).sum())),
            "n_pred": info["n_particles"],
            "n_gt": cv2.connectedComponents((gt > 0).astype(np.uint8), connectivity=8)[0] - 1,
            "d_est": info["diameter_px"],
            "d_gt": gt_median_diameter(gt),
            "sec": t_seg,
        }
        if args.check_official_hd:
            from scipy.spatial.distance import directed_hausdorff

            t1 = time.time()
            a = np.column_stack(np.where(pred > 0))
            b = np.column_stack(np.where(gt > 0))
            row["hd_official"] = max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0])
            row["sec_official_hd"] = time.time() - t1
        rows.append(row)
        if not args.no_vis and name in VIS_NAMES:
            vis = snp.draw_contours(img, pred, gt)
            if vis.shape[1] > 1100:
                vis = cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(vis_dir, name.replace(".png", ".jpg")), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])

    with open(os.path.join(out_dir, f"eval_{args.tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    m = lambda k, rr=rows: float(np.mean([r[k] for r in rr]))
    hd = np.array([r["hd"] for r in rows])
    print(f"[{args.tag}] {len(rows)} images in {time.time() - t_all:.1f}s (segmentation {m('sec'):.2f}s/img)")
    print(f"  DICE {m('dice'):.4f} | IoU {m('iou'):.4f} | HD {np.mean(hd[np.isfinite(hd)]):.1f} | "
          f"prec_px {m('precision_px'):.3f} | rec_px {m('recall_px'):.3f} | n_pred/n_gt {m('n_pred'):.1f}/{m('n_gt'):.1f}")
    ld = np.log([r["d_est"] for r in rows])
    lg = np.log([r["d_gt"] for r in rows])
    ok = np.isfinite(ld) & np.isfinite(lg)
    print(f"  size estimate: corr(log) {np.corrcoef(ld[ok], lg[ok])[0, 1]:.3f}, median ratio est/gt {np.median(np.exp(ld[ok] - lg[ok])):.2f}")
    if args.check_official_hd:
        diff = max(abs(r["hd"] - r["hd_official"]) for r in rows if np.isfinite(r["hd"]))
        print(f"  Hausdorff check: max |EDT - official| = {diff:.2e}, official time {m('sec_official_hd'):.2f}s/img")
    print(f"  {'id':>4} {'dice':>6} {'iou':>6} {'hd':>6} {'prec':>5} {'rec':>5} {'nP':>5} {'nGT':>5} {'dEst':>5} {'dGT':>5}")
    for tid in sorted({r["tem_id"] for r in rows}, key=int):
        rr = [r for r in rows if r["tem_id"] == tid]
        print(f"  {tid:>4} {m('dice', rr):6.3f} {m('iou', rr):6.3f} {m('hd', rr):6.1f} {m('precision_px', rr):5.2f} "
              f"{m('recall_px', rr):5.2f} {m('n_pred', rr):5.1f} {m('n_gt', rr):5.1f} {m('d_est', rr):5.1f} {m('d_gt', rr):5.1f}")


if __name__ == "__main__":
    main()
